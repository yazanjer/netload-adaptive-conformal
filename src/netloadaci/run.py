"""Full experiment: scenarios x seeds x forecasters x interval methods.

  python -m netloadaci.run --data data.npz --config configs/main.json --out out/
"""
from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from . import conformal as cf
from .features import calendar
from .forecasters import REGISTRY
from .metrics import point_metrics, summarize
from .scenarios import net_load, trajectory

_D = {}


def _load(path):
    if "z" not in _D:
        z = np.load(path)
        _D["z"] = {k: z[k] for k in z.files}
    return _D["z"]


def day_idx(dates, s):
    return int(np.where(dates == s)[0][0])


def sky_classes(ghi, dates, sunny_k, cloudy_k):
    import pandas as pd
    daily = ghi.mean(1)
    month = pd.to_datetime(dates).month.to_numpy()
    ref = np.array([np.percentile(daily[month == m], 90) for m in range(1, 13)])
    k = daily / ref[month - 1]
    return k >= sunny_k, k < cloudy_k, k


def apply_method(spec, y, P, nc, alpha):
    kind, g = spec["kind"], spec.get("group", "pool")
    if kind == "static":
        return cf.run_static(y, P, nc, alpha, spec["score"])
    if kind == "rolling":
        return cf.run_rolling(y, P, nc, alpha, spec["window"], g)
    if kind == "weighted":
        return cf.run_weighted(y, P, nc, alpha, spec["rho"], g)
    if kind == "aci":
        return cf.run_aci(y, P, nc, alpha, spec["gamma"], spec["window"], g)
    if kind == "agaci":
        return cf.run_agaci(y, P, nc, alpha, spec["gammas"], spec["window"], g)
    raise ValueError(kind)


def one(job):
    scen, seed, cfg, data_path, out = job
    t0 = time.time()
    z = _load(data_path)
    dates = z["dates"]
    D = len(dates)
    sp = cfg["split"]
    i_tr, i_ca, i_te = (day_idx(dates, sp[k]) for k in ("train_start", "calib_start", "test_start"))
    f = trajectory(scen, D, i_te)
    y, btm, load, n_active = net_load(z["cons"], z["pv"], f, seed)
    W = {"temp": z["w_temp"], "ghi": z["w_ghi"], "cloud": z["w_cloud"]}
    cal = calendar(dates)
    tr_days = np.arange(i_tr, i_ca)
    ev_days = np.arange(i_ca, D)
    nc = i_te - i_ca
    alpha = cfg["alpha"]
    sunny, cloudy, _ = sky_classes(W["ghi"], dates, cfg["sunny_k"], cfg["cloudy_k"])
    sunny, cloudy = sunny[i_te:], cloudy[i_te:]
    yev = y[ev_days]
    yte = y[i_te:]
    res_all = {}
    os.makedirs(f"{out}/runs", exist_ok=True)
    os.makedirs(f"{out}/daily", exist_ok=True)
    os.makedirs(f"{out}/archive/preds", exist_ok=True)
    os.makedirs(f"{out}/archive/models", exist_ok=True)
    os.makedirs(f"{out}/intervals", exist_ok=True)
    for fc in cfg["forecasters"]:
        tag = f"{scen}_s{seed}_{fc}"
        t1 = time.time()
        model = REGISTRY[fc](seed, cfg["forecaster_cfg"][fc]).fit(y, W, cal, tr_days)
        fit_s = time.time() - t1
        P = model.predict(y, W, cal, ev_days)
        model.save(f"{out}/archive/models/{tag}")
        np.savez_compressed(f"{out}/archive/preds/{tag}.npz", P=P.astype(np.float32), y=yev.astype(np.float32))
        rec = {"scenario": scen, "seed": seed, "forecaster": fc, "fit_seconds": fit_s,
               "point_test": point_metrics(yte, P[nc:], alpha), "point_calib": point_metrics(yev[:nc], P[:nc], alpha),
               "methods": {}, "sensitivity": {}}
        if fc == "lstm":
            rec["lstm_epochs"], rec["lstm_best_val"] = model.epochs_run, model.best_val
        daily, hourly, extras, ivs = {}, {}, {}, {}
        for group, specs in (("methods", cfg["methods"]), ("sensitivity", cfg["sensitivity"])):
            for name, spec in specs.items():
                lo, hi, ex = apply_method(spec, yev, P, nc, alpha)
                s, dl, hc = summarize(yte, lo, hi, alpha, sunny, cloudy)
                if "n_inf" in ex:
                    s["n_inf"] = int(ex["n_inf"])
                rec[group][name] = s
                daily[name], hourly[name] = dl, hc
                if "alpha_t" in ex:
                    extras[f"alpha_t__{name}"] = ex["alpha_t"].astype(np.float32)
                if "w_hi" in ex:
                    extras[f"w_hi__{name}"] = ex["w_hi"].mean(1).astype(np.float32)
                if group == "methods":
                    ivs[f"lo__{name}"], ivs[f"hi__{name}"] = lo.astype(np.float32), hi.astype(np.float32)
        np.savez_compressed(f"{out}/daily/{tag}.npz", **{f"daily__{k}": v for k, v in daily.items()},
                            **{f"hour__{k}": v for k, v in hourly.items()}, **extras)
        if seed == 0:
            np.savez_compressed(f"{out}/intervals/{tag}.npz", y=yte.astype(np.float32), P=P[nc:].astype(np.float32),
                                **ivs)
        with open(f"{out}/runs/{tag}.json", "w") as fh:
            json.dump(rec, fh, indent=1)
        res_all[fc] = rec["methods"]["AgACI"]["coverage"]
        print(f"[run] {tag} fit {fit_s:.0f}s mae {rec['point_test']['mae']:.2f} "
              f"cov CQR {rec['methods']['CQR']['coverage']:.3f} ACI {rec['methods']['ACI']['coverage']:.3f} "
              f"AgACI {rec['methods']['AgACI']['coverage']:.3f}", flush=True)
    # scenario description
    mid = slice(20, 30)
    info = {"scenario": scen, "seed": seed, "f": f[::30].tolist(), "n_active_start": int(n_active[i_te]),
            "n_active_end": int(n_active[-1]),
            "btm_share_of_load_train": float(btm[tr_days].sum() / load[tr_days].sum()),
            "btm_share_of_load_test_last90": float(btm[-90:].sum() / load[-90:].sum()),
            "midday_net_kw_train": float(y[tr_days][:, mid].mean()), "midday_net_kw_last90": float(y[-90:, mid].mean()),
            "mean_net_kw_train": float(y[tr_days].mean()), "mean_net_kw_test": float(yte.mean()),
            "seconds": time.time() - t0}
    os.makedirs(f"{out}/scenarios", exist_ok=True)
    with open(f"{out}/scenarios/{scen}_s{seed}.json", "w") as fh:
        json.dump(info, fh, indent=1)
    if seed == 0:
        np.savez_compressed(f"{out}/scenarios/{scen}_s0_series.npz", y=y.astype(np.float32),
                            btm=btm.astype(np.float32), n_active=n_active)
    return scen, seed, res_all


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    cfg = json.load(open(a.config))
    jobs = [(s, k, cfg, a.data, a.out) for s in cfg["scenarios"] for k in cfg["seeds"]]
    if a.only:
        jobs = [j for j in jobs if f"{j[0]}_s{j[1]}" in a.only.split(",")]
    os.makedirs(a.out, exist_ok=True)
    with ProcessPoolExecutor(cfg.get("workers", 4)) as ex:
        for scen, seed, r in ex.map(one, jobs):
            print(f"[done] {scen} s{seed} {r}", flush=True)


if __name__ == "__main__":
    main()
