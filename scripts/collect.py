"""Aggregate run outputs (results/) into tables (results/tables/*.csv, *.json) with paired tests.
  python scripts/collect.py results
"""
import glob
import json
import os
import sys
from itertools import combinations

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

R = sys.argv[1]
OUT = os.path.join(R, "tables")
os.makedirs(OUT, exist_ok=True)
MAIN = ["SCP", "CQR", "Roll-CQR", "W-CQR", "ACI", "AgACI", "ACI-HoD", "AgACI-HoD"]
rows, prow, srow = [], [], []
for f in sorted(glob.glob(f"{R}/runs/*.json")):
    r = json.load(open(f))
    base = dict(scenario=r["scenario"], seed=r["seed"], forecaster=r["forecaster"])
    prow.append({**base, **{k: v for k, v in r["point_test"].items()}, "fit_s": r["fit_seconds"],
                 "calib_raw_cov": r["point_calib"]["raw_qr_coverage"], "lstm_epochs": r.get("lstm_epochs")})
    for m, s in r["methods"].items():
        rows.append({**base, "method": m, **s})
    for m, s in r["sensitivity"].items():
        srow.append({**base, "method": m, **s})
df, pt, sens = pd.DataFrame(rows), pd.DataFrame(prow), pd.DataFrame(srow)
df.to_csv(f"{OUT}/all_runs_methods.csv", index=False)
pt.to_csv(f"{OUT}/all_runs_point.csv", index=False)
sens.to_csv(f"{OUT}/all_runs_sensitivity.csv", index=False)
cols = ["coverage", "cov_midday", "cov_night", "cov_hour_min", "width", "winkler", "roll_cov_min", "roll_cov_sd",
        "frac_windows_below_085", "cov_q4", "width_q4", "cov_sunny", "cov_cloudy", "width_sunny", "width_cloudy"]
g = df.groupby(["scenario", "method"])[cols]
main = g.mean().join(g.std(), rsuffix="_sd").reset_index()
main["n"] = g.size().values
main.to_csv(f"{OUT}/main_by_scenario_method.csv", index=False)
gf = df.groupby(["scenario", "forecaster", "method"])[cols]
gf.mean().join(gf.std(), rsuffix="_sd").reset_index().to_csv(f"{OUT}/by_scenario_forecaster_method.csv", index=False)
gp = pt.groupby(["scenario", "forecaster"])[["mae", "rmse", "bias", "pinball", "raw_qr_coverage", "raw_qr_width",
                                             "raw_qr_winkler", "calib_raw_cov", "fit_s"]]
gp.mean().join(gp.std(), rsuffix="_sd").reset_index().to_csv(f"{OUT}/point_by_scenario_forecaster.csv", index=False)
gs = pd.concat([df[df.method.isin(["ACI", "AgACI", "Roll-CQR", "W-CQR", "ACI-HoD", "AgACI-HoD"])], sens])
gs = gs.groupby(["scenario", "method"])[["coverage", "cov_midday", "cov_hour_min", "width", "winkler", "roll_cov_min"]].mean().reset_index()
gs.to_csv(f"{OUT}/sensitivity_by_scenario_method.csv", index=False)

# paired tests: per scenario, pairs = (forecaster, seed) runs, n = 15; Holm over all tests in the family
tests = []
for scen in sorted(df.scenario.unique()):
    d = df[df.scenario == scen]
    piv_w = d.pivot_table(index=["forecaster", "seed"], columns="method", values="winkler")
    piv_c = d.assign(gap=(d.coverage - 0.9).abs()).pivot_table(index=["forecaster", "seed"], columns="method", values="gap")
    piv_m = d.assign(gap=(d.cov_midday - 0.9).abs()).pivot_table(index=["forecaster", "seed"], columns="method", values="gap")
    for ref in ["AgACI-HoD"]:
        for m in MAIN:
            if m == ref:
                continue
            for metric, piv in (("winkler", piv_w), ("abs_cov_gap", piv_c), ("abs_midday_gap", piv_m)):
                a, b = piv[ref].values, piv[m].values
                try:
                    p = wilcoxon(a, b).pvalue
                except ValueError:
                    p = 1.0
                tests.append(dict(scenario=scen, ref=ref, other=m, metric=metric, n=len(a), mean_ref=a.mean(),
                                  mean_other=b.mean(), mean_diff=(a - b).mean(), ref_better=int(((a - b) < 0).sum()), p=p))
T = pd.DataFrame(tests)
o = np.argsort(T.p.values)
m = len(T)
adj = np.empty(m)
run = 0
for rank, i in enumerate(o):
    run = max(run, min(1.0, (m - rank) * T.p.values[i]))
    adj[i] = run
T["p_holm"] = adj
T.to_csv(f"{OUT}/paired_tests.csv", index=False)

# coverage by penetration level (S2_rapid): bin test days by active-customer fraction
pen = []
for f in sorted(glob.glob(f"{R}/daily/S2_rapid_s*_*.npz")):
    tag = os.path.basename(f)[:-4]
    seed = int(tag.split("_s")[1].split("_")[0])
    sc = json.load(open(f"{R}/scenarios/S2_rapid_s{seed}.json"))
    z = np.load(f)
    n = z["daily__CQR"].shape[0]
    frac = np.linspace(0.3, 1.0, n + 1)[1:]
    bins = np.digitize(frac, [0.475, 0.65, 0.825])
    for mth in MAIN:
        dc = z[f"daily__{mth}"][:, 0]
        for b in range(4):
            pen.append(dict(tag=tag, method=mth, bin=b, coverage=float(dc[bins == b].mean()),
                            width=float(z[f"daily__{mth}"][bins == b, 1].mean())))
P = pd.DataFrame(pen).groupby(["method", "bin"])[["coverage", "width"]].agg(["mean", "std"]).reset_index()
P.to_csv(f"{OUT}/s2_coverage_by_penetration_bin.csv", index=False)

scen = [json.load(open(f)) for f in sorted(glob.glob(f"{R}/scenarios/*.json"))]
pd.DataFrame(scen).drop(columns=["f"]).to_csv(f"{OUT}/scenario_stats.csv", index=False)
print(main[main.scenario == "S2_rapid"][["method", "coverage", "cov_midday", "width", "winkler"]].round(3).to_string())
print(T[(T.metric == "winkler")].round(4).to_string())
