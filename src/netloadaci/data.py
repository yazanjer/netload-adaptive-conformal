"""Ausgrid Solar Home Electricity Data (1 Jul 2010 - 30 Jun 2013, 300 customers, half-hourly kWh).

The original Ausgrid page is offline (2026); the archive copy by P. Haessig (CC BY 3.0 AU, unchanged
CSVs + Ausgrid notes) is used. Weather: Open-Meteo historical archive (ERA5-based, CC BY 4.0),
hourly, Sydney, local time (Australia/Sydney), mapped to half-hour slots.

Output (data.npz): cons[C,D,48] (GC+CL kWh/half-hour), pv[C,D,48] (GG), capacity[C], postcode[C],
na_rows[C,D] (number of rows flagged non-actual), dates[D] (ISO), weather temp/ghi/cloud [D,48].
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import time
import urllib.request
import zipfile

import numpy as np
import pandas as pd

MIRROR = "https://pierreh.eu/downloads/Ausgrid_solar_home_data.zip"
MIRROR_MD5 = "1fa9db7870c4dfafd5323581e484eeaa"  # verified 2026-12-19
FILES = ["Solar home 2010-2011.csv", "Solar home 2011-2012.csv", "Solar home 2012-2013.csv"]
START, END = "2010-07-01", "2013-06-30"
LAT, LON = -33.87, 151.21  # Sydney (Ausgrid network area centroid approximation)
SLOTS = 48


def _get(url: str, path: str, tries: int = 5) -> None:
    for k in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (research data download)"})
            with urllib.request.urlopen(req, timeout=300) as r, open(path, "wb") as fh:
                fh.write(r.read())
            return
        except Exception as err:  # noqa: BLE001
            print(f"[data] download failed ({type(err).__name__}); retry {k + 1}")
            time.sleep(10 * (k + 1))
    raise RuntimeError(f"download failed: {url}")


def md5(path: str) -> str:
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def read_year(fh) -> pd.DataFrame:
    df = pd.read_csv(fh, skiprows=1, dtype={"Consumption Category": str})
    df = df.rename(columns={"Customer": "cust", "Generator Capacity": "cap", "Postcode": "pc",
                            "Consumption Category": "cat", "date": "date", "Row Quality": "rq"})
    df["date"] = pd.to_datetime(df["date"], format="mixed", dayfirst=True)
    if "rq" not in df.columns:
        df["rq"] = np.nan
    return df


def parse(frames: list[pd.DataFrame]):
    df = pd.concat(frames, ignore_index=True)
    dates = pd.date_range(START, END, freq="D")
    custs = np.sort(df["cust"].unique())
    C, D = len(custs), len(dates)
    ci = {c: i for i, c in enumerate(custs)}
    di = {d: i for i, d in enumerate(dates)}
    vals = df.iloc[:, 5:5 + SLOTS].to_numpy(dtype=float)
    cons = np.zeros((C, D, SLOTS), np.float32)
    pv = np.zeros((C, D, SLOTS), np.float32)
    seen_gc = np.zeros((C, D), bool)
    seen_gg = np.zeros((C, D), bool)
    na = np.zeros((C, D), np.int8)
    rows_c = df["cust"].map(ci).to_numpy()
    rows_d = df["date"].map(di).to_numpy()
    ok = ~pd.isna(rows_d)
    rows_d = np.where(ok, rows_d, 0).astype(int)
    cat = df["cat"].to_numpy()
    rq = df["rq"].astype(str).str.strip().to_numpy()
    for k in np.where(ok)[0]:
        c, d = rows_c[k], rows_d[k]
        v = np.nan_to_num(vals[k])
        if cat[k] in ("GC", "CL"):
            cons[c, d] += v
            seen_gc[c, d] |= cat[k] == "GC"
        elif cat[k] == "GG":
            pv[c, d] = v
            seen_gg[c, d] = True
        if rq[k] == "NA":
            na[c, d] += 1
    meta = df.groupby("cust")[["cap", "pc"]].first().loc[custs]
    report = {"customers": int(C), "days": int(D), "rows": int(len(df)), "rows_outside_range": int((~ok).sum()),
              "missing_gc_customer_days": int((~seen_gc).sum()), "missing_gg_customer_days": int((~seen_gg).sum()),
              "na_flagged_rows": int(na.sum()), "nan_values": int(np.isnan(vals).sum()),
              "categories": {k: int(v) for k, v in df["cat"].value_counts().items()}}
    return dict(cons=cons, pv=pv, capacity=meta["cap"].to_numpy(float), postcode=meta["pc"].to_numpy(int),
                na_rows=na, dates=np.array([d.strftime("%Y-%m-%d") for d in dates]),
                seen_gc=seen_gc, seen_gg=seen_gg), report


def fetch_weather(dates: np.ndarray, cache: str):
    if not os.path.exists(cache):
        url = ("https://archive-api.open-meteo.com/v1/archive?latitude=%s&longitude=%s&start_date=%s&end_date=%s"
               "&hourly=temperature_2m,shortwave_radiation,cloud_cover&timezone=Australia%%2FSydney"
               % (LAT, LON, START, "2013-07-01"))
        _get(url, cache)
    with open(cache) as fh:
        js = json.load(fh)
    return weather_to_slots(js["hourly"], dates)


def weather_to_slots(hourly: dict, dates: np.ndarray):
    """Hourly local-time values -> half-hour slots (slot k covers (k*30, (k+1)*30] minutes).
    shortwave_radiation at hour h is the mean over the preceding hour, so slots ending at h-0:30 and h
    take the value labelled h. Temperature/cloud cover (instantaneous) are linearly interpolated.
    DST transition days: duplicated local hours are averaged, missing hours interpolated."""
    t = pd.to_datetime(hourly["time"])
    df = pd.DataFrame({"temp": hourly["temperature_2m"], "ghi": hourly["shortwave_radiation"],
                       "cloud": hourly["cloud_cover"]}, index=t).astype(float)
    df = df.groupby(level=0).mean()
    full = pd.date_range(pd.Timestamp(str(dates[0])), pd.Timestamp(str(dates[-1])) + pd.Timedelta(days=1), freq="30min")
    inst = df[["temp", "cloud"]].reindex(df.index.union(full)).interpolate("time").reindex(full).ffill().bfill()
    ghi_h = df["ghi"].reindex(pd.date_range(full[0], full[-1] + pd.Timedelta(hours=1), freq="h")).interpolate()
    # slot ending at time e: radiation of the hour label ceil(e to hour)
    ends = full[1:]
    lab = ends.ceil("h")
    ghi = ghi_h.reindex(lab).to_numpy()
    D = len(dates)
    out = {}
    out["ghi"] = np.nan_to_num(ghi[:D * 48]).reshape(D, 48).astype(np.float32)
    out["temp"] = inst["temp"].reindex(ends).to_numpy()[:D * 48].reshape(D, 48).astype(np.float32)
    out["cloud"] = inst["cloud"].reindex(ends).to_numpy()[:D * 48].reshape(D, 48).astype(np.float32)
    return out


def build(work: str, out_path: str, local_zip: str | None = None) -> dict:
    os.makedirs(work, exist_ok=True)
    zp = local_zip or os.path.join(work, "ausgrid.zip")
    if local_zip is None and not os.path.exists(zp):
        _get(MIRROR, zp)
    digest = md5(zp)
    if local_zip is None and digest != MIRROR_MD5:
        raise RuntimeError(f"archive md5 mismatch: {digest}")
    frames = []
    with zipfile.ZipFile(zp) as z:
        for f in FILES:
            with z.open(f) as fh:
                frames.append(read_year(io.TextIOWrapper(fh, encoding="latin-1")))
    arr, report = parse(frames)
    w = fetch_weather(arr["dates"], os.path.join(work, "weather.json"))
    # time alignment of the weather inputs: the slot shift maximising the correlation between aggregate
    # PV and GHI over the TRAINING year only (2010-07-01 .. 2011-06-30) is applied to all weather series
    pv_tr, g_tr = arr["pv"][:, :365].sum(0).ravel(), w["ghi"][:365].ravel()
    corr = {s: float(np.corrcoef(pv_tr, np.roll(g_tr, s))[0, 1]) for s in range(-3, 4)}
    shift = max(corr, key=corr.get)
    for k in w:
        flat = np.roll(w[k].ravel(), shift)
        w[k] = flat.reshape(w[k].shape)
    arr.update({"w_" + k: v for k, v in w.items()})
    arr["weather_shift_slots"] = np.array(shift)
    np.savez_compressed(out_path, **arr)
    report["archive_md5"] = digest
    report["weather_shift_slots_train_year"] = int(shift)
    report["pv_ghi_corr_train_year_by_roll"] = corr
    # alignment diagnostic after the shift (all three years): correlation between aggregate PV and GHI
    pv = arr["pv"].sum(0).ravel()
    g = w["ghi"].ravel()
    report["pv_ghi_corr_by_shift"] = {int(s): float(np.corrcoef(pv[max(0, s):len(pv) + min(0, s)],
                                                                g[max(0, -s):len(g) - max(0, s)])[0, 1])
                                      for s in range(-3, 4)}
    report["mean_annual_cons_kwh_per_home"] = float(arr["cons"].sum() / arr["cons"].shape[0] / 3)
    report["mean_annual_pv_kwh_per_home"] = float(arr["pv"].sum() / arr["pv"].shape[0] / 3)
    report["capacity_kwp_mean"] = float(arr["capacity"].mean())
    return report
