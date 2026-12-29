"""Day-ahead features. A forecast for day d (48 half-hour slots) is issued at the end of day d-1.
Available: net load up to the end of d-1, calendar, and weather of day d (reanalysis used as a
perfect weather forecast, so that only the PV-penetration drift is unknown)."""
from __future__ import annotations

import numpy as np
import pandas as pd

try:
    import holidays as _hol
except ImportError:  # pragma: no cover
    _hol = None

FEATURES = ["slot", "dow", "weekend", "holiday", "doy_sin", "doy_cos", "temp", "ghi", "cloud", "ghi_day",
            "tmax_day", "ghi_lag1", "y_lag1", "y_lag2", "y_lag7", "ymean_lag1", "ymin_lag1", "ymax_lag1",
            "ylast_lag1"]
LAGMAX = 7


def calendar(dates: np.ndarray):
    dt = pd.to_datetime(dates)
    hol = np.zeros(len(dt), bool)
    if _hol is not None:
        h = _hol.Australia(subdiv="NSW", years=range(dt.year.min(), dt.year.max() + 1))
        hol = np.array([d.date() in h for d in dt])
    doy = dt.dayofyear.to_numpy()
    return {"dow": dt.dayofweek.to_numpy(), "holiday": hol.astype(float),
            "doy_sin": np.sin(2 * np.pi * doy / 365.25), "doy_cos": np.cos(2 * np.pi * doy / 365.25)}


def tabular(y: np.ndarray, W: dict, cal: dict, days: np.ndarray) -> np.ndarray:
    """Rows (day, slot) for the given target days (all >= LAGMAX). Returns X [len(days)*48, F]."""
    n = len(days)
    S = np.tile(np.arange(48), n)
    d = np.repeat(days, 48)
    cols = {
        "slot": S, "dow": cal["dow"][d], "weekend": (cal["dow"][d] >= 5).astype(float),
        "holiday": cal["holiday"][d], "doy_sin": cal["doy_sin"][d], "doy_cos": cal["doy_cos"][d],
        "temp": W["temp"][d, S], "ghi": W["ghi"][d, S], "cloud": W["cloud"][d, S],
        "ghi_day": W["ghi"][d].mean(1), "tmax_day": W["temp"][d].max(1), "ghi_lag1": W["ghi"][d - 1, S],
        "y_lag1": y[d - 1, S], "y_lag2": y[d - 2, S], "y_lag7": y[d - 7, S],
        "ymean_lag1": y[d - 1].mean(1), "ymin_lag1": y[d - 1].min(1), "ymax_lag1": y[d - 1].max(1),
        "ylast_lag1": y[d - 1, 47],
    }
    return np.column_stack([cols[k] for k in FEATURES]).astype(np.float32)


def sequence(y: np.ndarray, W: dict, cal: dict, days: np.ndarray, stats: dict):
    """LSTM inputs: past 7 days x 48 slots of [y, ghi, temp] (normalised) and per-slot target features."""
    ys, gs, ts = stats["y"], stats["ghi"], stats["temp"]
    seq = np.stack([np.stack([(y[d - 7:d].ravel() - ys[0]) / ys[1], (W["ghi"][d - 7:d].ravel() - gs[0]) / gs[1],
                              (W["temp"][d - 7:d].ravel() - ts[0]) / ts[1]], -1) for d in days]).astype(np.float32)
    tgt = []
    for d in days:
        oh = np.zeros(7)
        oh[cal["dow"][d]] = 1
        dayf = np.concatenate([oh, [cal["holiday"][d], cal["doy_sin"][d], cal["doy_cos"][d]]])
        slotf = np.stack([(W["ghi"][d] - gs[0]) / gs[1], (W["temp"][d] - ts[0]) / ts[1], W["cloud"][d] / 100.0,
                          np.sin(2 * np.pi * np.arange(48) / 48), np.cos(2 * np.pi * np.arange(48) / 48)], -1)
        tgt.append(np.concatenate([slotf, np.repeat(dayf[None], 48, 0)], 1))
    return seq, np.stack(tgt).astype(np.float32)
