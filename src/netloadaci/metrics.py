"""Interval metrics: coverage, width, Winkler (interval) score, rolling and conditional coverage."""
from __future__ import annotations

import numpy as np


def winkler(y, lo, hi, alpha):
    w = hi - lo
    return w + (2 / alpha) * (lo - y) * (y < lo) + (2 / alpha) * (y - hi) * (y > hi)


def summarize(y, lo, hi, alpha, sunny, cloudy, roll=30):
    cov = ((y >= lo) & (y <= hi)).astype(float)  # [Nt,48]
    wid = hi - lo
    wk = winkler(y, lo, hi, alpha)
    dcov = cov.mean(1)
    k = np.ones(roll) / roll
    rc = np.convolve(dcov, k, mode="valid")
    n = len(dcov)
    q = n // 4
    hour_cov = cov.mean(0)
    midday = slice(20, 30)  # slots ending 10:30 .. 15:00
    out = {
        "coverage": float(cov.mean()), "abs_cov_gap": float(abs(cov.mean() - (1 - alpha))),
        "width": float(wid.mean()), "winkler": float(wk.mean()),
        "roll_cov_sd": float(rc.std()), "roll_cov_min": float(rc.min()),
        "frac_windows_below_085": float((rc < 0.85).mean()),
        "cov_q1": float(cov[:q].mean()), "cov_q4": float(cov[-q:].mean()),
        "width_q1": float(wid[:q].mean()), "width_q4": float(wid[-q:].mean()),
        "cov_hour_min": float(hour_cov.min()), "cov_midday": float(cov[:, midday].mean()),
        "cov_night": float(np.concatenate([cov[:, :12], cov[:, 40:]], 1).mean()),
        "cov_sunny": float(cov[sunny].mean()) if sunny.any() else float("nan"),
        "cov_cloudy": float(cov[cloudy].mean()) if cloudy.any() else float("nan"),
        "width_sunny": float(wid[sunny].mean()) if sunny.any() else float("nan"),
        "width_cloudy": float(wid[cloudy].mean()) if cloudy.any() else float("nan"),
        "winkler_midday": float(wk[:, midday].mean()),
    }
    daily = np.stack([dcov, wid.mean(1), wk.mean(1)], 1).astype(np.float32)
    return out, daily, hour_cov.astype(np.float32)


def point_metrics(y, P, alpha):
    e = y - P[..., 1]
    from .forecasters import QS
    pin = np.mean([np.maximum(q * (y - P[..., i]), (q - 1) * (y - P[..., i])).mean() for i, q in enumerate(QS)])
    raw_cov = ((y >= P[..., 0]) & (y <= P[..., 2])).mean()
    return {"mae": float(np.abs(e).mean()), "rmse": float(np.sqrt((e ** 2).mean())), "bias": float(e.mean()),
            "pinball": float(pin), "raw_qr_coverage": float(raw_cov),
            "raw_qr_width": float((P[..., 2] - P[..., 0]).mean()),
            "raw_qr_winkler": float(winkler(y, P[..., 0], P[..., 2], alpha).mean())}
