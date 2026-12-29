"""Behind-the-meter PV penetration scenarios (unknown to the forecaster).

Feeder = all customers' consumption (GC + CL). PV of customer i is behind the meter and counted only
when i has 'adopted'. A seed draws a random adoption order (permutation); at day d the first
floor(f(d) * C) customers in that order are active. f is constant (f0) over training and calibration
and follows the scenario's trajectory over the test period.
Net load (kW, half-hour average) = 2 * (sum_i cons_i - sum_i active_i(d) pv_i).
"""
from __future__ import annotations

import numpy as np

SCENARIOS = {
    "S0_static": {"f0": 0.3, "f1": 0.3, "shape": "linear"},
    "S1_moderate": {"f0": 0.3, "f1": 0.6, "shape": "linear"},
    "S2_rapid": {"f0": 0.3, "f1": 1.0, "shape": "linear"},
    "S3_step": {"f0": 0.3, "f1": 0.7, "shape": "step"},
}


def trajectory(name: str, D: int, test_start: int) -> np.ndarray:
    s = SCENARIOS[name]
    f = np.full(D, s["f0"], float)
    n = D - test_start
    if s["shape"] == "linear":
        f[test_start:] = s["f0"] + (s["f1"] - s["f0"]) * np.arange(1, n + 1) / n
    elif s["shape"] == "step":
        f[test_start + n // 2:] = s["f1"]
    return f


def net_load(cons: np.ndarray, pv: np.ndarray, f: np.ndarray, seed: int):
    C = cons.shape[0]
    rng = np.random.default_rng(10_000 + seed)
    order = rng.permutation(C)
    rank = np.empty(C, int)
    rank[order] = np.arange(C)
    n_active = np.floor(f * C + 1e-9).astype(int)  # [D]
    active = rank[:, None] < n_active[None, :]  # [C, D]
    load = cons.sum(0)
    btm = np.einsum("cd,cds->ds", active.astype(np.float32), pv)
    y = 2.0 * (load - btm)
    return y.astype(np.float64), 2.0 * btm.astype(np.float64), 2.0 * load.astype(np.float64), n_active
