"""Online interval construction on day-ahead batches.

Day index 0..N-1 covers calibration days [0, nc) followed by test days [nc, N). On test day d the
interval for its 48 slots uses scores of days < d only (outcomes of day d-1 are known when the
day-d forecast is issued). Nominal miscoverage alpha.

Scores: absolute residual s = |y - q50| (split conformal on the point forecast) and the CQR score
s = max(q_lo - y, y - q_hi) (Romano et al., 2019).
Methods: SCP, CQR (static calibration set), Roll-CQR (sliding window of W days), W-CQR (exponentially
weighted, non-exchangeable conformal, Barber et al., 2023), ACI (Gibbs & Candes, 2021) and AgACI
(Zaffran et al., 2022; BOA aggregation of ACI experts over a grid of step sizes).
group='pool' uses one process for all 48 slots; group='slot' runs one process per half-hour slot.
"""
from __future__ import annotations

import math

import numpy as np


def qlevel(scores: np.ndarray, a: float) -> float:
    """Finite-sample conformal quantile: the ceil((n+1)(1-a))-th smallest score; +inf if beyond n."""
    n = scores.size
    k = math.ceil((n + 1) * (1 - a))
    if k > n:
        return math.inf
    if k < 1:
        return -math.inf
    return float(np.partition(scores, k - 1)[k - 1])


def wquantile(scores: np.ndarray, w: np.ndarray, a: float) -> float:
    """Weighted conformal quantile with unit weight on the test point (placed at +inf)."""
    o = np.argsort(scores)
    s, ww = scores[o], w[o]
    cw = np.cumsum(ww) / (ww.sum() + 1.0)
    i = np.searchsorted(cw, 1 - a)
    return math.inf if i >= len(s) else float(s[i])


def _groups(arr: np.ndarray, group: str) -> np.ndarray:
    # [N,48] -> [N,G,m]
    return arr[:, None, :] if group == "pool" else arr[:, :, None]


def _fin(q, win):
    """Replace an infinite quantile by the window maximum (or minimum), as in Zaffran et al. (2022)."""
    if q == math.inf:
        return float(win.max()), True
    if q == -math.inf:
        return float(win.min()), False
    return q, False


def run_static(y, P, nc, alpha, score="cqr"):
    s = cqr_scores(y, P) if score == "cqr" else np.abs(y - P[..., 1])
    q, _ = _fin(qlevel(s[:nc].ravel(), alpha), s[:nc].ravel())
    if score == "cqr":
        return P[nc:, :, 0] - q, P[nc:, :, 2] + q, {}
    return P[nc:, :, 1] - q, P[nc:, :, 1] + q, {}


def cqr_scores(y, P):
    return np.maximum(P[..., 0] - y, y - P[..., 2])


def run_rolling(y, P, nc, alpha, window, group="pool"):
    S = _groups(cqr_scores(y, P), group)
    N, G, m = S.shape
    Q = np.zeros((N - nc, G))
    for t, d in enumerate(range(nc, N)):
        for g in range(G):
            win = S[max(0, d - window):d, g].ravel()
            Q[t, g] = _fin(qlevel(win, alpha), win)[0]
    Qs = np.repeat(Q, 48 // G, 1) if G > 1 else np.repeat(Q, 48, 1)
    return P[nc:, :, 0] - Qs, P[nc:, :, 2] + Qs, {}


def run_weighted(y, P, nc, alpha, rho, group="pool", horizon=730):
    S = _groups(cqr_scores(y, P), group)
    N, G, m = S.shape
    Q = np.zeros((N - nc, G))
    for t, d in enumerate(range(nc, N)):
        lo = max(0, d - horizon)
        age = d - np.arange(lo, d)  # 1 for yesterday
        w = np.repeat(rho ** age, m)
        for g in range(G):
            win = S[lo:d, g].ravel()
            Q[t, g] = _fin(wquantile(win, w, alpha), win)[0]
    Qs = np.repeat(Q, 48 // G, 1) if G > 1 else np.repeat(Q, 48, 1)
    return P[nc:, :, 0] - Qs, P[nc:, :, 2] + Qs, {}


def run_aci(y, P, nc, alpha, gamma, window, group="pool"):
    """ACI: alpha_{d+1} = alpha_d + gamma * (alpha - err_d), err_d = mean miscoverage of day d (group)."""
    S = _groups(cqr_scores(y, P), group)
    N, G, m = S.shape
    a = np.full(G, alpha)
    Q = np.zeros((N - nc, G))
    A = np.zeros((N - nc, G))
    n_inf = 0
    for t, d in enumerate(range(nc, N)):
        for g in range(G):
            win = S[max(0, d - window):d, g].ravel()
            qraw = qlevel(win, a[g])
            Q[t, g], isinf = _fin(qraw, win)
            n_inf += isinf
            A[t, g] = a[g]
            err = 0.0 if qraw == math.inf else float((S[d, g] > Q[t, g]).mean())
            a[g] = a[g] + gamma * (alpha - err)
    Qs = np.repeat(Q, 48 // G, 1) if G > 1 else np.repeat(Q, 48, 1)
    return P[nc:, :, 0] - Qs, P[nc:, :, 2] + Qs, {"alpha_t": A, "Q": Q, "n_inf": n_inf}


class BOA:
    """Bernstein Online Aggregation (Wintenberger, 2017) with the gradient trick and adaptive,
    expert-specific learning rates; daily batch updates with the mean linearised regret."""

    def __init__(self, K):
        self.K = K
        self.L = np.zeros(K)
        self.V = np.zeros(K)
        self.B = 1e-12
        self.w = np.full(K, 1.0 / K)

    def predict(self, X):  # X [K, m]
        return self.w @ X

    def update(self, X, yhat, y, beta):
        g = (y < yhat).astype(float) - beta  # d pinball / d prediction
        r = (g[None, :] * (yhat[None, :] - X)).mean(1)  # >0: expert k would have done better
        self.V += r ** 2
        self.B = max(self.B, float(np.abs(r).max()))
        eta = np.minimum(1.0 / (2 * self.B), np.sqrt(np.log(self.K) / np.maximum(self.V, 1e-12)))
        self.L += r - eta * r ** 2
        z = np.log(eta) + eta * self.L
        z -= z.max()
        self.w = np.exp(z) / np.exp(z).sum()


def run_agaci(y, P, nc, alpha, gammas, window, group="pool"):
    S = _groups(cqr_scores(y, P), group)
    N, G, m = S.shape
    K = len(gammas)
    a = np.full((K, G), alpha)
    lo_out = np.zeros((N - nc, 48))
    hi_out = np.zeros((N - nc, 48))
    boa_lo = [BOA(K) for _ in range(G)]
    boa_hi = [BOA(K) for _ in range(G)]
    W_hi = np.zeros((N - nc, G, K))
    PL = _groups(P[..., 0], group)
    PH = _groups(P[..., 2], group)
    Y = _groups(y, group)
    for t, d in enumerate(range(nc, N)):
        for g in range(G):
            win = S[max(0, d - window):d, g].ravel()
            qk, qraw = np.zeros(K), np.zeros(K)
            for k in range(K):
                qraw[k] = qlevel(win, a[k, g])
                qk[k] = _fin(qraw[k], win)[0]
            XL = PL[d, g][None, :] - qk[:, None]
            XH = PH[d, g][None, :] + qk[:, None]
            l, h = boa_lo[g].predict(XL), boa_hi[g].predict(XH)
            W_hi[t, g] = boa_hi[g].w
            if group == "pool":
                lo_out[t], hi_out[t] = l, h
            else:
                lo_out[t, g], hi_out[t, g] = l[0], h[0]
            yd = Y[d, g]
            boa_lo[g].update(XL, l, yd, alpha / 2)
            boa_hi[g].update(XH, h, yd, 1 - alpha / 2)
            for k in range(K):
                err = 0.0 if qraw[k] == math.inf else float((S[d, g] > qk[k]).mean())
                a[k, g] += gammas[k] * (alpha - err)
    return lo_out, hi_out, {"w_hi": W_hi}
