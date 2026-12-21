"""Plan A's estimators (sim_growth/part1/analyse_part1.py), shared by analyse.py and the follow-up script."""
import numpy as np


def d_hausdorff(m):
    V = np.array(m["ball_mean"]); N = m["N"]
    rmax = int(np.where(V <= 0.25 * N)[0][-1]); r1 = int(np.ceil(rmax / 2))
    if rmax < 2 or r1 < 1 or r1 == rmax:
        return float("nan"), rmax
    return float(np.log(V[rmax] / V[r1]) / np.log(rmax / r1)), rmax


def d_spectral(m):
    P = np.array(m["return_prob"])
    return float(-2 * np.log(P[64] / P[16]) / np.log(4))


def pct(hist, q, skip0=False):
    h = np.array(hist, float)
    if skip0:
        h = h.copy(); h[0] = 0
    return int(np.searchsorted(np.cumsum(h) / h.sum(), q))


def long_fraction(hist, thr, skip0=False):
    h = np.array(hist, float)
    return float(h[max(thr + 1, 1 if skip0 else 0):].sum() / h.sum())


def ball_cv_1000(m):
    V = np.array(m["ball_mean"]); cv = np.array(m["ball_cv"])
    i = int(np.argmax(V >= 1000)) if (V >= 1000).any() else len(V) - 1
    return float(cv[i]), i


