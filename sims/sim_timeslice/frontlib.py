"""Reading fronts.c output: coarsen the direction bins, fit the front ellipsoid, anisotropy numbers."""
import json
import numpy as np

K = 16


def coarsen(rec, k):
    """Merge the 6 x 16 x 16 cube-map bins into 6 x k x k.  Returns (radius, unit direction, weight) per bin."""
    f = K // k
    w = np.array(rec["bin_w"], float).reshape(6, K, K)
    r = np.array(rec["bin_r"], float).reshape(6, K, K)
    d = np.array(rec["bin_dir"], float).reshape(6, K, K, 3)
    W = w.reshape(6, k, f, k, f).sum(axis=(2, 4))
    Rr = (w * r).reshape(6, k, f, k, f).sum(axis=(2, 4)) / np.where(W > 0, W, 1)
    D = (w[..., None] * d).reshape(6, k, f, k, f, 3).sum(axis=(2, 4))
    D /= np.maximum(np.linalg.norm(D, axis=-1, keepdims=True), 1e-300)
    return Rr.ravel(), D.reshape(-1, 3), W.ravel()


def ellipsoid(r, d):
    """Least-squares ellipsoid x^T M x = 1 through the points x = r d.  Returns (M, whitened radii)."""
    x = r[:, None] * d
    A = np.stack([x[:, 0] ** 2, x[:, 1] ** 2, x[:, 2] ** 2, 2 * x[:, 0] * x[:, 1], 2 * x[:, 0] * x[:, 2], 2 * x[:, 1] * x[:, 2]], axis=1)
    m = np.linalg.lstsq(A, np.ones(len(x)), rcond=None)[0]
    M = np.array([[m[0], m[3], m[4]], [m[3], m[1], m[5]], [m[4], m[5], m[2]]])
    return M, np.sqrt(np.einsum("bi,ij,bj->b", x, M, x))


def front_stats(rec, k=8):
    r, d, w = coarsen(rec, k)
    ok = w > 0
    r, d = r[ok], d[ok]
    M, rho = ellipsoid(r, d)
    ev = np.linalg.eigvalsh(np.linalg.inv(M))            # squared semi-axes of the front
    return {"bins": int(ok.sum()), "empty_bins": int((~ok).sum()), "mean_r": float(r.mean()), "A_raw": float(r.max() / r.min()), "rms_raw": float(r.std() / r.mean()),
            "A_white": float(rho.max() / rho.min()), "rms_white": float(rho.std() / rho.mean()), "axis_ratio": float(np.sqrt(ev.max() / ev.min())),
            "M": M.tolist()}


def shear(Ma, Mb):
    """Relative shear between two front ellipsoids (1 = same shape)."""
    Ca, Cb = np.linalg.inv(np.array(Ma)), np.linalg.inv(np.array(Mb))
    w, U = np.linalg.eigh(Ca); S = U @ np.diag(w ** -0.5) @ U.T
    ev = np.linalg.eigvalsh(S @ Cb @ S)
    return float(np.sqrt(ev.max() / ev.min()))


def load(path):
    return json.load(open(path))
