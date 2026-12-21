"""Python side of walk2d.c: kernel wrapper, positive-band packets on the regular torus, bundles of band rays."""
import ctypes
import math
import os
import numpy as np
import c_lib as L

HERE = os.path.dirname(os.path.abspath(__file__))
_lib = ctypes.CDLL(os.path.join(HERE, 'libwalk2d.so'))
_P = np.ctypeslib.ndpointer
_lib.walk2d_run.argtypes = [ctypes.c_long]*3 + [_P(np.float64), ctypes.c_double, ctypes.c_double, _P(np.complex128), _P(np.complex128)]
_lib.walk2d_run.restype = None


def run(NX, NY, T, th, rx, ry, p1, p2):
    """in place; p1, p2 flat complex arrays (index y*NX + x), th flat float array"""
    _lib.walk2d_run(NX, NY, T, np.ascontiguousarray(th, dtype=np.float64), rx, ry, p1, p2)


def packet2d(N, cx, cy, sig, th0, rx, ry, k0=(0.0, 0.0)):
    """positive-band Gaussian on an N x N torus; returns flat (p1, p2) and the momentum weights (kx, ky, w) of its bundle"""
    y, x = np.meshgrid(np.arange(N), np.arange(N), indexing='ij')
    dx, dy = (x - cx + N/2) % N - N/2, (y - cy + N/2) % N - N/2
    g = np.exp(-(dx*dx + dy*dy)/(4*sig*sig) + 1j*(k0[0]*dx + k0[1]*dy))
    Gk = np.fft.fft2(g)
    kk = 2*np.pi*np.fft.fftfreq(N)
    KY, KX = np.meshgrid(kk, kk, indexing='ij')
    keep = ((KX - k0[0])**2 + (KY - k0[1])**2) < (7.0/sig)**2
    s1, s2, _E = L.spinor(KX[keep], KY[keep], th0, rx, ry)
    F1, F2 = np.zeros_like(Gk), np.zeros_like(Gk)
    F1[keep], F2[keep] = Gk[keep]*s1, Gk[keep]*s2
    p1, p2 = np.fft.ifft2(F1), np.fft.ifft2(F2)
    nrm = math.sqrt(float((np.abs(p1)**2 + np.abs(p2)**2).sum()))
    w = np.abs(Gk[keep])**2
    big = w > 1e-13*w.max()
    return (np.ascontiguousarray((p1/nrm).ravel()), np.ascontiguousarray((p2/nrm).ravel()),
            (KX[keep][big], KY[keep][big], w[big]/w[big].sum()))


def centroid(N, p1, p2):
    d = (np.abs(p1)**2 + np.abs(p2)**2).reshape(N, N)
    return float(d.sum(0) @ np.arange(N)), float(d.sum(1) @ np.arange(N)), float(d.sum())


def grads(kx, ky, th, rx, ry):
    h = 1e-5
    ex = (L.energy(kx + h, ky, th, rx, ry) - L.energy(kx - h, ky, th, rx, ry))/(2*h)
    ey = (L.energy(kx, ky + h, th, rx, ry) - L.energy(kx, ky - h, th, rx, ry))/(2*h)
    d = 1e-5*th
    et = (L.energy(kx, ky, th + d, rx, ry) - L.energy(kx, ky, th - d, rx, ry))/(2*d)
    return ex, ey, et


def ray_bundle(kx, ky, w, th0, g, n, rx, ry, T, every):
    """band rays in the field th = th0 exp(-g n.(r - r0)); returns times and the bundle's mean displacement along n"""
    x, y = np.zeros_like(kx), np.zeros_like(kx)

    def rhs(x, y, kx, ky):
        th = th0*np.exp(-g*(n[0]*x + n[1]*y))
        ex, ey, et = grads(kx, ky, th, rx, ry)
        return ex, ey, et*th*g*n[0], et*th*g*n[1]
    ts, out = [0], [0.0]
    for t in range(1, T + 1):
        a = rhs(x, y, kx, ky)
        b = rhs(x + 0.5*a[0], y + 0.5*a[1], kx + 0.5*a[2], ky + 0.5*a[3])
        c = rhs(x + 0.5*b[0], y + 0.5*b[1], kx + 0.5*b[2], ky + 0.5*b[3])
        d = rhs(x + c[0], y + c[1], kx + c[2], ky + c[3])
        x, y = x + (a[0] + 2*b[0] + 2*c[0] + d[0])/6, y + (a[1] + 2*b[1] + 2*c[1] + d[1])/6
        kx, ky = kx + (a[2] + 2*b[2] + 2*c[2] + d[2])/6, ky + (a[3] + 2*b[3] + 2*c[3] + d[3])/6
        if t % every == 0:
            ts.append(t)
            out.append(float(w @ (n[0]*x + n[1]*y)))
    return np.array(ts), np.array(out)
