# design-stage algebra (rule matrices only): hop-distance statistics and single-pass Fourier tails
import numpy as np, math
from proto1 import *
def hopstats(J, x, L):
    xin = np.concatenate([np.arange(L), x]); xout = np.concatenate([x, np.arange(L)])
    D = np.abs(xout[:, None] - xin[None, :]); P = J**2
    out = {}
    for d in (1, 2, 4, 8, 16):
        t = (P*(D > d + 1e-9)).sum(0); out[d] = (t.mean(), t.max())
    return out
def tails(J, L, q=0.0, pad=512):
    N = 2*pad + L
    par = np.exp(1j*q*np.arange(-pad, pad+L))          # parents -pad .. pad+L-1 ; block parents 0..L-1
    ch = np.zeros(N+1, complex); ch[:pad] = par[:pad]; ch[pad+L+1:] = par[pad+L:]
    ch[pad:pad+L+1] = J[:L+1, :L] @ par[pad:pad+L]
    refl = J[L+1:, :L] @ par[pad:pad+L]
    qp = q*N/(N+1)
    ref = np.exp(1j*qp*(np.arange(N+1) - pad)); ref *= (ref.conj() @ ch)/(N+1)       # coherent plane wave on the children row
    s = ch - ref
    # window out the far field (plane wave mismatch far away is tiny because pad >> L); FFT
    S = np.abs(np.fft.fft(s))**2/(N+1); k = 2*np.pi*np.fft.fftfreq(N+1)
    dk = (k - qp + np.pi) % (2*np.pi) - np.pi
    return S[np.abs(dk) > np.pi/4].sum(), S.sum(), (np.abs(refl)**2).sum()
print("rule        | share of prob. moving more than d cells, mean/worst input: d=1, 2, 4, 8, 16 | single-pass tails (cells): out of valley, all non-uniform, reflected")
for name in ('lin','cos','gauss'):
    for L in (4, 8, 12, 16, 20, 24, 32, 64, 128):
        V, n, x, _ = iso(name, L); Jl, _ = fix_local(J0(V, n))
        h = hopstats(Jl, x, L)
        t0 = tails(Jl, L, 0.0); t4 = tails(Jl, L, 0.4)
        # old statistic on V
        P = V**2; near = np.zeros_like(P, bool)
        for j in range(L):
            idx = np.argsort(np.abs(x - j))[:2]; near[idx, j] = True
        old = (P*~near).sum(0)
        print(f"{name:5s} {L:3d} | " + ", ".join(f"{h[d][0]:.1e}/{h[d][1]:.1e}" for d in (1,2,4,8,16)) + f" | old stat mean {old.mean():.2e} max {old.max():.2e} | q=0: {t0[0]:.2e} {t0[1]:.2e} {t0[2]:.2e} | q=0.4: {t4[0]:.2e} {t4[1]:.2e} {t4[2]:.2e}")
