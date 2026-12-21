import numpy as np, math
from proto1 import *
def tails(J, L, q=0.0, pad=1024):
    N = 2*pad + L
    par = np.exp(1j*q*np.arange(-pad, pad+L))
    ch = np.zeros(N+1, complex); ch[:pad] = par[:pad]; ch[pad+L+1:] = par[pad+L:]
    ch[pad:pad+L+1] = J[:L+1, :L] @ par[pad:pad+L]
    refl = J[L+1:, :L] @ par[pad:pad+L]
    win = np.hanning(N+1)**2
    S = np.abs(np.fft.fft(ch*win))**2; k = 2*np.pi*np.fft.fftfreq(N+1)
    dk = (k - q + np.pi) % (2*np.pi) - np.pi
    S /= (N+1)                       # sum_k S = sum_i |ch win|^2 ; near the block win ~ 1 so out-of-valley power is in cells of unit flux
    R = np.abs(np.fft.fft(refl, 4096))**2/4096; kr = 2*np.pi*np.fft.fftfreq(4096); dkr = (kr - q + np.pi) % (2*np.pi) - np.pi
    return S[np.abs(dk) > np.pi/4].sum(), R[np.abs(dkr) > np.pi/4].sum(), R.sum()
if __name__ == '__main__':
    for name in ('lin', 'cos', 'gauss'):
        for L in (8, 16, 32, 64, 128):
            V, n, x, _ = iso(name, L); J = J0(V, n); Jl, _ = fix_local(J); Jr, _ = fix_r(J)
            print(name, L, ' raw/local/r, q=0: ' + ' '.join(f"{tails(M, L, 0.0)[0]:.2e}" for M in (J, Jl, Jr)), ' q=0.4: ' + ' '.join(f"{tails(M, L, 0.4)[0]:.2e}" for M in (J, Jl, Jr)),
                  ' refl out-of-valley/all (local) q=0: %.2e %.2e' % tails(Jl, L, 0.0)[1:], ' q=0.4: %.2e %.2e' % tails(Jl, L, 0.4)[1:])
