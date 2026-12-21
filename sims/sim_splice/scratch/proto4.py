import numpy as np, math, scipy.linalg as sl
from proto1 import iso, J0, fix_local
from proto3 import tails
def fix_exp(J, iters=60):
    """J -> exp(K) J with K antisymmetric, nearest-neighbour along the zig-zag (child 0, parent 0, child 1, ...), exp(K) J 1 = 1"""
    L = (J.shape[0]-1)//2; N = 2*L+1
    zz = np.array([(k//2 if k % 2 == 0 else L+1+k//2) for k in range(N)])
    v = (J @ np.ones(N))[zz]
    kap = np.zeros(N-1)
    for it in range(iters):
        K = np.zeros((N, N)); idx = np.arange(N-1); K[idx+1, idx] = kap; K[idx, idx+1] = -kap
        E = sl.expm(K); r = 1 - E @ v
        if np.abs(r).max() < 1e-15: break
        kap -= np.cumsum(r)[:-1]
    Ez = np.zeros((N, N)); Ez[np.ix_(zz, zz)] = E
    return Ez @ J, kap, it, np.abs(r).max()
if __name__ == '__main__':
    for name in ('lin', 'cos', 'gauss'):
        for L in (4, 8, 16, 32, 64, 128):
            V, n, x, _ = iso(name, L); J = J0(V, n); Je, kap, it, res = fix_exp(J)
            print(f"{name:5s} {L:3d}: iters {it}, res {res:.1e}, rest {np.abs(Je@np.ones(2*L+1)-1).max():.1e}, orth {np.abs(Je@Je.T-np.eye(2*L+1)).max():.1e}, max|kappa| even/odd links {np.abs(kap[0::2]).max():.3e} {np.abs(kap[1::2]).max():.3e};"
                  f" tails out-of-valley q=0: raw {tails(J, L, 0.0)[0]:.2e} exp {tails(Je, L, 0.0)[0]:.2e}; q=0.4: raw {tails(J, L, 0.4)[0]:.2e} exp {tails(Je, L, 0.4)[0]:.2e}; refl oov {tails(Je, L, 0.0)[1]:.2e} all {tails(Je, L, 0.0)[2]:.2e}")
