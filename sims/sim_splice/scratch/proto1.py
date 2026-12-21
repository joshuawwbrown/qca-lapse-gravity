# design-stage algebra on the rule matrices only (no wave is propagated here)
import numpy as np, math, scipy.linalg as sl
from scipy.special import ndtr
def prof(name, u):
    if name == 'lin': return u
    if name == 'cos': return u - np.sin(2*np.pi*u)/(2*np.pi)
    if name == 'gauss':
        z = 10.0; a = ndtr(-z/2); return (ndtr(z*(u-0.5)) - a)/(1-2*a)
def iso(name, L):
    i = np.arange(L+1); w = prof(name, i/L); x = i - w
    A = np.maximum(0.0, 1 - np.abs(x[:, None] - np.arange(L)[None, :]))
    ev, U = np.linalg.eigh(A.T @ A)
    V = A @ (U*ev**-0.5) @ U.T
    n = sl.null_space(V.T)[:, 0]
    if n.sum() < 0: n = -n
    return V, n, x, ev.min()
def J0(V, n):
    L = V.shape[1]; J = np.zeros((2*L+1, 2*L+1))
    J[:L+1, :L], J[:L+1, L:], J[L+1:, L:] = V, np.outer(n, n), V.T
    return J
def fix_r(J):
    N = J.shape[0]; r0, r1 = J @ np.ones(N), np.ones(N)
    e1 = r0/np.linalg.norm(r0); e2 = r1 - (r1@e1)*e1; e2 /= np.linalg.norm(e2)
    c, s = (r1@e1)/np.linalg.norm(r1), (r1@e2)/np.linalg.norm(r1)
    H = np.eye(N) + (c-1)*(np.outer(e1,e1)+np.outer(e2,e2)) + s*(np.outer(e2,e1)-np.outer(e1,e2))
    return H @ J, math.atan2(s, c)
def fix_local(J):
    """two Givens sweeps along the zig-zag (child 0, parent 0, child 1, ..., child L), from both ends to the middle"""
    L = (J.shape[0]-1)//2
    zz = [ (k//2 if k % 2 == 0 else L+1+k//2) for k in range(2*L+1)]      # zig-zag order -> row index of J
    J = J.copy(); angs = []
    def giv(ra, rb):      # rotate rows (ra, rb) so that (J 1)[ra] = 1
        v = J @ np.ones(J.shape[1]); x, y = v[ra], v[rb]; r = math.hypot(x, y)
        phi = math.atan2(y, x) - math.acos(min(1.0, 1/r))
        c, s = math.cos(phi), math.sin(phi)
        Ja, Jb = J[ra].copy(), J[rb].copy()
        J[ra], J[rb] = c*Ja + s*Jb, -s*Ja + c*Jb
        angs.append(phi)
    mid = L       # zig-zag position of the middle
    for k in range(0, mid): giv(zz[k], zz[k+1])
    for k in range(2*L, mid+1, -1): giv(zz[k], zz[k-1])
    giv(zz[mid], zz[mid+1])
    return J, np.array(angs)
for name in ('lin','cos','gauss'):
    for L in (4, 8,16,32,64,128):
        V, n, x, evmin = iso(name, L)
        J = J0(V, n)
        res0 = np.abs(J @ np.ones(2*L+1) - 1).max()
        Jr, ang = fix_r(J)
        Jl, angs = fix_local(J)
        resl = np.abs(Jl @ np.ones(2*L+1) - 1).max(); orth = np.abs(Jl@Jl.T - np.eye(2*L+1)).max()
        print(f"{name:5s} L {L:3d}: min eig A^TA {evmin:.2e}, n.1 {n.sum():+.2e}, rest residual raw {res0:.2e}, r-angle {ang:.3e}, local: max |angle| {np.abs(angs).max():.3e}, rest {resl:.1e}, orth {orth:.1e}, |Jl-Jr|max {np.abs(Jl-Jr).max():.2e}, |Jl-J0|max {np.abs(Jl-J).max():.2e}")
