"""COPY of sim_floor/f_tdlib.py (unchanged), itself a COPY of sim_splice/s_lib.py (unchanged; used only for the time-domain regression of Plan F).  Plan S (splice smoothness): mesh builder, splice rules, C stepper and readings.

The mesh, the walk, the Bloch tools and the two geometries (sector run, core scan) are those of sim_tenflow/m_mesh.py and
m2_posthoc.py (copied, not imported; that folder is not touched).  New here:

Rule 'S-<profile>-<L>': one-row splice of L columns into L + 1 at the starting row.
  profile w(u), u in [0, 1], w(0) = 0, w(1) = 1: child i (0..L) sits at parent coordinate x_i = i - w(i/L).
     lin    w = u                         (uniform re-division; the density of cells has a step 1/L at both block edges: kinks)
     cos    w = u - sin(2 pi u)/(2 pi)    (raised-cosine density; third derivative of w jumps at the edges)   [sim_tenflow's 'W']
     gauss  w = Phi(10 (u - 1/2))         (Gaussian density bump, sigma = L/10 cells; cut at 5 sigma, rescaled to end at 0 and 1)
  up-movers:   isometry V = A (A^T A)^(-1/2), A = linear interpolation onto the child positions      (as 'W')
  down-movers: V^T; the one down-mode n that V^T cannot carry is reflected upwards                     (as 'W')
  rest state:  NEW local fix: the block matrix is multiplied by exp(K), K real antisymmetric and nearest-neighbour along the
               zig-zag (child 0, parent 0, child 1, parent 1, ..., child L), solved so that the uniform rest state is exact.
               (sim_tenflow's 'W<M>r' used one rank-2 rotation over the whole block instead; kept here as rule 'W<M>r' for regression.)
"""
import ctypes
import math
import os

import numpy as np
import scipy.linalg as sl
from scipy.special import ndtr

HERE = os.path.dirname(os.path.abspath(__file__))
_lib = ctypes.CDLL(os.path.join(HERE, 'libsplice.so'))
_P = np.ctypeslib.ndpointer
_lib.splice_run.argtypes = [ctypes.c_long, ctypes.c_long, ctypes.c_double, _P(np.complex128), _P(np.complex128),
                            _P(np.int64), _P(np.int64), _P(np.int64), _P(np.int64),
                            ctypes.c_long, ctypes.c_long, ctypes.c_long, _P(np.int64),
                            _P(np.int64), _P(np.int64), _P(np.float64), _P(np.complex128), _P(np.complex128)]
_lib.splice_run.restype = None

PROFILES = ('lin', 'cos', 'gauss')
GAUSS_Z = 10.0


# ---------------------------------------------------------------------------- mesh (sim_tenflow/m_mesh.py build, unchanged)
def build(c, arrangement, geo, seed=0):
    NY, NB, SEC = geo['NY'], geo['NB'], geo['SEC']
    N = np.array([NB + int(math.floor(c*y + 1e-9)) for y in range(NY)])
    off = np.concatenate([[0], np.cumsum(N)])
    tot = int(off[-1])
    left, right = np.empty(tot, np.int64), np.empty(tot, np.int64)
    down, up = np.full(tot, -1, np.int64), np.full(tot, -1, np.int64)
    rng = np.random.default_rng(seed)
    nd, cores = 0, []
    for y in range(NY):
        j = np.arange(N[y])
        left[off[y]:off[y+1]] = off[y] + (j - 1) % N[y]
        right[off[y]:off[y+1]] = off[y] + (j + 1) % N[y]
        if y + 1 < NY:
            d = N[y+1] - N[y]
            assert d in (0, 1)
            if d == 1:
                nd += 1
                u = ((nd*0.6180339887) % 1.0) if arrangement == 'golden' else (rng.random() if arrangement == 'random' else 0.5)
                ins = SEC[0] + int(u*(SEC[1] - SEC[0]))
                jp = j + (j >= ins)
                cores.append(int(off[y+1] + ins))
            else:
                jp = j
            up[off[y] + j] = off[y+1] + jp
            down[off[y+1] + jp] = off[y] + j
    return dict(N=N, off=off, tot=tot, left=left, right=right, down=down, up=up, cores=cores, nd=nd)


# ---------------------------------------------------------------------------- splice rules
def profile(name, u):
    if name == 'lin':
        return u
    if name == 'cos':
        return u - np.sin(2*np.pi*u)/(2*np.pi)
    if name == 'gauss':
        a = ndtr(-GAUSS_Z/2)
        return (ndtr(GAUSS_Z*(u - 0.5)) - a)/(1 - 2*a)
    raise ValueError(name)


def isometry(name, L):
    """V (L+1 x L), its unpaired mode n, and the child positions x (parent coordinates)"""
    i = np.arange(L + 1)
    x = i - profile(name, i/L)
    A = np.maximum(0.0, 1 - np.abs(x[:, None] - np.arange(L)[None, :]))
    ev, U = np.linalg.eigh(A.T @ A)
    V = A @ (U*ev**-0.5) @ U.T
    n = sl.null_space(V.T)[:, 0]
    return V, n, x


def block_raw(V, n):
    """inputs (up-movers of the L parents, down-movers of the L+1 children) -> outputs (up-movers of the children, down-movers of the parents)"""
    L = V.shape[1]
    J = np.zeros((2*L + 1, 2*L + 1))
    J[:L + 1, :L], J[:L + 1, L:], J[L + 1:, L:] = V, np.outer(n, n), V.T
    return J


def zigzag(L):
    return np.array([(k//2 if k % 2 == 0 else L + 1 + k//2) for k in range(2*L + 1)])


def fix_exp(J, iters=200):
    """J -> exp(K) J, K antisymmetric and nearest-neighbour along the zig-zag of output slots, with exp(K) J 1 = 1"""
    N = J.shape[0]
    zz = zigzag((N - 1)//2)
    v = (J @ np.ones(N))[zz]
    kap = np.zeros(N - 1)
    idx = np.arange(N - 1)
    best = (np.inf, None, None)
    for _ in range(iters):
        K = np.zeros((N, N))
        K[idx + 1, idx], K[idx, idx + 1] = kap, -kap
        E = sl.expm(K)
        r = 1 - E @ v
        res = np.abs(r).max()
        if res < best[0]:
            best = (res, E, kap.copy())
        if res < 2e-15:
            break
        kap = kap - np.cumsum(r)[:-1]
    Ez = np.zeros((N, N))
    Ez[np.ix_(zz, zz)] = best[1]
    return Ez @ J, best[2]


def fix_rank2(J):
    """sim_tenflow's 'r': the smallest rotation (one plane, whole block) that makes the uniform rest state exact"""
    N = J.shape[0]
    r0, r1 = J @ np.ones(N), np.ones(N)
    e1 = r0/np.linalg.norm(r0)
    e2 = r1 - (r1 @ e1)*e1
    e2 /= np.linalg.norm(e2)
    cph, sph = (r1 @ e1)/np.linalg.norm(r1), (r1 @ e2)/np.linalg.norm(r1)
    H = np.eye(N) + (cph - 1)*(np.outer(e1, e1) + np.outer(e2, e2)) + sph*(np.outer(e2, e1) - np.outer(e1, e2))
    return H @ J


_cache = {}


def rule_block(rule):
    """(J, x, L): the block matrix in input -> output form, child positions, block length.  rule = 'S-<profile>-<L>' or 'W<M>r'"""
    if rule in _cache:
        return _cache[rule]
    if rule.startswith('S-'):
        _s, name, L = rule.split('-')
        L = int(L)
        V, n, x = isometry(name, L)
        J, _kap = fix_exp(block_raw(V, n))
    elif rule.startswith('W') and rule.endswith('r'):
        L = int(rule[1:-1])
        V, n, x = isometry('cos', L)
        J = fix_rank2(block_raw(V, n))
    else:
        raise ValueError(rule)
    assert np.abs(J @ J.T - np.eye(2*L + 1)).max() < 1e-10
    _cache[rule] = (J, x, L)
    return _cache[rule]


def base_slots(L):
    """B: base-step slots (na[children], nb[parents]) = B x inputs   (sim_tenflow/m_mesh.py splice_matrix)"""
    k0 = L//2
    B = np.zeros((2*L + 1, 2*L + 1))
    for c in range(L + 1):
        B[c, L + k0 if c == k0 else (c if c < k0 else c - 1)] = 1.0
    for j in range(L):
        B[L + 1 + j, L + (j if j < k0 else j + 1)] = 1.0
    return B


def rule_arrays(mesh, rule):
    a = lambda x, t: np.ascontiguousarray(np.array(x, dtype=t))
    if rule == 'reflect':
        return dict(nblk=0, bs=1, nc=1, idx=a([0], np.int64), rowptr=a([0, 0], np.int64), colidx=a([0], np.int64), vals=a([0.0], np.float64))
    J, _x, L = rule_block(rule)
    F = J @ base_slots(L).T
    k0 = L//2
    idx = []
    for cs in mesh['cores']:
        y = int(np.searchsorted(mesh['off'], cs, side='right') - 1)
        o1, n1, o0, n0 = int(mesh['off'][y]), int(mesh['N'][y]), int(mesh['off'][y - 1]), int(mesh['N'][y - 1])
        assert n0 >= L + 2
        ins = cs - o1
        idx += [o1 + (ins - k0 + i) % n1 for i in range(L + 1)] + [o0 + (ins - k0 + j) % n0 for j in range(L)]
    keep = np.abs(F) > 1e-18
    rowptr = np.concatenate([[0], np.cumsum(keep.sum(1))])
    colidx = np.nonzero(keep)[1]
    return dict(nblk=len(mesh['cores']), bs=2*L + 1, nc=L + 1, idx=a(idx or [0], np.int64), rowptr=a(rowptr, np.int64),
                colidx=a(colidx, np.int64), vals=a(F[keep], np.float64))


def step(mesh, ra, p1, p2, th, T):
    wa, wb = np.empty(mesh['tot'], complex), np.empty(mesh['tot'], complex)
    _lib.splice_run(mesh['tot'], T, th, p1, p2, mesh['left'], mesh['right'], mesh['down'], mesh['up'],
                    ra['nblk'], ra['bs'], ra['nc'], ra['idx'], ra['rowptr'], ra['colidx'], ra['vals'], wa, wb)


# ---------------------------------------------------------------------------- algebra on the rule matrix (no wave is propagated)
def hop_stats(rule):
    """share of an input slot's probability that lands more than d cells away (parent coordinates), mean and worst input slot"""
    J, x, L = rule_block(rule)
    xin, xout = np.concatenate([np.arange(L), x]), np.concatenate([x, np.arange(L)])
    D, P = np.abs(xout[:, None] - xin[None, :]), J**2
    out = {}
    for d in (1, 2, 3, 4, 6, 8, 12, 16, 24, 32):
        t = (P*(D > d + 1e-9)).sum(0)
        out[d] = (float(t.mean()), float(t.max()))
    worst = np.array([(P*(D > d + 1e-9)).sum(0).max() for d in range(0, 2*L + 2)])
    reach = int(np.argmax(worst < 1e-6))                     # smallest d with less than 1e-6 beyond it for every input slot
    return out, reach


def single_pass(rule, q=0.0, pad=1024):
    """One passage of a plane wave exp(i q column) through the block, embedded in a long row (Hann^2 window far from the block).
    For an incident up-mover and an incident down-mover, in cells of unit incident flux per column:
      oov     power outside |k - q| < pi/4 (transmitted + reflected)
      dens    spectral density of the outgoing pattern AT the valley separations, sum over K = +pi/2, -pi/2, pi of
              |sum_i out_i exp(-i (q + K) i)|^2 (transmitted + reflected), averaged over |k - q - K| < 0.05:
              "the Fourier tail of the splice at the valley separation"
      refl    reflected power;  nonuni  transmitted power that left the plane wave (q = 0 only: sum over the block of |out - 1|^2)"""
    J, x, L = rule_block(rule)
    res = {}
    for who in ('up', 'down'):
        n_in, n_out = (L, L + 1) if who == 'up' else (L + 1, L)
        Tm = J[:L + 1, :L] if who == 'up' else J[L + 1:, L:]
        Rm = J[L + 1:, :L] if who == 'up' else J[:L + 1, L:]
        w_in = np.exp(1j*q*np.arange(-pad, pad + n_in))
        out = np.zeros(2*pad + n_out, complex)
        out[:pad], out[pad + n_out:] = w_in[:pad], w_in[pad + n_in:]
        out[pad:pad + n_out] = Tm @ w_in[pad:pad + n_in]
        refl = Rm @ w_in[pad:pad + n_in]
        win = np.hanning(len(out))**2
        S = np.abs(np.fft.fft(out*win))**2                    # unnormalised: |sum_i out_i e^{-iki}|^2
        k = 2*np.pi*np.fft.fftfreq(len(out))
        dk = (k - q + np.pi) % (2*np.pi) - np.pi
        R = np.abs(np.fft.fft(refl, 8192))**2
        kr = 2*np.pi*np.fft.fftfreq(8192)
        dkr = (kr - q + np.pi) % (2*np.pi) - np.pi
        dens = 0.0
        for K in (np.pi/2, -np.pi/2, np.pi):
            dens += S[np.abs((dk - K + np.pi) % (2*np.pi) - np.pi) < 0.05].mean() + R[np.abs((dkr - K + np.pi) % (2*np.pi) - np.pi) < 0.05].mean()
        blk = out[pad:pad + n_out]
        res[who] = dict(oov=float(S[np.abs(dk) > np.pi/4].sum()/len(out) + R[np.abs(dkr) > np.pi/4].sum()/8192), dens=float(dens),
                        refl=float(R.sum()/8192), nonuni=float((np.abs(blk - 1.0)**2).sum()) if q == 0 else float('nan'))
    return res


# ---------------------------------------------------------------------------- Bloch tools (sim_tenflow/m_mesh.py, unchanged)
def bloch(qx, qy, th):
    shp = np.broadcast(qx, qy).shape

    def mat(a11, a12, a21, a22):
        M = np.empty(shp + (2, 2), complex)
        M[..., 0, 0], M[..., 0, 1], M[..., 1, 0], M[..., 1, 1] = a11, a12, a21, a22
        return M
    ph = mat(np.exp(-1j*th) + 0*qx*qy, 0*qx*qy, 0*qx*qy, np.exp(1j*th) + 0*qx*qy)
    ex, exc = np.exp(-1j*qx) + 0*qy, np.exp(1j*qx) + 0*qy
    X = mat((ex + exc)/2, (ex - exc)/2, (ex - exc)/2, (ex + exc)/2)
    ey, eyc = np.exp(-1j*qy) + 0*qx, np.exp(1j*qy) + 0*qx
    Y = mat((ey + eyc)/2, -1j*(ey - eyc)/2, 0.5j*(ey - eyc), (ey + eyc)/2)
    U = X @ ph
    U = U @ U
    V = Y @ ph
    V = V @ V
    return V @ U


def band_proj(P1, P2, qx, qy, th):
    U = bloch(qx, qy, th)
    tr = 0.5*(U[..., 0, 0] + U[..., 1, 1])
    W = np.arccos(np.clip(tr.real, -1, 1))
    lam, lam2 = np.exp(-1j*W), np.exp(1j*W)
    den = lam - lam2
    den[np.abs(den) < 1e-12] = 1.0
    Q1 = ((U[..., 0, 0] - lam2)*P1 + U[..., 0, 1]*P2)/den
    Q2 = (U[..., 1, 0]*P1 + (U[..., 1, 1] - lam2)*P2)/den
    return Q1, Q2, W


def W_only(qx, qy, th):
    U = bloch(qx, qy, th)
    return np.arccos(np.clip((0.5*(U[..., 0, 0] + U[..., 1, 1])).real, -1, 1))


def _vhat(qx, qy, th):
    h = 1e-4
    gx = (W_only(qx + h, qy, th) - W_only(qx - h, qy, th))/(2*h)
    gy = (W_only(qx, qy + h, th) - W_only(qx, qy - h, th))/(2*h)
    gn = np.hypot(gx, gy)
    ok = gn > 1e-6
    return np.where(ok, gx/np.where(ok, gn, 1), 0.0), np.where(ok, gy/np.where(ok, gn, 1), 0.0)


def _taper(n, m):
    w = np.ones(n)
    r = np.sin(0.5*np.pi*(np.arange(m) + 0.5)/m)**2
    w[:m], w[n - m:] = r, r[::-1]
    return w


# ---------------------------------------------------------------------------- sector run (m_mesh.run + the valley split)
TAP = 32


def run(c, q0, th, arrangement, rule, geo, seed=0, valleys=False):
    NY, BX_NEAR, BX_FAR, sig = geo['NY'], geo['BX_NEAR'], geo['BX_FAR'], geo['sig']
    mesh = build(c, arrangement, geo, seed)
    ra = rule_arrays(mesh, rule)
    N, off, tot = mesh['N'], mesh['off'], mesh['tot']
    yy = np.repeat(np.arange(NY), N)
    jj = np.arange(tot) - off[yy]
    x, y = np.meshgrid(np.arange(BX_NEAR), np.arange(NY), indexing='ij')
    g = np.exp(-((x - BX_NEAR/2)**2 + (y - NY/2)**2)/(4*sig**2))*np.exp(1j*q0*x)
    qx = 2*np.pi*np.fft.fftfreq(BX_NEAR)[:, None]
    qy = 2*np.pi*np.fft.fftfreq(NY)[None, :]
    G = np.fft.fft2(g)
    Q1, Q2, W = band_proj(G, G, qx, qy, th)
    b1, b2 = np.fft.ifft2(Q1), np.fft.ifft2(Q2)
    nrm = math.sqrt((abs(b1)**2 + abs(b2)**2).sum())
    b1, b2 = b1/nrm, b2/nrm
    dq = 1e-5
    Wf = lambda a, b: float(W_only(np.array([[a]]), np.array([[b]]), th)[0, 0])
    vx = (Wf(q0 + dq, 0.0) - Wf(q0 - dq, 0.0))/(2*dq)
    p1, p2 = np.zeros(tot, complex), np.zeros(tot, complex)
    near = jj < BX_NEAR
    p1[near], p2[near] = b1[jj[near], yy[near]], b2[jj[near], yy[near]]
    target = N[NY//2] - BX_FAR/2
    T = int(round((target - BX_NEAR/2)/vx))
    step(mesh, ra, p1, p2, th, T)
    d = abs(p1)**2 + abs(p2)**2
    norm = d.sum()
    # ---- the scratch's lobe reading (far block, positive band, 4 sigma_q lobe): heading
    jr = N[yy] - 1 - jj
    far = jr < BX_FAR
    f1, f2 = np.zeros((BX_FAR, NY), complex), np.zeros((BX_FAR, NY), complex)
    xf = BX_FAR - 1 - jr[far]
    f1[xf, yy[far]], f2[xf, yy[far]] = p1[far], p2[far]
    in_far = d[far].sum()
    qxf = 2*np.pi*np.fft.fftfreq(BX_FAR)[:, None]
    F1, F2 = np.fft.fft2(f1)/math.sqrt(BX_FAR*NY), np.fft.fft2(f2)/math.sqrt(BX_FAR*NY)
    Q1, Q2, W = band_proj(F1, F2, qxf, qy, th)
    S = abs(Q1)**2 + abs(Q2)**2
    QX, QY = np.broadcast_arrays(qxf, qy)
    ipk = np.unravel_index(np.argmax(S), S.shape)
    sq = 1.5/(2*sig)
    dqx = (QX - QX[ipk] + np.pi) % (2*np.pi) - np.pi
    dqy = (QY - QY[ipk] + np.pi) % (2*np.pi) - np.pi
    lobe = (dqx**2 + dqy**2) < (4*sq)**2
    P_main = S[lobe].sum()
    mqx = QX[ipk] + (S[lobe]*dqx[lobe]).sum()/P_main
    mqy = QY[ipk] + (S[lobe]*dqy[lobe]).sum()/P_main
    head = math.atan2(mqy, mqx)
    # ---- transport reading over all regular parts (far block, then near block through the ring seam): kappa_tr
    WX = BX_FAR + BX_NEAR
    r1, r2 = np.zeros((WX, NY), complex), np.zeros((WX, NY), complex)
    r1[:BX_FAR], r2[:BX_FAR] = f1, f2
    r1[BX_FAR + jj[near], yy[near]], r2[BX_FAR + jj[near], yy[near]] = p1[near], p2[near]
    in_near = d[near].sum()
    qxr = 2*np.pi*np.fft.fftfreq(WX)[:, None]
    ux, uy = _vhat(qxr, qy, th)
    R1, R2 = np.fft.fft2(r1)/math.sqrt(WX*NY), np.fft.fft2(r2)/math.sqrt(WX*NY)
    Q1, Q2, W = band_proj(R1, R2, qxr, qy, th)
    Sp = abs(Q1)**2 + abs(Q2)**2
    Sm = abs(R1 - Q1)**2 + abs(R2 - Q2)**2
    Fx, Fy = ((Sp - Sm)*ux).sum(), ((Sp - Sm)*uy).sum()
    # ---- NEW: valley split of the same field, tapered over TAP cells at the block edges next to the sector and at the top and bottom rows
    win = _taper(WX, TAP)[:, None]*_taper(NY, TAP)[None, :]
    R1, R2 = np.fft.fft2(r1*win)/math.sqrt(WX*NY), np.fft.fft2(r2*win)/math.sqrt(WX*NY)
    Q1, Q2, W = band_proj(R1, R2, qxr, qy, th)
    Sp = abs(Q1)**2 + abs(Q2)**2
    Sm = abs(R1 - Q1)**2 + abs(R2 - Q2)**2
    gam = (np.abs(qxr) < np.pi/4) & (np.abs(qy) < np.pi/4)
    P_win = float(Sp.sum() + Sm.sum())
    P_out = float(Sp[~gam].sum() + Sm[~gam].sum())
    P_gam = float(Sp[gam].sum() + Sm[gam].sum())
    F_gam = math.hypot(((Sp - Sm)*ux)[gam].sum(), ((Sp - Sm)*uy)[gam].sum())
    res = dict(c=c, q=q0, th=th, arr=arrangement, rule=rule, nd=mesh['nd'], T=T, vx=vx, norm_err=abs(norm - 1), in_far=in_far, in_near=in_near,
               P_main=P_main, head=head, qmag=math.hypot(mqx, mqy), L_tr=1 - math.hypot(Fx, Fy), head_tr=math.atan2(Fy, Fx),
               neg_band=float(Sm.sum()), sig=sig, tot=tot, P_sector=1 - in_far - in_near, P_win=P_win, P_out=P_out, P_gam=P_gam,
               L_intra=P_gam - F_gam, P_taper=in_far + in_near - P_win)
    if valleys:        # POST-HOC reading (added after the registered runs were seen): the same tapered spectrum, split by valley
        Pk = Sp + Sm
        QX, QY = np.broadcast_arrays(qxr, qy)
        dd = lambda a, K: np.abs((a - K + np.pi) % (2*np.pi) - np.pi)
        box = lambda KX, KY: float(Pk[(dd(QX, KX) < np.pi/4) & (dd(QY, KY) < np.pi/4)].sum())
        h = np.pi/2
        res['valleys'] = dict(G=box(0, 0), Y=box(0, np.pi), X=box(np.pi, 0), M=box(np.pi, np.pi), H_fwd=box(h, h) + box(h, -h), H_back=box(-h, h) + box(-h, -h))
    return res


# ---------------------------------------------------------------------------- core scan (m2_posthoc.core_scan + the valley split; massive option)
def core_scan(rule, q, th=0.0, q_big=None):
    lam = 2*math.pi/q
    L = 0 if rule == 'reflect' else rule_block(rule)[2]
    NB = max(128, int(2**math.ceil(math.log2(4*lam))), int(2**math.ceil(math.log2(max(4*L, 1)))))
    sy = 3.0/q
    NY = 4*int(math.ceil(4*sy))
    mesh = build(2.0/NY, 'wall', dict(NY=NY, NB=NB, SEC=(0, NB)))
    assert mesh['nd'] == 1
    ra = rule_arrays(mesh, rule)
    N, off, tot = mesh['N'], mesh['off'], mesh['tot']
    yy = np.repeat(np.arange(NY), N)
    if th == 0.0:
        g = np.exp(-((yy - NY/4)**2)/(4*sy*sy) + 1j*q*yy)
        g /= math.sqrt(2*(np.abs(g)**2).sum())
        p1, p2 = g.astype(complex), 1j*g                                       # pure up-mover (as m2_posthoc)
        T = NY//4
        vy = 2.0
    else:                                                                      # massive: positive-band packet, uniform across the columns
        yr = np.arange(NY)
        g = np.exp(-((yr - NY/4)**2)/(4*sy*sy) + 1j*q*yr)[None, :]
        qyv = 2*np.pi*np.fft.fftfreq(NY)[None, :]
        G = np.fft.fft(g, axis=1)
        Q1, Q2, _W = band_proj(G, G, np.zeros((1, 1)), qyv, th)
        b1, b2 = np.fft.ifft(Q1, axis=1)[0], np.fft.ifft(Q2, axis=1)[0]
        Wf = lambda b: float(W_only(np.array([[0.0]]), np.array([[b]]), th)[0, 0])
        vy = (Wf(q + 1e-5) - Wf(q - 1e-5))/2e-5
        p1, p2 = b1[yy].astype(complex), b2[yy].astype(complex)
        nrm = math.sqrt((np.abs(p1)**2 + np.abs(p2)**2).sum())
        p1, p2 = p1/nrm, p2/nrm
        T = int(round((NY/2)/vy))
    step(mesh, ra, p1, p2, th, T)
    norm = float((np.abs(p1)**2 + np.abs(p2)**2).sum())
    m1, m2 = np.add.reduceat(p1, off[:-1])/N, np.add.reduceat(p2, off[:-1])/N
    P_coh = float((N*(np.abs(m1)**2 + np.abs(m2)**2)).sum())
    s1, s2 = p1 - m1[yy], p2 - m2[yy]                                          # scattered part: not uniform across the columns
    below = float((np.abs(p1[:off[NY//2]])**2 + np.abs(p2[:off[NY//2]])**2).sum())
    P_sc = 1 - P_coh
    tap = max(4, NY//16)
    old_tr = old_out = kx_out = w_tot = w_out = w_gam = w_gam_tr = w_gam_neg = 0.0
    for lo, hi in ((0, NY//2), (NY//2, NY)):                                   # the two regular blocks
        n = int(N[lo])
        b1, b2 = s1[off[lo]:off[hi]].reshape(hi - lo, n).T, s2[off[lo]:off[hi]].reshape(hi - lo, n).T
        qx, qy = 2*np.pi*np.fft.fftfreq(n)[:, None], 2*np.pi*np.fft.fftfreq(hi - lo)[None, :]
        _ux, uy = _vhat(qx, qy, th)
        gamma = (np.abs(qx) < math.pi/4) & (np.abs(qy) < math.pi/4)
        # (a) sim_tenflow's reading (sharp block edges)
        F1, F2 = np.fft.fft2(b1)/math.sqrt(b1.size), np.fft.fft2(b2)/math.sqrt(b1.size)
        Q1, Q2, W = band_proj(F1, F2, qx, qy, th)
        Sp = np.abs(Q1)**2 + np.abs(Q2)**2
        Sm = np.abs(F1 - Q1)**2 + np.abs(F2 - Q2)**2
        old_tr += float((Sp*(1 - uy) + Sm*(1 + uy)).sum())
        old_out += float(Sp[~gamma].sum() + Sm.sum())
        # (b) NEW row-by-row reading: Fourier transform along the row only (the ring has no edge): power at |q_x| > pi/4
        X1, X2 = np.fft.fft(b1, axis=0)/math.sqrt(n), np.fft.fft(b2, axis=0)/math.sqrt(n)
        kx_out += float(((np.abs(X1)**2 + np.abs(X2)**2)[np.abs(qx[:, 0]) > math.pi/4]).sum())
        # (c) NEW two-dimensional reading with the rows tapered at both ends of each block
        wy = _taper(hi - lo, tap)[None, :]
        F1, F2 = np.fft.fft2(b1*wy)/math.sqrt(b1.size), np.fft.fft2(b2*wy)/math.sqrt(b1.size)
        Q1, Q2, W = band_proj(F1, F2, qx, qy, th)
        Sp = np.abs(Q1)**2 + np.abs(Q2)**2
        Sm = np.abs(F1 - Q1)**2 + np.abs(F2 - Q2)**2
        w_tot += float(Sp.sum() + Sm.sum())
        w_out += float(Sp[~gamma].sum() + Sm[~gamma].sum())
        w_gam += float(Sp[gamma].sum() + Sm[gamma].sum())
        w_gam_neg += float(Sm[gamma].sum())
        w_gam_tr += float((Sp*(1 - uy) + Sm*(1 + uy))[gamma].sum())
    return dict(rule=rule, q=q, th=th, vy=vy, L=L, NB=NB, NY=NY, T=T, sy=sy, norm_err=abs(norm - 1), P_sc=P_sc, tot=tot, below=below,
                sigma_tot=P_sc*NB, sigma_tr_old=old_tr*NB, out_of_valley_old=old_out/max(P_sc, 1e-300),
                sigma_inter_x=kx_out*NB,                       # other valleys by the row-by-row reading (K_x = pi/2, pi)
                sigma_inter_2d=w_out*NB, sigma_gamma=w_gam*NB, sigma_gamma_tr=w_gam_tr*NB, sigma_gamma_neg=w_gam_neg*NB,
                sigma_taper=(P_sc - w_tot)*NB)                 # scattered part hidden by the row taper (near the starting row or the mesh ends)


def rest_residual(rule, th=0.2):
    """uniform positive-energy rest state (p1 = 1, p2 = 0) after one tick, against exp(-4 i th) x itself; small mesh with 3 column starts"""
    L = 0 if rule == 'reflect' else rule_block(rule)[2]
    NB = max(60, 2*L + 40)
    mesh = build(0.1, 'golden', dict(NY=40, NB=NB, SEC=(NB//3, 2*NB//3)))
    ra = rule_arrays(mesh, rule)
    p1, p2 = np.ones(mesh['tot'], complex), np.zeros(mesh['tot'], complex)
    ref = np.exp(-4j*th)*p1
    step(mesh, ra, p1, p2, th, 1)
    return float(max(np.abs(p1 - ref).max(), np.abs(p2).max())), mesh['nd']
