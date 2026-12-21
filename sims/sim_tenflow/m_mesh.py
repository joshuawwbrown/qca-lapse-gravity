"""2D graded mesh for Plan M: builder (the critique scratch's mesh, same dislocation positions), local start rules, C stepper,
and the two loss readings.  bloch / band_proj are the scratch's (critique_scratch/chk_mesh2.py), unchanged.

Mesh: row y is a ring of N(y) = NB + floor(c y) cells; each extra cell starts a new column inside the sector SEC.
Rules at a column start (core cell cs has no lower neighbour):
  'reflect'  cs turns its own down-mover into its up-mover (scratch).
  'Y'        the column to the left splits in two: parent p below, children c1 (old column) and cs (new).  Up-mover of p goes
             to (c1 + cs)/sqrt2, the symmetric down-mode goes to p, the antisymmetric one is reflected (sign as in 'reflect').
  'T<L>'     taper: the first L cells of the new column are fractional cells of length l_n = s_n^2, s_n = sin^2(pi n / (2(L+1))).
             Row direction: all-pass side slot (see mesh.c), steady amplitude s_n.  Column direction: the link between
             amplitudes s_n and s_(n+1) is a partial reflector that maps (s_n, s_(n+1)) to (s_(n+1), s_n); the lowest is 'reflect'.
"""
import ctypes
import math
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
_lib = ctypes.CDLL(os.path.join(HERE, 'libmesh.so'))
_P = np.ctypeslib.ndpointer
_lib.mesh_run.argtypes = [ctypes.c_long, ctypes.c_long, ctypes.c_double, _P(np.complex128), _P(np.complex128),
                          _P(np.int64), _P(np.int64), _P(np.int64), _P(np.int64),
                          ctypes.c_long, _P(np.int64), ctypes.c_long, _P(np.int64), _P(np.float64),
                          ctypes.c_long, _P(np.int64), _P(np.float64), ctypes.c_long, ctypes.c_long, _P(np.int64), _P(np.float64),
                          _P(np.complex128), _P(np.complex128)]
_lib.mesh_run.restype = None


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


def taper_s(L):
    return [math.sin(math.pi*n/(2*(L + 1)))**2 for n in range(1, L + 1)] + [1.0]


def splice_matrix(Mw, rest):
    """POST-HOC rule 'W<M>' (wide splice): the M columns around the new one are re-divided into M + 1 at the starting row.
    Up-movers: isometry V (M -> M + 1), the orthonormalised linear interpolation onto child positions i - w(i/M),
    w(u) = u - sin(2 pi u)/(2 pi) (no step at the edges of the block).  Down-movers: V^T; the one down-mode V^T cannot carry
    is reflected upwards.  'W<M>r': followed by the smallest rotation that makes the uniform rest state exact.
    Returned: real (2M+1) x (2M+1) matrix on the base step's slots (na[children], nb[parents])."""
    import scipy.linalg as sl
    k0 = Mw//2
    i = np.arange(Mw + 1)
    u = i/Mw
    x = i - (u - np.sin(2*np.pi*u)/(2*np.pi))
    A = np.maximum(0.0, 1 - np.abs(x[:, None] - np.arange(Mw)[None, :]))
    V = A @ sl.fractional_matrix_power(A.T @ A, -0.5).real
    n = sl.null_space(V.T)[:, 0]
    J = np.zeros((2*Mw + 1, 2*Mw + 1))                         # inputs (a_parents, b_children) -> outputs (na_children, nb_parents)
    J[:Mw + 1, :Mw], J[:Mw + 1, Mw:], J[Mw + 1:, Mw:] = V, np.outer(n, n), V.T
    if rest:
        r0, r1 = J @ np.ones(2*Mw + 1), np.ones(2*Mw + 1)
        e1 = r0/np.linalg.norm(r0)
        e2 = r1 - (r1 @ e1)*e1
        if np.linalg.norm(e2) > 1e-14:
            e2 /= np.linalg.norm(e2)
            cph, sph = (r1 @ e1)/np.linalg.norm(r1), (r1 @ e2)/np.linalg.norm(r1)
            H = np.eye(2*Mw + 1) + (cph - 1)*(np.outer(e1, e1) + np.outer(e2, e2)) + sph*(np.outer(e2, e1) - np.outer(e1, e2))
            J = H @ J
    B = np.zeros((2*Mw + 1, 2*Mw + 1))                         # base slots = B x inputs
    for c in range(Mw + 1):
        B[c, Mw + k0 if c == k0 else (c if c < k0 else c - 1)] = 1.0
    for j in range(Mw):
        B[Mw + 1 + j, Mw + (j if j < k0 else j + 1)] = 1.0
    assert np.abs(J @ J.T - np.eye(2*Mw + 1)).max() < 1e-10 and np.abs(B @ B.T - np.eye(2*Mw + 1)).max() < 1e-12
    return J @ B.T


def rule_arrays(mesh, rule):
    """fix-up lists for mesh.c and the rest-state amplitude of every cell"""
    y3, yr_i, yr_c, xr_i, xr_c, yd_i, yd_m = [], [], [], [], [], [], []
    amp = np.ones(mesh['tot'])
    if rule == 'Y':
        for cs in mesh['cores']:
            c1 = int(mesh['left'][cs])
            y3 += [c1, cs, int(mesh['down'][c1])]
    elif rule.startswith('T'):
        s = taper_s(int(rule[1:]))
        for cs in mesh['cores']:
            cell = cs
            for n in range(len(s) - 1):
                sn, sn1 = s[n], s[n + 1]
                amp[cell] = sn
                xr_i += [cell, int(mesh['right'][cell]), int(mesh['left'][cell])]
                xr_c += [(1 - sn*sn)/(1 + sn*sn), 2*sn/(1 + sn*sn)]            # cos eta, sin eta; tan(eta/2) = s_n
                nxt = int(mesh['up'][cell])
                if nxt < 0:
                    break
                yr_i += [nxt, cell]
                yr_c += [2*sn*sn1/(sn*sn + sn1*sn1), (sn1*sn1 - sn*sn)/(sn*sn + sn1*sn1)]   # cos delta, sin delta
                cell = nxt
    elif rule.startswith('W'):                                  # POST-HOC rule (added after the registered runs)
        rest = rule.endswith('r')
        Mw = int(rule[1:-1] if rest else rule[1:])
        F = splice_matrix(Mw, rest)
        k0 = Mw//2
        for cs in mesh['cores']:
            y = int(np.searchsorted(mesh['off'], cs, side='right') - 1)
            o1, n1, o0, n0 = int(mesh['off'][y]), int(mesh['N'][y]), int(mesh['off'][y - 1]), int(mesh['N'][y - 1])
            ins = cs - o1
            yd_i += [o1 + (ins - k0 + i) % n1 for i in range(Mw + 1)] + [o0 + (ins - k0 + j) % n0 for j in range(Mw)]
            yd_m.append(F)
    elif rule != 'reflect':
        raise ValueError(rule)
    a = lambda x, t: np.ascontiguousarray(np.array(x, dtype=t))
    return dict(y3=a(y3 or [0], np.int64), n3=len(y3)//3, yr_i=a(yr_i or [0], np.int64), yr_c=a(yr_c or [0.0], np.float64), nyr=len(yr_i)//2,
                xr_i=a(xr_i or [0], np.int64), xr_c=a(xr_c or [0.0], np.float64), nxr=len(xr_i)//3, amp=amp,
                nblk=len(yd_m), bs=(yd_m[0].shape[0] if yd_m else 1), yd_i=a(yd_i or [0], np.int64),
                yd_m=np.ascontiguousarray(np.array(yd_m if yd_m else [[[1.0]]], dtype=np.float64)))


def step(mesh, ra, p1, p2, th, T):
    na, nb = np.empty(mesh['tot'], complex), np.empty(mesh['tot'], complex)
    _lib.mesh_run(mesh['tot'], T, th, p1, p2, mesh['left'], mesh['right'], mesh['down'], mesh['up'],
                  ra['n3'], ra['y3'], ra['nyr'], ra['yr_i'], ra['yr_c'], ra['nxr'], ra['xr_i'], ra['xr_c'],
                  ra['nblk'], ra['bs'], ra['yd_i'], ra['yd_m'], na, nb)


# ---------------------------------------------------------------------------- the scratch's Bloch tools (unchanged)
def bloch(qx, qy, th):
    """one-tick 2x2 matrix on (p1, p2) for plane wave exp(i(qx x + qy y)); arrays broadcast"""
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
    """project Fourier amplitudes on the eigenvector with eigenvalue exp(-i W), W in (0, pi)"""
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


# ---------------------------------------------------------------------------- one run
def run(c, q0, th, arrangement, rule, geo, seed=0, keep=False):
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
    # ---- (1) the scratch's analysis: far block only, positive band, 4 sigma_q lobe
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
    # ---- (2) transport reading: all regular parts (far block, then near block; one regular lattice through the ring seam)
    WX = BX_FAR + BX_NEAR
    r1, r2 = np.zeros((WX, NY), complex), np.zeros((WX, NY), complex)
    r1[:BX_FAR], r2[:BX_FAR] = f1, f2
    r1[BX_FAR + jj[near], yy[near]], r2[BX_FAR + jj[near], yy[near]] = p1[near], p2[near]
    in_near = d[near].sum()
    qxr = 2*np.pi*np.fft.fftfreq(WX)[:, None]
    R1, R2 = np.fft.fft2(r1)/math.sqrt(WX*NY), np.fft.fft2(r2)/math.sqrt(WX*NY)
    Q1, Q2, W = band_proj(R1, R2, qxr, qy, th)
    Sp = abs(Q1)**2 + abs(Q2)**2
    Sm = abs(R1 - Q1)**2 + abs(R2 - Q2)**2
    h = 1e-4
    gx = (W_only(qxr + h, qy, th) - W_only(qxr - h, qy, th))/(2*h)
    gy = (W_only(qxr, qy + h, th) - W_only(qxr, qy - h, th))/(2*h)
    gn = np.hypot(gx, gy)
    ok = gn > 1e-6
    ux, uy = np.where(ok, gx/np.where(ok, gn, 1), 0.0), np.where(ok, gy/np.where(ok, gn, 1), 0.0)
    Fx, Fy = ((Sp - Sm)*ux).sum(), ((Sp - Sm)*uy).sum()
    res = dict(c=c, q=q0, th=th, arr=arrangement, rule=rule, nd=mesh['nd'], T=T, vx=vx, norm_err=abs(norm - 1), in_far=in_far, in_near=in_near,
               P_main=P_main, head=head, qmag=math.hypot(mqx, mqy), L_tr=1 - math.hypot(Fx, Fy), head_tr=math.atan2(Fy, Fx),
               neg_band=float(Sm.sum()), sig=sig, n_frac=int(ra['nxr']), tot=tot)
    if keep:
        res['_S'] = np.fft.fftshift(Sp + Sm)
        res['_d'] = (abs(r1)**2 + abs(r2)**2)
    return res


def rest_residual(rule, th=0.2):
    """uniform positive-energy rest state (p1 = rest amplitude, p2 = 0) after one tick, against exp(-4 i th) x itself"""
    geo = dict(NY=40, NB=60, SEC=(20, 40))
    mesh = build(0.1, 'golden', geo)
    ra = rule_arrays(mesh, rule)
    p1, p2 = ra['amp'].astype(complex), np.zeros(mesh['tot'], complex)
    ref = np.exp(-4j*th)*p1
    step(mesh, ra, p1, p2, th, 1)
    return float(max(np.abs(p1 - ref).max(), np.abs(p2).max())), mesh['nd']
