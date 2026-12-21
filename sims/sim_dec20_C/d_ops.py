"""D: one column start that moves by one row.  Mesh A (start at row ys) and mesh B (start at row ys - 1) on ONE set of slots: B's cells;
in A the extra slot of row ys - 1 (column ins) is a spare with no links.  The tick Sy C Sy C G2y Sx C Sx C G2x is kept as a list of factors
(construction of sim_wilson_y/y_mesh.operators, copied); the mesh-dependent ones are interpolated O(s) = O_A (O_A^+ O_B)^s."""
import math
import numpy as np
import scipy.linalg as sl
import scipy.sparse as sp
import f_tdlib as TD
import y_mesh as YM


def build(NY, NB, r, ins, spare=False):
    """rows 0..r-2: NB slots; rows r-1..: NB + 1 slots if spare (row r-1's slot `ins` is the spare) else rows r..: NB + 1.  Column start (core) at (r, ins).
    With spare=True the slot layout is that of build(NY, NB, r - 1, ins)."""
    first_wide = r - 1 if spare else r
    n = np.array([NB + (y >= first_wide) for y in range(NY)])
    off = np.concatenate([[0], np.cumsum(n)])
    tot = int(off[-1])
    live = [np.arange(n[y]) for y in range(NY)]
    if spare:
        live[r - 1] = np.delete(np.arange(n[r - 1]), ins)
    left, right = np.arange(tot), np.arange(tot)
    down, up = np.full(tot, -1, np.int64), np.full(tot, -1, np.int64)
    for y in range(NY):
        c = off[y] + live[y]
        left[c], right[c] = np.roll(c, 1), np.roll(c, -1)
        if y + 1 < NY:
            a, b = off[y] + live[y], off[y + 1] + live[y + 1]
            if len(b) == len(a):
                up[a], down[b] = b, a
            else:
                assert len(b) == len(a) + 1 and y + 1 == r
                j = np.arange(len(a))
                bb = b[j + (j >= ins)]
                up[a], down[bb] = bb, a
    spare_idx = int(off[r - 1] + ins) if spare else None
    return dict(NY=NY, NB=NB, n=n, off=off, tot=tot, left=left, right=right, down=down, up=up, r=r, ins=ins, live=live, spare=spare_idx)


def block_idx(mesh, L):
    k0, r, ins, off = L//2, mesh['r'], mesh['ins'], mesh['off']
    ch, pa = mesh['live'][r], mesh['live'][r - 1]
    return np.array([off[r] + ch[(ins - k0 + i) % len(ch)] for i in range(L + 1)] + [off[r - 1] + pa[(ins - k0 + j) % len(pa)] for j in range(L)])


def factors(mesh, rule, th, rx, ry):
    """ordered list (first applied first) of (name, sparse matrix, mesh_dependent)"""
    tot = mesh['tot']
    I = sp.identity(tot, format='csr', dtype=complex)
    Z = sp.csr_matrix((tot, tot), dtype=complex)
    ar = np.arange(tot)
    one = np.ones(tot, complex)
    blk = lambda a, b, c, d: sp.bmat([[a, b], [c, d]], format='csr')
    perm = lambda src: sp.csr_matrix((one, (ar, src)), shape=(tot, tot))
    C = sp.diags(np.concatenate([np.exp(-1j*th)*one, np.exp(1j*th)*one]), format='csr')
    Tx, Txi = blk(I, I, I, -I), 0.5*blk(I, I, I, -I)
    Ty, Tyi = blk(I, -1j*I, I, 1j*I), 0.5*blk(I, I, 1j*I, -1j*I)
    PL, PR = perm(mesh['left']), perm(mesh['right'])
    Sx = Txi @ blk(PL, Z, Z, PR) @ Tx
    up, down = mesh['up'], mesh['down']
    hd, hu = down >= 0, up >= 0
    r_ = np.concatenate([ar[hd], ar[~hd], tot + ar[hu], tot + ar[~hu]])
    c_ = np.concatenate([down[hd], tot + ar[~hd], tot + up[hu], ar[~hu]])
    Base = sp.csr_matrix((np.ones(len(r_), complex), (r_, c_)), shape=(2*tot, 2*tot))
    J, _x, L = TD.rule_block(rule)
    F = J @ TD.base_slots(L).T
    ix = block_idx(mesh, L)
    nc = L + 1
    Fb = sp.identity(2*tot, format='lil', dtype=complex)
    sl_ = np.concatenate([ix[:nc], tot + ix[nc:]])
    Fb[np.ix_(sl_, sl_)] = F
    Sy = Tyi @ Fb.tocsr() @ Base @ Ty
    out = []
    if rx != 0.0:
        Rm = sp.diags(np.concatenate([np.exp(1j*rx)*one, np.exp(-1j*rx)*one]), format='csr')
        Ri = Rm.conj()
        Lp, Lm = Txi @ blk(PL, Z, Z, I) @ Tx, Txi @ blk(PR, Z, Z, I) @ Tx
        out += [('Ri', Ri, 0), ('Lp', Lp, 1), ('R', Rm, 0), ('Lm', Lm, 1), ('Ri', Ri, 0), ('Lm', Lm, 1), ('R', Rm, 0), ('Lp', Lp, 1)]
    out += [('C', C, 0), ('Sx', Sx, 1), ('C', C, 0), ('Sx', Sx, 1)]
    if ry != 0.0:
        cy, sy = math.cos(ry), math.sin(ry)
        Hm = YM.seam_H(rule)[0]
        inblk_child, inblk_par = np.zeros(tot, bool), np.zeros(tot, bool)
        inblk_child[ix[:nc]] = True
        inblk_par[ix[nc:]] = True

        def bond(kind):
            oa, ob = (0, tot) if kind == 'up' else (tot, 0)
            reg = hu & ~inblk_par
            assert not inblk_child[up[reg]].any()
            lone_low, lone_up = ~hu, ~hd & ~inblk_child
            rr = np.concatenate([oa + up[reg], ob + ar[reg], ob + ar[lone_low], oa + ar[lone_up]])
            cc = np.concatenate([ob + ar[reg], oa + up[reg], ob + ar[lone_low], oa + ar[lone_up]])
            B = sp.csr_matrix((np.ones(len(rr), complex), (rr, cc)), shape=(2*tot, 2*tot)).tolil()
            s2 = np.concatenate([oa + ix[:nc], ob + ix[nc:]])
            B[np.ix_(s2, s2)] = Hm
            return B.tocsr()
        Xs = blk(Z, I, I, Z)
        I2 = sp.identity(2*tot, format='csr', dtype=complex)
        Rm2 = cy*I2 - 1j*sy*Xs
        out += [('Ty', Ty, 0), ('Rm', Rm2, 0), ('Gdn', cy*I2 + 1j*sy*bond('dn'), 1), ('Rm', Rm2, 0), ('Gup', cy*I2 + 1j*sy*bond('up'), 1), ('Tyi', Tyi, 0)]
    out += [('C', C, 0), ('Sy', Sy, 1), ('C', C, 0), ('Sy', Sy, 1)]
    return out


def product(fs):
    U = fs[0][1]
    for _n, M, _d in fs[1:]:
        U = M @ U
    U = U.tocsr()
    U.eliminate_zeros()
    return U


class Ramp:
    """tick(s) on a state vector; s = 0 gives mesh A, s = 1 mesh B"""
    def __init__(self, fA, fB):
        assert [f[0] for f in fA] == [f[0] for f in fB]
        self.steps, cache, self.support, self.unit = [], {}, 0, 0.0
        for (name, MA, dep), (_n, MB, _d) in zip(fA, fB):
            if not dep:
                self.steps.append((MA.tocsr(), None))
                continue
            if name not in cache:
                W = (MA.conj().T @ MB).tocsr()
                D = (W - sp.identity(W.shape[0], format='csr')).tocoo()
                big = np.abs(D.data) > 1e-13
                S = np.unique(np.concatenate([D.row[big], D.col[big]]))
                Wd = W[S][:, S].toarray()
                self.unit = max(self.unit, float(np.abs(Wd.conj().T @ Wd - np.eye(len(S))).max()))
                Tm, Zm = sl.schur(Wd, output='complex')
                ang = np.angle(np.diag(Tm))
                ang[ang < -math.pi + 1e-9] = math.pi                      # eigenvalue -1 -> exp(+i pi s)
                offd = float(np.abs(Tm - np.diag(np.diag(Tm))).max())
                cache[name] = (S, Zm, ang, offd)
                self.support = max(self.support, len(S))
                self.unit = max(self.unit, offd)
            self.steps.append((MA.tocsr(), cache[name]))
        self.cache = cache

    def tick(self, psi, s):
        for M, c in self.steps:
            if c is not None and s != 0.0:
                S, Zm, ang, _o = c
                v = psi[S]
                psi = psi.copy()
                psi[S] = Zm @ (np.exp(1j*s*ang)*(Zm.conj().T @ v))
            psi = M @ psi
        return psi


def windows(M, E_cut, sig_E=0.02, Ng=1 << 14):
    """coefficients a[name][t], t = 0..M, with <w(E)> = a_0 C(0) + 2 Re sum_t a_t C(t),  C(t) = <psi|U^t|psi> = sum_E p_E exp(-i E t)"""
    E = -math.pi + 2*math.pi*np.arange(Ng)/Ng
    fn = dict(high=(np.abs(E) > E_cut).astype(float), neg=((E < 0) & (E > -E_cut)).astype(float), lowpos=((E >= 0) & (E < E_cut)).astype(float), energy=np.abs(E), one=np.ones(Ng))
    t = np.arange(M + 1)
    out = {}
    for k, w in fn.items():
        a = (w[None, :]*np.exp(1j*np.outer(t, E))).sum(1)/Ng               # w(E) = sum_t a_t exp(-i E t)
        out[k] = a*np.exp(-0.5*(sig_E*t)**2)
    return out


def read(U, psi, win, M):
    C = np.empty(M + 1, complex)
    phi = psi.copy()
    C[0] = np.vdot(psi, phi)
    for t in range(1, M + 1):
        phi = U @ phi
        C[t] = np.vdot(psi, phi)
    return {k: float((a[0]*C[0]).real + 2*(a[1:]*C[1:]).real.sum()) for k, a in win.items()}


def kx_share(mesh, psi):
    """probability at |k_x| >= pi/4, Fourier transform along every row ring (live cells)"""
    tot, s = mesh['tot'], 0.0
    for y in range(mesh['NY']):
        c = mesh['off'][y] + mesh['live'][y]
        k = 2*np.pi*np.fft.fftfreq(len(c))
        for comp in (psi[c], psi[tot + c]):
            P = np.abs(np.fft.fft(comp))**2/len(c)
            s += float(P[np.abs(k) >= math.pi/4].sum())
    return s
