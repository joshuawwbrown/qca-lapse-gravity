"""COPY of sim_wilson_y/y_mesh.py (only change: f_tdlib is imported from this folder).  sim_wilson_y: the tick  Sy C Sy C G2y  Sx C Sx C G2x  as sparse matrices on sim_floor's mesh (f_tdlib.build, read-only).
State vector psi = (p1 of every cell, p2 of every cell)."""
import math, os, sys
import numpy as np
import scipy.linalg as sl
import scipy.sparse as sp
HERE = os.path.dirname(os.path.abspath(__file__))
import f_tdlib as TD


def seam_H(rule, fallback=False):
    """H on (children 0..L, parents 0..L-1): symmetric involution with H 1 = 1.  Returns H, info"""
    _s, name, L = rule.split('-')
    L = int(L)
    V, n, _x = TD.isometry(name, L)
    N = 2*L + 1
    H0 = np.zeros((N, N))
    H0[:L + 1, :L + 1], H0[:L + 1, L + 1:], H0[L + 1:, :L + 1] = np.outer(n, n), V, V.T
    one = np.ones(N)
    s = one + H0 @ one
    s *= math.sqrt(N)/np.linalg.norm(s)
    zz = TD.zigzag(L)
    v = s[zz]
    kap, idx, best = np.zeros(N - 1), np.arange(N - 1), (np.inf, None, None)
    if not fallback:
        for _ in range(400):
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
        kmax = float(np.abs(best[2]).max())
    else:
        e1 = s/np.linalg.norm(s)
        e2 = one - (one @ e1)*e1
        e2 /= np.linalg.norm(e2)
        cph, sph = (one @ e1)/np.linalg.norm(one), (one @ e2)/np.linalg.norm(one)
        Ez = np.eye(N) + (cph - 1)*(np.outer(e1, e1) + np.outer(e2, e2)) + sph*(np.outer(e2, e1) - np.outer(e1, e2))
        best, kmax = (float(np.abs(Ez @ s - one).max()), None, None), float('nan')
    H = Ez @ H0 @ Ez.T
    H = 0.5*(H + H.T)
    info = dict(L=L, solve_res=float(best[0]), kmax=kmax, s_dev=float(np.abs(s - one).max()), H0_one_dev=float(np.abs(H0 @ one - one).max()),
                sym=float(np.abs(H - H.T).max()), inv=float(np.abs(H @ H - np.eye(N)).max()), one=float(np.abs(H @ one - one).max()),
                H_minus_H0=float(np.abs(H - H0).max()))
    return H, info


def operators(mesh, rule, th, rx, ry, fallback=False):
    """returns (XH, YH): psi -> YH (XH psi) is one tick.  XH = Sx C Sx C G2x, YH = Sy C Sy C G2y"""
    tot = mesh['tot']
    I = sp.identity(tot, format='csr', dtype=complex)
    Z = sp.csr_matrix((tot, tot), dtype=complex)
    ar = np.arange(tot)
    one = np.ones(tot, complex)
    blk = lambda a, b, c, d: sp.bmat([[a, b], [c, d]], format='csr')
    perm = lambda src: sp.csr_matrix((one, (ar, src)), shape=(tot, tot))          # new[i] = old[src[i]]
    C = sp.diags(np.concatenate([np.exp(-1j*th)*one, np.exp(1j*th)*one]), format='csr')
    Tx, Txi = blk(I, I, I, -I), 0.5*blk(I, I, I, -I)
    Ty, Tyi = blk(I, -1j*I, I, 1j*I), 0.5*blk(I, I, 1j*I, -1j*I)
    PL, PR = perm(mesh['left']), perm(mesh['right'])
    Sx = Txi @ blk(PL, Z, Z, PR) @ Tx
    # ---- y shift: base step (walls and the inserted cell reflect) then the splice block (as splice.c)
    up, down = mesh['up'], mesh['down']
    r, c = [], []
    hd, hu = down >= 0, up >= 0
    r += [ar[hd], ar[~hd], tot + ar[hu], tot + ar[~hu]]
    c += [down[hd], tot + ar[~hd], tot + up[hu], ar[~hu]]
    r, c = np.concatenate(r), np.concatenate(c)
    Base = sp.csr_matrix((np.ones(len(r), complex), (r, c)), shape=(2*tot, 2*tot))
    ra = TD.rule_arrays(mesh, rule)
    bs, nc, nblk = ra['bs'], ra['nc'], ra['nblk']
    Fb = sp.identity(2*tot, format='lil', dtype=complex)
    slots_all = []
    if nblk:
        F = np.zeros((bs, bs))
        for i in range(bs):
            for m in range(ra['rowptr'][i], ra['rowptr'][i + 1]):
                F[i, ra['colidx'][m]] = ra['vals'][m]
        for k in range(nblk):
            ix = ra['idx'][k*bs:(k + 1)*bs]
            sl_ = np.concatenate([ix[:nc], tot + ix[nc:]])
            Fb[np.ix_(sl_, sl_)] = F
            slots_all.append(ix)
    Sy = Tyi @ Fb.tocsr() @ Base @ Ty
    XS, YS = Sx @ C @ Sx @ C, Sy @ C @ Sy @ C
    cr, sr = math.cos(rx), math.sin(rx)
    if rx != 0.0:
        R = sp.diags(np.concatenate([np.exp(1j*rx)*one, np.exp(-1j*rx)*one]), format='csr')
        Ri = R.conj()
        Lp, Lm = Txi @ blk(PL, Z, Z, I) @ Tx, Txi @ blk(PR, Z, Z, I) @ Tx
        XS = XS @ (Lp @ R @ Lm @ Ri) @ (Lm @ R @ Lp @ Ri)
    if ry != 0.0:
        cy, sy = math.cos(ry), math.sin(ry)
        Hm = seam_H(rule, fallback)[0] if nblk else None
        inblk_child, inblk_par = np.zeros(tot, bool), np.zeros(tot, bool)
        for ix in slots_all:
            inblk_child[ix[:nc]] = True
            inblk_par[ix[nc:]] = True

        def bond(kind):
            """'up': swap a(up(i)) <-> b(i); block on (a children, b parents).  'dn': swap b(up(i)) <-> a(i); block on (b children, a parents)"""
            oa, ob = (0, tot) if kind == 'up' else (tot, 0)       # offset of the species carried by the upper cell / by the lower cell
            rr, cc, vv = [], [], []
            reg = hu & ~inblk_par
            assert not inblk_child[up[reg]].any()
            rr += [oa + up[reg], ob + ar[reg]]; cc += [ob + ar[reg], oa + up[reg]]
            lone_low = ~hu                                        # top row: the lower-cell species has no partner above
            lone_up = ~hd & ~inblk_child                          # bottom row: the upper-cell species has no partner below
            rr += [ob + ar[lone_low], oa + ar[lone_up]]; cc += [ob + ar[lone_low], oa + ar[lone_up]]
            rr, cc = np.concatenate(rr), np.concatenate(cc)
            B = sp.csr_matrix((np.ones(len(rr), complex), (rr, cc)), shape=(2*tot, 2*tot)).tolil()
            for ix in slots_all:
                sl_ = np.concatenate([oa + ix[:nc], ob + ix[nc:]])
                B[np.ix_(sl_, sl_)] = Hm
            return B.tocsr()
        Xs = blk(Z, I, I, Z)
        I2 = sp.identity(2*tot, format='csr', dtype=complex)
        Ri = cy*I2 - 1j*sy*Xs
        G2y = (cy*I2 + 1j*sy*bond('up')) @ Ri @ (cy*I2 + 1j*sy*bond('dn')) @ Ri
        YS = YS @ (Tyi @ G2y @ Ty)
    for M in (XS, YS):
        M.eliminate_zeros()
        M.sort_indices()
    return XS, YS


def evolve(XH, YH, psi, T):
    for _ in range(T):
        psi = YH @ (XH @ psi)
    return psi
