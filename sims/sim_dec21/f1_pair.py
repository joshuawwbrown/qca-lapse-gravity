"""F1, part 2: bound pair with different bond forms; exact condition down to th = 1e-4 on lines of fixed binding fraction.
usage: f1_pair.py wilson | twisted | control    -> results/f1_rows_<arg>.json (+ log on stdout); f1_report.py prints the tables.
Pre-registration: prereg_f1.py."""
import json, math, os, sys, time
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spl
import bandlib as B
import prereg_f1 as PR
from common import RES

kind = sys.argv[1]
out = dict(kind=kind, rows=[], checks={})
t00 = time.time()


class ZthBond(B.Bond):
    """Z_n rebuilt at the current coin angle (a bond rule that knows th); exact null vector at every th for the even band"""
    def __init__(self, n):
        self.kind, self.n, self.cache = 'Zth', n, {}

    def vectors(self, tick, th, K, p, wts):
        if th not in self.cache:
            self.cache[th] = B.Z_bond(tick, self.n, th, tol=1e-12)[0]
        return self.cache[th].vectors(tick, th, K, p, wts)


def ring_tick(tk, th, K, Phi, M, vec):
    """sparse two-walker tick on a ring of M relative positions (c1_pair.py's construction), bond 1 + (e^{iPhi} - 1)|vec><vec| after G and one C"""
    I = sp.identity(M, format='csr', dtype=complex)
    j = np.arange(M)
    up = sp.csr_matrix((np.ones(M, complex), ((j + 1) % M, j)), shape=(M, M))
    dn = up.T.tocsr()
    I2 = sp.identity(2, format='csr', dtype=complex)
    one = lambda m: sp.kron(sp.kron(sp.csr_matrix(m), sp.csr_matrix(m)), I, format='csr')
    Pa, Pb = sp.csr_matrix(np.diag([1.0 + 0j, 0])), sp.csr_matrix(np.diag([0, 1.0 + 0j]))

    def move(w, comp, d):
        Pc, Po = (Pa, Pb) if comp == 'a' else (Pb, Pa)
        sh = (up if d > 0 else dn) if w == 1 else (dn if d > 0 else up)
        ph = np.exp(-0.5j*K*d)
        if w == 1:
            return sp.kron(sp.kron(Pc, I2), ph*sh, format='csr') + sp.kron(sp.kron(Po, I2), I, format='csr')
        return sp.kron(sp.kron(I2, Pc), ph*sh, format='csr') + sp.kron(sp.kron(I2, Po), I, format='csr')
    Sx = move(1, 'a', 1) @ move(1, 'b', -1) @ move(2, 'a', 1) @ move(2, 'b', -1)
    ax = 'x' if tk.kind == 'wilson' else 'y'
    Rr, Ri = one(B.rot(ax, -tk.rho)), one(B.rot(ax, tk.rho))
    G = sp.identity(4*M, format='csr', dtype=complex)
    for d1, d2 in ((1, -1), (-1, 1)):
        G = move(1, 'a', d2) @ move(2, 'a', d2) @ Rr @ move(1, 'a', d1) @ move(2, 'a', d1) @ Ri @ G
    C = one(B.rot('x', th))
    v = sp.csr_matrix(vec.reshape(-1, 1))
    Bm = sp.identity(4*M, format='csr', dtype=complex) + (np.exp(1j*Phi) - 1)*(v @ v.conj().T)
    return (C @ C @ Sx @ C @ Sx @ Bm @ C @ G).tocsc()


def ring_beta(tk, bond, th, Phi, M, E_guess):
    vec = np.zeros((4, M), complex)
    for r, c in zip(bond.rs, bond.coeff):
        vec[:, r % M] = c
    Wt = ring_tick(tk, th, 0.0, Phi, M, vec.reshape(-1))
    ev, v = spl.eigs(Wt, k=1, sigma=np.exp(-1j*E_guess), tol=1e-13)
    v = v[:, 0].reshape(4, M)
    tail = float((np.abs(v[:, M//2 - 2:M//2 + 2])**2).sum()/(np.abs(v)**2).sum())
    return float(-np.angle(ev[0])), tail


def run(label, tk, bond, thetas, betas, extra=None):
    P = B.Pair(tk, bond)
    for beta in betas:
        for th in thetas:
            t, err = time.time(), ''
            try:
                r = P.row(th, beta=beta)
            except (TypeError, ValueError) as e:                     # a line can end where the bond cannot bind that strongly
                r, err = None, repr(e)
            if r is None:
                print(f"   {label:10s} beta {beta:<6g} th {th:<9g}: no solution ({err})", flush=True)
                out['rows'].append(dict(bond=label, th=th, beta=beta, none=True))
                continue
            r.update(bond=label, line='beta')
            out['rows'].append(r)
            print(f"   {label:10s} beta {beta:<6g} th {th:<9g}: Phi {r['Phi']:.4f}  (W/w1 - 1)/beta {r['dW']:+.4e}  (I - 1)/beta {r['dI']:+.4e}  (R - 1)/beta {r['dR']:+.4e}  "
                  f"v_odd {r['v_odd']:+.2e}  herm {r['herm']:.0e}  [{time.time() - t:.1f} s]", flush=True)


if kind == 'control':
    tk = B.Tick('comp')
    print("== control: sim_composite's tick (one coin, one hop per step, no gadget), contact on opposite movers ==", flush=True)
    P = B.Pair(tk, B.Bond('contact'))
    chk = []
    for m, ref in PR.CHECK_COMPOSITE:
        b = P.beta_of_phi(0.6, m)
        chk.append(dict(m=m, ratio=1 - b, stored=ref))
        print(f"   code check, Phi 0.6 m {m}: E_b/2m = {1 - b:.6f} (sim_composite l1.txt {ref})", flush=True)
    out['checks']['composite'] = chk
    for m in (0.2, 0.1, 0.05, 0.025):                                # sim_composite's own points (fixed Phi), for its R
        r = P.row(m, Phi=0.6)
        r.update(bond='contact', line='Phi')
        out['rows'].append(r)
        print(f"   Phi 0.6 m {m}: beta {r['beta']:.5f}  R = {r['R']:.5f}  (R - 1)/beta {r['dR']:+.4e}", flush=True)
    run('contact', tk, B.Bond('contact'), PR.THETAS, PR.BETAS)
else:
    tk = B.Tick('c1', kind, PR.RHO)
    print(f"== {kind} gadget (rho {PR.RHO}), tick C C Sx C Sx [bond] C G ==", flush=True)
    P = B.Pair(tk, B.Bond('contact'))
    chk = []
    for k2, th, Phi, ref, tol in PR.CHECK_BETA:
        if k2 == kind:
            b = P.beta_of_phi(Phi, th)
            chk.append(dict(th=th, Phi=Phi, beta=b, stored=ref, tol=tol))
            print(f"   code check, contact th {th} Phi {Phi}: beta = {b:.5e} (critique {ref:.4e})", flush=True)
    out['checks']['beta'] = chk
    if kind == 'wilson':
        r = P.row(1e-3, Phi=0.6)
        out['checks']['contact_R'] = r
        print(f"   code check, contact th 1e-3 Phi 0.6: (R - 1)/beta = {r['dR']:+.3f} (critique {PR.CHECK_CONTACT_R[0]})", flush=True)
    Z2 = B.Z_bond(tk, 2)[0]
    PZ = B.Pair(tk, Z2)
    ring = []
    for beta in PR.BETAS:                                            # exact condition against a sparse ring with the same real-space bond vector
        Phi = PZ.phi_of_beta(beta, 0.05)
        Er, tail = ring_beta(tk, Z2, 0.05, Phi, 3072, PZ.thr(0.05)*(1 - beta))
        ring.append(dict(beta=beta, Phi=Phi, beta_ring=1 - Er/PZ.thr(0.05), tail=tail))
        print(f"   code check, Z_2 th 0.05 Phi {Phi:.5f}: beta = {beta} (exact condition), {ring[-1]['beta_ring']:.7f} (ring of 3072, tail {tail:.0e})", flush=True)
    out['checks']['ring'] = ring
    r1, r2 = PZ.row(1e-4, beta=0.002), B.Pair(tk, Z2, N=8000).row(1e-4, beta=0.002)
    out['checks']['quadrature'] = dict(Na=r1['dR'], Nb=r2['dR'], dIa=r1['dI'], dIb=r2['dI'], dWa=r1['dW'], dWb=r2['dW'])
    print(f"   quadrature, Z_2 th 1e-4 beta 0.002: (R - 1)/beta = {r1['dR']:+.6e} (4000 nodes), {r2['dR']:+.6e} (8000);  (I - 1)/beta {r1['dI']:+.3e}, {r2['dI']:+.3e}", flush=True)
    TH = PR.THETAS
    run('contact', tk, B.Bond('contact'), TH, PR.BETAS)
    run('Z_2', tk, Z2, TH, PR.BETAS)
    run('Z_4', tk, B.Z_bond(tk, 4)[0], TH, PR.BETAS)
    run('S_16', tk, B.S_bond(tk, 16), TH, PR.BETAS)
    tk10 = B.Tick('c1', kind, PR.RHO, pos=10)                        # ADDED after f1_weights' first run: the placement between the two shifts
    run('contact@10', tk10, B.Bond('contact'), TH, PR.BETAS)
    run('Z_2@10', tk10, B.Z_bond(tk10, 2)[0], TH, PR.BETAS)
    run('S_8', tk, B.S_bond(tk, 8), TH, PR.BETAS[:1])
    if kind == 'wilson':
        run('Zth_2', tk, ZthBond(2), TH, PR.BETAS[:1])
    run('pos', tk, B.Bond('pos'), TH, PR.BETAS[:1])
    run('Sth', tk, B.Bond('Sth'), TH, PR.BETAS[:1])
out['runtime_s'] = time.time() - t00
json.dump(out, open(os.path.join(RES, f'f1_rows_{kind}.json'), 'w'), indent=1, default=float)
print(f"done in {out['runtime_s']:.0f} s", flush=True)
