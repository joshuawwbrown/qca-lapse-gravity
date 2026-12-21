"""Item B (structural version): exact long-wavelength (Bloch) analysis of transport rules on the crystal mesh.

Mesh: Kuhn torus (3 cubes)^3 refined by labelled bisection (sim_timeslice/meshlib.py, imported unchanged) to levels
3, 4, 5 = one full cycle (levels mod 3).  From level 3 on the mesh is the barycentric cut of the cubes and has the
full symmetry of the cube with period 1; the unit cell is [0,1)^3.  Coordinates are used only to label Bloch phases.

Rules (every rule uses only who is linked to whom):
  scalar / light   s(t+1) = (2/d) sum over neighbours s(t) - s(t-1)        [sim_timeslice/fronts.c], on the vertex
                   graph (cells = vertices) and on the dual graph (cells = tetrahedra)
  matter           the same with a mass term: same matrix, so the same k^2 form (by construction)
  frame rule       each of the ten tallies is a number held in the crystal's own frame and moved by the scalar rule:
                   same matrix for all ten (by construction; needs the frame, i.e. the bisection labels)
  link rule        link tally = one number per link (the vector along the link); second-order rule with the
                   combinatorial Hodge operator  grad div + curl curl,  unit weights (no labels)
  shape rule       one number per link (n.S.n), moved over links that share a cell (scattering rule on the line graph)
Method: cos(omega) or omega^2 = eigenvalue of the Bloch matrix; expanded exactly to k^2 by degenerate perturbation
theory about k = 0 (no finite differences), checked against direct eigenvalues at small k.
Run: python3 bloch.py -> results/itemB.json, .txt
"""
import json, math, os, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(HERE, '..'); sys.path.insert(0, ROOT)
import thresholds as TH
sys.path.insert(0, os.path.join(ROOT, '..', 'sim_timeslice'))
import meshlib as ML

T0 = time.time(); LINES = []
BOX = 3.0
DIRS = {'[100]': (1, 0, 0), '[110]': (1, 1, 0), '[111]': (1, 1, 1), '[210]': (2, 1, 0), '[321]': (3, 2, 1)}


def say(s=''):
    LINES.append(s); print(s, flush=True)


def mesh(level):
    X, T = ML.kuhn_torus(3); types = np.zeros(len(T), np.uint8); nv = len(X); mids = None
    for _ in range(level):
        T, types, nv, hang, X, mids = ML.bisect_level(T, types, nv, X, BOX, mids)
        assert hang == 0
    return X, T


def key(p):
    return tuple(np.round((np.asarray(p) % 1.0)*64).astype(int) % 64)


def in_cell(p):
    q = np.asarray(p) % BOX
    return bool(np.all(q < 1.0 - 1e-9))


class Lattice:
    """nodes of a periodic graph reduced to the unit cell; directed links a -> b with displacement vectors"""

    def __init__(self, pos, pairs):
        self.rep = {}
        for i, p in enumerate(pos):
            if in_cell(p):
                self.rep[key(p)] = len(self.rep)
        self.n = len(self.rep)
        self.links = []                                           # (a0, b0, delta)
        for a, b in pairs:
            d = ML.mi(pos[b] - pos[a], BOX)
            if in_cell(pos[a]):
                self.links.append((self.rep[key(pos[a])], self.rep[key(pos[b])], d))
            if in_cell(pos[b]):
                self.links.append((self.rep[key(pos[b])], self.rep[key(pos[a])], -d))
        self.deg = np.bincount([l[0] for l in self.links], minlength=self.n).astype(float)

    def M(self, k):
        M = np.zeros((self.n, self.n), complex)
        for a, b, d in self.links:
            M[a, b] += np.exp(1j*np.dot(k, d))/self.deg[a]
        return M

    def c2_tensor(self):
        """omega^2 = k.C.k for the scattering rule (exact second-order expansion of cos(omega) = eigenvalue)"""
        n = self.n; M0 = np.zeros((n, n)); B = np.zeros((3, n, n)); S = np.zeros((3, 3, n))
        for a, b, d in self.links:
            M0[a, b] += 1/self.deg[a]
            for i in range(3):
                B[i, a, b] += d[i]/self.deg[a]
                for j in range(3):
                    S[i, j, a] += d[i]*d[j]/self.deg[a]
        pi = self.deg/self.deg.sum(); one = np.ones(n)
        Z = np.linalg.inv(np.eye(n) - M0 + np.outer(one, pi))
        C = np.zeros((3, 3))
        for i in range(3):
            for j in range(3):
                C[i, j] = pi @ S[i, j] + 2*pi @ (B[i] @ (Z @ (B[j] @ one)))
        return 0.5*(C + C.T), float(abs(pi @ (B[0] @ one)) + abs(pi @ (B[1] @ one)) + abs(pi @ (B[2] @ one)))

    def omega2(self, k):
        ev = np.linalg.eigvals(self.M(np.asarray(k, float)))
        mu = ev[np.argmin(np.abs(ev - 1))].real
        return math.acos(max(-1.0, min(1.0, mu)))**2


def scalar_report(name, lat):
    C, lin = lat.c2_tensor()
    ev = np.linalg.eigvalsh(C); c2 = ev.mean(); spread = float((ev.max() - ev.min())/c2)
    off = float(np.abs(C - np.diag(np.diag(C))).max()/c2)
    # direct check and the next order: omega^2/(c^2 k^2) = 1 - beta (c k)^2  (tick = 1), by Richardson from two small k
    chk = 0.0; beta = {}
    for dn, d in DIRS.items():
        kh = np.array(d, float)/np.linalg.norm(d)
        r = []
        for kk in (0.04, 0.08):
            w2 = lat.omega2(kk*kh); r.append((1 - w2/(c2*kk*kk))/(c2*kk*kk))
        beta[dn] = float((4*r[0] - r[1])/3)
        w2 = lat.omega2(1e-3*kh); chk = max(chk, abs(w2/(c2*1e-6) - 1))
    ok = spread <= TH.B_ISO_TOL and off <= TH.B_ISO_TOL
    say(f"   {name:34s} | {lat.n:5d} | c^2 = {c2:.10f} | spread of the k^2 coefficient {spread:.1e}, off-diagonal {off:.1e} (needed <= {TH.B_ISO_TOL:g}): {'PASS' if ok else 'FAIL'}"
        f" | direct eigenvalue at |k| = 1e-3 agrees to {chk:.1e}")
    say(f"   {'':34s}   next order, omega^2 = c^2 k^2 [1 - beta (c k tick)^2]: beta = " + ", ".join(f"{dn} {b:+.4f}" for dn, b in beta.items()))
    return dict(cells=lat.n, c2=float(c2), spread=spread, offdiag=off, linear_term=lin, direct_check=float(chk), beta=beta, isotropic=bool(ok))


def link_rule(X, T, wgt=1.0):
    """combinatorial Hodge operator on link values, unit weights; returns the rank-4 tensor of the three massless branches"""
    nv = len(X)
    lo, hi = ML.vertex_graph_edges(T, nv)
    nrep = {}
    for i in range(nv):
        if in_cell(X[i]):
            nrep[key(X[i])] = len(nrep)
    erep = {}; edges = []
    for a, b in zip(lo, hi):
        d = ML.mi(X[b] - X[a], BOX); mid = X[a] + 0.5*d
        if in_cell(mid):
            erep[key(mid)] = len(edges); edges.append((a, b, d, mid))
    t = np.sort(T, axis=1)
    tri = np.unique(np.concatenate([t[:, [0, 1, 2]], t[:, [0, 1, 3]], t[:, [0, 2, 3]], t[:, [1, 2, 3]]]), axis=0)
    ne, nn = len(edges), len(nrep)
    # entries (row, col, sign, displacement of the column element from the row element)
    def mats(entries, nr, nc):
        A0 = np.zeros((nr, nc)); A1 = np.zeros((3, nr, nc)); A2 = np.zeros((3, 3, nr, nc))
        for r, c, sg, d in entries:
            A0[r, c] += sg
            for i in range(3):
                A1[i, r, c] += sg*d[i]
                for j in range(3):
                    A2[i, j, r, c] += sg*d[i]*d[j]
        return A0, A1, A2
    ent0 = []                                                     # gradient: rows = links, columns = nodes
    for e, (a, b, d, mid) in enumerate(edges):
        ent0.append((e, nrep[key(X[b])], +1.0, 0.5*d)); ent0.append((e, nrep[key(X[a])], -1.0, -0.5*d))
    ent1 = []; ntri = 0                                           # curl: rows = triangles, columns = links
    for (a, b, c) in tri:
        dab = ML.mi(X[b] - X[a], BOX); dac = ML.mi(X[c] - X[a], BOX)
        cen = X[a] + (dab + dac)/3.0
        if not in_cell(cen):
            continue
        for (u, v, sg, pu, pv) in ((a, b, +1.0, np.zeros(3), dab), (b, c, +1.0, dab, dac), (a, c, -1.0, np.zeros(3), dac)):
            mid = X[a] + 0.5*(pu + pv)
            ent1.append((ntri, erep[key(mid)], sg, mid - cen))
        ntri += 1
    X0, X1, X2 = mats(ent0, ne, nn); Y0, Y1, Y2 = mats(ent1, ntri, ne)
    X0, X1, X2 = math.sqrt(wgt)*X0, math.sqrt(wgt)*X1, math.sqrt(wgt)*X2      # weight of the grad-div part
    H0 = X0 @ X0.T + Y0.T @ Y0
    A = [X1[i] @ X0.T - X0 @ X1[i].T + Y0.T @ Y1[i] - Y1[i].T @ Y0 for i in range(3)]
    Bm = [[X1[i] @ X1[j].T - 0.5*X2[i, j] @ X0.T - 0.5*X0 @ X2[i, j].T + Y1[i].T @ Y1[j] - 0.5*Y2[i, j].T @ Y0 - 0.5*Y0.T @ Y2[i, j] for j in range(3)] for i in range(3)]
    w, U = np.linalg.eigh(H0)
    nzero = int((w < 1e-9).sum())
    P = np.array([[d[i] for (_a, _b, d, _m) in edges] for i in range(3)]).T          # constant vector fields
    resid = float(np.abs(H0 @ P).max())
    P, _ = np.linalg.qr(P)
    # express the kernel basis along the axes: P columns are already ~ x, y, z fields up to normalisation (cubic symmetry)
    Hp = U[:, w > 1e-9] @ np.diag(1/w[w > 1e-9]) @ U[:, w > 1e-9].T
    Tt = np.zeros((3, 3, 3, 3))
    for i in range(3):
        for j in range(3):
            Tt[:, :, i, j] = P.T @ Bm[i][j] @ P + P.T @ A[i] @ Hp @ A[j] @ P
    Tt = 0.5*(Tt + Tt.transpose(0, 1, 3, 2))

    def Hk(k):
        Xk = np.zeros((ne, nn), complex); Yk = np.zeros((ntri, ne), complex)
        for r, c, sg, d in ent0:
            Xk[r, c] += math.sqrt(wgt)*sg*np.exp(1j*np.dot(k, d))
        for r, c, sg, d in ent1:
            Yk[r, c] += sg*np.exp(1j*np.dot(k, d))
        return Xk @ Xk.conj().T + Yk.conj().T @ Yk
    return dict(links=ne, nodes=nn, triangles=ntri, zero_modes=nzero, const_field_residual=resid), Tt, Hk


def main():
    out = {}
    say("== B1. scalar / light rule: is the k^2 term one isotropic form? (unit cell [0,1)^3; c in box units per tick) ==")
    say("   graph, level                       | cells | speed^2        | isotropy                                                                 | check")
    sc = {}; meshes = {}
    for L in (3, 4, 5):
        X, T = mesh(L); meshes[L] = (X, T)
        lo, hi = ML.vertex_graph_edges(T, len(X))
        sc[f'vertex graph, level {L}'] = scalar_report(f'vertex graph, level {L}', Lattice(X, list(zip(lo, hi))))
        cen = ML.centroids(X, T, BOX); p, q = ML.dual_graph_edges(T)
        sc[f'dual graph, level {L}'] = scalar_report(f'dual graph, level {L}', Lattice(cen, list(zip(p, q))))
    out['scalar'] = sc
    st = [math.sqrt(sc[f'{g}, level {a}']['c2']/sc[f'{g}, level {b}']['c2']) for g in ('vertex graph', 'dual graph') for a, b in ((3, 4), (4, 5))]
    say(f"   speed steps between levels (vertex graph 3->4, 4->5; dual graph 3->4, 4->5): {st[0]:.4f}, {st[1]:.4f}; {st[2]:.4f}, {st[3]:.4f}"
        f"   [wave-front runs of sim_timeslice, levels 15->16, 16->17: vertex 1.2656, 1.3686; dual 1.2655, 1.2917]")
    out['speed_steps'] = st
    say("   matter (scalar rule + mass term) and the frame rule for the ten tallies use the same matrix: same c^2 and same beta, by construction")

    # LHAASO bound on the cell size
    betas = [b for r in sc.values() for b in r['beta'].values()]
    say("\n== B2. bound on the cell size from the next-order term (LHAASO GRB 221009A, quadratic limits) ==")
    lh = {}
    for g in ('vertex graph', 'dual graph'):
        bl = [b for kname, r in sc.items() if kname.startswith(g) for b in r['beta'].values()]
        bmax, bmin = max(bl), min(bl)
        a_sub = TH.B_HBARC_GEV_M/TH.B_EQG2_GEV['sub']/math.sqrt(bmax) if bmax > 0 else float('inf')
        a_sup = TH.B_HBARC_GEV_M/TH.B_EQG2_GEV['sup']/math.sqrt(-bmin) if bmin < 0 else float('inf')
        lh[g] = dict(beta_min=bmin, beta_max=bmax, cell_max_m=min(a_sub, a_sup), aniso_beta=bmax - bmin)
        say(f"   {g}: beta between {bmin:+.4f} and {bmax:+.4f} over directions and levels ({'slower' if bmax > 0 else 'faster'} at high energy); group speed v = c [1 - 1.5 beta (E tick/hbar)^2]"
            f" -> c x tick <= {min(a_sub, a_sup):.2e} m  ({TH.B_HBARC_GEV_M/TH.B_EQG2_GEV['sub']:.2e} m / sqrt(beta))")
    say("   beta depends on direction: at this order the speed of light differs between crystal directions by (spread of beta) x (E tick/hbar)^2 / 2")
    out['lhaaso'] = lh

    # link rule
    say("\n== B3. link tally as one number per link, combinatorial Hodge rule with unit weights ==")
    lk = {}
    for L in (3, 4, 5):
        X, T = meshes[L]
        info, Tt, Hk = link_rule(X, T)
        # speeds^2 for direction n and polarisation: eigenvalues of Gamma_ab = T_abij n_i n_j
        rows = {}; allv = []
        for dn, d in DIRS.items():
            nh = np.array(d, float)/np.linalg.norm(d)
            Gm = np.einsum('abij,i,j->ab', Tt, nh, nh); ev = np.linalg.eigvalsh(0.5*(Gm + Gm.T))
            kk = 1e-3; evd = np.sort(np.linalg.eigvalsh(Hk(kk*nh)))[:3]/kk**2
            rows[dn] = dict(speeds2=ev.tolist(), direct=evd.tolist()); allv += ev.tolist()
        allv = np.array(allv); spread = float((allv.max() - allv.min())/allv.mean())
        iso = spread <= TH.B_ISO_TOL
        lk[str(L)] = dict(info, speeds2=rows, spread=spread, isotropic=bool(iso), T_xxxx=float(Tt[0, 0, 0, 0]), T_xxyy=float(Tt[0, 0, 1, 1]), T_xyxy=float(Tt[0, 1, 0, 1]))
        say(f"   level {L}: {info['links']} links, {info['triangles']} triangles per unit cell; massless branches at k = 0: {info['zero_modes']} (constant fields are zero modes to {info['const_field_residual']:.0e})")
        say("      speed^2 of the three branches: " + "; ".join(f"{dn}: {r['speeds2'][0]:.5f}, {r['speeds2'][1]:.5f}, {r['speeds2'][2]:.5f}" for dn, r in list(rows.items())[:3]))
        say(f"      tensor: T_xxxx = {Tt[0,0,0,0]:.5f} (along the motion), T_xxyy = {Tt[0,0,1,1]:.5f} (across), T_xyxy = {Tt[0,1,0,1]:.5f};  spread over directions and polarisations {spread:.3f}"
            f" (needed <= {TH.B_ISO_TOL:g}): {'PASS' if iso else 'FAIL'};  direct eigenvalues at |k| = 1e-3 agree to {max(abs(np.array(r['direct']) - np.array(r['speeds2'])).max() for r in rows.values()):.1e}")
        # one relative weight between the two parts of the operator (a label: it differs between levels mod 3)
        wg = Tt[0, 0, 1, 1]/Tt[0, 0, 0, 0]
        _i2, T2, _h2 = link_rule(X, T, wg)
        v2 = np.array([e for d in DIRS.values() for e in np.linalg.eigvalsh(np.einsum('abij,i,j->ab', T2, np.array(d, float)/np.linalg.norm(d), np.array(d, float)/np.linalg.norm(d)))])
        sp2 = float((v2.max() - v2.min())/v2.mean())
        lk[str(L)].update(weight_fix=float(wg), spread_with_weight=sp2, speed2_with_weight=float(v2.mean()), scalar_c2=sc[f'vertex graph, level {L}']['c2'])
        say(f"      with the grad-div part weighted by {wg:.5f}: one speed^2 = {v2.mean():.5f} for all branches and directions (spread {sp2:.1e}); scalar rule on the same mesh: {sc[f'vertex graph, level {L}']['c2']:.5f}"
            f" -> overall factor {sc[f'vertex graph, level {L}']['c2']/v2.mean():.4f} still needed")
    out['link'] = lk
    exp_fail = not any(v['isotropic'] for v in lk.values())
    say(f"   pre-registered expectation (fails: speed depends on direction or polarisation at any cell size): {'as predicted' if exp_fail else 'NOT as predicted'}")

    # shape rule on the line graph
    say("\n== B4. shape tally as one number per link, moved over links that share a cell ==")
    X, T = meshes[3]; lo, hi = ML.vertex_graph_edges(T, len(X))
    mids = np.array([X[a] + 0.5*ML.mi(X[b] - X[a], BOX) for a, b in zip(lo, hi)]) % BOX
    inc = {}
    for e, (a, b) in enumerate(zip(lo, hi)):
        inc.setdefault(a, []).append(e); inc.setdefault(b, []).append(e)
    pairs = set()
    for v, es in inc.items():
        for i in range(len(es)):
            for j in range(i + 1, len(es)):
                pairs.add((es[i], es[j]))
    lat = Lattice(mids, list(pairs))
    ev = np.linalg.eigvals(lat.M(np.zeros(3))).real
    nmassless = int((np.abs(ev - 1) < 1e-9).sum()); gap = float(np.sort(1 - ev)[1])
    say(f"   level 3: {lat.n} link values per unit cell; branches with omega -> 0 at k = 0: {nmassless} (six are needed for a symmetric tensor); next branch has cos(omega) = {1 - gap:.4f} (omega = {math.acos(1 - gap):.3f} per tick)")
    say(f"   pre-registered expectation (fewer than 6 massless branches): {'as predicted: FAILS' if nmassless < 6 else 'NOT as predicted'}")
    out['shape'] = dict(link_values=lat.n, massless=nmassless, gap=gap, fails=bool(nmassless < 6))

    res = {'scalar vg': all(v['isotropic'] for k, v in sc.items() if k.startswith('vertex')), 'scalar dg': all(v['isotropic'] for k, v in sc.items() if k.startswith('dual')),
           'frame': True, 'link unit weights': not exp_fail, 'shape line graph': nmassless >= 6}
    out['verdicts'] = {k: dict(passes=bool(v), expected=TH.B_EXPECT[k], as_expected=bool(v == TH.B_EXPECT[k])) for k, v in res.items()}
    say("\n   summary: " + "; ".join(f"{k}: {'PASS' if v else 'FAIL'} ({'as expected' if v == TH.B_EXPECT[k] else 'NOT as expected'})" for k, v in res.items()))
    out['runtime_s'] = time.time() - T0
    say(f"runtime {out['runtime_s']:.0f} s")
    json.dump(out, open(os.path.join(ROOT, 'results', 'itemB.json'), 'w'), indent=1)
    open(os.path.join(ROOT, 'results', 'itemB.txt'), 'w').write('\n'.join(LINES) + '\n')
    open(os.path.join(ROOT, 'results', 'timing.txt'), 'a').write(f"itemB bloch.py {out['runtime_s']:.0f} s\n")


if __name__ == '__main__':
    main()
