"""Item A, stage 2: the surviving rule (a) in 3D at cell level.  Kuhn torus (3 cubes)^3, labelled bisection
levels 9 -> 15 (sim_timeslice/meshlib.py, imported unchanged); cells = vertices, links = edges; one hop per link.

Transport per tick (no coordinates; j_ab on the link a -> b):
    j_ab += -(nu_b - nu_a)                      then (a)   j_ab -= q * (j_ab + D_b - D_a)
    nu_a += -(2/d_a) sum_b j_ab - s_a - damp * nu_a          D_a += nu_a
(without source, relaxation and damping this is the scattering rule of sim_timeslice/fronts.c in first-order form).
damp = 0.02 per tick stands in for open space: on a torus the waves made by each change cannot leave.  It does not
change any static solution.
Birth (a new vertex z on the link a-b): nu_z, D_z = mean of the two ends; links a-z and z-b keep the current of a-b;
new cross links start with none.
Body: fixed size in hops (Gaussian, sigma 1.5 hops), fixed strength Q = sum_a (d_a/2) s_a = 1; the rest of the torus
carries the compensating uniform sink.  Coordinates are used to place the body and to read results, not by the rule.
Run: python3 kuhn3d.py -> results/itemA_3d.json, .txt
"""
import ctypes, json, math, os, subprocess, sys, time
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.sparse.csgraph import breadth_first_order

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(HERE, '..'); sys.path.insert(0, ROOT)
import thresholds as TH
sys.path.insert(0, os.path.join(ROOT, '..', 'sim_timeslice'))
import meshlib as ML

T_START = time.time(); LINES = []
DAMP = 0.02


def say(s=''):
    LINES.append(s); print(s, flush=True)


C_SRC = r'''
#include <stdint.h>
#include <stdlib.h>
void ticks(int64_t ne, int64_t nv, const int32_t *E, double *j, double *nu, double *D, const double *s, const double *w,
           double q, double damp, int n) {
    double *acc = calloc(nv, sizeof(double));
    for (int t = 0; t < n; t++) {
        for (int64_t e = 0; e < ne; e++) {
            int32_t a = E[2*e], b = E[2*e+1];
            double x = j[e] - (nu[b] - nu[a]);
            x -= q * (x + D[b] - D[a]);
            j[e] = x; acc[a] += x; acc[b] -= x;
        }
        for (int64_t v = 0; v < nv; v++) { nu[v] += -w[v]*acc[v] - s[v] - damp*nu[v]; D[v] += nu[v]; acc[v] = 0; }
    }
    free(acc);
}
'''


def kernel():
    so = os.path.join(HERE, 'ticks3d.so')
    src = os.path.join(HERE, 'ticks3d.c')
    if not os.path.exists(so) or open(src).read() != C_SRC:
        open(src, 'w').write(C_SRC)
        subprocess.check_call(['gcc', '-O2', '-shared', '-fPIC', '-o', so, src])
    lib = ctypes.CDLL(so)
    dp = np.ctypeslib.ndpointer(np.float64, flags='C'); ip = np.ctypeslib.ndpointer(np.int32, flags='C')
    lib.ticks.argtypes = [ctypes.c_int64, ctypes.c_int64, ip, dp, dp, dp, dp, dp, ctypes.c_double, ctypes.c_double, ctypes.c_int]
    return lib


def build_levels(m, L0, L1):
    """levels L0..L1: (nv, X, edges[ne,2] lo<hi sorted by key, parents of the vertices born going to the next level)"""
    X, T = ML.kuhn_torus(m); types = np.zeros(len(T), np.uint8); nv = len(X); mids = None; box = float(m)
    lev = {}
    for L in range(L1 + 1):
        if L >= L0:
            E = ML.vertex_graph_edges(T, nv)
            E = np.asarray(E) if not isinstance(E, tuple) else np.stack(E, axis=1)
            lev[L] = dict(nv=nv, X=X.copy(), E=E.astype(np.int64), ntet=len(T))
        if L == L1:
            break
        nv_old = nv
        T, types, nv, hanging, X, mids = ML.bisect_level(T, types, nv, X, box, mids)
        assert hanging == 0, 'mesh not conforming'
        if L >= L0:
            mk, mv = mids; new = mv >= nv_old
            par = np.empty((nv - nv_old, 2), np.int64)
            par[mv[new] - nv_old, 0] = mk[new]//ML.BIG; par[mv[new] - nv_old, 1] = mk[new] % ML.BIG
            lev[L]['parents'] = par
    return lev, box


def laplacian(nv, E):
    a, b = E[:, 0], E[:, 1]
    A = sp.coo_matrix((np.ones(len(E)), (a, b)), shape=(nv, nv)).tocsr(); A = A + A.T
    deg = np.asarray(A.sum(1)).ravel()
    return A, deg


def source(X, box, deg, L):
    c = np.array([1.0, 1.0, 1.0]); sig = TH.A_3D['sigma_hops']*2.0**(-L/3.0)
    d = X - c; d -= box*np.round(d/box)
    body = np.exp(-(d*d).sum(1)/(2*sig*sig)); body /= (0.5*deg*body).sum()
    return body - (deg*body).sum()/deg.sum(), int(np.argmin((d*d).sum(1)))


def static_solution(A, deg, s):
    Lm = sp.diags(deg) - A
    rhs = -(0.5*deg*s); rhs -= rhs.mean()
    Mi = sp.diags(1.0/deg)
    D, info = spla.cg(Lm, rhs, rtol=1e-10, maxiter=5000, M=Mi)
    assert info == 0, 'CG did not converge'
    return D - (deg*D).sum()/deg.sum()


def refine(lo, hi, j, nu, D):
    """carry (j, nu, D) from level lo to hi with the birth rule"""
    nvo = lo['nv']; par = lo['parents']; Eo, En = lo['E'], hi['E']
    nu2 = np.concatenate([nu, 0.5*(nu[par[:, 0]] + nu[par[:, 1]])]); D2 = np.concatenate([D, 0.5*(D[par[:, 0]] + D[par[:, 1]])])
    big = np.int64(1) << 31
    ko = Eo[:, 0]*big + Eo[:, 1]; order = np.argsort(ko); ko_s = ko[order]; jo = j[order]
    u, v = En[:, 0], En[:, 1]; j2 = np.zeros(len(En))
    old = v < nvo                                                   # both ends old: the link persisted
    kk = u[old]*big + v[old]; pos = np.searchsorted(ko_s, kk); assert np.all(ko_s[pos] == kk)
    j2[old] = jo[pos]
    half = (~old) & (u < nvo)                                       # old vertex u, new vertex v
    pa, pb = par[v[half] - nvo, 0], par[v[half] - nvo, 1]           # pa < pb, old current runs pa -> pb
    isa, isb = u[half] == pa, u[half] == pb
    kk = pa*big + pb; pos = np.searchsorted(ko_s, kk); assert np.all(ko_s[pos] == kk)
    jh = np.where(isa, jo[pos], np.where(isb, -jo[pos], 0.0))
    j2[half] = jh
    return j2, nu2, D2, int(isa.sum() + isb.sum()), int(len(En) - old.sum() - isa.sum() - isb.sum())


def measure(lv, box, A, deg, src, j, D, Dst):
    nv, E = lv['nv'], lv['E']
    order, pred = breadth_first_order(A, src, directed=False)
    hop = np.zeros(nv, np.int32)
    for v in order[1:]:
        hop[v] = hop[pred[v]] + 1
    b0, b1 = TH.A_3D['band']
    inb = (hop >= b0) & (hop <= b1)
    x = Dst[inb] - Dst[inb].mean(); y = D[inb] - D[inb].mean()
    g_t = float((x*y).sum()/(x*x).sum())
    eb = inb[E[:, 0]] & inb[E[:, 1]]
    js = -(Dst[E[eb, 1]] - Dst[E[eb, 0]]); jd = j[eb]
    g_c = float((js*jd).sum()/(js*js).sum())
    e = jd + (D[E[eb, 1]] - D[E[eb, 0]])
    return dict(G_tally=g_t, G_current=g_c, mismatch_rms=float(np.sqrt((e*e).mean()/(jd*jd).mean())), cells_in_band=int(inb.sum()), links_in_band=int(eb.sum()),
                resid_tally=float(np.sqrt(((y - g_t*x)**2).mean()/(x*x).mean())))


def hops(A, src, nv):
    order, pred = breadth_first_order(A, src, directed=False)
    hop = np.zeros(nv, np.int32)
    hop[order[1:]] = 0
    for v in order[1:]:
        hop[v] = hop[pred[v]] + 1
    return hop


def main():
    cfg = TH.A_3D; lib = kernel(); out = {}
    t0 = time.time(); lev, box = build_levels(cfg['m'], cfg['L0'], cfg['L1'])
    say("== A6. rule (a) in 3D: Kuhn torus, labelled bisection levels %d -> %d (cells = vertices, links = edges) ==" % (cfg['L0'], cfg['L1']))
    say("   meshes: " + ", ".join(f"L{L}: {v['nv']} cells, {len(v['E'])} links, {v['ntet']} tetrahedra" for L, v in lev.items()) + f"   ({time.time() - t0:.0f} s)")
    out['mesh'] = {str(L): dict(cells=v['nv'], links=len(v['E']), tets=v['ntet']) for L, v in lev.items()}
    geo = {}
    for L, v in lev.items():
        A, deg = laplacian(v['nv'], v['E'])
        s, src = source(v['X'], box, deg, L)
        geo[L] = dict(A=A, deg=deg, s=s, src=src, E32=np.ascontiguousarray(v['E'], dtype=np.int32), w=2.0/deg)
    stat = {}
    for L in (cfg['L0'], 12, cfg['L1']):
        t1 = time.time(); stat[L] = static_solution(geo[L]['A'], geo[L]['deg'], geo[L]['s'])
        say(f"   static solution at level {L}: {time.time() - t1:.0f} s")
    out['static_check'] = {}
    # hop band exists at L12 and L15 (box 48 and 96 hops along an axis)
    runs = [('(a) relaxation, %d ticks per level' % cfg['ticks_per_level'][0], TH.A_Q, cfg['ticks_per_level'][0]),
            ('(a) relaxation, %d ticks per level' % cfg['ticks_per_level'][1], TH.A_Q, cfg['ticks_per_level'][1]),
            ('no relaxation (ablation), %d ticks per level' % cfg['ticks_per_level'][0], 0.0, cfg['ticks_per_level'][0])]
    res = {}
    say("   run                                              | level | tally read / static | current / static | rms (j + tally difference) / rms j | scatter of the tally about the fit")
    for name, q, T in runs:
        t1 = time.time(); L = cfg['L0']; g = geo[L]
        D = stat[L].copy(); E = lev[L]['E']; j = -(D[E[:, 1]] - D[E[:, 0]]); nu = np.zeros(lev[L]['nv'])
        r = {}
        while True:
            jj = np.ascontiguousarray(j); nu = np.ascontiguousarray(nu); D = np.ascontiguousarray(D)
            lib.ticks(len(g['E32']), lev[L]['nv'], g['E32'], jj, nu, D, np.ascontiguousarray(g['s']), np.ascontiguousarray(g['w']), q, DAMP, T)
            j = jj
            if L in (12, cfg['L1']):
                mres = measure(lev[L], box, g['A'], g['deg'], g['src'], j, D, stat[L]); r[str(L)] = mres
                say(f"   {name:48s} | {L:5d} | {mres['G_tally']:8.4f}            | {mres['G_current']:8.4f}         | {mres['mismatch_rms']:.3e}                         | {mres['resid_tally']:.3e}")
            if L == cfg['L1']:
                break
            j, nu, D, nhalf, ncross = refine(lev[L], lev[L + 1], j, nu, D)
            L += 1; g = geo[L]
        r['seconds'] = time.time() - t1; res[name] = r
    out['runs'] = res
    names = list(res.keys())
    slow, fast, abl = res[names[1]], res[names[0]], res[names[2]]
    L1 = str(cfg['L1'])
    ok_a = abs(slow[L1]['G_tally'] - 1) <= TH.A_3D_GEFF_TOL and slow[L1]['mismatch_rms'] <= TH.A_3D_SOLENOID_MAX
    ok_abl = abs(abl[L1]['G_tally'] - TH.A_3D_ABL_G) <= TH.A_3D_ABL_TOL
    say(f"   (a), slow rate, level {L1}: tally/static {slow[L1]['G_tally']:.4f} (needed within {TH.A_3D_GEFF_TOL}), mismatch {slow[L1]['mismatch_rms']:.2e} (needed <= {TH.A_3D_SOLENOID_MAX}): {'PASS' if ok_a else 'FAIL'}")
    say(f"   (a), fast rate, level {L1}: tally/static {fast[L1]['G_tally']:.4f}; departure from 1 fast/slow = {abs(fast[L1]['G_tally'] - 1):.2e} / {abs(slow[L1]['G_tally'] - 1):.2e}")
    say(f"   ablation: tally/static {abl[L1]['G_tally']:.3f} (pre-registered {TH.A_3D_ABL_G} +- {TH.A_3D_ABL_TOL}): {'as predicted: FAILS' if ok_abl else 'NOT as predicted'};  mismatch {abl[L1]['mismatch_rms']:.2f}")
    out['verdict'] = dict(rule_a_pass=bool(ok_a), ablation_as_predicted=bool(ok_abl))
    out['runtime_s'] = time.time() - T_START
    say(f"runtime {out['runtime_s']:.0f} s")
    json.dump(out, open(os.path.join(ROOT, 'results', 'itemA_3d.json'), 'w'), indent=1)
    open(os.path.join(ROOT, 'results', 'itemA_3d.txt'), 'w').write('\n'.join(LINES) + '\n')
    open(os.path.join(ROOT, 'results', 'timing.txt'), 'a').write(f"itemA kuhn3d.py {out['runtime_s']:.0f} s\n")


if __name__ == '__main__':
    main()
