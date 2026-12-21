"""F1, part 1: mixed-sign weight of bond forms under the doubler gadget (K = 0).  -> results/f1_weights.txt, .json
Pre-registration: prereg_f1.py (checks CHECK_CONTACT_W, CHECK_UNGAPPED_W, M1, M2, M3)."""
import math
import numpy as np
import bandlib as B
import prereg_f1 as PR
from common import Report, logslope

R = Report('f1_weights')
say = R.say
RHO = PR.RHO
KINDS = ('wilson', 'twisted')

say("== W0 the tick and the plain contact (ab, ba) at c1_pair's placement, th = 1e-3 ==")
cw = {}
for kind in KINDS + ('none',):
    tk = B.Tick('c1', 'wilson' if kind == 'none' else kind, 0.0 if kind == 'none' else RHO)
    p = B.grid(4096)
    E, _ns, dev = B.decomp(tk.U(p, 1e-3))
    Em = B.E1(tk, -p, 1e-3)
    W = B.mixed_weight(tk, 1e-3, B.Bond('contact'))
    ev = np.linalg.eigvalsh(W)
    s, a = (B.CHI_S[[1, 2]].conj() @ W @ B.CHI_S[[1, 2]]).real, (B.CHI_A[[1, 2]].conj() @ W @ B.CHI_A[[1, 2]]).real
    cw[kind] = dict(eig=list(ev), sym=float(s), anti=float(a), odd=float(np.abs(E - Em).max()/1e-3), gap=float(E[np.abs(p) > math.pi/4].min()), det=dev)
    say(f"   {kind:8s}: |det U - 1| {dev:.1e};  smallest E outside |k| < pi/4: {cw[kind]['gap']:.4f};  max |E(k) - E(-k)| / th = {cw[kind]['odd']:.3f};  "
        f"mixed-sign weight of (ab + ba)/sqrt2: {s:.5f}, of (ab - ba)/sqrt2: {a:.5f}  (eigenvalues {ev[0]:.3e}, {ev[1]:.3e})")
lo, hi = PR.CHECK_CONTACT_W
say(f"   contact weight with either gadget in [{lo}, {hi}] (critique 0.205): {R.check('W0 contact weight with gadgets', all(lo <= cw[k]['sym'] <= hi for k in KINDS))}")
lo, hi = PR.CHECK_UNGAPPED_W
say(f"   without gadget in [{lo:g}, {hi:g}] (critique 9e-6): {R.check('W0 contact weight without gadget', lo <= cw['none']['eig'][0] <= hi)}")
R.data['contact'] = cw

say("\n== W1 every placement of the contact inside the tick (bond after factor j), th = 1e-3: weight of ab + ba / of ab - ba / smallest weight of ANY internal state at r = 0 ==")
pl = {}
for kind in KINDS:
    tk0 = B.Tick('c1', kind, RHO)
    lab = tk0.labels()
    rows = []
    for pos in range(1, 15):
        tk = B.Tick('c1', kind, RHO, pos=pos)
        W = B.mixed_weight(tk, 1e-3, B.Bond('contact'))
        M0 = B.mixed_matrix_window(tk, 1e-3, 0)
        rows.append(dict(pos=pos, after=lab[pos - 1], sym=float((B.CHI_S[[1, 2]].conj() @ W @ B.CHI_S[[1, 2]]).real),
                         anti=float((B.CHI_A[[1, 2]].conj() @ W @ B.CHI_A[[1, 2]]).real), any=float(np.linalg.eigvalsh(M0)[0])))
    pl[kind] = rows
    say(f"   {kind}: " + '  '.join(f"{r['pos']}:{r['after']} {r['sym']:.3f}/{r['anti']:.3f}/{r['any']:.3f}" for r in rows))
mn = min(min(r['sym'], r['anti']) for k in KINDS for r in pl[k])
mn_any = min(r['any'] for k in KINDS for r in pl[k])
say(f"   smallest sector weight over placements and gadgets: {mn:.4f} (>= {PR.M1_FLOOR}): {R.check('M1 no placement of the contact reaches zero', mn >= PR.M1_FLOOR, 'mine')}")
say(f"   smallest weight of any internal state at r = 0, any placement: {mn_any:.4f} (>= {PR.M1_FLOOR}): {R.check('M1 no state at r = 0 reaches zero', mn_any >= PR.M1_FLOOR, 'mine')}")
R.data['placements'] = pl
say("   ADDED after the first run (results/f1_weights_firstrun.txt), because three placements came out near 0.002: is that a floor or does it fall with th?")
low = {}
for kind in KINDS:
    for pos in (4, 10, 11):
        tk = B.Tick('c1', kind, RHO, pos=pos)
        low[f'{kind}_{pos}'] = [float((B.CHI_S[[1, 2]].conj() @ B.mixed_weight(tk, th, B.Bond('contact')) @ B.CHI_S[[1, 2]]).real) for th in (0.0, 1e-4, 1e-3, 1e-2)]
    say(f"   {kind}: weight of ab + ba at th = 0, 1e-4, 1e-3, 1e-2:  " + ';  '.join(f"placement {pos}: " + ', '.join(f'{x:.3e}' for x in low[f'{kind}_{pos}']) for pos in (4, 10, 11)))
say("   -> a floor of about 2e-3 that does not fall with th: 100 times below c1_pair's placement, not zero.")
R.data['placements_low'] = low

say("\n== W2 all local two-walker vectors on the window |r| <= n: smallest eigenvalue of the mixed-weight matrix / number of null vectors (eigenvalue < 1e-10) ==")
win = {}
for kind in KINDS:
    tk = B.Tick('c1', kind, RHO)
    for th in (0.0, 1e-3):
        rows = []
        for n in range(0, 9):
            w = np.linalg.eigvalsh(B.mixed_matrix_window(tk, th, n))
            rows.append(dict(n=n, min=float(w[0]), null=int((w < PR.M2_NULL).sum())))
        win[f'{kind}_{th}'] = rows
        say(f"   {kind:8s} th {th:<6g}: " + '  '.join(f"n={r['n']}: {r['min']:.1e}/{r['null']}" for r in rows))
first = {k: next((r['n'] for r in win[f'{k}_0.0'] if r['null'] > 0), None) for k in KINDS}
say(f"   at th = 0 the first window with an exact null vector: " + ', '.join(f"{k}: n = {first[k]}" for k in KINDS)
    + f" (registered: some n <= {PR.M2_NMAX}): {R.check('M2 a finite-range bond vector with zero mixed-sign weight exists', all(v is not None and v <= PR.M2_NMAX for v in first.values()), 'mine')}")
R.data['window'] = win

say("\n== W3 two candidate bond vectors built at th = 0 and used unchanged at th > 0 ==")
say("   S_n = Pi_same (ab + ba) cut to |r| <= n (the registered form);   Z_n = the contact ab + ba projected on the null space of the window |r| <= n")
say("   (Z_n was added after W2 showed that null vectors exist already at n = 2; it is the same idea with the cut made exactly instead of by truncation)")
cand = {}
THS = (0.0, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2)
for kind in KINDS:
    tk = B.Tick('c1', kind, RHO)
    for name, mk in [(f'S_{n}', (lambda n=n: B.S_bond(tk, n))) for n in (0, 4, 8, 12, 16, 24)] + [(f'Z_{n}', (lambda n=n: B.Z_bond(tk, n)[0])) for n in (2, 3, 4, 6)]:
        bd = mk()
        w = [float(B.mixed_weight(tk, th, bd)[0, 0].real) for th in THS]
        c0 = bd.coeff[bd.rs == 0][0]
        ov = float(abs(c0 @ B.CHI_S.conj())**2)
        ex = logslope(THS[1:], [x - w[0] for x in w[1:]]) if name.startswith('Z') else logslope(THS[1:], w[1:])
        cand[f'{kind}_{name}'] = dict(weights=w, overlap=ov, exponent=ex)
        say(f"   {kind:8s} {name:5s}: weight at th = 0: {w[0]:+.2e};  1e-4: {w[1]:.3e};  1e-3: {w[3]:.3e};  1e-2: {w[5]:.3e};  log-slope in th {ex:.2f};  weight of the plain contact in it {ov:.3f}")
dec = [math.log10(cand[f'{k}_S_{a}']['weights'][0]/cand[f'{k}_S_{b}']['weights'][0])/((b - a)/4) for k in KINDS for a, b in ((0, 4), (4, 8), (8, 12), (12, 16), (16, 24))]
say(f"   S_n at th = 0 falls by 10^x per 4 cells, x = {', '.join(f'{d:.2f}' for d in dec)} (registered x >= {math.log10(PR.M2_DECAY):.0f} everywhere): "
    f"{R.check('M2 truncated same-sign contact falls a decade per 4 cells', min(dec) >= math.log10(PR.M2_DECAY), 'mine')}")
for nm in ('S_16', 'Z_2'):
    ex = [cand[f'{k}_{nm}']['exponent'] for k in KINDS]
    say(f"   {nm}: weight ~ th^p, p = {ex[0]:.2f} (wilson), {ex[1]:.2f} (twisted) (registered {PR.M3_EXP} for the th = 0 rule): "
        f"{R.check(f'M3 mixed weight of {nm} falls as th^2', all(PR.M3_EXP[0] <= e <= PR.M3_EXP[1] for e in ex), 'mine')}"
        + ('' if nm == 'S_16' else '   [Z_n: th = 0 value subtracted; post-registration candidate]'))
R.data['candidates'] = cand

tk = B.Tick('c1', 'wilson', RHO)
bd, info = B.Z_bond(tk, 2)
say("\n== W4 the bond vector Z_2 (wilson; twisted differs only by phases of the aa, bb entries): amplitude on (aa, ab, ba, bb) at r = x1 - x2 = -2 .. 2 ==")
for r, c in zip(bd.rs, bd.coeff):
    say(f"   r = {r:+d}:  " + '  '.join(f"{z.real:+.4f}{z.imag:+.4f}i" for z in c))
say(f"   null space of the window: {info['null_dim']} vectors; the plain contact has weight {info['overlap_with_contact']:.3f} in it.")
say("   Reading: the vector is entangled between the two walkers (not a product D(k1) a (x) D(k2) b), reaches 2 cells, and near p = 0 it is ab + ba.")
R.data['Z2_wilson'] = dict(rs=[int(r) for r in bd.rs], re=bd.coeff.real.tolist(), im=bd.coeff.imag.tolist(), info=info)
bd_t, info_t = B.Z_bond(B.Tick('c1', 'twisted', RHO), 2)
R.data['Z2_twisted'] = dict(rs=[int(r) for r in bd_t.rs], re=bd_t.coeff.real.tolist(), im=bd_t.coeff.imag.tolist(), info=info_t)
R.close()
