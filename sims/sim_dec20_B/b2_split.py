"""Test B2: the author's split experiments.  A heavy source is put in a superposition of places around a test mass; what does the test mass do?
 (i)   1D, two-body walk: source packets at +-d (180-degree split), test mass at the centre.  R2 is the exact joint evolution (the source's field
       sits in the test mass's coin angle, controlled on the source's cell); the classical-field rules use the same field from a frozen source.
 (ii)  2D impulse model: 180-degree, 90-degree and three-way (0 / 90 / 180 degrees, weights 0.3 / 0.4 / 0.3) splits, every rule.
 (iii) the same in real numbers."""
import math

import numpy as np

import b_lib as B
import b_thresholds as TH
from b_common import Report

R = Report('b2_split')
say = R.say
C = TH.TWO
N, ms, mp, d, T = C['N'], C['ms'], C['mp'], C['d'], C['T']
xc = N//2
dd = np.arange(N)
lor = 1.0/(1.0 + (np.minimum(dd, N - dd)/C['w'])**2)                      # field shape against the distance test mass - source
q = 2*np.pi*np.fft.fftfreq(N)
SL, SR, P0 = B.packet(N, xc - d, C['sig_s'], 0.0, ms), B.packet(N, xc + d, C['sig_s'], 0.0, ms), B.packet(N, xc, C['sig_p'], 0.0, mp)


def moms(psi):
    """(source mean momentum, test-mass mean momentum, test-mass momentum distribution) of a joint state [cs, cp, xs, xp]"""
    ws = (np.abs(np.fft.fft(psi, axis=2))**2).sum((0, 1, 3))
    wp = (np.abs(np.fft.fft(psi, axis=3))**2).sum((0, 1, 2))
    return float(ws @ q/ws.sum()), float(wp @ q/wp.sum()), wp/wp.sum()


def mat(psi):
    return psi.transpose(0, 2, 1, 3).reshape(2*N, 2*N)                    # rows: source (mover, cell); columns: test mass (mover, cell)


def schmidt(psi):
    sv = np.linalg.svd(mat(psi), compute_uv=False)
    p = sv**2/np.sum(sv**2)
    return float(np.sum(p*p)), float(-np.sum(p[p > 1e-300]*np.log2(p[p > 1e-300])))


say(f"== B2 (i) 1D two-body walk: source m {ms} (two packets at +-{d} cells, sigma {C['sig_s']:g}), test mass m {mp} at the centre (sigma {C['sig_p']:g}), "
    f"U = U0/(1 + (x/{C['w']:g})^2), {T} ticks, ring {N} ==")
free = B.walk_static(P0, np.full(N, mp), T)
k0 = B.mean_k(P0)
wfree = (np.abs(np.fft.fft(free, axis=1))**2).sum(0)
wfree /= wfree.sum()
sig_k = float(np.sqrt(wfree @ q**2 - (wfree @ q)**2))
rows = []
for U0 in C['U0']:
    thp = mp*np.exp(-U0*lor)
    out = {}
    for name, S in (('L', SL), ('R', SR)):
        psi0 = np.einsum('ax,by->abxy', S, P0)
        psi = B.twobody(psi0, ms, thp, T)
        ks0, kp0, _ = moms(psi0)
        ks, kp, wp = moms(psi)
        out[name] = dict(psi=psi, dks=ks - ks0, dkp=kp - kp0, wp=wp, norm=float(np.linalg.norm(psi)))
    sup = (out['L']['psi'] + out['R']['psi'])/math.sqrt(2)
    ks, kp, wp = moms(sup)
    pur, ent = schmidt(sup)
    purL, entL = schmidt(out['L']['psi'])
    vis = float(np.linalg.svd(mat(out['L']['psi']) @ mat(out['R']['psi']).conj().T, compute_uv=False).sum())
    std = float(np.sqrt(wp @ q**2 - (wp @ q)**2))
    # classical-field rules: the same field from a frozen source density
    rhoL, rhoR = (np.abs(SL)**2).sum(0), (np.abs(SR)**2).sum(0)
    conv = lambda rho: np.real(np.fft.ifft(np.fft.fft(rho)*np.fft.fft(lor)))
    UL, UR = U0*conv(rhoL), U0*conv(rhoR)
    stat = {k_: B.walk_static(P0, mp*np.exp(-U_), T) for k_, U_ in (('L', UL), ('R', UR), ('mean', 0.5*(UL + UR)))}
    kst = {k_: B.mean_k(v) - k0 for k_, v in stat.items()}
    wmean = (np.abs(np.fft.fft(stat['mean'], axis=1))**2).sum(0)
    wmean /= wmean.sum()
    rows.append(dict(U0=U0, kick_L=out['L']['dkp'], kick_R=out['R']['dkp'], recoil_L=out['L']['dks'], recoil_R=out['R']['dks'],
                     cons_L=out['L']['dks'] + out['L']['dkp'], cons_R=out['R']['dks'] + out['R']['dkp'], mean_kick=kp - k0, mean_total=ks + kp - 0.0,
                     std_k=std, purity=pur, entropy=ent, purity_branch=purL, entropy_branch=entL, visibility=vis, static_L=kst['L'], static_R=kst['R'],
                     mean_field_kick=kst['mean'], mean_field_std=float(np.sqrt(wmean @ q**2 - (wmean @ q)**2)),
                     overlap_static=float(abs(np.vdot(stat['L'], stat['R']))), norm=out['L']['norm'], dist=np.fft.fftshift(wp).tolist(),
                     dist_mean=np.fft.fftshift(wmean).tolist(), dist_L=np.fft.fftshift(out['L']['wp']).tolist()))
    r = rows[-1]
    say(f"   U0 {U0:8.6f}: R2 test-mass kick, source at L / at R: {r['kick_L']:+.5f} / {r['kick_R']:+.5f} rad/cell (momentum spread {sig_k:.5f}); source recoil {r['recoil_L']:+.5f} / {r['recoil_R']:+.5f};")
    say(f"                 total momentum change per branch {r['cons_L']:+.1e} / {r['cons_R']:+.1e}; superposition: mean test-mass kick {r['mean_kick']:+.1e}, momentum std {std:.5f},")
    say(f"                 test-mass purity {pur:.6f} (one branch alone {purL:.6f}), entanglement entropy {ent:.4f} bits (one branch {entL:.4f}), source visibility {vis:.6f};")
    say(f"                 frozen source: kick {r['static_L']:+.5f} / {r['static_R']:+.5f}; R1 mean field: kick {r['mean_field_kick']:+.1e}, momentum std {r['mean_field_std']:.5f} (free {sig_k:.5f})")
q_sorted = np.fft.fftshift(q)
cons = max(max(abs(r['cons_L']), abs(r['cons_R']), abs(r['mean_kick'])) for r in rows)
say(f"   mine: R2 conserves momentum in each branch and gives no mean kick: largest violation {cons:.1e} (registered <= {TH.TWO_CONS:g}): "
    f"{R.check('R2: momentum conserved per branch, mean kick zero', cons <= TH.TWO_CONS, 'mine')}")
st = max(abs(r['kick_L']/r['static_L'] - 1) for r in rows)
say(f"   mine: R2 kick per branch against the frozen-source kick: largest difference {st*100:.2f}% (registered <= {TH.TWO_STATIC*100:g}%): "
    f"{R.check('R2: per-branch kick = frozen-source kick', st <= TH.TWO_STATIC, 'mine')}")
ex = lambda f: [math.log(f(rows[i + 1])/f(rows[i]))/math.log(2) for i in range(2)]
e_p, e_v = ex(lambda r: r['purity_branch'] - r['purity']), ex(lambda r: 1 - r['visibility'])
say(f"   mine: weak-field exponents in U0: loss of test-mass purity due to the split {', '.join(f'{e:.2f}' for e in e_p)}; loss of source visibility {', '.join(f'{e:.2f}' for e in e_v)} "
    f"(registered {TH.TWO_EXP}): {R.check('R2: entanglement and visibility loss are second order in U0', all(TH.TWO_EXP[0] <= e <= TH.TWO_EXP[1] for e in e_p + e_v), 'mine')}")
mf = max(abs(r['mean_field_kick']) for r in rows)
say(f"   mine: R1 (mean field of both packets): test-mass kick {mf:.1e} (registered <= {TH.TWO_R1:g}): {R.check('R1: the two pulls cancel at the centre', mf <= TH.TWO_R1, 'mine')}")
r = rows[-1]
say(f"   Reading at U0 = {r['U0']}: R2 -> the test mass is in a superposition of a kick of {abs(r['kick_L']):.4f} to the left and to the right ({abs(r['kick_L'])/sig_k:.2f} momentum spreads),")
say(f"      entangled with the source ({r['entropy']:.3f} bits); its momentum spread grows from {sig_k:.4f} to {r['std_k']:.4f}; the source's fringe visibility falls to {r['visibility']:.3f}.")
say(f"      R1 -> no kick, product state, visibility 1; the spread still grows to {r['mean_field_std']:.4f} because the mean field stretches the packet towards both places (tide).")
say("      R3 / R4 / R0 -> one of the two kicks per run (same momentum statistics as R2 over many runs).  POST-HOC notes on the two failed expectations: the frozen-source")
say(f"      kick is within {abs(rows[0]['kick_L']/rows[0]['static_L'] - 1)*100:.1f}% only at the weakest field (the source itself moves by its recoil), and the second-order law holds only below U0 ~ 0.001.")
R.data['two_body'] = [{k_: v for k_, v in r.items()} for r in rows]
R.data['two_body_q'] = q_sorted.tolist()
R.data['two_body_sig_k'] = sig_k

# ------------------------------------------------------------------------------------------------ (ii) 2D impulse model
say("\n== B2 (ii) 2D impulse model: source branches at distance d from the test mass in the directions listed; each branch alone would give the kick K n_j. ==")
say("   Test mass: Gaussian momentum distribution of std sigma_p per axis.  Entanglement = entropy of the source's reduced state (bits).")
ng, span = 256, 12.0
ax = np.linspace(-span, span, ng, endpoint=False)
PX, PY = np.meshgrid(ax, ax, indexing='ij')
dp = ax[1] - ax[0]


def gauss(cx, cy):
    g = np.exp(-((PX - cx)**2 + (PY - cy)**2)/4.0)                         # amplitude; density std 1 (= sigma_p)
    return g/math.sqrt((g*g).sum())


def spots(P):
    m_ = (P > np.roll(P, 1, 0)) & (P > np.roll(P, -1, 0)) & (P > np.roll(P, 1, 1)) & (P > np.roll(P, -1, 1)) & (P > 0.01*P.max())
    out = []
    for i, j in zip(*np.nonzero(m_)):                                      # parabolic refinement of each peak on the grid
        ox = 0.5*(P[i - 1, j] - P[i + 1, j])/(P[i - 1, j] - 2*P[i, j] + P[i + 1, j])
        oy = 0.5*(P[i, j - 1] - P[i, j + 1])/(P[i, j - 1] - 2*P[i, j] + P[i, j + 1])
        out.append((float(PX[i, j] + ox*dp), float(PY[i, j] + oy*dp)))
    return out


def entropy(rho):
    ev = np.linalg.eigvalsh(rho)
    ev = ev[ev > 1e-15]
    return float(-(ev*np.log2(ev)).sum())


Q = TH.R0_SPLIT
split = {}
for name, (angles, w) in TH.SPLITS.items():
    n = np.array([[math.cos(math.radians(a)), math.sin(math.radians(a))] for a in angles])
    w = np.array(w)
    mf_dir = w @ n
    say(f"-- split '{name}': branches at {angles} degrees, weights {', '.join(f'{v:g}' for v in w)}; mean-field kick = K x ({mf_dir[0]:+.4f}, {mf_dir[1]:+.4f}), size {np.linalg.norm(mf_dir):.4f} K; "
        f"Shannon entropy of the weights {float(-(w*np.log2(w)).sum()):.4f} bits")
    split[name] = {}
    for Kk in (TH.SPLIT_SPOTS['K_big'], 2.0, TH.SPLIT_SPOTS['K_small']):
        psis = [gauss(Kk*v[0], Kk*v[1]) for v in n]
        P_r2 = sum(wj*pj*pj for wj, pj in zip(w, psis))
        gram = np.array([[(pa*pb).sum() for pb in psis] for pa in psis])
        rho = np.sqrt(np.outer(w, w))*gram
        S = entropy(rho)
        gram_an = np.array([[math.exp(-Kk*Kk*((va - vb)**2).sum()/8) for vb in n] for va in n])
        P_mf = gauss(Kk*mf_dir[0], Kk*mf_dir[1])**2
        mean_r2 = np.array([(P_r2*PX).sum(), (P_r2*PY).sum()])/Kk
        mean_mf = np.array([(P_mf*PX).sum(), (P_mf*PY).sum()])/Kk
        sp2, sp1 = spots(P_r2), spots(P_mf)
        # weights of the R2 spots: probability nearest to each branch centre
        near = np.argmin([((PX - Kk*v[0])**2 + (PY - Kk*v[1])**2) for v in n], axis=0)
        wts = [float(P_r2[near == j].sum()) for j in range(len(n))]
        # R0 Monte Carlo: realised branch j*, burn draws at each branch place, running estimate of the occupancy feeds the field
        rng = np.random.default_rng(Q['seed'])
        js = rng.choice(len(n), size=Q['runs'], p=w)
        hit = rng.random((Q['runs'], Q['epochs'], len(n))) < np.where(np.arange(len(n))[None, None, :] == js[:, None, None], Q['p1'], Q['p0'])
        cum = np.cumsum(hit, axis=1)
        tt = np.arange(1, Q['epochs'])[None, :, None]
        est = np.concatenate([np.zeros((Q['runs'], 1, len(n))), (cum[:, :-1, :]/tt - Q['p0'])/(Q['p1'] - Q['p0'])], axis=1)      # estimate used in epoch t
        kick0 = est.mean(1) @ n                                              # in units of K
        r0 = {}
        for j in range(len(n)):
            sel = kick0[js == j]
            r0[j] = (sel.mean(0), sel.std(0), len(sel))
        r0_ok = all(np.all(np.abs(r0[j][0] - n[j]*(1 - 1/Q['epochs'])) <= 3*r0[j][1]/math.sqrt(r0[j][2]) + 1e-12) for j in r0)
        split[name][Kk] = dict(spots_r2=sp2, spots_mf=sp1, weights=wts, entropy=S, mean_r2=mean_r2.tolist(), mean_mf=mean_mf.tolist(), gram_err=float(np.abs(gram - gram_an).max()),
                               r0_mean={j: v[0].tolist() for j, v in r0.items()}, r0_std={j: v[1].tolist() for j, v in r0.items()}, r0_ok=bool(r0_ok),
                               r0_overall=kick0.mean(0).tolist(), P_r2=P_r2 if Kk != 2.0 else None, P_mf=P_mf if Kk != 2.0 else None)
        say(f"   K = {Kk:g} sigma_p:")
        say(f"      R2 (per branch)      : {len(sp2)} spot(s) at " + ', '.join(f"({a/Kk:+.2f}, {b/Kk:+.2f}) K" for a, b in sp2) + f"; weights by branch {', '.join(f'{v:.4f}' for v in wts)}; "
            f"mean kick ({mean_r2[0]:+.4f}, {mean_r2[1]:+.4f}) K; entanglement {S:.4f} bits; pairwise visibility of the source {', '.join(f'{gram[a, b]:.3f}' for a in range(len(n)) for b in range(a + 1, len(n)))}")
        say(f"      R1a / R1b (mean)     : {len(sp1)} spot at " + ', '.join(f"({a/Kk:+.2f}, {b/Kk:+.2f}) K" for a, b in sp1) + f"; mean kick ({mean_mf[0]:+.4f}, {mean_mf[1]:+.4f}) K; entanglement 0; source visibility 1")
    say(f"   any K:")
    say(f"      R3, R4, R6b          : one spot per run, at K n_j with probability w_j (over runs the same picture as R2); entanglement 0 once resolved (R3), 0 always (R4, R6b)")
    say(f"      R0 (burn record)     : one spot per run near the realised branch: mean kick given branch = " + '; '.join(f"({v[0][0]:+.3f}, {v[0][1]:+.3f}) K" for v in r0.values())
        + f"; run-to-run scatter {max(float(np.max(v[1])) for v in r0.values()):.3f} K per axis (toy burn statistics); mean over runs ({kick0.mean(0)[0]:+.3f}, {kick0.mean(0)[1]:+.3f}) K; entanglement 0")
    say(f"      R5a / R5b (settled)  : one spot, a kick towards the place O where the source was last resolved, the same in every run, whatever the branches; entanglement 0")
    say(f"      R6a (merge below eps): as R2 if the branch fields differ by more than eps at the test mass, as R1b if by less")
    say(f"      'does not gravitate' : one spot at (0, 0) (not a rule of the list; for comparison)")
ok = True
for name, (angles, w) in TH.SPLITS.items():
    n = np.array([[math.cos(math.radians(a)), math.sin(math.radians(a))] for a in angles])
    target = np.array(w) @ n
    for Kk, v in split[name].items():
        ok &= np.abs(np.array(v['mean_mf']) - target).max() <= TH.SPLIT_TOL and np.abs(np.array(v['mean_r2']) - target).max() <= TH.SPLIT_TOL and v['gram_err'] <= TH.SPLIT_TOL
say(f"\n   mine: mean kicks: 180 -> 0; 90 -> K/sqrt2 along the diagonal ({np.linalg.norm(split['90'][2.0]['mean_mf']):.6f} K); 3-way -> 0.4 K along 90 degrees "
    f"({split['3way'][2.0]['mean_mf'][1]:.6f} K); R2 has the same mean: {R.check('split: mean kicks', ok, 'mine')}")
big, small = TH.SPLIT_SPOTS['K_big'], TH.SPLIT_SPOTS['K_small']
ok_sp = all(len(split[nm][big]['spots_r2']) == len(TH.SPLITS[nm][0]) and len(split[nm][small]['spots_r2']) == 1
            and np.abs(np.array(split[nm][big]['weights']) - np.array(TH.SPLITS[nm][1])).max() <= 1e-3 for nm in TH.SPLITS)
say(f"   mine: R2 at K = {big:g} sigma_p: one spot per branch with the branch weights; at K = {small:g} sigma_p one spot: {R.check('split: number of spots and weights', ok_sp, 'mine')}")
ok_s = all(abs(split[nm][big]['entropy']/float(-(np.array(TH.SPLITS[nm][1])*np.log2(TH.SPLITS[nm][1])).sum()) - 1) <= 0.01 for nm in TH.SPLITS)
say(f"   mine: R2 entanglement at K = {big:g} sigma_p = entropy of the weights within 1% ({', '.join(f'{nm}: {split[nm][big][chr(101) + chr(110) + chr(116) + chr(114) + chr(111) + chr(112) + chr(121)]:.4f}' for nm in TH.SPLITS)} bits): "
    f"{R.check('split: entanglement = entropy of the weights when the spots are resolved', ok_s, 'mine')}")
ok_r0 = all(v['r0_ok'] for nm in split for v in split[nm].values())
say(f"   mine: R0 mean kick given the realised branch = K n_j (1 - 1/{Q['epochs']}) within 3 standard errors: {R.check('split: R0 follows the realised branch', ok_r0, 'mine')}")
say("   Point for the experiment: at 180 degrees the mean-field prediction (no kick, one spot at 0) cannot be told from 'superposed matter does not gravitate';")
say("   at 90 degrees mean field gives one definite diagonal kick of K/sqrt2, 'no gravity' gives none, and the per-branch and one-outcome rules give two spots")
say("   on the axes; the three-way split with weights 0.3/0.4/0.3 gives 0.4 K along the middle branch for mean field and three spots otherwise.")
R.data['split'] = {nm: {str(Kk): {k_: v_ for k_, v_ in v.items() if not k_.startswith('P_')} for Kk, v in d_.items()} for nm, d_ in split.items()}
np.savez_compressed(__import__('os').path.join(__import__('b_common').RES, 'b2_split_maps.npz'), axis=ax,
                    **{f"{nm}_{'big' if Kk == big else 'small'}_{rule}": v[f'P_{rule}'] for nm in split for Kk, v in split[nm].items() if v['P_r2'] is not None for rule in ('r2', 'mf')})

# ------------------------------------------------------------------------------------------------ (iii) real numbers
say("\n== B2 (iii) real numbers (arithmetic).  Source M in two places a distance dx apart, test mass m at distance d, time t. ==")
say("   K = G M m t / d^2 (single-branch kick); 'spots resolved' needs K >= sigma_p = hbar/(2 sigma_x); entangling phase between two delocalised masses ~ G M m t / (hbar d)")
hb, Gn = B.hbar, B.G
real = {}
for lab, M, m, dist, t, sx in (('QGEM / BMV pair (1e-14 kg each, 250 um, 2.5 s; test mass localised to 1 nm)', 1e-14, 1e-14, 250e-6, 2.5, 1e-9),
                               ('QGEM / BMV pair, test mass delocalised over 250 um (the proposal)', 1e-14, 1e-14, 250e-6, 2.5, 250e-6),
                               ('record sodium cluster (2.7e-22 kg) with a twin 1 um away, 12.5 ms', 2.7e-22, 2.7e-22, 1e-6, 0.0125, 1e-9),
                               ('planetoid 1e20 kg, 1 kg test mass 1000 km away, 1 s (localised to 1 nm)', 1e20, 1.0, 1e6, 1.0, 1e-9)):
    Kk = Gn*M*m*t/dist**2
    sp = hb/(2*sx)
    phase = Gn*M*m*t/(hb*dist)
    real[lab] = dict(K=Kk, sigma_p=sp, ratio=Kk/sp, phase=phase)
    say(f"   {lab}: K = {Kk:.2e} kg m/s, sigma_p = {sp:.2e}, K/sigma_p = {Kk/sp:.2e}; G M m t/(hbar d) = {phase:.2e} rad")
say("   -> for laboratory masses a localised test mass never shows separate spots (K/sigma_p ~ 1e-6); the rules differ only through phases between")
say("      delocalised masses (the entanglement experiments).  For a planetoid the spots are resolved at once by everything nearby.")
R.data['real'] = real
R.close()
