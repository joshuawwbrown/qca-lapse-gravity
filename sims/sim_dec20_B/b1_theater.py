"""Test B1: no-signalling theater with recombination, source visibility against which-path knowledge, and gravity-mediated entanglement,
for every rule, on the single kernel of b_kernel.py."""
import math

import numpy as np

import b_kernel as K
import b_lib as B
import b_thresholds as TH
from b_common import Report

R = Report('b1_theater')
say = R.say
C = TH.TH1
mk = lambda U0: K.Theater(C, U0, lamT=TH.R3_LAMBDA_T, burn=TH.R0, eps_over_U0=TH.R6['eps_over_U0'], r5b=TH.R5B)
say(f"== B1 (a) signalling.  Ring {C['N']}, probe m {C['m']}, k {C['k']} (0.447 c), starts at {C['x0']:g}, T {C['T']}; source places L = {C['xL']:g} (on the probe's path), "
    f"R = {C['xR']:g}; before the split it sat at O = {C['xO']:g}; U = U0/(1 + (d/{C['w']:g})^2), enters the coin angle only ==")
say("   Alice holds the qubit entangled with the place and measures Z (learns the place, posts it) or X at t = 0.  Bob records the probe's cell and the")
say("   port of the source recombined at angle theta.  TV = total-variation distance of Bob's statistics between Alice-Z and Alice-X.")
tv = {}
for U0 in C['U0']:
    th = mk(U0)
    for rule in K.RULES:
        if rule == 'R0' and U0 != C['U0'][-1]:
            continue
        tv[(rule, U0)] = {ang: th.tv(rule, ang) for ang in TH.ANGLES}
    tv[('PLPR', U0)] = 0.5*np.abs((np.abs(th.full(K.L_))**2).sum(0) - (np.abs(th.full(K.R_))**2).sum(0)).sum()
Um = C['U0'][-1]
say(f"   at U0 = {Um}:  rule      | probe only       | joint, theta = 0  | joint, pi/8       | joint, pi/4")
for rule in K.RULES:
    t = tv[(rule, Um)]
    say(f"                  {rule:9s} | {t[0.0][1]:.3e}        | " + ' | '.join(f"{t[a][0]:.3e}        " for a in TH.ANGLES))
say(f"   for scale: TV between the probe distributions with the source at L and at R (what one probe can tell): "
    + ', '.join(f"U0 {u:g}: {tv[('PLPR', u)]:.3e}" for u in C['U0']))


def expo(vals):
    return [math.log(vals[i + 1]/vals[i])/math.log(C['U0'][i + 1]/C['U0'][i]) for i in range(len(vals) - 1)]


worst = lambda rule: max(max(v) for (r_, _u), d in tv.items() if r_ == rule for v in d.values())
for rule in ('R2', 'R0', 'R3'):
    say(f"   plan: {rule} at the numerical floor: largest TV over U0 and angles {worst(rule):.1e} (registered <= {TH.FLOOR:g}): {R.check(f'{rule} does not signal', worst(rule) <= TH.FLOOR)}")
for rule in ('R1b', 'R6a', 'R6b', 'R5b_far'):
    say(f"   mine: {rule}: largest TV {worst(rule):.1e} (registered <= {TH.FLOOR:g}): {R.check(f'{rule} does not signal', worst(rule) <= TH.FLOOR, 'mine')}")
e1 = expo([tv[('R1a', u)][0.0][1] for u in C['U0']])
say(f"   plan: R1a probe-only TV: " + ', '.join(f"{tv[('R1a', u)][0.0][1]:.3e}" for u in C['U0']) + f"; exponents {', '.join(f'{e:.2f}' for e in e1)} (registered {TH.R1A_EXP}): "
    f"{R.check('R1a signals at second order in U0 (probe only)', all(TH.R1A_EXP[0] <= e <= TH.R1A_EXP[1] for e in e1))};  size at U0 = {Um}: "
    f"{R.check('R1a probe-only TV size', TH.R1A_SIZE[0] <= tv[('R1a', Um)][0.0][1] <= TH.R1A_SIZE[1], 'mine')}")
e1j = expo([tv[('R1a', u)][0.0][0] for u in C['U0']])
say(f"   mine: R1a joint TV at theta = 0: " + ', '.join(f"{tv[('R1a', u)][0.0][0]:.3e}" for u in C['U0']) + f"; exponents {', '.join(f'{e:.2f}' for e in e1j)} (registered {TH.R1A_JOINT_EXP}): "
    f"{R.check('R1a signals at FIRST order once Bob also reads the place', all(TH.R1A_JOINT_EXP[0] <= e <= TH.R1A_JOINT_EXP[1] for e in e1j), 'mine')}")
e5 = expo([tv[('R5a', u)][0.0][1] for u in C['U0']])
say(f"   plan: R5a probe-only TV: " + ', '.join(f"{tv[('R5a', u)][0.0][1]:.3e}" for u in C['U0']) + f"; exponents {', '.join(f'{e:.2f}' for e in e5)} (registered {TH.R5A_EXP}): "
    f"{R.check('R5a signals at first order in U0', all(TH.R5A_EXP[0] <= e <= TH.R5A_EXP[1] for e in e5))}")
lp, st = B.r4_lp([0.0, math.pi/8])
lp1 = [B.r4_lp([a])[0] for a in (0.0, math.pi/8)]
say(f"   plan: R4, hidden place read perfectly (many probes), best case over ALL ways to complete the rule: summed TV over Bob's angles 0 and pi/8 = {lp:.4f} "
    f"(registered {TH.R4_LP[0]} +- {TH.R4_LP[1]}, and >= {TH.R4_MIN}): {R.check('R4 must signal (linear programme)', abs(lp - TH.R4_LP[0]) <= TH.R4_LP[1] and lp >= TH.R4_MIN and st == 0)}")
say(f"         (one angle alone can be hidden: {lp1[0]:.4f}, {lp1[1]:.4f}; Bob's free choice between two angles cannot)")
r4w = [tv[('R4', u)][0.0][0]/(0.5*tv[('PLPR', u)]) for u in C['U0']]
say(f"   mine: R4 with ONE weak probe (outcomes by the Born rule, blind to h): joint TV at theta = 0 = " + ', '.join(f"{tv[('R4', u)][0.0][0]:.3e}" for u in C['U0'])
    + f" = {', '.join(f'{v:.4f}' for v in r4w)} x 0.5 TV(P_L, P_R) (registered 1 +- {TH.R4_WEAK}): {R.check('R4 weak-probe signal = half the readable difference', all(abs(v - 1) <= TH.R4_WEAK for v in r4w), 'mine')}")
nr = max(v[0] for v in tv[('R5b_near', Um)].values())
say(f"   mine: R5b, posting {TH.R5B['far']} cells up a spur (news cannot arrive in {C['T']} ticks): {worst('R5b_far'):.1e};  posting on the ring at {TH.R5B['x_alice']:g}: {nr:.3e} "
    f"(registered >= {TH.R5B['near_min']:g}; inside the light cone, an ordinary message): {R.check('R5b signals only inside the light cone of the posting', nr >= TH.R5B['near_min'], 'mine')}")
e6 = expo([tv[('R6a_cond', u)][0.0][1] for u in C['U0']])
say(f"   mine: R6a with the merged mean conditioned on postings (eps = {TH.R6['eps_over_U0']} U0): probe-only TV " + ', '.join(f"{tv[('R6a_cond', u)][0.0][1]:.3e}" for u in C['U0'])
    + f"; exponents {', '.join(f'{e:.2f}' for e in e6)} (registered {TH.R6['cond_exp']}): {R.check('R6a with a conditioned merged mean signals at second order', all(TH.R6['cond_exp'][0] <= e <= TH.R6['cond_exp'][1] for e in e6), 'mine')}")
R.data['tv'] = {f"{r_}|{u}": {f"{a:.4f}": dict(joint=v[0], probe=v[1]) for a, v in d.items()} for (r_, u), d in tv.items() if r_ != 'PLPR'}
R.data['tv_PL_PR'] = {str(u): tv[('PLPR', u)] for u in C['U0']}
R.data['r4_lp'] = dict(two_angles=lp, single=lp1)

# ------------------------------------------------------------------------------------------------ (b) visibility against which-path knowledge
say(f"\n== B1 (b) source prepared in (L + R)/sqrt2, no Alice: fringe visibility V of the source after the probe has passed, and D = how well the probe")
say(f"   states tell 'L' from 'R' (trace distance).  Quantum mechanics allows V^2 + D^2 <= 1.  U0 = {Um} ==")
th = mk(Um)
vd = {rule: th.vis_dist(rule) for rule in K.RULES}
for rule in K.RULES:
    V, D = vd[rule]
    say(f"   {rule:9s}: V = {V:.9f}, D = {D:.3e}, V^2 + D^2 - 1 = {V*V + D*D - 1:+.2e}")
ok = abs(vd['R2'][0]**2 + vd['R2'][1]**2 - 1) <= TH.VD_TOL
say(f"   mine: R2: V^2 + D^2 = 1: {R.check('R2 trades visibility for which-path knowledge exactly', ok, 'mine')}")
ok = all(abs(vd[r_][0] - 1) <= TH.VD_TOL and vd[r_][1] <= 1e-6 for r_ in ('R1a', 'R1b', 'R5a'))
say(f"   mine: R1a, R1b, R5a: V = 1 and D = 0: {R.check('mean-field and settled rules leave the source coherent and the probe ignorant', ok, 'mine')}")
ok = abs(vd['R3'][0] - math.exp(-TH.R3_LAMBDA_T)*vd['R2'][0]) <= TH.VD_TOL
say(f"   mine: R3: V = exp(-lambda T) V(R2) = {math.exp(-TH.R3_LAMBDA_T)*vd['R2'][0]:.9f}: {R.check('R3 visibility', ok, 'mine')}")
o = math.sqrt(TH.R0['p0']*TH.R0['p1']) + math.sqrt((1 - TH.R0['p0'])*(1 - TH.R0['p1']))
ok = abs(vd['R0'][0] - o**(2*TH.R0['K'])) <= TH.VD_TOL
say(f"   mine: R0: V = overlap of the two branches' burn records = {o**(2*TH.R0['K']):.9f}: {R.check('R0 visibility = record overlap', ok, 'mine')}")
ok = abs(vd['R4'][0] - 1) <= TH.VD_TOL and vd['R4'][0]**2 + vd['R4'][1]**2 > 1 + 1e-9
say(f"   mine: R4: V = 1 with D > 0, bound broken by {vd['R4'][0]**2 + vd['R4'][1]**2 - 1:.2e}: {R.check('R4 breaks the visibility / which-path bound', ok, 'mine')}")
say(f"   R6b: V = {vd['R6b'][0]:.1e} (registered <= 1e-9): {R.check('R6b destroys every superposition at the first merge', vd['R6b'][0] <= 1e-9, 'mine')}")
R.data['vis_dist'] = {r_: dict(V=v[0], D=v[1]) for r_, v in vd.items()}

# ------------------------------------------------------------------------------------------------ (c) gravity-mediated entanglement
Gc = TH.GIE
N = Gc['N']
say(f"\n== B1 (c) two superposed masses (BMV / QGEM toy).  Source: places {Gc['a']}; second mass: two rest packets at {Gc['b']} (m {Gc['m']}, sigma {Gc['sig']:g}); "
    f"T {Gc['T']}, U0 {Gc['U0']}, ring {N} ==")
probe = (B.packet(N, Gc['b'][0], Gc['sig'], 0.0, Gc['m']) + B.packet(N, Gc['b'][1], Gc['sig'], 0.0, Gc['m']))
probe /= np.linalg.norm(probe)
cfg = dict(N=N, m=Gc['m'], T=Gc['T'], w=Gc['w'], xL=Gc['a'][0], xR=Gc['a'][1], xO=0.5*(Gc['a'][0] + Gc['a'][1]))
tg = K.Theater(cfg, Gc['U0'], lamT=TH.R3_LAMBDA_T, burn=TH.R0, eps_over_U0=TH.R6['eps_over_U0'], probe=probe)
Ua = lambda xs, xb: Gc['U0']/(1 + ((xb - xs)/Gc['w'])**2)
ph = {(i, j): -Gc['m']*math.exp(-Ua(Gc['a'][i], Gc['b'][j]))*Gc['T'] for i in (0, 1) for j in (0, 1)}
dphi = ph[(0, 0)] + ph[(1, 1)] - ph[(0, 1)] - ph[(1, 0)]
neg_pred = 0.5*abs(math.sin(dphi/2))
neg = {}
for rule in ('R2', 'R1a', 'R1b', 'R3', 'R4', 'R5a', 'R0', 'R6a', 'R6b'):
    neg[rule] = tg.negativity(rule)
    say(f"   {rule:5s}: negativity {neg[rule][0]:.6f}   (smallest eigenvalue of the partial transpose {neg[rule][1]:+.2e}; trace {neg[rule][2]:.9f})")
say(f"   two-path estimate for R2: entangling phase {dphi:+.4f} rad -> 0.5 |sin(dphi/2)| = {neg_pred:.6f}; kernel / estimate = {neg['R2'][0]/neg_pred:.4f} "
    f"(registered 1 +- {TH.GIE_R2}): {R.check('R2 entangles the two masses (negativity = two-path estimate)', abs(neg['R2'][0]/neg_pred - 1) <= TH.GIE_R2, 'mine')}")
zs = max(neg[r_][0] for r_ in ('R1a', 'R1b', 'R4', 'R5a', 'R0', 'R6b'))
say(f"   R1a, R1b, R4, R5a, R0, R6b: largest negativity {zs:.1e} (registered <= {TH.GIE_ZERO:g}): {R.check('classical-field rules never entangle', zs <= TH.GIE_ZERO, 'mine')}")
r3 = neg['R3'][0]/neg['R2'][0]
say(f"   R3: negativity / R2 = {r3:.5f}; exp(-lambda T) = {math.exp(-TH.R3_LAMBDA_T):.5f} (registered within {TH.GIE_R3*100:g}%): "
    f"{R.check('R3 entanglement decays as exp(-lambda T)', abs(r3/math.exp(-TH.R3_LAMBDA_T) - 1) <= TH.GIE_R3, 'mine')}")
# POST-HOC (after the first run, kept in results/b1_theater_firstrun.txt): why the two expectations above failed.  Nothing new is registered.
oLR = abs(np.vdot(tg.full(K.L_), tg.full(K.R_)))
kick = Gc['m']*Gc['T']*Gc['U0']*2*(80/Gc['w']**2)/(1 + (80/Gc['w'])**2)**2
say(f"   POST-HOC: the R2 state is pure, so negativity = 0.5 sqrt(1 - |<probe_L|probe_R>|^2) = {0.5*math.sqrt(1 - oLR**2):.6f} (kernel {neg['R2'][0]:.6f}): the kernel is right and the")
say(f"      two-path estimate is too low because each packet is also kicked: m U' T = {kick:.4f} rad/cell at 80 cells against a momentum spread 1/(2 sigma) = {1/(2*Gc['sig']):.4f}.")
lam_scan = {}
for lt in (0.25, 0.5, 1.0, 2.0, 4.0, 8.0):
    t3 = K.Theater(cfg, Gc['U0'], lamT=lt, probe=probe)
    lam_scan[lt] = t3.negativity('R3')[0]/neg['R2'][0]
say("      R3 negativity / R2 against lambda T: " + ', '.join(f"{lt:g}: {v:.4f} (exp(-lambda T) = {math.exp(-lt):.4f})" for lt, v in lam_scan.items()))
say(f"      -> with branches that are not orthogonal the entanglement falls FASTER than exp(-lambda T) (towards exp(-lambda T) x {math.sqrt(1 - oLR**2):.3f}); it never revives.")
R.data['gie_posthoc'] = dict(overlap=oLR, pure_state_negativity=0.5*math.sqrt(1 - oLR**2), r3_scan={str(k): v_ for k, v_ in lam_scan.items()})
say(f"   R6a (eps = {TH.R6['eps_over_U0']} U0; the versions still differ by more than eps in the near tail of the second mass's packets): negativity / R2 = {neg['R6a'][0]/neg['R2'][0]:.4f}")
# R6a against the merge threshold: entanglement disappears once the versions differ by less than eps everywhere the second mass sits
scan = {}
for e_ in (0.001, 0.01, 0.03, 0.06, 0.1, 0.3, 1.01):
    t6 = K.Theater(cfg, Gc['U0'], eps_over_U0=e_, probe=probe)
    scan[e_] = t6.negativity('R6a')[0]/neg['R2'][0]
say("   R6a, negativity / R2 against eps / U0: " + ', '.join(f"{e_:g}: {v:.4f}" for e_, v in scan.items())
    + f"   (version difference at the centre of the nearer packet: {abs(Ua(Gc['a'][1], Gc['b'][0]) - Ua(Gc['a'][0], Gc['b'][0]))/Gc['U0']:.4f} U0; 0.17 U0 three sigma nearer)")
# Bose et al. numbers (REVIEW.md prediction 1): two qubits with phases on RL and LR
v = 0.5*np.array([1, np.exp(-0.126j), np.exp(0.439j), 1])
bmv = B.negativity(np.outer(v, v.conj()), 2, 2)[0]
say(f"   arithmetic check, Bose et al. phases +0.439 / -0.126 rad: negativity {bmv:.4f} (registered {TH.BMV_NEG[0]} +- {TH.BMV_NEG[1]}): {R.check('BMV negativity 0.078', abs(bmv - TH.BMV_NEG[0]) <= TH.BMV_NEG[1])}")
R.data['gie'] = dict(negativity={r_: v_[0] for r_, v_ in neg.items()}, two_path_estimate=neg_pred, dphi=dphi, r6a_scan={str(k): v_ for k, v_ in scan.items()}, bmv=bmv)
R.close()
