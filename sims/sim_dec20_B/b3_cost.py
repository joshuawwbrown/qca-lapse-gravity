"""Test B3: what a rule costs.  Arithmetic (plan V2: 'B3 becomes arithmetic') plus two small checks: the 1D difference pulse of two T versions
(copied from sim_dec20_critique/bubble1d.py) and the linearity of a fixed-precision T register (rule R6).  Also the row the model's author asked
for on superpositions that differ in mass/energy rather than place."""
import math

import numpy as np

import b_lib as B
import b_thresholds as TH
from b_common import Report

R = Report('b3_cost')
say = R.say
G, c, hb, mP, lP = B.G, B.c_light, B.hbar, B.m_P, B.l_P

say("== B3 (1) which-path information radiated as gravitons: N ~ (m/m_P)^2 (d w/c)^4 (order of magnitude, quadrupole) ==")
gn = {}
for lab, m, d, w in (('1e-14 kg, 100 um, 1 /s', 1e-14, 1e-4, 1.0), ('1 kg, 1 m, 1 /s', 1.0, 1.0, 1.0), ('planetoid 1e20 kg, 1 m, 1 /s', 1e20, 1.0, 1.0)):
    gn[lab] = (m/mP)**2*(d*w/c)**4
    say(f"   {lab}: {gn[lab]:.1e}")
say(f"   mass at which the number reaches 1 for d = 1 m, w = 1 /s: {mP*(c/1.0)**2:.2e} kg")
ok = all(abs(gn[k]/v - 1) <= 0.1 for k, v in TH.GRAV_N.items())
say(f"   plan: 2.6e-63 and 2.6e21: {R.check('graviton numbers', ok)}.  R2 does not make laboratory objects classical by radiation; a planetoid radiates its path at once.")
atom = G*1e20*1.0/(1e6)**2*B.m_p/hb
say(f"   A planetoid is recorded much sooner by ordinary matter: 1e20 kg in two places 1 m apart shifts the phase of ONE hydrogen atom 1000 km away by {atom:.1e} rad/s.")
R.data['gravitons'] = gn
R.data['planetoid_atom_phase_rate'] = atom

say("\n== B3 (2) the version bubble of R2: where the two T versions differ, and by how much ==")
say("   The versions differ only by the field of the split thing itself, inside a sphere of radius c t around the split.  Far from a source of mass M in two places dx apart")
say("   the difference is a dipole, |dU| ~ G M dx / (c^2 r^2).  Radius inside which it exceeds a precision eps:  r_eps = sqrt(G M dx / (c^2 eps)).")
bub = {}
for lab, M, dx, Rb in (('electron, 1 um (classical radius as its surface)', B.m_e, 1e-6, 2.8e-15), ('sodium cluster 2.8e-22 kg, 133 nm', 2.82e-22, 133e-9, 4e-9), ('QGEM mass 1e-14 kg, 250 um', 1e-14, 250e-6, 1e-6),
                       ('1 kg, 1 m', 1.0, 1.0, 0.05), ('planetoid 1e20 kg, 1 m', 1e20, 1.0, 2.0e5)):
    surf = G*M/(c*c*Rb)
    row = dict(surface_dU=surf)
    for en, eps in (('clock precision 7.6e-21', 7.6e-21), ('2^-202 (one nucleon at the Earth radius)', 2.0**-202)):
        r = math.sqrt(G*M*dx/(c*c*eps))
        row[en] = dict(r=r, cells=4/3*math.pi*(r/lP)**3 if r > Rb else 0.0)
    bub[lab] = row
    say(f"   {lab}: largest difference (at the surface, radius {Rb:g} m) {surf:.2e};  r_eps = {row['clock precision 7.6e-21']['r']:.2e} m for eps = 7.6e-21"
        f"{' (inside the body: the versions never differ by eps)' if row['clock precision 7.6e-21']['r'] < Rb else ''},  {row['2^-202 (one nucleon at the Earth radius)']['r']:.2e} m for eps = 2^-202")
say(f"   plan: QGEM surface difference 7.4e-36 ({bub['QGEM mass 1e-14 kg, 250 um']['surface_dU']:.2e}), clocks 7.6e-21, one nucleon at the Earth's radius 2.0e-61 ({G*B.m_p/(c*c*6.371e6):.2e}): "
    f"{R.check('R6 numbers', abs(bub['QGEM mass 1e-14 kg, 250 um']['surface_dU']/TH.R6_NUM['qgem_surface'] - 1) <= TH.R6_NUM['tol'] and abs(G*B.m_p/(c*c*6.371e6)/TH.R6_NUM['nucleon'] - 1) <= TH.R6_NUM['tol'])}")
say("   So with T stored to the precision clocks demand (7.6e-21) and equal-within-precision versions merged (R6a), no laboratory superposition ever needs a second")
say(f"   version; gravity-mediated entanglement of the QGEM masses needs eps below {bub['QGEM mass 1e-14 kg, 250 um']['surface_dU']:.1e} ({-math.log2(bub['QGEM mass 1e-14 kg, 250 um']['surface_dU']):.0f} bits).")
say("   Storage without merging: every cell inside c t holds ten tallies per live version, and the number of versions doubles with each independent split inside the bubble")
say("   (the same growth as the board's amplitude table, REVIEW.md conflict C7).  In the static limit a version is a FUNCTION of the branch label (the field of that")
say("   branch's matter), so it need not be stored separately from the table; only the outgoing difference pulses are new data.")
R.data['bubble'] = bub

say("\n== B3 (3) does keeping two outcomes cost twice the T?  (reading of REVIEW.md rule 20 plus arithmetic; not a simulation) ==")
say("   Rule 20: a packet's T cost per tick is its energy, the same in every branch of a place superposition, charged once.  A split into two places changes WHERE the")
say("   deficit sits, not how much is spent: the T bill is not doubled under any rule.  What a second version adds is the difference field; its energy scale is E_G:")
cost = {}
for lab, M, Rb, dx in (('sodium cluster', 2.82e-22, 4e-9, 133e-9), ('QGEM mass', 1e-14, 1e-6, 250e-6), ('planetoid 1e20 kg split by 1 m', 1e20, 2.0e5, 1.0)):
    EG = G*M*M*(6/(5*Rb) - 1/dx) if dx > 2*Rb else G*M*M*dx*dx/(2*Rb**3)
    cost[lab] = dict(E_G=EG, ratio=EG/(M*c*c), rate=EG/hb)
    say(f"   {lab}: E_G = {EG:.2e} J = {EG/(M*c*c):.1e} of the object's own energy m c^2;  E_G/hbar = {EG/hb:.2e} /s")
R.data['cost'] = cost

say("\n== B3 (4) 1D check: do two T versions ever become identical again?  Wave equation, source stays / source makes a trip of 40 cells and returns ==")
Nn, dt, w_ = 8192, 0.5, 6.0
xg = np.arange(Nn) - Nn//2
marks = (1200, 2400, 4800, 6400)


def run(path, Tn):
    p0 = np.zeros(Nn)
    p1 = np.zeros(Nn)
    out = []
    for t in range(Tn):
        lap = np.roll(p1, 1) + np.roll(p1, -1) - 2*p1
        p2 = 2*p1 - p0 + dt*dt*(lap - np.exp(-(xg - path(t*dt))**2/(2*w_*w_)))
        p0, p1 = p1, p2
        if t in marks:
            out.append(p1.copy())
    return out


Astay, Atrip = run(lambda t: 0.0, 6401), run(lambda t: 40.0*np.sin(np.pi*min(t, 400.0)/400.0)**2, 6401)
dm = []
for mk_, a, b in zip(marks, Astay, Atrip):
    d_ = b - a
    dm.append(float(np.abs(d_).max()))
    say(f"   t = {mk_*dt:6.0f}: largest |difference| {dm[-1]:.4e} at |x| = {abs(int(xg[np.argmax(np.abs(d_))]))}; integral of |difference| {np.abs(d_).sum():.3e}")
say(f"   plan: the difference pulse does not decay in 1D: change between first and last mark {abs(dm[-1]/dm[0] - 1)*100:.3f}% (registered <= {TH.BUBBLE_DECAY*100:g}%): "
    f"{R.check('1D difference pulse never decays', abs(dm[-1]/dm[0] - 1) <= TH.BUBBLE_DECAY)}")
say("   So in 1D versions never re-merge on their own after the source recombines; in 3D the pulse falls as 1/r and drops below any fixed precision at a finite radius.")
R.data['bubble1d'] = dict(marks=[m_*dt for m_ in marks], max_difference=dm)

say("\n== B3 (5) R6: a T register of fixed precision must carry, or small sources stop adding up ==")
eps, n_src, each = 1.0, 10**6, 0.3
reg = 0.0
for _ in range(n_src):
    reg = round((reg + each)/eps)*eps                       # each contribution rounded into the register as it arrives
acc, reg2 = 0.0, 0.0
for _ in range(n_src):
    acc += each
    k_ = math.floor(acc/eps)
    reg2 += k_*eps
    acc -= k_*eps                                           # remainder kept (carry)
say(f"   {n_src} sources of {each} eps each: rounded one by one the register holds {reg:g} eps; with a carried remainder {reg2:g} eps (true sum {n_src*each:g} eps)")
say(f"   mine: {R.check('R6 needs carry to stay linear', reg == 0.0 and abs(reg2 - n_src*each) <= 1.0, 'mine')}.  Without carry N small masses do not gravitate N times as much (test A: 202 bits otherwise).")
R.data['r6_linear'] = dict(rounded=reg, carried=reg2, true=n_src*each)

say("\n== B3 (6) superpositions that differ in mass / energy rather than place (author's question: 'could mass be one of the possible splits?') ==")
say("   Yes: any superposition of two energy levels is a superposition of two masses, dM = dE/c^2, in the SAME place.  The branch fields then differ as a monopole,")
say("   dU(r) = G dM/(c^2 r), by the fraction dM/M of the object's own field.")
ms = {}
for lab, dE_eV, M in (('Sr-87 optical clock superposition (1.78 eV)', 1.7765, 86.909*B.u), ('Fe-57 nuclear level (14.4 keV)', 14.4e3, 56.935*B.u),
                      ('neutrino flavour state: mass states m3 - m1 >= 0.05 eV (sqrt of 2.5e-3 eV^2, recalled)', 0.05, None),
                      ('same neutrino at 1 MeV: energies of the mass states differ by dm^2/(2E)', 2.5e-3/(2*1e6), None)):
    dM = dE_eV*B.eV/c**2
    ms[lab] = dict(dM=dM, frac=(dM/M if M else None), dU_1m=G*dM/(c*c*1.0), phase_1kg=G*dM*1.0*1.0/(hb*0.1), EG_rate=G*dM*dM/(1e-10*hb))
    say(f"   {lab}: dM = {dM:.2e} kg" + (f" = {dM/M:.1e} of the mass" if M else '') + f"; field difference at 1 m: dU = {G*dM/(c*c):.1e} ({-math.log2(G*dM/(c*c)):.0f} bits); "
        f"phase it writes on a 1 kg mass 0.1 m away in 1 s: {ms[lab]['phase_1kg']:.1e} rad; G dM^2/(1e-10 m)/hbar = {ms[lab]['EG_rate']:.1e} /s")
red = 1.7765*B.eV/hb*(G*5.972e24/(6.371e6*c*c))
say(f"   What IS measured is the other direction: the two branches of a clock superposition pick up phase in the Earth's field at rates differing by dE U/hbar = {red:.2e} rad/s")
say("   (the gravitational redshift; Bothwell et al. 2022 resolve it across 1 mm).  So gravity ACTS on each mass branch separately, as it does on each place branch (COW 1975).")
say("   What each rule says about the field such a state SOURCES: R2 one field per mass branch (difference above); R1a/R1b the mean mass; R3 resolution at E_G/hbar (column")
say("   above: never); R0 the burn rate differs between the branches only by dM/M, so the record separates them (dM/M)^2 times slower than a place split (scaling argument, not run); R4/R5 a hidden or settled mass;")
say("   R6 merged (the difference is below any plausible eps).  No rule is distinguished by these states, and none is excluded by them.")
say("   Note for rule 20: 'the same T cost in every branch' is exact only for place splits; for an energy superposition the cost differs between branches by dM/M")
say("   (2e-11 for a clock atom).  Total energy is conserved, so the difference is balanced by the photon that was or was not absorbed: only its location differs.")
R.data['mass_superposition'] = ms
R.data['clock_redshift_phase_rate'] = red
R.close()
