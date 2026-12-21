"""Test A bit budget: how many bits the per-tick coin angle (and the U register) must carry, as a function of tick length, and what the
'jagged integer edges' would look like.  Arithmetic; the two carry coefficients are read from results/a2_carry.json (measured), the rounded
rule's noise factor from results/a1_round.json.  b counts bits of one radian (quantum eps = 2^-b rad); for a full turn add 2.65 bits.
Observational inputs: Bothwell et al., Nature 602, 420 (2022): fractional frequency uncertainty 7.6e-21 across a 1 mm Sr sample (gradient
-9.8(2.3)e-20 /mm measured); MICROSCOPE final, PRL 129, 121102 (2022): eta(Ti, Pt) = [-1.5 +- 2.3 +- 1.5] e-15 (2.7e-15 combined), both looked up
21 Dec; 70 s atom-interferometer hold and 47 TW Earth heat as used in REVIEW.md rule 10 and interesting_findings.md item 5 (not re-checked);
cell bound 8.0e-28 m from REVIEW.md prediction 4 (not re-checked)."""
import json
import math
import os

import a_lib as A
import a_thresholds as TH
from a_common import Report, RES

R = Report('a3_budget')
say = R.say
carry = json.load(open(os.path.join(RES, 'a2_carry.json')))
rnd = json.load(open(os.path.join(RES, 'a1_round.json')))
c_loss, c_heat = carry['loss_coef'], carry['heat_coef']
hbar, c, G, tP = A.hbar, A.c_light, A.G, A.t_P
tmax = A.TICK_MAX
smax = tmax/tP
w_e, w_p = A.m_e*c*c/hbar, A.m_p*c*c/hbar                     # Compton angular frequencies
w_opt = 2*math.pi*4.2922800422987e14                           # Sr clock transition
res_clock = 7.6e-21
g0, g710 = 9.81, 3.986004e14/(6.371e6 + 7.1e5)**2
lg = math.log2

say("== A-budget: angles per tick ==")
say(f"   Planck tick {tP:.4e} s; longest tick allowed by the cell bound {A.CELL_BOUND:g} m: {tmax:.3e} s = {smax:.3e} Planck ticks ({lg(smax):.1f} bits)")
for n, w in (('electron', w_e), ('proton', w_p), ('Sr optical transition', w_opt)):
    say(f"   {n:22s}: {w*tP:.4e} rad per Planck tick, {w*tmax:.4e} rad per longest tick")

rows = []


def row(key, label, bP, slope, note):
    """bP = bits needed at the Planck tick; bits at tick tau = bP - slope * log2(tau / t_P)"""
    rows.append(dict(key=key, label=label, b_planck=bP, slope=slope, b_max_tick=bP - slope*lg(smax), note=note))


# rounded rule
b_jila = lg(1/(w_opt*tP*res_clock))
row('round_clock_atom', 'rounded: clock redshift, atom-level angle (plan V2)', b_jila, 1.0,
    'Sr transition angle resolved to 7.6e-21: sawtooth error of the clock frequency against height')
b_jila_e = lg(1/(w_e*tP*res_clock))
row('round_clock_electron', 'rounded: clock redshift, electron angle (model: angles live on constituents)', b_jila_e, 1.0,
    'transition frequency scales with the electron angle; fractional sawtooth eps/(2 theta_e) against height')
b_cliff = lg(1/(w_p*tP*g710*0.01/c**2))
row('round_cliff', 'rounded: no cliff across a 1 cm body at 710 km (MICROSCOPE mass), nucleon angle', b_cliff, 1.0,
    'below this a body sits between steps: no weight, then a kick at each step')
b_zero = lg(1/(w_e*tP))
row('round_electron_nonzero', 'rounded: electron angle at least one quantum (else it rounds to massless)', b_zero, 1.0, 'floor')
# carry rule
b_coh = 0.5*lg(c_loss*70.0/tP)
row('carry_coherence', f'carry: overlap loss {c_loss:.3f} eps^2 per tick below 1 in a 70 s interferometer hold', b_coh, 0.5,
    'spontaneous loss of fringe contrast, same for every species (rate set by eps and the tick, not by mass)')
P_allowed = 47e12/(5.972e24/A.m_p)
b_heat = 0.5*lg(c_heat*hbar/(tP*tP*P_allowed))
row('carry_heat', f'carry: heating {c_heat:.3f} eps^2 hbar/tick per tick per nucleon below 47 TW for the Earth', b_heat, 1.0,
    'each lost quantum lands at |k| > pi/4, energy of order hbar/tick: anomalous heat in all matter')
for r in rows:
    say(f"   {r['label']}: b > {r['b_planck']:.1f} (Planck tick), {r['b_max_tick']:.1f} (longest tick); falls by {r['slope']:g} bit per doubling of the tick")
say("\n== A-budget: bits of a radian against tick length ==")
ticks = (1.0, 1e2, 1e4, 1e6, smax)
say("   constraint                                                              | " + ' | '.join(f"tick {s:8.2e} t_P" for s in ticks))
say("   (cell = c x tick, m)                                                    | " + ' | '.join(f"{s*tP*c:17.2e}" for s in ticks))
for r in rows:
    say(f"   {r['label'][:72]:72s}| " + ' | '.join(f"{r['b_planck'] - r['slope']*lg(s):17.1f}" for s in ticks))
# U register (dimensionless, independent of the tick)
b_u = lg(1/res_clock)
U_nuc = G*A.m_p/(6.371e6*c*c)
b_un = lg(1/U_nuc)
say(f"\n   U register (tally read as f = exp(-U); no tick dependence): resolution {res_clock:g} of range 1 -> {b_u:.1f} bits (a coarser U gives every clock the same staircase);")
say(f"   one nucleon at the Earth's radius adds U = {U_nuc:.2e}: {b_un:.1f} bits if contributions are rounded one by one without carry (links to rule R6 of test B)")

say("\n== registered comparisons ==")
say(f"   JILA, atom-level: {b_jila:.1f} / {rows[0]['b_max_tick']:.1f} (registered {TH.BITS_JILA[0]} / {TH.BITS_JILA[1]} +- {TH.BITS_JILA[2]}): "
    f"{R.check('bits: clock redshift, rounded rule', abs(b_jila - TH.BITS_JILA[0]) <= TH.BITS_JILA[2] and abs(rows[0]['b_max_tick'] - TH.BITS_JILA[1]) <= TH.BITS_JILA[2])}")
say(f"   MICROSCOPE staircase: {b_cliff:.1f} (registered {TH.BITS_MICROSCOPE[0]} +- {TH.BITS_MICROSCOPE[1]}): {R.check('bits: MICROSCOPE staircase', abs(b_cliff - TH.BITS_MICROSCOPE[0]) <= TH.BITS_MICROSCOPE[1])}")
say(f"   carry, 70 s coherence with the measured coefficient {c_loss:.4f}: {b_coh:.1f} (registered {TH.BITS_CARRY_COH[0]} +- {TH.BITS_CARRY_COH[1]}): "
    f"{R.check('bits: carry loss against 70 s coherence', abs(b_coh - TH.BITS_CARRY_COH[0]) <= TH.BITS_CARRY_COH[1])}")
say(f"   carry, Earth heat with the measured heating coefficient {c_heat:.4f}: {b_heat:.1f} (registered {TH.BITS_CARRY_HEAT[0]} +- {TH.BITS_CARRY_HEAT[1]}): "
    f"{R.check('bits: carry loss against the Earth heat', abs(b_heat - TH.BITS_CARRY_HEAT[0]) <= TH.BITS_CARRY_HEAT[1])}")
say(f"   U register: {b_u:.1f} (registered {TH.BITS_U_CLOCK[0]} +- {TH.BITS_U_CLOCK[1]}): {R.check('bits: U register against clocks', abs(b_u - TH.BITS_U_CLOCK[0]) <= TH.BITS_U_CLOCK[1])};   "
    f"one nucleon: {b_un:.1f} (registered {TH.BITS_U_NUCLEON[0]} +- {TH.BITS_U_NUCLEON[1]}): {R.check('bits: one nucleon at the Earth radius', abs(b_un - TH.BITS_U_NUCLEON[0]) <= TH.BITS_U_NUCLEON[1])}")

# ---------------------------------------------------------------------------------------------- derived lengths and times (analysis, not registered)
say("\n== what the jaggedness would look like (analysis from the runs; not registered) ==")
gc = g0/c**2
for lab, bb in (('at the electron-angle clock bound', b_jila_e), ('at the atom-level clock bound', b_jila), ('at the Earth-heat bound', b_heat)):
    eps = 2.0**-bb
    say(f"   {lab} (b = {bb:.1f}, Planck tick): height of one tread for the electron angle {eps/(w_e*tP*gc):.2e} m, for a nucleon {eps/(w_p*tP*gc):.2e} m "
        f"(Planck cell {tP*c:.2e} m)")
say(f"   rounded rule, step shorter than a cell: frozen angle error of rms eps/sqrt(12) per cell.  Measured (a1_round section 3): fall error of a packet")
say(f"      = K (eps/sqrt12) sqrt(sum rho'^2)/(theta g) with K = " + ', '.join(f"{v['K_round']:.2f}" for v in rnd['noise'].values())
    + " at sigma = " + ', '.join(rnd['noise'].keys()) + " cells for the rounding rule (falling with sigma) and K = "
    + ', '.join(f"{v['K_white']:.2f}" for v in rnd['noise'].values()) + " for an explicit white error.")
sig_m, eta = 1e-15, 2.7e-15
b_noise = lg(0.1084*c**2.5/(sig_m**1.5*w_p*g710*eta*math.sqrt(tP)))
say(f"      If K = 1 held for one nucleon localised to 1e-15 m, eta < 2.7e-15 would need b > {b_noise:.1f} at the Planck tick ({b_noise - 0.5*lg(smax):.1f} at the longest tick).")
say("      NOT a bound: K falls with packet size in the runs, a test mass averages over ~1e26 nucleons, and the error is a static potential (it cannot")
say("      build up over an orbit).  The clock rows above are the usable bounds for the rounded rule.")
t_deph = 0.3/(w_e*tP*gc*tP*c)                                 # ticks x 2^-b: neighbour accumulators 0.3 turn apart (a2_carry section 5: loss ratio 0.36 at 0.16 turn, 1.0 at 1.6)
say(f"   carry rule: the loss needs neighbouring cells out of step (a2_carry section 5).  Accumulators started together in the Earth's field stay in step")
say(f"      for about {t_deph*tP:.1e} x 2^-b s (electron angle, Planck tick): {t_deph*tP*2.0**-b_coh:.1e} s at b = {b_coh:.1f}, {t_deph*tP*2.0**-b_heat:.1e} s at b = {b_heat:.1f}.")
say("      So the 70 s coherence row assumes dephased accumulators (cells that have ticked since long before, or matter that moves through cells);")
say("      it does not apply to accumulators created in step when a packet at rest arrives.  The Earth-heat row is not affected (b = 150 dephases at once).")
say(f"   carry rule, free fall: eta = 0.14 to 0.22 x 2^-b with random start phases in the toy (a2_carry section 7), 0.003 to 0.09 x 2^-b from a zero start.")
say("\n   signature table")
sig_rows = [
    ("rounded, tread taller than the body", "objects weigh nothing between treads and are kicked at each one; fall erratic (fall/exact - 1 from %+.1f to %+.1f in the runs)" % tuple(rnd['cliff_range']), "any balance; needs b > %.1f - log2(tick/t_P)" % b_cliff),
    ("rounded, tread taller than an atom", "clock rate against height is a staircase: zero redshift between two clocks on one tread, sawtooth eps/(2 theta)", "mm-scale optical clocks: b > %.1f (electron angle) to %.1f (atom-level) - log2(tick/t_P)" % (b_jila_e, b_jila)),
    ("rounded, tread below a cell", "frozen random potential, rms eps/sqrt(12) per cell and tick; composition-dependent fall of order 10 eps in the toy", "no clean bound (see above)"),
    ("carry, cells out of step", "every particle loses overlap at %.2f eps^2 per tick into |k| > pi/4 (97%%): contrast loss and heat %.2f eps^2 hbar/tick per tick" % (c_loss, c_heat), "Earth heat: b > %.1f - log2(tick/t_P); 70 s hold: b > %.1f - 0.5 log2(tick/t_P)" % (b_heat, b_coh)),
    ("carry, cells in step", "nothing: loss below 0.04 eps^2 in total", "none"),
    ("U register too coarse", "the same redshift staircase for every clock and particle (universal, no composition dependence)", "%.1f bits from clocks; %.1f bits if single nucleons must register without carry" % (b_u, b_un)),
]
for a_, b_, c_ in sig_rows:
    say(f"   - {a_}: {b_}.  Where / bound: {c_}.")
R.data.update(rows=rows, ticks=list(ticks), tick_max_over_tP=smax, U_bits_clock=b_u, U_bits_nucleon=b_un, loss_coef=c_loss, heat_coef=c_heat,
              noise_bits_if_K1=b_noise, dephase_seconds_times_2powb=t_deph*tP, signatures=[dict(regime=a_, looks_like=b_, bound=c_) for a_, b_, c_ in sig_rows])
R.close()
