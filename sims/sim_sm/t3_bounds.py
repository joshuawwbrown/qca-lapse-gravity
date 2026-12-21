"""Test 3 (run last): the battery cannot be calibrated in steady state; what CAN be bounded is tick-timing noise,
cell size and supply rate.  Arithmetic checks of the plan's four numbers plus a small battery automaton.
Writes results/t3.txt, results/t3.json."""
import math

import numpy as np

import sm_inputs as IN
import sm_thresholds as TH
from sm_common import Report

R = Report('t3')
say = R.say


def battery_deterministic(B, r, steps, start):
    """cell with a battery of capacity B units; inflow r units per oververse step; a tick costs 1 unit"""
    lvl, ticks, worst = start, 0, 0.0
    for n in range(1, steps + 1):
        lvl = min(B, lvl + r)
        if lvl >= 1.0:
            lvl -= 1.0
            ticks += 1
        worst = max(worst, abs(ticks - r*n))
    return ticks/steps, worst


def battery_noisy(B, r, steps, trials, seed):
    rng = np.random.default_rng(seed)
    lvl, ticks = np.zeros(trials), np.zeros(trials)
    for _ in range(steps):
        lvl = np.minimum(B, lvl + rng.poisson(r, trials))
        go = lvl >= 1.0
        lvl -= go
        ticks += go
    return ticks.mean()/steps, ticks.var()/steps


def main():
    say("== 3.1 battery size in steady state (cell ticks when its battery holds one unit; inflow r = 1/pi units per oververse step) ==")
    r, rows = 1/math.pi, []
    ok_rate, ok_jit = True, True
    for B in (1.0, 10.0, 100.0, 1e4):
        rate, worst = battery_deterministic(B, r, 4_000_000, 0.0)
        rows.append(dict(B=B, rate_over_inflow=rate/r, worst_timing_error=worst))
        ok_rate &= abs(rate/r - 1) <= TH.T3_BATTERY_RATE_TOL
        ok_jit &= worst <= TH.T3_BATTERY_JITTER
        say(f"   capacity {B:7.0f}: tick rate / inflow - 1 = {rate/r - 1:+.1e};  largest |ticks - inflow x time| = {worst:.3f} ticks")
    say(f"   rate = inflow to {TH.T3_BATTERY_RATE_TOL:g} for every capacity (registered): {R.check('3.1 battery drops out (rate)', ok_rate)};  timing error <= 1 tick for every capacity (registered): {R.check('3.1 battery drops out (timing)', ok_jit)}")
    thr = battery_deterministic(1.0 + r, r, 4_000_000, 0.0)
    say(f"   why capacity 1 missed (first run kept in results/t3_firstrun.txt): a battery of exactly one unit overflows whenever a step's inflow arrives on top of a remainder, and the overflow is lost,")
    say(f"      so the cell ticks {1 - rows[0]['rate_over_inflow']:.0%} slower than its inflow.  POST-HOC row: capacity 1 + r = {1 + r:.4f}: rate / inflow - 1 = {thr[0]/r - 1:+.1e}, timing error {thr[1]:.3f} ticks.")
    say("      So the registered claim holds only from capacity = one operation + one step's inflow upward; below that the battery size does matter (a LOWER bound on the battery).")
    full = [(B, battery_deterministic(B, r, 200_000, B)[1]) for B in (10.0, 100.0, 1e4)]
    say("   POST-HOC row (not registered): the same cells started with a FULL battery run ahead of their inflow by " + ', '.join(f"{w:.1f} ticks (capacity {B:.0f})" for B, w in full)
        + ": a battery is timing slack, one tick per unit")
    noisy = []
    for B in (1.0, 3.0, 10.0, 1000.0):
        rate, var = battery_noisy(B, 0.3, 20000, 400, 7)
        noisy.append(dict(B=B, rate_over_inflow=rate/0.3, var_over_inflow_var=var/0.3))
        say(f"   noisy inflow (Poisson, 0.3 per step), capacity {B:6.0f}: rate / inflow = {rate/0.3:.4f};  variance of tick count per step / inflow variance = {var/0.3:.3f}")
    okn = all(abs(n['var_over_inflow_var'] - 1) <= TH.T3_BATTERY_NOISE_TOL and abs(n['rate_over_inflow'] - 1) <= 0.01 for n in noisy if n['B'] >= 10)
    say(f"   capacity >= 10: the tick-count noise is the inflow noise, within {TH.T3_BATTERY_NOISE_TOL:.0%} (registered; 400 trials): {R.check('3.1 battery does not smooth noise', okn)}")
    say("   -> no clock experiment calibrates the battery: in steady state its size drops out of the rate, and it does not reduce the long-run timing noise of a noisy supply.")

    say("\n== 3.2 what can be bounded ==")
    D_jila = IN.JILA_INSTABILITY**2*IN.JILA_ATOMS_PER_REGION/2
    om_cs = 2*math.pi*IN.CS_MASS_AMU*IN.AMU*IN.C**2/IN.H
    D_cs = IN.CS_EXPONENT_MAX/(om_cs**2*IN.CS_HOLD_S)
    say(f"   tick-timing noise D (variance of a packet's elapsed time per second, independent packets):")
    say(f"      JILA mm clock: D < (4.4e-18)^2 x N/2 = {D_jila:.2e} s  (plan 4.8e-31): {R.check('3.2 D from JILA', abs(D_jila/TH.T3_D_JILA - 1) <= TH.T3_TOL)}   [instability 4.4e-18/sqrt(tau) and N = 5e4 atoms per half are recalled, not re-checked; the abstract gives 7.6e-21]")
    say(f"      70 s caesium hold: fringe exponent omega_C^2 D t <= 5, omega_C = {om_cs:.3e} /s: D < {D_cs:.2e} s  (plan 2.0e-54): {R.check('3.2 D from Cs hold', abs(D_cs/TH.T3_D_CS - 1) <= TH.T3_TOL)}   [hold time and criterion stored/recalled]")
    D_rand = IN.T_PL*IN.EARTH_SURFACE_EPS*(1 - IN.EARTH_SURFACE_EPS)
    say(f"      the caesium bound is {D_jila/D_cs:.1e} times the stronger.  In Planck ticks: D / t_P < {D_cs/IN.T_PL:.1e}; random 0/1 funding at Earth's surface would give {D_rand:.2e} s = {D_rand/D_cs:.0f} x the bound")
    slack = IN.JILA_UNCERTAINTY*IN.JILA_HOURS*3600
    say(f"   battery as timing slack (3.1): two regions may not drift apart by more than 7.6e-21 x {IN.JILA_HOURS:.0f} h = {slack:.2e} s = {slack/IN.T_PL:.1e} Planck ticks -> capacity < {slack/IN.T_PL:.0e} units if unsynchronised")
    say("      (an upper bound only, and a weak one; the lower bound is one operation's cost)   [92 h recalled]")
    a_max = IN.HBARC_GEV_M/IN.LHAASO_EQG2_GEV/math.sqrt(IN.BETA_VERTEX_MAX)
    say(f"   cell size: LHAASO quadratic limit E_QG,2 > 6.9e11 GeV with the stored lattice coefficient beta <= {IN.BETA_VERTEX_MAX}: a < {a_max:.2e} m  (plan 8.0e-28): {R.check('3.2 cell size', abs(a_max/TH.T3_CELL - 1) <= TH.T3_TOL)}")
    say(f"      largest photon energy a cell can carry (half a rotation per hop): hc/2a > {IN.HC_EV_M/(2*a_max):.2e} eV = {IN.HC_EV_M/(2*a_max)/IN.E_PL_EV:.1e} E_Pl")
    sup = IN.LHAASO_EQG1_EPL*IN.E_PL_EV*IN.L_PL/IN.HC_EV_M
    say(f"   supply rate, if a hop must wait until a/lambda units have arrived (delay proportional to energy, v = c (1 - E/E_QG,1)): R > 10 E_Pl a / (h c) = {sup:.3f} units per tick for Planck cells  (plan 1.6): "
        f"{R.check('3.2 supply rate', abs(sup/TH.T3_SUPPLY - 1) <= TH.T3_TOL)}")
    say(f"      for the largest allowed cell ({a_max:.1e} m) the same condition is {IN.LHAASO_EQG1_EPL*IN.E_PL_EV*a_max/IN.HC_EV_M:.1e} units per tick.  If instead hops wait only above a threshold, LHAASO needs the threshold")
    say(f"      above its highest photon (~13 TeV, recalled): R > {IN.LHAASO_EMAX_EV*IN.L_PL/IN.HC_EV_M:.1e} units per Planck tick -- far weaker.  Both assume the design's 'hop waits for T'.")
    R.data.update(battery_threshold_row=dict(B=1 + r, rate_over_inflow=thr[0]/r, worst=thr[1]), battery=rows, battery_full=[dict(B=B, lead=w) for B, w in full], noisy=noisy, D_jila=D_jila, D_cs=D_cs, D_random=D_rand, slack_s=slack, slack_ticks=slack/IN.T_PL,
                  cell_max_m=a_max, supply_planck=sup, supply_threshold=IN.LHAASO_EMAX_EV*IN.L_PL/IN.HC_EV_M)
    R.close()


if __name__ == '__main__':
    main()
