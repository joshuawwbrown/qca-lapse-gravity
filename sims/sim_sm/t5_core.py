"""Test 5 (run third): stopped core.  Spherical wave layer, no damping (the solver of sim_dec14/t4_corepull.py,
rewritten here with the stop keyed on the tally and two demand rules):
    'hold'    a shell whose tally has reached U* stops ticking, but the draw for everything it holds keeps running
              (the author's "outstanding demand")
    'doonly'  a stopped shell draws nothing (T is spent only by doing)
Also: echo delay off a mirror at r* = 1/U*, and the "tick rate = inflow rate" inconsistency made explicit.
Writes results/t5.txt, results/t5.json, results/t5_curves.npz."""
import math
import os

import numpy as np
from scipy.integrate import quad

import sm_thresholds as TH
from sm_common import Report, RES

R = Report('t5')
say = R.say
N, A_CORE, T0, DT, T_END, R_PROBE = 3000, 20, 1.0, 0.5, 2700.0, 150


def run(load, rule, ustar=TH.T5_USTAR):
    rf = np.arange(N + 1, dtype=float)
    area = 4*math.pi*rf**2
    vol = 4*math.pi/3*(rf[1:]**3 - rf[:-1]**3)
    sigma = load*2*ustar/A_CORE**2
    bill = sigma*vol[:A_CORE].sum()
    L, J, D = np.full(N, T0), np.zeros(N + 1), np.zeros(N)
    steps, k0 = int(T_END/DT), int(1700/DT)
    far, surf, duty, tally_c, n = 0.0, 0.0, np.zeros(A_CORE), 0.0, 0
    for k in range(steps):
        J[1:N] -= DT*(L[1:] - L[:-1])
        L -= DT*(area[1:]*J[1:] - area[:-1]*J[:-1])/vol
        ticking = D[:A_CORE] < ustar
        L[:A_CORE] -= sigma*DT*(1.0 if rule == 'hold' else ticking)
        D += DT*(T0 - L)
        if k >= k0:
            far += area[R_PROBE]*J[R_PROBE]
            surf += area[A_CORE]*J[A_CORE]
            duty += ticking
            tally_c += D[0]
            n += 1
    return dict(load=load, rule=rule, pull_over_content=-far/n/bill, inflow_over_bill=-surf/n/bill, duty=(duty/n).tolist(), tally_centre=tally_c/n, bill=bill)


def main():
    say(f"== 5.1 ball of held packets (radius {A_CORE} cells), tally stop at U* = {TH.T5_USTAR}; load = bill per volume x a^2 / (2 U*); far flux at r = {R_PROBE}, mean over t = 1700..2700 ==")
    say("   load | rule   | pull / content | registered        | T inflow through the core surface / bill | tick duty: centre, mid, edge shell | mean tally at centre / U*")
    rows, curves = [], {}
    for load in TH.T5_LOADS:
        for rule in ('hold', 'doonly'):
            r = run(load, rule)
            if rule == 'hold':
                reg, tol = TH.T5_HOLD_RATIO
            else:
                reg, tol = (TH.T5_DOONLY.get(load, 1.0), TH.T5_DOONLY_TOL)
            ok = abs(r['pull_over_content']/reg - 1) <= tol
            d = r['duty']
            if rule == 'hold' or load in TH.T5_DOONLY:
                txt = f"{reg:.4f} +- {tol:.0%}: {R.check(f'5.1 {rule} load {load}', ok)}"
            else:
                txt = f"{reg:.4f} (not registered)"
            say(f"   {load:4.1f} | {rule:6s} | {r['pull_over_content']:.4f}         | {txt:32s} | {r['inflow_over_bill']:.4f}   | {d[0]:.3f}, {d[10]:.3f}, {d[19]:.3f} | {r['tally_centre']/TH.T5_USTAR:.3f}")
            rows.append(r)
            curves[f'{rule}_{load}_duty'] = np.array(d)
    hold = [r for r in rows if r['rule'] == 'hold']
    ok_in = all(abs(r['inflow_over_bill'] - TH.T5_INFLOW_RATIO[0]) <= TH.T5_INFLOW_RATIO[1] for r in hold)
    ok_duty = all(r['duty'][0] <= TH.T5_DUTY_STOPPED_MAX for r in hold if r['load'] >= 2)
    say(f"   'hold': inflow / bill = 1 within 1% at every load (registered): {R.check('5.1 hold inflow = bill', ok_in)};  centre shell duty <= {TH.T5_DUTY_STOPPED_MAX} at loads >= 2 (registered): {R.check('5.1 hold centre stopped', ok_duty)}")
    say("   -> with demand running the pull stays equal to the content while the inside does not tick at all.  So 'a cell's tick rate equals its T inflow rate' cannot be kept:")
    say("      a stopped cell has tick rate 0 and inflow = its full bill.  Resolution used below: two separate quantities.  DRAW = bill for everything held (sets the far pull);")
    say("      TICK RATE = f(U) of the carried integral (sets clocks, hops, and the stop).  Without the draw while stopped the core's content is hidden from gravity (rows 'doonly').")

    say(f"\n== 5.2 echo off a stopped core that reflects (mirror at r* = 1/U* = {1/TH.T5_USTAR:.4f}; exponential reading, hop rate f^2) ==")
    us = TH.T5_USTAR
    q = 2*quad(lambda r: math.exp(2/r), 1/us, 2, epsabs=1e-12, epsrel=1e-12)[0]
    # hop by hop with the carried U: the photon adds dU on every hop and waits exp(2U) per unit length
    n_h = 400000
    dr = (2 - 1/us)/n_h
    r, U, t = 2.0, 0.5, 0.0
    for _ in range(n_h):
        dU = 1/(r - dr) - 1/r
        t += dr*math.exp(2*(U + 0.5*dU))
        U += dU
        r -= dr
    hop = 2*t
    say(f"   round trip from the light ring r = 2: quadrature {q:.3f} GM/c^3;  hop by hop with the carried U {hop:.3f} (carried U at the mirror {U:.6f} = U*);  plan 18.1 within 1%: "
        f"{R.check('5.2 echo', abs(q/TH.T5_ECHO[0] - 1) <= TH.T5_ECHO[1] and abs(hop/TH.T5_ECHO[0] - 1) <= TH.T5_ECHO[1])};  = {q*60*4.925e-6*1e3:.2f} ms for 60 solar masses [GM_sun/c^3 = 4.925e-6 s, recalled]")
    fz = lambda rr: math.exp(-1/rr)*(1 - (1/(rr*us))**3)
    for eps in (1e-2, 1e-4):
        one = quad(lambda rr: 1/fz(rr)**2, 1/us + eps, 2, limit=400)[0]
        say(f"   with the smooth zero f = exp(-U)[1 - (U/U*)^3] instead of an abrupt mirror: one-way time to r* + {eps:g}: {one:.1f} GM/c^3 (grows as 1/eps: no echo in finite time; reported, stored result)")
    R.data.update(rows=rows, echo=dict(quadrature=q, hop_by_hop=hop))
    np.savez(os.path.join(RES, 't5_curves.npz'), loads=np.array(TH.T5_LOADS), hold=np.array([r['pull_over_content'] for r in rows if r['rule'] == 'hold']),
             doonly=np.array([r['pull_over_content'] for r in rows if r['rule'] == 'doonly']), inflow_hold=np.array([r['inflow_over_bill'] for r in hold]), **curves)
    R.close()


if __name__ == '__main__':
    main()
