"""Test 4: does the pull of a stopped core stay proportional to its content?  Spherical wave layer, no damping.

Level L(r, t) in shells, radial current J on the faces, first-order wave rule (rule 2), c = 1, cells of size 1:
    dJ/dt = -dL/dr,     dL/dt = -(1/r^2) d(r^2 J)/dr - s
A uniform ball of held packets (radius a) bills sigma per unit volume and time.  The pull at large r is the current,
so pull / content = (flux through a far sphere) / (total bill).
  'debt'  stored rule 21: every held packet is billed funded or not; the level may go negative.
  'payg'  Dec 14 decisions (true stop; T is spent only by doing): a shell whose level cannot pay its next bill does
          nothing that tick and spends nothing.  Stops are temporary: the shell resumes when T has flowed back.
Prediction for 'payg' (time average = obstacle problem, level >= 0): the inside r < r_s is stopped and spends nothing,
a^2 - r_s^2 = 2 T0 / sigma, so  pull / content = 1 - (1 - 1/load)^1.5,  load = sigma a^2 / (2 T0)  (pre-registered).
  'payg_tally'  POST-HOC variant, added after the registered run showed that the LEVEL never runs out in a wave layer
          (a steady inflow needs no level gradient): the shell stops when its tally (running sum of the level deficit,
          the quantity the clock reading uses) reaches U* = 1, i.e. the reading with a true zero of test 3.  The same
          obstacle argument applies to the tally, with U* in place of T0.
Writes results/t4.txt, results/t4.json, results/t4_curves.npz.
"""
import json
import math
import os
import time

import numpy as np

import d14_thresholds as TH
import d14_inputs as IN

RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results')
OUT, DATA = [], {}
N, A_CORE, T0, DT, T_END, R_PROBE, U_STAR = 3000, 20, 1.0, 0.5, 2700.0, 150, 1.0


def say(s=''):
    print(s, flush=True)
    OUT.append(s)


def run(load, rule):
    rf = np.arange(N + 1, dtype=float)                       # faces
    area = 4*math.pi*rf**2
    vol = 4*math.pi/3*(rf[1:]**3 - rf[:-1]**3)
    core = np.arange(N) < A_CORE
    sigma = load*2*T0/A_CORE**2
    bill = sigma*vol[core].sum()
    L = np.full(N, T0)
    J = np.zeros(N + 1)
    steps = int(T_END/DT)
    t_avg0 = int(1700/DT)
    flux_sum, lev_sum, spent_sum, duty_sum, n_avg = 0.0, np.zeros(N), 0.0, np.zeros(A_CORE), 0
    D = np.zeros(N)                                          # tally: running sum of the level deficit
    lev_min_ever, refused_ever, tally_sum = T0, 0, np.zeros(N)
    series = []
    for k in range(steps):
        J[1:N] -= DT*(L[1:] - L[:-1])
        L -= DT*(area[1:]*J[1:] - area[:-1]*J[:-1])/vol
        if rule == 'debt':
            pay = np.ones(A_CORE, bool)
        elif rule == 'payg':
            pay = L[:A_CORE] >= sigma*DT                      # can the shell afford this tick's bill?
        else:
            pay = D[:A_CORE] < U_STAR                         # clock reading above zero
        L[:A_CORE] -= sigma*DT*pay
        D += DT*(T0 - L)                                      # same level the next current update sees, so J = grad D holds exactly
        lev_min_ever = min(lev_min_ever, float(L[:A_CORE].min()))
        refused_ever += int(A_CORE - pay.sum())
        if k % 20 == 0:
            series.append((k*DT, area[R_PROBE]*J[R_PROBE]))
        if k >= t_avg0:
            flux_sum += area[R_PROBE]*J[R_PROBE]
            lev_sum += L
            tally_sum += D
            spent_sum += sigma*(vol[:A_CORE]*pay).sum()
            duty_sum += pay
            n_avg += 1
    lev = lev_sum/n_avg
    neg = np.nonzero(lev[:200] <= 0)[0]
    return dict(load=load, rule=rule, bill=bill, pull_over_content=-flux_sum/n_avg/bill, spent_over_bill=spent_sum/n_avg/bill,
                level_centre=float(lev[0]), level_min=float(lev.min()), level_min_ever=lev_min_ever, refused_shell_ticks=refused_ever,
                tally_centre=float(tally_sum[0]/n_avg), tally_max=float((tally_sum/n_avg).max()), tally=(tally_sum[:80]/n_avg).tolist(), zero_level_radius=float(neg.max() + 1) if len(neg) else 0.0,
                duty=(duty_sum/n_avg).tolist(), level=lev[:80].tolist(), series=series)


def main():
    t0 = time.time()
    say(f"== 4. pull of a ball of held packets (radius {A_CORE} cells, level T0 = 1 far away) against its content; far flux read at r = {R_PROBE}, averaged over t = 1700..2700 ==")
    say("   load = bill per volume / (2 T0 / a^2); the registered prediction: above load 1 the level at the centre falls to zero and the inside stops")
    say("   load | rule       | pull / content | pre-registered      | T spent / bill | lowest level ever in the core | shell-ticks refused | mean tally at centre (static value = load)")
    rows, ok_d, ok_p = [], True, True
    for load in TH.T4_LOADS:
        for rule in ('debt', 'payg'):
            r = run(load, rule)
            pred = 1.0 if (rule == 'debt' or load <= 1) else 1 - (1 - 1/load)**1.5
            tol = TH.T4_DEBT_RATIO[1] if rule == 'debt' else TH.T4_PAYG_TOL
            good = abs(r['pull_over_content']/pred - 1) <= tol
            if rule == 'debt':
                ok_d &= good
            else:
                ok_p &= good
            say(f"   {load:4.1f} | {rule:10s} | {r['pull_over_content']:.4f}         | {pred:.4f} +- {tol*100:.0f}%: {'ok ' if good else 'NOT'} | {r['spent_over_bill']:.4f}         | {r['level_min_ever']:+.4f}"
                f"                       | {r['refused_shell_ticks']:6d}              | {r['tally_centre']:.3f}")
            r['predicted'] = pred
            r['as_registered'] = bool(good)
            rows.append(r)
    say(f"   debt rule: pull / content = 1 within 1% at every load (pre-registered): {'as registered' if ok_d else 'NOT as registered'}")
    say(f"   true stop on the T level, pay as you go: pull / content = 1 - (1 - 1/load)^1.5 within 10% (pre-registered): {'as registered' if ok_p else 'NOT as registered'}")
    say("   why my prediction failed: it used the level profile of a DIFFUSIVE layer (T0 - S/4 pi D r).  In the wave layer a steady inflow needs no level gradient: the level")
    say("   dips only while the bill is changing and then returns to T0.  So for a steady body 'T below the cost of the next operation' never happens, whatever its mass:")
    say("   the level-based stop of the Dec 14 decisions does not occur, and the pull stays equal to the content.  What does grow with mass is the tally.")
    say("")
    say("   POST-HOC variant: the shell stops when its TALLY reaches U* = 1 (the clock reading with a true zero of test 3), and a stopped shell spends nothing")
    say("   load | pull / content | obstacle formula 1 - (1 - 1/load)^1.5 | ratio | T spent / bill | mean tally at centre | largest mean tally | shells that tick, inner to outer (duty)")
    post = []
    for load in TH.T4_LOADS:
        r = run(load, 'payg_tally')
        pred = 1.0 if load <= 1 else 1 - (1 - 1/load)**1.5
        d = r['duty']
        say(f"   {load:4.1f} | {r['pull_over_content']:.4f}         | {pred:.4f}                                | {r['pull_over_content']/pred:.3f} | {r['spent_over_bill']:.4f}         | {r['tally_centre']:.3f}"
            f"                | {r['tally_max']:.3f}              | {d[0]:.2f} {d[5]:.2f} {d[10]:.2f} {d[15]:.2f} {d[19]:.2f}")
        r['predicted'] = pred
        post.append(r)
    big = post[-1]
    sat = big['pull_over_content']*big['bill']/(4*math.pi*U_STAR*A_CORE)
    say(f"   at load {big['load']:.0f} the pull is {sat:.3f} x 4 pi c^2 U* a: it is set by the core's RADIUS (G M_pull / c^2 a -> U*); packets added inside change nothing.")
    m1, m2, m3 = IN.V['GW150914']
    say(f"   consequence if a stopped core sits at a fixed largest density (the jam of test 2: one packet per cell), so radius ~ content^(1/3): two cores pulling as {m1:.0f} and {m2:.0f}")
    say(f"   solar masses would merge into one pulling as ({m1:.0f}^3 + {m2:.0f}^3)^(1/3) = {(m1**3 + m2**3)**(1/3):.1f}; GW150914 found {m3:.0f} [recalled, Abbott et al. 2016].  With the debt rule the sum is {m1 + m2:.0f} before radiation.")
    say("   reading: a tally-based true stop plus 'T is spent only by doing' hides the content of a stopped core from gravity.  Proportionality needs the bill to run")
    say("            while the cell is stopped (the stored debt rule), i.e. T is owed for holding, not only for doing.")
    strip = lambda r: {k: v for k, v in r.items() if k not in ('series', 'level', 'duty', 'tally')}
    DATA.update(rows=[strip(r) for r in rows], posthoc_tally_stop=[strip(r) for r in post], saturation_over_4piUa=sat,
                as_registered=dict(debt=bool(ok_d), payg=bool(ok_p)), runtime_s=time.time() - t0)
    allr = rows + post
    np.savez(os.path.join(RES, 't4_curves.npz'), loads=np.array(TH.T4_LOADS),
             **{f"{r['rule']}_{r['load']}_level": np.array(r['level']) for r in allr}, **{f"{r['rule']}_{r['load']}_series": np.array(r['series']) for r in allr},
             **{f"{r['rule']}_{r['load']}_duty": np.array(r['duty']) for r in allr}, **{f"{r['rule']}_{r['load']}_tally": np.array(r['tally']) for r in allr})
    say(f"\n(runtime {DATA['runtime_s']:.0f} s)")
    json.dump(DATA, open(os.path.join(RES, 't4.json'), 'w'), indent=1)
    open(os.path.join(RES, 't4.txt'), 'w').write('\n'.join(OUT) + '\n')


if __name__ == '__main__':
    main()
