"""Plan WY report: results/wy1.txt, wy1.json (from results/checks.json, results/runs/*.json, sim_wilson/results/td.json)."""
import json, math, os
import y_prereg as P
HERE = P.HERE
out, checks = [], []
def say(s=''):
    print(s, flush=True); out.append(s)
def chk(name, ok):
    checks.append((name, bool(ok))); return 'as registered' if ok else 'NOT as registered'
rd = lambda n: json.load(open(os.path.join(HERE, 'results', 'runs', n + '.json')))
ck = json.load(open(os.path.join(HERE, 'results', 'checks.json')))
st = lambda f: open(os.path.join(HERE, 'results', f)).read().strip()
say(f"== WY1: Wilson gadget along y with a seam rule (tick Sy C Sy C G2y Sx C Sx C G2x, rho_x = rho_y = {P.RHO}) ==")
say(f"   pre-registration written {st('prereg_written.txt')}, packet runs started {st('runs_started.txt')}, rerun with one extra (post-hoc) reading {st('rerun_started.txt')}")
say('\n== Y1 - Y3c (results/checks.txt) ==')
for n, ok in ck['checks']:
    checks.append((n, ok))
b = [r for r in ck['band'] if r['ry'] > 0]
say('   ' + ';  '.join(f"{n}: {'as registered' if ok else 'NOT as registered'}" for n, ok in ck['checks']))
say('   band with both gadgets: ' + ';  '.join(f"th {r['th']}: gap outside the G box {r['gap']:.4f}, E(Y) {r['Y']:.4f}, E(X) {r['X']:.4f}, E(M) {r['M']:.4f}, E(H) {r['H']:.4f}, c {min(r['c']):.6f}..{max(r['c']):.6f}" for r in b))
say(f"   light cone: c/2 - 1 = " + ', '.join(f"{min(r['c'])/2 - 1:+.5f} (th {r['th']})" for r in b) + '   (same in all 8 directions; it was cx/cy - 1 = 0.28 th with the x gadget alone)')
say('   seam matrices: ' + ';  '.join(f"{k}: |H - H^T| {v['sym']:.1e}, |H^2 - 1| {v['inv']:.1e}, |H 1 - 1| {v['one']:.1e}, nearest-neighbour solve {v['solve_res']:.1e} (no fallback used)" for k, v in ck['H'].items()))
say(f"   sparse stepper = C stepper at rho = 0: {ck['y3a']:.1e};  = Bloch tick in the bulk: {ck['y3b']:.1e};  rest state after 50 ticks {ck['rest']:.1e};  norm {ck['norm']:.1e};  U^+ U - 1 {ck['unit']:.1e}")

say('\n== Y3d regression: the packet of sim_wilson W6b (S-cos-12, rho = (0.3, 0)) with the sparse stepper ==')
old = json.load(open(os.path.join(HERE, '..', 'sim_wilson', 'results', 'td.json')))['cases'][0]['0.3']
r = rd('w6b_S-cos-12_x')
say(f"   left the incident channel {r['left']:.6e} (stored {old['left_td']:.6e}; relative difference {r['left']/old['left_td'] - 1:+.1e});  |k_x| > pi/4: {r['inter']:.4e} (stored {old['inter_td']:.4e}; {r['inter']/old['inter_td'] - 1:+.2%})")
say('   left within 1e-5: ' + chk('Y3d left', abs(r['left']/old['left_td'] - 1) <= 1e-5) + ';  |k_x| > pi/4 within 10 %: ' + chk('Y3d inter', abs(r['inter']/old['inter_td'] - 1) <= 0.1))
for rule in P.RULES:
    q = rd(f'w6b_{rule}_xy')
    say(f"   same packet, {rule}, rho = (0.3, 0.3): left {q['left']:.5e}; |k_x| > pi/4 {q['inter']:.3e}; norm error {q['nerr']:.1e}   (not registered; this packet is cut sharply at the seam row at t = 0)")

say(f'\n== Y4 massive packet through one seam (th = {P.TH}, q0 = {P.Q0}, sigma_y = 8/q0, 7 sigma margins, N = 128) ==')
res = {}
ns = {k: rd(f'main_noseam_{k}') for k in ('0', 'x', 'xy')}
okY1 = okY2 = okO1 = okO2 = okAbs = okL = True
worst_n = 0.0
for rule in P.RULES:
    R = {k: rd(f'main_{rule}_{k}') for k in ('0', 'x', 'xy')}
    res[rule] = R
    say(f'   {rule}   ({R["0"]["NY"]} rows, {R["0"]["T"]} / {R["xy"]["T"]} ticks; packet frequency {R["0"]["w0"]:.4f} / {R["xy"]["w0"]:.4f} per tick)')
    say('      tick (rho_x, rho_y)   left (k_x != 0)   |k_x| > pi/4   Y box       X box       M box       H boxes     other       within 20 rows of the seam   norm error')
    for k, lab in (('0', '(0, 0)    '), ('x', '(0.3, 0)  '), ('xy', '(0.3, 0.3)')):
        r = R[k]; bx = r['box']
        say(f"      {lab}            {r['left']:.5e}       {r['inter']:.3e}      {bx['Y']:.3e}   {bx['X']:.3e}   {bx['M']:.3e}   {bx['H']:.3e}   {bx['other']:.3e}   {r['near']:.3e}                    {r['nerr']:.1e}")
        worst_n = max(worst_n, r['nerr'])
    oth = lambda r: sum(r['box'][k] for k in ('X', 'M', 'H', 'other'))
    okY1 &= 1/3 <= R['x']['box']['Y']/R['0']['box']['Y'] <= 3
    okO1 &= oth(R['x']) <= 0.1*oth(R['0'])
    okY2 &= R['xy']['box']['Y'] <= 1e-2*R['x']['box']['Y']
    okO2 &= oth(R['xy']) <= 0.1*oth(R['0'])
    okAbs &= max(R['xy']['box'][k] for k in ('Y', 'X', 'M', 'H', 'other')) <= 1e-10
    okL &= 0.5 <= R['xy']['left']/R['x']['left'] <= 2
    say(f"      ratios: Y(0.3, 0)/Y(0, 0) = {R['x']['box']['Y']/R['0']['box']['Y']:.3f};  Y(0.3, 0.3)/Y(0.3, 0) = {R['xy']['box']['Y']/R['x']['box']['Y']:.2e};  "
        f"(X + M + H + other)/(0, 0): {oth(R['x'])/oth(R['0']):.1e} (x gadget), {oth(R['xy'])/oth(R['0']):.1e} (both);  left(0.3, 0.3)/left(0.3, 0) = {R['xy']['left']/R['x']['left']:.4f}, /left(0, 0) = {R['xy']['left']/R['0']['left']:.4f}")
say('   same packets on a mesh without a start: ' + ';  '.join(f"rho {lab}: left {r['left']:.1e}, Y box {r['box']['Y']:.3e}, X {r['box']['X']:.1e}, M {r['box']['M']:.1e}, H {r['box']['H']:.1e}, other {r['box']['other']:.2e}, near {r['near']:.1e}, norm {r['nerr']:.1e}"
                                                         for lab, r in (('(0, 0)', ns['0']), ('(0.3, 0)', ns['x']), ('(0.3, 0.3)', ns['xy']))))
worst_n = max([worst_n] + [r['nerr'] for r in ns.values()])
say('   rho (0.3, 0): Y within a factor 3 of rho (0, 0): ' + chk('Y4 x-only Y unchanged', okY1) + ';  X + M + H + other <= 0.1 x: ' + chk('Y4 x-only others', okO1))
say('   rho (0.3, 0.3): Y <= 1e-2 x the rho (0.3, 0) value: ' + chk('Y4 Y ratio', okY2) + ';  X + M + H + other <= 0.1 x rho (0, 0): ' + chk('Y4 others', okO2)
    + ';  nothing outside the G box above 1e-10: ' + chk('Y4 absolute', okAbs))
say('   same-valley scattering within a factor 2 of rho (0.3, 0): ' + chk('Y4 left', okL) + f';  norm error <= 1e-12 (largest {worst_n:.1e}): ' + chk('Y4 norm', worst_n <= 1e-12)
    + ';  no-start left <= 1e-20: ' + chk('Y4 no-start', all(r['left'] <= 1e-20 for r in ns.values())))
say(f"   Y box with both gadgets minus the same packet without a start: " + ', '.join(f"{rule}: {res[rule]['xy']['box']['Y'] - ns['xy']['box']['Y']:+.1e}" for rule in P.RULES)
    + '   (the Y-box content is the packet\'s own spectral floor)')
say('   rival (i) strong extra scatterer: ' + ('rejected (left changes by ' + ', '.join(f"{res[rule]['xy']['left']/res[rule]['x']['left'] - 1:+.1%}" for rule in P.RULES) + ' against the x gadget alone)' if okL else 'NOT rejected'))
say('   rival (ii) probability bound at the seam: no window was fixed in the pre-registration (its sentence is incomplete). Read-out, within 20 rows of the seam after the passage: '
    + ', '.join(f"{rule}: {res[rule]['xy']['near']:.2e} (rho (0, 0): {res[rule]['0']['near']:.2e}; (0.3, 0): {res[rule]['x']['near']:.2e})" for rule in P.RULES) + f"; without a start {ns['xy']['near']:.1e}")

say('\n' + '='*100 + '\nPOST-HOC (not registered)\n' + '='*100)
say('   second reading, rows tapered over 64 rows only at each block end (the registered Hann^2 taper weights down waves that stay near the seam):')
for rule in P.RULES:
    R = res[rule]
    say(f"      {rule}: Y box {R['0']['box64']['Y']:.3e} (0, 0), {R['x']['box64']['Y']:.3e} (0.3, 0), {R['xy']['box64']['Y']:.3e} (0.3, 0.3; without a start {ns['xy']['box64']['Y']:.3e});  "
        f"all |k_x| >= pi/4: {R['0']['box64']['Xall']:.3e}, {R['x']['box64']['Xall']:.3e}, {R['xy']['box64']['Xall']:.3e};   Y probability x N = {R['x']['box64']['Y']*R['x']['N']:.2e}  (0.048 q0^3 = {0.048*P.Q0**3:.2e}: massless law, other packet; same order only)")
say('   W6b packet (sharp cut at the seam row at t = 0, 4 sigma): Y box with both gadgets ' + ', '.join(f"{rd(f'w6b_{rule}_xy')['box']['Y']:.2e}" for rule in P.RULES)
    + f" (x gadget alone, S-cos-12: {rd('w6b_S-cos-12_x')['box']['Y']:.2e}): the cut itself puts weight at k_y ~ pi; this is why Y4 uses 7 sigma margins (decided before the runs).")

say('   states below the rest energy on a small mesh (40 rows x 40 / 41 columns, walls, th = 0.1; y_bound.py, y_bound2.py; exploratory):')
import glob
for f in sorted(glob.glob(os.path.join(HERE, 'results', 'bound2_*.txt'))):
    say('      ' + open(f).read().strip())
say('      counts without / with one start (results/bound.txt): ' + '; '.join(l.split(' S-cos-12: ')[0] + ': ' + l.split('0.4: ')[1].split(';')[0] for l in open(os.path.join(HERE, 'results', 'bound.txt')) if l.startswith('rho')))
say('\n' + '='*100 + '\nARITHMETIC (not measurements)\n' + '='*100)
th_n, q_n = 3.842e-20, 7.63e-24          # nucleon in Planck cells, Earth orbital speed (sim_wilson/results/w1.txt)
g0 = min(r['gap'] for r in b if r['th'] <= 0.05)
say(f"   nucleon, Planck cells (w1.txt): frequency 4 th = {4*th_n:.1e} per tick; smallest doubler energy with both gadgets (band scan, th <= 0.05) {g0:.2f} per tick -> no propagating state in Y, X, M or H:")
say(f"   on a static mesh sigma_Y = sigma_X = sigma_M = sigma_H = 0 (energy conservation); invisible-decay lifetime not limited by these channels (SNO+ 9.0e29 yr).")
say(f"   for comparison, the ungapped Y law 0.048 q^3 at q = {q_n:.2e}: {0.048*q_n**3:.1e} per column start (w1.txt: kappa_tr 2.42e-24 per radian was already set by the same-valley term, not by Y).")
say('   NOT covered / open: (1) frequency-domain sigma tables (sigma_G against q, th) with the y gadget: not redone (the row transfer matrix needs range 2); one packet (th 0.05, q 0.115) only;')
say('   (2) 1D regressions W7 (free fall, composite, gravimeter) not redone: by the x <-> y symmetry of placement B the three W7 items that were NOT as registered for the x gadget are expected along y too;')
say('   (3) a mesh that changes in time can supply the gap energy: not simulated; (4) states bound to the seam block: none found below the rest energy on ONE small mesh (above); not searched above the rest energy; the reflecting walls of the test meshes do carry such states;')
say('   (5) one tick now moves amplitude up to 4 cells along x and y while c = 2 (1 + 0.27 th); (6) one isolated start, 2D, two splice rules, rho = 0.3 only.')
nok = sum(ok for _n, ok in checks)
bad = [n for n, ok in checks if not ok]
verdict = all(ok for n, ok in checks if n.startswith(('Y2', 'Y3c', 'Y3a', 'Y3b'))) and okY2
say(f"\nwy1: {nok} of {len(checks)} registered comparisons as registered; not: {', '.join(bad) if bad else 'none'}.  Verdict rule (Y2, Y3a-c, Y ratio of Y4, both rules): "
    + ('Y gapped on the graded mesh' if verdict else 'NOT met'))
open(os.path.join(HERE, 'results', 'wy1.txt'), 'w').write('\n'.join(out) + '\n')
json.dump(dict(checks=checks, verdict=verdict, runs={rule: res[rule] for rule in P.RULES}, noseam=ns), open(os.path.join(HERE, 'results', 'wy1.json'), 'w'), indent=1)
