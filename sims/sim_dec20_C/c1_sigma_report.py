"""Collects results/sigma_runs/*.json (c1_sigma.py) -> results/c1_sigma.txt, .json"""
import json, os
import c_thresholds as TH
from c_common import Report, RES

R = Report('c1_sigma')
say = R.say
ld = lambda n: json.load(open(os.path.join(RES, 'sigma_runs', n + '.json')))
say('== C1-S packet (k_x = 0, sigma_y = 8/q0, N = 128 columns) through one column start: probability that left k_x = 0 ==')
say('   rule       th     q0      v/c     left (no gadgets)   left (both)    both/none - 1   sigma = left x N: none, both   outside the G box (both): Y, X, M, H, other          |norm - 1|')
rows, okc, okr, oko, okn = [], True, True, True, True
pts = [('S-cos-12', th, q) for th, q in TH.S_POINTS] + [('S-cos-16', 0.05, 0.115)]
for rule, th, q in pts:
    a, b = ld(f'{rule}_th{th}_q{q}_none'), ld(f'{rule}_th{th}_q{q}_both')
    bx = b['box']
    out = bx['Y'] + bx['X'] + bx['M'] + bx['H'] + bx['other']
    rows.append(dict(rule=rule, th=th, q=q, none=a, both=b, ratio=b['left']/a['left'] - 1, outside=out))
    okr &= abs(b['left']/a['left'] - 1) <= TH.S_RATIO
    oko &= out <= TH.S_OUTSIDE
    okn &= max(a['nerr'], b['nerr']) <= TH.S_NORM
    say(f"   {rule}   {th:<5g}  {q:<6g}  {b['vy']/2:.3f}   {a['left']:.5e}         {b['left']:.5e}    {b['left']/a['left'] - 1:+.4f}         {a['sigma_left']:.5f}, {b['sigma_left']:.5f}             "
        f"{bx['Y']:.1e}, {bx['X']:.1e}, {bx['M']:.1e}, {bx['H']:.1e}, {bx['other']:.1e}   {max(a['nerr'], b['nerr']):.0e}")
    if (rule, 0.3) in TH.S_CODE and th == 0.05 and q == 0.115:
        okc &= abs(b['left']/TH.S_CODE[(rule, 0.3)] - 1) <= TH.S_CODE_TOL and abs(a['left']/TH.S_CODE[(rule, 0.0)] - 1) <= TH.S_CODE_TOL
say(f"   copied stepper reproduces the four stored runs of wy1.txt to {TH.S_CODE_TOL}: {R.check('S code check', okc)}")
say(f"   |both / none - 1| <= {TH.S_RATIO} at every point (largest {max(abs(r['ratio']) for r in rows):.4f}): {R.check('S same-valley scattering unchanged by the gadgets', okr, 'mine')}")
say(f"   with both gadgets nothing outside the G box above {TH.S_OUTSIDE} (largest {max(r['outside'] for r in rows):.1e}): {R.check('S nothing in the doubler valleys', oko)};   norm <= {TH.S_NORM}: {R.check('S norm', okn)}")
say("   for comparison, the x gadget alone (w1.txt, frequency domain): sigma_G rose by +3 % (th 0.0125) to +89..121 % (th 0.1).")
say("   Not redone: the frequency-domain tables down to q = 1e-4 (they need a transfer matrix of range 2); these are five packets at q0 = 0.115 and 0.23.")
R.data['rows'] = rows
R.close()
