"""Item 4, observational part and the variant table.  Uses the geometry code of item1/photon_map.py and the test
results in results/item4_tests.json and results/item1.json.  Writes results/item4_verdict.json and .txt."""
import json, math, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, 'item1')); sys.path.insert(0, ROOT)
import photon_map as PM

L = []
def say(s=''):
    L.append(s); print(s)

win = json.load(open(os.path.join(ROOT, '..', 'sim_burns', 'results', 'window.json')))
i1 = json.load(open(os.path.join(ROOT, 'results', 'item1.json')))
tests = json.load(open(os.path.join(ROOT, 'results', 'item4_tests.json')))
zq = PM.V['QSO_Z']; res = PM.V['QSO_RES']
out = {}
say(f"== keV photons from the z = {zq} quasar ULAS J1120+0641 (Chandra: point-like within {res} arcsec, https://arxiv.org/pdf/1311.1686) ==")
for reg, k in (('P', 1), ('G', 2)):
    src = PM.Source(zq, k)
    # mean-square image offset per kick, in units of theta0^2 = (hbar c / R0 / E_obs)^2: <(2/3) (1-u)^2 / (1+z)^2> over kick positions
    dens = (1 + src.z)**(k - 1); wgt = dens/np.trapezoid(dens, src.u)
    per_kick = np.trapezoid(wgt*(2/3.0)*(1 - src.u)**2/(1 + src.z)**2, src.u)
    rows = []
    if reg == 'P':
        rates = [('Plan D lower edge, own-burn noise', win['window_P'][0]['lo']), ('Plan D lower edge, other mass only', win['window_P'][0]['lo_other_mass_only']),
                 ('largest s1 left after item 1 (wider edge), R0 = 1e-7 m', 1.8e-15)]
    else:
        rates = [('largest lambda left after item 1 at R0 = 1e-7 m', i1['regime_G']['rows'][2]['allowed'][1]),
                 ('Plan D upper edge at R0 = 1e-7 m (bulk X-ray)', i1['regime_G']['rows'][2]['planD_hi'])]
    say(f"   regime {reg}: {'s1' if reg == 'P' else 'lambda'} [1/s]   E_obs   kicks on the way   share never kicked | per-kick deflection at the kick, R0 = 1e-7 m / 1e-5 m [arcsec] | rms image blur, R0 = 1e-7 / 1e-5 m [arcsec]")
    for name, rate in rates:
        for E in (1e3, 2e3, 5e3):
            mu = PM.kicks_mean(reg, rate, E, src)
            th = [PM.HBARC/R0/E/PM.ARCSEC for R0 in (1e-7, 1e-5)]
            blur = [t*math.sqrt(mu*per_kick) for t in th]
            rows.append(dict(case=name, rate=rate, E_obs_eV=E, kicks=mu, never_kicked=math.exp(-mu), deflection_arcsec=th, rms_blur_arcsec=blur))
            say(f"   {name:58s} {rate:8.2e}  {E/1e3:.0f} keV  {mu:10.3e}        {math.exp(-mu):10.3e}       | {th[0]:9.3g} / {th[1]:9.3g}                              | {blur[0]:9.3g} / {blur[1]:9.3g}")
    out['regime_' + reg] = rows

say("\n== Test 2: the three variants against the three checks ==")
g = tests['data']['gravity']; ab = tests['data']['nosig_ablations']; ne = tests['data']['nosig_exact']
P = i1['regime_P']; G = i1['regime_G']
tv_rule = max(v['tv'] for v in ne.values())
table = [
 ('no photon burns (rule so far)', f"FAIL: pull of light on a static body {g['none']:.1f} x dust (needs 2)", 'pass (nothing to read)', 'pass (no kicks)', False),
 ('mean-share sourcing', f"pass: {g['meanshare']:.3f} x dust", f"FAIL: Bob's reading shifts, total variation {ab['meanshare_tv']:.2f} (limit 1e-9)", 'pass (no kicks)', False),
 ('burns in proportion to energy, informative at the regime-P rate', f"pass: {g['ratio_static']:.3f} x dust; parallel beams {g['par']:.1f}", f"pass: shift {tv_rule:.0e}",
  f"FAIL inside the Plan D window: {P['area_left']:.1f} of {P['area_planD']:.1f} square decades left ({P['area_left_wider']:.1f} of {P['area_planD_wider']:.1f} with the weaker lower edge)", P['area_left'] > 0),
 ('burns in proportion to energy, informative at the regime-G rate', f"pass (floor run: {tests['data']['gravity_floor']['mean_over_pred']:.2f} +- {tests['data']['gravity_floor']['se']:.2f} of the prediction)",
  f"pass: shift {ne['floor']['tv']:.0e}", f"pass in {G['area_left']:.1f} of {G['area_planD']:.1f} square decades", G['area_left'] > 0)]
for name, c1, c2, c3, ok in table:
    say(f"   {name:64s} | gravity of light: {c1} | no signalling: {c2} | distant light: {c3} | all three: {'YES' if ok else 'no'}")
out['variants'] = [dict(variant=a, gravity=b, nosignal=c, observation=d, all_three=bool(e)) for a, b, c, d, e in table]
json.dump(out, open(os.path.join(ROOT, 'results', 'item4_verdict.json'), 'w'), indent=1)
open(os.path.join(ROOT, 'results', 'item4_verdict.txt'), 'w').write('\n'.join(L) + '\n')
