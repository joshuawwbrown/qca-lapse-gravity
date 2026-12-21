# code regression against STORED sim_tenflow numbers only (old rules: reflect, W16r); no new rule is propagated here
import sys, time, json
sys.path.insert(0, '..')
import s_lib as S
t = time.time()
for rule, q in (('reflect', 0.1), ('W16r', 0.1), ('W16r', 0.05)):
    r = S.core_scan(rule, q)
    old = json.load(open(fos.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'sim_tenflow/results/m2_scan/{rule}_q{q:g}.json')))
    print(rule, q, 'sigma_tot %.6f (stored %.6f)  sigma_tr %.6f (stored %.6f)  out_of_valley %.5f (stored %.5f)  norm %.1e' % (
        r['sigma_tot'], old['sigma_tot'], r['sigma_tr_old'], old['sigma_tr'], r['out_of_valley_old'], old['out_of_valley'], r['norm_err']),
        ' | new readings: inter_x %.3e inter_2d %.3e gamma %.3e gamma_tr %.3e gamma_neg %.3e taper %.3e' % (r['sigma_inter_x'], r['sigma_inter_2d'], r['sigma_gamma'], r['sigma_gamma_tr'], r['sigma_gamma_neg'], r['sigma_taper']))
print('scan time %.1f s' % (time.time() - t))
for rule in ('reflect', 'W16r'):
    print(rule, 'rest residual', S.rest_residual(rule))
GEO = dict(NY=480, NB=1300, SEC=(380, 700), BX_NEAR=360, BX_FAR=560, sig=36.0)
t = time.time()
ref = S.run(0.0, 0.4, 0.0, 'golden', 'reflect', GEO); t1 = time.time() - t
r = S.run(0.1, 0.4, 0.0, 'golden', 'W16r', GEO)
old = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'sim_tenflow/results/m2_runs/GEO_c0.1_q0.4_th0_golden_W16r.json')))
oldref = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'sim_tenflow/results/m2_runs/GEO_c0_q0.4_th0_golden_reflect.json')))
print('sector W16r q 0.4: head %.6f (stored %.6f), L_tr %.6f (stored %.6f), P_main %.6f (stored %.6f), norm %.1e; ref L_tr %.6f (stored %.6f)' % (
    r['head'], old['head'], r['L_tr'], old['L_tr'], r['P_main'], old['P_main'], r['norm_err'], ref['L_tr'], oldref['L_tr']))
print('kappa_tr %.4f' % ((r['L_tr'] - ref['L_tr'])/abs(r['head'])), ' time per run %.1f s' % t1)
for k in ('P_sector', 'P_win', 'P_out', 'P_gam', 'L_intra', 'P_taper'):
    print('  ', k, 'ref %.3e  W16r %.3e' % (ref[k], r[k]))
