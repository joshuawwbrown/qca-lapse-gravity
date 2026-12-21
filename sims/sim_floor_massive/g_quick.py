import json, time, numpy as np, g_lib as G
# th = 0 regression against sim_floor f1.json
ref = json.load(open('../sim_floor/results/f1.json'))
print(type(ref), list(ref.keys())[:8] if isinstance(ref, dict) else len(ref))
for rule, qt in (('S-cos-12', 0.1), ('S-cos-16', 0.0125), ('S-cos-8', 0.4)):
    N, q = G.ring(4.125, qt)
    t = time.time(); r = G.Seam(rule, N, 0.0, q=q).solve(); 
    print(rule, N, q, 'w', r['w'], 'v', r['v'], 'it', r['iters'], 'res %.1e bal %+.1e fm %.1e' % (r['resid'], r['balance'], r['flux_weight_mismatch']),
          'G/q %.5f Y %.3e H %.3e X %.3e R0(2N+1)^2 %.4f' % (r['sigma_G']/q, r['sigma_Y'], r['sigma_H'], r['sigma_X'], r['R0']*(2*N+1)**2), '%.2fs' % (time.time() - t))
for rule, th, u in (('S-cos-12', 0.1, 0.5), ('S-cos-16', 0.1, 0.125), ('S-cos-16', 0.1, 0.5/64)):
    N, q = G.ring(4.125, 2*th*u)
    for dense in (True, False) if N < 1500 else (False,):
        t = time.time(); r = G.Seam(rule, N, th, q=q).solve(dense=dense)
        print(rule, th, u, N, 'dense' if dense else 'gmres', 'w %.6f v %.5f' % (r['w'], r['v']), 'it', r['iters'], 'res %.1e bal %+.1e fm %.1e' % (r['resid'], r['balance'], r['flux_weight_mismatch']),
              'G/q %.5f Y %.3e H %.3e X %.3e R0(2N+1)^2 %.4f' % (r['sigma_G']/q, r['sigma_Y'], r['sigma_H'], r['sigma_X'], r['R0']*(2*N+1)**2), 'open', r['n_open_G'], r['n_open_H'], r['n_open_X'], '%.2fs' % (time.time() - t))
