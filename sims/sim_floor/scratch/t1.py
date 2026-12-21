import sys, time; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'sim_floor'))
import numpy as np, f_lib as F
for rule in ['S-cos-8', 'reflect']:
    for M, qt in [(4.125, 0.4), (4.125, 0.1)]:
        N, q = F.ring(M, qt)
        s = F.Seam(rule, N, 2*q)
        t = time.time(); rd = s.solve(dense=True); td = time.time() - t
        t = time.time(); ri = s.solve(); ti = time.time() - t
        keys = ['sigma_G', 'sigma_G_tr', 'sigma_Y', 'sigma_H', 'sigma_X', 'R0', 'T0', 'balance']
        print(rule, N, f'q={q:.4f}', 'dense', td, 'iter', ti, ri['iters'], ri['resid'])
        for k in keys: print(f'   {k:10s} dense {rd[k]:+.10e}  gmres {ri[k]:+.10e}')
