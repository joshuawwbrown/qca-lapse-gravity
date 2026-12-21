import sys, time; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'sim_floor'))
import numpy as np, f_lib as F
for rule in ['S-cos-16', 'reflect']:
    for qt in [1e-2, 1e-3, 1e-4, 1e-5]:
        N, q = F.ring(4.125, qt)
        t = time.time(); s = F.Seam(rule, N, 2*q); r = s.solve(); ti = time.time() - t
        print(f"{rule:9s} N={N:8d} q={q:.3e} t={ti:5.1f}s it={r['iters']} res={max(r['resid']):.1e} bal={r['balance']:+.1e} G/q={r['sigma_G']/q:.5f} Gtr/q={r['sigma_G_tr']/q:.5f} "
              f"Y={r['sigma_Y']:.3e} H={r['sigma_H']:.3e} X={r['sigma_X']:.3e} R0(2N+1)^2={r['R0']*(2*N+1)**2:.4f}", flush=True)
