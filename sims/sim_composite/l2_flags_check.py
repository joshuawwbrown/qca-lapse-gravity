"""POST-HOC check: flag content of the bound states of world S (cross bond, phi 0.6, m 0.1, U_off 0.02).  Writes results/l2_flags_check.txt."""
import sys, math, numpy as np
sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__)))
import l_pair as P
f0 = math.exp(-0.02); m, L = 0.1, 256; thr = 2*m*f0
s = P.s_flag(f0); d = np.array([s[1], -s[0]])
W = P.W_stay(m, f0, 0.0, 0.6, 'cross', L)
for E, v in P.scan_states(W, 1, 0.5*thr, 0.999*thr):
    if P.tail_stay(v, L) > 1e-3: continue
    t = v.reshape(2, 2, 2, 2, 2*L + 1)
    sh = lambda a, b: float((np.abs(np.einsum('afbgr,f,g->abr', t, a, b))**2).sum())
    print('E/2mf %.5f  flags: low-low %.3f  partner-partner %.3f  mixed %.3f' % (E/thr, sh(s, s), sh(d, d), sh(s, d) + sh(d, s)))
