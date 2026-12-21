"""helper: the registered jobs still missing, largest first (same code and stopping rule as g_runs.py after the 17:38 note)"""
import json, os, time
import g_lib as G, g_runs
for j in reversed(g_runs.jobs()):
    fn = os.path.join(g_runs.OUT, j['name'] + '.json')
    if os.path.exists(fn):
        continue
    t = time.time()
    r = G.Seam(j['rule'], j['N'], j['th'], q=j['q']).solve(m_in=j['m_in'], rtol=3e-12, maxiter=5)
    r.update(job=j, seconds=time.time() - t)
    if not os.path.exists(fn):
        json.dump(r, open(fn + '.tmp', 'w')); os.replace(fn + '.tmp', fn)
    print(f"{time.strftime('%H:%M:%S', time.gmtime())} {j['name']:22s} N {j['N']:8d} th {j['th']:.3e} u {j['u']:.3e} {r['seconds']:6.1f} s it {r['iters']} res {r['resid']:.1e} bal {r['balance']:+.1e}", flush=True)
