"""POST-HOC grid (designed after the registered runs were seen; nothing here was registered).  Why: sigma_H / T did not follow one
power of th in run T2 and sigma_X turned out to depend on u / th.  Grid: th = 0.2/2^j (j = 5 .. 8), u = 0.5/2^n (n = 3 .. 7), rings up
to 1.06e6 columns, M = 4.125, along the columns.  python3 g_posthoc.py W;  results/posthoc/<job>.json."""
import json, os, sys, time
import g_lib as G

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, 'results', 'posthoc')


def jobs():
    J = []
    for r in ('S-cos-12', 'S-cos-16'):
        for j in (5, 6, 7, 8):
            for n in (3, 4, 5, 6, 7):
                th, u = 0.2/2**j, 0.5/2**n
                N, q = G.ring(4.125, 2*th*u)
                if N < 1.1e6:
                    J.append(dict(run='PH', rule=r, th=th, u=u, M=4.125, m_in=0, N=N, q=q, name=f'PH_{r}_j{j}_n{n}'))
    J.sort(key=lambda j: j['N'])
    return J


if __name__ == '__main__':
    W = int(sys.argv[1])
    for i, j in enumerate(jobs()):
        if i % 2 != W:
            continue
        fn = os.path.join(OUT, j['name'] + '.json')
        if os.path.exists(fn):
            continue
        t = time.time()
        r = G.Seam(j['rule'], j['N'], j['th'], q=j['q']).solve(m_in=j['m_in'], rtol=3e-12, maxiter=5)
        r.update(job=j, seconds=time.time() - t)
        json.dump(r, open(fn + '.tmp', 'w'))
        os.replace(fn + '.tmp', fn)
        print(f"{time.strftime('%H:%M:%S', time.gmtime())} {j['name']:22s} N {j['N']:8d} th {j['th']:.3e} u {j['u']:.3e} {r['seconds']:6.1f} s it {r['iters']} res {r['resid']:.1e} bal {r['balance']:+.1e}", flush=True)
