"""Plan G registered runs (g_prereg.py).  python3 g_runs.py W (W = 0 | 1): worker W takes every second job; results/runs/<job>.json."""
import json, os, sys, time
import g_lib as G
import g_prereg as P

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, 'results', 'runs')


def jobs():
    J = []
    for r in P.RULES:
        for n in P.V1['n']:
            J.append(dict(run='V1', rule=r, th=P.V1['th'], u=0.5/2**n, M=P.M_MAIN, m_in=0, name=f'V1_{r}_n{n:02d}'))
        for n in P.V2['n']:
            J.append(dict(run='V2', rule=r, th=P.V2['th'], u=0.5/2**n, M=P.M_MAIN, m_in=0, name=f'V2_{r}_n{n:02d}'))
        for j in P.T1['j']:
            J.append(dict(run='T1', rule=r, th=0.2/2**j, u=P.T1['u'], M=P.M_MAIN, m_in=0, name=f'T1_{r}_j{j:02d}'))
        for j in P.T2['j']:
            J.append(dict(run='T2', rule=r, th=0.2/2**j, u=P.T2['u'], M=P.M_MAIN, m_in=0, name=f'T2_{r}_j{j:02d}'))
        for i, u in enumerate(P.C_RUN['u']):
            J.append(dict(run='C', rule=r, th=P.C_RUN['th'], u=u, M=P.C_RUN['M'], m_in=P.C_RUN['m_in'], name=f'C_{r}_u{i}'))
    for i, u in enumerate(P.D_RUN['u']):
        J.append(dict(run='D', rule='S-cos-16', th=P.D_RUN['th'], u=u, N=P.D_RUN['N'], m_in=0, name=f'D_u{i}'))
    for j in J:
        qt = 2*j['th']*j['u']
        if 'N' in j:
            j['q'] = qt
        else:
            j['N'], j['q'] = G.ring(j['M'], qt)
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
        with open(fn + '.tmp', 'w') as f:
            json.dump(r, f)
        os.replace(fn + '.tmp', fn)
        print(f"{time.strftime('%H:%M:%S', time.gmtime())} {j['name']:22s} N {j['N']:8d} th {j['th']:.3e} u {j['u']:.3e} {r['seconds']:6.1f} s it {r['iters']} res {r['resid']:.1e} bal {r['balance']:+.1e}", flush=True)
