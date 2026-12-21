"""Plan W registered scattering runs.  python3 w_runs.py W (W = 0 | 1): every second job; results/runs/<job>.json."""
import json, os, sys, time
import w_lib as WL
import w_prereg as P

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, 'results', 'runs')
F1 = json.load(open(os.path.join(HERE, '..', 'sim_floor', 'results', 'f1.json')))['A']


def jobs():
    J = []
    for r in P.RULES:
        for row in F1[r]:
            if 260 <= row['N'] <= P.NMAX:
                J.append(dict(run='A', rule=r, th=0.0, u=None, N=row['N'], q=row['q'], m_in=0, name=f"A_{r}_N{row['N']}"))
        for n in P.V1['n']:
            J.append(dict(run='V1', rule=r, th=P.V1['th'], u=0.5/2**n, name=f'V1_{r}_n{n:02d}'))
        for n in P.V2['n']:
            J.append(dict(run='V2', rule=r, th=P.V2['th'], u=0.5/2**n, name=f'V2_{r}_n{n:02d}'))
        for j in P.T1['j']:
            J.append(dict(run='T1', rule=r, th=0.2/2**j, u=P.T1['u'], name=f'T1_{r}_j{j:02d}'))
    for i, u in enumerate(P.D_RUN['u']):
        J.append(dict(run='D', rule='S-cos-16', th=P.D_RUN['th'], u=u, N=P.D_RUN['N'], q=2*P.D_RUN['th']*u, m_in=0, name=f'D_u{i}'))
    for j in J:
        j.setdefault('m_in', 0)
        if 'N' not in j:
            j['N'], j['q'] = WL.ring(P.M_MAIN, 2*j['th']*j['u'])
    J = [dict(j, rho=P.RHO) for j in J] + [dict(j, rho=0.0, name=j['name'] + '_rho0') for j in J if j['N'] <= 33124]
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
        WL.set_rho(j['rho'])
        try:
            r = WL.Seam(j['rule'], j['N'], j['th'], q=j['q']).solve(m_in=j['m_in'], rtol=3e-12, maxiter=5)
        except Exception as e:
            print(f"{j['name']} FAILED: {type(e).__name__}: {e}", flush=True)
            continue
        r.update(job=j, seconds=time.time() - t)
        with open(fn + '.tmp', 'w') as f:
            json.dump(r, f)
        os.replace(fn + '.tmp', fn)
        print(f"{time.strftime('%H:%M:%S', time.gmtime())} {j['name']:26s} N {j['N']:8d} th {j['th']:.3e} q {j['q']:.3e} rho {j['rho']} {r['seconds']:6.1f} s it {r['iters']} res {r['resid']:.1e} bal {r['balance']:+.1e} "
              f"G/q {r['sigma_G']/j['q']:.5f} Y {r['sigma_Y']:.3e} H {r['sigma_H']:.3e} X {r['sigma_X']:.3e} open G/H/X {r['n_open_G']}/{r['n_open_H']}/{r['n_open_X']}", flush=True)
