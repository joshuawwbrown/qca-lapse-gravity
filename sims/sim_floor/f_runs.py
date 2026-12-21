"""Plan F registered runs A-D (see f_prereg.py).  python3 f_runs.py W  (W = 0 | 1): worker W takes every second job; results/runs/<job>.json."""
import json, os, sys, time
import f_lib as F

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, 'results', 'runs')
RULES_A = ['reflect', 'S-lin-8', 'S-cos-8', 'S-cos-12', 'S-cos-16', 'S-gauss-16']


def jobs():
    J = []
    for n in range(16):                                           # run A (n = 14, 15 only for the two candidate rules: compute budget)
        for r in RULES_A:
            if n <= 13 or r in ('S-cos-12', 'S-cos-16'):
                J.append(dict(run='A', rule=r, M=4.125, qt=0.4/2**n, m_in=0, name=f'A_{r}_n{n:02d}'))
    for M in (4.125, 8.125, 16.125, 32.125, 64.125):              # run B
        for qt in (0.0125, 0.0015625):
            for r in ('S-cos-8', 'S-cos-16', 'reflect'):
                J.append(dict(run='B', rule=r, M=M, qt=qt, m_in=0, name=f'B_{r}_M{M}_q{qt}'))
    for qt in (0.0125, 0.003125):                                 # run C
        for r in ('S-cos-8', 'S-cos-16'):
            for m in (0, 8, 16, 24, 28, 31):
                J.append(dict(run='C', rule=r, M=32.125, qt=qt, m_in=m, name=f'C_{r}_M32.125_q{qt}_m{m}'))
    for m in (0, 32, 56, 62, 63):
        J.append(dict(run='C', rule='S-cos-16', M=64.125, qt=0.0125, m_in=m, name=f'C_S-cos-16_M64.125_q0.0125_m{m}'))
    for n in range(11):
        for r in ('S-cos-8', 'S-cos-12', 'S-cos-16'):
            J.append(dict(run='Cq', rule=r, M=16.125, qt=0.4/2**n, m_in=15, name=f'Cq_{r}_n{n:02d}'))
    for qt in (1e-2, 1e-3, 1e-4, 1e-5):                           # run D: fixed N = 256
        J.append(dict(run='D', rule='S-cos-16', N=256, qt=qt, m_in=0, name=f'D_q{qt}'))
    for j in J:
        if 'N' in j:
            j['q'] = j['qt']
        else:
            j['N'], j['q'] = F.ring(j['M'], j['qt'])
    J.sort(key=lambda j: -j['N'])
    big = [j for j in J if j['N'] > 1.5e6]                        # the two largest rings never run at the same time (memory)
    rest = [j for j in J if j['N'] <= 1.5e6]
    out = []
    for i in range(max(len(big), len(rest))):
        if i < len(big):
            out.append(big[i])
        elif i < len(rest) and len(out) % 2 == 0:
            pass
        if i < len(rest):
            out.append(rest[i])
    return out


if __name__ == '__main__':
    W = int(sys.argv[1])
    J = jobs()
    if len(J) % 2 == 0 and False:
        pass
    for i, j in enumerate(J):
        if i % 2 != W:
            continue
        fn = os.path.join(OUT, j['name'] + '.json')
        if os.path.exists(fn):
            continue
        t = time.time()
        r = F.Seam(j['rule'], j['N'], 2*j['q']).solve(m_in=j['m_in'])
        if not (j['run'] == 'B' and j['M'] >= 32):
            r.pop('chan_up'); r.pop('chan_lo')
        r.update(job=j, seconds=time.time() - t)
        with open(fn + '.tmp', 'w') as f:
            json.dump(r, f)
        os.replace(fn + '.tmp', fn)
        print(f"{time.strftime('%H:%M:%S', time.gmtime())} {j['name']:36s} N {j['N']:8d} {r['seconds']:6.1f} s it {r['iters']} res {max(r['resid']):.1e} bal {r['balance']:+.1e}", flush=True)
