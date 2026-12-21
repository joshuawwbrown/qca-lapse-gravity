"""Plan F validation, addendum (written after f_validate.py showed +5.9 % in one 'left the incident channel' comparison at M = 4.125:
the packet's band, M = 3.8 .. 4.4, contains the opening of the G channels m = +-4 at M = 4, an integrable 1/sqrt peak that a
61-point frequency average misses).  Same comparison (a) with 2001 frequencies, (b) on a ring with M = 4.5 (no G channel opens in the band)."""
import json, math, os, time
import numpy as np
import f_lib as F
import f_validate as V

if __name__ == '__main__':
    t0 = time.time()
    lines = ['', '== V2 addendum: the +5.9 % case again ==']
    worst = 0.0
    for rule, M, qt, npts in (('S-cos-8', 4.125, 0.1, 61), ('S-cos-8', 4.125, 0.1, 2001), ('S-cos-8', 4.5, 0.1, 61), ('S-cos-8', 4.5, 0.1, 2001), ('reflect', 4.5, 0.1, 61)):
        N, q = F.ring(M, qt)
        sy = 24.0/q
        key = (rule, N)
        if 'td' not in globals() or td[0] != key:
            td = (key, V.td_run(rule, N, 0, q, sy))
        left, inter, nerr, spec, NY, T = td[1]
        fl, fi = V.fd_avg(rule, N, 0, spec, npts=npts)
        if not (M == 4.125 and npts == 61):
            worst = max(worst, abs(left/fl - 1), abs(inter/fi - 1))
        lines.append(f"   {rule:9s} N {N:4d} (M {M}) q {q:.4f}, {npts:4d} frequencies | left the incident channel: time {left:.5e} / frequency {fl:.5e} ({left/fl - 1:+.2%}) | "
                     f"|k_x| > pi/4: {inter:.5e} / {fi:.5e} ({inter/fi - 1:+.2%})")
    lines.append(f"   largest relative difference without the under-resolved first line: {worst:.2%}   (runtime {time.time() - t0:.0f} s)")
    print('\n'.join(lines))
    with open(os.path.join(V.HERE, 'results', 'validate.txt'), 'a') as f:
        f.write('\n'.join(lines) + '\n')
    with open(os.path.join(V.HERE, 'results', 'validate2.json'), 'w') as f:
        json.dump(dict(v2b=float(worst), runtime_s=time.time() - t0), f)
