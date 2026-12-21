"""sim_edge5 driver 2: exact slice-solver scans (gravity as a linear potential; g = 0 is the walk itself).
Writes results/slice_runs.json.  Sections: cause (which dispersion), vscan (g = 0, kick size), scale (diffusive
refinement), strength, kernel, order."""
import json
import math
import os
import sys
import time

import numpy as np

import gm5
from gm5 import BASE as B

OUT = os.path.join(gm5.RES, 'slice_runs.json')
R = json.load(open(OUT)) if os.path.exists(OUT) else {}
th, kap, T, sd, g, R0 = B['theta0'], B['kappa'], B['T'], B['sigma0'], B['g'], B['R0']
FB = gm5.burn_factor(1 << 15, B['b'], B['sm'], R0)                    # F(d) of the registered rule, real d
EPS = -math.log(FB(4000.0))


def Fs(n, s=1.0, power=1.0, R0_=None, kern=None):
    """F'(d') = F(d'/s)^(power/s^2) on an n-ring (even in d')."""
    d = np.abs(np.fft.fftfreq(n)*n)/s
    if kern is not None:
        return kern(d)**(power/s**2)
    F = FB if R0_ is None else gm5.burn_factor(1 << 15, B['b'], B['sm'], R0_)
    return np.array([F(float(x)) for x in d])**(power/s**2)


def save():
    json.dump(R, open(OUT, 'w'), indent=1)


def do(sec, tag, fn):
    R.setdefault(sec, {})
    if tag not in R[sec]:
        t = time.time()
        R[sec][tag] = fn()
        R[sec][tag]['runtime'] = time.time() - t
        save()
    r = R[sec][tag]
    print(sec, tag, {k: (float('%.5g' % v) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)
    return r


which = sys.argv[1:] or ['cause', 'vscan', 'scale', 'strength', 'kernel', 'order', 'pert']
if 'cause' in which:
    n = 4096
    F = Fs(n)
    for band in ('parab1', 'dirac1', 'lattice1', 'walk'):
        do('cause', band, lambda: gm5.slice_measure(n, th, kap, T, sd, F, th*g, band=band))
if 'order' in which:
    n = 4096
    F = Fs(n)
    for band in ('parab1', 'dirac1', 'walk'):
        do('order', band + '_burn_first', lambda: gm5.slice_measure(n, th, kap, T, sd, F, th*g, order=1, band=band))
if 'strength' in which:
    n = 4096
    for p in (0.25, 0.5, 2.0, 4.0):
        F = Fs(n, power=p)
        for band in ('dirac1', 'walk'):
            do('strength', f'{band}_p{p}', lambda: dict(gm5.slice_measure(n, th, kap, T, sd, F, th*g, band=band), power=p, eps=p*EPS))
if 'kernel' in which:
    n = 4096
    for R0_ in (1.5, 6.0, 12.0, 24.0):
        F = Fs(n, R0_=R0_)
        for band in ('dirac1', 'walk'):
            do('kernel', f'{band}_gauss_R0_{R0_}', lambda: dict(gm5.slice_measure(n, th, kap, T, sd, F, th*g, band=band), R0=R0_, eps=float(-math.log(F[n//2]))))
    # other kernel shapes with the registered saturation level: F = 1 - (1 - Fsat) (1 - shape(d))
    sat = 1 - math.exp(-EPS)
    shapes = {'exp_R3': lambda d: np.exp(-d/3.0), 'lorentz_R3': lambda d: 1/(1 + (d/3.0)**2), 'gauss_same_sat_R3': lambda d: np.exp(-d*d/36.0),
              'gauss_same_sat_R12': lambda d: np.exp(-d*d/576.0)}
    for nm, sh in shapes.items():
        F = Fs(n, kern=lambda d: 1 - sat*(1 - sh(d)))
        for band in ('parab1', 'dirac1', 'walk'):
            do('kernel', f'{band}_{nm}', lambda: dict(gm5.slice_measure(n, th, kap, T, sd, F, th*g, band=band), eps=EPS))
if 'vscan' in which:
    # g = 0, fixed burn rule, fixed largest separation (T ~ 1/kappa): exact walk and one-band Dirac
    for j in (-1, 0, 1, 2, 3, 4):
        k_, T_ = kap/2**j, int(round(T*2**j))
        n = 4096 if j < 3 else 8192
        F = Fs(n)
        for band in ('dirac1', 'walk'):
            def fn():
                b = gm5.slice_run(n, th, k_, T_, sd, F, 0.0, band=band)
                c = gm5.slice_run(n, th, k_, T_, sd, None, 0.0, band=band)
                return dict(kappa=k_, T=T_, v=k_/math.tan(th), shift_0=float(np.angle(b/c)), exp_0=-math.log(abs(b/c)), vis_noburn=2*abs(c))
            do('vscan', f'{band}_kappa{k_:.5f}', fn)
if 'scale' in which:
    for s in (0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0):
        n = 1 << int(math.ceil(math.log2(1024*s)))
        n = max(n, 2048)
        F = Fs(n, s=s)
        for band in ('dirac1', 'lattice1', 'walk'):
            if band == 'walk' and s > 4:
                continue
            do('scale', f'{band}_s{s}', lambda: dict(gm5.slice_measure(n, th, kap/s, int(round(T*s*s)), sd*s, F, th*g/s**3, band=band), s=s, n=n))
if 'pert' in which:
    # weak, fine-grained regime: compare with the first-order formulas  shift_0 = (3/2) eps / m,  grav = -3 eps f T / (m kappa)
    for s, p in ((4.0, 0.05), (4.0, 0.2), (8.0, 0.05)):
        n = 1 << int(math.ceil(math.log2(1024*s)))
        F = Fs(n, s=s, power=p)
        for band in ('dirac1', 'walk'):
            if band == 'walk' and s > 4:
                continue
            m = th if band == 'dirac1' else math.tan(th)
            do('pert', f'{band}_s{s}_p{p}', lambda: dict(gm5.slice_measure(n, th, kap/s, int(round(T*s*s)), sd*s, F, th*g/s**3, band=band), s=s, power=p,
                                                         eps_tick=p*EPS/s**2, pred_shift_0=1.5*p*EPS/s**2/m, pred_grav=-3*(p*EPS/s**2)*(th*g/s**3)*(T*s*s)/(m*kap/s)))
R['eps_registered'] = EPS
save()
print('done')
