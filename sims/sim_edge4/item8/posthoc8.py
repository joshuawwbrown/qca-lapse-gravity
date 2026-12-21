"""Item 8, post hoc diagnostics (NOT pre-registered) for the two misses of the small density-matrix run:
(1) is the burn-induced fringe shift also there at g = 0 (then it cancels in the gravity phase)?
(2) do both misses shrink in a gentler geometry (half the kick, half the gradient)?"""
import json
import math
import os

import numpy as np

import eikonal
import run8
from run8 import TH, LIB, ptr, pulse, packet, gravimeter, burn_factor

OUT = []


def say(s):
    print(s, flush=True)
    OUT.append(s)


def dm(n, th, kap, T, g, sd, xc, Farr):
    psi = pulse(packet(n, xc, sd, th), math.pi/2, kap)
    rho = np.ascontiguousarray(np.einsum('ax,by->abxy', psi[:2], np.conj(psi[2:])))
    fp = ptr(Farr) if Farr is not None else None
    LIB.dm_evolve(ptr(rho), n, T, th, g, xc, fp)
    x = np.arange(n)
    ph = np.exp(-1j*kap*x)
    rho = np.ascontiguousarray(np.conj(rho.transpose(1, 0, 3, 2))*ph[None, None, :, None]*ph[None, None, None, :])
    LIB.dm_evolve(ptr(rho), n, T, th, g, xc, fp)
    return complex(sum((np.diagonal(rho[a, a])*np.exp(1j*kap*x)).sum() for a in (0, 1)))


D = TH.G8_DM
res = {}
for nm, kap, g in (('registered geometry', D['kappa'], D['g']), ('half kick, half gradient', D['kappa']/2, D['g']/2)):
    n, th, T, sd, xc = D['n'], D['theta0'], D['T'], D['sigma0'], 560.0
    F = burn_factor(n, D['b'], D['sm'], D['R0'])
    Farr = np.array([F(float(d)) for d in range(n)])
    Cg, n2, _, _ = gravimeter(n, T, th, kap, g, sd, xc)
    C0, _, _, _ = gravimeter(n, T, th, kap, 0.0, sd, xc)
    Bg, B0 = dm(n, th, kap, T, g, sd, xc, Farr), dm(n, th, kap, T, 0.0, sd, xc, Farr)
    ref, _ = eikonal.gravity_phase(th, g, xc, xc, kap, T)
    fr = eikonal.fringe(th, g, xc, xc, kap, T, dense=True)
    sep = np.abs(fr['sep'](np.arange(1, 2*T + 1, dtype=float)))
    pred = float(-sum(math.log(F(float(s))) for s in sep))
    grav_no, grav_b = float(np.angle(Cg*np.conj(C0))), float(np.angle(Bg*np.conj(B0)))
    r = dict(eikonal=ref, grav_noburn=grav_no, grav_burn=grav_b, rel_noburn=grav_no/ref - 1, shift_g=float(np.angle(Bg*np.conj(Cg))), shift_0=float(np.angle(B0*np.conj(C0))),
             grav_shift=grav_b - grav_no, exp_meas=-math.log(abs(Bg)/abs(Cg)), exp_pred=pred, vis_noburn=2*abs(Cg)/n2, max_sep=float(sep.max()))
    res[nm] = r
    say(f"{nm} (kappa = {kap}, g = {g}): gravity phase without burns {grav_no:+.5f} (eikonal {ref:+.5f}, rel {r['rel_noburn']:+.2e}); visibility without burns {r['vis_noburn']:.4f}; "
        f"burns move the raw fringe by {r['shift_g']:+.1e} rad at this g and {r['shift_0']:+.1e} rad at g = 0; gravity phase (g minus g = 0) moves by {r['grav_shift']:+.1e} rad; "
        f"exponent measured/predicted = {r['exp_meas']:.5f}/{pred:.5f} = {r['exp_meas']/pred:.4f}; largest separation {r['max_sep']:.0f} cells")
json.dump(res, open(os.path.join(run8.RES, 'item8_posthoc.json'), 'w'), indent=1)
open(os.path.join(run8.RES, 'item8_posthoc.txt'), 'w').write('\n'.join(OUT) + '\n')
