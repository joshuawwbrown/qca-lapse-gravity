"""T5 (exploratory, not pre-registered): what rule A does where f is NOT smooth on the cell scale.
 (a) a slab of slow cells with sharp edges: share of a light packet turned back;
 (b) cell-to-cell white noise in f on a uniform background: share of a light packet lost from the forward packet,
     and the loss of overlap of a matter packet at rest with its noise-free copy."""
import json
import math
import os

import numpy as np

import c2lib as L
import thresholds as TH

RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results')
OUT, DATA = [], {}
N, STEPS, K0, SIG = 8192, 3000, 0.15, 150.0
x = np.arange(N)


def say(s=''):
    print(s, flush=True)
    OUT.append(s)


def light(f, t0, p):
    """forward share: norm within 8 sigma of the density peak after STEPS steps, packet started at 1500 in the local medium"""
    th = L.theta_field(x, f, 0.0, t0, p)
    R, Lw = L.smooth_band_packet(N, 1500.0, SIG, K0, th[1500], th[1501], band=+1, trial=(1.0, 0.0))
    R, Lw = L.step1d(R, Lw, np.cos(th), np.sin(th), STEPS)
    d = np.abs(R)**2 + np.abs(Lw)**2
    pk = float(x[np.argmax(np.convolve(d, np.ones(65)/65, mode='same'))])
    fwd = float(d[(np.abs(x - pk) <= 8*SIG) & (x > 2500)].sum())
    return fwd, float(d.sum())


def matter(f, f_clean, t0, p, m=0.1):
    out = []
    for ff in (f, f_clean):
        th = L.theta_field(x, ff, m, t0, p)
        thc = L.theta_field(x, f_clean, m, t0, p)
        R, Lw = L.smooth_band_packet(N, 4096.0, SIG, 0.0, thc[4096], thc[4097], band=+1, trial=(1.0, -1.0))
        out.append(L.step1d(R, Lw, np.cos(th), np.sin(th), STEPS))
    (R1, L1), (R0, L0) = out
    return abs((np.conj(R0)*R1 + np.conj(L0)*L1).sum())**2


def main():
    rng = np.random.default_rng(TH.SEED)
    say('== T5a (exploratory) light packet meets a slab of slow cells with sharp edges in vacuum (k0 = 0.15, sigma = 150): share turned back ==')
    DATA['slab'] = []
    for fs in (0.999, 0.99, 0.9):
        row = []
        for width in (1, 2, 4, 64, 1000):
            f = np.ones(N)
            f[3000:3000 + width] = fs
            fwd, n2 = light(f, 1.0, 2)
            row.append((width, 1 - fwd/n2))
        DATA['slab'].append(dict(f=fs, rows=row))
        say(f"   rule A, f_slab = {fs} (1 - f^4 = {1 - fs**4:.4f}): " + ', '.join(f'{w} cells: {r:.3e}' for w, r in row))
    f = np.ones(N)
    f[3000:3064] = 0.9
    fwd, n2 = light(f, 1.0, 0)
    say(f"   rule B, f_slab = 0.9, 64 cells: {1 - fwd/n2:.1e}")
    # smooth edge for comparison: the same 1000-cell slab with a Gaussian-blurred edge of 40 cells
    f = np.ones(N)
    f[3000:4000] = 0.9
    ker = np.exp(-0.5*(np.arange(-200, 201)/40.0)**2)
    fwd, n2 = light(1 - np.convolve(1 - f, ker/ker.sum(), mode='same'), 1.0, 2)
    say(f"   rule A, f_slab = 0.9, 1000 cells, edges blurred over 40 cells: {1 - fwd/n2:.1e}")
    DATA['slab_smooth'] = 1 - fwd/n2

    say('\n== T5b (exploratory) white cell-to-cell noise in f, rms s, on a uniform background: light lost from the forward packet over 3000 steps; matter (m = 0.1, at rest) 1 - overlap^2 with the noise-free run ==')
    DATA['noise'] = []
    for name, t0, p, f0 in (('A, t0 = 1, f0 = 0.999', 1.0, 2, 0.999), ('A, t0 = 1, f0 = 0.99999', 1.0, 2, 0.99999), ('A, t0 = 0.8, f0 = 0.999', 0.8, 2, 0.999), ('B, f0 = 0.999', 1.0, 0, 0.999)):
        for s in (1e-5, 2e-5, 1e-4):
            xi = rng.standard_normal(N)
            f = f0 + s*xi
            if p:
                f = np.minimum(f, 1.0/math.sqrt(t0)) if t0 < 1 else np.minimum(f, 1.0)
            fwd, n2 = light(f, t0, p)
            fwd0, n20 = light(np.full(N, f0), t0, p)
            ov = matter(f, np.full(N, f0), t0, p)
            chi0 = math.acos(min(1.0, t0*f0**p)) if p else 0.0
            dchi = 2*t0*f0*s/math.sin(chi0) if p and chi0 > 0 else 0.0
            row = dict(rule=name, s=s, light_loss=(fwd0 - fwd)/n2, matter_loss=1 - ov, dchi=dchi, clipped=float((f0 + s*xi > f).mean()))
            DATA['noise'].append(row)
            say(f"   {name:24s} s = {s:.0e}: light lost {row['light_loss']:.3e}; matter 1 - overlap^2 = {row['matter_loss']:.3e}; rms d(chi) = {dchi:.2e}; share of cells clipped at f <= max {row['clipped']:.3f}")
    json.dump(DATA, open(os.path.join(RES, 't5.json'), 'w'), indent=1)
    open(os.path.join(RES, 't5.txt'), 'w').write('\n'.join(OUT) + '\n')


if __name__ == '__main__':
    main()
