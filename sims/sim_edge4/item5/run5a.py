"""Item 5a driver: the isometric birth rule against copying and positive sharing (single birth, growing ring with
light and matter, Bell pair with births in Alice's arm only)."""
import json
import math
import os
import time

import numpy as np

import _paths5
from birth import coeffs, matrix, matrix_vol, give_birth, Ring

TH = _paths5.load_thresholds()
RES = os.path.join(_paths5.ROOT, 'results')
OUT, DATA = [], {}


def say(s=''):
    print(s)
    OUT.append(s)


def highk_share(v, cut=math.pi/2):
    F = np.fft.fft(v)
    k = 2*np.pi*np.fft.fftfreq(len(v))
    p = np.abs(F)**2
    return float(p[np.abs(k) > cut].sum()/p.sum())


def mean_k(v):
    F = np.fft.fft(v)
    k = 2*np.pi*np.fft.fftfreq(len(v))
    p = np.abs(F)**2
    return float((p*k).sum()/p.sum())


def peak_k(v):
    F = np.fft.fft(v)
    k = 2*np.pi*np.fft.fftfreq(len(v))
    return float(k[np.argmax(np.abs(F))])


def ring_run(rule, record=False, lam=None, sigma=None, gens=None, sync=False):
    P = dict(TH.A5_RING)
    if lam:
        P.update(lam=lam, sigma=sigma)
    if gens:
        P['gens'] = gens
    rng = np.random.default_rng(TH.SEED)
    N0 = P['N0']
    ring = Ring(N0, P['period'], np.full(N0, 0.5) if sync else rng.random(N0), rule=rule, theta=P['theta'])
    x = np.arange(N0)
    g = np.exp(-((x - 128.0)/P['sigma'])**2/4.0)
    ring.f[0] = g*np.exp(2j*np.pi*x/P['lam'])
    ring.f[0] /= np.sqrt((np.abs(ring.f[0])**2).sum())
    gm = np.exp(-((x - 64.0)/P['sigma'])**2/4.0)
    gm = gm/np.sqrt((gm**2).sum())
    ring.f[2], ring.f[3] = gm/math.sqrt(2), -gm/math.sqrt(2)
    k0 = peak_k(ring.f[0])
    dev_l = dev_m = 0.0
    trace = []
    for t in range(P['gens']*P['period']):
        ring.tick()
        nl, nm = ring.norms()
        dev_l, dev_m = max(dev_l, abs(nl - 1)), max(dev_m, abs(nm - 1))
        if record and t % 5 == 4:
            trace.append((t + 1, ring.f.shape[1], nl, nm))
    nl, nm = ring.norms()
    return dict(cells=ring.f.shape[1], births=ring.births, vol_spread=float(ring.vol.max()/ring.vol.min() - 1), light_norm2=nl, matter_norm2=nm, light_dev=dev_l, matter_dev=dev_m,
                light_highk=highk_share(ring.f[0]), matter_highk=highk_share(ring.f[2] - ring.f[3]),
                k_ratio=peak_k(ring.f[0])/k0, trace=trace, final_light=np.abs(ring.f[0])**2)


def bob_plus(Psi, beta):
    """Psi[alice index, bob polarisation]; Bob analyses at angle beta: P(+)."""
    rho = Psi.conj().T @ Psi
    rho = rho/np.trace(rho).real
    v = np.array([math.cos(beta), math.sin(beta)])
    return float((v @ rho @ v).real)


def bell_run(rule, width, n_births, seed):
    """Alice's H part on chain 1 (cells 0..L-1), V part on chain 2 (cells L..2L-1); births on chain 1 only, under the
    packet, at staggered ticks while it hops right.  Returns Bob's P(+) at 0, 22.5, 45 deg and the two branch norms."""
    rng = np.random.default_rng(seed)
    L = 64
    x = np.arange(L)
    g = np.exp(-((x - 16.0)/(width/2.355))**2/4.0) if width > 1 else (x == 16).astype(float)
    g = g/np.sqrt((g**2).sum())
    c1 = np.zeros((L, 2), complex)
    c2 = np.zeros((L, 2), complex)
    c1[:, 0] = g/math.sqrt(2)        # Alice H on chain 1, Bob H
    c2[:, 1] = g/math.sqrt(2)        # Alice V on chain 2, Bob V
    M = matrix(rule) if rule != 'isovol' else None
    centre = 16
    for k in range(n_births):
        c1 = np.roll(c1, 1, axis=0)
        c2 = np.roll(c2, 1, axis=0)
        centre += 1
        off = int(rng.integers(-max(width//2, 1), max(width//2, 1))) if width > 1 else 0
        i = (centre + off) % c1.shape[0]
        Mk = M if M is not None else matrix_vol(float(rng.choice([1.0, 0.75])), float(rng.choice([1.0, 0.75])), 0.25)
        c1 = give_birth(c1, i, Mk, axis=0)
        if i < centre:
            centre += 1
    Psi = np.concatenate([c1, c2], axis=0)
    return [bob_plus(Psi, b) for b in (0.0, math.pi/8, math.pi/4)], float((np.abs(c1)**2).sum()), float((np.abs(c2)**2).sum())


def main():
    t0 = time.time()
    ok_all = True
    # ---------------------------------------------------------------- single birth
    say('== 5a.1 one birth between two parents: is the map an isometry? ==')
    DATA['single'] = {}
    for vf in TH.A5_VFRAC:
        c = coeffs(vf)
        M = matrix('iso', vf)
        iso = float(np.abs(M.T @ M - np.eye(2)).max())
        uni = float(np.abs(M @ [1, 1] - np.array([c['s'], 2*c['b'], c['s']])).max())
        erel = abs(c['e'] - c['b']**2/(2*c['a']))
        C, Pm = matrix('copy', vf), matrix('posshare', vf)
        cu, ca = float(((C @ [1, 1])**2).sum()/2), float(((C @ [1, -1])**2).sum()/2)
        pu, pa = float(((Pm @ [1, 1])**2).sum()/2), float(((Pm @ [1, -1])**2).sum()/2)
        ok = (iso <= TH.A5_ISO_TOL and uni <= TH.A5_ISO_TOL and erel <= TH.A5_ISO_TOL and abs(cu - TH.A5_COPY['uniform']) <= TH.A5_ABL_TOL and
              abs(ca - TH.A5_COPY['alternating']) <= TH.A5_ABL_TOL and abs(pu - 1) <= TH.A5_ABL_TOL and abs(pa - TH.A5_POSSHARE_ALT[vf]) <= TH.A5_ABL_TOL)
        ok_all &= ok
        say(f"   v/V = {vf:.3f}: a = {c['a']:.6f}, b = {c['b']:.6f}, e = {c['e']:.6f}; |M^T M - 1| = {iso:.1e}, uniform pair -> uniform density within {uni:.1e}, |e - b^2/2a| = {erel:.1e} "
            f"(needed <= {TH.A5_ISO_TOL:.0e});  copy: norm^2 x{cu:.4f} (uniform), x{ca:.4f} (alternating) [pre-registered 1.5, 1.0];  positive share: x{pu:.4f}, x{pa:.4f} "
            f"[1.0, {TH.A5_POSSHARE_ALT[vf]:.4f}]: {'PASS' if ok else 'FAIL'}")
        DATA['single'][f'{vf:.3f}'] = dict(coeffs=c, iso=iso, uniform=uni, copy=(cu, ca), posshare=(pu, pa), ok=bool(ok))

    # ---------------------------------------------------------------- growing ring
    P = TH.A5_RING
    say(f"\n== 5a.2 ring growing {P['N0']} -> {P['N0']*2**P['gens']} cells by staggered births, with a light packet and a resting matter packet ==")
    DATA['ring'] = {}
    curves = {}
    for rule in ('iso', 'isovol', 'copy', 'posshare'):
        r = ring_run(rule, record=True)
        curves[rule] = np.array(r.pop('trace'))
        curves[rule + '_final'] = r.pop('final_light')
        if rule in ('iso', 'isovol'):
            ok = r['light_dev'] <= TH.NORM_TOL and r['matter_dev'] <= TH.NORM_TOL and r['light_highk'] <= TH.A5_SCATTER_MAX
            verdict = f"needed |norm^2 - 1| <= {TH.NORM_TOL:.0e} at every tick and light share at |k| > pi/2 <= {TH.A5_SCATTER_MAX}: {'PASS' if ok else 'FAIL'}"
        elif rule == 'copy':
            ok = r['light_norm2'] >= TH.A5_COPY_RING_MIN
            verdict = f"pre-registered light norm^2 >= {TH.A5_COPY_RING_MIN} (about 8): {'fails as predicted' if ok else 'NOT as predicted'}"
        else:
            lo, hi = TH.A5_POSSHARE_RING_LOSS
            loss = 1 - r['light_norm2']
            ok = lo <= loss <= hi
            verdict = f"pre-registered light loss between {lo} and {hi}: {'as predicted' if ok else 'NOT as predicted'} (loss {loss:.4f})"
        if rule == 'iso':
            iso_primary = r['light_dev'] <= TH.NORM_TOL and r['matter_dev'] <= TH.NORM_TOL
            iso_secondary = r['light_highk'] <= TH.A5_SCATTER_MAX
        else:
            ok_all &= ok
        say(f"   {rule:9s}: {r['births']} births, {r['cells']} cells; light norm^2 {r['light_norm2']:.12f} (largest |dev| {r['light_dev']:.1e}), matter norm^2 {r['matter_norm2']:.12f} "
            f"(largest |dev| {r['matter_dev']:.1e}); share at |k| > pi/2: light {r['light_highk']:.2e}, matter {r['matter_highk']:.2e}; light peak wavenumber x{r['k_ratio']:.4f} (1/8 = 0.125); {verdict}")
        DATA['ring'][rule] = dict(r, ok=bool(ok))
    np.savez(os.path.join(RES, 'item5a_curves.npz'), **curves)
    say('   post hoc (not pre-registered), isometric rule: light share at |k| > pi/2 against wavelength and number of doublings')
    DATA['ring_scan'] = {}
    for rule in ('iso', 'isovol'):
        for lam, sig in ((16.0, 10.0), (32.0, 20.0), (64.0, 20.0)):
            vals = [ring_run(rule, lam=lam, sigma=sig, gens=gn)['light_highk'] for gn in (1, 2, 3)]
            say(f"      {rule:6s} wavelength {lam:.0f} cells: after 1, 2, 3 doublings {vals[0]:.2e}, {vals[1]:.2e}, {vals[2]:.2e}")
            DATA['ring_scan'][f'{rule} {lam}'] = vals
        v = [DATA['ring_scan'][f'{rule} {k}'][0] for k in ('16.0', '32.0', '64.0')]
        say(f"      {rule:6s} first doubling: share falls x{v[0]/v[1]:.1f} and x{v[1]/v[2]:.1f} per doubling of the wavelength (k^2 scaling = x4)")
    for rule in ('iso', 'isovol'):
        vals = [ring_run(rule, lam=lam, sigma=sig, gens=1, sync=True)['light_highk'] for lam, sig in ((16.0, 10.0), (32.0, 20.0), (64.0, 20.0))]
        say(f"      control, {rule:6s}, all links give birth in the same tick (no stagger), one doubling: wavelength 16, 32, 64 -> {vals[0]:.2e}, {vals[1]:.2e}, {vals[2]:.2e} "
            f"(falls x{vals[0]/vals[1]:.1f}, x{vals[1]/vals[2]:.1f})")
        DATA['ring_scan'][f'{rule} sync'] = vals
    worst = max(float(np.abs(matrix_vol(V1, V2, 0.25).T @ matrix_vol(V1, V2, 0.25) - np.eye(2)).max()) for V1 in (1.0, 0.75) for V2 in (1.0, 0.75))
    same = float(np.abs(matrix_vol(1.0, 1.0, 0.25) - matrix('iso', 0.5)).max())
    say(f"      isovol: |M^T M - 1| over the four parent-volume cases {worst:.1e}; equal parents reproduce 'iso' with v/V = 0.5 within {same:.1e}")
    DATA['isovol_matrix'] = dict(iso=worst, same=same)
    DATA['iso_primary'], DATA['iso_secondary'] = bool(iso_primary), bool(iso_secondary)
    say(f"   fixed-coefficient isometry 'iso': norm criterion {'PASS' if iso_primary else 'FAIL'}; secondary scatter criterion {'PASS' if iso_secondary else 'FAIL'}")

    # ---------------------------------------------------------------- Bell
    say('\n== 5a.3 Bell pair, births in Alice\'s H arm only: Bob\'s P(+) at 0, 22.5, 45 deg ==')
    DATA['bell'] = {}
    base, _, _ = bell_run('iso', 8, 0, TH.SEED)
    rows = [('no births, 8-cell packet', 'iso', 8, 0, None), ('isometric, 8-cell packet, 20 births', 'iso', 8, 20, 'iso'),
            ('isometric with unequal parent volumes (random 1 or 3/4), 20 births', 'isovol', 8, 20, 'iso'),
            ('newborn copies the parent it buds from, 1-cell packet, 1 birth', 'bud', 1, 1, TH.A5_BELL_COPY),
            ('newborn copies the mean of its parents, 1-cell packet, 1 birth', 'copy', 1, 1, TH.A5_BELL_COPY_MEAN),
            ('mean copy, 8-cell packet, 20 births', 'copy', 8, 20, None), ('positive share, 8-cell packet, 20 births', 'posshare', 8, 20, None),
            ('positive share, 1-cell packet, 1 birth', 'posshare', 1, 1, None)]
    for nm, rule, width, nb, pre in rows:
        ps, nh, nv = bell_run(rule, width, nb, TH.SEED)
        shift = max(abs(p - q) for p, q in zip(ps, base))
        if pre == 'iso':
            ok = shift <= TH.NOSIG_TOL
            verdict = f"needed <= {TH.NOSIG_TOL:.0e}: {'PASS' if ok else 'FAIL'}"
        elif pre is not None:
            ok = abs(ps[0] - pre) <= TH.EXACT_TOL and shift >= TH.ABLATION_FAIL
            verdict = f"pre-registered P(H) = {pre:.6f}: {'signals, as predicted' if ok else 'NOT as predicted'}"
        else:
            ok, verdict = True, 'reported'
        ok_all &= ok
        say(f"   {nm:62s} | {ps[0]:.9f}, {ps[1]:.9f}, {ps[2]:.9f} | branch norms^2 H {nh:.6f}, V {nv:.6f} | Bob's largest shift {shift:.2e}; {verdict}")
        DATA['bell'][nm] = dict(p=ps, norm_H=nh, norm_V=nv, shift=shift, ok=bool(ok))

    DATA['pass_primary'] = bool(ok_all and iso_primary)
    DATA['pass'] = bool(ok_all and iso_primary and iso_secondary)
    say(f"\nprimary criteria (norm, Bell, ablations) with the fixed isometry: {'PASS' if DATA['pass_primary'] else 'FAIL'}; with its secondary scatter criterion: {'PASS' if DATA['pass'] else 'FAIL'}")
    DATA['runtime_s'] = time.time() - t0
    say(f"ITEM 5a as pre-registered: {'PASS' if DATA['pass'] else 'FAIL'}; volume-aware isometry (added candidate): {'PASS' if DATA['ring']['isovol']['ok'] else 'FAIL'} on the same criteria   (runtime {DATA['runtime_s']:.1f} s)")
    json.dump(DATA, open(os.path.join(RES, 'item5a.json'), 'w'), indent=1, default=lambda o: o.tolist() if hasattr(o, 'tolist') else str(o))
    open(os.path.join(RES, 'item5a.txt'), 'w').write('\n'.join(OUT) + '\n')


if __name__ == '__main__':
    main()
