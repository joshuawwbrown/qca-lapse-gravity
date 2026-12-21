"""Test A, rounded rule (no carry): each cell applies the coin angle eps * round(m f(x) / eps), eps = 2^-b rad, every tick.
 (1) free fall of a rest packet in a uniform field f = 1 - g (x - xc): fall against the exact rule for several lattice masses,
     in the critique's geometry (4096-cell ring) and with the seam of the linear field 8x farther away (32768-cell ring);
 (2) redshift staircase: energy (phase rate) of a rest packet against height, narrow and wide packets."""
import math

import numpy as np

import a_lib as A
import a_thresholds as TH
from a_common import Report

R = Report('a1_round')
say = R.say


def falls(geo, masses, bits):
    N, g, T, sig = geo['N'], geo['g'], geo['T'], geo['sig']
    x = np.arange(N)
    xc = N//2
    out = {}
    for th0 in masses:
        th = th0*(1 - g*(x - xc))
        psi0 = A.packet(N, xc, sig, 0.0, th0)
        pe = A.walk_static(psi0, th, T)
        xe = A.centroid(pe, xc)
        row = dict(exact_fall=xe, dev={}, infid={}, step={})
        for b in bits:
            eps = 2.0**-b
            pr = A.walk_static(psi0, np.round(th/eps)*eps, T)
            row['dev'][b] = A.centroid(pr, xc)/xe - 1
            row['infid'][b] = A.infid(pe, pr)
            row['step'][b] = eps/(th0*g)
        out[th0] = row
    return out


say("== A-round (1): free fall with the coin angle rounded to 2^-b rad; fall(rounded)/fall(exact) - 1 ==")
res = {}
for name, geo in (('critique geometry', TH.CRIT), ('seam 8x farther', TH.FREE)):
    res[name] = falls(geo, geo['masses'], TH.BITS)
    say(f"-- {name}: ring {geo['N']}, g {geo['g']:g}, T {geo['T']}, packet sigma {geo['sig']:g}; exact falls: "
        + ', '.join(f"th0 {m:g}: {res[name][m]['exact_fall']:+.4f}" for m in geo['masses']) + f" cells (g T^2/2 = {0.5*geo['g']*geo['T']**2:.1f})")
    say("   b  | step (cells) for th0 = %g | " % geo['masses'][0] + ' | '.join(f"th0 {m:<7g}" for m in geo['masses']) + ' | eta(0.05, 0.0731)')
    for b in TH.BITS:
        d = [res[name][m]['dev'][b] for m in geo['masses']]
        say(f"   {b:2d} | {res[name][geo['masses'][0]]['step'][b]:12.2f}              | " + ' | '.join(f"{v:+.3e}" for v in d) + f" | {d[0] - d[1]:+.3e}")
eta = {name: {b: res[name][0.05]['dev'][b] - res[name][0.0731]['dev'][b] for b in TH.BITS} for name in res}
c = eta['critique geometry']
say(f"\n   plan: |eta| at b = 14 in the critique geometry {abs(c[14]):.3e} (registered {TH.ROUND_ETA_B14[0]:g} +-25%): "
    f"{R.check('round: eta at b = 14 (critique geometry)', abs(abs(c[14])/TH.ROUND_ETA_B14[0] - 1) <= TH.ROUND_ETA_B14[1])};  at b = 28 {abs(c[28]):.3e} "
    f"(registered {TH.ROUND_ETA_B28[0]:g} +-25%): {R.check('round: eta at b = 28 (critique geometry)', abs(abs(c[28])/TH.ROUND_ETA_B28[0] - 1) <= TH.ROUND_ETA_B28[1])}")
cl, sm = [], []
for name, geo in (('critique geometry', TH.CRIT), ('seam 8x farther', TH.FREE)):
    for m in geo['masses']:
        for b in TH.BITS:
            st, d = res[name][m]['step'][b], abs(res[name][m]['dev'][b])
            if st >= 16*geo['sig']:
                cl.append((d, name, m, b))
            if st <= 2*geo['sig']:
                sm.append((d, name, m, b))
wc, ws = min(cl), max(sm)
say(f"   cliff (step >= 16 sigma, {len(cl)} runs): smallest |fall/exact - 1| = {wc[0]:.3f} ({wc[1]}, th0 {wc[2]}, b {wc[3]}) (registered >= {TH.ROUND_CLIFF}): "
    f"{R.check('round: cliff while the step exceeds the packet', wc[0] >= TH.ROUND_CLIFF)}")
say(f"   smooth (step <= 2 sigma, {len(sm)} runs): largest |fall/exact - 1| = {ws[0]:.3e} ({ws[1]}, th0 {ws[2]}, b {ws[3]}) (registered <= {TH.ROUND_SMOOTH}): "
    f"{R.check('round: fall within 1e-2 once the step is below 2 sigma', ws[0] <= TH.ROUND_SMOOTH)}")
f = eta['seam 8x farther']
ratios = {b: abs(f[b])/abs(c[b]) for b in range(16, 29)}
say("   seam 8x farther against critique geometry, |eta| ratio at b = 16..28: " + ', '.join(f"{b}: {v:.2e}" for b, v in ratios.items()))
ok_plan = all(1/TH.ROUND_FREE_FACTOR <= v <= TH.ROUND_FREE_FACTOR for v in ratios.values())
ok_mine = all(v <= TH.ROUND_FREE_MINE for b, v in ratios.items() if b >= 18)
say(f"   plan (envelope is physical, ratio within x{TH.ROUND_FREE_FACTOR:g}): {R.check('round: envelope survives with the seam 8x farther', ok_plan)};   "
    f"mine (seam artefact, ratio <= {TH.ROUND_FREE_MINE} for b >= 18): {R.check('round: envelope is a seam artefact', ok_mine, 'mine')}")
R.data['falls'] = {name: {str(m): dict(exact_fall=v['exact_fall'], dev={str(b): d for b, d in v['dev'].items()}, infid={str(b): d for b, d in v['infid'].items()},
                                        step={str(b): d for b, d in v['step'].items()}) for m, v in r_.items()} for name, r_ in res.items()}
R.data['eta'] = {name: {str(b): v for b, v in e.items()} for name, e in eta.items()}

# ------------------------------------------------------------------------------------------------ (2) redshift staircase
S = TH.STAIR
N, th0, g, b, T = S['N'], S['th0'], S['g'], S['b'], S['T']
eps = 2.0**-b
step = eps/(th0*g)
x = np.arange(N)
xc = N//2
th = th0*(1 - g*(x - xc))
thr = np.round(th/eps)*eps
say(f"\n== A-round (2): redshift staircase.  th0 {th0}, g {g:g}, b {b} (eps {eps:.3e}), step {step:.1f} cells, T {T}; energy error = -arg<psi_exact(T)|psi_rounded(T)>/T ==")
heights = np.round(xc + np.arange(0, 3*step, step/16)).astype(int)
stair = {}
for label, sig in (('narrow', S['sig_narrow']), ('wide', S['sig_wide'])):
    meas, pred = [], []
    for h in heights:
        psi0 = A.packet(N, h, sig, 0.0, th0)
        pe, pr = A.walk_static(psi0, th, T), A.walk_static(psi0, thr, T)
        meas.append(-np.angle(np.vdot(pe, pr))/T)
        pred.append(float((np.abs(psi0)**2).sum(0) @ (thr - th)))
    stair[label] = (np.array(meas), np.array(pred))
    say(f"   {label} packet (sigma {sig:g} = {sig/step:.3f} steps): energy error / eps over {len(heights)} heights: min {min(meas)/eps:+.4f}, max {max(meas)/eps:+.4f}; "
        f"largest |measured - packet average of the rounding error| = {np.abs(np.array(meas) - np.array(pred)).max()/eps:.2e} eps")
mn, pn = stair['narrow']
say(f"   narrow: measured against the packet average: {np.abs(mn - pn).max()/eps:.3e} eps (registered <= {TH.STAIR_MATCH}): "
    f"{R.check('stair: energy error is the packet average of the rounding error', np.abs(mn - pn).max()/eps <= TH.STAIR_MATCH, 'mine')}")
# two heights on one step: heights index 1 and 6 are both inside the first tread (rounding boundary at step/2 = index 8)
ia, ib = 1, 6
red_exact = th0*g*(heights[ib] - heights[ia])
# CORRECTED after the first run (kept in results/a1_round_firstrun.txt): E_round(a) - E_round(b) = [E_exact(a) - E_exact(b)] + [err(a) - err(b)] with
# E_exact(a) - E_exact(b) = th0 g (xb - xa); the first run had the sign of the second bracket reversed (it printed twice the exact redshift).
red_round = red_exact + (mn[ia] - mn[ib])
say(f"   two clocks {heights[ib] - heights[ia]} cells apart on the same tread: exact redshift {red_exact/eps:.4f} eps; with rounding {red_round/eps:+.2e} eps "
    f"(registered |.| <= {TH.STAIR_FLAT}): {R.check('stair: no redshift between two clocks on one tread', abs(red_round)/eps <= TH.STAIR_FLAT, 'mine')}")
mw = stair['wide'][0]
say(f"   wide: largest |energy error| = {np.abs(mw).max()/eps:.2e} eps (registered <= {TH.STAIR_WIDE}): "
    f"{R.check('stair: a packet two steps wide averages the staircase away', np.abs(mw).max()/eps <= TH.STAIR_WIDE, 'mine')}")
frac_cliff = sum(1 for d, *_ in cl if d >= TH.ROUND_CLIFF)/len(cl)
say(f"   POST-HOC note: in the cliff regime {frac_cliff*100:.0f}% of runs have |fall/exact - 1| >= {TH.ROUND_CLIFF}; the range is {min(res[n_][m_]['dev'][b_] for _d, n_, m_, b_ in cl):+.2f} to "
    f"{max(res[n_][m_]['dev'][b_] for _d, n_, m_, b_ in cl):+.2f}: erratic rather than uniformly small (a packet that starts on a riser gets about the right kick).")
R.data['cliff_range'] = [min(res[n_][m_]['dev'][b_] for _d, n_, m_, b_ in cl), max(res[n_][m_]['dev'][b_] for _d, n_, m_, b_ in cl)]
R.data['stair'] = dict(heights=(heights - xc).tolist(), step=step, eps=eps, narrow=dict(measured=mn.tolist(), average=pn.tolist()),
                       wide=dict(measured=mw.tolist(), average=stair['wide'][1].tolist()))

# ------------------------------------------------------------------------------------------------ (3) POST-HOC: what sets the envelope
Q = TH.NOISE
N, g, T = Q['N'], Q['g'], Q['T']
x = np.arange(N)
xc = N//2
say(f"\n== A-round (3) POST-HOC (registered in a_thresholds.py block 1 before this section ran): the envelope as frozen rounding noise ==")
say(f"   ring {N}, g {g:g}, T {T}; masses {Q['masses']}, b {Q['bits'][0]}..{Q['bits'][-1]} (step below 0.2 cell); prediction rms = K (eps/sqrt12) sqrt(1/(4 sqrt(pi) sigma^3)) / (th0 g)")
noise = {}
for sig in Q['sigmas']:
    zr, zw = [], []
    for th0 in Q['masses']:
        th = th0*(1 - g*(x - xc))
        psi0 = A.packet(N, xc, sig, 0.0, th0)
        xe = A.centroid(A.walk_static(psi0, th, T), xc)
        unit = math.sqrt(1/(4*math.sqrt(math.pi)*sig**3))/(math.sqrt(12)*th0*g)          # predicted rms of fall/exact - 1, per unit eps, K = 1
        for b in Q['bits']:
            eps = 2.0**-b
            zr.append((A.centroid(A.walk_static(psi0, np.round(th/eps)*eps, T), xc)/xe - 1)/(eps*unit))
        for seed in Q['seeds']:
            eps = 2.0**-22
            dth = (np.random.default_rng(1000*seed + int(1000*th0)).random(N) - 0.5)*eps
            zw.append((A.centroid(A.walk_static(psi0, th + dth, T), xc)/xe - 1)/(eps*unit))
    noise[sig] = (float(np.sqrt(np.mean(np.square(zr)))), float(np.sqrt(np.mean(np.square(zw)))), unit, len(zr), len(zw))
    say(f"   sigma {sig:4g}: rounding rule K_rms = {noise[sig][0]:.3f} ({len(zr)} runs);  explicit white +-eps/2 error K_rms = {noise[sig][1]:.3f} ({len(zw)} runs);  "
        f"predicted rms per eps (K = 1) = {unit:.3f}")
Ks = [noise[s_][0] for s_ in Q['sigmas']]
say(f"   K within {TH.NOISE_K} at every sigma: {R.check('noise: K of the rounding rule', all(TH.NOISE_K[0] <= k <= TH.NOISE_K[1] for k in Ks), 'mine')}")
sl = np.polyfit(np.log(Q['sigmas']), np.log([noise[s_][0]*noise[s_][2] for s_ in Q['sigmas']]), 1)[0]
say(f"   log-log slope of the rms (per eps) against sigma: {sl:.2f} (registered {TH.NOISE_SLOPE}): {R.check('noise: slope in sigma', TH.NOISE_SLOPE[0] <= sl <= TH.NOISE_SLOPE[1], 'mine')}")
rat = [noise[s_][1]/noise[s_][0] for s_ in Q['sigmas']]
say(f"   white-error rms / rounding rms: {', '.join(f'{v:.2f}' for v in rat)} (registered {TH.NOISE_WHITE}): "
    f"{R.check('noise: explicit white error reproduces the rounding rule', all(TH.NOISE_WHITE[0] <= v <= TH.NOISE_WHITE[1] for v in rat), 'mine')}")
R.data['noise'] = {str(s_): dict(K_round=v[0], K_white=v[1], unit=v[2]) for s_, v in noise.items()}
R.data['noise_K_mean'] = float(np.mean(Ks))
R.close()
