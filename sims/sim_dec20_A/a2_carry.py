"""Test A, carry rule (error diffusion): each cell applies eps * floor(theta/eps) and adds the remainder to a 64-bit accumulator; on overflow it
applies one extra quantum.  The long-run mean angle is exact; what is left is tick-scale jitter.  Measured: overlap lost against the exact
rule, where it goes (wavenumber, band), the energy gained, how it depends on the accumulators' relative phases, and free fall."""
import math

import numpy as np

import a_lib as A
import a_thresholds as TH
from a_common import Report

R = Report('a2_carry')
say = R.say
G = TH.CRIT
N, g, sig = G['N'], G['g'], G['sig']
x = np.arange(N)
xc = N//2
th0 = 0.05
th = th0*(1 - g*(x - xc))
psi0 = A.packet(N, xc, sig, 0.0, th0)

# ------------------------------------------------------------------------------------------------ (1) loss against time
b = 12
eps = 2.0**-b
say(f"== A-carry (1): critique geometry (ring {N}, th0 {th0}, g {g:g}), quantum 2^-{b}, random accumulator phases; against the exact rule ==")
say("      T   | 1 - F      | (1-F)/(eps^2 T) | share of the loss at |k| > pi/4 | negative-band gain | energy gain / (eps^2 T)")
rows = []
car = A.Carry(th, eps, 'random', seed=1)
pc, pe, t = psi0, psi0, 0
for T in (250, 500, 1000, 2000, 4000, 8000):
    pc, pe = car.walk(pc, T - t), A.walk_static(pe, th, T - t)
    t = T
    bc, be = A.bands(pc, th0), A.bands(pe, th0)
    lost = A.infid(pe, pc)
    rows.append(dict(T=T, lost=lost, coef=lost/(eps*eps*T), hik_share=(bc['hik'] - be['hik'])/lost, neg=bc['neg'] - be['neg'], heat=(bc['energy'] - be['energy'])/(eps*eps*T)))
    say(f"   {T:6d} | {lost:.3e} | {rows[-1]['coef']:.4f}          | {rows[-1]['hik_share']:.3f}                           | {rows[-1]['neg']:.3e}          | {rows[-1]['heat']:.4f}")
spec = dict(q=np.fft.fftshift(bc['q']).tolist(), carry=np.fft.fftshift(bc['spec']).tolist(), exact=np.fft.fftshift(be['spec']).tolist())
cs = [r['coef'] for r in rows if r['T'] >= 1000]
say(f"   plan: coefficient for T = 1000..8000: {min(cs):.4f} to {max(cs):.4f} (registered {TH.CARRY_COEF[0]} +-25%): "
    f"{R.check('carry: loss = 0.16 eps^2 T', all(abs(c/TH.CARRY_COEF[0] - 1) <= TH.CARRY_COEF[1] for c in cs))}")
hs = [r['hik_share'] for r in rows if r['T'] >= 1000]
say(f"   plan: share of the loss at |k| > pi/4: {min(hs):.3f} to {max(hs):.3f} (registered >= {TH.CARRY_HIK}): {R.check('carry: the loss goes to |k| > pi/4', min(hs) >= TH.CARRY_HIK)}")
hh = [r['heat'] for r in rows if r['T'] >= 1000]
say(f"   mine: energy gain per tick / eps^2 = {min(hh):.4f} to {max(hh):.4f} (registered {TH.CARRY_HEAT}): "
    f"{R.check('carry: heating coefficient', all(TH.CARRY_HEAT[0] <= h <= TH.CARRY_HEAT[1] for h in hh), 'mine')}")
R.data['loss_vs_T'] = rows
R.data['spectrum_T8000'] = spec
R.data['heat_coef'] = float(np.mean(hh))
R.data['loss_coef'] = float(np.mean(cs))

# ------------------------------------------------------------------------------------------------ (2) eps^2
say("\n== A-carry (2): loss against the quantum at T = 2000 (random phases) ==")
pe2 = A.walk_static(psi0, th, 2000)
sc = {}
for bb in (6, 8, 10, 12, 14, 16, 18):
    sc[bb] = A.infid(pe2, A.Carry(th, 2.0**-bb, 'random', seed=1).walk(psi0, 2000))
    say(f"   b {bb:2d}: 1 - F = {sc[bb]:.3e};  /(eps^2 T) = {sc[bb]/(4.0**-bb*2000):.4f}")
sl = math.log2(sc[6]/sc[14])/8
say(f"   plan: log2 slope between b = 6 and 14: {sl:.3f} per bit (registered {TH.CARRY_EPS2}): {R.check('carry: loss ~ eps^2', TH.CARRY_EPS2[0] <= sl <= TH.CARRY_EPS2[1])}")
R.data['loss_vs_b'] = {str(k): v for k, v in sc.items()}

# ------------------------------------------------------------------------------------------------ (3), (4) uniform angle
say("\n== A-carry (3): uniform coin angle (no gravity), angle = eps (204 + phi); random phases (mean of 3 seeds) and all accumulators in phase; T = 8000 ==")
uni = {}
for phi in (0.1, 0.25, 0.5, 0.8):
    thu = np.full(N, eps*(204 + phi))
    p0 = A.packet(N, xc, sig, 0.0, float(thu[0]))
    pex = A.walk_static(p0, thu, 8000)
    lr = float(np.mean([A.infid(pex, A.Carry(thu, eps, 'random', seed=s).walk(p0, 8000)) for s in (1, 2, 3)]))
    worst = 0.0
    cz = A.Carry(thu, eps, 'zero')
    pz, pz_e = p0, p0
    for _ in range(80):                                   # in-phase accumulators: track the largest loss at 80 times up to T = 8000
        pz, pz_e = cz.walk(pz, 100), A.walk_static(pz_e, thu, 100)
        worst = max(worst, A.infid(pz_e, pz))
    uni[phi] = (lr/(eps*eps*8000), phi*(1 - phi), worst/(eps*eps))
    say(f"   phi {phi:4.2f}: random phases (1-F)/(eps^2 T) = {uni[phi][0]:.4f}  [phi (1 - phi) = {uni[phi][1]:.4f}, ratio {uni[phi][0]/uni[phi][1]:.3f}];   "
        f"in phase: largest 1 - F over T <= 8000 = {uni[phi][2]:.3f} eps^2")
say(f"   mine: ratio to phi (1 - phi) within {TH.CARRY_PHI*100:.0f}%: "
    f"{R.check('carry: coefficient = phi (1 - phi)', all(abs(v[0]/v[1] - 1) <= TH.CARRY_PHI for v in uni.values()), 'mine')};   "
    f"in phase: bounded by {TH.CARRY_UNISON:g} eps^2: {R.check('carry: no loss when all cells tick in step', all(v[2] <= TH.CARRY_UNISON for v in uni.values()), 'mine')}")
# POST-HOC (added after the first run, kept in results/a2_carry_firstrun.txt; nothing registered, numbers reported as found): the coefficient is not
# phi (1 - phi).  The carry sequence of one cell is periodic in time (lines at 2 pi phi n per tick), not white, so the rate depends on where those
# lines fall in the walk's band; phi = 1/2 is a pure tone at pi per tick, which connects k = 0 to the band edge at k = pi.
scan = {}
for ph in (0.05, 0.15, 0.2, 0.3, 0.35, 0.4, 0.45, 0.55, 0.6, 0.65, 0.7, 0.75, 0.85, 0.9, 0.95):
    thu = np.full(N, eps*(204 + ph))
    p0 = A.packet(N, xc, sig, 0.0, float(thu[0]))
    scan[ph] = A.infid(A.walk_static(p0, thu, 8000), A.Carry(thu, eps, 'random', seed=1).walk(p0, 8000))/(eps*eps*8000)
say("   POST-HOC scan of phi (one seed, T = 8000): (1-F)/(eps^2 T) = " + '; '.join(f"{ph:.2f}: {v:.3f}" for ph, v in scan.items()))
R.data['uniform_scan'] = {str(k): v for k, v in scan.items()}
R.data['uniform'] = {str(k): dict(coef_random=v[0], phi_1_minus_phi=v[1], in_phase_max_over_eps2=v[2]) for k, v in uni.items()}

# ------------------------------------------------------------------------------------------------ (5) "where f varies"
say("\n== A-carry (5): accumulators started at zero in a field gradient g; loss at T = 4000 against the same field with random phases ==")
sm = {}
for gg in (0.0, 2e-8, 2e-7, 2e-6, 2e-5):
    thg = th0*(1 - gg*(x - xc))
    pex = A.walk_static(psi0, thg, 4000)
    lz = A.infid(pex, A.Carry(thg, eps, 'zero').walk(psi0, 4000))
    lr = A.infid(pex, A.Carry(thg, eps, 'random', seed=1).walk(psi0, 4000))
    dph = th0*gg/eps*4000                                 # accumulator phase difference between neighbouring cells after T ticks (turns)
    sm[gg] = (lz, lr, dph)
    say(f"   g {gg:7.0e}: zero start 1 - F = {lz:.3e};  random phases {lr:.3e};  ratio {lz/lr:.3e};  neighbour phase difference at T = {dph:.2e} turns")
ok_small = sm[TH.CARRY_SMOOTH['g_small']][0]/sm[TH.CARRY_SMOOTH['g_small']][1] <= TH.CARRY_SMOOTH['max_ratio']
rb = sm[TH.CARRY_SMOOTH['g_big']][0]/sm[TH.CARRY_SMOOTH['g_big']][1]
say(f"   mine: ratio <= {TH.CARRY_SMOOTH['max_ratio']} at g = 2e-8: {R.check('carry: little loss while neighbouring cells tick in step', ok_small, 'mine')};   "
    f"ratio at g = 2e-5 = {rb:.3f} (registered {TH.CARRY_SMOOTH['band']}): {R.check('carry: full loss once the field has dephased the cells', TH.CARRY_SMOOTH['band'][0] <= rb <= TH.CARRY_SMOOTH['band'][1], 'mine')}")
R.data['zero_start'] = {str(k): dict(zero=v[0], random=v[1], neighbour_turns=v[2]) for k, v in sm.items()}

# ------------------------------------------------------------------------------------------------ (7) free fall
say("\n== A-carry (7): free fall with the carry rule, critique geometry, T = 2000: eta(0.05, 0.0731) = difference of fall(carry)/fall(exact) ==")
fe = {}
for m in G['masses']:
    thm = m*(1 - g*(x - xc))
    p0 = A.packet(N, xc, sig, 0.0, m)
    xe = A.centroid(A.walk_static(p0, thm, G['T']), xc)
    fe[m] = {}
    for bb in TH.BITS:
        fe[m][bb] = (A.centroid(A.Carry(thm, 2.0**-bb, 'zero').walk(p0, G['T']), xc)/xe - 1,
                     A.centroid(A.Carry(thm, 2.0**-bb, 'random', seed=1).walk(p0, G['T']), xc)/xe - 1)
eta = {bb: (fe[0.05][bb][0] - fe[0.0731][bb][0], fe[0.05][bb][1] - fe[0.0731][bb][1]) for bb in TH.BITS}
for bb in TH.BITS:
    say(f"   b {bb:2d}: zero start eta = {eta[bb][0]:+.3e} ({abs(eta[bb][0])*2.0**bb:8.3f} x 2^-b);   random phases eta = {eta[bb][1]:+.3e} ({abs(eta[bb][1])*2.0**bb:8.3f} x 2^-b)")
worst = max(abs(eta[bb][i]) for bb in range(16, 29) for i in (0, 1))
say(f"   plan (A3, first version): carry gives eta at the floating-point floor: largest |eta| for b >= 16 = {worst:.2e} (registered <= {TH.CARRY_ETA_FLOOR:g}): "
    f"{R.check('carry: eta at the floating-point floor', worst <= TH.CARRY_ETA_FLOOR)}")
rr = [abs(eta[bb][1])*2.0**bb for bb in range(16, 29)]
say(f"   mine: random phases, |eta| / 2^-b for b = 16..28: {min(rr):.3f} to {max(rr):.3f} (registered {TH.CARRY_ETA_MINE}): "
    f"{R.check('carry: eta first order in eps with random phases', all(TH.CARRY_ETA_MINE[0] <= v <= TH.CARRY_ETA_MINE[1] for v in rr), 'mine')}")
R.data['eta'] = {str(bb): dict(zero=v[0], random=v[1]) for bb, v in eta.items()}
R.close()
