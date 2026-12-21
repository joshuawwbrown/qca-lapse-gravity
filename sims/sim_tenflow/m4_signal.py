"""M4 (plan V2 item 5, replaces Test 3), 1D.
 (a) A mesh sourced by a mass in superposition of two places (entangled with a distant qubit held by Alice): does Bob's probe,
     which crosses one of the two places, show Alice's choice of measurement?  Mesh sourced by the expectation of the mass
     (collapsing with Alice's Z result) against a mesh per branch (in superposition with the mass).
 (b) The cell-insertion map under a packet: a cell appears under a packet at rest (and a moving one).  Sudden (empty cell;
     copy of the neighbour) against a fractional cell coupled in slowly (all-pass side slot, the 1D form of rule T)."""
import math

import numpy as np

import m_thresholds as TH
from m_common import Report
from m1_regress_lib import make_mesh, packet, walk

R = Report('m4')
say = R.say

# ------------------------------------------------------------------ (a)
C = TH.M4A
X, m = C['X'], C['m']
ring = lambda x, xs: np.minimum(np.abs(x - xs), X - np.abs(x - xs))
bins = np.arange(0, X + 1)
grid = bins[:-1] + 0.5
dens = lambda a, xc_: np.interp(grid, xc_, (np.abs(a)**2).sum(0)/np.gradient(xc_))


def probe(Ufun):
    xc, th, _ = make_mesh(Ufun, X, m)
    # CORRECTED after the first run (kept in results/m4_firstrun_start_and_binning_artefacts.txt): the packet now starts at the
    # coordinate x0 itself (fractional cell index) instead of the next whole cell, and Bob's distribution is the probability per
    # unit coordinate length interpolated on a fixed grid instead of cells dropped into unit bins (both were O(1 cell) artefacts
    # that differ from mesh to mesh at first order).
    i0 = float(np.interp(C['x0'], xc, np.arange(len(xc))))
    o = walk(packet(len(xc), i0, C['sig'], C['k'], m), th, C['T'])
    d = (np.abs(o)**2).sum(0)/np.gradient(xc)
    return np.interp(grid, xc, d), o, xc


say("== M4a mass in superposition of x = %g (on the probe's path) and x = %g (off it); U = U0 / (1 + (d/%g)^2); probe m %g, v 0.447 c ==" % (C['xL'], C['xR'], C['w'], m))
say("   Alice holds the qubit entangled with the mass's place.  Z: she learns the place.  X (or nothing): the mass stays superposed.")
tvs, rows = [], []
for U0 in C['U0']:
    UL = lambda x, U0=U0: U0/(1 + (ring(x, C['xL'])/C['w'])**2)
    UR = lambda x, U0=U0: U0/(1 + (ring(x, C['xR'])/C['w'])**2)
    PL, oL, xL_ = probe(UL)
    PR, oR, xR_ = probe(UR)
    Pavg, _o, _x = probe(lambda x: 0.5*(UL(x) + UR(x)))
    # expectation-sourced mesh: Z -> mesh of the place found (half each); X -> mesh of the mean density
    tv_exp = 0.5*np.abs(0.5*(PL + PR) - Pavg).sum()
    # mesh per branch: joint state sum_a |a>_Alice |place_a> |probe on mesh_a>; Alice measures Z or X; Bob reads his coordinate bin
    # (the bin of a cell depends on the branch: the mass's place is part of the record, so branches never interfere at Bob's)
    amp = [oL/math.sqrt(2), oR/math.sqrt(2)]                                    # amp[place][mover, cell], Alice's qubit = place
    PZ = sum(dens(a, xc_) for a, xc_ in zip(amp, (xL_, xR_)))
    PXb = np.zeros(len(bins) - 1)
    for sgn in (1, -1):                                                         # Alice's outcome +-: <+-|a> = 1/sqrt2, sign for a = R
        for a, xc_, s in ((amp[0], xL_, 1), (amp[1], xR_, sgn)):               # place states stay orthogonal: add probabilities
            PXb += dens(s*a/math.sqrt(2), xc_)
    tv_br = 0.5*np.abs(PZ - PXb).sum()
    nL, nR = oL.shape[1], oR.shape[1]
    ov = abs(np.vdot(oL[:, :min(nL, nR)], oR[:, :min(nL, nR)]))
    mean_shift = float((PL - PR) @ (bins[:-1] + 0.5))
    rows.append(dict(U0=U0, tv_exp=tv_exp, tv_branch=tv_br, cells_L=nL, cells_R=nR, overlap_index=ov, mean_shift=mean_shift))
    tvs.append(tv_exp)
    say(f"   U0 {U0:5.3f}: probe centroid with the mass on its path - off it = {mean_shift:+.3f} cells; "
        f"expectation-sourced mesh: total-variation distance between Bob's distributions (Alice Z / Alice X) = {tv_exp:.3e};  mesh per branch: {tv_br:.1e}"
        f"   [cells {nL}/{nR}; |<probe_L|probe_R>| by cell index {ov:.4f}]")
ex = [math.log(tvs[i + 1]/tvs[i])/math.log(C['U0'][i + 1]/C['U0'][i]) for i in range(len(tvs) - 1)]
say(f"   expectation-sourced: shift at U0 = 0.04 is {tvs[1]:.2e} (>= {TH.M4A_EXPECT_MIN}: it signals): {R.check('M4a expectation-sourced mesh signals', tvs[1] >= TH.M4A_EXPECT_MIN, 'mine')};  "
    f"growth exponents in U0: {', '.join(f'{e:.2f}' for e in ex)} (registered {TH.M4A_EXPONENT}): {R.check('M4a shift grows as U0^2', all(TH.M4A_EXPONENT[0] <= e <= TH.M4A_EXPONENT[1] for e in ex), 'mine')}")
say(f"   mesh per branch: largest shift {max(r['tv_branch'] for r in rows):.1e} (<= {TH.M4A_BRANCH}): {R.check('M4a branch-sourced mesh does not signal', max(r['tv_branch'] for r in rows) <= TH.M4A_BRANCH, 'mine')}")
# POST-HOC: weaker fields.  At U0 >= 0.02 the well (depth m U0) is not small against the kinetic energy of the packet's slow part
# (momentum spread 42%), so the response is not perturbative there; the second-order law should show at smaller U0.
tw = []
for U0 in (0.00125, 0.0025, 0.005, 0.01):
    UL = lambda x, U0=U0: U0/(1 + (ring(x, C['xL'])/C['w'])**2)
    UR = lambda x, U0=U0: U0/(1 + (ring(x, C['xR'])/C['w'])**2)
    tw.append((U0, 0.5*np.abs(0.5*(probe(UL)[0] + probe(UR)[0]) - probe(lambda x: 0.5*(UL(x) + UR(x)))[0]).sum()))
say("   POST-HOC, weaker fields: " + ', '.join(f'U0 {u:g}: {t:.2e}' for u, t in tw) + ";  growth exponents " + ', '.join(f'{math.log(tw[i + 1][1]/tw[i][1])/math.log(2):.2f}' for i in range(3))
    + "  (second order where the well is shallow against the packet's kinetic energy)")
R.data['signal_weak'] = tw
say("   Reading: a mesh set by the mean mass density (updated when a distant measurement collapses the mass) lets Alice shift Bob's")
say("   statistics at second order in U; only a mesh that is itself in superposition with the mass (cells as quantum records) is safe.")
say("   Then the two branches have different cell layouts; here they have the same cell count, and Bob's result needs no identification")
say("   of cells across branches because the mass's place stays recorded.  Recombining the mass would need one (not tested).")
R.data['signal'] = rows

# ------------------------------------------------------------------ (b)
D = TH.M4B
N, m = D['N'], D['m']
say(f"\n== M4b a cell is inserted under a packet (1D coin world, m = {m}, ring of {N} cells, Gaussian sigma {D['sig']:g}) ==")
say("   h = rise of sum_k |c_k|^2 E(k) (both bands counted with positive energy) / density at the new cell; neg = negative-band share / density")


def energy(psi):
    n = psi.shape[1]
    q = 2*np.pi*np.fft.fftfreq(n)
    Rk, Lk = np.fft.fft(psi[0])/math.sqrt(n), np.fft.fft(psi[1])/math.sqrt(n)
    E = np.arccos(np.cos(m)*np.cos(q))
    lam, lam2 = np.exp(-1j*E), np.exp(1j*E)
    U11, U12 = np.exp(-1j*q)*np.cos(m), np.exp(-1j*q)*1j*np.sin(m)
    U21, U22 = np.exp(1j*q)*1j*np.sin(m), np.exp(1j*q)*np.cos(m)
    pr = ((U11 - lam2)*Rk + U12*Lk)/(lam - lam2)
    pl = (U21*Rk + (U22 - lam2)*Lk)/(lam - lam2)
    pos = np.abs(pr)**2 + np.abs(pl)**2
    tot = np.abs(Rk)**2 + np.abs(Lk)**2
    return float((tot*E).sum()), float((tot - pos).sum())


def ramp_run(psi, j0, Tr, Tafter=0):
    """N + 1 ring; cell j0 is the new cell, empty and uncoupled at t = 0; its all-pass coupling rises over Tr ticks: s = sin^2(pi t / 2 Tr)"""
    c, sn = math.cos(m), 1j*math.sin(m)
    for t in range(1, Tr + Tafter + 1):
        s = math.sin(math.pi*min(t, Tr)/(2*Tr))**2
        ce, se = (1 - s*s)/(1 + s*s), 2*s/(1 + s*s)
        r, l = c*psi[0] + sn*psi[1], sn*psi[0] + c*psi[1]
        r, l = np.roll(r, 1), np.roll(l, -1)
        u, v = r[j0], r[j0 + 1]
        r[j0], r[j0 + 1] = se*u - ce*v, ce*u + se*v
        u, v = l[j0], l[j0 - 1]
        l[j0], l[j0 - 1] = se*u - ce*v, ce*u + se*v
        psi = np.array([r, l])
    return psi


def cycle_run(psi, j0, Tr):
    """POST-HOC: couple the new cell in over Tr ticks and out again over Tr ticks (same schedule reversed), then take it away.
    Returns the state on the old ring and the probability left in the cell (it can only be removed empty)."""
    c, sn = math.cos(m), 1j*math.sin(m)
    for t in range(1, 2*Tr + 1):
        s = math.sin(math.pi*(t if t <= Tr else 2*Tr - t)/(2*Tr))**2
        ce, se = (1 - s*s)/(1 + s*s), 2*s/(1 + s*s)
        r, l = c*psi[0] + sn*psi[1], sn*psi[0] + c*psi[1]
        r, l = np.roll(r, 1), np.roll(l, -1)
        u, v = r[j0], r[j0 + 1]
        r[j0], r[j0 + 1] = se*u - ce*v, ce*u + se*v
        u, v = l[j0], l[j0 - 1]
        l[j0], l[j0 - 1] = se*u - ce*v, ce*u + se*v
        psi = np.array([r, l])
    return np.delete(psi, j0, axis=1), float((np.abs(psi[:, j0])**2).sum())


res, cyc = {}, {}
for label, k in (('at rest', 0.0), (f"moving, k = {D['k_moving']}", D['k_moving'])):
    psi0 = packet(N, N//2, D['sig'], k, m)
    j0 = N//2
    E0, n0 = energy(psi0)
    rho = float(0.5*((np.abs(psi0[:, j0 - 1])**2).sum() + (np.abs(psi0[:, j0])**2).sum()))
    emp = np.insert(psi0, j0, 0.0, axis=1)
    cpy = np.insert(psi0, j0, psi0[:, j0 - 1], axis=1)
    cpy[:, j0 - 1:j0 + 1] /= math.sqrt(2)
    out = {}
    for name, st in (('empty', emp), ('copy', cpy)):
        E1, n1 = energy(st)
        out[name] = ((E1 - E0)/rho, (n1 - n0)/rho, abs(np.linalg.norm(st) - 1))
    for Tr in D['ramps']:
        st = ramp_run(emp.copy(), j0, Tr)
        E1, n1 = energy(st)
        out[Tr] = ((E1 - E0)/rho, (n1 - n0)/rho, abs(np.linalg.norm(st) - 1))
    res[label] = out
    cyc[label] = {}
    free = {Tr: energy(walk(psi0.copy(), np.full(N, m), 2*Tr))[0] for Tr in D['ramps']}      # same time on the old ring (energy is conserved there)
    for Tr in D['ramps']:
        st, left = cycle_run(emp.copy(), j0, Tr)
        E2, n2 = energy(st/np.linalg.norm(st))
        cyc[label][Tr] = ((E2 - E0)/rho, left/rho, (n2 - n0)/rho)
    say(f"   packet {label}: energy before {E0:.6f} (m = {m}), density at the new cell {rho:.5f}")
    say(f"      sudden, empty cell:   h = {out['empty'][0]:+.4f}, neg = {out['empty'][1]:.4f}")
    say(f"      sudden, copy (Y map): h = {out['copy'][0]:+.4f}, neg = {out['copy'][1]:.4f}")
    say("      fractional cell coupled in over T ticks:  " + ';  '.join(f"T {Tr}: h = {out[Tr][0]:+.3e}, neg = {out[Tr][1]:.1e}" for Tr in D['ramps']))
o = res['at rest']
he = o['empty'][0]
say(f"   registered (packet at rest): sudden h = {he:.3f} (in {TH.M4B_SUDDEN_H}): {R.check('M4b sudden insertion heats, h ~ 1', TH.M4B_SUDDEN_H[0] <= he <= TH.M4B_SUDDEN_H[1], 'mine')};  "
    f"neg = {o['empty'][1]:.3f} (in {TH.M4B_SUDDEN_NEG}): {R.check('M4b sudden: negative-band share', TH.M4B_SUDDEN_NEG[0] <= o['empty'][1] <= TH.M4B_SUDDEN_NEG[1], 'mine')}")
say(f"      copy / empty = {o['copy'][0]/he:.3f} (in {TH.M4B_COPY}): {R.check('M4b copy map heats less but of the same order', TH.M4B_COPY[0] <= o['copy'][0]/he <= TH.M4B_COPY[1], 'mine')};  "
    f"ramp of one tick against empty: {abs(o[1][0] - he):.1e} (<= {TH.M4B_RAMP1}): {R.check('M4b ramp 1 = empty (code check)', abs(o[1][0] - he) <= TH.M4B_RAMP1, 'mine')}")
r64, r1024 = abs(o[64][0])/he, abs(o[1024][0])/he
sl = math.log(abs(o[64][0])/abs(o[1024][0]))/math.log(16) if o[1024][0] != 0 else float('inf')
say(f"      |h(T)| / h(sudden): T = 64: {r64:.2e} (<= {TH.M4B_RAMP_64}): {R.check('M4b ramp 64 cuts the heat 100x', r64 <= TH.M4B_RAMP_64, 'mine')};  "
    f"T = 1024: {r1024:.2e} (<= {TH.M4B_RAMP_1024}): {R.check('M4b ramp 1024 cuts the heat 1e4x', r1024 <= TH.M4B_RAMP_1024, 'mine')};  "
    f"log-slope 64 -> 1024: {sl:.2f} (>= {TH.M4B_RAMP_EXP}): {R.check('M4b heat falls at least as T^-1.5', sl >= TH.M4B_RAMP_EXP, 'mine')}")
say("   POST-HOC: the energy change left at long T is negative: the packet is stretched by one cell and gives up kinetic energy (work, not heat).")
say("   The negative-band share (irreversible) falls as T^%.1f between T = 64 and 1024.  Closed cycle (cell coupled in over T, out over T, removed):" % (math.log(max(o[1024][1], 1e-300)/o[64][1])/math.log(16)))
for label in res:
    say(f"      packet {label}: " + ';  '.join(f"T {Tr}: energy change / density {cyc[label][Tr][0]:+.1e}, left in the cell / density {cyc[label][Tr][1]:.1e}" for Tr in D['ramps']))
say(f"   norm kept in every case: largest |norm - 1| = {max(v[2] for o in res.values() for v in o.values()):.1e}")
# what it means for the Earth (arithmetic from the measured h; lattice unit of energy = hbar / tick)
dU = 2*0.0167*9.87e-9                                # yearly swing of the Sun's potential at the Earth (e = 0.0167, U = 9.87e-9)
E_planck = 1.956e9                                   # J, if the tick is the Planck time
nucleons, half_year = 5.972e24/1.6726e-27, 1.578e7
allowed = TH.EARTH['heat_TW']*1e12*half_year/nucleons
say("\n   Scale (arithmetic, not simulated): a particle sees 2 dU of its own length in new cells when U changes by dU, so heat per particle = 2 dU h.")
say(f"   Earth, yearly swing of the Sun's potential dU = {dU:.2e}: sudden insertion (h = {he:.2f}, Planck tick) -> {2*dU*he*E_planck:.2f} J per particle per half-year;")
say(f"   {TH.EARTH['heat_TW']:g} TW over half a year is {allowed:.1e} J per nucleon, so h must be below {allowed/(2*dU*E_planck):.1e}: sudden insertion is excluded by ~{2*dU*he*E_planck/allowed:.0e}.")
hs = sorted((Tr, abs(o[Tr][0])) for Tr in D['ramps'] if Tr >= 64)
say(f"   Slow insertion (measured): |h| = {', '.join(f'{v:.1e} at T {t}' for t, v in hs)};  |h| x T = {', '.join(f'{v*t:.2f}' for t, v in hs)} (m = {m}).  The registered h does not fall as fast")
say("   as I registered: what is left is an intra-band energy change of either sign, of order m/T (written after seeing it: the packet is stretched")
say(f"   by one cell in T ticks; work on a free packet rather than pair-like excitation, which falls as T^-4.5).  If |h| ~ 0.3/T held, h < {allowed/(2*dU*E_planck):.1e}")
say(f"   needs T > {0.3/(allowed/(2*dU*E_planck)):.0e} ticks per insertion; the yearly swing asks for one insertion per cell every ~{1/(2*dU/(half_year/5.39e-44)):.0e} ticks.  (Arithmetic on an")
say("   extrapolated law, not a measurement.)")
R.data['insertion'] = {k: {str(a): b for a, b in v.items()} for k, v in res.items()}
R.data['cycle'] = {k: {str(a): b for a, b in v.items()} for k, v in cyc.items()}
R.close()
