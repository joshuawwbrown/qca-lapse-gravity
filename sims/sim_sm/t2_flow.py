"""Test 2 (run second): gravity from the flow layer alone.  Three variants:
  level-read      the cell reads its own level or inflow (design as written)
  packet-carried  the packet accumulates U (T0 - level per tick, link current / c^2 per hop); one scalar species
  ten species     the same rule ten times (energy, 4 x momentum, stress), ten integrals per packet
Writes results/t2.txt, results/t2.json, results/t2_curves.npz."""
import math
import os

import numpy as np
from scipy.integrate import solve_ivp

import sm_flow as FL
import sm_inputs as IN
import sm_thresholds as TH
from sm_common import Report, RES

R = Report('t2')
say = R.say
CURVES = {}


def part_level_and_tally():
    N, c2, steps = TH.T2_N, TH.T2_C2, TH.T2_STEPS
    cx = N//2
    say(f"== 2.1 steady lump sink, {N}^3 cells, c^2 = {c2}, {steps} steps, no friction: what a cell can sense ==")
    p, j, tally, _ = FL.run(N, c2, steps, FL.lump(N, (cx, cx, cx)))
    rows = []
    for r in (10, 16, 24):
        ref = 1/(4*math.pi*c2*r)
        lev, tl = (FL.T0 - p[cx + r, cx, cx])/ref, tally[cx + r, cx, cx]/ref
        rows.append((r, lev, tl, j[0][cx + r, cx, cx]))
        say(f"   r = {r:2d}: level deficit / (S / 4 pi c^2 r) = {lev:+.2e};  time-integral of the deficit (tally) / same = {tl:.5f};  link current = {j[0][cx + r, cx, cx]:+.4e}")
    worst_level = max(abs(l/t) for (r, l, t, _j) in rows if r in (10, 16))
    say(f"   level-read redshift / GR at r = 10, 16: {worst_level:.1e} (plan < 1e-6): {R.check('2.1 level-read redshift', worst_level < TH.T2_LEVEL_READ_MAX)}")
    rr = np.array([10, 12, 16, 20, 24])
    jj = np.array([abs(j[0][cx + r, cx, cx]) for r in rr])
    slope = np.polyfit(np.log(rr + 0.5), np.log(jj), 1)[0]
    say(f"   sensed inflow |j| against r (10..24): exponent {slope:+.3f} (registered -2.00 +- 0.05): {R.check('2.1 inflow exponent', abs(slope - TH.T2_INFLOW_EXPONENT[0]) <= TH.T2_INFLOW_EXPONENT[1])}"
        "  -> the level carries nothing and the inflow is the force, not the potential: no local reading gives a 1/r clock rate")
    okt = all(abs(t - 1) <= TH.T2_TALLY_TOL for (_r, _l, t, _j) in rows)
    say(f"   the time-integral has the 1/r form within {TH.T2_TALLY_TOL:.1%} at r = 10, 16, 24: {R.check('2.1 tally 1/r', okt)}")
    C = FL.circulation(j)
    circ = float(np.abs(C).max()/max(np.abs(x).max() for x in j))
    say(f"   sinks only: largest plaquette circulation / largest current = {circ:.1e} (registered <= 1e-12): {R.check('2.5 circulation from sinks', circ <= TH.T2_CIRC_MAX)}")
    R.data['level'] = dict(rows=[dict(r=r, level=l, tally=t, current=jv) for r, l, t, jv in rows], level_read=worst_level, inflow_exponent=slope, circulation=circ)
    ax = np.arange(4, 40)
    CURVES.update(r=ax, level_deficit=FL.T0 - p[cx + ax, cx, cx], tally=tally[cx + ax, cx, cx], current=np.abs(j[0][cx + ax, cx, cx]), c2=c2)


def part_carried():
    N, c2 = 96, TH.T2_C2
    cx = N//2
    say(f"\n== 2.2 packet-carried integral against the cell tally ({N}^3, pulsing sink +-50%, 140 steps, random walk) ==")
    worst = []
    for seed in (1, 2, 3):
        _p, _j, _t, w = FL.run(N, c2, 140, FL.lump(N, (cx, cx, cx)), pulse=0.5, walker_seed=seed)
        worst.append(w)
    say(f"   largest |carried - cell tally| on three walks: {worst[0]:.1e}, {worst[1]:.1e}, {worst[2]:.1e} (registered <= 1e-10): {R.check('2.2 carried = tally', max(worst) <= TH.T2_CARRIED_MAX)}")
    say("   -> cells need no tally: a packet that adds 'T0 - level' each tick and 'link current / c^2' each hop holds the same number (it is an identity of the frictionless rule,")
    say("      valid for a packet that existed before the field changed; a newly made packet must copy U from its parent)")
    R.data['carried'] = worst


def part_radial():
    say("\n== 2.3 redshift from a radial flow run (a = GM/c^2 = 1, dr = 0.05, t = 120), packet-carried ==")
    rc, p, J, D, dr = FL.radial_run()
    i5, i50 = int(np.argmin(abs(rc - 5.0))), int(np.argmin(abs(rc - 50.0)))
    # The registered radii 5 and 50 are cell FACES of this grid.  A packet half-way through a hop has added half of that
    # link's current term, so the carried value on a face is the cell value plus half the hop term.
    f5, f50 = int(round(5.0/dr)), int(round(50.0/dr))      # face indices; cells f-1 (inside) and f (outside)
    U50 = D[f50] - 0.5*J[f50]*dr                           # parked in cell f50 since before the source, then half a hop inward
    U = D[f50]
    for i in range(f50, f5, -1):                           # hop inward face by face: -J dr / c^2 per hop (c = 1)
        U -= J[i]*dr
    U5_cell_ref = D[f5]                                    # a packet parked in that cell all along
    carried_err = abs(U - U5_cell_ref)
    U5 = U - 0.5*J[f5]*dr
    ratio = math.exp(-(U5 - U50))
    say(f"   packet parked at r = 50 since before the source, then hopped in to r = 5: carried U = {U5:.8f} (a/r = 0.2);  U at r = 50: {U50:.8f} (a/r = 0.02);  carried against a packet parked in the last cell: {carried_err:.1e}")
    say(f"   rate ratio exp(-(U5 - U50)) = {ratio:.6f} (plan 0.83527 within 1e-4): {R.check('2.3 redshift', abs(ratio - TH.T2_REDSHIFT[0]) <= TH.T2_REDSHIFT[1])}")
    # first-run reading, kept for the record: nearest cell centres instead of the registered radii
    r5c, r50c = rc[i5], rc[i50]
    ratio_c, target_c = math.exp(-(D[i5] - D[i50])), math.exp(-(1/r5c - 1/r50c))
    say(f"   CORRECTED AFTER FIRST RUN (results/t2_firstrun.txt): the first run read the nearest cell centres, r = {r5c:.3f} and {r50c:.3f}: {ratio_c:.6f} against {target_c:.6f} for those radii,")
    say(f"      which is {abs(ratio_c - TH.T2_REDSHIFT[0]):.1e} from the registered 0.83527 only because of the 0.025 offset in radius; the registered radii are read above")
    lev = max(abs(FL.T0 - p[i5]), abs(FL.T0 - p[i50]))
    say(f"   level-read at the two cells: largest |T0 - level| = {lev:.1e} -> rate ratio 1 - {lev:.0e}: no redshift")
    R.data['radial'] = dict(U5=U5, U50=U50, carried_err=carried_err, ratio=ratio, first_run_cell_centres=dict(r5=r5c, r50=r50c, ratio=ratio_c, target=target_c), level_deficit=lev)


def photon(b, X, a=1.0, carried=True):
    """continuum limit of the hop rules (as checks4/p1c_light_orbits.py), but f is read from the U the packet carries"""
    d0 = np.array([1.0, 0.3, 0.2])
    d0 /= np.linalg.norm(d0)
    e = np.cross(d0, [0, 0, 1.0])
    e /= np.linalg.norm(e)
    e = math.cos(0.7)*e + math.sin(0.7)*np.cross(d0, e)
    x0 = b*e - X*d0

    def rhs(t, y):
        x, P, U = y[:3], y[3:6], y[7]
        r = np.linalg.norm(x)
        gU = -a*x/r**3
        f = math.exp(-U) if carried else 1.0
        Pn = np.linalg.norm(P)
        v = f*f*P/Pn
        return np.concatenate([v, 2*f*f*Pn*gU if carried else np.zeros(3), [f*f], [gU@v]])
    ev = lambda t, y: y[:3]@d0 - X
    ev.terminal, ev.direction = True, 1
    s = solve_ivp(rhs, [0, 5*X], np.concatenate([x0, d0, [0.0], [a/np.linalg.norm(x0)]]), events=ev, rtol=1e-12, atol=1e-12, method='DOP853')
    P = s.y[3:6, -1]
    ang = math.acos(min(1.0, P@d0/np.linalg.norm(P)))
    xe = s.y[:3, -1]
    return ang, s.t[-1] - s.y[6, -1], abs(s.y[7, -1] - a/np.linalg.norm(xe))


def perihelion(a=1.0, rp=3000.0, ecc=0.3):
    """test body, H = f sqrt(m^2 + f^2 P^2), f = exp(-U) with U carried; advance per orbit / (6 pi a / p)"""
    vp = math.sqrt(a*(1 + ecc)/rp)
    x0, P0 = np.array([rp, 0.0]), np.array([0.0, vp/math.sqrt(1 - vp*vp)])

    def rhs(t, y):
        x, P, U = y[:2], y[2:4], y[4]
        r = np.linalg.norm(x)
        gU = -a*x/r**3
        f = math.exp(-U)
        en = math.sqrt(1 + f*f*(P@P))
        v = f**3*P/en
        return np.concatenate([v, f*(en + f*f*(P@P)/en)*gU, [gU@v]])
    ev = lambda t, y: y[:2]@y[2:4]
    ev.direction = 1                                       # r.P goes from - to +: perihelion
    period = 2*math.pi*math.sqrt((rp/(1 - ecc))**3/a)
    s = solve_ivp(rhs, [0, 2.3*period], np.concatenate([x0, P0, [a/rp]]), events=ev, rtol=1e-12, atol=1e-12, method='DOP853', dense_output=True)
    te = [t for t in s.t_events[0] if t > 0.5*period]
    ang = [math.atan2(*s.sol(t)[:2][::-1]) for t in te]
    adv = ang[0] if len(te) == 1 else ang[1] - ang[0]
    tt = np.linspace(0, period, 20001)
    rr = np.linalg.norm(s.sol(tt)[:2], axis=0)
    p_semi = 2*rr.min()*rr.max()/(rr.min() + rr.max())
    return ang[0]/(6*math.pi*a/p_semi), (ang[1] - ang[0])/(6*math.pi*a/p_semi) if len(ang) > 1 else float('nan')


def part_rays():
    say("\n== 2.4 light and orbits with the packet-carried U (continuum limit of the hop rules; U profile = the a/r the flow run gives) ==")
    rows = []
    for b in (150.0, 1e3, 1e4):
        X = 1e6
        ang, dly, dU = photon(b, X)
        rows.append(dict(b=b, bend=ang*b, shapiro=dly/math.log(4*X*X/b/b), carried_error=dU))
        say(f"   b = {b:7.0f} a: deflection x b / a = {ang*b:.4f};  one-way delay / [a ln(4 X^2 / b^2)] = {dly/math.log(4*X*X/b/b):.4f};  |carried U - a/r| at the end {dU:.1e}")
    r1k = rows[1]
    say(f"   at b = 1000 a: bending {r1k['bend']:.4f} (plan 4.00 within 1%): {R.check('2.4 bending', abs(r1k['bend']/TH.T2_BEND[0] - 1) <= TH.T2_BEND[1])};  "
        f"Shapiro {r1k['shapiro']:.4f} (plan 2.00 within 1%): {R.check('2.4 Shapiro', abs(r1k['shapiro']/TH.T2_SHAPIRO[0] - 1) <= TH.T2_SHAPIRO[1])}")
    a0, d0, _ = photon(1e3, 1e6, carried=False)
    say(f"   level-read variant (U read as the level deficit = 0): deflection x b / a = {a0*1e3:.1e}, delay {d0:.1e}: no bending, no delay")
    p1, p2 = perihelion()
    say(f"   perihelion advance / (6 pi a / p), r_p = 3000 a, e = 0.3: first orbit {p1:.4f}, second {p2:.4f} (registered 1.000 +- 0.005, i.e. beta = 1; stored 1.0010): "
        f"{R.check('2.4 perihelion', abs(p1 - TH.T2_PERIHELION[0]) <= TH.T2_PERIHELION[1])}")
    R.data['rays'] = dict(rows=rows, level_read=dict(bend=a0*1e3, delay=d0), perihelion=[p1, p2])


def ring_sources(N, radius=6.0, n=24):
    cx = N//2
    sx, sy = np.zeros((N, N, N)), np.zeros((N, N, N))
    for th in np.linspace(0, 2*math.pi, n, endpoint=False):
        L = FL.lump(N, (cx + radius*math.cos(th), cx + radius*math.sin(th), cx))/n
        sx += -math.sin(th)*L
        sy += math.cos(th)*L
    return sx, sy


def part_frame_dragging():
    N, c2 = 96, TH.T2_C2
    cx = N//2
    say(f"\n== 2.5 frame dragging ({N}^3) ==")
    say("   scalar variant: sinks make no circulation (2.1).  Pushing circulation in by hand on a spinning ring (tangential pushes on links, radius 3):")
    force = []
    for th in np.linspace(0, 2*math.pi, 24, endpoint=False):
        x, y = int(round(cx + 3*math.cos(th))), int(round(cx + 3*math.sin(th)))
        force += [(x, y, cx, 0, -math.sin(th)*0.01), (x, y, cx, 1, math.cos(th)*0.01)]
    X, Y, Z = np.indices((N, N, N))
    rr = np.sqrt((X - cx)**2 + (Y - cx)**2 + (Z - cx)**2)
    out = []
    for st in (50, 100):
        _p, j, _t, _w = FL.run(N, c2, st, np.zeros((N, N, N)), force=force)
        C = FL.circulation(j)
        out.append((float(np.abs(C[rr <= 5]).max()), float(np.abs(C[rr > 6]).max())))
    growth = out[1][0]/out[0][0]
    say(f"      circulation inside r <= 5 after 50 and 100 steps: {out[0][0]:.4e}, {out[1][0]:.4e} (growth x{growth:.4f}; registered 2.00 +- 0.01): "
        f"{R.check('2.5 forced circulation piles up', abs(growth - TH.T2_FORCED_GROWTH[0]) <= TH.T2_FORCED_GROWTH[1])};  outside r > 6: {out[1][1]:.1e} (registered <= 1e-12): "
        f"{R.check('2.5 forced circulation does not travel', out[1][1] <= TH.T2_FORCED_OUTSIDE)}")
    st = IN.STORED
    say(f"      -> a pressure + link-current flow cannot carry a gravitomagnetic field: frame dragging 0 (plan).  Stored consequence, not rerun (checks4/out_p1a.txt, out_p1b.txt): alpha1 = {st['alpha1_scalar']},")
    say(f"         Mercury +{st['mercury_extra_arcsec_century']} arcsec/century against 42.98; Lense-Thirring ratio {st['frame_drag_scalar_ratio']:+.4f} without, {st['frame_drag_vector_ratio']:+.4f} with the momentum-fed tallies")
    say("   ten-species variant: two of the three momentum-fed species round a spinning ring (radius 6, sinks = tangential momentum), 140 steps; curl of the packet-carried pair on the axis")
    sx, sy = ring_sources(N)
    _p, _j, Ax, wx = FL.run(N, c2, 140, sx, walker_seed=5)
    _p, _j, Ay, _w = FL.run(N, c2, 140, sy)
    nz = np.nonzero((np.abs(sx) + np.abs(sy)) > 1e-12)
    pts = np.stack(nz, 1).astype(float)

    def pot(src, q):
        d = np.linalg.norm(pts - np.array(q, float), axis=1)
        far = d > 0                                          # CORRECTED AFTER FIRST RUN: the lumps' Gaussian tails reach the probe cell itself (d = 0, weight < 1e-9 of the total): skip it
        return float((src[nz][far]/(4*math.pi*c2*d[far])).sum())
    rows, ok = [], True
    for z in (8, 12):
        q = (cx, cx, cx + z)
        Bl = (Ay[cx + 1, cx, cx + z] - Ay[cx - 1, cx, cx + z])/2 - (Ax[cx, cx + 1, cx + z] - Ax[cx, cx - 1, cx + z])/2
        Bc = (pot(sy, (cx + 1, cx, cx + z)) - pot(sy, (cx - 1, cx, cx + z)))/2 - (pot(sx, (cx, cx + 1, cx + z)) - pot(sx, (cx, cx - 1, cx + z)))/2
        rows.append(dict(z=z, lattice=Bl, biot_savart=Bc, ratio=Bl/Bc))
        ok &= abs(Bl/Bc - 1) <= TH.T2_GM_FIELD_TOL
        say(f"      z = {z:2d}: curl from the flow run {Bl:+.5e};  Biot-Savart sum over the same sources {Bc:+.5e};  ratio {Bl/Bc:.4f}")
    say("      CORRECTED AFTER FIRST RUN: the reference sum divided by zero where a probe cell lies inside a lump's tail (first run: ratio 0, results/t2_firstrun.txt); tolerance unchanged")
    say(f"      ratio within {TH.T2_GM_FIELD_TOL:.0%} (registered): {R.check('2.5 ten species: gravitomagnetic field', ok)};  packet-carried integral of a momentum-fed species against its cell tally: {wx:.1e} "
        f"(<= 1e-10): {R.check('2.5 ten species: carried = tally', wx <= TH.T2_CARRIED_MAX)}")
    R.data['frame_dragging'] = dict(forced=out, growth=growth, ring=rows, carried_vector=wx)


# ---- far-field polarisation classes, adapted from checks4/p3_analyse.py (same formulas; reads the stored probe file)
def tidal(blk, mode, dt):
    hb = blk.copy()
    if mode == 'S':
        hb[:, 1:] = 0
    ix = [[4, 5, 6], [5, 7, 8], [6, 8, 9]]
    tr = hb[:, 4] + hb[:, 7] + hb[:, 9]
    h00 = 0.5*(hb[:, 0] + tr)
    h0 = [-hb[:, 1], -hb[:, 2], -hb[:, 3]]
    hij = [[hb[:, ix[a][b]] - (0.5*(-hb[:, 0] + tr) if a == b else 0) for b in range(3)] for a in range(3)]
    dd_t = lambda F: (F[2:] - 2*F[1:-1] + F[:-2])/dt**2
    d_t = lambda F: (F[2:] - F[:-2])/(2*dt)

    def d_i(F, a):
        s, s2 = [slice(None), 1, 1, 1], [slice(None), 1, 1, 1]
        s[1 + a], s2[1 + a] = 2, 0
        return (F[tuple(s)] - F[tuple(s2)])/2

    def d_ij(F, a, b):
        if a == b:
            s0 = [slice(None), 1, 1, 1]
            sp, sm = list(s0), list(s0)
            sp[1 + a], sm[1 + a] = 2, 0
            return F[tuple(sp)] - 2*F[tuple(s0)] + F[tuple(sm)]
        out = 0
        for sa in (0, 2):
            for sb in (0, 2):
                s = [slice(None), 1, 1, 1]
                s[1 + a], s[1 + b] = sa, sb
                out = out + (1 if sa == sb else -1)*F[tuple(s)]
        return out/4
    Et = np.zeros((blk.shape[0] - 2, 3, 3))
    for a in range(3):
        for b in range(3):
            Et[:, a, b] = -0.5*(dd_t(hij[a][b][:, 1, 1, 1]) + d_ij(h00, a, b)[1:-1] - d_t(d_i(h0[b], a)) - d_t(d_i(h0[a], b)))
    return Et


def part_tensor():
    path = '../checks4/out3_probes.bin'
    say("\n== 2.6 gravitational-wave polarisations (stored ten-tally lattice run, checks4/out3_probes.bin, read only; analysis recomputed here) ==")
    with open(path, 'rb') as f:
        npb, steps = np.fromfile(f, np.int32, 2)
        pr = np.fromfile(f, np.int32, 36).reshape(12, 3)
        d = np.fromfile(f).reshape(steps, npb, 10, 3, 3, 3)
    dt, t_ramp = 0.5, 40.0
    tm = ((np.arange(steps) + 1 - 4)*dt)[1:-1]
    wgt = dict(plus=2, cross=2, breathing=2, longitudinal=1, vx=2, vy=2)
    worst_s, worst_h, rows = 0.0, 0.0, []
    for k in range(npb):
        r = float(np.linalg.norm(pr[k]))
        if r <= 55:
            continue
        n = pr[k]/r
        a = np.cross(n, [0.3, -0.5, 0.8])
        pp = a/np.linalg.norm(a)
        q = np.cross(n, pp)
        win = (tm > r + t_ramp + 4) & (tm < 131)
        share = {}
        for mode in 'HS':
            Et = tidal(d[:, k], mode, dt)
            c = dict(plus=0.5*(np.einsum('tij,i,j', Et, pp, pp) - np.einsum('tij,i,j', Et, q, q)), cross=np.einsum('tij,i,j', Et, pp, q),
                     breathing=0.5*(np.einsum('tij,i,j', Et, pp, pp) + np.einsum('tij,i,j', Et, q, q)), longitudinal=np.einsum('tij,i,j', Et, n, n),
                     vx=np.einsum('tij,i,j', Et, pp, n), vy=np.einsum('tij,i,j', Et, q, n))
            ms = {kk: wgt[kk]*np.mean(v[win]**2) for kk, v in c.items()}
            share[mode] = (ms['plus'] + ms['cross'])/sum(ms.values())
        worst_s, worst_h = max(worst_s, share['S']), max(worst_h, 1 - share['H'])
        rows.append(dict(probe=pr[k].tolist(), r=r, tensor_share_scalar=share['S'], tensor_share_ten=share['H']))
        say(f"   probe ({pr[k][0]:2d},{pr[k][1]:2d},{pr[k][2]:2d}), r = {r:.1f}: plus + cross share of the tidal field: scalar species alone {share['S']:.2e};  ten species {share['H']:.4f}")
    say(f"   scalar variant: largest tensor share {worst_s:.1e} (plan < 1e-3): {R.check('2.6 scalar tensor share', worst_s < TH.T2_TENSOR_SCALAR_MAX)};  "
        f"ten species: largest non-tensor share {worst_h:.2e} (registered < 3% at r ~ 60; near-field, falls as 1/r^2 in the stored analysis): {R.check('2.6 ten species tensor', worst_h < TH.T2_TENSOR_TEN_NONTT_MAX)}")
    say("   the ten-species reading uses the ten stored tallies; by 2.2 and 2.5 each is the packet-carried integral of one flow species, so the cells need hold only levels and currents")
    R.data['tensor'] = dict(rows=rows, scalar_worst=worst_s, ten_nontt_worst=worst_h)


if __name__ == '__main__':
    part_level_and_tally()
    part_carried()
    part_radial()
    part_rays()
    part_frame_dragging()
    part_tensor()
    np.savez(os.path.join(RES, 't2_curves.npz'), **CURVES)
    R.close()
