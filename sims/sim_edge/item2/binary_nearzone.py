"""Item 2 (Test 1, corrected): a self-gravitating binary as a source for the shape tallies.   G = c = 1.

Near zone (this file, part 1)
  Two rigid Gaussian lumps (mass m, width W, separation d) on a cubic lattice of unit cells.  phi solves the 7-point
  lattice Poisson equation  lap phi = 4 pi rho  (Dirichlet values on the box faces from the Gaussians' continuum
  potential; fast sine transform).  The lumps are moved by the lattice force  F_a = -sum rho_a grad phi  (centred
  differences, leapfrog).  At every step:
      K_ij = sum_a m v_i v_j                       momentum carried by matter (what the shape tallies got before)
      F_ij = sum over the box of t_ij,  t_ij = (1/4 pi)(d_i phi d_j phi - delta_ij |grad phi|^2 / 2)    (plus sign)
      Q_ij = K_ij + sum_a x_(i F_j)  =  (1/2) d2/dt2 sum m x_i x_j          (what a conserved source must give)
  Source of the shape tallies with coefficient b:  S_ij = K_ij + b F_ij   (b = +1 plan V2, 0 matter only, -1 wrong sign).
Far field (part 2): retarded integral for point bodies (checks7/binary_src.py extended): matter terms exact, the
  field-stress integral measured on the lattice is attached half to each body at its retarded time.  Three orbital
  speeds, extrapolated in v^2.
Run: python3 binary_nearzone.py  ->  results/item2.json, results/item2.txt
"""
import json, math, os, sys, time
import numpy as np
from scipy.fft import dstn, idstn
from scipy.special import erf

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(HERE, '..'); sys.path.insert(0, ROOT)
import thresholds as TH

T0 = time.time(); LINES = []


def say(s=''):
    LINES.append(s); print(s, flush=True)


class Box:
    def __init__(self, n, W):
        self.n, self.W = n, W
        self.ax = np.arange(n) - (n - 1)/2.0
        lam = 2*(np.cos(np.pi*np.arange(1, n + 1)/(n + 1)) - 1)
        self.eig = lam[:, None, None] + lam[None, :, None] + lam[None, None, :]
        self.edge = (n + 1)/2.0

    def rho_of(self, xc, m=1.0):
        """Gaussian lump sampled on the cells, normalised to total mass m.  Returns (slices, values) on a local block."""
        h = int(math.ceil(7*self.W)); idx = []
        for c in xc:
            i0 = int(round(c + (self.n - 1)/2.0)); idx.append(slice(max(i0 - h, 0), min(i0 + h + 1, self.n)))
        gx = [np.exp(-(self.ax[s] - c)**2/(2*self.W**2)) for s, c in zip(idx, xc)]
        blk = gx[0][:, None, None]*gx[1][None, :, None]*gx[2][None, None, :]
        return tuple(idx), blk*(m/blk.sum())

    def phi_exact(self, X, Y, Z, centres, m=1.0):
        out = 0.0
        for c in centres:
            r = np.sqrt((X - c[0])**2 + (Y - c[1])**2 + (Z - c[2])**2)
            out = out - m*erf(r/(math.sqrt(2)*self.W))/r
        return out

    def solve(self, centres, m=1.0):
        """Returns phi padded by one boundary layer (n+2)^3 and the per-lump density blocks."""
        n = self.n; rhs = np.zeros((n, n, n)); blocks = []
        for c in centres:
            sl, blk = self.rho_of(c, m); rhs[sl] += 4*np.pi*blk; blocks.append((sl, blk))
        pad = np.zeros((n + 2, n + 2, n + 2)); a = self.ax; e = self.edge
        A, B = np.meshgrid(a, a, indexing='ij')
        for sgn, k in ((-1, 0), (1, n + 1)):
            f = self.phi_exact(sgn*e, A, B, centres, m); pad[k, 1:-1, 1:-1] = f
            f = self.phi_exact(A, sgn*e, B, centres, m); pad[1:-1, k, 1:-1] = f
            f = self.phi_exact(A, B, sgn*e, centres, m); pad[1:-1, 1:-1, k] = f
        rhs[0] -= pad[0, 1:-1, 1:-1]; rhs[-1] -= pad[-1, 1:-1, 1:-1]
        rhs[:, 0] -= pad[1:-1, 0, 1:-1]; rhs[:, -1] -= pad[1:-1, -1, 1:-1]
        rhs[:, :, 0] -= pad[1:-1, 1:-1, 0]; rhs[:, :, -1] -= pad[1:-1, 1:-1, -1]
        pad[1:-1, 1:-1, 1:-1] = idstn(dstn(rhs, type=1, workers=2)/self.eig, type=1, workers=2)
        return pad, blocks

    @staticmethod
    def grad(pad):
        return (0.5*(pad[2:, 1:-1, 1:-1] - pad[:-2, 1:-1, 1:-1]), 0.5*(pad[1:-1, 2:, 1:-1] - pad[1:-1, :-2, 1:-1]),
                0.5*(pad[1:-1, 1:-1, 2:] - pad[1:-1, 1:-1, :-2]))

    def measure(self, centres, m=1.0, inner=None):
        """lattice forces on the lumps and the box integral of t_ij (also over a centred sub-box of half-size inner)."""
        pad, blocks = self.solve(centres, m); g = self.grad(pad)
        forces = np.array([[-(blk*g[i][sl]).sum() for i in range(3)] for sl, blk in blocks])
        g2 = g[0]**2 + g[1]**2 + g[2]**2
        def integ(sl):
            Fm = np.zeros((3, 3)); h = 0.5*g2[sl].sum()
            for i in range(3):
                for j in range(i, 3):
                    Fm[i, j] = Fm[j, i] = (g[i][sl]*g[j][sl]).sum() - (h if i == j else 0.0)
            return Fm/(4*np.pi)
        full = integ((slice(None),)*3)
        sub = None
        if inner is not None:
            c = self.n//2; k = int(inner); s = slice(c - k, c + k + (self.n % 2))
            sub = integ((s, s, s))
        return forces, full, sub


def near_zone(d, W, n, nsteps, label):
    """half an orbit of two unit-mass lumps; returns per-step records"""
    box = Box(n, W); m = 1.0
    X = np.array([[d/2, 0, 0.], [-d/2, 0, 0.]])
    t1 = time.time()
    F, Fij, Fsub = box.measure(X, m, inner=0.6*n/2)
    Fmag = -F[0, 0]                                   # attraction on lump 1 (at +x) points to -x
    selfasym = abs(F[0] + F[1]).max()/Fmag
    v0 = math.sqrt(Fmag*d/(2*m)); om = v0/(d/2); dt = (math.pi/om)/nsteps
    V = np.array([[0, v0, 0.], [0, -v0, 0.]])
    say(f"   {label}: d = {d:g} cells, W = {W:g} (W/d = {W/d:.3f}), box {n}^3; lattice force x d^2/m^2 = {Fmag*d*d:.5f}"
        f" (two Gaussians in the continuum: {d*d*(erf(d/(2*W))/d**2 - math.exp(-d*d/(4*W*W))/(math.sqrt(np.pi)*W*d)):.5f});"
        f" |F1 + F2|/F = {selfasym:.1e}; one field solve {time.time() - t1:.1f} s")
    rec = []
    for s in range(nsteps + 1):
        if s > 0:
            V += 0.5*dt*F/m; X += dt*V
            F, Fij, Fsub = box.measure(X, m, inner=0.6*n/2)
            V += 0.5*dt*F/m
        K = sum(m*np.outer(V[a], V[a]) for a in range(2))
        XF = sum(0.5*(np.outer(X[a], F[a]) + np.outer(F[a], X[a])) for a in range(2))
        I = sum(m*np.outer(X[a], X[a]) for a in range(2))
        sep = X[0] - X[1]
        rec.append(dict(t=s*dt, theta=math.atan2(sep[1], sep[0]), r=float(np.linalg.norm(sep)), K=K, F=Fij, Fsub=Fsub, XF=XF, I=I,
                        Fmag=float(np.linalg.norm(F[0])), cm=float(np.abs(X.sum(0)).max()), zdrift=float(np.abs(X[:, 2]).max())))
    return dict(rec=rec, om=om, v0=v0, d=d, W=W, n=n, Fd2=Fmag*d*d, dt=dt)


def harmonics(theta, Y, nh=3):
    """least-squares Fourier coefficients of Y(theta) in exp(-2 i k theta), k = 0..nh.  Y: [nt, ...].  Returns c[k]."""
    th = np.unwrap(np.asarray(theta)); cols = [np.ones_like(th)]
    for k in range(1, nh + 1):
        cols += [np.cos(2*k*th), np.sin(2*k*th)]
    A = np.stack(cols, 1); Yf = np.asarray(Y).reshape(len(th), -1)
    co = np.linalg.lstsq(A, Yf, rcond=None)[0]
    out = [co[0].reshape(np.shape(Y)[1:])]
    for k in range(1, nh + 1):
        out.append((co[2*k - 1] + 1j*co[2*k]).reshape(np.shape(Y)[1:]))      # Y = Re[c exp(-2ik theta)]
    return out


def tt_amp_z(c):
    """rms TT amplitude seen along z of a complex 3x3 harmonic: plus = (xx - yy)/2, cross = xy."""
    return math.sqrt(abs(0.5*(c[0, 0] - c[1, 1]))**2 + abs(c[0, 1])**2)


def analyse_near(run, label):
    rec = run['rec'][:-1]                                  # half an orbit, end point excluded (same as the start)
    th = [r['theta'] for r in rec]
    hK = harmonics(th, [r['K'] for r in rec]); hF = harmonics(th, [r['F'] for r in rec]); hX = harmonics(th, [r['XF'] for r in rec])
    hFs = harmonics(th, [r['Fsub'] for r in rec])
    Q1 = hK[1] + hX[1]
    out = {}
    for name, b in (('plan V2: + field stress', +1), ('matter only', 0), ('wrong sign', -1)):
        S1 = hK[1] + b*hF[1]
        out[name] = dict(amp_ratio=tt_amp_z(S1)/tt_amp_z(Q1), virial_residual=tt_amp_z(S1 - Q1)/tt_amp_z(Q1))
    out['field_vs_force_moment'] = tt_amp_z(hF[1])/tt_amp_z(hX[1])
    out['field_subbox_vs_box'] = tt_amp_z(hFs[1])/tt_amp_z(hF[1])
    out['kinetic_share'] = tt_amp_z(hK[1])/tt_amp_z(Q1)
    out['lattice_4theta_over_2theta'] = tt_amp_z(hF[2])/tt_amp_z(hF[1])
    last = run['rec'][-1]
    out['closure'] = dict(dr_over_d=last['r']/run['d'] - 1, dtheta=last['theta'] - run['rec'][0]['theta'] - math.pi if last['theta'] > 0 else last['theta'] + math.pi,
                          cm_drift=max(r['cm'] for r in run['rec']), z_drift=max(r['zdrift'] for r in run['rec']),
                          r_min=min(r['r'] for r in run['rec'])/run['d'], r_max=max(r['r'] for r in run['rec'])/run['d'])
    # dimensionless field-stress tensor as a function of orbital angle: Phi_ij = F_ij d / m^2 (harmonics 0..3)
    out['Phi_h'] = [(np.asarray(h)*run['d']) for h in hF]
    out['force_factor'] = run['Fd2']
    return out


# ------------------------------------------------------------------------------------------ far field
def far_field(v, n_dir, b, Phi_h, force_factor, stress='lattice'):
    """Retarded integral for two unit point masses on a circular orbit with speed v each (checks7/binary_src.py,
    extended).  Shape-tally source: matter + b x field stress; the field-stress integral is the lattice-measured
    tensor Phi(theta) m^2/d (stress='lattice') or the point value sum m x_(i a_j) (stress='point'), attached half to
    each body at its retarded time.  Returns shares, amplitude ratio to the quadrupole formula, constraint ratio."""
    m1 = m2 = 1.0; M = 2.0
    d = force_factor*M/(4*v*v)                     # v = omega d / 2 with omega^2 = f M / d^3
    om = 2*v/d; r = 1e7*d/200.0
    def pos(t, s): return s*(d/2)*np.array([np.cos(om*t), np.sin(om*t), 0.0])
    def vel(t, s): return s*(d/2)*om*np.array([-np.sin(om*t), np.cos(om*t), 0.0])
    def Phi(theta):
        out = Phi_h[0].real.copy()
        for k in range(1, len(Phi_h)):
            out = out + (Phi_h[k]*np.exp(-2j*k*theta)).real
        return out
    def hbar(t):
        H = np.zeros((4, 4))
        for s, m in ((1, m1), (-1, m2)):
            tr = t - r
            for _ in range(60): tr = t - r + n_dir@pos(tr, s)
            u = vel(tr, s); g = 1/np.sqrt(1 - u@u); k = 1/(1 - n_dir@u)
            Vv = np.array([1.0, *u]); H += 4*m*g*np.outer(Vv, Vv)*k/r
            if b:
                if stress == 'lattice':
                    H[1:, 1:] += b*4*0.5*Phi(om*tr)*(m1*m2/d)/r
                else:
                    x = pos(tr, s); a = -om*om*x; H[1:, 1:] += b*4*m*0.5*(np.outer(x, a) + np.outer(a, x))/r
        return H
    Pd = 2*np.pi/om; ts = np.linspace(0, Pd, 64, endpoint=False); dtt = Pd/400
    def comb(tt):
        Hb = hbar(tt); tr = -Hb[0, 0] + np.trace(Hb[1:, 1:])
        h00 = Hb[0, 0] + 0.5*tr; h0i = -Hb[0, 1:]; hij = Hb[1:, 1:] - 0.5*np.eye(3)*tr
        return np.outer(n_dir, n_dir)*h00 + hij + np.outer(n_dir, h0i) + np.outer(h0i, n_dir), Hb
    E = []; C = []; Dn = []
    for t in ts:
        (cp, Hp), (c0, H0_), (cm, Hm) = comb(t + dtt), comb(t), comb(t - dtt)
        E.append(-0.5*(cp - 2*c0 + cm)/dtt**2)
        dH = (Hp - Hm)/(2*dtt)
        C.append(dH[0, 1:] - n_dir@dH[1:, 1:]); Dn.append(dH[1:, 1:])
    E = np.array(E); E = E - E.mean(0); C = np.array(C); Dn = np.array(Dn); Dn = Dn - Dn.mean(0)
    a = np.cross(n_dir, [0, 0, 1.0])
    if np.linalg.norm(a) < 1e-9: a = np.array([1.0, 0, 0])
    a /= np.linalg.norm(a); bb = np.cross(n_dir, a)
    plus = 0.5*(np.einsum('i,tij,j', a, E, a) - np.einsum('i,tij,j', bb, E, bb)); cross = np.einsum('i,tij,j', a, E, bb)
    br = 0.5*(np.einsum('i,tij,j', a, E, a) + np.einsum('i,tij,j', bb, E, bb)); lo = np.einsum('i,tij,j', n_dir, E, n_dir)
    va = np.einsum('i,tij,j', n_dir, E, a); vb = np.einsum('i,tij,j', n_dir, E, bb)
    tot = (E**2).sum((1, 2)).mean(); tt = (2*plus**2 + 2*cross**2).mean()
    mu = m1*m2/M; hamp = 4*mu*d*d*om**2/r; ci = n_dir[2]
    form = 0.5*(2*om)**2*hamp*math.sqrt(2)*math.sqrt(((1 + ci*ci)/2)**2 + ci*ci)/math.sqrt(2)
    return dict(tt_share=tt/tot, nontensor=1 - tt/tot, breathing=(2*br**2).mean()/tot, longitudinal=(lo**2).mean()/tot,
                vector=(2*va**2 + 2*vb**2).mean()/tot, amp_ratio=math.sqrt(tt)/form,
                constraint=math.sqrt((C**2).sum(1).mean()/(Dn**2).sum((1, 2)).mean()), d=d)


def extrap(vs, ys):
    """value at v^2 -> 0 of a quadratic in v^2 through the three points"""
    c = np.polyfit(np.asarray(vs)**2, ys, 2); return float(c[-1])


def main():
    out = {}
    d = TH.I2_D_CELLS
    say("== near zone: lattice field, lumps moved by the lattice force, half an orbit ==")
    runs = {'thin lumps': near_zone(d, TH.I2_W_OVER_D*d, 160, 64, 'thin lumps'),
            'fat lumps': near_zone(d, TH.I2_W_FAT_OVER_D*d, 160, 64, 'fat lumps ')}
    say(f"   wall time so far {time.time() - T0:.0f} s")
    near = {k: analyse_near(r, k) for k, r in runs.items()}
    for k, a in near.items():
        Wd = runs[k]['W']/runs[k]['d']; c = a['closure']
        say(f"\n   {k} (W/d = {Wd:.2f}): orbit radius stays within {c['r_min']:.4f} .. {c['r_max']:.4f} d; after half an orbit separation {c['dr_over_d']:+.1e}, angle error {c['dtheta']:+.1e} rad;"
            f" centre-of-mass drift {c['cm_drift']:.1e} cells; lattice (4 theta) part of the field stress / main part {a['lattice_4theta_over_2theta']:.1e}")
        say(f"   2-omega tensor part, ratios to (1/2) d2I/dt2:  matter momentum flux alone {a['kinetic_share']:.4f};"
            f"  box integral of t_ij / force moment sum x_(i F_j) = {a['field_vs_force_moment']:.4f}  (rigid lumps: 1 - 6 W^2/d^2 = {1 - 6*Wd*Wd:.4f});"
            f"  inner 60% of the box / whole box = {a['field_subbox_vs_box']:.4f}")
        for name in ('plan V2: + field stress', 'matter only', 'wrong sign'):
            say(f"      {name:26s}: Int S_ij / (1/2) d2I/dt2 = {a[name]['amp_ratio']:.4f};  conservation residual {a[name]['virial_residual']:.4f}")
    out['near'] = {k: {kk: vv for kk, vv in a.items() if kk != 'Phi_h'} for k, a in near.items()}
    out['near_setup'] = {k: dict(d=r['d'], W=r['W'], n=r['n'], steps=len(r['rec']) - 1, force_factor=r['Fd2'], omega=r['om']) for k, r in runs.items()}

    say("\n== far field: retarded integral, three speeds, extrapolated to v^2 -> 0 ==")
    dirs = {'face-on (0,0,1)': np.array([0, 0, 1.0]), 'edge-on (1,0,0)': np.array([1.0, 0, 0]), 'oblique (1,1,1)': np.array([1.0, 1, 1])/math.sqrt(3)}
    far = {}
    cases = [('plan V2: + field stress, thin lumps', 'thin lumps', +1), ('matter only', 'thin lumps', 0), ('wrong sign', 'thin lumps', -1),
             ('+ field stress, fat rigid lumps', 'fat lumps', +1)]
    say("   case                                    direction         | amplitude / quadrupole formula at v = 0.05, 0.10, 0.20 -> v=0 | non-tensor share at the same v -> v=0 | constraint ratio -> v=0")
    for cname, rk, b in cases:
        far[cname] = {}
        for dn, nd in dirs.items():
            rows = [far_field(v, nd, b, near[rk]['Phi_h'], near[rk]['force_factor']) for v in TH.I2_SPEEDS]
            amp = [r['amp_ratio'] for r in rows]; nt = [r['nontensor'] for r in rows]; cs = [r['constraint'] for r in rows]
            e = dict(amp=amp, amp0=extrap(TH.I2_SPEEDS, amp), nontensor=nt, nontensor0=extrap(TH.I2_SPEEDS, nt), constraint=cs,
                     constraint0=extrap(TH.I2_SPEEDS, cs), breathing=[r['breathing'] for r in rows], longitudinal=[r['longitudinal'] for r in rows],
                     vector=[r['vector'] for r in rows])
            far[cname][dn] = e
            say(f"   {cname:38s}  {dn:16s}  | {amp[0]:.4f} {amp[1]:.4f} {amp[2]:.4f} -> {e['amp0']:.4f}                         | "
                f"{nt[0]:.4f} {nt[1]:.4f} {nt[2]:.4f} -> {e['nontensor0']:+.4f}       | {cs[0]:.4f} {cs[1]:.4f} {cs[2]:.4f} -> {e['constraint0']:+.4f}")
    # control: the same integral with the exact point-mass interaction stress (checks7)
    ctrl = {dn: [far_field(v, nd, +1, None, 1.0, stress='point') for v in TH.I2_SPEEDS] for dn, nd in dirs.items()}
    say("   control, exact point-mass interaction stress (checks7): amplitude ratio "
        + "; ".join(f"{dn}: " + " ".join(f"{r['amp_ratio']:.4f}" for r in rows) + f" -> {extrap(TH.I2_SPEEDS, [r['amp_ratio'] for r in rows]):.4f}" for dn, rows in ctrl.items()))
    out['far'] = far
    out['far_control_point_stress'] = {dn: dict(amp=[r['amp_ratio'] for r in rows], nontensor=[r['nontensor'] for r in rows]) for dn, rows in ctrl.items()}

    # ------------------------------------------------------------------ verdicts
    say("\n== verdicts against thresholds.py ==")
    V2 = far['plan V2: + field stress, thin lumps']; nz = near['thin lumps']['plan V2: + field stress']
    worst_amp = max(abs(e['amp0'] - 1) for e in V2.values()); worst_nt = max(abs(e['nontensor0']) for e in V2.values())
    worst_c = max(abs(e['constraint0']) for e in V2.values())
    ver = {'far-field amplitude within 3% (v^2 -> 0), all directions': (worst_amp, TH.I2_AMP_TOL, worst_amp <= TH.I2_AMP_TOL),
           'non-tensor share under 3% (v^2 -> 0), all directions': (worst_nt, TH.I2_NONTENSOR_MAX, worst_nt <= TH.I2_NONTENSOR_MAX),
           'near-zone conservation residual': (nz['virial_residual'], TH.I2_VIRIAL_MAX, nz['virial_residual'] <= TH.I2_VIRIAL_MAX),
           'far-field constraint ratio (v^2 -> 0)': (worst_c, TH.I2_CONSTRAINT_MAX, worst_c <= TH.I2_CONSTRAINT_MAX)}
    for k, (val, thr, ok) in ver.items():
        say(f"   PASS criterion, plan V2 rule: {k:58s}: {val:.4f} (limit {thr}) -> {'PASS' if ok else 'FAIL'}")
    mo = far['matter only']; a_mo = mo['face-on (0,0,1)']['amp0']; nt_mo = mo['edge-on (1,0,0)']['nontensor0']
    ok1 = abs(a_mo - TH.I2_ABL_MATTER_ONLY[0]) <= TH.I2_ABL_MATTER_ONLY[1] and nt_mo > 0.5
    ws = max(e['amp0'] for e in far['wrong sign'].values()); ok2 = ws < TH.I2_ABL_WRONG_SIGN
    fat = far['+ field stress, fat rigid lumps']['face-on (0,0,1)']['amp0']; ok3 = abs(fat - TH.I2_ABL_RIGID_FAT[0]) <= TH.I2_ABL_RIGID_FAT[1]
    say(f"   ablation, matter only : amplitude {a_mo:.4f} (pre-registered {TH.I2_ABL_MATTER_ONLY[0]} +- {TH.I2_ABL_MATTER_ONLY[1]}), edge-on non-tensor share {nt_mo:.3f} (> 0.5) -> {'as predicted' if ok1 else 'NOT as predicted'}")
    say(f"   ablation, wrong sign  : largest amplitude {ws:.4f} (pre-registered < {TH.I2_ABL_WRONG_SIGN}) -> {'as predicted' if ok2 else 'NOT as predicted'}")
    say(f"   ablation, fat rigid lumps (W/d = {TH.I2_W_FAT_OVER_D}): amplitude {fat:.4f} (pre-registered {TH.I2_ABL_RIGID_FAT[0]:.4f} +- {TH.I2_ABL_RIGID_FAT[1]}) -> {'as predicted' if ok3 else 'NOT as predicted'}")
    out['verdicts'] = {k: dict(value=v[0], limit=v[1], ok=bool(v[2])) for k, v in ver.items()}
    out['ablations'] = dict(matter_only=dict(amp=a_mo, nontensor_edge=nt_mo, ok=bool(ok1)), wrong_sign=dict(amp=ws, ok=bool(ok2)), fat=dict(amp=fat, ok=bool(ok3)))
    out['runtime_s'] = time.time() - T0
    say(f"\nruntime {out['runtime_s']:.0f} s")
    # per-step record for the plot
    np.savez(os.path.join(ROOT, 'results', 'item2_nearzone.npz'),
             **{f"{k.split()[0]}_{q}": np.array([r[q] for r in run['rec']]) for k, run in runs.items() for q in ('t', 'theta', 'K', 'F', 'XF', 'r')})
    json.dump(out, open(os.path.join(ROOT, 'results', 'item2.json'), 'w'), indent=1, default=lambda o: float(o) if np.isscalar(o) else np.asarray(o).tolist())
    open(os.path.join(ROOT, 'results', 'item2.txt'), 'w').write('\n'.join(LINES) + '\n')
    open(os.path.join(ROOT, 'results', 'timing.txt'), 'a').write(f"item2 binary_nearzone.py {out['runtime_s']:.0f} s\n")


if __name__ == '__main__':
    main()
