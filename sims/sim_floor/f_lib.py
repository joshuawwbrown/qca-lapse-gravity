"""Plan F: frequency-domain scattering at ONE mesh seam (one column start) of the th = 0 walk of sim_splice/splice.c.

Geometry: rows y <= -1 are a ring of N columns (parents), rows y >= 0 a ring of N + 1 columns (children); between row -1 and row 0
the seam matrix S acts at each of the two y substeps of a tick: plain hops outside the splice block (parent j -> child j left of the
block, child j + 1 right of it), the rule matrix J on the block (L parents, L + 1 children).

Regular mesh, basis a = p1 - i p2 (up-mover), b = p1 + i p2 (down-mover), row momentum k, c = cos 2k, s = sin 2k, per tick:
    alpha = c a - s b, beta = s a + c b   (the two x substeps),   then alpha moves up 2 rows, beta moves down 2 rows.
Stationary state psi(t + 1) = exp(-i w) psi(t).  Bloch factor z per 2 rows: c (z + 1/z) = 2 cos w.
Half-space responses (outgoing or decaying solutions only), exact:
    above the seam:  beta_y  = +Gamma(k) a(y)        Gamma(k) = s / (1 - exp(i w) z c),   z = the root going up / decaying upwards
    below the seam:  alpha_y = -Gamma(k) b_sc(y)     (scattered part)
Seam unknowns: X1 = (alpha_-1, beta_0) (inputs of substep 1), X2 = (alpha_-2, beta_1) (substep 2);  O1 = S X1, O2 = S X2 and
    a(1) = e^{iw} O1_u, a(0) = e^{iw} O2_u, b(-2) = e^{iw} O1_d, b(-1) = e^{iw} O2_d,   so   X1 = X1_inc + G O2,  X2 = X2_inc + G O1
with G = e^{iw} (-Gamma on the parents' ring applied to O_d ; +Gamma on the children's ring applied to O_u).  X1 +- X2 decouple:
    (1 -+ G S) X_pm = X_pm_inc.
Solved by GMRES with FFTs; preconditioner = the same problem with the block and the one-column shift ignored (diagonal in k).
"""
import math

import numpy as np
import scipy.fft as sf
import scipy.sparse.linalg as spl

import f_rules as R

PI = math.pi


def half_space(k, w):
    """Gamma(k), z(k) (root going up or decaying upwards), mask of propagating channels"""
    c, s = np.cos(2*k), np.sin(2*k)
    with np.errstate(divide='ignore', invalid='ignore'):
        t = np.cos(w)/c
        prop = np.abs(t) < 1
        root = np.sqrt(np.abs(t*t - 1))
        z = np.where(prop, t + 1j*np.sign(c)*root, 1.0/(t + np.sign(t)*root))
    z = np.where(np.isfinite(z), z, 0.0)
    gam = s/(1 - np.exp(1j*w)*z*c)
    return gam, z, prop


class Seam:
    def __init__(self, rule, N, w, workers=1):
        self.rule, self.N, self.w, self.workers = rule, N, w, workers
        self.J, self.L = R.rule_block(rule)
        L = self.L
        self.p0 = N//2 - L//2                                   # block: parents p0 .. p0+L-1, children p0 .. p0+L
        self.ins = self.p0 + L//2                               # the child without a parent in the plain-hop reference
        self.g = np.exp(1j*w)
        self.k_lo = 2*PI*np.fft.fftfreq(N)
        self.k_up = 2*PI*np.fft.fftfreq(N + 1)
        self.gam_lo, self.z_lo, self.prop_lo = half_space(self.k_lo, w)
        self.gam_up, self.z_up, self.prop_up = half_space(self.k_up, w)
        self.C = 1 + self.g**2*self.gam_up**2                    # preconditioner symbol (children's ring)
        self.n = 2*N + 1

    # ---- operators
    def fft(self, x):
        return sf.fft(x, workers=self.workers)

    def ifft(self, x):
        return sf.ifft(x, workers=self.workers)

    def S(self, X):
        N, L, p0 = self.N, self.L, self.p0
        al, be = X[:N], X[N:]
        O = np.empty(2*N + 1, complex)
        Ou, Od = O[:N + 1], O[N + 1:]
        Ou[:p0], Ou[p0 + L + 1:] = al[:p0], al[p0 + L:]
        Od[:p0], Od[p0 + L:] = be[:p0], be[p0 + L + 1:]
        blk = self.J @ np.concatenate([al[p0:p0 + L], be[p0:p0 + L + 1]])
        Ou[p0:p0 + L + 1], Od[p0:p0 + L] = blk[:L + 1], blk[L + 1:]
        return O

    def G(self, O):
        N = self.N
        X = np.empty(2*N + 1, complex)
        X[:N] = self.ifft(-self.g*self.gam_lo*self.fft(O[N + 1:]))
        X[N:] = self.ifft(self.g*self.gam_up*self.fft(O[:N + 1]))
        return X

    def A(self, X, sgn):
        return X - sgn*self.G(self.S(X))

    def precond(self, r, sgn):
        N, ins = self.N, self.ins
        ra, rb = r[:N], r[N:]
        Era = np.concatenate([ra[:ins], [0.0], ra[ins:]])
        be = self.ifft(self.fft(rb + sgn*self.ifft(self.g*self.gam_up*self.fft(Era)))/self.C)
        Etb = np.concatenate([be[:ins], be[ins + 1:]])
        al = ra + sgn*self.ifft(-self.g*self.gam_lo*self.fft(Etb))
        return np.concatenate([al, be])

    # ---- incident wave: channel m_in of the parents' ring, going up, G valley (same phase convention on both row classes)
    def incident(self, m_in):
        N = self.N
        k = 2*PI*m_in/N
        gam, z, prop = half_space(np.array([k]), self.w)
        assert prop[0], 'incident channel is not propagating'
        gam, z = gam[0], z[0]
        c, s = math.cos(2*k), math.sin(2*k)
        rho = self.g*z*s/(1 - self.g*z*c)                        # b / a of the incident Bloch wave
        zeta = np.exp(0.5j*np.angle(z))                          # phase per row
        ph = np.exp(1j*k*np.arange(N))
        amp = c - s*rho + gam*rho                                # alpha_inc - Gamma_lo b_inc, per unit a
        vx, vy = s*z.real, c*z.imag
        return dict(k=k, gam=gam, z=z, rho=rho, zeta=zeta, ph=ph, amp=amp, cosphi=vy/math.hypot(vx, vy), v=(vx/math.hypot(vx, vy), vy/math.hypot(vx, vy)),
                    flux=2*N*(1 - abs(gam)**2))

    def solve(self, m_in=0, rtol=1e-12, restart=24, maxiter=20, dense=False):
        N = self.N
        inc = self.incident(m_in)
        X0 = [np.concatenate([inc['amp']*inc['zeta']**(-r)*inc['ph'], np.zeros(N + 1)]) for r in (1, 2)]
        sols, iters, resid = [], [], []
        for sgn in (+1, -1):
            b = X0[0] + sgn*X0[1]
            if dense:
                Amat = np.empty((self.n, self.n), complex)
                e = np.zeros(self.n, complex)
                for i in range(self.n):
                    e[i] = 1
                    Amat[:, i] = self.A(e, sgn)
                    e[i] = 0
                x = np.linalg.solve(Amat, b)
                it = 0
            else:
                cnt = [0]
                Aop = spl.LinearOperator((self.n, self.n), matvec=lambda v, sgn=sgn: self.A(v, sgn), dtype=complex)
                Mop = spl.LinearOperator((self.n, self.n), matvec=lambda v, sgn=sgn: self.precond(v, sgn), dtype=complex)
                x, info = spl.gmres(Aop, b, M=Mop, rtol=rtol, atol=0.0, restart=restart, maxiter=maxiter, x0=self.precond(b, sgn),
                                    callback=lambda _r: cnt.__setitem__(0, cnt[0] + 1), callback_type='pr_norm')
                it = cnt[0]
            resid.append(float(np.linalg.norm(self.A(x, sgn) - b)/np.linalg.norm(b)))
            sols.append(x)
            iters.append(it)
        X1, X2 = 0.5*(sols[0] + sols[1]), 0.5*(sols[0] - sols[1])
        return self.read(inc, m_in, self.S(X1), self.S(X2), iters, resid)

    # ---- readings
    def read(self, inc, m_in, O1, O2, iters, resid):
        N, g = self.N, self.g
        box = lambda k: np.where(np.abs((k + PI) % (2*PI) - PI) < PI/4, 0, np.where(np.abs((k + PI) % (2*PI) - PI) > 3*PI/4, 2, 1))   # 0 G, 1 H, 2 X
        # above: a(0) = g O2_u, a(1) = g O1_u
        a0, a1 = g*self.fft(O2[:N + 1])/math.sqrt(N + 1), g*self.fft(O1[:N + 1])/math.sqrt(N + 1)
        w_up = np.where(self.prop_up, 1 - np.abs(self.gam_up)**2, 0.0)
        zeta = np.exp(0.5j*np.angle(self.z_up))
        up_same, up_opp = 2*np.abs(0.5*(a0 + a1/zeta))**2*w_up, 2*np.abs(0.5*(a0 - a1/zeta))**2*w_up
        # below: scattered b(-1) = g O2_d - b_inc(-1), b(-2) = g O1_d - b_inc(-2)
        binc = lambda r: inc['rho']*inc['zeta']**(-r)*inc['ph']
        b1, b2 = self.fft(g*O2[N + 1:] - binc(1))/math.sqrt(N), self.fft(g*O1[N + 1:] - binc(2))/math.sqrt(N)
        w_lo = np.where(self.prop_lo, 1 - np.abs(self.gam_lo)**2, 0.0)
        zl = np.exp(-0.5j*np.angle(self.z_lo))                   # b(-1) / b(-2) for the G-like combination
        lo_same, lo_opp = 2*np.abs(0.5*(b2 + b1/zl))**2*w_lo, 2*np.abs(0.5*(b2 - b1/zl))**2*w_lo
        F = inc['flux']
        bal = (up_same.sum() + up_opp.sum() + lo_same.sum() + lo_opp.sum())/F - 1
        unit = N*inc['cosphi']/F                                 # channel flux -> cells per start
        # directions of the propagating channels (group velocity)
        def vhat(k, z, sign):
            vx, vy = np.sin(2*k)*z.real, sign*np.cos(2*k)*z.imag
            nrm = np.hypot(vx, vy)
            nrm[nrm == 0] = 1
            return vx/nrm, vy/nrm
        ux, uy = vhat(self.k_up, self.z_up, +1)
        lx, ly = vhat(self.k_lo, self.z_lo, -1)
        cos_up, cos_lo = ux*inc['v'][0] + uy*inc['v'][1], lx*inc['v'][0] + ly*inc['v'][1]
        bu, bl = box(self.k_up), box(self.k_lo)
        mi = m_in % (N + 1)
        spec = up_same[mi]
        up_same_ns = up_same.copy()
        up_same_ns[mi] = 0.0
        res = dict(rule=self.rule, N=N, w=self.w, q=self.w/2, m_in=m_in, L=self.L, cosphi=float(inc['cosphi']), sinphi=float(inc['v'][0]),
                   iters=iters, resid=resid, balance=float(bal),
                   T0=float(spec/F), R0=float(lo_same[m_in % N]/F),
                   P_spec=float((up_same[mi] + up_opp[mi] + lo_same[m_in % N] + lo_opp[m_in % N])/F),      # everything left in row channel m_in
                   P_inter=float(((up_same + up_opp)[bu != 0].sum() + (lo_same + lo_opp)[bl != 0].sum())/F),
                   sigma_G=float((up_same_ns[bu == 0].sum() + lo_same[bl == 0].sum())*unit),
                   sigma_G_up=float(up_same_ns[bu == 0].sum()*unit), sigma_G_down=float(lo_same[bl == 0].sum()*unit),
                   sigma_G_tr=float(((up_same_ns*(1 - cos_up))[bu == 0].sum() + (lo_same*(1 - cos_lo))[bl == 0].sum())*unit),
                   sigma_Y=float((up_opp[bu == 0].sum() + lo_opp[bl == 0].sum())*unit),
                   sigma_H=float(((up_same + up_opp)[bu == 1].sum() + (lo_same + lo_opp)[bl == 1].sum())*unit),
                   sigma_H_up=float((up_same + up_opp)[bu == 1].sum()*unit),
                   sigma_X=float(((up_same + up_opp)[bu == 2].sum() + (lo_same + lo_opp)[bl == 2].sum())*unit),
                   sigma_X_up=float((up_same + up_opp)[bu == 2].sum()*unit),
                   sigma_Xonly=float((up_same[bu == 2].sum() + lo_same[bl == 2].sum())*unit),
                   n_open_G=int(((bu == 0) & self.prop_up).sum()), n_open_H=int(((bu == 1) & self.prop_up).sum() + ((bl == 1) & self.prop_lo).sum()),
                   n_open_X=int(((bu == 2) & self.prop_up).sum() + ((bl == 2) & self.prop_lo).sum()))
        res['sigma_inter'] = res['sigma_H'] + res['sigma_X']
        # channel list of the G box (for the angular distribution): m, cos(theta from the columns), fraction of the incident flux, up / down
        sel = np.nonzero((bu == 0) & self.prop_up)[0]
        res['chan_up'] = [(int(m if m <= N//2 else m - (N + 1)), float(uy[m]), float(up_same[m]/F)) for m in sel]
        sel = np.nonzero((bl == 0) & self.prop_lo)[0]
        res['chan_lo'] = [(int(m if m <= N//2 else m - N), float(-ly[m]), float(lo_same[m]/F)) for m in sel]
        return res


def _lpf(n):
    """largest prime factor"""
    p, f = 1, 2
    while f*f <= n:
        while n % f == 0:
            p, n = f, n//f
        f += 1
    return max(p, n) if n > 1 else p


def ring(M, q_target, smooth=True):
    """N = a multiple of 4 near 2 pi M / q_target; q = 2 pi M / N exactly.  smooth: among the multiples of 4 within 0.3 % of the
    target, the one for which N and N + 1 have the smallest largest prime factor (fast FFTs); small rings: the nearest."""
    N0 = 4*int(round(2*PI*M/q_target/4))
    if smooth and N0 > 4000:
        span = max(1, int(0.003*N0/4))
        N0 = min((N0 + 4*d for d in range(-span, span + 1)), key=lambda n: (max(_lpf(n), _lpf(n + 1)), abs(n - N0)))
    return N0, 2*PI*M/N0
