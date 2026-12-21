"""Plan G: frequency-domain scattering at ONE mesh seam for the walk with coin angle th (massive in the G, X, Y, M valleys).

Tick = Sy C Sy C Sx C Sx C (rightmost first; splice.c), C = diag(e^-ith, e^ith) on (p1, p2).  Basis a = p1 - i p2 (moves up),
b = p1 + i p2 (moves down); there C = [[cos th, -i sin th], [-i sin th, cos th]].  Per row momentum k:
    (alpha, beta)_y = W(k) (a, b)_y,  W = C Sx C Sx C          inputs of y substep 1
    a'_y = alpha_{y-1}, b'_y = beta_{y+1};   (alpha', beta') = C (a', b');   a''_y = alpha'_{y-1}, b''_y = beta'_{y+1} = e^{-iw} (a, b)_y.
Bloch waves psi_y = zeta^y phi, z = zeta^2:  cos th (W11/z + conj(W11) z) + 2 sin th Im W12 = 2 cos w   (two roots, up / down or decaying).
With omega = W phi, omega' = (cos th omega_a/zeta - i sin th zeta omega_b, -i sin th omega_a/zeta + cos th zeta omega_b):
    above the seam (up root):   beta_0 = G1 a''_0,  beta'_0 = G2 a'_0;    G1 = zeta omega_b/omega'_a,  G2 = zeta omega'_b/omega_a
    below (down root, scattered part):  alpha_-1 = L1 b''_-1,  alpha'_-1 = L2 b'_-1;   L1 = omega_a/(zeta omega'_b),  L2 = omega'_a/(zeta omega_b)
Seam: O1 = S X1, O2 = S X2 with X1 = (alpha_-1, beta_0), X2 = (alpha'_-1, beta'_0), O = (a_0 above, b_-1 below) of that substep:
    X1 = X1_inc + G_1 O2,   X2 = X2_inc + G_2 O1     ->     (1 - G_1 S G_2 S) X1 = X1_inc + G_1 S X2_inc      (GMRES + FFT).
th = 0 reduces to sim_floor/f_lib.py (regression in g_validate.py)."""
import math
import sys, os

import numpy as np
import scipy.fft as sf
import scipy.sparse.linalg as spl

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'sim_floor'))
import f_rules as R                      # read-only import of the rule matrices (sim_floor is not modified)
from f_lib import ring                   # same ring choice

PI = math.pi


def Wmat(k, th):
    e, ec = np.exp(-1j*th), np.exp(1j*th)
    ck, sk = np.cos(k), np.sin(k)
    m11, m12, m21, m22 = ck*e, -1j*sk*ec, -1j*sk*e, ck*ec
    x11, x12, x21, x22 = m11*m11 + m12*m21, m11*m12 + m12*m22, m21*m11 + m22*m21, m21*m12 + m22*m22
    w11, w12, w21, w22 = e*x11, e*x12, ec*x21, ec*x22
    r11, r12, r21, r22 = w11 - 1j*w21, w12 - 1j*w22, w11 + 1j*w21, w12 + 1j*w22
    return 0.5*(r11 + 1j*r12), 0.5*(r11 - 1j*r12), 0.5*(r21 + 1j*r22), 0.5*(r21 - 1j*r22)


def Fdisp(k, kap, th):
    """cos w of the Bloch wave (k, kap per row)"""
    W11, W12, _, _ = Wmat(np.asarray(k, float), th)
    return math.cos(th)*(np.conj(W11)*np.exp(2j*kap)).real + math.sin(th)*W12.imag


def w_of_q(q, th):
    return float(np.arccos(Fdisp(0.0, q, th)))


def modes(k, w, th):
    """per k: both roots (index 0 up / decaying upwards, 1 down / decaying downwards) with their response factors"""
    k = np.asarray(k, float)
    k = np.where(np.abs(Wmat(k, th)[0]) < 1e-9, k + 1e-7, k)        # a channel exactly at W11 = 0 (z = 0): nudged
    W11, W12, W21, W22 = Wmat(k, th)
    c, s = math.cos(th), math.sin(th)
    aW = np.abs(W11)
    mu = np.angle(W11)
    B = 2*math.cos(w) - 2*s*W12.imag
    with np.errstate(divide='ignore', invalid='ignore'):
        t = B/(2*c*aW)
        prop = np.abs(t) < 1
        root = np.sqrt(np.abs(t*t - 1))
        u_up = np.where(prop, t + 1j*root, t - np.sign(t)*root)
        u_dn = np.where(prop, t - 1j*root, t + np.sign(t)*root)
    lam = np.exp(-1j*w)
    h = 1e-6
    dF = (Fdisp(k + h, 0.0, th) - Fdisp(k - h, 0.0, th))/(2*h)      # placeholder shape; replaced per root below
    out = []
    for u in (u_up, u_dn):
        z = np.exp(1j*mu)*u
        zeta = np.where(prop, np.exp(0.5j*np.angle(z)), np.sqrt(z.astype(complex)))
        U11, U12 = c/z*W11 - 1j*s*W21, c/z*W12 - 1j*s*W22
        U21, U22 = -1j*s*W11 + c*z*W21, -1j*s*W12 + c*z*W22
        p1a, p1b = U12, lam - U11
        p2a, p2b = lam - U22, U21
        first = np.abs(p1a)**2 + np.abs(p1b)**2 >= np.abs(p2a)**2 + np.abs(p2b)**2
        pa, pb = np.where(first, p1a, p2a), np.where(first, p1b, p2b)
        nr = np.sqrt(np.abs(pa)**2 + np.abs(pb)**2)
        pa, pb = pa/nr, pb/nr
        oa, ob = W11*pa + W12*pb, W21*pa + W22*pb
        opa, opb = c*oa/zeta - 1j*s*zeta*ob, -1j*s*oa/zeta + c*zeta*ob
        # group velocity direction (propagating): v = -grad F / sin w, F = cos w
        kap = np.angle(z)/2
        vx = -(Fdisp(k + h, kap, th) - Fdisp(k - h, kap, th))/(2*h)
        vy = 2*c*aW*u.imag
        out.append(dict(z=z, zeta=zeta, oa=oa, ob=ob, opa=opa, opb=opb, vx=vx, vy=vy))
    up, dn = out
    with np.errstate(divide='ignore', invalid='ignore'):
        G1, G2 = up['zeta']*up['ob']/up['opa'], up['zeta']*up['opb']/up['oa']
        L1, L2 = dn['oa']/(dn['zeta']*dn['opb']), dn['opa']/(dn['zeta']*dn['ob'])
    f_up = np.where(prop, np.abs(up['oa'])**2 - np.abs(up['opb'])**2, 0.0)
    f_up2 = np.where(prop, np.abs(up['opa'])**2 - np.abs(up['ob'])**2, 0.0)
    f_dn = np.where(prop, np.abs(dn['ob'])**2 - np.abs(dn['opa'])**2, 0.0)
    return dict(G1=G1, G2=G2, L1=L1, L2=L2, prop=prop, up=up, dn=dn, f_up=f_up, f_up2=f_up2, f_dn=f_dn)


class Seam:
    def __init__(self, rule, N, th, q=None, w=None, workers=1):
        self.rule, self.N, self.th, self.workers = rule, N, th, workers
        self.w = w_of_q(q, th) if w is None else w
        self.q = q
        self.J, self.L = R.rule_block(rule)
        L = self.L
        self.p0 = N//2 - L//2
        self.k_lo = 2*PI*np.fft.fftfreq(N)
        self.k_up = 2*PI*np.fft.fftfreq(N + 1)
        self.lo = modes(self.k_lo, self.w, th)
        self.up = modes(self.k_up, self.w, th)
        for d in (self.lo, self.up):
            for key in ('G1', 'G2', 'L1', 'L2'):
                assert np.isfinite(d[key]).all(), key
        self.Pa = 1.0/(1 - self.lo['L1']*self.lo['G2'])
        self.Pb = 1.0/(1 - self.up['G1']*self.up['L2'])
        self.n = 2*N + 1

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

    def G(self, O, i):
        N = self.N
        X = np.empty(2*N + 1, complex)
        X[:N] = self.ifft(self.lo['L%d' % i]*self.fft(O[N + 1:]))
        X[N:] = self.ifft(self.up['G%d' % i]*self.fft(O[:N + 1]))
        return X

    def A(self, X):
        return X - self.G(self.S(self.G(self.S(X), 2)), 1)

    def precond(self, r):
        N = self.N
        return np.concatenate([self.ifft(self.Pa*self.fft(r[:N])), self.ifft(self.Pb*self.fft(r[N:]))])

    def incident(self, m_in):
        N = self.N
        i = m_in % N
        lo = self.lo
        assert lo['prop'][i], 'incident channel is not propagating'
        up = {k: v[i] for k, v in lo['up'].items()}
        ph = np.exp(1j*self.k_lo[i]*np.arange(N))
        f_in = float(lo['f_up'][i])
        vx, vy = float(up['vx']), float(up['vy'])
        nrm = math.hypot(vx, vy)
        return dict(ph=ph, up=up, x1=up['oa']/up['zeta'] - lo['L1'][i]*up['opb'], x2=up['opa']/up['zeta'] - lo['L2'][i]*up['ob'],
                    flux=2*N*f_in, v=(vx/nrm, vy/nrm), cosphi=vy/nrm, speed=nrm/math.sin(self.w)/2, kap=float(np.angle(up['z'])/2))

    def solve(self, m_in=0, rtol=1e-12, restart=30, maxiter=20, dense=False):
        N = self.N
        inc = self.incident(m_in)
        X1i = np.concatenate([inc['x1']*inc['ph'], np.zeros(N + 1)])
        X2i = np.concatenate([inc['x2']*inc['ph'], np.zeros(N + 1)])
        b = X1i + self.G(self.S(X2i), 1)
        if dense:
            Amat = np.empty((self.n, self.n), complex)
            e = np.zeros(self.n, complex)
            for i in range(self.n):
                e[i] = 1
                Amat[:, i] = self.A(e)
                e[i] = 0
            x = np.linalg.solve(Amat, b)
            it = 0
        else:
            cnt = [0]
            Aop = spl.LinearOperator((self.n, self.n), matvec=self.A, dtype=complex)
            Mop = spl.LinearOperator((self.n, self.n), matvec=self.precond, dtype=complex)
            x, info = spl.gmres(Aop, b, M=Mop, rtol=rtol, atol=0.0, restart=restart, maxiter=maxiter, x0=self.precond(b),
                                callback=lambda _r: cnt.__setitem__(0, cnt[0] + 1), callback_type='pr_norm')
            it = cnt[0]
        resid = float(np.linalg.norm(self.A(x) - b)/np.linalg.norm(b))
        O1 = self.S(x)
        X2 = X2i + self.G(O1, 2)
        O2 = self.S(X2)
        return self.read(inc, m_in, O1, O2, it, resid)

    def read(self, inc, m_in, O1, O2, it, resid):
        N = self.N
        kbox = lambda k: np.where(np.abs((k + PI) % (2*PI) - PI) < PI/4, 0, np.where(np.abs((k + PI) % (2*PI) - PI) > 3*PI/4, 2, 1))
        up, lo = self.up, self.lo
        with np.errstate(divide='ignore', invalid='ignore'):
            o1, o2 = self.fft(O1[:N + 1])/math.sqrt(N + 1), self.fft(O2[:N + 1])/math.sqrt(N + 1)
            m = up['up']
            Ap, Am = 0.5*(o2/m['opa'] + o1/m['oa']), 0.5*(o2/m['opa'] - o1/m['oa'])
            up_same = np.where(up['prop'], 2*up['f_up']*np.abs(Ap)**2, 0.0)
            up_opp = np.where(up['prop'], 2*up['f_up']*np.abs(Am)**2, 0.0)
            iu = inc['up']
            s1 = self.fft(O1[N + 1:] - iu['ob']*inc['ph'])/math.sqrt(N)
            s2 = self.fft(O2[N + 1:] - iu['opb']*inc['ph'])/math.sqrt(N)
            d = lo['dn']
            Bp, Bm = 0.5*(s1/d['ob'] + s2/d['opb']), 0.5*(s1/d['ob'] - s2/d['opb'])
            lo_same = np.where(lo['prop'], 2*lo['f_dn']*np.abs(Bp)**2, 0.0)
            lo_opp = np.where(lo['prop'], 2*lo['f_dn']*np.abs(Bm)**2, 0.0)
        F = inc['flux']
        bal = (up_same.sum() + up_opp.sum() + lo_same.sum() + lo_opp.sum())/F - 1
        unit = N*inc['cosphi']/F

        def vhat(mm):
            nrm = np.hypot(mm['vx'], mm['vy'])
            nrm[nrm == 0] = 1
            return mm['vx']/nrm, mm['vy']/nrm
        ux, uy = vhat(up['up'])
        lx, ly = vhat(lo['dn'])
        cos_up, cos_lo = ux*inc['v'][0] + uy*inc['v'][1], lx*inc['v'][0] + ly*inc['v'][1]
        bu, bl = kbox(self.k_up), kbox(self.k_lo)
        mi = m_in % (N + 1)
        up_ns = up_same.copy()
        up_ns[mi] = 0.0
        c2 = math.cos(th := self.th)
        res = dict(rule=self.rule, N=N, w=self.w, th=th, q=self.q, kap_in=inc['kap'], v=inc['speed'], m_in=m_in, L=self.L,
                   cosphi=float(inc['cosphi']), iters=it, resid=resid, balance=float(bal),
                   flux_weight_mismatch=float(np.abs(up['f_up'] - up['f_up2']).max()),
                   T0=float(up_same[mi]/F), R0=float(lo_same[m_in % N]/F),
                   P_spec=float((up_same[mi] + up_opp[mi] + lo_same[m_in % N] + lo_opp[m_in % N])/F),
                   P_inter=float(((up_same + up_opp)[bu != 0].sum() + (lo_same + lo_opp)[bl != 0].sum())/F),
                   sigma_G=float((up_ns[bu == 0].sum() + lo_same[bl == 0].sum())*unit),
                   sigma_G_tr=float(((up_ns*(1 - cos_up))[bu == 0].sum() + (lo_same*(1 - cos_lo))[bl == 0].sum())*unit),
                   sigma_Y=float((up_opp[bu == 0].sum() + lo_opp[bl == 0].sum())*unit),
                   sigma_H=float(((up_same + up_opp)[bu == 1].sum() + (lo_same + lo_opp)[bl == 1].sum())*unit),
                   sigma_X=float(((up_same + up_opp)[bu == 2].sum() + (lo_same + lo_opp)[bl == 2].sum())*unit),
                   sigma_Xonly=float((up_same[bu == 2].sum() + lo_same[bl == 2].sum())*unit),
                   n_open_G=int(((bu == 0) & up['prop']).sum()), n_open_H=int(((bu == 1) & up['prop']).sum()),
                   n_open_X=int(((bu == 2) & up['prop']).sum()))
        res['sigma_tot'] = res['sigma_G'] + res['sigma_Y'] + res['sigma_H'] + res['sigma_X']
        res['sigma_drag'] = res['sigma_G_tr'] + res['sigma_Y'] + res['sigma_H'] + res['sigma_X']
        return res
