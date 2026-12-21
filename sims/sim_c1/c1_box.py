"""Periodic spectral box for the ten-tally wave layer driven by a random burn record (conflict C1).

Each of the ten fields hb^{mu nu} obeys the SAME undamped wave rule as checks4/p3_lattice.c,
    hb(t+dt) = 2 hb(t) - hb(t-dt) + dt^2 ( lap hb + 16 pi T ),          G = c = 1, cell = 1,
and is advanced independently in Fourier space (lap -> -k^2, d_i -> i k_i).  Nothing ties the ten fields together
except their sources, so the four constraints d_mu hb^{mu nu} = 0 are a measured output, not an input.

Field order (as in checks4): 0 = 00, 1..3 = 0x 0y 0z, 4..9 = xx xy xz yy yz zz.

Sources (all blurred by exp(-k^2 R0^2 / 2), white in space and time with two-sided density S):
    't00'       T00 = rho                              (the record as written: scalar, not conserved)
    'white_m'   T00 = d_i d_j M_ij, T0i = -d_j dM_ij/dt, Tij = d2 M_ij/dt2, M_ij isotropic Gaussian
    'breathing' the same with M_ij = delta_ij m
    't00_avg'   T00 = boxcar average of rho over n_avg steps
    't00_poisson' T00 = (clicks - b dt)/(s1 dt), clicks ~ Poisson((b + s1 n) dt) per cell  (regime-G click record)
Time derivatives of M use the centred differences of p3_lattice.c, so the discrete conservation laws hold exactly.
"""
import math

import numpy as np

IDX = ((4, 5, 6), (5, 7, 8), (6, 8, 9))
LEAD = 2          # the record is zero for the first LEAD steps, so the centred differences of M never reach before step 0
SIXTEEN_PI = 16 * math.pi


class Box:
    def __init__(self, n, dt, r0):
        self.n, self.dt, self.r0 = n, dt, r0
        k1 = 2 * math.pi * np.fft.fftfreq(n)
        kz = 2 * math.pi * np.fft.rfftfreq(n)
        kd = k1.copy()
        kd[n // 2] = 0.0                               # derivative symbol at Nyquist (odd derivative of a real field)
        kzd = kz.copy()
        kzd[-1] = 0.0
        self.k = (kd[:, None, None] + 0 * k1[None, :, None] + 0 * kz[None, None, :],
                  0 * k1[:, None, None] + kd[None, :, None] + 0 * kz[None, None, :],
                  0 * k1[:, None, None] + 0 * k1[None, :, None] + kzd[None, None, :])
        self.k2 = k1[:, None, None] ** 2 + k1[None, :, None] ** 2 + kz[None, None, :] ** 2
        self.kd2 = self.k[0] ** 2 + self.k[1] ** 2 + self.k[2] ** 2
        self.blur = np.exp(-0.5 * self.k2 * r0 * r0)
        w = np.full(self.k2.shape, 2.0)                # weight of each stored mode in a full-space sum
        w[:, :, 0] = 1.0
        if n % 2 == 0:
            w[:, :, -1] = 1.0
        w[self.kd2 == 0] = 0.0                         # k = 0 and pure-Nyquist modes carry no direction: left out
        self.w = w
        with np.errstate(invalid='ignore', divide='ignore'):
            inv = np.where(self.kd2 > 0, 1.0 / np.sqrt(np.where(self.kd2 > 0, self.kd2, 1.0)), 0.0)
        self.nhat = tuple(ki * inv for ki in self.k)
        assert dt * math.sqrt(self.k2.max()) < 2.0, 'leapfrog unstable'

    # ---- mode sums that play the role of n_k
    def omega_lf(self):
        """Frequency of the leapfrog rule for each mode: sin(w dt / 2) = k dt / 2."""
        return 2.0 / self.dt * np.arcsin(0.5 * self.dt * np.sqrt(self.k2))

    def nk(self, n_avg=1, power_of_k=0):
        """(1/N^3) Sum_k w exp(-k^2 R0^2) k^p |H|^2;  H = boxcar kernel over n_avg steps at the mode's frequency."""
        f = self.w * self.blur ** 2 * self.k2 ** (power_of_k / 2)
        if n_avg > 1:
            x = 0.5 * self.omega_lf() * self.dt
            with np.errstate(invalid='ignore', divide='ignore'):
                h2 = np.where(x > 0, (np.sin(n_avg * x) / (n_avg * np.sin(np.where(x > 0, x, 1.0)))) ** 2, 1.0)
            f = f * h2
        return float(f.sum()) / self.n ** 3

    # ---- quadratic forms on a set of ten mode arrays
    def _trace3(self, X):
        return X[4] + X[7] + X[9]

    def form_positive(self, X, Y):
        s = 0.5 * X[0] * np.conj(Y[0])
        for a in (1, 2, 3):
            s = s + 2.0 * X[a] * np.conj(Y[a])
        for a, m in ((4, 1), (5, 2), (6, 2), (7, 1), (8, 2), (9, 1)):
            s = s + m * X[a] * np.conj(Y[a])
        return s.real

    def form_gr(self, X, Y):
        s = X[0] * np.conj(Y[0])
        for a in (1, 2, 3):
            s = s - 2.0 * X[a] * np.conj(Y[a])
        for a, m in ((4, 1), (5, 2), (6, 2), (7, 1), (8, 2), (9, 1)):
            s = s + m * X[a] * np.conj(Y[a])
        tx, ty = -X[0] + self._trace3(X), -Y[0] + self._trace3(Y)
        return (s - 0.5 * tx * np.conj(ty)).real

    def form_00(self, X, Y):
        return (0.5 * X[0] * np.conj(Y[0])).real

    def form_tt(self, X, Y):
        """X_ij Lambda_ij,kl conj(Y_kl) with the transverse-traceless projector along k."""
        n = self.nhat
        xn = [sum(X[IDX[i][j]] * n[j] for j in range(3)) for i in range(3)]
        yn = [sum(Y[IDX[i][j]] * n[j] for j in range(3)) for i in range(3)]
        nxn = sum(n[i] * xn[i] for i in range(3))
        nyn = sum(n[i] * yn[i] for i in range(3))
        tx, ty = self._trace3(X), self._trace3(Y)
        s = 0
        for a, m in ((4, 1), (5, 2), (6, 2), (7, 1), (8, 2), (9, 1)):
            s = s + m * X[a] * np.conj(Y[a])
        s = (s - 0.5 * tx * np.conj(ty) - 2.0 * sum(xn[i] * np.conj(yn[i]) for i in range(3))
             + 0.5 * nxn * np.conj(ty) + 0.5 * tx * np.conj(nyn) + 0.5 * nxn * np.conj(nyn))
        return s.real

    def energy(self, form, h_new, h_old):
        """Volume-averaged energy density of the leapfrog pair (h_old, h_new): conserved by the free rule."""
        v = [(a - b) / self.dt for a, b in zip(h_new, h_old)]
        e = form(v, v) + self.k2 * form(h_new, h_old)
        return float((self.w * e).sum()) / (64 * math.pi * self.n ** 6)


def run(kind, n, dt, r0, t_run, seed, s_density=1.0, n_avg=1, poisson=None, sample_every=8, free_steps=12):
    """Drive the box for t_run, then switch the source off for free_steps steps.

    Returns a dict with time series of the energy densities (positive sum, GR-like, hb00 alone, transverse-traceless)
    and of the rms constraint, plus the energies left in free waves after switch-off.
    poisson = dict(b_dt=..., matter_frac=...) for kind 't00_poisson' (s_density is then the floor's density).
    """
    box = Box(n, dt, r0)
    rng = np.random.default_rng(seed)
    shape_k = box.k2.shape
    h = [np.zeros(shape_k, complex) for _ in range(10)]
    hp = [np.zeros(shape_k, complex) for _ in range(10)]
    amp = math.sqrt(s_density / dt)
    n_steps = int(round(t_run / dt))
    ncomp = {'t00': 1, 't00_avg': 1, 't00_poisson': 1, 'breathing': 1, 'white_m': 6}[kind]
    off_diag = (False, True, True, False, True, False)

    def draw(step):
        """Blurred white noise in Fourier space for this step (zero after switch-off)."""
        out = []
        for c in range(ncomp):
            if step >= n_steps or step < LEAD:
                out.append(np.zeros(shape_k, complex))
                continue
            if kind == 't00_poisson':
                b_dt = poisson['b_dt']
                rate = b_dt * (1.0 + poisson.get('matter_frac', 0.0))
                x = (rng.poisson(rate, (n, n, n)) - rate) / b_dt * math.sqrt(b_dt) * amp   # variance S/dt x (1 + frac)
            else:
                x = rng.standard_normal((n, n, n)) * amp
                if ncomp == 6 and off_diag[c]:
                    x *= math.sqrt(0.5)
            out.append(np.fft.rfftn(x) * box.blur)
        return out

    # ring of noise slices: m[j] is the slice at step s - 2 + j  (needed: s-2 .. s+2 for the centred differences)
    ring = [[np.zeros(shape_k, complex) for _ in range(ncomp)] for _ in range(2)] + [draw(0), draw(1), draw(2)]
    avg_hist = []                                           # last n_avg slices for the boxcar
    ts, e_pos, e_gr, e_00, e_tt, c_rms, v_rms = [], [], [], [], [], [], []
    kx, ky, kz = box.k
    kv = (kx, ky, kz)
    total = n_steps + free_steps
    for s in range(total):
        mm, m_, m0, mp, mpp = ring
        src = [None] * 10
        if kind in ('t00', 't00_poisson'):
            src[0] = m0[0]
        elif kind == 't00_avg':
            avg_hist.append(m0[0])
            if len(avg_hist) > n_avg:
                avg_hist.pop(0)
            src[0] = sum(avg_hist) / n_avg
        else:
            if kind == 'breathing':
                def comp(sl, i, j):
                    return sl[0] if i == j else None
            else:
                def comp(sl, i, j):
                    return sl[IDX[i][j] - 4]
            t00 = 0
            for i in range(3):
                for j in range(3):
                    c0 = comp(m0, i, j)
                    if c0 is not None:
                        t00 = t00 - kv[i] * kv[j] * c0
            src[0] = t00
            for i in range(3):
                acc = 0
                for j in range(3):
                    if comp(m0, i, j) is not None:
                        acc = acc - 1j * kv[j] * (comp(mp, i, j) - comp(m_, i, j)) / (2 * dt)
                src[1 + i] = acc                            # T0i = -d_j dM_ij/dt
            for i in range(3):
                for j in range(i, 3):
                    if comp(m0, i, j) is not None:
                        src[IDX[i][j]] = (comp(mpp, i, j) - 2 * comp(m0, i, j) + comp(mm, i, j)) / (4 * dt * dt)
        new = []
        for a in range(10):
            f = 2 * h[a] - hp[a] - dt * dt * box.k2 * h[a]
            if src[a] is not None:
                f = f + dt * dt * SIXTEEN_PI * src[a]
            new.append(f)
        if s % sample_every == sample_every - 1 or s >= n_steps:
            # constraints at level s:  C^nu = d_t hb^{0 nu} + d_j hb^{j nu}  (centred in time)
            c2 = 0.0
            cc = (new[0] - hp[0]) / (2 * dt) + 1j * (kx * h[1] + ky * h[2] + kz * h[3])
            c2 += float((box.w * np.abs(cc) ** 2).sum())
            for i in range(3):
                cc = (new[1 + i] - hp[1 + i]) / (2 * dt) + 1j * sum(kv[j] * h[IDX[i][j]] for j in range(3))
                c2 += float((box.w * np.abs(cc) ** 2).sum())
            v2 = sum(float((box.w * np.abs((new[a] - hp[a]) / (2 * dt)) ** 2).sum()) for a in range(10))
            ts.append((s + 0.5) * dt)
            e_pos.append(box.energy(box.form_positive, new, h))
            e_gr.append(box.energy(box.form_gr, new, h))
            e_00.append(box.energy(box.form_00, new, h))
            e_tt.append(box.energy(box.form_tt, new, h))
            c_rms.append(math.sqrt(c2) / n ** 3)
            v_rms.append(math.sqrt(v2) / n ** 3)
        hp, h = h, new
        ring = ring[1:] + [draw(s + 3)]
    ts = np.array(ts)
    out = dict(kind=kind, n=n, dt=dt, r0=r0, t_run=t_run, seed=seed, s_density=s_density, n_avg=n_avg,
               t=ts, e_pos=np.array(e_pos), e_gr=np.array(e_gr), e_00=np.array(e_00), e_tt=np.array(e_tt),
               c_rms=np.array(c_rms), v_rms=np.array(v_rms), nk=box.nk(n_avg), nk4=box.nk(1, 4),
               nk_continuum=1.0 / (8 * math.pi ** 1.5 * r0 ** 3))
    driven = ts <= n_steps * dt
    out['driven'] = driven
    # free-wave energies: mean over the last free_steps - 6 samples (source and its differences are zero there)
    tail = slice(-(free_steps - 6), None)
    for key in ('e_pos', 'e_gr', 'e_00', 'e_tt'):
        out[key + '_free_rate'] = float(out[key][tail].mean()) / ((n_steps - LEAD) * dt)
        # slope over the second half of the driven part (the contact terms of derivative sources are stationary)
        sel = driven & (ts >= 0.5 * n_steps * dt)
        out[key + '_slope'] = float(np.polyfit(ts[sel], out[key][sel], 1)[0])
    out['c_over_v_last_driven'] = float(out['c_rms'][driven][-1] / out['v_rms'][driven][-1])
    sel = driven & (ts >= 0.1 * n_steps * dt)
    with np.errstate(divide='ignore'):
        out['c_exponent'] = float(np.polyfit(np.log(ts[sel]), np.log(np.maximum(out['c_rms'][sel], 1e-300)), 1)[0])
    return out
