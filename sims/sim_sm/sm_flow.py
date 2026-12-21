"""Pure flow layer on a periodic cubic lattice: level p per cell, current j per link, leapfrog, no friction.
    j_a(x) -= c2 (p(x + e_a) - p(x));   p(x) -= div j + sink(x)
Nothing is stored in cells but p; a "tally" array is kept here ONLY as the reference a packet-carried integral is
compared with.  One species = one such (p, j) pair with its own sink; the ten-species variant runs the same rule ten
times with sinks energy, 4 x momentum (3) and stress (6).
A packet carries U: += T0 - p(own cell) every tick, += j(link)/c2 on every hop along the link (-= against it)."""
import numpy as np

T0 = 1.0


def lump(N, centre, sigma=2.0):
    ax = np.arange(N)
    g = [np.exp(-(((ax - c + N/2) % N) - N/2)**2/(2*sigma**2)) for c in centre]
    out = g[0][:, None, None]*g[1][None, :, None]*g[2][None, None, :]
    return out/out.sum()


def run(N, c2, steps, sink, ramp=40, pulse=0.0, walker_seed=None, force=None):
    """sink: array [N,N,N] (units per tick at full strength).  pulse: fractional modulation of the sink (unsteady test).
    walker_seed: a packet random-walks and carries its integral.  force: (list of (x, y, z, axis, push)) added to link
    currents every step (a 'momentum source' pushed into the scalar flow).
    Returns p, j, tally and the largest |carried - cell tally| seen on the walker's way."""
    p = np.full((N, N, N), T0)
    j = [np.zeros((N, N, N)) for _ in range(3)]
    tally = np.zeros((N, N, N))
    rng = np.random.default_rng(walker_seed) if walker_seed is not None else None
    w, U, worst = np.array([N//2 + 5, N//2 + 3, N//2 - 4]), 0.0, 0.0
    for n in range(steps):
        for a in range(3):
            j[a] -= c2*(np.roll(p, -1, a) - p)
        if force:
            for (x, y, z, a, push) in force:
                j[a][x, y, z] += push
        if rng is not None:
            a, s = int(rng.integers(3)), int(rng.choice([-1, 1]))
            w2 = w.copy()
            w2[a] = (w2[a] + s) % N
            U += (j[a][tuple(w)] if s == 1 else -j[a][tuple(w2)])/c2
            w = w2
        for a in range(3):
            p -= j[a] - np.roll(j[a], 1, a)
        p -= min(1.0, (n + 1)/ramp)*(1.0 + pulse*np.sin(0.2*n))*sink
        tally += T0 - p
        if rng is not None:
            U += T0 - p[tuple(w)]
            worst = max(worst, abs(U - tally[tuple(w)]))
    return p, j, tally, worst


def circulation(j):
    """circulation of the current round every xy plaquette"""
    return j[0] + np.roll(j[1], -1, 0) - np.roll(j[0], -1, 1) - j[1]


def radial_run(a_len=1.0, dr=0.05, r_max=130.0, t_end=120.0, core=1.0, ramp=10.0):
    """spherically symmetric flow (c = 1), sink strength 4 pi a_len spread over r < core, so the reference tally is a_len / r.
    Returns r (cell centres), level p, face current J, reference tally D, dr."""
    n = int(round(r_max/dr))
    rf = np.arange(n + 1)*dr
    area, vol = 4*np.pi*rf**2, 4*np.pi/3*(rf[1:]**3 - rf[:-1]**3)
    rc = 0.5*(rf[1:] + rf[:-1])
    inside = rc < core
    s = np.zeros(n)
    s[inside] = 4*np.pi*a_len/vol[inside].sum()
    dt = 0.4*dr
    p, J, D = np.full(n, T0), np.zeros(n + 1), np.zeros(n)
    for k in range(int(round(t_end/dt))):
        J[1:n] -= dt*(p[1:] - p[:-1])/dr
        p -= dt*(area[1:]*J[1:] - area[:-1]*J[:-1])/vol
        p -= dt*min(1.0, (k + 1)*dt/ramp)*s
        D += dt*(T0 - p)
    return rc, p, J, D, dr
