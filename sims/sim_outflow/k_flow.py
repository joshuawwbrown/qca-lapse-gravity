"""Flow layer for K2 and K5 (frictionless level + link current, leapfrog).  radial_run is copied from sim_sm/sm_flow.py;
branch_run is the lattice rule of sm_flow.run with scripted branches carrying U under three accumulation rules."""
import numpy as np

T0 = 1.0


def radial_run(a_len=1.0, dr=0.05, r_max=130.0, t_end=120.0, core=1.0, ramp=10.0):
    """spherically symmetric flow (c = 1), sink 4 pi a_len spread over r < core: reference tally a_len / r.
    Returns r (cell centres), level p, face current J, tally D (kept only as the reference), dr."""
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


def lump(N, centre, sigma=2.0):
    ax = np.arange(N)
    g = [np.exp(-(((ax - c + N/2) % N) - N/2)**2/(2*sigma**2)) for c in centre]
    out = g[0][:, None, None]*g[1][None, :, None]*g[2][None, None, :]
    return out/out.sum()


def branch_run(N, c2, steps, sink, start, scripts, split, ramp=40, pulse=0.0):
    """scripts: {name: list of moves from step `split` on; a move is (axis, sign) or None (wait)}.
    Every branch starts in cell `start` with U = 0 at step `split` and carries three totals:
       signed + level,  rectified + level (only current flowing out of the cell being left counts),  signed without level.
    Also returns, per branch, the level terms it met (sum of T0 - p of its own cell), and the cell tally gained at the
    start and end cells over the same window (reference)."""
    p = np.full((N, N, N), T0)
    j = [np.zeros((N, N, N)) for _ in range(3)]
    pos = {k: np.array(start) for k in scripts}
    U = {k: dict(signed=0.0, rect=0.0, nolevel=0.0, level_met=0.0, against=0.0) for k in scripts}
    tally = np.zeros((N, N, N))
    for n in range(steps):
        for a in range(3):
            j[a] -= c2*(np.roll(p, -1, a) - p)
        if n >= split:
            for k, sc in scripts.items():
                mv = sc[n - split] if n - split < len(sc) else None
                if mv is None:
                    continue
                a, s = mv
                w = pos[k]
                w2 = w.copy()
                w2[a] = (w2[a] + s) % N
                jh = (j[a][tuple(w)] if s == 1 else -j[a][tuple(w2)])/c2     # current in the direction of the hop / c^2
                U[k]['signed'] += jh
                U[k]['nolevel'] += jh
                U[k]['rect'] += max(jh, 0.0)
                U[k]['against'] += max(-jh, 0.0)
                pos[k] = w2
        for a in range(3):
            p -= j[a] - np.roll(j[a], 1, a)
        p -= min(1.0, (n + 1)/ramp)*(1.0 + pulse*np.sin(0.2*n))*sink
        if n >= split:
            tally += T0 - p
            for k in scripts:
                lv = T0 - p[tuple(pos[k])]
                U[k]['signed'] += lv
                U[k]['rect'] += lv
                U[k]['level_met'] += lv
    return U, pos, tally, j
