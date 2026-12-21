"""Independent reference for the photon-burn tests.  Imports no engine code and knows nothing about questions,
boards or packets.  Shared with the engine only: lattice directions (E, N, W, S = 0..3, +1 = quarter turn to the
left), "a photon moves one cell per tick, then burns", the blur kernel, and the beam-splitter convention
(transmitted keeps its direction with amplitude t, reflected gets i r).

  markov_records   one photon on a definite path: distribution of (burn record, final cell and direction)
  twomode_fock     two photons in a two-arm interferometer with burns in the arms (first-quantised symmetric
                   wave function: 2 x 2 amplitudes)
  site_probs       click probability of every site for a photon at a given cell (used to build the list of
                   (p_U, p_L) pairs for sim_burns/burn_reference.hold_interference, itself engine-free)
  pull_expectation expected tally reading for a definite path
"""
import itertools
import math

STEP = ((1, 0), (0, 1), (-1, 0), (0, -1))


def site_probs(cell, d, s, E, kernel, region=None):
    """{(site cell, d): p} for a photon of energy E at `cell` moving in direction d."""
    out = {}
    for (dx, dy), g in kernel.items():
        c = (cell[0] + dx, cell[1] + dy)
        if region is None or c in region:
            out[(c, d)] = s*E*g
    return out


def markov_records(start, d0, K, s, E, kernel, kick, region=None, window=None):
    """Photon emitted at `start` moving d0; ticks 0..K-1: move one cell, then every site of its kernel draws a hit
    (independent Bernoulli), every hit draws a kick (0, +1, -1 with 1-kick, kick/2, kick/2); the net turn acts at
    the end of the tick.  Returns {(record, (x, y, d)): prob}; record = sorted tuple of (tick, cell, dir, kick)."""
    states = {((), start[0], start[1], d0): 1.0}
    for t in range(K):
        new = {}
        for (rec, x, y, d), pr in states.items():
            x, y = x + STEP[d][0], y + STEP[d][1]
            on = window is None or window[0] <= t <= window[1]
            sp = sorted(site_probs((x, y), d, s, E, kernel, region).items()) if on else []
            opts = []
            for (site, p) in sp:
                o = [(None, 1 - p)]
                if kick > 0:
                    o += [((site[0], 0), p*(1 - kick)), ((site[0], 1), p*kick/2), ((site[0], -1), p*kick/2)]
                else:
                    o += [((site[0], 0), p)]
                opts.append(o)
            for combo in itertools.product(*opts):
                w = pr
                turn = 0
                hits = []
                for (h, pw) in combo:
                    w *= pw
                    if h is not None:
                        hits.append((t, h[0], d, h[1]))
                        turn += h[1]
                if w <= 0:
                    continue
                key = (tuple(sorted(rec + tuple(hits))), x, y, (d + turn) % 4)
                new[key] = new.get(key, 0.0) + w
        states = new
    return {(rec, (x, y, d)): p for (rec, x, y, d), p in states.items()}


def twomode_fock(phi, draws, T=0.5, floor=0.0):
    """Two photons enter a beam splitter, one in each input port (one travelling East, one North); arm 'a' takes
    the East-going light, arm 'b' the North-going light and a phase phi per photon.  `draws` is a list of
    (key, arm, rate): a burn site that clicks with probability floor + rate * (photons in that arm).  The arms then
    meet on a second splitter: light from a arrives travelling North, from b travelling East; detector DE takes
    East-going output, DN North-going.  Returns {(record, nE, nN): prob}, record = sorted tuple of clicked keys."""
    t, r = math.sqrt(T), math.sqrt(1 - T)
    u1 = ((t, 1j*r), (1j*r, t))                  # rows: arm a, arm b; columns: input East, input North
    psi = [[0j, 0j], [0j, 0j]]
    for i in (0, 1):
        for j in (0, 1):
            psi[i][j] = (u1[i][0]*u1[j][1] + u1[i][1]*u1[j][0])/math.sqrt(2)      # symmetrised product
    ph = (1.0, complex(math.cos(phi), math.sin(phi)))
    psi = [[psi[i][j]*ph[i]*ph[j] for j in (0, 1)] for i in (0, 1)]
    u2 = ((1j*r, t), (t, 1j*r))                  # rows: DE, DN; columns: arm a, arm b
    out = {}
    for seq in itertools.product((False, True), repeat=len(draws)):
        cur = [[psi[i][j] for j in (0, 1)] for i in (0, 1)]
        for h, (key, arm, rate) in zip(seq, draws):
            for i in (0, 1):
                for j in (0, 1):
                    n = (i == arm) + (j == arm)
                    p = floor + rate*n
                    cur[i][j] *= math.sqrt(p if h else 1 - p)
        fin = [[sum(u2[a][i]*u2[b][j]*cur[i][j] for i in (0, 1) for j in (0, 1)) for b in (0, 1)] for a in (0, 1)]
        rec = tuple(sorted(k for h, (k, _a, _r) in zip(seq, draws) if h))
        for (nE, nN, pr) in ((2, 0, abs(fin[0][0])**2), (0, 2, abs(fin[1][1])**2), (1, 1, abs(fin[0][1])**2 + abs(fin[1][0])**2)):
            if pr > 1e-300:
                out[(rec, nE, nN)] = out.get((rec, nE, nN), 0.0) + pr
    return out


def pull_expectation(path, E, kernel, at, axis, coupling, cells=None):
    """expected record-fed tally reading for a photon of energy E whose cell and direction at each tick are given
    by `path` = [((x, y), d), ...]: sum over ticks and kernel sites of E g coupling(d) x geometric weight."""
    tot = 0.0
    for (cell, d) in path:
        for (dx, dy), g in kernel.items():
            c = (cell[0] + dx, cell[1] + dy)
            if cells is not None and c not in cells:
                continue
            rx, ry = c[0] - at[0], c[1] - at[1]
            tot += E*g*coupling(d)*(rx*axis[0] + ry*axis[1])/(rx*rx + ry*ry)**1.5
    return tot


def beam_pull_sum(b, half_length):
    """lattice sum for the pull of a straight beam (energy 1 per cell, coupling 2) on a static body at distance b:
    tends to 4/b (i.e. 4 G E m / (b c^3) per unit energy and mass)."""
    return sum(2.0*b/(b*b + x*x)**1.5 for x in range(-half_length, half_length + 1))
