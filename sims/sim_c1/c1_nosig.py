"""No-signalling recheck for the conserved breathing record (repair b), with the changed Kraus operators.

DERIVATION
  Old rule (sim_burns/window.py, Gaussian limit): each blur cell x reports  r_x = rho_x + sigma xi_x,  xi white.
  Kraus operator for a record r over one tick:  K_r = Sum_c sqrt(P(r|c)) |c><c|,  P(r|c) = Prod_x N(r_x; rho_x(c), sigma^2):
  a product of one factor per cell.
  Breathing burns: a burn at x moves T out and back, so the noise it adds to the mass record is l^2 lap(delta_x) x m,
  never a net mass.  The record is  r = rho + L xi,  L = l^2 lap,  and the noise obeys continuity with a stated stress
  (T00 = lap m, T0i = -d_i dm/dt, Tij = delta_ij d2m/dt2).  Then
      P(r|c) = N(r; rho(c), C),  C = sigma^2 L L^T   (singular: total mass and dipole of r carry no noise),
      K_r = Sum_c sqrt(P(r|c)) |c><c|   on the support  r - rho(c) in range(L),
      coherence between configurations c, c' per tick:  BC = exp(-(rho-rho')^T C^+ (rho-rho') / 8)  if rho-rho' in range(L),
      else 0 (different total mass or dipole: told apart at once).
  C^+ is the Green function of the squared Laplacian (-|x-x'|/8 pi in 3D), so the amplitude update is no longer a product
  of per-cell factors: it needs a pair sum over the whole configuration.  The DRAW stays local (hidden configuration
  plus local noise passed through a local stencil).

WHAT IS CHECKED (exact linear algebra on a ring of cells; Alice's cells and Bob's cells are far apart)
  1. Bob's record marginal: a Gaussian mixture with covariance C_BB (non-singular) and means rho(c)|_B.  For every
     operation of Alice (nothing, local unitary, local measurement, moving her mass between her cells) the total-
     variation distance between Bob's marginals must be <= NOSIG_EXACT.
  2. Bob's reduced density matrix after one and after three ticks (averaged over records), same conditions.
  3. Ablation that must FAIL: the same statistics implemented as a white-noise reading y of the potential q = L^-1 rho
     that Bob can see directly (then his mean depends on where Alice's mass is).
  4. Trade-off: decoherence rate x record noise = (signal)^2 / 8 mode by mode (the Plan D bound, saturated).
Run: python3 c1_nosig.py  -> results/nosig.json, results/nosig.txt
"""
import itertools
import json
import math
import os

import numpy as np

import c1_thresholds as TH

HERE = os.path.dirname(os.path.abspath(__file__))
NCELL, SIGMA, ELL = 12, 0.7, 1.0
A_CELLS, B_CELLS = (1, 2), (7, 8)          # each party's particle lives on two cells
B_REGION = (5, 6, 7, 8, 9, 10)             # cells whose record Bob can read
A_REGION = (0, 1, 2, 3)


def lap_ring(n):
    L = -2 * np.eye(n)
    for i in range(n):
        L[i, (i + 1) % n] += 1
        L[i, (i - 1) % n] += 1
    return L


def configs():
    """Joint position basis: (Alice cell, Bob cell) -> mass density vector (unit masses)."""
    out = []
    for a, b in itertools.product(A_CELLS, B_CELLS):
        rho = np.zeros(NCELL)
        rho[a] += 1.0
        rho[b] += 1.0
        out.append(((a, b), rho))
    return out


def alice_ops():
    h = np.array([[1, 1], [1, -1]]) / math.sqrt(2)
    th = 0.7
    rot = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
    swap = np.array([[0, 1], [1, 0.0]])
    return {'nothing': [np.eye(2)], 'unitary H': [h], 'unitary rot': [rot], 'move mass (swap)': [swap],
            'measure position': [np.diag([1.0, 0]), np.diag([0, 1.0])],
            'measure in H basis': [h @ np.diag([1.0, 0]) @ h.T, h @ np.diag([0, 1.0]) @ h.T]}


def apply_alice(rho4, ks):
    """rho4: 4x4 density matrix in basis (a, b); Alice's Kraus set acts on the first factor."""
    out = np.zeros_like(rho4)
    for k in ks:
        K = np.kron(k, np.eye(2))
        out = out + K @ rho4 @ K.conj().T
    return out


def decoherence_matrix(cfg, cov_pinv, in_range):
    n = len(cfg)
    D = np.ones((n, n))
    for i in range(n):
        for j in range(n):
            d = cfg[i][1] - cfg[j][1]
            D[i, j] = math.exp(-float(d @ cov_pinv @ d) / 8) if in_range(d) else 0.0
    return D


def bob_reduced(rho4):
    r = rho4.reshape(2, 2, 2, 2)
    return np.einsum('abac->bc', r)


def mixture_tv(w1, w2, means, cov, rng, nsamp=200000):
    """TV distance between two Gaussian mixtures with common components: Monte Carlo of |p1 - p2| / 2 under their mean."""
    wm = 0.5 * (np.asarray(w1) + np.asarray(w2))
    if np.abs(np.asarray(w1) - np.asarray(w2)).max() < 1e-14:
        return float(0.5 * np.abs(np.asarray(w1) - np.asarray(w2)).sum())      # identical weights: exact bound
    ch = np.linalg.cholesky(cov)
    icov = np.linalg.inv(cov)
    comp = rng.choice(len(wm), size=nsamp, p=wm / wm.sum())
    x = np.asarray(means)[comp] + rng.standard_normal((nsamp, cov.shape[0])) @ ch.T
    dens = np.stack([np.exp(-0.5 * np.einsum('ni,ij,nj->n', x - m, icov, x - m)) for m in means], axis=1)
    p1, p2, pm = dens @ w1, dens @ w2, dens @ wm
    return float(0.5 * np.mean(np.abs(p1 - p2) / pm))


def main():
    lines, out = [], {}

    def say(s=''):
        lines.append(s)
        print(s)

    rng = np.random.default_rng(20261213)
    L = ELL ** 2 * lap_ring(NCELL)
    C = SIGMA ** 2 * L @ L.T
    Cp = np.linalg.pinv(C, rcond=1e-10)
    proj = C @ Cp                                    # projector on range(L)

    def in_range(d):
        return np.abs(proj @ d - d).max() < 1e-9

    cfg = configs()
    # entangled start: (|a1 b1> + |a2 b2>)/sqrt2 with a relative phase and unequal weights
    psi = np.array([0.8, 0.0, 0.0, 0.6 * np.exp(0.4j)])
    rho0 = np.outer(psi, psi.conj())
    ops = alice_ops()
    bidx = list(B_REGION)
    cov_bb = C[np.ix_(bidx, bidx)]
    say('== no-signalling with the breathing (conserved) record, exact, ring of %d cells ==' % NCELL)
    say(f'   record covariance C = sigma^2 L L^T: rank {np.linalg.matrix_rank(C, tol=1e-9)} of {NCELL} '
        f'(null space = total mass on a ring; in open 3D space also the dipole); C restricted to Bob\'s cells: '
        f'smallest eigenvalue {np.linalg.eigvalsh(cov_bb).min():.3e} (non-singular)')
    # ---- 1. record marginals
    D = decoherence_matrix(cfg, Cp, in_range)
    means_b = [c[1][bidx] for c in cfg]
    # Old-style ablation: Bob reads y = q + white noise with q = L^+ rho (the potential)
    q_b = [(np.linalg.pinv(L) @ c[1])[bidx] for c in cfg]
    worst = dict(tv=0.0, red1=0.0, red3=0.0, abl=0.0)
    w_ref = red1_ref = red3_ref = None
    rows = []
    for name, ks in ops.items():
        r = apply_alice(rho0, ks)
        w = np.real(np.diag(r))
        r1 = r * D                                    # one tick, averaged over records
        r3 = r * D ** 3
        if w_ref is None:
            w_ref, red1_ref, red3_ref = w, bob_reduced(r1), bob_reduced(r3)
        tv = mixture_tv(w_ref, w, means_b, cov_bb, rng) if name != 'nothing' else 0.0
        # group weights by Bob's mean (what actually defines the mixture)
        wb = np.array([w[0] + w[2], w[1] + w[3]])
        wb_ref = np.array([w_ref[0] + w_ref[2], w_ref[1] + w_ref[3]])
        tv_exact = 0.5 * np.abs(wb - wb_ref).sum()   # upper bound on TV: components depend on Bob's cell only
        d1 = np.abs(bob_reduced(r1) - red1_ref).max()
        d3 = np.abs(bob_reduced(r3) - red3_ref).max()
        abl = mixture_tv(w_ref, w, q_b, SIGMA ** 2 * np.eye(len(bidx)), rng)
        rows.append((name, tv_exact, d1, d3, abl))
        worst['tv'] = max(worst['tv'], tv_exact)
        worst['red1'] = max(worst['red1'], d1)
        worst['red3'] = max(worst['red3'], d3)
        worst['abl'] = max(worst['abl'], abl)
        say(f'   Alice: {name:<20} Bob record TV <= {tv_exact:.1e};  Bob reduced state change after 1 tick {d1:.1e}, '
            f'3 ticks {d3:.1e};  ablation (Bob reads the potential record) TV = {abl:.3f}')
    # independent check that the B-marginal components depend on Bob's cell only: means and the marginal covariance
    comp_dep = max(np.abs(means_b[0] - means_b[2]).max(), np.abs(means_b[1] - means_b[3]).max())
    # ...and by brute force: sample full records r = rho + L xi and compare Bob-region statistics for Alice's two cells
    xi = rng.standard_normal((200000, NCELL)) * SIGMA
    rec_a1 = cfg[0][1] + xi @ L.T
    rec_a2 = cfg[2][1] + xi @ L.T                     # same noise, Alice's mass on her other cell, Bob's on the same
    brute = np.abs(rec_a1[:, bidx] - rec_a2[:, bidx]).max()
    say(f'   Bob-region record for Alice\'s mass on cell {A_CELLS[0]} vs {A_CELLS[1]}: component means differ by '
        f'{comp_dep:.1e}; sampled records with common noise differ by {brute:.1e} (the stencil is local)')
    ok = worst['tv'] <= TH.NOSIG_EXACT and worst['red1'] <= TH.NOSIG_EXACT and worst['red3'] <= TH.NOSIG_EXACT
    abl_ok = worst['abl'] >= TH.NOSIG_ABLATION_FAIL
    say(f'   pre-registered: every difference <= {TH.NOSIG_EXACT:g}: {"PASS" if ok else "FAIL"}  (largest: record '
        f'{worst["tv"]:.1e}, reduced state {max(worst["red1"], worst["red3"]):.1e})')
    say(f'   pre-registered ablation must differ by >= {TH.NOSIG_ABLATION_FAIL}: {"FAILS (as predicted)" if abl_ok else "does NOT fail"}'
        f'  (largest TV {worst["abl"]:.3f})')
    # ---- 2. non-locality of the update (what changed in the Kraus operators)
    d_loc = cfg[0][1] - cfg[2][1]                     # Alice's two positions
    d_bob = cfg[0][1] - cfg[1][1]
    d_both = cfg[0][1] - cfg[3][1]
    ga, gb, gab = (float(d @ Cp @ d) / 8 for d in (d_loc, d_bob, d_both))
    say('== what changed in the Kraus operators ==')
    say(f'   exponent per tick: Alice\'s superposition alone {ga:.4f}, Bob\'s alone {gb:.4f}, both together {gab:.4f}; '
        f'cross term {gab - ga - gb:+.4f} (old per-cell rule: exactly 0).  The update factor is a pair sum over the '
        f'whole configuration; kernel C^+ at separations 1, 3, 6 cells: {Cp[0, 1]:+.3f}, {Cp[0, 3]:+.3f}, {Cp[0, 6]:+.3f}')
    d_mono = np.zeros(NCELL)
    d_mono[3] = 1.0
    say(f'   branches of different total mass are in range(L): {in_range(d_mono)} -> coherence killed in one tick '
        f'(the record carries the total mass without noise)')
    # ---- 3. trade-off, mode by mode
    k = 2 * math.pi * np.arange(1, NCELL // 2) / NCELL
    lam_k = ELL ** 4 * (2 - 2 * np.cos(k)) ** 2 * SIGMA ** 2          # noise variance of mode k of the record
    prod = []
    for kk, nv in zip(k, lam_k):
        mode = np.cos(kk * np.arange(NCELL))
        gamma = float(mode @ Cp @ mode) / 8                           # decoherence exponent for a unit mode difference
        var = nv / (mode @ mode)                                      # variance of the estimate of that mode amplitude
        prod.append(gamma * var)
    say(f'   decoherence x record noise for a unit difference in each Fourier mode: {min(prod):.6f} .. {max(prod):.6f} '
        f'(Plan D bound 1/8 = 0.125, saturated)')
    out.update(worst=worst, rows=rows, passed=bool(ok), ablation_fails=bool(abl_ok), tradeoff=[min(prod), max(prod)],
               cross_term=gab - ga - gb)
    json.dump(out, open(os.path.join(HERE, 'results', 'nosig.json'), 'w'), indent=1)
    open(os.path.join(HERE, 'results', 'nosig.txt'), 'w').write('\n'.join(lines) + '\n')


if __name__ == '__main__':
    main()
