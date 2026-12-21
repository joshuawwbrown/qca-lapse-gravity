"""Fast self-checks of c1_box.py (about 20 s).  Run: python3 test_c1_box.py"""
import math
import time

import numpy as np

import c1_box


def main():
    t0 = time.time()
    box = c1_box.Box(16, 0.25, 1.5)
    rng = np.random.default_rng(5)
    # 1. the TT form is a projector: equals the explicit projection of a random symmetric tensor
    X = [rng.standard_normal(box.k2.shape) + 1j * rng.standard_normal(box.k2.shape) for _ in range(10)]
    n = np.stack(box.nhat)
    Xm = np.zeros((3, 3) + box.k2.shape, complex)
    for i in range(3):
        for j in range(3):
            Xm[i, j] = X[c1_box.IDX[i][j]]
    P = np.eye(3)[:, :, None, None, None] - n[:, None] * n[None, :]
    XT = np.einsum('ia...,ab...,bj...->ij...', P, Xm, P)
    XT = XT - 0.5 * P * np.einsum('ab...,ab...->...', P, Xm)
    ref = np.einsum('ij...,ij...->...', XT, np.conj(XT)).real
    err = np.abs((box.form_tt(X, X) - ref) * (box.w > 0)).max() / ref.max()
    print(f'TT form vs explicit projector: max relative difference {err:.1e}')
    assert err < 1e-12
    # 2. a free wave keeps its leapfrog energy to rounding
    r = c1_box.run('t00', 16, 0.25, 1.5, 10.0, 1, free_steps=400, sample_every=4)
    tail = r['e_00'][~r['driven']]
    drift = abs(tail[-1] / tail[6] - 1)
    print(f'free-wave energy drift over 394 steps: {drift:.1e}')
    assert drift < 1e-10
    # 3. forms agree for hb00 alone; TT of a T00-only run is exactly zero
    assert abs(r['e_pos'][-1] / r['e_00'][-1] - 1) < 1e-12 and abs(r['e_gr'][-1] / r['e_00'][-1] - 1) < 1e-12
    assert r['e_tt'].max() == 0.0
    # 4. box n_k approaches the continuum value
    b2 = c1_box.Box(48, 0.25, 2.0)
    ratio = b2.nk() / (1 / (8 * math.pi ** 1.5 * 8.0))
    print(f'box n_k / continuum n_k at N = 48, R0 = 2: {ratio:.4f}')
    assert abs(ratio - 1) < 0.01
    print(f'all checks passed ({time.time() - t0:.0f} s)')


if __name__ == '__main__':
    main()
