"""Side check for repair (a): two equal masses, each attracted toward where the other was a time tau ago
(Newtonian, G = M = 1).  A causal time-average of the record delays every mass's field by about tau.
Expected (Laplace's argument): the orbit gains energy, dP/dt / P = 6 nu Omega^2 tau = 1.5 Omega^2 tau for equal masses.
This is NOT a run of the model (no wave layer, no link tallies); it only checks the coefficient used in the estimate.
Run: python3 c1_lag_check.py -> results/lag_check.txt
"""
import math
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def run(tau, n_orbits=40, steps_per_orbit=4000):
    d0, m = 1.0, 0.5
    om = math.sqrt(2 * m / d0 ** 3)
    y = np.array([d0 / 2, 0, -d0 / 2, 0, 0, om * d0 / 2, 0, -om * d0 / 2])       # x1 y1 x2 y2 vx1 vy1 vx2 vy2

    def acc(y):
        p1, p2, v1, v2 = y[0:2], y[2:4], y[4:6], y[6:8]
        d = p2 - p1
        a1 = m * d / np.linalg.norm(d) ** 3
        a2 = -a1
        q2, q1 = p2 - v2 * tau + 0.5 * a2 * tau ** 2, p1 - v1 * tau + 0.5 * a1 * tau ** 2     # delayed positions
        r1, r2 = q2 - p1, q1 - p2
        return np.concatenate([v1, v2, m * r1 / np.linalg.norm(r1) ** 3, m * r2 / np.linalg.norm(r2) ** 3])

    h = 2 * math.pi / om / steps_per_orbit
    sep = []
    for i in range(n_orbits * steps_per_orbit):
        k1 = acc(y)
        k2 = acc(y + 0.5 * h * k1)
        k3 = acc(y + 0.5 * h * k2)
        k4 = acc(y + h * k3)
        y = y + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        if i % steps_per_orbit == steps_per_orbit - 1:
            sep.append(np.linalg.norm(y[2:4] - y[0:2]))
    t = (np.arange(len(sep)) + 1) * 2 * math.pi / om
    adot_over_a = np.polyfit(t, np.log(sep), 1)[0]
    return 1.5 * adot_over_a / (om ** 2 * tau)


if __name__ == '__main__':
    lines = []
    for tau in (1e-4, 3e-4):
        r = run(tau)
        lines.append(f'tau Omega = {tau:.0e}: (dP/dt)/P / (Omega^2 tau) = {r:.3f}   (expected 1.5 for equal masses)')
        print(lines[-1])
    open(os.path.join(HERE, 'results', 'lag_check.txt'), 'w').write('\n'.join(lines) + '\n')
