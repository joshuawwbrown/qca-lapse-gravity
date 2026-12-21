"""Shared output helper (pattern of sim_dec20_C/c_common.py): every test prints through Report, which writes results/<name>.txt and
results/<name>.json and counts the pre-registered comparisons.  Also the physical constants used for arithmetic (typed from memory,
CODATA 2018 values; they are inputs to arithmetic, not measurements of this folder)."""
import json
import math
import os
import time

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, 'results')
os.makedirs(RES, exist_ok=True)

HBAR, C_LIGHT, G_NEWTON, M_PROTON, EV = 1.054571817e-34, 2.99792458e8, 6.67430e-11, 1.67262192e-27, 1.602176634e-19
T_PLANCK = math.sqrt(HBAR*G_NEWTON/C_LIGHT**5)                 # 5.39e-44 s
E_PLANCK_EV = HBAR/T_PLANCK/EV                                 # 1.22e28 eV
MP_EV = M_PROTON*C_LIGHT**2/EV                                 # 9.38e8 eV
CELL_BOUND_M = 8e-28                                           # OBSERVATIONS.md: LHAASO GRB 221009A, model-derived


def theta_nucleon(tick_over_tP=1.0):
    """coin angle of a nucleon: rest energy 4 th per tick (c = 2 cells per tick)"""
    return M_PROTON*C_LIGHT**2/HBAR*T_PLANCK*tick_over_tP/4


def tick_of_cell(cell_m):
    """tick length / Planck time for a cell of cell_m metres (cell = c tick / 2)"""
    return 2*cell_m/(C_LIGHT*T_PLANCK)


class Report:
    def __init__(self, name):
        self.name, self.lines, self.data, self.t0, self.checks = name, [], {}, time.time(), []

    def say(self, s=''):
        print(s, flush=True)
        self.lines.append(s)

    def check(self, label, ok, who='plan'):
        """record one pre-registered comparison (who = 'plan' for plan V2 / critique numbers, 'mine' for my own); returns text"""
        self.checks.append((label, bool(ok), who))
        return 'as registered' if ok else 'NOT as registered'

    def close(self):
        self.data['checks'] = [dict(label=l, as_registered=o, registered_by=w) for l, o, w in self.checks]
        self.data['runtime_s'] = time.time() - self.t0
        n_ok = sum(o for _l, o, _w in self.checks)
        self.say(f"\n{self.name}: {n_ok} of {len(self.checks)} registered comparisons as registered; not: "
                 + ('; '.join(f'{l} [{w}]' for l, o, w in self.checks if not o) or 'none') + f"   (runtime {self.data['runtime_s']:.0f} s)")
        with open(os.path.join(RES, self.name + '.json'), 'w') as f:
            json.dump(self.data, f, indent=1, default=float)
        with open(os.path.join(RES, self.name + '.txt'), 'w') as f:
            f.write('\n'.join(self.lines) + '\n')


def logslope(x, y):
    """least-squares slope of log|y| against log x"""
    import numpy as np
    x, y = np.asarray(x, float), np.abs(np.asarray(y, float))
    return float(np.polyfit(np.log(x), np.log(y), 1)[0])
