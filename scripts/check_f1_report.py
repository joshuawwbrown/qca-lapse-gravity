"""Check the current F1 report against the measured endpoint and extrapolations."""
import json
import math
from pathlib import Path

path = Path(__file__).resolve().parents[1] / 'sims/sim_dec21/results/f1_pair.json'
report = json.loads(path.read_text())
last = report['thetas'][-1]
rows = report['extrapolation']
if not rows:
    raise ValueError('Missing F1 extrapolations')
for key, row in rows.items():
    points = [(last, abs(report['table'][key]['dR'][-1]))]
    points.extend((report['thN'][name], row[name]) for name in ('planck', 'cell'))
    for theta, target in points:
        value = row['coef'] * theta**row['exp']
        if not math.isclose(value, target, rel_tol=1e-12):
            raise ValueError(f'{key} at theta={theta}: {value} vs {target}')
print(f'F1 power laws agree with all {len(rows)} endpoints and both extrapolations.')
