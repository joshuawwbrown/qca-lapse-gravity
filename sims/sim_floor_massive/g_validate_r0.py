"""R0 again: the first g_validate.py selected no rows of f1.json (its rows carry no 'rule' key; the rule is the dictionary key).
This script does the th = 0 regression properly and adds it to results/validate.json / validate.txt.  No other code changed."""
import json, os
import g_lib as G
HERE = os.path.dirname(os.path.abspath(__file__))
F1 = json.load(open(os.path.join(HERE, '..', 'sim_floor', 'results', 'f1.json')))['A']
worst, n, lines = 0.0, 0, []
for rule in ('S-cos-12', 'S-cos-16', 'reflect'):
    w_rule = 0.0
    for row in F1[rule]:
        if row['N'] > 140000:
            continue
        r = G.Seam(rule, row['N'], 0.0, q=row['q']).solve()
        d = max(abs(r[k]/row[k] - 1) for k in ('sigma_G', 'sigma_G_tr', 'sigma_H', 'sigma_X'))
        if row['sigma_Y'] > 1e-11:
            d = max(d, abs(r['sigma_Y']/row['sigma_Y'] - 1))
        w_rule, n = max(w_rule, d), n + 1
    worst = max(worst, w_rule)
    lines.append(f'   {rule}: largest relative difference of sigma_G, sigma_G_tr, sigma_H, sigma_X (and sigma_Y above 1e-11): {w_rule:.1e}')
txt = ['', f'== R0 (redone, see g_validate_r0.py) th = 0: g_lib against sim_floor/results/f1.json, run A, N <= 140000: {n} rows =='] + lines + [f'   largest: {worst:.1e}']
print('\n'.join(txt))
vf = os.path.join(HERE, 'results', 'validate.json')
V = json.load(open(vf))
V['r0'], V['r0_rows'] = worst, n
json.dump(V, open(vf, 'w'), indent=1)
open(os.path.join(HERE, 'results', 'validate.txt'), 'a').write('\n'.join(txt) + '\n')
