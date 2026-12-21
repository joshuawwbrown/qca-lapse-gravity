"""Test B5: the deliverable.  One table, rule x {signals?, split prediction, gravity-mediated entanglement, existing data, storage / T cost,
earlier rules replaced}, filled from results/b1..b4 json (numbers) and from the reading of REVIEW.md (text).  Page & Geilker is one sanity row."""
import json
import os

from b_common import Report, RES

R = Report('b5_table')
say = R.say
J = {n: json.load(open(os.path.join(RES, n + '.json'))) for n in ('b1_theater', 'b2_split', 'b3_cost', 'b4_window')}
b1, b2, b3, b4 = J['b1_theater'], J['b2_split'], J['b3_cost'], J['b4_window']
U = '0.01'
tv = lambda rule, ang='0.0000', kind='joint': b1['tv'][f'{rule}|{U}'][ang][kind]
worst = lambda rule: max(v[k] for key, d in b1['tv'].items() if key.split('|')[0] == rule for v in d.values() for k in ('joint', 'probe'))
neg = b1['gie']['negativity']
vd = b1['vis_dist']
tb = b2['two_body'][-1]
sk = b2['two_body_sig_k']
s90, s3 = b2['split']['90']['6.0'], b2['split']['3way']['6.0']
qg = b3['bubble']['QGEM mass 1e-14 kg, 250 um']
pl = b3['bubble']['planetoid 1e20 kg, 1 m']
w10 = min(b4['window'], key=lambda r: abs(r['R0'] - 1e-10))

say("== Page & Geilker 1981 (one sanity row): gravity followed the outcome of a quantum random choice that had been detected and acted on ==")
say("   fails: R1b only (a mean that is never conditioned keeps pulling towards both outcomes).  Every other rule passes: the outcome was posted (a detector")
say("   resolved it) long before the masses were moved, so the realised configuration is the only live one.  It says nothing about unresolved superpositions.")

rows = [
    ('R0', 'burn record (rule 22 today; Kafri-Taylor-Milburn / Tilloy-Diosi class, Oppenheim-type stochastic classical gravity is the same family)',
     f"no ({worst('R0'):.0e})",
     f"one noisy spot per run near the realised branch, weights w_j; no entanglement; source visibility = record overlap ({vd['R0']['V']:.3f} in the toy)",
     f"NO (negativity {abs(neg['R0']):.0e})",
     "P-G pass; clusters pass inside the REVIEW window (R0 4.2e-9..4.2e-5 m, not re-derived here); collapse bounds cut that window; clocks pass. Open: conflict C1 (its noise drives undamped waves)",
     "one field + one classical record; no versions; pays with noise in gravity and matter",
     "none (current rule)"),
    ('R1a', 'mean field, conditioned on board postings',
     f"YES: {tv('R1a', kind='probe'):.1e} probe-only (second order in U0), {tv('R1a'):.1e} once Bob also reads the place (first order)",
     "one spot at the weighted mean kick (180: none; 90: K/sqrt2 diagonal; 3-way: 0.4 K) until a posting, then the realised branch; no entanglement",
     f"no ({abs(neg['R1a']):.0e})", "P-G pass; excluded by signalling", "one field", "rule 22"),
    ('R1b', 'mean field, never conditioned',
     f"no ({worst('R1b'):.0e})", "one spot at the weighted mean kick, always; no entanglement; at 180 degrees indistinguishable from 'no gravity'",
     f"no ({abs(neg['R1b']):.0e})", "P-G FAIL", "one field; but the board keeps no unconditioned table to take the mean from (rule 19)", "rules 19, 22"),
    ('R2', 'one T version per branch (quantum T)',
     f"no ({worst('R2'):.0e})",
     f"superposition of the kicks: spots at K n_j with weights w_j when resolved, entangled with the source ({s90['entropy']:.2f} / {s3['entropy']:.2f} bits for 90 / 3-way); "
     f"same mean as mean field. 1D walk at U0 0.01: kick +-{abs(tb['kick_L']):.4f} ({abs(tb['kick_L'])/sk:.2f} spreads), {tb['entropy']:.2f} bits, source visibility {tb['visibility']:.2f}, momentum conserved to {max(abs(tb['cons_L']), abs(tb['cons_R'])):.0e}",
     f"YES (toy negativity {neg['R2']:.3f}; Bose et al. numbers {b1['gie']['bmv']:.3f})",
     "P-G pass; clusters pass (no collapse); no spontaneous radiation; clocks pass",
     f"versions differ only inside c t and only by the split thing's own field (QGEM: at most {qg['surface_dU']:.1e} in U); count doubles per split like the board table (C7); T bill not doubled (rule 20)",
     "rule 22 (reverses the 'no gravity-mediated entanglement' headline; regime-G noise and conflict C1 go away)"),
    ('R3', 'R2 + resolution when the versions cost too much (Diosi-Penrose shape, rate E_G / hbar kappa)',
     f"no ({worst('R3'):.0e})",
     "as R2 until resolution, then one spot per run (weights w_j); entanglement decays faster than exp(-lambda T)",
     f"only if kappa > {b4['kappa_gie']:.0f} (R0 below the size of the masses); toy: {neg['R3']:.3f} at lambda T = 1",
     f"P-G pass; record cluster needs kappa > {w10['k_cluster']:.1e}; Gran Sasso: R0 > 5.4e-11 m at kappa = 1 (kappa > {w10['k_radiation']:.2f} at R0 = 1e-10 m, my scaling); clocks pass",
     f"versions live hbar kappa / E_G ({1e3/b4['qgem_rate_uniform']:.0f} ms x kappa for a QGEM mass, {1/b4['cluster_rate_uniform']:.1e} s x kappa for the record cluster); resolution kicks (heat, radiation)",
     "rule 22 (replaced by a collapse rule of the same shape but without a gravity record)"),
    ('R4', 'classical T from a hidden place drawn at the split',
     f"YES: at least {b1['r4_lp']['two_angles']:.3f} (summed over two recombination angles, place read with many probes; any completion); {tv('R4'):.1e} with one weak probe",
     f"one spot per run at the hidden branch; no entanglement; breaks the visibility / which-path bound (V^2 + D^2 - 1 = {vd['R4']['V']**2 + vd['R4']['D']**2 - 1:.1e})",
     f"no ({abs(neg['R4']):.0e})", "P-G pass; excluded by signalling", "one field + one hidden bit per split", "rule 22, and rule 17 (outcomes fixed before resolution)"),
    ('R5a', 'T from the last resolved place; jumps everywhere on a posting',
     f"YES: {tv('R5a', kind='probe'):.1e} (first order in U0)", "no kick from any branch; a kick towards the pre-split place O, the same in every run; then a jump",
     f"no ({abs(neg['R5a']):.0e})", "P-G pass; excluded by signalling", "one field", "rule 22"),
    ('R5b', 'same, the jump spreads from the posting at c',
     f"no outside the light cone ({worst('R5b_far'):.0e}); {tv('R5b_near'):.1e} inside it (an ordinary message)",
     "as R5a; the field points at O, where no mass is, until news of a resolution arrives",
     "no", "P-G pass (everything there was resolved); needs a rule for when ordinary matter counts as resolved, i.e. it needs R0 or R3 as well", "one field", "rule 22"),
    ('R6a', 'R2 with T at fixed precision eps: versions equal within eps are one version holding the mean (updated at c from postings)',
     f"no ({worst('R6a'):.0e}); YES at second order ({tv('R6a_cond', kind='probe'):.1e}) if the merged mean followed postings instantly",
     "R2 where the branch fields differ by more than eps at the test mass, mean field (R1b) where they differ by less",
     f"only if eps < {qg['surface_dU']:.1e} in U (117 bits); none at clock precision 7.6e-21; toy: negativity falls from {neg['R2']:.3f} to 0 as eps passes the version difference",
     "P-G pass if the merged mean follows postings at c; clusters pass; clocks need eps < 7.6e-21; needs carry or small sources stop adding (one nucleon at the Earth's radius: 2.0e-61)",
     f"bounded: a second version only inside r_eps = sqrt(G M dx / c^2 eps): none for any laboratory object at eps = 7.6e-21, {pl['clock precision 7.6e-21']['r']/1e3:.0f} km for a 1e20 kg planetoid split by 1 m",
     "rule 22 for sources above eps"),
    ('R6b', 'R6 with a sampled branch + board entry as the merged value',
     f"no ({worst('R6b'):.0e})", "one spot per run; the source is resolved at the first merge", f"no ({abs(neg['R6b']):.0e})",
     f"FAILS interferometry: visibility {vd['R6b']['V']:.0e} for every superposition (far cells always agree within eps)", "one field", "-"),
]
heads = ('signals?', 'split experiments (180 / 90 / three-way)', 'entangles two masses (GIE)?', 'existing data', 'storage / T cost', 'earlier rules replaced')
say("\n== B table ==")
for r in rows:
    say(f"\n{r[0]}  {r[1]}")
    for h, v in zip(heads, r[2:]):
        say(f"   {h:42s}: {v}")
R.data['table'] = [dict(rule=r[0], description=r[1], **{h: v for h, v in zip(heads, r[2:])}) for r in rows]
R.data['columns'] = list(heads)
say("\n== mass / energy superpositions (one row for all rules; b3_cost section 6) ==")
ms = b3['mass_superposition']
k0 = next(k for k in ms if k.startswith('Sr'))
say(f"   clock atom: branches differ by {ms[k0]['frac']:.1e} of the mass, field difference {ms[k0]['dU_1m']:.1e} at 1 m; no rule is distinguished or excluded; gravity is measured to ACT per mass branch (redshift).")
R.close()
