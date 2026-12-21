"""Section E: the author's stream scenario (Alice 100 ly, Bob 50 ly, right angles; Bob acts first)."""
import numpy as np, math
rng=np.random.default_rng(2)
LA,LB=100.0,50.0
sep=math.hypot(LA,LB)
print(f"Alice-Bob distance = {sep:.1f} ly; light from Bob's act needs {sep:.1f} yr to reach Alice;")
print(f"the partner copy reaches Alice {LA-LB:.0f} yr after Bob's act (stream at ~c) -> interval is spacelike, lead = {sep-(LA-LB):.1f} yr")
print(f"at the moment Bob acts, Alice-branch copies are {LB:.0f} ly out on her arm, {math.hypot(LB,LB):.1f} ly from Bob")
# Alice's local gravity meter integrates N copies passing it.  mass in units of m.
N=10000; R=4000
# (1) quantum-gravity (per-branch): meter reads whole-or-nothing whatever Bob does
qg_meas=rng.binomial(N,0.5,R); qg_not=rng.binomial(N,0.5,R)
# (2) mean-field + instant settlement (semiclassical+collapse; the model as it stands)
mf_meas=rng.binomial(N,0.5,R).astype(float); mf_not=np.full(R,N/2.0)
# (3) burn-record fix: record noise already carries the whole-or-nothing spread (statistically)
print(f"N={N} copies per reading, {R} readings; mean, sd of mass seen by Alice's meter:")
for name,a,b in (("per-branch (quantum gravity)",qg_meas,qg_not),("mean-field + instant settlement",mf_meas,mf_not)):
    print(f"  {name:32s} Bob measures: {a.mean():8.1f} +- {a.std():5.1f}   Bob steps out: {b.mean():8.1f} +- {b.std():5.1f}")
print(f"  expected sd when settled = sqrt(N)/2 = {math.sqrt(N)/2:.1f}; mean never changes, only the spread")
# particle counter at Alice (no gravity): arrival statistics, any theory incl. the model's board
print(f"  particle counter at Alice: clicks/N = {rng.binomial(N,0.5)/N:.3f} (Bob measures) vs {rng.binomial(N,0.5)/N:.3f} (Bob steps out): same law, Binomial(N,1/2)")
