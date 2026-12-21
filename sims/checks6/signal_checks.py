"""Checks for the gravity-signalling design problem.  Sections:
 A  signal size for realistic superposed masses and meters
 B  toy two-site model: Bob's statistics under four sourcing rules (exact enumeration)
 C  additive state-independent noise: trials needed to see the variance change (Monte Carlo)
 D  burn-record sourcing: exact no-signalling + collapse-rate / noise trade-off
"""
import numpy as np, itertools, math
G=6.674e-11; c=2.998e8; hbar=1.0546e-34; lP=1.616e-35; mP=2.176e-8; amu=1.6605e-27
rng=np.random.default_rng(1)

print("== A. signal size ==")
def row(name,m,d,D):
    dg=G*m/(2*d*d)            # change in g at the meter: m/2 -> 0 or m
    T=D/c                     # window in which detection would be faster than light
    dx=0.5*dg*T*T             # displacement of a free test mass in that window
    for M in (1e-3,1.0):
        sql=math.sqrt(hbar*T/M)   # free-mass standard quantum limit on position over T
        print(f"  {name:34s} m={m:.1e}kg d={d:.0e}m D={D:.0e}m: dg={dg:.2e} m/s2, window={T:.1e}s, dx={dx:.1e}m = {dx/lP:.1e} l_P; SQL(M={M:g}kg)={sql:.1e}m, dx/SQL={dx/sql:.1e}")
    return dg
row("25 kDa molecule (largest interfered)",25000*amu,1e-6,1.0)
row("25 kDa molecule, far arms",25000*amu,1e-6,3e5)
row("1e-14 kg (proposed BMV mass)",1e-14,1e-4,1.0)
row("Planck mass",mP,1e-3,1.0)
row("90 mg (smallest source measured)",9e-5,3e-3,1.0)
print("  identity check: dx/l_P = (m/m_P)(D/2d)^2 ->", (25000*amu/mP)*(1.0/2e-6)**2)

print("\n== B. toy model: one mass, |A>+|B>; Bob reads gravity at B before light from A arrives ==")
# Bob's reading g in units of m.  Alice either measures at A (prob 1/2 each outcome) or not.
def bob_dist(rule, alice_measures):
    if rule=='instant mean-field':   # semiclassical + collapse (the model as it stands)
        return {0.0:.5,1.0:.5} if alice_measures else {0.5:1.0}
    if rule=='lazy (retarded ledger)':   # B copy keeps its share until news arrives at c
        return {0.5:1.0}
    if rule=='per-branch (quantum field)':  # meter entangles; Bob sees 0 or 1 w.p. 1/2 either way
        return {0.0:.5,1.0:.5}
for r in ('instant mean-field','lazy (retarded ledger)','per-branch (quantum field)'):
    a,b=bob_dist(r,True),bob_dist(r,False)
    tv=0.5*sum(abs(a.get(k,0)-b.get(k,0)) for k in set(a)|set(b))
    print(f"  {r:28s}: total-variation distance between Bob's statistics (Alice measures vs not) = {tv:.2f}")
# entangled-pair version (Gisin): Bob's mass at L/R entangled with Alice's qubit; Alice picks basis
print("  Gisin version (basis choice), instant mean-field: Z basis -> Bob's field (1,0) or (0,1); X basis -> (1/2,1/2): TV=1.00")
print("  same with lazy ledger: field (1/2,1/2) for both until news arrives: TV=0.00")

print("\n== C. additive, state-independent Gaussian noise on the instant mean-field rule ==")
# unsettled: g = 1/2 + noise ; settled: g = (0 or 1) + noise.  Means equal, variances differ by 1/4.
def trials_needed(sig, z=3):   # N such that the variance excess 1/4 is a z-sigma effect
    # var of sample variance ~ 2 s^4 / N  (Gaussian; mixture correction small for sig>>1/2)
    return 2*z*z*(sig**2+0.25)**2/0.25**2
for sig in (0.1,1,10,100):
    N=int(trials_needed(sig)); n_rep=200 if N<2e6 else 0
    det=None
    if n_rep and N*n_rep<=4e8:
        a=np.var(0.5+sig*rng.standard_normal((n_rep,N)),axis=1)
        b=np.var(rng.integers(0,2,(n_rep,N))+sig*rng.standard_normal((n_rep,N)),axis=1)
        thr=sig**2+0.125
        det=(np.mean(a<thr)+np.mean(b>thr))/2
    print(f"  noise sigma = {sig:6.1f} x (signal m): trials for 3-sigma ~ {trials_needed(sig):.2e}" + (f"; MC correct-ID rate at that N = {det:.3f}" if det is not None else "; (MC skipped, N too large)"))
print("  -> scales as (sigma/signal)^4; never infinite: additive noise slows the channel, does not close it")

print("\n== D. burn-record sourcing (gravity = record of discrete T burns; each burn conditions the table) ==")
# Each tick the cell at B clicks with prob b + e*n_B (n_B = 0/1 occupation).  Kraus ops diagonal in n_B.
b,e,N=0.3,0.05,12
def record_dist(pB):   # exact distribution of the number of clicks at B in N ticks for P(n_B=1)=pB
    from math import comb
    return np.array([pB*comb(N,k)*(b+e)**k*(1-b-e)**(N-k)+(1-pB)*comb(N,k)*b**k*(1-b)**(N-k) for k in range(N+1)])
unsettled=record_dist(0.5)                         # Alice does nothing: amplitudes 1/sqrt2 each
settled=0.5*record_dist(1.0)+0.5*record_dist(0.0)   # Alice measured first: B copy whole or gone
print(f"  max |P_unsettled(record) - P_settled(record)| over all click counts = {np.max(abs(unsettled-settled)):.1e}  (exact, N={N})")
# full sequence-level check with explicit state update (not just counts)
def seq_prob(seq, amp2B):     # joint prob of click sequence at B, propagating the conditional state
    p=amp2B; tot=1.0
    for s in seq:
        pc=b+e*p; pr=pc if s else 1-pc; tot*=pr
        p=p*((b+e) if s else (1-b-e))/pr      # Bayes update of |amp_B|^2 (the board entry)
    return tot
mx=0
for seq in itertools.product((0,1),repeat=10):
    mx=max(mx,abs(seq_prob(seq,0.5)-0.5*seq_prob(seq,1.0)-0.5*seq_prob(seq,0.0)))
print(f"  same at the level of full click sequences with explicit table updates (2^10 sequences): max diff = {mx:.1e}")
# contrast: same clicks sourced from the share, but NOT conditioning the table (no back-action)
def seq_prob_nb(seq,p): 
    pc=b+e*p; return np.prod([pc if s else 1-pc for s in seq])
mx=max(abs(seq_prob_nb(s,0.5)-0.5*seq_prob_nb(s,1.0)-0.5*seq_prob_nb(s,0.0)) for s in itertools.product((0,1),repeat=10))
print(f"  without back-action on the table (shot noise only): max diff = {mx:.1e}  -> still signals")
# trade-off: collapse rate vs record noise.  Continuous limit: dy = n dt + sigma dW, coherence decays at Gamma = 1/(8 sigma^2)
print("  trade-off, exact for the Bernoulli record: coherence decay per tick (Bhattacharyya coefficient) vs record noise")
for (b_,e_) in ((0.3,0.02),(0.1,0.02),(0.3,0.05)):
    t=400; M=200000
    # coherence factor per tick = sum over outcomes sqrt(P(s|1)P(s|0))  (exact, Bhattacharyya coefficient)
    bc=math.sqrt((b_+e_)*b_)+math.sqrt((1-b_-e_)*(1-b_))
    sigma2=b_*(1-b_)/e_**2            # noise variance of a one-tick estimate of n_B  (ticks)
    print(f"    b={b_}, e={e_}: exact decay rate per tick = {-math.log(bc):.3e};  1/(8 sigma^2) = {1/(8*sigma2):.3e};  product Gamma*sigma^2 = {-math.log(bc)*sigma2:.4f} (continuum value 1/8)")
print("  physical form: S_g >= g0^2/(8 Gamma), g0 = G m/d^2: over times shorter than the coherence time 1/Gamma the")
print("  record noise on one object's field must be at least ~ its own field (rms over time T: g0*sqrt(1/(8 Gamma T)))")
m=25000*amu; d=1e-6; g0=G*m/d**2
for tau in (1e-2,):
    print(f"    25 kDa molecule coherent for >= {tau}s, meter at 1 um: required noise amplitude >= {g0*math.sqrt(tau/8):.1e} m/s2/sqrt(Hz)  (LISA Pathfinder floor ~2e-15)")
# pure shot noise (b=0): every burn localises -> collapse rate = burn rate
print("  pure shot noise (no background): first burn at a site settles the question, so collapse rate = burn rate per object;")
print(f"    Compton rate of a nucleon mc^2/h = {amu*c*c/(2*math.pi*hbar):.1e}/s  vs  interferometry needing << ~1e2/s for 25 kDa -> burns that inform must be < ~{100/25000:.0e}/s per nucleon")
