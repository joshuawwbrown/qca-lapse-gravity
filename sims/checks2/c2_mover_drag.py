# Does neighbour push leave a moving packet alone in a UNIFORM tick-rate field?  (first law / drag / heating)
# Deterministic steady clocks with unrelated phases (no central clock), and stochastic clocks.
import numpy as np
def run(f, v0, dv, T, M=600, L=512, det=True, both=False, sync=False, seed=0):
    rng = np.random.default_rng(seed)
    ph = np.zeros((M, L)) if sync else rng.random((M, L))
    xi = np.full(M, L//2); v = np.full(M, float(v0)); acc = np.zeros(M); r = np.arange(M); hops = np.zeros(M)
    for _ in range(T):
        if det:
            ph += f; tk = ph >= 1; ph[tk] -= 1
            tl, tr, own = tk[r, (xi-1) % L], tk[r, (xi+1) % L], tk[r, xi % L]
            tgt = tr if v0 >= 0 else tl
        else:
            tl, tr, own = (rng.random(M) < f for _ in range(3)); tgt = tr
        v += dv * (tl.astype(float) - tr)
        if both: own = own & tgt
        acc += own * v
        hop = np.trunc(acc).astype(int); xi += hop; acc -= hop; hops += hop
    return v, hops

dv, T = 0.002, 4000
print("uniform f, deterministic clocks with random phases, hop on own tick (author's rule); dv=0.002, T=4000")
print("   f     v0    <v>/v0   fitted drag rate    predicted dv*f*(1-f)/2    v spread")
for f in (0.5, 0.8, 0.95, 1.0):
    for v0 in (0.05, 0.3):
        v, h = run(f, v0, dv, T)
        gam = -np.log(v.mean()/v0)/T
        print(f"  {f:4.2f}  {v0:4.2f}  {v.mean()/v0:6.3f}   {gam:10.3e}          {dv*f*(1-f)/2:10.3e}           {v.std():.4f}")
print("same, but all clocks in phase (a global clock):")
v, h = run(0.8, 0.3, dv, T, sync=True); print(f"   f=0.8 v0=0.3: <v>/v0 = {v.mean()/0.3:.4f}, spread {v.std():.5f}")
print("same, with the both-funded hop rule (hop lands only if target ticks in that step):")
for f in (0.5, 0.8):
    v, h = run(f, 0.3, dv, T, both=True)
    print(f"   f={f} v0=0.3: <v>/v0 = {v.mean()/0.3:.3f}, drag rate {-np.log(v.mean()/0.3)/T:.3e}, spread {v.std():.4f}, mean speed {h.mean()/T:.4f} (f^2*v0 = {f*f*0.3:.4f})")
print("drag per hop: kicks lost per cell crossed, vs (1-f)/2")
for f in (0.5, 0.8):
    v, h = run(f, 0.3, dv, 2000)
    print(f"   f={f}: (v0-<v>)/dv/<hops> = {(0.3-v.mean())/dv/h.mean():.3f}   (1-f)/2 = {(1-f)/2:.3f}")
print("stochastic clocks (independent Bernoulli ticks), uniform f=0.8:")
for v0 in (0.0, 0.3):
    v, h = run(0.8, v0, dv, T, det=False, M=4000)
    print(f"   v0={v0}: <v> = {v.mean():+.4f}, spread {v.std():.4f}; predicted spread dv*sqrt(2f(1-f)T) = {dv*np.sqrt(2*0.8*0.2*T):.4f}")
print("scaling with dv (deterministic, f=0.8, v0=0.3, T=1000): drag rate / dv")
for d in (0.0005, 0.002, 0.008):
    v, h = run(0.8, 0.3, d, 1000)
    print(f"   dv={d}: drag rate {-np.log(v.mean()/0.3)/1000:.3e}  => rate/dv = {-np.log(v.mean()/0.3)/1000/d:.4f}  (f(1-f)/2 = {0.8*0.2/2:.4f})")
