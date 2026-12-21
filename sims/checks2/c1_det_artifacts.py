# Checks on the author's deterministic neighbour-push script (push_det.py):
#  (a) is the +4 shift at zero gradient a start-up phase artifact?
#  (b) is "zero spread" real, or only because all 2000 packets share one start cell and one set of clocks?
#  (c) does the deterministic rule follow the continuum law dv/dt = -2*dv*f'(x), dx/dt = f*v ?
import numpy as np
f0, dv = 0.8, 0.002

def run(g, seed, T=4000, x0=100, sync=False, v0=0.0, L=400, dvv=dv, both=False):
    """One packet per independent lattice (vectorised over 'seed' realisations)."""
    seeds = np.atleast_1d(seed); M = len(seeds)
    rates = np.clip(f0 - g*np.arange(L), 0.05, 1.0)       # cell index = x, as in push_det.py; periodic wrap (only matters for g = 0)
    ph = np.zeros((M, L)) if sync else np.stack([np.random.default_rng(s).random(L) for s in seeds])
    xi = np.full(M, x0); v = np.full(M, v0); acc = np.zeros(M); r = np.arange(M)
    for _ in range(T):
        ph += rates; tk = ph >= 1; ph[tk] -= 1
        v += dvv * (tk[r, (xi-1) % L].astype(float) - tk[r, (xi+1) % L])
        own = tk[r, xi % L]
        if both:
            d = np.where(v >= 0, 1, -1); own = own & tk[r, (xi+d) % L]
        acc += own * v
        hop = np.trunc(acc).astype(int); xi += hop; acc -= hop
    return xi - x0, v

print("(a) zero gradient, v0 = 0, T = 4000, dv = 0.002")
sh, v = run(0.0, [0]);            print(f"   author's seed 0 phases : shift {sh[0]:+d}, final v {v[0]:+.4f}")
sh, v = run(0.0, [0], sync=True); print(f"   all clocks in phase    : shift {sh[0]:+d}, final v {v[0]:+.4f}")
sh, v = run(0.0, np.arange(400))
print(f"   400 phase realisations : mean shift {sh.mean():+.2f}, std {sh.std():.2f}, min {sh.min():+d}, max {sh.max():+d}; "
      f"max possible = dv*f*T = {dv*f0*4000:.1f}")
for d in (0.002, 0.02, 0.2):
    sh, v = run(0.0, np.arange(400), dvv=d)
    print(f"   dv={d}: rms drift speed of a packet 'at rest' = {np.sqrt((sh**2).mean())/4000:.5f} cells/step = {np.sqrt((sh**2).mean())/4000/d:.2f} * dv")

print("(b,c) gradient g = 0.002, v0 = 0, T = 4000")
g = 0.002
sh, v = run(g, [0]);            print(f"   author's seed 0        : shift {sh[0]:+d}, v {v[0]:+.4f}")
sh, v = run(g, [0], sync=True); print(f"   clocks start in phase  : shift {sh[0]:+d}, v {v[0]:+.4f}")
sh, v = run(g, np.arange(400))
print(f"   400 phase realisations : mean shift {sh.mean():+.2f} (std {sh.std():.2f}), mean v {v.mean():+.4f} (std {v.std():.4f})")
# continuum prediction
x, vv = 0.0, 0.0
for _ in range(4000):
    f = f0 - g*(100 + x); vv += 2*dv*g; x += f*vv
print(f"   continuum law          : shift {x:+.2f}, v {vv:+.4f}")
