# (1) Is the drag of c2 an artifact of the global step?  Event-driven version: every cell is a steady clock with
#     period 1/f and its own phase, continuous time, no global step.  Packet hops on its own cell's tick when the
#     accumulated timer passes 1.  Predicted loss: half a kick per cell crossed (the cell behind has just ticked).
# (2) Inbox semantics for light (k = 1): packet leaves on its cell's tick, is processed at the target's NEXT tick.
#     Does speed scale as f (sum of waits) or f^2 (coincidence)?
import numpy as np
rng = np.random.default_rng(7)
def conttime(f, v0, dv, nticks, M=2000, L=4096):
    phi = rng.random((M, L)); r = np.arange(M)
    x = np.full(M, L//2); t = rng.random(M)/f; v = np.full(M, float(v0)); acc = np.zeros(M); hops = np.zeros(M)
    for _ in range(nticks):
        tn = (np.floor(f*t - phi[r, x]) + 1 + phi[r, x])/f            # next tick of own cell
        nl = np.floor(f*tn - phi[r, x-1]) - np.floor(f*t - phi[r, x-1])   # left-neighbour ticks in (t, tn]
        nr = np.floor(f*tn - phi[r, x+1]) - np.floor(f*t - phi[r, x+1])
        v += dv*(nl - nr); t = tn
        acc += v; h = np.trunc(acc).astype(int); x += h; acc -= h; hops += h
    return v, hops
print("(1) continuous time, uniform f, unrelated clock phases, dv = 0.002")
for f in (0.5, 1.0):
    for v0 in (0.1, 0.3):
        v, h = conttime(f, v0, 0.002, 3000)
        print(f"   f={f} v0={v0}: <v>/v0 after 3000 own ticks = {v.mean()/v0:.3f}; kicks lost per cell crossed = {(v0 - v.mean())/0.002/h.mean():.3f} (predicted 0.5); v spread {v.std():.4f}")
v, h = conttime(1.0, 0.0, 0.002, 3000)
print(f"   at rest: <v> = {v.mean():+.5f}, v spread {v.std():.5f}  (kick quantum {0.002})")

def light_inbox(f, det, M=4000, ncell=400, wait_extra=False):
    # time for a k=1 packet to cross ncell cells; cell clocks steady (det) or Poisson (not det), rate f
    t = np.zeros(M)
    for c in range(ncell):
        if det:
            ph = rng.random(M)
            t = (np.floor(f*t - ph) + 1 + ph)/f                      # target's next tick after arrival in inbox
        else:
            t = t + rng.exponential(1/f, M)
    return ncell/t.mean()
def light_coinc(f, M=4000, T=4000):
    x = np.zeros(M)
    for _ in range(T):
        x += (rng.random(M) < f) & (rng.random(M) < f)
    return x.mean()/T
print("(2) light speed (cells per unit global time) vs cell tick rate f")
print("     f     inbox, steady clocks   inbox, random clocks   coincidence (both tick in one step)    f      f^2")
for f in (1.0, 0.8, 0.6, 0.4):
    print(f"   {f:4.2f}        {light_inbox(f, True):6.3f}                {light_inbox(f, False):6.3f}                 {light_coinc(f):6.3f}                      {f:5.3f}  {f*f:5.3f}")
