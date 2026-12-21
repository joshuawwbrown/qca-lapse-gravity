# Token packets on a 2D square lattice of steady cell clocks (rate f = exp(-a/r), unrelated phases), no global clock
# except as a simulation device.  Packet: integer cell, stored velocity (vx, vy), per-axis movement timers that advance
# on the packet's own cell's ticks.
#   rule "ticks" : author's neighbour push - every tick of a neighbour adds dv away from that neighbour
#   rule "levels": on each own tick the cell compares its two neighbours' levels: v -= dv*(ln f(+1) - ln f(-1)) per axis
# Both have the same continuum limit: local acceleration = -2 dv grad(ln f).
import numpy as np
def hash01(ix, iy, m):
    h = (ix*73856093) ^ (iy*19349663) ^ (m*83492791)
    h = (h ^ (h >> 13))*1274126177 & 0xFFFFFFFF
    return ((h ^ (h >> 16)) & 0xFFFFF)/1048576.0
def sim(rule, a, dv, r0, vt, vr, T, M=48, sample=200, phase=True, hyst=False):
    th = 2*np.pi*np.arange(M)/M + 0.1                                  # start points spread round the circle
    px, py = r0*np.cos(th), r0*np.sin(th)
    ix, iy = np.rint(px).astype(np.int64), np.rint(py).astype(np.int64)
    vx = -vt*np.sin(th) + vr*np.cos(th); vy = vt*np.cos(th) + vr*np.sin(th)
    ax, ay = px - ix, py - iy; m = np.arange(M)
    f = lambda i, j: np.exp(-a/np.maximum(np.hypot(i, j), 1.0))
    def ticked(i, j, t):
        ff = f(i, j); p0 = hash01(i, j, m) if phase else 0.0
        return np.floor(p0 + ff*(t+1)) > np.floor(p0 + ff*t)
    rec = []
    for t in range(T):
        own = ticked(ix, iy, t)
        if rule == "ticks":
            vx += dv*(ticked(ix-1, iy, t).astype(float) - ticked(ix+1, iy, t))
            vy += dv*(ticked(ix, iy-1, t).astype(float) - ticked(ix, iy+1, t))
        else:
            vx -= own*dv*(np.log(f(ix+1, iy)) - np.log(f(ix-1, iy)))
            vy -= own*dv*(np.log(f(ix, iy+1)) - np.log(f(ix, iy-1)))
        ax += own*vx; ay += own*vy
        if hyst: hx, hy = np.trunc(ax).astype(np.int64), np.trunc(ay).astype(np.int64)   # author's trunc: timer keeps its fraction on reversal
        else:    hx, hy = np.floor(ax + 0.5).astype(np.int64), np.floor(ay + 0.5).astype(np.int64)  # cell = nearest to accumulated position
        ix += hx; iy += hy; ax -= hx; ay -= hy
        if t % sample == 0:
            x, y = ix + ax, iy + ay; r = np.hypot(x, y)
            L = x*vy - y*vx; E = 0.5*(vx*vx + vy*vy) - 2*dv*a/r
            k = 2*dv*a                                                 # Kepler constant in local time
            ex = (vy*L)/k - x/r; ey = (-vx*L)/k - y/r                  # Laplace-Runge-Lenz (eccentricity) vector
            rec.append((t, r.mean(), r.std(), L.mean(), E.mean(), np.arctan2(ey, ex) - th, np.hypot(ex, ey).mean()))
    return rec
a, dv, r0 = 20.0, 0.002, 100.0
vt = np.sqrt(2*dv*a/r0); f0 = np.exp(-a/r0); period = 2*np.pi*r0/(f0*vt)
print(f"circular orbit, a={a}, r0={r0}, dv={dv}: f={f0:.3f}, local speed {vt:.4f}, period {period:.0f} steps; "
      f"1D drag estimate dv f(1-f)/2 = {dv*f0*(1-f0)/2:.2e}/step -> e-fold {2/(dv*f0*(1-f0)):.0f} steps")
for rule, phase, hyst, nper in (("ticks", True, False, 0.6), ("ticks", False, False, 0.6), ("levels", True, False, 3), ("levels", True, True, 3)):
    rec = sim(rule, a, dv, r0, vt, 0.0, int(nper*period), phase=phase, hyst=hyst)
    print(f"  rule '{rule}'" + ("" if phase else ", all clocks started in phase") + (", trunc timers (hysteresis on reversal)" if hyst else "") + ":")
    for t, rm, rs, L, E, _, _ in rec[::max(1, len(rec)//6)]:
        print(f"     t={t:6d} ({t/period:4.2f} periods)  mean r {rm:7.2f} (spread {rs:5.2f})   L/L0 {L/(r0*vt):6.3f}   E/|E0| {E/(dv*a/r0):+7.3f}")

print("eccentric orbit, 'levels' rule at the strength relativity requires (2 dv = c^2 = 1): a = 1, r_p = 70, e = 0.3")
a, dv, rp, e = 1.0, 0.5, 70.0, 0.3
vt = np.sqrt(a*(1+e)/rp); sma = rp/(1-e); per = 2*np.pi*np.sqrt(sma**3/a); p = sma*(1-e*e)
rec = sim("levels", a, dv, rp, vt, 0.0, int(10*per), M=24, sample=int(per/40))
ang = np.unwrap(np.array([r[5] for r in rec]), axis=0); t = np.array([r[0] for r in rec])
slope = np.array([np.polyfit(t, ang[:, j], 1)[0] for j in range(ang.shape[1])])*per
print(f"   period ~{per:.0f} ticks, p = {p:.0f} cells; apsidal advance per orbit over 24 orbit orientations: "
      f"mean {slope.mean():+.4f} rad, spread {slope.std():.4f}; GR 6 pi a/p = {6*np.pi*a/p:.4f} rad; eccentricity start {rec[0][6]:.3f} end {rec[-1][6]:.3f}")
