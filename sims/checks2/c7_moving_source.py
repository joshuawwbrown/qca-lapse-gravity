# Field of a MOVING sink (2D grid): where does the pull point, for a test body abeam of the source at distance d?
#   (a) T deficit obeys diffusion          du/dt   = D lap(u) + S(x - v t)
#   (b) T deficit obeys a wave equation    d2u/dt2 = c^2 lap(u) + S(x - v t)
# Lag angle = angle between the pull (grad u) and the line to the source's present position.  Orbits need ~0.
import numpy as np
from scipy.special import k0, k1
def lap(u): return np.roll(u, 1, 0) + np.roll(u, -1, 0) + np.roll(u, 1, 1) + np.roll(u, -1, 1) - 4*u
def add_src(u, xs, ys, w=2.0, h=10):
    i0, j0 = int(round(xs)), int(round(ys))
    x = np.arange(i0-h, i0+h+1)[:, None]; y = np.arange(j0-h, j0+h+1)[None, :]
    g = np.exp(-((x-xs)**2 + (y-ys)**2)/(2*w*w)); u[i0-h:i0+h+1, j0-h:j0+h+1] += g/g.sum()
def lag(u, xs, ys, d):
    i, j = int(round(xs)), int(round(ys + d))
    gx = (u[i+1, j] - u[i-1, j])/2; gy = (u[i, j+1] - u[i, j-1])/2
    return np.degrees(np.arctan2(-gx, -gy))        # + = pull points behind the source
print("(a) diffusion, D = 0.2 cells^2/step, test distance d = 20 cells")
D, d = 0.2, 20
for v in (0.005, 0.02, 0.05):
    nx, ny = 900, 400; u = np.zeros((nx, ny)); T = 8000; x0 = 650 - v*T
    for t in range(T):
        u += D*lap(u); add_src(u, x0 + v*t, ny/2 - 10)
        u[0, :] = u[-1, :] = 0; u[:, 0] = u[:, -1] = 0
    z = v*d/(2*D)
    print(f"   source speed {v:5.3f}: lag {lag(u, x0 + v*T, ny/2 - 10, d):5.1f} deg;  steady-state formula atan(K0(z)/K1(z)), z = v d/2D = {z:.2f}: {np.degrees(np.arctan(k0(z)/k1(z))):5.1f} deg")
print("(b) wave equation, c = 0.5 cells/step, d = 20 cells")
c = 0.5
for v in (0.1, 0.25):
    n = 1300; u = np.zeros((n, n)); up = np.zeros((n, n)); T = 1150; x0 = n/2 - v*T/2
    for t in range(T):
        un = 2*u - up + c*c*lap(u); add_src(un, x0 + v*t, n/2)
        up, u = u, un
    xs = x0 + v*T
    print(f"   source speed {v/c:.2f} c: lag {lag(u, xs, n/2, d):5.1f} deg;  if the pull pointed at the retarded position it would be {np.degrees(np.arctan(v/c)):.1f} deg (to first order)")
