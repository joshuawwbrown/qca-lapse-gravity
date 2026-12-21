# Stochastic neighbour push (author's rule D), longer run and gentler gradient so no packet reaches the clip.
# Prediction: mean shift = (1/2)(2 dv g f) t^2  -  g f sigma^2 t^3 / 6,   sigma^2 = 2 dv^2 f (1-f)
#   (second term: heated packets move faster where cells tick faster, so the cloud leaks up-gradient)
#   => the mean displacement turns round at about t = 3/(dv f (1-f)), whatever the gradient.
import numpy as np
rng = np.random.default_rng(3)
def push(g, dv, T, marks, N=20000, fm=0.6):
    f = lambda x: np.clip(fm - g*x, 0.02, 1.0)
    x = np.zeros(N); v = np.zeros(N); acc = np.zeros(N); out = []
    for t in range(1, T+1):
        left = rng.random(N) < f(x-1); right = rng.random(N) < f(x+1)
        v += dv*(left.astype(float) - right)
        acc += (rng.random(N) < f(x))*v
        hop = np.trunc(acc); x += hop; acc -= hop
        if t in marks:
            out.append((t, x.mean(), x.std(), v.mean(), v.std(), np.mean((x < -700) | (x > 1100))))
    return out
g, dv, fm = 0.0005, 0.002, 0.6
s2 = 2*dv*dv*fm*(1-fm)
print(f"g={g}, dv={dv}, f(start)={fm}; predicted turn-round of the mean at t ~ {3/(dv*fm*(1-fm)):.0f} steps")
print("    t    mean shift   noise-free law   law incl. noise term   <v>     v spread   x spread   frac near clip")
for t, xm, xs, vm, vs, fr in push(g, dv, 12000, (1000, 2000, 4000, 6000, 8000, 10000, 12000)):
    clean = 0.5*2*dv*g*fm*t*t
    print(f"{t:6d}  {xm:+9.2f}    {clean:+9.2f}        {clean - g*fm*s2*t**3/6:+9.2f}        {vm:+.4f}  {vs:.4f}   {xs:7.1f}   {fr:.4f}")
