# Is the ~2 deg residual lag in the wave case of c7 a switch-on transient?  Record the lag during one run.
import numpy as np
exec(open('../checks2/c7_moving_source.py').read().split('print("(a)')[0])
c, v, d, n, T = 0.5, 0.25, 20, 1300, 1150
u = np.zeros((n, n)); up = np.zeros((n, n)); x0 = n/2 - v*T/2
for t in range(T):
    un = 2*u - up + c*c*lap(u); add_src(un, x0 + v*t, n/2)
    up, u = u, un
    if (t+1) in (100, 200, 400, 800, 1150):
        xs = x0 + v*(t+1)
        print(f"t={t+1:5d}: lag {lag(u, xs, n/2, d):5.2f} deg; same at d=40: {lag(u, xs, n/2, 40):5.2f} deg")
