# Continuum limit of the push rule in 2D, units c = 1 (one cell per own tick), push strength set so that a packet
# at rest falls at -grad(ln f) in local units (2*dv = 1; see report).  Compared with the geodesic of
# ds^2 = -f^2 dt^2 + f^-2 dx^2 (the v1 target that gave 4 GM/c^2 b and 1.001 x GR perihelion with f = exp(-a/r)).
import numpy as np
from scipy.integrate import solve_ivp
def fgrad(kind, x, y, a):
    r = np.hypot(x, y)
    if kind == "exp": f = np.exp(-a/r); df = f*a/r**2
    else:             f = 1 - a/r;      df = a/r**2
    return f, df*x/r, df*y/r
def push_rhs(kind, hop, a):       # hop = 1: one-funded (dx/dt = f v), hop = 2: both-funded (dx/dt = f^2 v)
    def rhs(t, u):
        x, y, vx, vy = u; f, gx, gy = fgrad(kind, x, y, a)
        return [f**hop*vx, f**hop*vy, -gx, -gy]              # kicks arrive at the neighbours' tick rates
    return rhs
def geo_rhs(kind, a):
    def rhs(t, u):
        x, y, px, py = u; f, gx, gy = fgrad(kind, x, y, a)
        p2 = px*px + py*py; H = np.sqrt(f**4*p2 + f**2); dHdf = (4*f**3*p2 + 2*f)/(2*H)
        return [f**4*px/H, f**4*py/H, -dHdf*gx, -dHdf*gy]
    return rhs
def advance(rhs, a=1.0, rp=3000.0, e=0.3, norb=6):
    v = np.sqrt(a*(1+e)/rp); T = 2*np.pi*np.sqrt((rp/(1-e))**3/a)
    ev = lambda t, u: u[0]*u[2] + u[1]*u[3]
    ev.direction = 1
    sol = solve_ivp(rhs, [0, (norb+0.3)*T*1.1], [rp, 0, 0, v], events=ev, rtol=1e-12, atol=1e-12, method="DOP853")
    te = sol.t_events[0]; ye = sol.y_events[0][te > 0.1*T]
    ang = np.unwrap(np.arctan2(ye[:, 1], ye[:, 0]))
    r = np.hypot(sol.y[0], sol.y[1]); p = 2*r.min()*r.max()/(r.min()+r.max())
    return ang[-1]/len(ang), 6*np.pi*a/p
print("perihelion advance per orbit, as a multiple of GR's 6 pi a / p   (a = 1, r_p = 3000, e = 0.3)")
for kind in ("exp", "lin"):
    lab = "f = exp(-a/r)" if kind == "exp" else "f = 1 - a/r  "
    for hop in (1, 2):
        per, gr = advance(push_rhs(kind, hop, 1.0))
        print(f"   {lab}  neighbour push, hop speed f^{hop} * v : {per/gr:+.4f}")
    per, gr = advance(geo_rhs(kind, 1.0)); print(f"   {lab}  geodesic (momentum kick E(1+v^2))  : {per/gr:+.4f}")

print("light deflection * b / a for a token photon (direction + fixed local speed), b = 1000 a, f = exp(-a/r)")
def deflect(weight, hop, a=1.0, b=1000.0):
    def rhs(s, u):
        x, y, nx, ny = u; f, gx, gy = fgrad("exp", x, y, a)
        gd = gx*nx + gy*ny
        return [f**hop*nx, f**hop*ny, -weight*(gx - gd*nx), -weight*(gy - gd*ny)]   # sideways kick turns the heading
    sol = solve_ivp(rhs, [0, 4.2e6], [-2e6, b, 1, 0], rtol=1e-11, atol=1e-13, method="DOP853")
    return -np.arctan2(sol.y[3, -1], sol.y[2, -1])*b/a
print(f"   same kick as a packet at rest, hop speed f   : {deflect(1, 1):.4f}")
print(f"   same kick as a packet at rest, hop speed f^2 : {deflect(1, 2):.4f}")
print(f"   kick weighted (1+v^2) = 2,     hop speed f^2 : {deflect(2, 2):.4f}     (GR and observation: 4)")

print("radial fall from rest at infinity: local speed where the push law reaches c")
print(f"   push: v^2 = -2 ln f  -> v = 1 at f = {np.exp(-0.5):.3f};  geodesic: v = sqrt(1 - f^2) = {np.sqrt(1-np.exp(-1)):.3f} there, never 1")
