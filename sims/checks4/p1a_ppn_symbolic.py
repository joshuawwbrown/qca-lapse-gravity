# Part 1a.  PPN parameters of the substrate model, derived symbolically (units G = c = 1).
#
# Continuum reading of the rules (stated in the report):
#   * T layer, undamped:  dn/dt = -div j - s ,  dj/dt = -c^2 grad n .  With N = time-integral of the level deficit,
#     j = -c^2 grad N and  box N = s : the potential is the cell's running tally N, phi = N/N0 = -(retarded sum of sinks)/r.
#   * funding fraction f = F(phi); clock rate ~ f; both-funded hop ~ f^2  =>  in the substrate frame matter sees
#         ds^2 = -f^2 dt^2 + f^-2 dx^2 ,   g_0i = 0          (no vector potential: the T current is a pure gradient)
#   * nudge E(1+v^2/c^2) x current, kappa = c^2  ==  Hamilton's equations of that metric (H = f sqrt(m^2 + f^2 P^2)).
#   * sink of a cell per unit global time = (energy held) x weights; parametrised as
#         sigma = rho* (1 + k1 v^2 + k2 U + k3 Pi + k4 p/rho)
#     v3 as stated ("total energy held, per unit global time"):   k1 = 1/2, k2 = 0,  k3 = 1, k4 = 0
#     variational ("action = reaction") sink E(1+v^2/c^2) x f :   k1 = 3/2, k2 = -1, k3 = 1, k4 = 3
import sympy as sp

U, w, m, r = sp.symbols('U w m r', positive=True)
print("A. static field: g00 = -F(phi)^2, gij = F(phi)^-2 delta_ij, phi = -U;  PPN: g00 = -1 + 2U - 2 beta U^2, gij = 1 + 2 gamma U")
for name, F in (("F = exp(phi)      ", sp.exp(-U)), ("F = 1 + phi       ", 1 - U), ("F = 1/(1 - phi)   ", 1/(1 + U))):
    g00 = sp.series(-F**2, U, 0, 4).removeO(); gij = sp.series(F**-2, U, 0, 3).removeO()
    beta = -g00.coeff(U, 2)/2; gamma = gij.coeff(U, 1)/2
    print(f"   {name}: g00 = {sp.expand(g00)},  gamma = {gamma}, beta = {beta}, perihelion factor (2+2gamma-beta)/3 = {sp.nsimplify((2 + 2*gamma - beta)/3)}")
g00e = sp.series(-sp.exp(-2*U), U, 0, 4).removeO()
iso = sp.series(-((1 - U/2)/(1 + U/2))**2, U, 0, 4).removeO()
print(f"   third order (2PN): exp map {g00e.coeff(U,3)} U^3,  Schwarzschild (isotropic) {iso.coeff(U,3)} U^3  -> differ only beyond present solar-system accuracy")

print("\nB. time-dependent sources.  phi = -(retarded sink sum)/r = -U_sigma + (1/2) chi_,tt ;  g00 = -exp(2 phi) = -1 + 2 U_sigma - 2 U^2 - chi_,tt")
print("   gauge shift t -> t - (1/2) chi_,t removes chi_,tt from g00 and leaves g0i = +(1/2) chi_,ti = (1/2)(V_i - W_i)")
al1, al2, al3, z1, z2, z3, z4, xi, k1, k2, k3, k4, ga, be = sp.symbols('alpha1 alpha2 alpha3 zeta1 zeta2 zeta3 zeta4 xi k1 k2 k3 k4 gamma beta')
# model metric in terms of rho (rest density): U* = U + Phi1/2 + 3 gamma Phi2
model = dict(Phi1=1 + 2*k1, Phi2=6 + 2*k2, Phi3=2*k3, Phi4=2*k4, A=0, V=sp.Rational(1, 2), W=-sp.Rational(1, 2), PhiW=0)
ppn = dict(Phi1=2*ga + 2 + al3 + z1 - 2*xi, Phi2=2*(3*ga - 2*be + 1 + z2 + xi), Phi3=2*(1 + z3), Phi4=2*(3*ga + 3*z4 - 2*xi),
           A=-(z1 - 2*xi), V=-(4*ga + 3 + al1 - al2 + z1 - 2*xi)/2, W=-(1 + al2 - z1 + 2*xi)/2, PhiW=-2*xi)
sol = sp.solve([sp.Eq(ppn[q].subs({ga: 1, be: 1}), model[q]) for q in model], [al1, al2, al3, z1, z2, z3, z4, xi], dict=True)[0]
print("   matching to Will's standard PPN metric (gamma = beta = 1):")
for q in (al1, al2, al3, xi, z1, z2, z3, z4): print(f"      {q} = {sol[q]}")
eta = lambda s: 4*1 - 1 - 3 - sp.Rational(10, 3)*s[xi] - s[al1] + sp.Rational(2, 3)*s[al2] - sp.Rational(2, 3)*s[z1] - sp.Rational(1, 3)*s[z2]
cases = {"v3 as stated (energy held, per global time)     ": {k1: sp.Rational(1, 2), k2: 0, k3: 1, k4: 0},
         "energy held, per funded tick (x f)              ": {k1: sp.Rational(1, 2), k2: -1, k3: 1, k4: 0},
         "variational sink E(1+v^2/c^2) x f               ": {k1: sp.Rational(3, 2), k2: -1, k3: 1, k4: 3}}
for name, kk in cases.items():
    s = {q: sp.nsimplify(sol[q].subs(kk)) for q in sol}
    print(f"   {name}: alpha1 {s[al1]}, alpha2 {s[al2]}, alpha3 {s[al3]}, zeta1 {s[z1]}, zeta2 {s[z2]}, zeta3 {s[z3]}, zeta4 {s[z4]}, xi {s[xi]};"
          f"  Nordtvedt eta = {eta(s)};  check 6 zeta4 = 3 alpha3 + 2 zeta1 - 3 zeta3: {sp.simplify(6*s[z4] - 3*s[al3] - 2*s[z1] + 3*s[z3]) == 0}")
print("   frame-dragging coefficient (1/2)(1 + gamma + alpha1/4):", sp.Rational(1, 2)*(1 + 1 + sp.Rational(-8, 4)), " (GR: 1)")

print("\nC. independent route: exact field of a mass moving at w through the substrate, boosted to the mass's rest frame")
xp, yp, zp = sp.symbols('x y z', real=True)      # rest-frame coordinates of the mass
gam = 1/sp.sqrt(1 - w**2); rp = sp.sqrt(xp**2 + yp**2 + zp**2)
def boosted(S, tally):
    phi = -S*gam/rp                              # scalar Lienard-Wiechert: -S/R*, R* = r'/gamma
    gtt, gxx = -sp.exp(2*phi), sp.exp(-2*phi)
    gtx = -4*S*gam*w/rp if tally else 0          # optional vector tally sourced by 4 x momentum
    g00 = gam**2*(gtt + 2*w*gtx + w**2*gxx)
    g0x = gam**2*(w*gtt + (1 + w**2)*gtx + w*gxx)
    lin = lambda e: sp.expand(sp.series(sp.series(e, m, 0, 2).removeO(), w, 0, 3).removeO())
    return lin(g00), lin(g0x)
Upt = m/rp
for name, S, tally in (("v3 as stated: sink = gamma m (energy), no vector tally          ", m*gam, False),
                       ("variational sink gamma m (1 + w^2), no vector tally             ", m*gam*(1 + w**2), False),
                       ("variational sink + vector tally (current sourced by 4 x momentum)", m*gam*(1 + w**2), True)):
    g00, g0x = boosted(S, tally)
    c_w2 = sp.simplify(sp.expand(g00 + 1 - 2*Upt).coeff(w, 2)/Upt)        # PPN: -(alpha1 - alpha2 - alpha3) w^2 U - alpha2 w^i w^j U_ij
    c_0x = sp.simplify(sp.expand(g0x).coeff(w, 1)/Upt)                      # PPN curl part: -(alpha1/2) w U
    a1 = -2*c_0x; a2 = 0                                         # g00 is isotropic in r' -> no w^i w^j U_ij term -> alpha2 = 0
    a3 = a1 - a2 + c_w2
    print(f"   {name}: g00 = -1 + 2U(1 + {c_w2/2} w^2) [isotropic], g0x = {c_0x} w U  ->  alpha1 = {a1}, alpha2 = {a2}, alpha3 = {a3}")
print("   (same values as route B.)  The whole 1PN difference from GR is the missing gravitomagnetic term: Delta L = 4 sum m_a m_b v_a.v_b / r_ab")
