# Part 3 analysis: what does a detector made of matter feel far from the source?  The gauge-independent quantity is the
# tidal tensor E_ij = R_0i0j = -(1/2)(d_t^2 h_ij + d_i d_j h_00 - d_t d_i h_0j - d_t d_j h_0i), h = hb - (1/2) eta tr(hb).
# It is split into the six polarisation classes of a wave travelling along n: plus, cross (the two GR has), breathing,
# longitudinal, vector-x, vector-y.  Three readings of the same lattice run (p3_lattice.c):
#   H: ten tallies (scalar + 3 link + 6 shape), all coupled to matter through the metric
#   S: the scalar tally alone, read as the model does now (clock rate f, hop rate f^2)
#   Q: a traceless shape tensor alone (5 free components per cell), read as the spatial metric
import numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
f = open('../checks4/out3_probes.bin', 'rb'); npb, steps = np.fromfile(f, np.int32, 2); pr = np.fromfile(f, np.int32, 36).reshape(12, 3)
d = np.fromfile(f).reshape(steps, npb, 10, 3, 3, 3); dt, om, W, t_ramp = 0.5, 0.3, 3.0, 40.0
t = (np.arange(steps) + 1 - 4)*dt
ix = [[4, 5, 6], [5, 7, 8], [6, 8, 9]]
def tidal(blk, mode):
    """blk: [steps, 10, 3,3,3] -> E_ij(t) at the centre cell, steps 1..-2"""
    hb = blk.copy()
    if mode == 'S': hb[:, 1:] = 0
    tr = hb[:, 4] + hb[:, 7] + hb[:, 9]
    if mode == 'Q':
        h00 = np.zeros_like(tr); h0 = [np.zeros_like(tr)]*3; hij = [[hb[:, ix[a][b]] - (tr/3 if a == b else 0) for b in range(3)] for a in range(3)]
    else:
        h00 = 0.5*(hb[:, 0] + tr); h0 = [-hb[:, 1], -hb[:, 2], -hb[:, 3]]
        hij = [[hb[:, ix[a][b]] - (0.5*(-hb[:, 0] + tr) if a == b else 0) for b in range(3)] for a in range(3)]
    c = (1, 1, 1)
    def dd_t(F): return (F[2:] - 2*F[1:-1] + F[:-2])/dt**2
    def d_t(F): return (F[2:] - F[:-2])/(2*dt)
    def d_i(F, a): s = [slice(None), 1, 1, 1]; s2 = list(s); s[1 + a] = 2; s2[1 + a] = 0; return (F[tuple(s)] - F[tuple(s2)])/2
    def d_ij(F, a, b):
        if a == b: s0 = [slice(None), 1, 1, 1]; sp = list(s0); sm = list(s0); sp[1 + a] = 2; sm[1 + a] = 0; return F[tuple(sp)] - 2*F[tuple(s0)] + F[tuple(sm)]
        out = 0
        for sa in (0, 2):
            for sb in (0, 2):
                s = [slice(None), 1, 1, 1]; s[1 + a] = sa; s[1 + b] = sb; out = out + (1 if sa == sb else -1)*F[tuple(s)]
        return out/4
    E = np.zeros((steps - 2, 3, 3))
    for a in range(3):
        for b in range(3):
            E[:, a, b] = -0.5*(dd_t(hij[a][b][:, 1, 1, 1]) + d_ij(h00, a, b)[1:-1] - d_t(d_i(h0[b], a)) - d_t(d_i(h0[a], b)))
    return E
def classes(E, n):
    a = np.cross(n, [0.3, -0.5, 0.8]); p = a/np.linalg.norm(a); q = np.cross(n, p)
    c = dict(plus=0.5*(np.einsum('tij,i,j', E, p, p) - np.einsum('tij,i,j', E, q, q)), cross=np.einsum('tij,i,j', E, p, q),
             breathing=0.5*(np.einsum('tij,i,j', E, p, p) + np.einsum('tij,i,j', E, q, q)), longitudinal=np.einsum('tij,i,j', E, n, n),
             vector_x=np.einsum('tij,i,j', E, p, n), vector_y=np.einsum('tij,i,j', E, q, n))
    return c, p, q
wgt = dict(plus=2, cross=2, breathing=2, longitudinal=1, vector_x=2, vector_y=2)
# complex source amplitudes: M_ij(t) = Re[m_ij exp(-i om t)]
A, B, C, D_, E_ = 1.0, 0.8, 0.6, 0.5, 0.7; iso = B*np.exp(-0.7j)
m = np.array([[A + iso, 1j*A, D_*np.exp(-1.1j)], [1j*A, -A + iso, 1j*E_*np.exp(-2.0j)], [D_*np.exp(-1.1j), 1j*E_*np.exp(-2.0j), 1j*C + iso]])
g1 = np.exp(-np.arange(-30, 31)**2/(2*W*W)); VG = g1.sum()**3
tm = t[1:-1]
print("far-field tidal tensor: share of its mean square in each polarisation class (window: source fully on, before wall echoes)")
print("probe (cells)      r    reading |   plus   cross | breathing  longit.  vector | not transverse-traceless")
store = {}
for k in range(npb):
    n = pr[k]/np.linalg.norm(pr[k]); r = np.linalg.norm(pr[k]); win = (tm > r + t_ramp + 4) & (tm < 131)
    for mode in 'HSQ':
        Ecl, p, q = classes(tidal(d[:, k], mode), n)
        ms = {c: wgt[c]*np.mean(Ecl[c][win]**2) for c in Ecl}; tot = sum(ms.values())
        store[(k, mode)] = (Ecl, ms, tot, win)
        if r > 55:
            print(f"({pr[k][0]:2d},{pr[k][1]:2d},{pr[k][2]:2d})   {r:5.1f}      {mode}    | {ms['plus']/tot:6.4f} {ms['cross']/tot:6.4f} |  {ms['breathing']/tot:6.4f}   {ms['longitudinal']/tot:6.4f}  {(ms['vector_x']+ms['vector_y'])/tot:6.4f} |   {1 - (ms['plus']+ms['cross'])/tot:.2e}")
print("\nten tallies: non-TT share against distance (near-field terms fall as 1/(k r)^2; k = 0.3 per cell)")
for k0 in range(0, npb, 2):
    f1 = 1 - (store[(k0, 'H')][1]['plus'] + store[(k0, 'H')][1]['cross'])/store[(k0, 'H')][2]; f2 = 1 - (store[(k0+1, 'H')][1]['plus'] + store[(k0+1, 'H')][1]['cross'])/store[(k0+1, 'H')][2]
    r1, r2 = np.linalg.norm(pr[k0]), np.linalg.norm(pr[k0+1])
    print(f"   direction ({pr[k0][0]},{pr[k0][1]},{pr[k0][2]}): r = {r1:.1f}: {f1:.2e};  r = {r2:.1f}: {f2:.2e};  ratio {f1/f2:.2f}  ((r2/r1)^2 = {(r2/r1)**2:.2f})")
# amplitude against the quadrupole formula, and phase speed
print("\nten tallies: TT amplitude against the quadrupole formula  E_TT = (1/2) om^2 x (4/r) x om^2 M_TT x (sum of G) x exp(-k^2 W^2/2),  and phase speed")
def demod(x, tt): z = 2*np.mean(x*np.exp(1j*om*tt)); return z
for k0 in range(0, npb, 2):
    out = []
    for k in (k0, k0 + 1):
        n = pr[k]/np.linalg.norm(pr[k]); r = np.linalg.norm(pr[k]); Ecl, ms, tot, win = store[(k, 'H')]
        # use an integer number of periods at the end of the window
        per = 2*np.pi/om; w2 = (tm > 131 - per) & (tm < 131) if r > 55 else (tm > 131 - 2*per) & (tm < 131)
        a_ = np.cross(n, [0.3, -0.5, 0.8]); p = a_/np.linalg.norm(a_); q = np.cross(n, p)
        zp = demod(Ecl['plus'][w2], tm[w2]); zc = demod(Ecl['cross'][w2], tm[w2])
        mp = 0.5*(p@m@p - q@m@q); mc = p@m@q
        pred = 0.5*om**2*4/r*om**2*VG*np.exp(-om**2*W**2/2)
        out.append((r, abs(zp)/(pred*abs(mp)), abs(zc)/(pred*abs(mc)), np.angle(zp/mp)))
    (r1, ap1, ac1, ph1), (r2, ap2, ac2, ph2) = out
    dph = (ph2 - ph1 + np.pi) % (2*np.pi) - np.pi; ncyc = np.round((om*(r2 - r1) - dph)/(2*np.pi)); v = om*(r2 - r1)/(dph + 2*np.pi*ncyc)
    print(f"   direction ({pr[k0][0]},{pr[k0][1]},{pr[k0][2]}): amplitude/formula at r = {r2:.1f}: plus {ap2:.3f}, cross {ac2:.3f};  phase speed between r = {r1:.1f} and {r2:.1f}: {v:.4f} c")
# exact lattice dispersion: sin^2(om dt/2)/dt^2 = sum sin^2(k_i/2)
def kmag(om_, nhat):
    from scipy.optimize import brentq
    g = lambda k: np.sum(np.sin(k*nhat/2)**2) - np.sin(om_*dt/2)**2/dt**2
    return brentq(g, 0.01, 1.0)
lP, lam = 1.616e-35, 3.0e8/100
print(f"   (the measured ~1% excess is of the size of near-field phase terms ~1/kr; not checked separately.)  Exact lattice dispersion of the wave rule at this frequency: phase speed {om/kmag(om, np.array([1.,0,0])):.4f} c along an axis,"
      f" {om/kmag(om, np.ones(3)/np.sqrt(3)):.4f} c along a body diagonal")
print(f"   speed defect ~ (k x cell)^2/24 = {(om)**2/24:.1e} here;  for Planck-size cells and a 100 Hz wave: {(2*np.pi*lP/lam)**2/24:.0e}  (GW170817 bound on |v/c - 1|: ~1e-15)")

# ---- mode count in the wave zone, exact algebra: random conserved sources
rng = np.random.default_rng(2); worst = 0; ranks = []
def E_of(Tij, nh, mode):
    T0i = Tij@nh; T00 = nh@Tij@nh                     # conservation for a wave exp(-i om (t - n.x))
    hb00, hb0, hbij = T00, T0i, Tij
    if mode == 'S': hb0 = 0*hb0; hbij = 0*hbij
    tr = np.trace(hbij)
    if mode == 'Q': return hbij - np.eye(3)*tr/3
    h00 = 0.5*(hb00 + tr); h0 = -hb0; hij = hbij - 0.5*np.eye(3)*(-hb00 + tr)
    return hij + np.outer(nh, nh)*h00 + np.outer(nh, h0) + np.outer(h0, nh)      # E_ij x 2/om^2
for mode in 'HSQ':
    nh = rng.normal(size=3); nh /= np.linalg.norm(nh); basis = []
    for a in range(3):
        for b in range(a, 3):
            Tm = np.zeros((3, 3)); Tm[a, b] = Tm[b, a] = 1; basis.append(E_of(Tm, nh, mode).ravel())
    rk = np.linalg.matrix_rank(np.array(basis), tol=1e-12); ranks.append(rk)
    if mode == 'H':
        for _ in range(2000):
            Tm = rng.normal(size=(3, 3)); Tm = Tm + Tm.T; E = E_of(Tm, nh, 'H'); worst = max(worst, abs(np.trace(E)), np.abs(E@nh).max())
print(f"\nwave-zone algebra, random conserved sources (6 stress components): number of independent tidal patterns reaching a detector:")
print(f"   ten tallies: {ranks[0]} (largest trace or longitudinal part in 2000 random sources: {worst:.1e});  scalar tally alone: {ranks[1]} (breathing + longitudinal, no plus/cross);  free traceless shape tensor: {ranks[2]}")

# ---- plot
fig, axs = plt.subplots(1, 2, figsize=(13, 4.3))
k = 9; lab = dict(H='ten tallies', S='scalar tally alone (model now)', Q='traceless shape tensor alone'); x = np.arange(5); wd = 0.27
for j, mode in enumerate('HSQ'):
    Ecl, ms, tot, win = store[(k, mode)]
    vals = [ms['plus']/tot, ms['cross']/tot, ms['breathing']/tot, ms['longitudinal']/tot, (ms['vector_x'] + ms['vector_y'])/tot]
    axs[0].bar(x + (j - 1)*wd, vals, wd, label=lab[mode])
axs[0].set_xticks(x); axs[0].set_xticklabels(['plus', 'cross', 'breathing', 'longitudinal', 'vector']); axs[0].set_ylabel('share of mean-square tidal field'); axs[0].legend()
axs[0].set_title(f'polarisation content at ({pr[k][0]},{pr[k][1]},{pr[k][2]}) cells, r = {np.linalg.norm(pr[k]):.0f}')
Ecl, ms, tot, win = store[(k, 'H')]
for c_ in ('plus', 'cross', 'breathing', 'longitudinal', 'vector_x'): axs[1].plot(tm, Ecl[c_], label=c_)
axs[1].axvspan(tm[win][0], tm[win][-1], color='0.9'); axs[1].set_xlabel('time (cell units, c = 1)'); axs[1].set_ylabel('tidal component'); axs[1].legend(fontsize=7); axs[1].set_title('ten tallies: waveform at the same probe (grey: analysis window)')
plt.tight_layout(); plt.savefig('../checks4/p3_polarisations.png', dpi=110)
print("\nplot: p3_polarisations.png")
