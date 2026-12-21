"""C1-P composite free fall with the gadget: two walkers on a line (relative coordinate on a ring of M, total momentum K), unslowed
contact phase Phi for opposite movers in the same cell.  pair_tick / bound are those of sim_wilson/w_1d.py (W7b), copied; by identity B1 the
x-gadget tick on a line IS the tick with both gadgets, along x or y.  R = a_pair / a_free;  kappa = pair's speed shift / constituents' speed shift."""
import math, time
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spl
import c_lib as L
import c_thresholds as TH
from c_common import Report

R_ = Report('c1_pair')
say = R_.say
RHO = TH.RHO
E1 = lambda k, th, rho: float(L.energy(k, 0.0, th, rho, 0.0))


def pair_tick(m, f, rho, K, Phi, M):
    I = sp.identity(M, format='csr', dtype=complex)
    j = np.arange(M)
    up = sp.csr_matrix((np.ones(M, complex), ((j + 1) % M, j)), shape=(M, M))     # r -> r + 1
    dn = up.T.tocsr()
    I2 = sp.identity(2, format='csr', dtype=complex)

    def coin(ang):                       # exp(-i ang sz) in the (a, b) basis = [[cos, -i sin], [-i sin, cos]]
        c = sp.csr_matrix(np.array([[math.cos(ang), -1j*math.sin(ang)], [-1j*math.sin(ang), math.cos(ang)]]))
        return sp.kron(sp.kron(c, c), I, format='csr')
    Pa, Pb = sp.csr_matrix(np.diag([1.0 + 0j, 0])), sp.csr_matrix(np.diag([0, 1.0 + 0j]))

    def move(w, comp, d):                # walker w (1 | 2), component comp moves d cells; r = x1 - x2, X = (x1 + x2)/2
        Pc, Po = (Pa, Pb) if comp == 'a' else (Pb, Pa)
        sh = (up if d > 0 else dn) if w == 1 else (dn if d > 0 else up)
        ph = np.exp(-0.5j*K*d)
        if w == 1:
            return sp.kron(sp.kron(Pc, I2), ph*sh, format='csr') + sp.kron(sp.kron(Po, I2), I, format='csr')
        return sp.kron(sp.kron(I2, Pc), ph*sh, format='csr') + sp.kron(sp.kron(I2, Po), I, format='csr')
    Sx = move(1, 'a', 1) @ move(1, 'b', -1) @ move(2, 'a', 1) @ move(2, 'b', -1)
    G = sp.identity(4*M, format='csr', dtype=complex)
    if rho != 0.0:
        Rr, Ri = coin(-rho), coin(rho)
        for d1, d2 in ((1, -1), (-1, 1)):
            G = move(1, 'a', d2) @ move(2, 'a', d2) @ Rr @ move(1, 'a', d1) @ move(2, 'a', d1) @ Ri @ G
    d = np.ones(4*M, complex)
    d[1*M + 0] = d[2*M + 0] = np.exp(1j*Phi)       # r = 0, opposite movers (ab, ba)
    B = sp.diags(d)
    C = coin(m*f)
    return (C @ C @ Sx @ C @ Sx @ B @ C @ G).tocsc()


def bound(m, f, rho, K, Phi, M, guess=None):
    Wt = pair_tick(m, f, rho, K, Phi, M)
    if guess is None:
        ev, vec = np.linalg.eig(Wt.toarray())
        wgt = (np.abs(vec.reshape(4, M, -1)[:, [0, 1, 2, M - 2, M - 1], :])**2).sum((0, 1))
        E = -np.angle(ev)
        cand = np.where((E > 0.5*2*E1(0, m*f, rho)) & (E < 2*E1(0, m*f, rho) - 1e-7))[0]
        i = cand[np.argmax(wgt[cand])]
        return float(E[i]), float(wgt[i])
    ev, vec = spl.eigs(Wt, k=1, sigma=np.exp(-1j*guess), tol=1e-13)
    v = vec[:, 0].reshape(4, M)
    tail = float((np.abs(v[:, M//2 - 2:M//2 + 2])**2).sum()/(np.abs(v)**2).sum())
    return float(-np.angle(ev[0])), tail


say('== C1-P two walkers with the gadget (rho 0.3), unslowed contact phase Phi for opposite movers: R = a_pair / a_free ==')
say('   th      Phi   ring    E_b/2E0      beta        tail      weight/E   inertia E E_KK/4   free c_eff^2/4   R = a_pair/a_free   kappa = (inertia - 1)/(free - 1)')
rows = []
for th, Phi in TH.P_POINTS:
    t = time.time()
    M = int(round(3072*0.05/th))
    Eg, _w = bound(th, 1.0, RHO, 0.0, Phi, 300)
    E0, tail = bound(th, 1.0, RHO, 0.0, Phi, M, Eg)
    d, hK = 2e-5, 0.02*th
    Ep, _ = bound(th, 1 + d, RHO, 0.0, Phi, M, E0); Em, _ = bound(th, 1 - d, RHO, 0.0, Phi, M, E0)
    Ek, _ = bound(th, 1.0, RHO, hK, Phi, M, E0); Ek2, _ = bound(th, 1.0, RHO, 2*hK, Phi, M, E0)
    EKK = (4*2*(Ek - E0)/hK**2 - 2*(Ek2 - E0)/(2*hK)**2)/3
    e1 = E1(0, th, RHO)
    free = L.ceff2(th, RHO, 0.0)/4
    a_free = (E1(0, th*(1 + d), RHO) - E1(0, th*(1 - d), RHO))/(2*d)*L.ceff2(th, RHO, 0.0)/e1
    a_pair = (Ep - Em)/(2*d)*EKK
    row = dict(th=th, Phi=Phi, M=M, E=E0, ratio=E0/(2*e1), beta=1 - E0/(2*e1), tail=tail, weight=(Ep - Em)/(2*d)/E0, inertia=EKK*E0/4, free=free,
               R=a_pair/a_free, kappa=(EKK*E0/4 - 1)/(free - 1), seconds=time.time() - t)
    rows.append(row)
    say(f"   {th:<6g}  {Phi:<4g}  {M:<6d}  {row['ratio']:.6f}     {row['beta']:.5f}     {tail:.1e}   {row['weight']:.5f}    {row['inertia']:.5f}            {free:.5f}          {row['R']:.5f}             {row['kappa']:.4f}   ({row['seconds']:.0f} s)")
R_.data['rows'] = rows
r0 = rows[0]
say(f"   code check, (0.05, 0.6): R = {r0['R']:.5f} against the stored {TH.P_CODE[0]} (reg1d.txt) within {TH.P_CODE[1]}: {R_.check('P code check', abs(r0['R'] - TH.P_CODE[0]) <= TH.P_CODE[1])}")
say(f"   |R - 1| <= {TH.P_R} at every point (largest {max(abs(r['R'] - 1) for r in rows):.5f}): {R_.check('P composite falls like its parts', all(abs(r['R'] - 1) <= TH.P_R for r in rows))}")
say(f"   kappa in {TH.P_KAPPA} at every point ({', '.join(f'{r['kappa']:.3f}' for r in rows)}): {R_.check('P speed shift follows the constituents', all(TH.P_KAPPA[0] <= r['kappa'] <= TH.P_KAPPA[1] for r in rows), 'mine')}")
b = np.array([r['beta'] for r in rows if r['th'] == 0.05]); k = np.array([r['kappa'] for r in rows if r['th'] == 0.05]); Rv = np.array([r['R'] for r in rows if r['th'] == 0.05])
sl = np.polyfit(b, k, 1)
slR = np.polyfit(b, Rv, 1)
say(f"   th = 0.05: kappa = {sl[1]:.4f} {sl[0]:+.3f} beta;  R = {slR[1]:.5f} {slR[0]:+.3f} beta   (least squares over the three Phi; beta = binding fraction)")
say(f"   reading: the pair inherits its constituents' speed shift (kappa near 1) and R - 1 follows the binding fraction with a slope of {slR[0]:+.2f}.")
say("   Tails above 1e-4 mean the ring is short for that state (weak binding at small th); those rows are less reliable.")
R_.data['kappa_fit'], R_.data['R_fit'] = list(sl), list(slR)
say("   POST-HOC reading (added after the first run, results/c1_pair_firstrun.txt): (R - 1) / beta = " + ', '.join(f"{(r['R'] - 1)/r['beta']:+.2f} (th {r['th']:g}, Phi {r['Phi']:g})" for r in rows))
say("   and (weight/E - 1) / beta = " + ', '.join(f"{(r['weight'] - 1)/r['beta']:+.2f}" for r in rows) + ": the binding fraction itself depends on the coin angle in this tick")
say(f"   (beta at Phi 0.6: {rows[0]['beta']:.5f} at th 0.05, {rows[3]['beta']:.5f} at th 0.025), so the pair's weight is not its energy; the deficit is of the order of the binding fraction")
say("   and does NOT shrink between th = 0.05 and 0.025.  The code check failed because the stored value used an unextrapolated second difference for the free walker")
say(f"   (stored free factor 1.021965, Richardson value {rows[0]['free']:.6f}); with the stored free factor R would be {rows[0]['R']*rows[0]['free']/1.021965:.5f}.")
# eta arithmetic from the measured slope: two bodies of the same constituents that differ by d(beta) in binding fraction
hbar, c, G, mp = 1.054571817e-34, 2.99792458e8, 6.67430e-11, 1.67262192e-27
tP = math.sqrt(hbar*G/c**5)
thN = mp*c*c/hbar*tP/4
say(f"   arithmetic (toy slope applied to nuclei; d(beta) = 8.6e-4 is the critique's estimate): R - 1 differs by {abs(slR[0])*8.6e-4:.1e} between Ti and Pt IF the slope did not shrink with the")
say(f"   coin angle.  sim_composite found the ungapped residual shrinking as m^0.9; here the two th values give R - 1 = " + ', '.join(f"{r['R'] - 1:+.5f} (th {r['th']:g}, Phi {r['Phi']:g})" for r in rows) + ".")
R_.close()
