"""Plan W time domain (W6): the gadget G2 applied in numpy on the mesh (lazy x shifts through the row rings), then one tick of
sim_floor's C stepper (libsplice.so, read-only).  Rest state, norm, and a massive packet through one seam against the
frequency-domain solver (w_lib).  results/td.txt, td.json"""
import json, math, os, sys, time
import numpy as np
import w_lib as WL
import w_prereg as P
import f_tdlib as TD
import g_validate as GV            # spinors(), fd_avg() (they call g_lib, whose W(k) is the patched one)

HERE = os.path.dirname(os.path.abspath(__file__))
out = []


def say(s=''):
    print(s, flush=True)
    out.append(s)


def gadget(mesh, p1, p2, rho):
    """G2 = g(k) g(-k), g(k) = La(k) R La(-k) R^-1, rightmost first; R = diag(e^{i rho}, e^{-i rho}); La(k): a(x) <- a(x - 1)"""
    if rho == 0.0:
        return p1, p2
    L, Rr = mesh['left'], mesh['right']
    e, ec = np.exp(1j*rho), np.exp(-1j*rho)
    for first, second in ((L, Rr), (Rr, L)):         # g(-k): a moves +1 then -1;  g(k): a moves -1 then +1
        p1, p2 = p1*ec, p2*e                         # R^-1
        a, b = p1 + p2, p1 - p2
        a = a[first]
        p1, p2 = 0.5*(a + b)*e, 0.5*(a - b)*ec       # R
        a, b = p1 + p2, p1 - p2
        a = a[second]
        p1, p2 = 0.5*(a + b), 0.5*(a - b)
    return p1, p2


def evolve(mesh, ra, p1, p2, th, T, rho):
    if rho == 0.0:
        TD.step(mesh, ra, p1, p2, th, T)
        return p1, p2
    for _ in range(T):
        p1, p2 = gadget(mesh, p1, p2, rho)
        p1, p2 = np.ascontiguousarray(p1), np.ascontiguousarray(p2)
        TD.step(mesh, ra, p1, p2, th, 1)
    return p1, p2


def td_run(rule, N, th, q0, sy, rho, seam=True):
    NY = 4*int(math.ceil(4*sy))
    mesh = TD.build(2.0/NY if seam else 0.0, 'wall', dict(NY=NY, NB=N, SEC=(0, N)))
    ra = TD.rule_arrays(mesh, rule)
    Ns, off = mesh['N'], mesh['off']
    yr = np.arange(NY)
    env = np.exp(-((yr - NY/4)**2)/(4*sy*sy) + 1j*q0*yr)
    qy = 2*np.pi*np.fft.fftfreq(NY)
    Gq = np.fft.fft(env)
    keep = np.abs(qy - q0) < 8.0/sy
    pa, pb, w = GV.spinors(qy, th)
    a, b = np.fft.ifft(Gq*keep*pa), np.fft.ifft(Gq*keep*pb)
    yy = np.repeat(np.arange(NY), Ns)
    ph = np.ones(mesh['tot'], complex)
    ph[yy >= NY//2] = 0.0
    p1, p2 = (0.5*(a + b))[yy]*ph, (0.5j*(a - b))[yy]*ph
    nrm = math.sqrt((np.abs(p1)**2 + np.abs(p2)**2).sum())
    p1, p2 = np.ascontiguousarray(p1/nrm), np.ascontiguousarray(p2/nrm)
    wts = (np.abs(Gq)**2)[keep]
    spec = (w[keep], wts/wts.sum())
    h = 1e-5
    vy = (WL.w_of_q(q0 + h, th) - WL.w_of_q(q0 - h, th))/(2*h)
    T = int(round((NY/2)/vy))
    p1, p2 = evolve(mesh, ra, p1, p2, th, T, rho)
    dens = np.abs(p1)**2 + np.abs(p2)**2
    norm = float(dens.sum())
    left = inter = 0.0
    for lo, hi in ((0, NY//2), (NY//2, NY)):
        n = int(Ns[lo])
        for f in (p1, p2):
            blk = np.fft.fft(f[off[lo]:off[hi]].reshape(hi - lo, n), axis=1)/math.sqrt(n)
            Pk = (np.abs(blk)**2).sum(0)
            k = 2*np.pi*np.fft.fftfreq(n)
            left += Pk.sum() - Pk[0]
            inter += Pk[np.abs(k) > math.pi/4].sum()
    return dict(left=float(left), inter=float(inter), nerr=abs(norm - 1), spec=spec, NY=NY, T=T, v=vy/2)


if __name__ == '__main__':
    t0 = time.time()
    res = {}
    say(f'== W6a rest state and norm, time domain, gadget rho = {P.RHO} (mesh 64 rows x 64 / 65 columns, one start; 50 ticks) ==')
    worst = worstn = 0.0
    rng = np.random.default_rng(1)
    for rule in P.RULES:
        for th in (0.0125, 0.1, 0.2):
            mesh = TD.build(2.0/64, 'wall', dict(NY=64, NB=64, SEC=(0, 64)))
            ra = TD.rule_arrays(mesh, rule)
            p1, p2 = np.ones(mesh['tot'], complex), np.zeros(mesh['tot'], complex)
            p1, p2 = evolve(mesh, ra, p1, p2, th, 50, P.RHO)
            d = float(max(np.abs(p1 - np.exp(-4j*th*50)).max(), np.abs(p2).max()))
            r1 = rng.normal(size=mesh['tot']) + 1j*rng.normal(size=mesh['tot']); r2 = rng.normal(size=mesh['tot']) + 1j*rng.normal(size=mesh['tot'])
            n0 = (np.abs(r1)**2 + np.abs(r2)**2).sum()
            r1, r2 = evolve(mesh, ra, np.ascontiguousarray(r1), np.ascontiguousarray(r2), th, 50, P.RHO)
            dn = float(abs((np.abs(r1)**2 + np.abs(r2)**2).sum()/n0 - 1))
            worst, worstn = max(worst, d), max(worstn, dn)
            say(f'   {rule} th {th}: rest state: largest deviation from exp(-4 i th t) after 50 ticks {d:.1e};  random state: |norm^2 ratio - 1| {dn:.1e}')
    res['rest'], res['norm'] = worst, worstn

    say('\n== W6b massive packet through one seam (th = 0.05, q0 = 0.115, sigma_q = q/24, M = 4.5): time domain against frequency domain ==')
    res['cases'] = []
    for rule in P.RULES:
        th, q0 = 0.05, 0.115
        N = 4*int(round(2*math.pi*4.5/q0/4))
        sy = 12.0/q0
        row = dict(rule=rule)
        for rho in (0.0, P.RHO):
            WL.set_rho(rho)
            t = time.time()
            td = td_run(rule, N, th, q0, sy, rho)
            fl, fi = GV.fd_avg(rule, N, th, td['spec'], npts=41)
            free = td_run(rule, N, th, q0, sy, rho, seam=False)
            say(f"   {rule} rho {rho}: N {N}, {td['NY']} rows, {td['T']} ticks, v {td['v']:.3f} c | left the incident channel: time {td['left']:.5e} / frequency {fl:.5e} ({td['left']/fl - 1:+.2%}) | "
                f"|k_x| > pi/4: time {td['inter']:.3e} / frequency {fi:.3e};  same packet without a start: left {free['left']:.1e}, |k_x| > pi/4 {free['inter']:.1e} | norm error {td['nerr']:.1e}  ({time.time() - t:.0f} s)")
            row[str(rho)] = dict(left_td=td['left'], left_fd=fl, inter_td=td['inter'], inter_fd=fi, nerr=td['nerr'], free_left=free['left'], free_inter=free['inter'])
        res['cases'].append(row)
    res['runtime_s'] = time.time() - t0
    say(f"\nruntime {res['runtime_s']:.0f} s")
    open(os.path.join(HERE, 'results', 'td.txt'), 'w').write('\n'.join(out) + '\n')
    json.dump(res, open(os.path.join(HERE, 'results', 'td.json'), 'w'), indent=1)
