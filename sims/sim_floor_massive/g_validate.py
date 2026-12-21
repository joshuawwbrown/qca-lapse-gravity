"""Plan G validation (results/validate.txt):
 R0  th = 0 with g_lib = sim_floor/results/f1.json (run A rows) on the same rings.
 R1  iterative = dense solve (th != 0).
 R2  frequency domain = time-domain C stepper (sim_floor/libsplice.so, read-only) for a massive packet, th = 0.2, along the columns;
     and the probability left near the seam after the passage, against the same packet on a mesh without a start (trapping).
 R3  rest state in the time domain: uniform p1, th = 0.1 and 0.2, 50 ticks, mesh with one start."""
import json, math, os, time
import numpy as np
import g_lib as G
import f_tdlib as TD

HERE = os.path.dirname(os.path.abspath(__file__))
out = []


def say(s=''):
    print(s, flush=True)
    out.append(s)


def spinors(kap, th):
    """positive-energy Bloch spinor (a, b) at k_x = 0, row wavenumber kap, and its w"""
    W11, W12, W21, W22 = G.Wmat(np.zeros_like(kap), th)
    c, s = math.cos(th), math.sin(th)
    z = np.exp(2j*kap)
    w = np.arccos(np.clip(G.Fdisp(np.zeros_like(kap), kap, th), -1, 1))
    lam = np.exp(-1j*w)
    U11, U12 = c/z*W11 - 1j*s*W21, c/z*W12 - 1j*s*W22
    pa, pb = U12, lam - U11
    nr = np.sqrt(np.abs(pa)**2 + np.abs(pb)**2)
    return pa/nr, pb/nr, w


def td_run(rule, N, th, q0, sy, seam=True):
    NY = 4*int(math.ceil(4*sy))
    mesh = TD.build(2.0/NY if seam else 0.0, 'wall', dict(NY=NY, NB=N, SEC=(0, N)))
    assert mesh['nd'] == (1 if seam else 0)
    ra = TD.rule_arrays(mesh, rule)
    Ns, off = mesh['N'], mesh['off']
    yr = np.arange(NY)
    env = np.exp(-((yr - NY/4)**2)/(4*sy*sy) + 1j*q0*yr)
    qy = 2*np.pi*np.fft.fftfreq(NY)
    Gq = np.fft.fft(env)
    keep = np.abs(qy - q0) < 8.0/sy
    pa, pb, w = spinors(qy, th)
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
    vy = (G.w_of_q(q0 + h, th) - G.w_of_q(q0 - h, th))/(2*h)
    T = int(round((NY/2)/vy))
    TD.step(mesh, ra, p1, p2, th, T)
    dens = np.abs(p1)**2 + np.abs(p2)**2
    norm = float(dens.sum())
    rowp = np.array([dens[off[y]:off[y + 1]].sum() for y in range(NY)])
    near = float(rowp[NY//2 - 20:NY//2 + 20].sum())
    left = inter = 0.0
    for lo, hi in ((0, NY//2), (NY//2, NY)):
        n = int(Ns[lo])
        for f in (p1, p2):
            blk = np.fft.fft(f[off[lo]:off[hi]].reshape(hi - lo, n), axis=1)/math.sqrt(n)
            Pk = (np.abs(blk)**2).sum(0)
            k = 2*np.pi*np.fft.fftfreq(n)
            left += Pk.sum() - Pk[0]
            inter += Pk[np.abs(k) > math.pi/4].sum()
    return dict(left=left, inter=inter, nerr=abs(norm - 1), spec=spec, NY=NY, T=T, near=near, v=vy/2)


def fd_avg(rule, N, th, spec, npts=81):
    w, wt = spec
    o = np.argsort(w)
    w, wt = w[o], wt[o]
    c = np.cumsum(wt)
    wlo, whi = w[np.searchsorted(c, 1e-7)], w[min(len(w) - 1, np.searchsorted(c, 1 - 1e-7))]
    grid = np.linspace(wlo, whi, npts)
    dens = np.interp(grid, w, wt/np.gradient(w))
    dens /= dens.sum()
    left = inter = 0.0
    for wi, di in zip(grid, dens):
        r = G.Seam(rule, N, th, w=float(wi)).solve()
        left += di*(1 - r['P_spec'])
        inter += di*r['P_inter']
    return left, inter


if __name__ == '__main__':
    t0 = time.time()
    res = {}
    say('== R0 th = 0: g_lib against sim_floor/results/f1.json (run A) ==')
    ref = json.load(open(os.path.join(HERE, '..', 'sim_floor', 'results', 'f1.json')))['A']
    worst = 0.0
    rows = ref if isinstance(ref, list) else [x for v in ref.values() for x in (v if isinstance(v, list) else [v])]
    n_cmp = 0
    for row in rows:
        if not isinstance(row, dict) or row.get('rule') not in ('S-cos-12', 'S-cos-16', 'reflect') or row['N'] > 40000:
            continue
        r = G.Seam(row['rule'], row['N'], 0.0, q=row['q']).solve()
        d = max(abs(r[k]/row[k] - 1) for k in ('sigma_G', 'sigma_H', 'sigma_X') if row[k] > 0)
        dy = abs(r['sigma_Y'] - row['sigma_Y'])/max(row['sigma_Y'], 1e-12)
        worst = max(worst, d, dy if row['sigma_Y'] > 1e-10 else 0.0)
        n_cmp += 1
    say(f'   {n_cmp} rows (S-cos-12, S-cos-16, reflect, N <= 40000): largest relative difference of sigma_G, sigma_H, sigma_X, sigma_Y: {worst:.1e}')
    res['r0'] = worst
    res['r0_rows'] = n_cmp

    say('\n== R1 iterative against dense solve, th != 0 ==')
    worst = 0.0
    for rule, th, u, M, m_in in (('S-cos-12', 0.1, 0.5, 4.125, 0), ('S-cos-16', 0.1, 0.125, 4.125, 0), ('S-cos-16', 0.2, 0.25, 8.125, 6), ('reflect', 0.05, 0.25, 4.125, 0)):
        N, q = G.ring(M, 2*th*u)
        s = G.Seam(rule, N, th, q=q)
        rd, ri = s.solve(m_in=m_in, dense=True), s.solve(m_in=m_in)
        d = max(abs(ri[k] - rd[k])/max(abs(rd[k]), 1e-300) for k in ('sigma_G', 'sigma_G_tr', 'sigma_Y', 'sigma_H', 'sigma_X', 'T0'))
        worst = max(worst, d)
        say(f"   {rule:9s} th {th} u {u} N {N:5d} m_in {m_in}: iterations {ri['iters']}, residual {ri['resid']:.1e}, flux balance {ri['balance']:+.1e} (dense {rd['balance']:+.1e}), largest relative difference {d:.1e}")
    res['r1'] = worst

    say('\n== R3 rest state, time domain (uniform p1; 50 ticks; mesh 64 rows x 64 / 65 columns, one start) ==')
    worst = 0.0
    for rule in ('S-cos-12', 'S-cos-16'):
        for th in (0.1, 0.2):
            mesh = TD.build(2.0/64, 'wall', dict(NY=64, NB=64, SEC=(0, 64)))
            ra = TD.rule_arrays(mesh, rule)
            p1, p2 = np.ones(mesh['tot'], complex), np.zeros(mesh['tot'], complex)
            TD.step(mesh, ra, p1, p2, th, 50)
            d = float(max(np.abs(p1 - np.exp(-4j*th*50)).max(), np.abs(p2).max()))
            worst = max(worst, d)
            say(f'   {rule} th {th}: largest deviation from exp(-4 i th t) after 50 ticks: {d:.1e}')
    res['r3'] = worst
    say(f'   algebra: |J 1 - 1| = ' + ', '.join(f"{r}: {np.abs(G.R.rule_block(r)[0] @ np.ones(2*G.R.rule_block(r)[1] + 1) - 1).max():.1e}" for r in ('S-cos-12', 'S-cos-16')))

    say('\n== R2 massive packet through one seam: time domain against frequency domain (th = 0.2, sigma_q = q/24, M = 4.5) ==')
    worst = 0.0
    for rule, q0 in (('S-cos-8', 0.115), ('S-cos-12', 0.115), ('S-cos-12', 0.0575)):
        th = 0.2
        N = 4*int(round(2*math.pi*4.5/q0/4))
        sy = 12.0/q0
        td = td_run(rule, N, th, q0, sy)
        fl, fi = fd_avg(rule, N, th, td['spec'])
        free = td_run(rule, N, th, q0, sy, seam=False)
        worst = max(worst, abs(td['left']/fl - 1), abs(td['inter']/fi - 1))
        say(f"   {rule:9s} N {N} q {q0} v {td['v']:.3f} c, {td['NY']} rows, {td['T']} ticks | left the incident channel: time {td['left']:.5e} / frequency {fl:.5e} ({td['left']/fl - 1:+.2%}) | "
            f"|k_x| > pi/4: {td['inter']:.5e} / {fi:.5e} ({td['inter']/fi - 1:+.2%}) | norm error {td['nerr']:.1e}")
        say(f"             probability within 20 rows of the seam after the passage: {td['near']:.4e}; same packet, no start: {free['near']:.4e}; difference {td['near'] - free['near']:+.2e}")
        res.setdefault('r2_cases', []).append(dict(rule=rule, q=q0, v=td['v'], left_td=td['left'], left_fd=fl, inter_td=td['inter'], inter_fd=fi, near=td['near'], near_free=free['near']))
    res['r2'] = worst
    say(f'   largest relative difference: {worst:.2%}')
    res['runtime_s'] = time.time() - t0
    say(f"\nvalidation runtime {res['runtime_s']:.0f} s")
    open(os.path.join(HERE, 'results', 'validate.txt'), 'w').write('\n'.join(out) + '\n')
    json.dump(res, open(os.path.join(HERE, 'results', 'validate.json'), 'w'), indent=1)
