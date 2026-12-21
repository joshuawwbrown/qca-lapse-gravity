"""C1-S: a packet (k_x = 0, moving up) through one column start with both gadgets, against the same packet without gadgets.
Time-domain replacement for the frequency-domain sigma tables of sim_floor / sim_floor_massive / sim_wilson (their row transfer matrix is
nearest-row; G2y couples rows two apart).  The run is sim_wilson_y/y_runs.py (copied) with th and q0 as arguments; stepper y_mesh.py.
usage: c1_sigma.py <worker 0|1>  -> results/sigma_runs/<name>.json"""
import json, math, os, sys, time
import numpy as np
import c_lib as L, y_mesh as YM, c_thresholds as TH
TD = YM.TD
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, 'results', 'sigma_runs')
os.makedirs(OUT, exist_ok=True)


def taper(n):
    return np.hanning(n + 2)[1:-1]**2


def run(rule, th, q0, rx, ry, seam=1, N=128, marg=7):
    sy = 8.0/q0
    NY = 4*int(math.ceil(marg*sy))
    mesh = TD.build(2.0/NY if seam else 0.0, 'wall', dict(NY=NY, NB=N, SEC=(0, N)))
    assert mesh['nd'] == (1 if seam else 0)
    Ns, off, tot = mesh['N'], mesh['off'], mesh['tot']
    t0 = time.time()
    XH, YH = YM.operators(mesh, rule, th, rx, ry)
    yr = np.arange(NY)
    env = np.exp(-((yr - NY/4)**2)/(4*sy*sy) + 1j*q0*yr)
    qy = 2*np.pi*np.fft.fftfreq(NY)
    Gq = np.fft.fft(env)
    keep = np.abs(qy - q0) < 8.0/sy
    c1, c2 = np.zeros(NY, complex), np.zeros(NY, complex)
    s1, s2, w = L.spinor(0.0, qy[keep], th, rx, ry)
    c1[keep], c2[keep] = Gq[keep]*s1, Gq[keep]*s2
    f1, f2 = np.fft.ifft(c1), np.fft.ifft(c2)
    yy = np.repeat(np.arange(NY), Ns)
    ph = np.ones(tot, complex)
    ph[yy >= NY//2] = 0.0
    psi = np.concatenate([f1[yy]*ph, f2[yy]*ph])
    psi /= math.sqrt((np.abs(psi)**2).sum())
    h = 1e-4
    wq = lambda k: float(L.energy(0.0, k, th, rx, ry))
    vy = (wq(q0 + h) - wq(q0 - h))/(2*h)
    T = int(round((NY/2)/vy))
    psi = YM.evolve(XH, YH, psi, T)
    p1, p2 = psi[:tot], psi[tot:]
    dens = np.abs(p1)**2 + np.abs(p2)**2
    norm = float(dens.sum())
    rowp = np.add.reduceat(dens, off[:-1])
    near = float(rowp[NY//2 - 20:NY//2 + 20].sum())
    below = float(rowp[:NY//2].sum())
    left = inter = wtot = 0.0
    box = dict(G=0.0, Y=0.0, X=0.0, M=0.0, H=0.0, other=0.0)
    dd = lambda a, K: np.abs((a - K + np.pi) % (2*np.pi) - np.pi)
    q4 = math.pi/4
    for lo, hi in ((0, NY//2), (NY//2, NY)):
        n = int(Ns[lo])
        k = 2*np.pi*np.fft.fftfreq(n)
        ky = 2*np.pi*np.fft.fftfreq(hi - lo)
        KX, KY = np.meshgrid(k, ky, indexing='xy')
        tp = taper(hi - lo)[:, None]
        for f in (p1, p2):
            b = f[off[lo]:off[hi]].reshape(hi - lo, n)
            Pk = (np.abs(np.fft.fft(b, axis=1))**2).sum(0)/n
            left += float(Pk.sum() - Pk[0])
            inter += float(Pk[np.abs(k) > q4].sum())
            S = np.abs(np.fft.fft2(b*tp))**2/b.size
            wtot += float(S.sum())
            sel = dict(G=(dd(KX, 0) < q4) & (dd(KY, 0) < q4), Y=(dd(KX, 0) < q4) & (dd(KY, np.pi) < q4), X=(dd(KX, np.pi) < q4) & (dd(KY, 0) < q4),
                       M=(dd(KX, np.pi) < q4) & (dd(KY, np.pi) < q4), H=(dd(np.abs(KX), np.pi/2) < q4) & (dd(np.abs(KY), np.pi/2) < q4))
            done = np.zeros_like(sel['G'])
            for nm in ('G', 'Y', 'X', 'M', 'H'):
                box[nm] += float(S[sel[nm]].sum())
                done |= sel[nm]
            box['other'] += float(S[~done].sum())
    return dict(rule=rule, th=th, q0=q0, rx=rx, ry=ry, seam=seam, N=N, NY=NY, T=T, vy=vy, w0=wq(q0), tot=int(tot), left=left, inter=inter, nerr=abs(norm - 1),
                near=near, below=below, box=box, wtot=wtot, sigma_left=left*N, t_run=time.time() - t0)


JOBS = []
for th, q0 in TH.S_POINTS:
    for lab, rho in (('none', 0.0), ('both', TH.RHO)):
        JOBS.append((f'S-cos-12_th{th}_q{q0}_{lab}', ('S-cos-12', th, q0, rho, rho)))
for lab, rho in (('none', 0.0), ('both', TH.RHO)):
    JOBS.append((f'S-cos-16_th0.05_q0.115_{lab}', ('S-cos-16', 0.05, 0.115, rho, rho)))
JOBS.sort(key=lambda j: (j[1][2], -j[1][1]))         # long runs (small q0) first, alternating over the two workers

if __name__ == '__main__':
    worker = int(sys.argv[1])
    for i, (name, args) in enumerate(JOBS):
        path = os.path.join(OUT, name + '.json')
        if i % 2 != worker or os.path.exists(path):
            continue
        r = run(*args)
        json.dump(r, open(path, 'w'), indent=1)
        print(name, f"{r['t_run']:.1f} s  left {r['left']:.5e}", flush=True)
