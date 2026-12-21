"""Y3d, Y4: a massive packet (k_x = 0, moving up) through one seam; sparse stepper of y_mesh.py.
usage: y_runs.py <name> <rule> <rho_x> <rho_y> <seam 0|1> <kind main|w6b>   -> results/runs/<name>.json"""
import json, math, os, sys, time
import numpy as np
import y_gadget as YG, y_mesh as YM, y_prereg as P
TD = YM.TD


def spinor(qy, th, rx, ry):
    """positive-energy Bloch spinor (p1, p2) of the placement-B tick at k_x = 0, and its frequency"""
    p1, p2, w = np.zeros(len(qy), complex), np.zeros(len(qy), complex), np.zeros(len(qy))
    for i, k in enumerate(qy):
        U = YG.tick(0.0, k, th, -rx, -ry, 'B')
        ev, vec = np.linalg.eig(U)
        j = int(np.argmax(-np.angle(ev)))
        v = vec[:, j]*np.exp(-1j*np.angle(vec[0, j]))
        p1[i], p2[i], w[i] = v[0], v[1], -np.angle(ev[j])
    return p1, p2, w


def taper(n):
    return np.hanning(n + 2)[1:-1]**2


def run(rule, rx, ry, seam, kind):
    th, q0 = P.TH, P.Q0
    if kind == 'w6b':          # the packet of sim_wilson's W6b: sigma_y = 12/q0, 4 sigma margins, sharp cut at the seam, N = 244
        N, sy, marg = 4*int(round(2*math.pi*4.5/q0/4)), 12.0/q0, 4
    else:
        N, sy, marg = 128, 8.0/q0, 7
    NY = 4*int(math.ceil(marg*sy))
    mesh = TD.build(2.0/NY if seam else 0.0, 'wall', dict(NY=NY, NB=N, SEC=(0, N)))
    assert mesh['nd'] == (1 if seam else 0)
    Ns, off, tot = mesh['N'], mesh['off'], mesh['tot']
    t0 = time.time()
    XH, YH = YM.operators(mesh, rule, th, rx, ry)
    tb = time.time() - t0
    yr = np.arange(NY)
    env = np.exp(-((yr - NY/4)**2)/(4*sy*sy) + 1j*q0*yr)
    qy = 2*np.pi*np.fft.fftfreq(NY)
    Gq = np.fft.fft(env)
    keep = np.abs(qy - q0) < 8.0/sy
    c1, c2 = np.zeros(NY, complex), np.zeros(NY, complex)
    s1, s2, w = spinor(qy[keep], th, rx, ry)
    c1[keep], c2[keep] = Gq[keep]*s1, Gq[keep]*s2
    f1, f2 = np.fft.ifft(c1), np.fft.ifft(c2)
    yy = np.repeat(np.arange(NY), Ns)
    ph = np.ones(tot, complex)
    ph[yy >= NY//2] = 0.0
    psi = np.concatenate([f1[yy]*ph, f2[yy]*ph])
    psi /= math.sqrt((np.abs(psi)**2).sum())
    h = 1e-4
    wq = lambda k: spinor(np.array([k]), th, rx, ry)[2][0]
    vy = (wq(q0 + h) - wq(q0 - h))/(2*h)
    T = int(round((NY/2)/vy))
    psi = YM.evolve(XH, YH, psi, T)
    p1, p2 = psi[:tot], psi[tot:]
    dens = np.abs(p1)**2 + np.abs(p2)**2
    norm = float(dens.sum())
    rowp = np.add.reduceat(dens, off[:-1])
    near = float(rowp[NY//2 - 20:NY//2 + 20].sum())
    left = inter = 0.0
    box = dict(G=0.0, Y=0.0, X=0.0, M=0.0, H=0.0, other=0.0)
    wtot = 0.0
    box64 = dict(G=0.0, Y=0.0, Xall=0.0, tot=0.0)

    def tp64(n, m=64):
        w = np.ones(n)
        r = np.sin(0.5*np.pi*(np.arange(m) + 0.5)/m)**4
        w[:m], w[n - m:] = r, r[::-1]
        return w
    dd = lambda a, K: np.abs((a - K + np.pi) % (2*np.pi) - np.pi)
    q4 = math.pi/4
    for lo, hi in ((0, NY//2), (NY//2, NY)):
        n = int(Ns[lo])
        k = 2*np.pi*np.fft.fftfreq(n)
        ky = 2*np.pi*np.fft.fftfreq(hi - lo)
        KX, KY = np.meshgrid(k, ky, indexing='xy')            # arrays (rows, columns)
        tp = taper(hi - lo)[:, None]
        for f in (p1, p2):
            b = f[off[lo]:off[hi]].reshape(hi - lo, n)
            Pk = (np.abs(np.fft.fft(b, axis=1))**2).sum(0)/n
            left += float(Pk.sum() - Pk[0])
            inter += float(Pk[np.abs(k) > q4].sum())
            # POST-HOC second reading (added after the first complete set of runs, results/runs_first/): rows tapered over 64 rows only at
            # each end of the block (Hann^2 ramps), so that waves scattered sideways (which stay near the seam) are counted too
            S = np.abs(np.fft.fft2(b*tp64(hi - lo)[:, None]))**2/b.size
            for nm, m in (('G', (dd(KX, 0) < q4) & (dd(KY, 0) < q4)), ('Y', (dd(KX, 0) < q4) & (dd(KY, np.pi) < q4)),
                          ('Xall', dd(KX, 0) >= q4)):
                box64[nm] += float(S[m].sum())
            box64['tot'] += float(S.sum())
            S = np.abs(np.fft.fft2(b*tp))**2/b.size
            wtot += float(S.sum())
            sel = {}
            sel['G'] = (dd(KX, 0) < q4) & (dd(KY, 0) < q4)
            sel['Y'] = (dd(KX, 0) < q4) & (dd(KY, np.pi) < q4)
            sel['X'] = (dd(KX, np.pi) < q4) & (dd(KY, 0) < q4)
            sel['M'] = (dd(KX, np.pi) < q4) & (dd(KY, np.pi) < q4)
            sel['H'] = (dd(np.abs(KX), np.pi/2) < q4) & (dd(np.abs(KY), np.pi/2) < q4)
            done = np.zeros_like(sel['G'])
            for nm in ('G', 'Y', 'X', 'M', 'H'):
                box[nm] += float(S[sel[nm]].sum())
                done |= sel[nm]
            box['other'] += float(S[~done].sum())
    return dict(rule=rule, rx=rx, ry=ry, seam=seam, kind=kind, N=N, NY=NY, T=T, vy=vy, w0=float(wq(q0)), tot=int(tot), left=left, inter=inter, nerr=abs(norm - 1),
                near=near, box=box, wtot=wtot, box64=box64, nnz=(int(XH.nnz), int(YH.nnz)), t_build=tb, t_run=time.time() - t0)


if __name__ == '__main__':
    name, rule, rx, ry, seam, kind = sys.argv[1], sys.argv[2], float(sys.argv[3]), float(sys.argv[4]), int(sys.argv[5]), sys.argv[6]
    r = run(rule, rx, ry, seam, kind)
    os.makedirs(os.path.join(P.HERE, 'results', 'runs'), exist_ok=True)
    json.dump(r, open(os.path.join(P.HERE, 'results', 'runs', name + '.json'), 'w'), indent=1)
    print(name, json.dumps({k: v for k, v in r.items()}), flush=True)
