# POST-HOC diagnostic of the sector reading: where in k-space is the power outside the Gamma box?
import sys, math, numpy as np
sys.path.insert(0, '..')
import s_lib as S, s_prereg as PR
def fields(c, q0, rule, geo, th=0.0):
    NY, BX_NEAR, BX_FAR, sig = geo['NY'], geo['BX_NEAR'], geo['BX_FAR'], geo['sig']
    mesh = S.build(c, 'golden', geo); ra = S.rule_arrays(mesh, rule)
    N, off, tot = mesh['N'], mesh['off'], mesh['tot']
    yy = np.repeat(np.arange(NY), N); jj = np.arange(tot) - off[yy]
    x, y = np.meshgrid(np.arange(BX_NEAR), np.arange(NY), indexing='ij')
    g = np.exp(-((x - BX_NEAR/2)**2 + (y - NY/2)**2)/(4*sig**2))*np.exp(1j*q0*x)
    qx = 2*np.pi*np.fft.fftfreq(BX_NEAR)[:, None]; qy = 2*np.pi*np.fft.fftfreq(NY)[None, :]
    G = np.fft.fft2(g); Q1, Q2, W = S.band_proj(G, G, qx, qy, th)
    b1, b2 = np.fft.ifft2(Q1), np.fft.ifft2(Q2); nrm = math.sqrt((abs(b1)**2 + abs(b2)**2).sum()); b1, b2 = b1/nrm, b2/nrm
    p1, p2 = np.zeros(tot, complex), np.zeros(tot, complex); near = jj < BX_NEAR
    p1[near], p2[near] = b1[jj[near], yy[near]], b2[jj[near], yy[near]]
    T = int(round((N[NY//2] - BX_FAR/2 - BX_NEAR/2)/2.0))
    S.step(mesh, ra, p1, p2, th, T)
    jr = N[yy] - 1 - jj; far = jr < BX_FAR
    WX = BX_FAR + BX_NEAR
    r1, r2 = np.zeros((WX, NY), complex), np.zeros((WX, NY), complex)
    xf = BX_FAR - 1 - jr[far]
    r1[xf, yy[far]], r2[xf, yy[far]] = p1[far], p2[far]
    r1[BX_FAR + jj[near], yy[near]], r2[BX_FAR + jj[near], yy[near]] = p1[near], p2[near]
    return r1, r2
def split(r1, r2, tapx, tapy, th=0.0):
    WX, NY = r1.shape
    win = S._taper(WX, tapx)[:, None]*S._taper(NY, tapy)[None, :]
    qx = 2*np.pi*np.fft.fftfreq(WX)[:, None]; qy = 2*np.pi*np.fft.fftfreq(NY)[None, :]
    R1, R2 = np.fft.fft2(r1*win)/math.sqrt(WX*NY), np.fft.fft2(r2*win)/math.sqrt(WX*NY)
    P = np.abs(R1)**2 + np.abs(R2)**2
    QX, QY = np.broadcast_arrays(qx, qy)
    out = {}
    d = lambda a, K: np.abs((a - K + np.pi) % (2*np.pi) - np.pi)
    for name, (KX, KY) in dict(G=(0, 0), X=(np.pi, 0), Y=(0, np.pi), M=(np.pi, np.pi), Hpp=(np.pi/2, np.pi/2), Hpm=(np.pi/2, -np.pi/2), Hmp=(-np.pi/2, np.pi/2), Hmm=(-np.pi/2, -np.pi/2)).items():
        out[name] = P[(d(QX, KX) < np.pi/4) & (d(QY, KY) < np.pi/4)].sum()
    out['rest'] = P.sum() - sum(out.values())
    return out
rule = sys.argv[1]; q = float(sys.argv[2])
ref = fields(0.0, q, 'reflect', PR.GEOA); r = fields(PR.C_A, q, rule, PR.GEOA)
for tx, ty in ((32, 32), (64, 96), (96, 128)):
    a, b = split(*ref, tx, ty), split(*r, tx, ty)
    print(f'taper x {tx}, y {ty}:  ' + '  '.join(f'{k} {b[k]:.2e} (ref {a[k]:.1e})' for k in b))
np.save(f'diag2_{rule}_{q:g}.npy', np.abs(r[0])**2 + np.abs(r[1])**2)
