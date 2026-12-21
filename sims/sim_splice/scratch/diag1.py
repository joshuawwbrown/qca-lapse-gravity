# diagnostic of the READING on the stored old rule W16r (no new rule)
import sys, math, numpy as np
sys.path.insert(0, '..')
import s_lib as S
GEO = dict(NY=480, NB=1300, SEC=(380, 700), BX_NEAR=360, BX_FAR=560, sig=36.0)
c, q0, th = 0.1, 0.4, 0.0
mesh = S.build(c, 'golden', GEO); ra = S.rule_arrays(mesh, 'W16r')
NY, BX_NEAR, BX_FAR, sig = GEO['NY'], GEO['BX_NEAR'], GEO['BX_FAR'], GEO['sig']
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
d = abs(p1)**2 + abs(p2)**2
jr = N[yy] - 1 - jj; far = jr < BX_FAR
xf = BX_FAR - 1 - jr
print('far block: x<32 %.3e, y<32 %.3e, y>=448 %.3e' % (d[far & (xf < 32)].sum(), d[far & (yy < 32)].sum(), d[far & (yy >= 448)].sum()))
print('near block: j>=328 %.3e, y<32 %.3e, y>=448 %.3e, total near %.3e' % (d[near & (jj >= 328)].sum(), d[near & (yy < 32)].sum(), d[near & (yy >= 448)].sum(), d[near].sum()))
prof = np.bincount(yy[far], weights=d[far], minlength=NY)
print('far block y-profile: mean y %.1f, sd %.1f; rows 400-447 %.3e, 448-479 %.3e' % ((prof*np.arange(NY)).sum()/prof.sum(), math.sqrt((prof*np.arange(NY)**2).sum()/prof.sum() - ((prof*np.arange(NY)).sum()/prof.sum())**2), prof[400:448].sum(), prof[448:].sum()))
