# Experiment 1, independent cross-check: exact steady state in the frame of a uniformly moving sink, by Fourier transform.
#   wave (telegraph) T layer:  psi_tt + gam psi_t = c^2 lap psi + c^2 s,   j = grad psi,   u = -(psi_t + gam psi)/c^2
#   diffusion T layer:         u_t = D lap u - s,                          j = -D grad u
# with s = S rho(x - v t), rho a Gaussian of width 3 cells, S = 1.  d/dt -> -v d/dx.
# Readings: level pull g = -grad u (rule 3, linearised: toward lower T);  current pull g = j.
import numpy as np, sys, json
c, W = 0.5, 3.0
Lx, Ly = 8192, 2048
kx = 2*np.pi*np.fft.fftfreq(Lx)[:, None]; ky = 2*np.pi*np.fft.rfftfreq(Ly)[None, :]
k2 = kx**2 + ky**2
rho_k = np.exp(-k2*W*W/2)                       # normalised Gaussian (sum = 1)
x = np.arange(Lx); x[x > Lx//2] -= Lx; y = np.arange(Ly); y[y > Ly//2] -= Ly
rho = np.exp(-(x[:, None]**2 + y[None, :]**2)/(2*W*W)); rho /= rho.sum()
def fields(model, v, par):
    with np.errstate(divide='ignore', invalid='ignore'):
        if model == 'wave':
            psi = c*c*rho_k/(c*c*k2 - v*v*kx**2 - 1j*par*v*kx); psi[0, 0] = 0
            u = (1j*v*kx - par)*psi/(c*c); jx, jy = 1j*kx*psi, 1j*ky*psi
        else:
            u = -rho_k/(par*k2 - 1j*v*kx); u[0, 0] = 0
            jx, jy = -par*1j*kx*u, -par*1j*ky*u
    inv = lambda f: np.fft.irfft2(f, s=(Lx, Ly))
    return inv(-1j*kx*u), inv(-1j*ky*u), inv(jx), inv(jy)
def numbers(model, v, par, ds=(20, 40, 80)):
    Lgx, Lgy, Cgx, Cgy = fields(model, v, par)
    out = dict(model=model, v=v, par=par, Fself_level=float((rho*Lgx).sum()), Fself_cur=float((rho*Cgx).sum()))
    for d in ds:
        out[f'L{d}'] = [float(Lgx[d, 0]), float(Lgx[-d, 0]), float(Lgx[0, d]), float(Lgy[0, d])]   # ahead, behind, abeam_x, abeam_y
        out[f'C{d}'] = [float(Cgx[d, 0]), float(Cgx[-d, 0]), float(Cgx[0, d]), float(Cgy[0, d])]
    return out
if __name__ == '__main__':
    res = []
    for v in (0.05, 0.15, 0.3):
        for g in (0.0, 1e-4, 3e-4, 1e-3, 3e-3, 0.01, 0.03, 0.1, 1.25):
            res.append(numbers('wave', v, g))
        res.append(numbers('diff', v, 0.2))
    json.dump(res, open('../checks3/out/e1_fft.json', 'w'))
    print("steady state by FFT.  pull toward the sink at 20 cells ahead / behind; asym = (behind-ahead)/(behind+ahead);")
    print("lag = angle by which the pull at 20 cells abeam points behind the sink's present position; Fself in units of S/(2 pi 20) (static current pull at 20 cells)")
    print(" model  v/c   gamma    | CURRENT reading: ahead    behind    asym     lag(deg)  Fself   | LEVEL reading: ahead      behind     lag(deg)  Fself")
    ref = 1/(2*np.pi*20)
    for r in res:
        a, b, ax_, ay_ = r['C20']; la, lb, lx, ly = r['L20']
        print(f" {r['model']:5s} {r['v']/c:4.1f}  {r['par']:7.4f}  |                 {-a/ref:8.4f}  {b/ref:8.4f}  {(b+a)/(b-a):+8.4f}  {np.degrees(np.arctan2(-ax_, -ay_)):+7.2f}  {r['Fself_cur']/ref:+8.4f} |              {-la/ref:+9.5f}  {lb/ref:+9.5f}  {np.degrees(np.arctan2(-lx, -ly)):+8.2f}  {r['Fself_level']/ref:+8.4f}")
