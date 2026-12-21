# tiny check: two-component walk; each cell's mixing step is skipped at random with probability eps (0/1 funding),
# compared with the smooth rule theta*f.  Coherent share |<smooth|random>|^2 against exp(-c eps(1-eps) theta^2 t).
import numpy as np
rng=np.random.default_rng(3); N=4096; x=np.arange(N)
def run(theta,eps,T,k=0.05,sig=150.):
    R=np.exp(-((x-N/2)/sig)**2/2+1j*k*x).astype(complex); L=np.zeros(N,complex); n=np.sqrt(np.sum(abs(R)**2)); R/=n
    R2,L2=R.copy(),L.copy(); cs,ss=np.cos(theta*(1-eps)),1j*np.sin(theta*(1-eps)); c1,s1=np.cos(theta),1j*np.sin(theta)
    for t in range(T):
        R2,L2=cs*R2+ss*L2, ss*R2+cs*L2; R2=np.roll(R2,1); L2=np.roll(L2,-1)
        f=rng.random(N)>=eps; c=np.where(f,c1,1.0); s=np.where(f,s1,0.0)
        R,L=c*R+s*L, s*R+c*L; R=np.roll(R,1); L=np.roll(L,-1)
    ov=np.vdot(R2,R)+np.vdot(L2,L); return abs(ov)**2, np.sum(abs(R)**2+abs(L)**2)
for theta,eps,T in ((0.2,0.05,400),(0.2,0.05,800),(0.1,0.05,1600),(0.2,0.0125,1600),(0.05,0.05,3200)):
    F,nrm=run(theta,eps,T); c=-np.log(F)/(eps*(1-eps)*theta**2*T)
    print(f"theta={theta} eps={eps} T={T}: coherent share {F:.4f}, norm {nrm:.6f}, -ln F / (eps(1-eps) theta^2 T) = {c:.3f}")
