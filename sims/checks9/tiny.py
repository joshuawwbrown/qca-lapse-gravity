import numpy as np, itertools, math, time
# (1) tritter permanents (Fourier), 3 photons one per input
w=np.exp(2j*np.pi/3); U=np.array([[1,1,1],[1,w,w*w],[1,w*w,w]])/np.sqrt(3)
def perm(M):
    n=len(M); return sum(np.prod([M[i,p[i]] for i in range(n)]) for p in itertools.permutations(range(n)))
out={}
for occ in [(1,1,1),(3,0,0),(0,3,0),(0,0,3),(2,1,0),(2,0,1),(1,2,0),(0,2,1),(1,0,2),(0,1,2)]:
    rows=[i for i,n in enumerate(occ) for _ in range(n)]
    M=U[np.ix_(rows,[0,1,2])]; out[occ]=abs(perm(M))**2/np.prod([math.factorial(n) for n in occ])
print('tritter:',{k:round(v,9) for k,v in out.items()},'sum',round(sum(out.values()),12))
# fermions: determinant
print('fermion tritter P(111)=',abs(np.linalg.det(U))**2)
# HOM, T=0.6, bosons / fermions / cap=delete double occupancy then renormalise
for T in (0.5,0.6):
    t,r=np.sqrt(T),np.sqrt(1-T); B=np.array([[t,1j*r],[1j*r,t]])
    p11=abs(perm(B))**2; p20=abs(perm(B[[0,0]]))**2/2; p02=abs(perm(B[[1,1]]))**2/2
    print(f'HOM T={T}: bosons P(1,1)={p11:.4f} P(2,0)={p20:.4f} P(0,2)={p02:.4f}; fermions P(1,1)={abs(np.linalg.det(B))**2:.4f}; cap=delete+renormalise: surviving norm {p11:.4f} -> P(1,1)={"undefined (norm 0)" if p11<1e-15 else 1.0}')
# (2) isometric birth C^2 -> C^3 (parent, newborn, parent), volumes V,V -> V',v,V' with 2V'+v=2V
for vfrac in (0.5,2/3,1.0):
    V=1.0; v=vfrac; Vp=(2*V-v)/2; s=np.sqrt(Vp/V); b=np.sqrt(v/V)/2; e=(-s+np.sqrt(s*s+2*b*b))/2; a=e+s
    M=np.array([[a,-e],[b,b],[-e,a]]); 
    print(f'birth v/V={vfrac:.3f}: a={a:.4f} b={b:.4f} e={e:.4f}; |M^T M - 1|={abs(M.T@M-np.eye(2)).max():.1e}; uniform (1,1)->{np.round(M@[1,1],4)} wanted {np.round([s,2*b,s],4)}')
    # naive rules: copy (newborn = mean, parents keep) ; share-positive (density-preserving interpolation, no cross term)
    C=np.array([[1,0],[.5,.5],[0,1]]); print('    copy rule norm^2 of (1,1):',np.sum((C@[1,1])**2)/2, ' of (1,-1):',np.sum((C@[1,-1])**2)/2)
    P=np.array([[s,0],[b,b],[0,s]]); print('    positive share norm^2 of (1,1):',np.sum((P@[1,1])**2)/2,' of (1,-1):',np.sum((P@[1,-1])**2)/2)
# (3) Bell (|HH>+|VV>)/sqrt2, Alice PBS, a birth in the H arm with copy rule (amplitude duplicated), then renormalise
aH=np.array([1,1])/np.sqrt(2)  # H branch now in two cells, each with the full copied amplitude 1/sqrt2
pH=np.sum(aH**2); pV=0.5; print('copy rule: Bob P(H)=',pH/(pH+pV),' (isometric share: 0.5)')
# (6) random-funding estimate
hbar=1.0546e-34; eV=1.602e-19; tP=5.39e-44; eps=6.96e-10
for name,A in (('neutron',1.0087),('Rb-87',86.91),('Cs-133',132.9)):
    om=A*931.494e6*eV/hbar; print(f'{name}: mc^2/hbar={om:.3e} rad/s, theta per Planck tick={om*tP:.2e}, rate eps*theta^2/tP={eps*(om*tP)**2/tP:.3e} /s')
# timing of a 1D two-component walk step, N=40000
N=40000; R=np.zeros(N,complex); L=np.zeros(N,complex); x=np.arange(N); R[:]=np.exp(-((x-N/2)/2000.)**2+0.0025j*x); th=0.05*(1-1.4e-7*x)
c,s=np.cos(th),1j*np.sin(th); t0=time.time()
for _ in range(2000):
    R,L=c*R+s*L, s*R+c*L; R=np.roll(R,1); L=np.roll(L,-1)
dt=(time.time()-t0)/2000; print(f'numpy walk step N={N}: {dt*1e6:.0f} us/tick -> 2.4e5 ticks = {dt*2.4e5/60:.1f} min; norm drift {np.sum(abs(R)**2+abs(L)**2)/ (np.sqrt(np.pi/2)*2000) -1:.1e}')
