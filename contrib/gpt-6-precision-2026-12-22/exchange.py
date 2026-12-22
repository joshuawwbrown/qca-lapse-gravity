"""Finite adaptive phase circuit. Exact sparse state, endpoint labels then one word per site."""
import json
from math import sqrt, hypot, sin
from itertools import product
from collections import defaultdict
import numpy as np
from pair import G,C,HBAR,M

m=(M,M/sqrt(2),M/2)
D=33.
eps=2.**-127
splits=(0,4,8,10,8,4,0)
dt=.1
modes=('ordinary','both','midpoint','continuous')
empty=(0,)*5
pairs=list(product(range(6),repeat=2))
def delta(s):
    r=hypot(D,s)
    return 1.e6*s*s/(D*r*(D+r))
def flag(i,s):
    return int(G*m[i]*delta(s)>=C*C*eps)

def send(a,b,s,mode):
    if mode=='ordinary': return int(s!=0)
    if mode=='midpoint': return int(a or b)
    return a*b

def write_a(i,word,s,mode,force):
    # Low bit b, bits 1-2 sender's mass, bit 3 path only when needed.
    use=force or send(flag(i//2,s),word&1,s,mode)
    return word^((i//2+1)<<1)^((i%2)<<3 if use else 0)

def b_gate(j,word,s,mode,mean):
    # B never looks at A, only at B and its own incoming register.
    ia=((word>>1)&3)-1
    if ia<0: return 1.
    ib=j//2
    z=delta(s)
    if mode=='ordinary': g=z
    elif mode=='both': g=z*flag(ia,s)*flag(ib,s)
    elif mode=='midpoint': g=z*(flag(ia,s)+flag(ib,s))/2
    elif mode=='continuous': g=max(0.,z-eps*C*C/(G*min(m[ia],m[ib])))
    else: raise ValueError(mode)
    sign=1-2*((word>>3)^(j%2))
    phase=G*m[ia]*m[ib]*dt/HBAR*((1.e6/D-z/2)*mean+sign*g/2)
    return np.exp(1j*phase)

def ref(i,j,s,mode,mean=True):
    """Independent analytic expression using inverse distances in SI."""
    near=1/(D*1.e-6)
    far=1/sqrt((D*1.e-6)**2+(s*1.e-6)**2)
    x,y=m[i//2],m[j//2]
    ca,cb=(G*u*(near-far)/C**2 for u in (x,y))
    a,b=int(ca>=eps),int(cb>=eps)
    f={'ordinary':1.,'both':a*b,'midpoint':(a+b)/2,
       'continuous':max(0.,1-eps/min(ca,cb)) if min(ca,cb)>0. else 0.}[mode]
    return G*x*y*dt/(2*HBAR)*((near+far)*mean+(-1)**(i+j)*f*(near-far))

def state(v):
    return {(i,j,*empty):v[i,j] for i,j in pairs if v[i,j]!=0}

def hadamard(v):
    out=defaultdict(complex)
    for (i,*k),value in v.items():
        for h in range(2):
            out[(i-i%2+h,*k)]+=(-1)**(h*i)*value/sqrt(2)
    return out

def gate(v,side,s,mode,force):
    out={}
    for (i,j,*w),val in v.items():
        if side=='A':
            w[0]=write_a(i,w[0],s,mode,force)
        else:
            w[4]^=flag(j//2,s)
        out[(i,j,*w)]=val
    return out

def swap(v,l,r):
    out={}
    for (i,j,*w),val in v.items():
        w[l],w[r]=w[r],w[l]
        out[(i,j,*w)]=val
    return out

def frame(v,s,mode,mean=True,force=False,change=''):
    # Times count link swaps. At tick 8, B applies the phase before reversing the line.
    v=gate(v,'B',s,mode,force)
    yield v
    for leg in range(4):
        indices=range(4,0,-1) if leg%2==0 else range(4)
        for l in indices:
            r=l+(-1 if leg%2==0 else 1)
            v=swap(v,l,r)
            if r==0: v=gate(v,'A',s,mode,force)
            if r==4 and leg==1:
                v={k:x*b_gate(k[1],k[-1],s,mode,mean) for k,x in v.items()}
                if change=='during': v=hadamard(v)
            if r==4 and leg==3:
                v=gate(v,'B',s,mode,force)
                if change=='after': v=hadamard(v)
            yield v

def marginal(v,which):
    axes={'A':(0,2),'B':(1,6),'port':(6,)}[which]
    width=96 if len(axes)==2 else 16
    blocks=defaultdict(lambda:np.zeros(width,complex))
    for k,c in v.items():
        env=tuple(u for t,u in enumerate(k) if t not in axes)
        idx=k[axes[-1]]+(16*k[axes[0]] if len(axes)==2 else 0)
        blocks[env][idx]+=c
    amp=np.stack(list(blocks.values()))
    return amp.T@amp.conj()
def dist(v,w,side):
    return float(np.abs(np.linalg.eigvalsh(marginal(v,side)-marginal(w,side))).sum()/2)

def leftover(v):
    return float(sum(abs(x)**2 for k,x in v.items() if any(k[2:])))
def cleared(v):
    a=np.zeros((6,6),complex)
    for (i,j,*w),x in v.items():
        if not any(w): a[i,j]=x
    return a
def neg(a):
    return float((np.linalg.svd(a,compute_uv=False).sum()**2-1)/2)

basis=np.eye(6)
def fixed(i,j):
    a=np.zeros((6,6),complex)
    a[2*i:2*i+2,2*j:2*j+2]=.5
    return a
def schedule(v,mode,mean=True):
    v=state(v)
    for s in splits:
        for v in frame(v,s,mode,mean):
            e=abs(sum(abs(x)**2 for x in v.values())-1)
            check('norm',e)
        check('leftover',leftover(v))
    return cleared(v)

def check(name,value):
    errors[name]=max(errors.get(name,0.),float(value))

def validate(mode):
    U=np.array([[sum(ref(i,j,s,mode) for s in splits) for j in range(6)] for i in range(6)])
    check('exchange',np.max(abs(U-U.T)))
    mixed=np.exp(1j*np.arange(36).reshape((6,6))**2)/6
    inputs=[np.outer(basis[i],basis[j]) for i,j in pairs]+[mixed,np.eye(6)/sqrt(6)]
    for a in inputs:
        check('map',np.max(abs(schedule(a,mode)-a*np.exp(1j*U))))
    tags={}
    for i,j in product(range(3),repeat=2):
        u=U[2*i:2*i+2,2*j:2*j+2]
        phi=u[0,0]+u[1,1]-u[0,1]-u[1,0]
        o=schedule(fixed(i,j),mode)
        n=neg(o)
        check('path_negativity',abs(n-abs(sin(phi/2))/2))
        tags[str(i)+str(j)]=dict(phi=float(phi),neg=n)
    coherent=np.ones((6,6))/6
    full=schedule(coherent,mode)
    connected=schedule(coherent,mode,False)
    check('full_exchange',np.max(abs(full-full.T)))
    check('connected_map',np.max(abs(connected-coherent*np.exp(1j*np.array([
        [sum(ref(i,j,s,mode,False) for s in splits) for j in range(6)] for i in range(6)])))))
    return dict(tags=tags,full_site_neg=neg(full),connected_site_neg=neg(connected))

def causal(mode):
    off=on=0
    for s in sorted(set(splits)):
        for i,j in product(range(3),repeat=2):
            inputs=[state(np.outer(basis[2*i+t],basis[2*j])) for t in (0,1)]
            def at8(force):
                return dist(*(list(frame(v,s,mode,force=force))[8] for v in inputs),'port')
            active=send(flag(i,s),flag(j,s),s,mode)
            on+=active
            off+=1-active
            check('traffic',abs(at8(False)-active))
            check('ungated',abs(at8(True)-1))
        for side,deadline in [('A',4),('B',8)]:
            for st in (fixed(0,0),np.eye(6)/sqrt(6)):
                for shift in (1,2,4):
                    # Vary B for observing A and vice versa. Act locally before launch.
                    alt=np.roll(st,shift,axis=1 if side=='A' else 0)
                    v,w=[frame(state(a),s,mode) for a in (st,alt)]
                    for t,(x,y) in enumerate(zip(v,w)):
                        if t>=deadline: break
                        check('prearrival_'+side,dist(x,y,side))
    return dict(off=off,on=on)

if __name__=='__main__':
    errors={}
    data={}
    print('D,s [um], dt [s], eps',D,splits,dt,eps,'kg',m,'hops',16*len(splits))
    for mode in modes:
        row=validate(mode)
        row['traffic']=causal(mode)
        data[mode]=row
        print(mode,'fixed masses balanced',row['tags']['11'],'heavy/light',row['tags']['02'])
        print('  all-label site negativities including mean / connected only',row['full_site_neg'],row['connected_site_neg'],'frames',row['traffic'])
    def early(i):
        return state(np.outer(basis[i],(basis[0]+basis[1])/sqrt(2))*
                     np.exp(1j*np.array([[sum(ref(i,j,s,'ordinary') for s in splits) for j in range(6)]])))
    shortcut=dist(early(0),early(1),'B')
    leak={kind:leftover(list(frame(state(fixed(1,1)),10,'both',change=kind))[-1]) for kind in ('during','after')}
    print('shortcut',shortcut,'rotation test nonempty probability',leak)
    print('maxima',errors)
    with open('results/exchange.json','w') as f:
        json.dump(dict(data=data,errors=errors,shortcut=shortcut,leak=leak),f,indent=2)
    assert shortcut>1.e-3 and leak['during']>.1 and leak['after']<1.e-12
    assert all(v<(1.e-14 if k.startswith('prearrival') else 1.e-12) for k,v in errors.items())
    assert abs(data['both']['tags']['02']['neg'])<1.e-12
    assert data['midpoint']['tags']['02']['neg']>1.e-3 and data['both']['tags']['11']['neg']>1.e-3
    print('Implementation tests passed')
