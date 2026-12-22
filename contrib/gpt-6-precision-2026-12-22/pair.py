"""Compatibility of fixed two-way phase demands in a static point-path model."""
from decimal import Decimal as D, getcontext
from itertools import combinations, product
from math import sqrt
import json
import numpy as np

getcontext().prec=60
# Same rounded constants as sims/sim_dec21/common.py. Positions in micrometres.
G, C, HBAR = 6.67430e-11, 299792458., 1.054571817e-34
M=1.e-14
PAIRS={'equal':(M,M),'half':(M,M/2),'balanced':(M/sqrt(2),)*2}
def invdist(a,b):
    return 1.e6/np.linalg.norm(np.array(a)[:,None,:]-np.array(b)[None,:,:],axis=2)

def table(k,ma,mb,p,q,eps):
    raw=G*ma*mb/HBAR*k
    # Source A varies vertically in each column. Source B varies across each row.
    # With >2 paths use an explicit extension, merge all iff the diameter is small.
    ca=G*ma/C**2*np.ptp(k,axis=0)
    cb=G*mb/C**2*np.ptp(k,axis=1)
    ab=np.where(ca[None,:]<eps,(p@raw)[None,:],raw)
    ba=np.where(cb[:,None]<eps,(raw@q)[:,None],raw)
    return raw,ab,ba,ca,cb

def sub(t,i,j,k,l):
    return (t[i,k]-t[j,k])-(t[i,l]-t[j,l])
def mixed(t):
    return np.array([sub(t,i,j,k,l) for i,j in combinations(range(len(t)),2)
                    for k,l in combinations(range(t.shape[1]),2)])

def center(t,p,q):
    return t-(t@q)[:,None]-(p@t)[None,:]+p@t@q

def project(raw,ab,ba,p,q):
    return ((raw@q)[:,None]+(p@raw)[None,:]-p@raw@q
            + (center(ab,p,q)+center(ba,p,q))/2)

def independent(a,b,ma,mb,p,q,eps):
    # Independent scalar decimal implementation. Convert stated coordinates via strings.
    ma,mb,eps=D(str(ma)),D(str(mb)),D(str(eps))
    p,q=([D(str(u)) for u in r] for r in (p,q))
    p[-1]=1-sum(p[:-1])
    q[-1]=1-sum(q[:-1])
    r=[[sum((D(str(x))-D(str(y)))**2 for x,y in zip(i,j)).sqrt()*D('1e-6')
       for j in b] for i in a]
    def demand(r,source,receiver,prob):
        z=[]
        for rr in zip(*r):
            potential=[D(str(G))*source/(D(str(C))**2*x) for x in rr]
            if max(potential)-min(potential)<eps:
                potential=[sum(w*v for w,v in zip(prob,potential))]*len(prob)
            z.append([v*receiver*D(str(C))**2/D(str(HBAR)) for v in potential])
        return np.array(z,dtype=object).T
    return [np.array(mixed(t),float) for t in (demand(r,ma,mb,p),demand(list(zip(*r)),mb,ma,q).T)]

def ancilla(H,p,q):
    # Isolated remote reference purifies an equal mixture of two states with the same probabilities.
    w=np.sqrt(np.outer(p,q))*np.exp(.5j*H)
    v=np.stack([w,w*np.exp(1j*np.arange(w.size).reshape(w.shape))]).reshape(2,-1)/sqrt(2)
    rho=v.T@v.conj()
    u=np.array([[1,1j],[1j,1]])/sqrt(2)
    t=u@v
    return abs(np.vdot(v,v)-1),np.abs(np.linalg.eigvalsh(rho-t.T@t.conj())).sum()/2

def large(v):
    return float(np.max(abs(v)))

def case(label,a,b,which,exponent,p,q):
    ma,mb=PAIRS[which]
    eps=0. if exponent=='zero' else float('inf') if exponent=='infty' else 2.**(-exponent)
    k=invdist(a,b)
    raw,ab,ba,ca,cb=table(k,ma,mb,p,q,eps)
    H=project(raw,ab,ba,p,q)
    scale=large(raw)
    mab,mba=mixed(ab),mixed(ba)
    precision=independent(a,b,ma,mb,p,q,eps)
    checks=dict(decimal=max(large(mab-precision[0]),large(mba-precision[1]))/scale,
        equal_residual=large(center((H-ab)+(H-ba),p,q))/scale,
        local=max(large((H-ba)@q),large(p@(H-ab)))/scale,
        exchange=large(H-project(*table(k.T,mb,ma,q,p,eps)[:3],q,p).T)/scale)
    permutations=[]
    for i,j in [(slice(None,None,-1),slice(None)),(slice(None),slice(None,None,-1))]:
        hp=project(*table(k[i,j],ma,mb,p[i],q[j],eps)[:3],p[i],q[j])
        permutations.append(large(hp-H[i,j])/scale)
    checks['permute']=max(permutations)
    kid=np.insert(k,0,k[0],axis=0)
    pp=np.r_[p[0]/2,p[0]/2,p[1:]]
    hd=project(*table(kid,ma,mb,pp,q,eps)[:3],pp,q)
    checks['duplicate']=large(hd-np.insert(H,0,H[0],axis=0))/scale
    norm,tv=ancilla(H,p,q)
    checks.update(norm=float(norm),remote=float(tv))
    mismatch=large(mab-mba)/scale
    return dict(geometry=label,masses=which,bits=exponent,p=p.tolist(),q=q.tolist(),
                a_um=a,b_um=b,contrast_A_to_B=ca.tolist(),contrast_B_to_A=cb.tolist(),
                bare=mixed(raw).tolist(),ab=mab.tolist(),ba=mba.tolist(),common=mixed(H).tolist(),
                mismatch=mismatch,compatible=mismatch<=1e-12,checks=checks)

def cases():
    for d in (30,33,34,35,40,50):
        for label,by in [('parallel',(-5,5)),('offset',(-1,4))]:
            yield label+str(d),[(0,-5),(0,5)],[(d,y) for y in by],(127,)
    for a,sign in product((5,15),(-1,1)):
        s=a/sqrt(2)
        yield ('perpendicular' if sign<0 else 'bisector')+str(a),[(250,0),(0,250)],[(s,s*sign),(-s,-s*sign)],(127,129,130)
    yield 'three',[(0,-5),(0,0),(0,5)],[(35,-4),(35,2),(35,5)],(127,)

if __name__=='__main__':
    rows=[]
    for label,a,b,bits in cases():
        for which,exponent,(pa,pb) in product(PAIRS,('zero','infty',*bits),[(.5,.5),(.23,.61)]):
            p=lambda v: np.array([v,1-v]) if len(a)==2 else np.array([v,(1-v)*.4,(1-v)*.6])
            rows.append(case(label,a,b,which,exponent,p(pa),p(pb)))
    cmax={k:max(r['checks'][k] for r in rows) for k in rows[0]['checks']}
    print('G, c, hbar, source M, masses (kg)',G,C,HBAR,M,PAIRS)
    print('eps by assumed bits',[(n,2.**(-n)) for n in (117,127,129,130)])
    print('numerical maxima',cmax)
    for tag in ['parallel','offset','bisector','perpendicular','three']:
        for w in PAIRS:
            group=[r for r in rows if isinstance(r['bits'],int) and r['geometry'].startswith(tag) and r['masses']==w]
            print(tag,w,'incompatible',sum(not r['compatible'] for r in group),'of',len(group))
    print('geometry, mass, bits, first field contrasts, bare, A to B, B to A, proposed common mixed rates [rad/s]')
    for r in rows:
        if not isinstance(r['bits'],int) or r['p'][0]!=.5: continue
        print(r['geometry'],r['masses'],r['bits'],*('%.10g'%r[k][0] for k in ('contrast_A_to_B','contrast_B_to_A','bare','ab','ba','common')))
    controls=[r for r in rows if isinstance(r['bits'],str)]
    assert all(r['compatible'] for r in controls)
    assert all(max(abs(x-y) for x,y in zip(r['common'],r['bare']))<1.e-12 if r['bits']=='zero'
               else max(map(abs,r['common']))<1.e-12 for r in controls)
    assert all(r['compatible'] for r in rows if r['geometry'].startswith('parallel') and r['masses']!='half')
    assert any(not r['compatible'] and r['masses']=='half' for r in rows)
    assert all(max(map(abs,r['bare']+r['ab']+r['ba']))<1e-12 for r in rows if r['geometry'].startswith('bisector'))
    assert all(v<=(1.e-14 if k in ('norm','remote') else 1.e-12) for k,v in cmax.items())
    tri=[0.,.75,1.5]
    mat=[[abs(x-y)<1 for y in tri] for x in tri]
    print('Pairwise closeness in epsilon units',tri,mat,'transitive?',mat[0][2])
    print('total',len(rows),'controls',len(controls),'incompatible',sum(not r['compatible'] for r in rows))
    with open('results/pair.json','w') as f:
        json.dump(dict(maxima=cmax,rows=rows),f,indent=1,allow_nan=False)
