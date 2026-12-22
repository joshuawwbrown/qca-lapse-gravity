"""Newtonian effective longitudinal motion with separately prescribed transverse paths."""
from math import sqrt
from scipy.integrate import quad
from scipy.optimize import brentq
import json

def terms(d):
    r = sqrt(d*d+1)
    return -(1/d + 1/r)/2, (1/d**2+d/r**3)/2, 1/d-1/r, -1/d**2+d/r**3

E = terms(3.)[2]
def contrast(z, model, side=None):
    """g, assumed dg/dz for the force. Some are deliberately inconsistent."""
    if model == 'Newton':
        return z, 1.
    if model == 'hard':
        return (z, 1.) if z >= E else (0., 0.)
    if model.startswith('soft'):
        u = max(0., min(1., z/E-.5))
        w = u*u*(3-2*u)
        return z*w, w + (6*u*(1-u)*z/E if model == 'soft_full' else 0)
    assert model == 'positive'
    return max(z-E, 0.), float(z>=E) if side is None else side

def energy_force(d, branch, model, side=None):
    m, dm, z, dz = terms(d)
    g, dg = contrast(z, model, side)
    # d=x_B-x_A. F_A = +dV/dd, F_B = -dV/dd.
    return m + branch*g/2, dm + branch*dg*dz/2

def work(model):
    def deriv(d):
        _, _, z, dz = terms(d)
        return contrast(z, model)[1]*dz
    def g(d):
        return contrast(terms(d)[2],model)[0]
    knots = [brentq(lambda d: terms(d)[2]-k*E,2,4) for k in [.5,1.,1.5]]
    value, _ = quad(deriv,4.,2.,points=knots,epsabs=2e-13,epsrel=2e-13)
    expected=g(2)-g(4)
    return dict(integral=value,delta=expected,error=expected-value,passed=abs(expected-value)<=1e-9)

def trial(model, branch, h, split=False):
    xa,xb,va,vb=-2.,2.,.4,-.4
    def step(dt,side=None):
        nonlocal xa,xb,va,vb
        f=energy_force(xb-xa,branch,model,side)[1]
        va+=dt*f/2
        vb-=dt*f/2
        xa+=dt*va
        xb+=dt*vb
        f=energy_force(xb-xa,branch,model,side)[1]
        va+=dt*f/2
        vb-=dt*f/2
    def energy():
        return .5*(va*va+vb*vb)+energy_force(xb-xa,branch,model)[0]
    start=energy()
    emax=pmax=0.
    events=0
    for _ in range(round(2./h)):
        d=xb-xa
        f=energy_force(d,branch,model)[1]
        def left(t):
            return d+(vb-va)*t-f*t*t-3.
        if d>3. and left(h)<=0.:
            events+=1
            if split:
                t=brentq(left,0.,h)
                step(t,0.)
                step(h-t,1.)
            else:
                step(h)
        else:
            step(h)
        emax=max(emax,abs(energy()-start))
        pmax=max(pmax,abs(va+vb))
    return dict(h=h,max_drift=emax,final_drift=energy()-start,max_p=pmax,d_final=xb-xa,crossings=events)

if __name__=='__main__':
    print('dimensionless e, e/2',E,E/2)
    out=dict(threshold=E,work={},motion={})
    for m in ('Newton','hard','soft_gated','soft_full','positive','positive_event'):
        model=m.split('_event')[0]
        if m==model:
            out['work'][m]=work(m)
            print('derivative integral',m,work(m))
        for b in (-1,1):
            rows=[trial(model,b,h,m!=model) for h in (.01,.005,.0025,.00125)]
            errors=[r['max_drift'] for r in rows]
            valid=all(r['crossings']==1 and r['max_p']<=1e-12 for r in rows)
            passed=valid and errors[-1]<=1e-6 and all(y<x or y<1e-13 for x,y in zip(errors,errors[1:]))
            print('%16s %+d'%(m,b), 'decreasing-step errors', ['%.6g'%v for v in errors], 'crossing and momentum',valid,'PASS' if passed else 'FAIL')
            out['motion'][m+str(b)]=dict(steps=rows,passed=passed)
    with open('results/motion.json','w') as fp:
        json.dump(out,fp,indent=2)
