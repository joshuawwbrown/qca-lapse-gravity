"""Preregistered matched-product scan. SI except function arguments d,s in micrometres."""
from itertools import product
import json
from math import log,sqrt,asinh,sin
from scipy.integrate import quad
from scipy.optimize import brentq
from pair import PAIRS, M, G, C, HBAR

eps=2.**-127
hold,ramp=.5,.02

def contrast(d,s):
    r=sqrt(d*d+s*s)
    return 1.e6*s*s/(d*r*(r+d))

def margin(d):
    a,b=PAIRS['half']
    ratios=[G*m/C**2*contrast(d,10)/eps for m in (a,b,sqrt(a*b))]
    valid=ratios[0]>1>ratios[1] and ratios[2]>1
    return dict(d=d,ratios=ratios,valid=valid,margin=min(abs(log(x)) for x in ratios))

def integrated(d,s,which,mode):
    ma,mb=PAIRS[which]
    coefficient=2*G*ma*mb/HBAR
    critical=[eps*C*C/(G*m) for m in (ma,mb)]
    def rate(fraction):
        z=contrast(d,s*fraction)
        if mode=='ordinary': return coefficient*z
        if mode=='both': return coefficient*z*(z>=max(critical))
        if mode=='either': return coefficient*z*(z>=min(critical))
        if mode=='midpoint': return coefficient*z*sum(z>=t for t in critical)/2
        if mode=='continuous': return coefficient*max(z-max(critical),0.)
        raise ValueError(mode)
    crosses=sorted(set(brentq(lambda u:contrast(d,s*u)-t,0.,1.) for t in critical if t<contrast(d,s)))
    val,err=quad(rate,0.,1.,epsabs=1.e-13,epsrel=1.e-13,points=crosses)
    phi=hold*rate(1.)+2*ramp*val
    # An independent closed ramp integral for the benchmark.
    exact=coefficient*(hold*contrast(d,s)+2*ramp*1.e6*(1/d-asinh(s/d)/s))
    if mode=='ordinary': assert abs(phi-exact)<1.e-13
    return dict(phase=phi,hold_only=hold*rate(1.),ramp=2*ramp*val,ideal_negativity=abs(sin(phi/2))/2)

if __name__=='__main__':
    scores=list(map(margin,[33,34,35]))
    d=max((x for x in scores if x['valid']),key=lambda v:v['margin'])['d']
    print('Candidate scores',scores,'selected d (um)',d)
    print('eps',eps,'hold, each ramp',hold,ramp,'masses',PAIRS)
    rows=[]
    for which in ('balanced','half'):
        for mode in ['ordinary','both','either','midpoint','continuous']:
            t=integrated(d,10,which,mode)
            # Fixed common arm spacing and longitudinal offset. All 5 responses
            # increase with s and decrease with d between their switches.
            corners=[integrated(d*x,10*y,which,mode)['phase'] for x,y in product((.99,1.01),repeat=2)]
            row=dict(pair=which,model=mode,**t,low=min(corners),high=max(corners))
            print('%9s %10s phi=%.10g  [%.10g, %.10g]   hold %.10g   N %.10g' %
                  (which,mode,t['phase'],min(corners),max(corners),t['hold_only'],t['ideal_negativity']))
            rows.append(row)
    with open('results/scan.json','w') as f:
        json.dump(dict(scores=scores,selected=d,rows=rows),f,indent=2)
