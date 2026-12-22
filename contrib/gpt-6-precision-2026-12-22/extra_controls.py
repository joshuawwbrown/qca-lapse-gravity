"""Additional path-only interventions and derived design estimates."""
from math import log2, sqrt, sin, ceil, exp
import json
import numpy as np
from exchange import state,basis,frame,dist,modes,splits
from pair import M,C,G

permutation=[1,0,3,2,5,4]
errors=[]
for s in sorted(set(splits)):
    for mode in modes:
        for side,deadline in [('A',4),('B',8)]:
            plus=(basis[0]+basis[1])/sqrt(2)
            prod=np.outer(plus,basis[0]) if side=='A' else np.outer(basis[0],plus)
            for a in (prod,np.eye(6)/sqrt(6)):
                b=np.take(a,permutation,axis=1 if side=='A' else 0)
                v,w=frame(state(a),s,mode),frame(state(b),s,mode)
                for _ in range(deadline):
                    errors.append(dist(next(v),next(w),side))
print('path-only prearrival site+port comparisons',len(errors),'max',max(errors))
assert max(errors)<=1.e-14
surface=G*M/(C*C*1.e-6)
print('surface proxy',surface,-log2(surface),'bits, right-angle span (um)',250*sqrt(2))
for row in json.load(open('results/pair.json'))['rows']:
    if row['p'][0]!=.5: continue
    if ((row['geometry']=='parallel33' and row['masses'] in ['half','balanced']) or
        (row['geometry']=='perpendicular15' and row['masses']=='half')) and row['bits']==127:
        print(row['geometry'],row['masses'],'-log2 contrasts',[-log2(row[k][0]) for k in ('contrast_A_to_B','contrast_B_to_A')])
        print('rates times 0.5 s',row['ab'][0]*.5,row['ba'][0]*.5)
q=exp(-.1*.54)
print('Witness q at 0.1/s',q)
for row in json.load(open('results/scan.json'))['rows']:
    f=sin(row['phase']/2)
    minimum=sqrt(1+f*f)-f
    n=ceil(25*2*(1-f*f)/(2*f)**2) if f else None
    print(row['pair'],row['model'],'W',1+2*f,'min q (strict)',minimum,'N per setting',n,'W at 0.1/s',q*q+2*q*f)
