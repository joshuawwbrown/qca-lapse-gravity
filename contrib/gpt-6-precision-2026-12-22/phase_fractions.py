"""Provide the planned fractional discrepancies, leaving the raw first-run tables intact."""
import json
with open('results/pair.json') as f:
    rows=json.load(f)['rows']
out=[]
for r in rows:
    if not isinstance(r['bits'],int): continue
    fractions=[abs(x-y)/abs(z) if abs(z)>1e-14 else None
               for x,y,z in zip(r['ab'],r['ba'],r['bare'])]
    out.append(dict(geometry=r['geometry'],masses=r['masses'],bits=r['bits'],
                    p=r['p'],q=r['q'],fraction=fractions))
    if not r['compatible'] and r['p'][0]==.5:
        print(r['geometry'],r['masses'],r['bits'],fractions)
with open('results/fractions.json','w') as f:
    json.dump(out,f,indent=1)
