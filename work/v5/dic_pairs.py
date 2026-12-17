from holdout import paired as clean_pairs
"""Descriptive stress test using the channel availability and focus directions in the mock."""
import csv,json,statistics,sys,itertools
from pathlib import Path
sys.path.insert(0,'src')
from report import direction,read
from collections import Counter
import numpy as np
ds=[clean_pairs(g) for g in ['check','fresh']]
pairs=[(x,y) for d in ds for x,y in zip(d['v4'],d['combo0']) if x['mode']=='dic']
labels=['nucleus','mitochondria']
def has(x,target):
    return all(c+'.PCC' in x['scores'] for c in target)
def describe(items):
    return Counter((x['study'],x['offset']) for x,y in items)
far=[p for p in pairs if p[0]['offset']>=6 and has(p[0],labels+['actin'])]
best=[p for p in pairs if p[0]['primary'] and has(p[0],labels+['tubulin'])]
print('DIC offset with actin',describe(far),'DIC in focus with tubulin',describe(best))
with Path('../../outputs/V5-DIC-Pairs.csv').open('w',newline='') as f:
    w=csv.writer(f)
    w.writerow(['Processing','Far field','Offset','In-focus field','Improved out of 14','Gains'])
    for key in ['scores','direct']:
        wins=[]
        for (a,b),(c,d) in itertools.product(far,best):
            if a['study']==c['study']:continue
            delta={k:direction(k)*((b[key][k]-a[key][k]+d[key][k]-c[key][k])/2 if k.split('.')[0] in labels else (b[key][k]-a[key][k] if k.startswith('actin.') else d[key][k]-c[key][k])) for k in set(a[key])|set(c[key])}
            assert len(delta)==14
            count=sum(v>0 for v in delta.values())
            w.writerow([key,a['field'],a['offset'],c['field'],count,json.dumps(delta,sort_keys=True)])
            wins.append(count)
        if wins:print(key,len(wins),min(wins),statistics.median(wins),max(wins))
