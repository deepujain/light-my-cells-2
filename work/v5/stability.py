from holdout import paired as clean_pairs
"""Compare fixed predictions using the study (not the focal plane) as the sampling unit."""
import json,sys,csv
from pathlib import Path
from collections import Counter
import numpy as np
sys.path.insert(0,'src')
from report import read,summarize,direction
out=Path('../../outputs')
records=Path('records')
rng=np.random.default_rng(926)
with (out/'V5-Study-Sensitivity.csv').open('w',newline='') as f:
    w=csv.writer(f)
    w.writerow(['Group','Subset','Metric','Studies','Better studies','Mean gain (positive better)','Bootstrap p2.5','Bootstrap p97.5','Worst gain dropping a study','Best gain dropping a study'])
    for g in ['check','fresh','combined']:
        groups=['check','fresh'] if g=='combined' else [g]
        ds=[clean_pairs(grp) for grp in groups]
        a,b=([r for d in ds for r in d[n]] for n in ('v4','combo0'))
        assert [r['digest'] for r in a]==[r['digest'] for r in b]
        print(g,len(a),len({r['field'] for r in a}),len({r['study'] for r in a}),Counter(r['mode'] for r in a))
        for mode in ['all','dic','primary','offset','dic_far','bf','pc']:
            paired={}
            for i in sorted(set(r['study'] for r in a)):
                x,y=[summarize([r for r in rr if r['study']==i],mode=mode) for rr in [a,b]]
                if x: paired[i]={k:direction(k)*(y[k]-x[k]) for k in x}
            if not paired:continue
            keys=sorted(set().union(*paired.values()))
            mat=np.array([[d.get(k,np.nan) for k in keys] for d in paired.values()])
            counts=np.isfinite(mat).sum(0)
            gain=np.nanmean(mat,0)
            ns=len(mat)
            loo=np.divide(np.nansum(mat,0)-np.nan_to_num(mat),counts-np.isfinite(mat),out=np.full_like(mat,np.nan),where=counts>np.isfinite(mat))
            wins=(loo>0).sum(1)
            n=len(keys)
            print(mode,ns,'studies',sum(gain>0),'/',n,'metrics, leave one out',min(wins),max(wins),'of',min(np.isfinite(loo).sum(1)), 'to',max(np.isfinite(loo).sum(1)), 'majority',sum((mat>0).sum(1)>np.isfinite(mat).sum(1)/2))
            for j,k in enumerate(keys):
                v=mat[np.isfinite(mat[:,j]),j]
                vals=['']*4
                if len(v)>1:
                    boot=rng.choice(v,(10000,len(v))).mean(1)
                    vals=[*np.quantile(boot,[.025,.975]),loo[:,j].min(),loo[:,j].max()]
                w.writerow([g,mode,k,len(v),sum(v>0),gain[j],*vals])
