from pathlib import Path
import csv,numpy as np
out=Path('../../outputs')
rows=list(csv.DictReader(open(out/'V7-Fields.csv')))
rng=np.random.default_rng(2124)
summary=[]
for c in ['actin','tubulin']:
 for m in ['PCC','SSIM']:
    q=[r for r in rows if r['channel']==c and r['metric']==m and r['convention']=='float' and r['group']=='unseen']
    ids=sorted({r['study'] for r in q})
    for v in ['V5','V6']:
        d=np.array([np.mean([float(r['V7'])-float(r[v]) for r in q if r['study']==s]) for s in ids])
        # Five studies give just 3125 ordered resamples, enumerate them all.
        from itertools import product
        sample=np.array(list(product(d,repeat=len(ids)))).mean(1)
        lo,hi=np.percentile(sample,[2.5,97.5])
        loo=(d.sum()-d)/(len(d)-1)
        result=dict(channel=c,metric=m,reference=v,studies=len(ids),gain=d.mean(),lower=lo,upper=hi,min_leave_one_out=loo.min(),max_leave_one_out=loo.max(),improved=int(sum(d>0)))
        summary.append(result)
        print(c,m,v,np.round([d.mean(),lo,hi,loo.min(),loo.max()],5),dict(zip(ids,d.round(4).tolist())))
with open(out/'V7-Sensitivity.csv','w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(summary[0]));w.writeheader();w.writerows(summary)
