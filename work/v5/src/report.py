"""Per-study and paired rank comparisons with disjoint train and development partitions."""
import json,sys,statistics as st
from pathlib import Path
from collections import defaultdict
import numpy as np
from scipy.stats import rankdata
def summarize(rows,key='scores',mode='all'):
    data=defaultdict(lambda:defaultdict(list))
    for r in rows:
        keep={'all':True,'dic':r['mode']=='dic','primary':r['primary'],'offset':not r['primary'],'bf':r['mode']=='bf','pc':r['mode']=='pc','dic_far':r['mode']=='dic' and r['offset']>=6}[mode]
        if not keep:continue
        for metric,val in r[key].items():data[metric][r['study']].append(val)
    return {k:st.mean(st.mean(v) for v in d.values()) for k,d in data.items()}
def direction(k):return 1 if k.endswith(('SSIM','PCC')) else -1
def read(p):return json.loads(Path(p).read_text())
def ranked(rows):
    bycol={metric:rankdata([-direction(metric)*d[metric] for d in rows]) for metric in rows[0]}
    return np.mean(list(bycol.values()),axis=0)
def compare(allrows,detail=False):
    assert all([r['digest'] for r in group]==[r['digest'] for r in allrows['v4']] for group in allrows.values())
    for mode in ['all','dic','primary','offset','dic_far','bf','pc']:
        values=[summarize(r,mode=mode) for r in allrows.values()]
        if not values[0]: continue
        pos=ranked(values)
        ref=values[list(allrows).index('v4')]
        wins=lambda v:sum((v[k]-ref[k])*direction(k)>0 for k in v)
        print(mode,len(ref),' '.join(f'{n} {p:.2f} ({wins(v)})' for n,p,v in zip(allrows,pos,values)))
        if detail and mode=='all':
            print(list(allrows))
            for k in sorted(ref):print(k,' '.join(f'{v[k]:.4f}' for v in values))
if __name__=='__main__':
    group=sys.argv[1]
    compare({m:read(Path('cache')/group/m/'summary.json') for m in sys.argv[2:]},True)
