"""Prospective replication using the next field in each eligible held-out study."""
from data import records,source,CHANNELS,root
from scoring import score,keys,mock
import importlib.util, json, numpy as np, time
from pathlib import Path
import csv
folder=Path('release')
info=importlib.util.spec_from_file_location('runner',folder/'runtime.py')
runner=importlib.util.module_from_spec(info);info.loader.exec_module(runner)
cfg=json.load(open(folder/'bundle.json'))
original=runner.refine
def tap(v,image,settings):
    preds['V5']=v.copy()
    out=original(v,image,settings);preds['V6']=out.copy()
    return out
runner.refine=tap
old={r['study']+'-'+r['field'] for r in json.load(open('split.json'))['unseen']}
cases=[]
for s in ['77','78','80','82','83','85','87']:
    candidates=[r for r in records if r['part']=='unseen' and r['study']==s and r['offset'] and s+'-'+r['field'] not in old]
    cases.append(min(candidates,key=lambda r:int(r['field'])))
plan=Path('replication.json')
if plan.exists():assert json.load(open(plan))==cases
else:plan.write_text(json.dumps(cases,indent=1))
dest=Path('replicate');dest.mkdir(exist_ok=True)
rows=[]
for r in cases:
    start=time.monotonic()
    file=dest/(r['key']+'.json')
    if not file.exists():
        preds={}
        preds['V7']=runner.predict(cfg,runner.scale(source(r)),folder)
        results={}
        for c in r['targets']:
            i=CHANNELS.index(c)
            results[c]={v:score(source(r,c),y[i])['float'] for v,y in preds.items()}
        file.write_text(json.dumps(results,allow_nan=False))
    for c,a in json.load(open(file)).items():
        for m in keys:
            rows.append(dict(plane=r['key'],offset=r['offset'],channel=c,metric=m,mock=int(c+'.'+m in mock),**{v:t[m] for v,t in a.items()}))
    print(r['key'],round(time.monotonic()-start,2),flush=True)
with open('../../outputs/V7-Replication.csv','w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
for c in CHANNELS:
 for m in ['PCC','SSIM']:
    q=[r for r in rows if r['channel']==c and r['metric']==m]
    print(c,m,len(q),np.mean([[r[v] for v in ['V5','V6','V7']] for r in q],0))
