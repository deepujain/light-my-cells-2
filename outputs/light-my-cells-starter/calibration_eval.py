"""Select one monotone intensity mapping per target on development data only."""
from pathlib import Path
import json
import hashlib
import argparse
from concurrent.futures import ThreadPoolExecutor
from collections import defaultdict
import numpy as np
from scipy.stats import rankdata
from calibration_cache import ROOT, DEV, CHECK, fields, read, CHANNELS
from compare import raw
from score import metrics, aggregate

OUT=Path('runs/calibration')
# The last choices suppress faint background while gently compressing bright peaks.
OPTIONS=[(1.,0.),(.85,0.),(1.12,0.),(1.25,0.),(1.12,.5),(1.25,1.),(1.4,1.5)]
BASE=[1.5,1.65]

def transform(image,idx,key):
    ratio,amount=OPTIONS[key]
    p=np.power(image,np.float32(BASE[idx]*ratio))
    if amount:
        p=(1+amount)*p/(1+amount*p)
    return np.rint(np.clip(p,0,1)*65535).astype(np.uint16)

def evaluate(row,options,fast):
    pred=np.load(ROOT/'calibration-cache'/(row['id']+'.npy'),mmap_mode='r')
    gt=raw(row,ROOT)
    result={}
    for i,c in enumerate(CHANNELS[:2]):
        if c not in gt: continue
        x,y=pred[i],gt[c]
        if fast:
            # A fixed stride touches the entire field. Recheck the finalist at full resolution.
            x,y=x[::3,::3],y[::3,::3]
        result[c]={k:metrics(y,transform(x,i,k),c) for k in options[i]}
    print(row['id'],flush=True)
    return dict(id=row['id'],study=row['study'],metrics=result)

def summarize(rows,c,key):
    return aggregate([dict(metrics=row['metrics'][c][key]) for row in rows if c in row['metrics']])

def compare(a,b):
    change={k:float(b[k]-v)*(1 if k.endswith(('.SSIM','.PCC')) else -1) for k,v in a.items()}
    return dict(wins=sum(x>0 for x in change.values()),losses=sum(x<0 for x in change.values()),
                signed_improvement=change,baseline=a,candidate=b)

def pick(rows,c):
    scores=[summarize(rows,c,k) for k in range(len(OPTIONS))]
    ranks=[]
    for m in scores[0]:
        ranks.append(rankdata([s[m]*(-1 if m.endswith(('.SSIM','.PCC')) else 1) for s in scores]))
    positions=np.mean(ranks,axis=0)
    eligible=[0]
    for i,s in enumerate(scores[1:],1):
        dif=compare(scores[0],s)['signed_improvement']
        if dif[c+'.MAE']>0 and dif[c+'.PCC']>=-.003 and dif[c+'.SSIM']>=-.003 and sum(d>0 for d in dif.values())>=3:
            eligible.append(i)
    best=min(eligible,key=lambda i:positions[i])
    return dict(best=best,scores=scores,mean_rank=positions.tolist(),eligible=eligible)

def main(stage):
    OUT.mkdir(exist_ok=True)
    selection=OUT/'selection.json'
    if stage=='select':
        opts=[range(len(OPTIONS))]*2
    else:
        frozen=read(selection)
        opts=[sorted({0,frozen[c]['best']}) for c in CHANNELS[:2]]
    studies=CHECK if stage=='check' else DEV
    with ThreadPoolExecutor(max_workers=2) as pool:
        rows=list(pool.map(lambda r:evaluate(r,opts,stage=='select'),fields(studies)))
    if stage=='select':
        chosen={c:pick(rows,c) for c in CHANNELS[:2]}
        chosen.update(options=OPTIONS,base=BASE,studies=DEV,unseen=CHECK,
           decision='Require lower mean absolute error, no drop in channel-mean PCC or SSIM and more wins than losses on the full development and unseen fields.')
        selection.write_text(json.dumps(chosen,indent=2))
        print(chosen,flush=True)
    else:
        a,b={},{}
        for c in CHANNELS[:2]:
            a.update(summarize(rows,c,0))
            b.update(summarize(rows,c,frozen[c]['best']))
        result=compare(a,b)
        for m in ('PCC','SSIM','MAE'):
            result[m+'_gain']=float(np.mean([d for k,d in result['signed_improvement'].items() if k.endswith('.'+m)]))
        result['passes']=result['wins']>result['losses'] and result['MAE_gain']>0 and result['SSIM_gain']>=0 and result['PCC_gain']>=0
        print(result,flush=True)
        result.update(studies=studies,rows=rows,selection_hash=hashlib.sha256(selection.read_bytes()).hexdigest())
        (OUT/(stage+'.json')).write_text(json.dumps(result,indent=2))
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=['select','development','check'])
    main(parser.parse_args().stage)
