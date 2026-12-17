"""Compare full fields at the official focus. Freeze a single challenger before the unseen test."""
import argparse,json,hashlib,time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import torch
import numpy as np
from focus_refine import BASE, RUN, read_json, digest
from learn import load,device,read
from compare import raw
from score import metrics,aggregate,rank
from runtime import scale,tiled,CHANNELS
from calibration_cache import DEV,CHECK,ROOT,fields
from calibration_eval import compare

MODELS={'v2':BASE,'refined':RUN/'refined/final.pt','midpoint':RUN/'midpoint/average.pt'}
def summarize(a,b):
    result=compare(a,b)
    for m in ('PCC','SSIM','MAE'):
        result[m+'_gain']=float(np.mean([d for k,d in result['signed_improvement'].items() if k.endswith('.'+m)]))
    result['passes']=result['wins']>result['losses'] and result['SSIM_gain']>=0 and result['PCC_gain']>=0
    return result

def score_case(planes,prediction,channels):
    values={}
    for i,c in enumerate(channels):
        if c in planes:values.update(metrics(planes[c],np.rint(prediction[i]*65535).astype(np.uint16),c))
    return values

def experiment(check,dev):
    torch.set_num_threads(4)
    path=RUN/'focus-selection.json'
    cfg=read_json(RUN/'refined/config.json')
    chosen=list(MODELS)
    settings=read_json(Path('bundle.json'))['tiling']
    if check:
        frozen=read_json(path)
        chosen=['v2',frozen['winner']]
        if frozen['settings']!=settings or any(frozen['hashes'][k]!=digest(MODELS[k]) for k in chosen):raise ValueError('Changed after freeze')
    rows=fields(CHECK) if check else read(ROOT/'v3-train',DEV)
    used=set(cfg['train_digests'])
    if check:used.update(r['input_digest'] for r in read(ROOT/'v3-train',DEV))
    for r in rows:
        if r['study'] in cfg['studies'] or r['input_digest'] in used:raise ValueError('Overlap')
        used.add(r['input_digest'])
    cases={name:[] for name in chosen}
    models={name:load(MODELS[name],dev) for name in chosen}
    channels=CHANNELS[:2] if check else CHANNELS
    with ThreadPoolExecutor(2) as pool,torch.inference_mode():
        for i,r in enumerate(rows):
            planes=raw(r,ROOT)
            im=scale(planes[r['modality']])
            if hashlib.sha256(im.tobytes()).hexdigest()!=r['input_digest']:raise ValueError('Image mismatch')
            results={}
            for name,model in models.items():
                t=time.monotonic()
                pred=tiled(lambda x:model(torch.from_numpy(x).to(dev)).cpu().numpy(),im,**settings)
                results[name]=(pool.submit(score_case,planes,pred,channels),time.monotonic()-t)
            for name,(future,elapsed) in results.items():
                cases[name].append(dict(id=r['id'],study=r['study'],seconds=elapsed,metrics=future.result()))
            print(i+1,len(rows),r['id'],flush=True)
    scores={name:aggregate(group) for name,group in cases.items()}
    deltas={name:summarize(scores['v2'],scores[name]) for name in chosen if name!='v2'}
    report=dict(settings=settings,hashes={k:digest(MODELS[k]) for k in chosen},device=str(dev),
                studies=CHECK if check else DEV,cases=cases,scores=scores,deltas=deltas)
    if check:
        report['selection_sha256']=digest(path)
        report['per_study']={s:summarize(*(aggregate([r for r in cases[k] if r['study']==s]) for k in chosen)) for s in CHECK}
        report['held_out_pass']=deltas[chosen[1]]['passes'] and frozen['development_pass']
        path=RUN/'focus-unseen.json'
    else:
        ranks=rank(scores)
        order=sorted(chosen[1:],key=lambda k:(not deltas[k]['passes'],ranks[k]['mean_position']))
        report.update(ranks=ranks,winner=order[0],development_pass=deltas[order[0]]['passes'])
    path.write_text(json.dumps(report,indent=2,allow_nan=False))
    print(path,report.get('winner'),[(k,{m:v for m,v in d.items() if not isinstance(v,dict)}) for k,d in deltas.items()],flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--check',action='store_true')
    p.add_argument('--device',default='auto')
    args=p.parse_args()
    experiment(args.check,device(args.device))
