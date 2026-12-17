"""Compare simple intensity and spatial filters on the two cytoskeletal channels."""
import argparse,hashlib,json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from collections import defaultdict
import numpy as np
import torch
from calibration_cache import ROOT,DEV
from cytoskeleton_data import members
from compare import raw
from runtime import CHANNELS,scale,tiled
from learn import load,device
from score import metrics
from focus_refine import digest,read_json,BASE,RUN

FOLDER=RUN/'cytoskeleton'
TARGETS=CHANNELS[2:]
OPTIONS=['v2','soft','smooth','detail','gamma08','gamma12']
def apply(x,method):
    if method=='v2':return x
    if method.startswith('gamma'):
        return np.power(x,np.float32(int(method[-2:])/10))
    def smooth(a):
        b=np.pad(a,((0,0),(1,1)),mode='reflect')
        b=(b[:,:-2]+2*b[:,1:-1]+b[:,2:])*.25
        b=np.pad(b,((1,1),(0,0)),mode='reflect')
        return (b[:-2]+2*b[1:-1]+b[2:])*.25
    a=smooth(x)
    if method=='soft':return a
    if method=='smooth':return smooth(smooth(a))
    if method=='detail':return np.clip(x+.5*(x-a),0,1)
    raise ValueError(method)

def compute(y,x,c,method):
    p=apply(x,method)
    return metrics(y,np.rint(p*65535).astype('uint16'),c)

def summary(rows,c):
    items=[r for r in rows if r['channel']==c]
    results={}
    for key in items[0]['scores']:
        results[key]={}
        for k in ['PCC','SSIM']:
            values=defaultdict(list)
            for r in items:values[r['study']].append(r['scores'][key][c+'.'+k])
            results[key][k]=float(np.mean([s for v in values.values() for s in v]))
            results[key][k+'_by_study']=float(np.mean([np.mean(v) for v in values.values()]))
    return results

def choose(scores):
    # Require better correlation and structure for both field- and study-weighted means.
    eligible={'v2':0.}
    for key,values in scores.items():
        gains=[values[k]-scores['v2'][k] for k in values]
        if min(gains)>0:eligible[key]=sum(gains)
    return max(eligible,key=eligible.get)

def main(independent,dev):
    torch.set_num_threads(4)
    FOLDER.mkdir(exist_ok=True)
    cfg=read_json(Path('bundle.json'))
    hashes={'model':digest(BASE),'bundle':digest(Path('bundle.json'))}
    frozen=FOLDER/'selection.json'
    chosen=None
    used=set(read_json(BASE.parent/'config.json')['train_digests'])
    if independent:
        selection=read_json(frozen)
        if hashes!=selection['hashes']:raise ValueError('Candidate changed')
        chosen=selection['choices']
        used.update(selection['input_digests'])
        used.update(r['input_digest'] for v in read_json(RUN/'v3-check-sources.json').values() for r in v['rows'])
        sources=[ROOT/'cytoskeleton'/f'study{st}.json' for st,_ in members()]
    else:
        sources=[ROOT/'v3-train'/f'study{st}.json' for st in DEV]
    entries=[r for p in sources for r in read_json(p)['rows'] if set(r['files']) & set(TARGETS)]
    net=load(BASE,dev)
    rows=[]
    with torch.inference_mode(),ThreadPoolExecutor(2) as pool:
        for idx,r in enumerate(entries):
            if r['input_digest'] in used:raise ValueError('Input overlap')
            used.add(r['input_digest'])
            planes=raw(r,ROOT)
            image=scale(planes[r['modality']])
            if hashlib.sha256(image.tobytes()).hexdigest()!=r['input_digest']:raise ValueError('Input changed')
            pred=tiled(lambda block:net(torch.from_numpy(block).to(dev)).cpu().numpy(),image,**cfg['tiling'])
            for c in TARGETS:
                if c not in planes:continue
                options=list(dict.fromkeys(['v2',chosen[c]])) if independent else OPTIONS
                futures={k:pool.submit(compute,planes[c],pred[CHANNELS.index(c)],c,k) for k in options}
                rows.append(dict(id=r['id'],channel=c,study=r['study'],scores={k:f.result() for k,f in futures.items()}))
            print(idx+1,len(entries),r['id'],flush=True)
    scores={c:summary(rows,c) for c in TARGETS}
    report=dict(hashes=hashes,input_digests=[r['input_digest'] for r in entries],rows=rows,summary=scores,
                choices=chosen or {c:choose(scores[c]) for c in TARGETS})
    if independent:
        report['selection_sha256']=digest(frozen)
        report['supported']={c:chosen[c]!='v2' and choose(scores[c])==chosen[c] for c in TARGETS}
    path=FOLDER/'independent.json' if independent else frozen
    path.write_text(json.dumps(report,indent=2,allow_nan=False))
    print(path,report['choices'],report.get('supported'),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--independent',action='store_true')
    p.add_argument('--device',default='auto')
    args=p.parse_args()
    main(args.independent,device(args.device))
