"""Compare candidate models on fixed study-level splits. The final audit is separate."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import time
import zipfile
import numpy as np
import tifffile
import torch
from learn import device, load, read, training_rows, HOLDOUT
from runtime import CHANNELS, scale, tiled, calibrate
from score import aggregate, metrics, rank


def raw(row,root):
    if 'levels' in row:
        from sample import member,directory
        st=row['study']
        with directory(st,root/('tail'+st)) as z:
            out={}
            for key,name in row['files'].items():
                if not (root/'members'/st/Path(name).name).exists():
                    raise FileNotFoundError('Run focus_pairs.py for study '+st)
                _,data=member(st,root,z.getinfo(name))
                out[key]=tifffile.imread(io.BytesIO(data)).squeeze()
            return out
    with zipfile.ZipFile(root/f'subset-{row["study"]}.zip') as z:
        return {key:tifffile.imread(io.BytesIO(z.read(name))).squeeze()
                for key,name in row['files'].items()}


def predict(model,im,dev,flip):
    with torch.inference_mode():
        return tiled(lambda x:model(torch.from_numpy(x).to(dev)).cpu().numpy(),im,flip=flip)


def evaluate(args):
    torch.set_num_threads(4)
    dev=device(args.device)
    holdout=args.studies or HOLDOUT
    if len(set(holdout))!=len(holdout) or (args.audit and args.studies):
        raise ValueError('Choose either the original audit or a list of unique new studies')
    inputs=read(args.root/'fields',holdout)
    if args.focus_eval:
        if not set(args.focus_eval).issubset(holdout):
            raise ValueError('Focus lookup outside validation split')
        replacements={}
        for st in args.focus_eval:
            for r in json.loads((args.root/'focus'/f'study{st}.json').read_text())['rows']:
                if r['study']!=st:
                    raise ValueError('Invalid focus study')
                replacements[(st,r['field'])]=r
        inputs=[replacements.get((r['study'],r['field']),r) for r in inputs]
    eval_digests={r['input_digest'] for r in inputs}
    if len(eval_digests)!=len(inputs):
        raise ValueError('Duplicate evaluation inputs')
    candidates={}
    weights={}
    for p in args.models:
        config=json.loads((p.parent/'config.json').read_text())
        if set(config['studies'])&set(holdout):
            raise ValueError('Training study found in the comparison set')
        trained=training_rows(args.root/'fields',config['studies'],config.get('focus_studies'))
        if set(config['train_ids'])!={r['id'] for r in trained}:
            raise ValueError('Training manifest changed')
        digests={r['input_digest'] for r in trained}
        if digests!=set(config.get('train_digests',digests)) or digests & eval_digests:
            raise ValueError('Training digest mismatch or evaluation overlap')
        name=p.parent.name+'-'+p.stem
        weights[name]=hashlib.sha256(p.read_bytes()).hexdigest()
        candidates[name]=load(p,dev)
    if len(candidates)!=len(args.models):
        raise ValueError('Duplicate model names')
    results={}
    rows=[]
    for st in holdout:
        selected=sorted([r for r in inputs if r['study']==st],key=lambda r:int(r['field']))
        if args.studies:
            rows.extend(selected)
            continue
        if len(selected)!=6:
            raise ValueError('Expected exactly six fields per holdout study')
        rows.extend(selected[4:] if args.audit else selected[:4])
    for i,row in enumerate(rows):
        planes=raw(row,args.root)
        image=scale(planes[row['modality']])
        if hashlib.sha256(image.tobytes()).hexdigest()!=row['input_digest']:
            raise ValueError('Input has changed since preparation')
        if args.size:
            h,w=image.shape
            s=args.size
            if min(h,w)<s:
                raise ValueError('Crop too large')
            box=np.s_[(h-s)//2:(h-s)//2+s,(w-s)//2:(w-s)//2+s]
            image=image[box]
            planes={c:v[box] for c,v in planes.items()}
        def record(name,pred,seconds):
            values={}
            for idx,c in enumerate(CHANNELS):
                if c in planes:
                    values.update(metrics(planes[c],np.rint(pred[idx]*65535).astype(np.uint16),c))
            results.setdefault(name,[]).append(dict(id=row['id'],study=row['study'],modality=row['modality'],
                                                    seconds=seconds,metrics=values))
        if not args.calibrated_only:
            record('input',np.broadcast_to(image,(4,*image.shape)),0)
        cache={}
        for name,net in candidates.items():
            for flip in ([False,True] if args.flip else [False]):
                start=time.monotonic()
                pred=predict(net,image,dev,flip)
                key=name+('-flip' if flip else '')
                elapsed=time.monotonic()-start
                if args.blend:
                    cache[key]=pred
                if not args.calibrated_only:
                    record(key,pred,elapsed)
                if args.powers:
                    tick=time.monotonic()
                    calibrated=calibrate(pred,args.powers)
                    record(key+'-cal',calibrated,elapsed+time.monotonic()-tick)
                    del calibrated
                del pred
        if args.blend:
            a,b=args.blend
            record('blend',(cache[a]+cache[b])*.5,results[a][-1]['seconds']+results[b][-1]['seconds'])
        print(f'{i+1}/{len(rows)}  {row["id"]}',flush=True)
    scores={n:aggregate(res) for n,res in results.items()}
    positions=rank(scores)
    report=dict(split='custom' if args.studies else 'audit' if args.audit else 'selection',
                studies=holdout,focus_eval=args.focus_eval,weights_sha256=weights,powers=args.powers,device=str(dev),crop=args.size,
                scores=scores,rank=positions,images=results)
    args.out.parent.mkdir(exist_ok=True,parents=True)
    args.out.write_text(json.dumps(report,indent=2,allow_nan=False))
    for name in sorted(positions,key=lambda n:positions[n]['mean_position']):
        print(name,round(positions[name]['mean_position'],3),{k:round(v,3) for k,v in scores[name].items() if k.endswith(('SSIM','PCC'))})


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('models',nargs='+',type=Path)
    p.add_argument('--root',type=Path,default=Path('../../work'))
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--size',type=int,default=0,help='Center crop side, or 0 for full resolution')
    p.add_argument('--audit',action='store_true')
    p.add_argument('--studies',nargs='+',help='Use all fields from specific held-out studies')
    p.add_argument('--focus-eval',nargs='+',help='Use per-channel annotated depths where available')
    p.add_argument('--calibrated-only',action='store_true',help='Score only calibrated models')
    p.add_argument('--flip',action='store_true')
    p.add_argument('--blend',nargs=2)
    p.add_argument('--powers',nargs=4,type=float)
    p.add_argument('--device',default='auto')
    args=p.parse_args()
    if args.calibrated_only and (not args.powers or args.blend):
        p.error('--calibrated-only requires --powers and excludes --blend')
    evaluate(args)
