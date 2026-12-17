"""Cache full-resolution, uncalibrated v2 predictions. No training or holdout tuning."""
import argparse, hashlib, json
from pathlib import Path
import torch
import numpy as np
from compare import raw
from runtime import scale,tiled,CHANNELS
from learn import load,device

ROOT=Path('../../work')
DEV=['02','21','57','08','45','51','58']
CHECK=['09','14','15','19','22','28']
def read(p):
    return json.loads(p.read_text())

def fields(studies):
    rows=[]
    for st in studies:
        if st in CHECK:
            rows.extend(read(ROOT/'v3-check'/f'study{st}.json')['rows'])
            continue
        entry=read(ROOT/'fields'/f'study{st}.json')['rows']
        if st in ['02','08','21']:
            focus=read(ROOT/'focus'/f'study{st}.json')['rows']
            annotated={row['field']:row for row in focus}
            entry=[annotated.get(row['field'],row) for row in entry]
        rows.extend(entry)
    return rows

def main(studies,dev):
    cfg=read(Path('bundle.json'))
    train=read(Path(cfg['checkpoint']).parent/'config.json')
    if set(studies)&set(train['studies']):
        raise ValueError('Training study in held-out set')
    seen=set(train['train_digests'])
    if studies==CHECK:
        seen.update(r['input_digest'] for r in fields(DEV))
    out=ROOT/'calibration-cache'
    out.mkdir(exist_ok=True)
    torch.set_num_threads(4)
    model=load(Path(cfg['checkpoint']),dev)
    def forward(a):
        return model(torch.from_numpy(a).to(dev)).cpu().numpy()
    rows=fields(studies)
    for i,r in enumerate(rows):
        if r['input_digest'] in seen: raise ValueError('Duplicate input')
        seen.add(r['input_digest'])
        p=out/(r['id']+'.npy')
        image=scale(raw(r,ROOT)[r['modality']])
        if hashlib.sha256(image.tobytes()).hexdigest()!=r['input_digest']:raise ValueError('Image changed')
        with torch.inference_mode():
            pred=tiled(forward,image,**{**cfg['tiling'],'powers':None})
        np.save(p,pred[:2],allow_pickle=False)
        print(i+1,len(rows),r['id'],image.shape,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('split',choices=['dev','check'])
    p.add_argument('--device',default='auto')
    args=p.parse_args()
    main(DEV if args.split=='dev' else CHECK,device(args.device))
