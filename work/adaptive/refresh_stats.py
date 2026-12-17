"""Re-estimate BatchNorm statistics on unaugmented training crops at native resolution."""
import argparse
import hashlib
import json
from pathlib import Path
import random
import time
import numpy as np
import torch
from learn import load,device,training_rows


def refresh(args):
    cfg=json.loads((args.checkpoint.parent/'config.json').read_text())
    dev=device(args.device)
    net=load(args.checkpoint,dev)
    rows=training_rows(args.root,cfg['studies'],cfg.get('focus_studies'))
    if set(cfg['train_ids'])!={r['id'] for r in rows} or set(cfg['studies'])&set(cfg['holdout']):
        raise ValueError('Invalid training subset for updating BatchNorm')
    if any(r['id'] in cfg['held_out'] for r in rows):
        raise ValueError('Unexpected validation input')
    for m in net.modules():
        if isinstance(m,torch.nn.BatchNorm2d):
            m.train()
            m.reset_running_stats()
    rng=random.Random(args.seed)
    torch.set_num_threads(4)
    start=time.monotonic()
    with torch.inference_mode():
        for i in range(args.batches):
            # Set momentum explicitly to avoid a GPU synchronization per layer.
            for m in net.modules():
                if isinstance(m,torch.nn.BatchNorm2d):
                    m.momentum=1./(i+1)
            batch=[]
            for row in rng.sample(rows,args.batch):
                plane=row['data'][0]
                h,w=plane.shape
                y=rng.randrange(h-args.patch+1)
                x=rng.randrange(w-args.patch+1)
                batch.append(plane[y:y+args.patch,x:x+args.patch])
            z=net(torch.from_numpy(np.stack(batch).astype(np.float32)[:,None]).to(dev))
        if not torch.isfinite(z).all().item():
            raise ValueError('Non-finite model result')
    state={k:v.detach().cpu() for k,v in net.state_dict().items()}
    saved=torch.load(args.checkpoint,map_location='cpu',weights_only=True)
    changed=[k for k,v in state.items() if not torch.equal(v,saved['state'][k])]
    if not changed or any(not k.endswith(('running_mean','running_var','num_batches_tracked')) for k in changed):
        raise ValueError('Unexpected change to learned weights')
    cfg['refresh']=dict(source=str(args.checkpoint),sha256=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
                        patch=args.patch,batch=args.batch,batches=args.batches,seed=args.seed,device=str(dev),
                        seconds=round(time.monotonic()-start,3),changed_buffers=len(changed))
    cfg['out']=str(args.out)
    args.out.mkdir(exist_ok=False,parents=True)
    (args.out/'config.json').write_text(json.dumps(cfg,indent=2))
    saved['state']=state
    torch.save(saved,args.out/'native.pt')
    print(cfg['refresh'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('checkpoint',type=Path)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--root',type=Path,default=Path('../../work/fields'))
    p.add_argument('--device',default='auto')
    p.add_argument('--patch',type=int,default=256)
    p.add_argument('--batch',type=int,default=8)
    p.add_argument('--batches',type=int,default=96)
    p.add_argument('--seed',type=int,default=2030)
    refresh(p.parse_args())
