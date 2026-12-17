"""Fine-tune on one official focal plane per available channel, keeping the study split."""
from pathlib import Path
import hashlib, json, argparse, random, time
import numpy as np
import torch
from learn import load, read, batches, loss, device
from average_weights import average
from runtime import CHANNELS
from official_focus import SHA
from calibration_cache import DEV, CHECK, ROOT

RUN=Path('runs/calibration')
BASE=Path('runs/averaged/average.pt')
def read_json(p):return json.loads(p.read_text())
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def refine(dev,steps=1200):
    torch.set_num_threads(4)
    torch.manual_seed(2031)
    cfg=read_json(BASE.parent/'config.json')
    assert digest(BASE)==read_json(Path('runs/confirmation/frozen.json'))['models']['averaged-average']
    assert not set(cfg['studies']) & set(DEV+CHECK)
    root=ROOT/'v3-train'
    for st in cfg['studies']+DEV:
        if read_json(root/f'study{st}.json')['focus_sha256']!=SHA:raise ValueError('Wrong annotations')
    train=read(root,cfg['studies'])
    held=read(root,DEV)
    # Both DIC z2 images are absent from the official Study_24_all_files.tsv
    # and the ZIP directory. No midpoint substitutions during fine-tuning.
    omitted={'s24_f394','s24_f396'}
    original={'_'.join(i.split('_')[:2]) for i in cfg['train_ids']}
    if original-omitted!={r['id'].rsplit('_',1)[0] for r in train}:
        raise ValueError('Training field changed')
    seen=set(cfg['train_digests'])|{r['input_digest'] for r in train}
    if seen & {r['input_digest'] for r in held}:raise ValueError('Duplicate')
    out=RUN/'refined'
    out.mkdir(exist_ok=False)
    data=dict(omitted=sorted(omitted),studies=cfg['studies'],holdout=DEV,width=cfg['width'],context=cfg['context'],
              channels=CHANNELS,steps=steps,lr=.00019,batch=5,patch=224,seed=2031,device=str(dev),
              train_ids=[r['id'] for r in train],train_digests=sorted(seen),init_sha256=digest(BASE),
              init=str(BASE),focus_sha256=SHA,arrays={r['id']:digest(root/(r['id']+'.npy')) for r in train+held})
    (out/'config.json').write_text(json.dumps(data,indent=2))
    it=batches(train,data['batch'],data['patch'],random.Random(data['seed']),True,True)
    model=load(BASE,dev).train()
    opt=torch.optim.AdamW(model.parameters(),lr=data['lr'],weight_decay=.0001)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=data['lr']*.04)
    start=time.monotonic()
    for i in range(1,steps+1):
        batch,mask=next(it)
        batch=batch.to(dev)
        opt.zero_grad(set_to_none=True)
        err=loss(model(batch[:,:1]),batch[:,1:],mask.to(dev),'mixed')
        err.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),2.)
        opt.step()
        sched.step()
        if i%50==0 or i in (1,steps):
            value=err.item()
            if not np.isfinite(value): raise ValueError('Nonfinite loss')
            print(i,round(value,6),round(time.monotonic()-start,1),flush=True)
    weights={k:v.detach().cpu() for k,v in model.state_dict().items()}
    child=out/'final.pt'
    torch.save(dict(width=cfg['width'],context=cfg['context'],channels=CHANNELS,state=weights,step=steps,
                    studies=cfg['studies'],train_digests=sorted(seen)),child)
    average(BASE,child,RUN/'midpoint')
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--device',default='auto')
    refine(device(parser.parse_args().device))
