"""Train on paired microscopy, sampling fields independently of image size."""
import argparse
import hashlib
import json
from pathlib import Path
import random
import time
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from runtime import CHANNELS

TRAIN=['01','04','06']
HOLDOUT=['02','21','57']


def block(n,m):
    return nn.Sequential(nn.Conv2d(n,m,3,padding=1,bias=False),nn.BatchNorm2d(m),nn.SiLU(),
                         nn.Conv2d(m,m,3,padding=1,bias=False),nn.BatchNorm2d(m),nn.SiLU())


class Net(nn.Module):
    def __init__(self,width=16,context=False):
        super().__init__()
        w=width
        self.first=block(3,w)
        self.down=block(w,2*w)
        self.mid=block(2*w,4*w)
        self.context=None
        if context:
            self.context=nn.Sequential(block(4*w,4*w),block(4*w,4*w))
        self.up=block(6*w,2*w)
        self.last=block(3*w,w)
        self.head=nn.Conv2d(w,4,1)
        nn.init.constant_(self.head.bias,-1.8)

    def forward(self,x):
        # Contrast residuals expose detail while retaining the measured intensities.
        fine=x-F.avg_pool2d(x,5,1,2,count_include_pad=False)
        coarse=x-F.avg_pool2d(x,15,1,7,count_include_pad=False)
        a=self.first(torch.cat([x,4*fine,2*coarse],1))
        b=self.down(F.avg_pool2d(a,2))
        c=self.mid(F.avg_pool2d(b,2))
        if self.context is not None:
            # Learn broad cell shape cheaply, one sixteenth of the input width.
            wide=self.context(F.avg_pool2d(c,4))
            c=c+F.interpolate(wide,scale_factor=4,mode='bilinear',align_corners=False)
        d=self.up(torch.cat([F.interpolate(c,scale_factor=2,mode='nearest'),b],1))
        return self.head(self.last(torch.cat([F.interpolate(d,scale_factor=2,mode='nearest'),a],1))).sigmoid()


def read(root,studies):
    rows=[]
    for study in studies:
        info=json.loads((root/f'study{study}.json').read_text())
        for r in info['rows']:
            if study!=r['study']:
                raise ValueError('Inconsistent study ID')
            r['data']=np.load(root/(r['id']+'.npy'),mmap_mode='r',allow_pickle=False)
            rows.append(r)
    if not all(np.any([r['mask'] for r in rows],axis=0)):
        raise ValueError('Need labels for all four channels across the split')
    return rows


def loss(pred,y,mask,method):
    avg=lambda x:x.mean((-2,-1))
    mae=avg((pred-y).abs())
    if method=='mae':
        return (mae*mask).sum()/mask.sum()
    # Pool local moments together to keep GPU overhead low.
    stat=torch.cat([pred,y,pred.square(),y.square(),pred*y],1)
    a,b,aa,bb,ab=F.avg_pool2d(stat,7,3).chunk(5,dim=1)
    structure=avg(((2*a*b+.0001)*(2*(ab-a*b)+.0009))/
                  ((a.square()+b.square()+.0001)*((aa+bb-a.square()-b.square()).clamp_min(0)+.0009)))
    p=avg(pred)
    q=avg(y)
    pp=avg(pred.square())
    qq=avg(y.square())
    pq=avg(pred*y)
    corr=(pq-p*q)/((pp-p.square()).clamp_min(1e-6)*(qq-q.square()).clamp_min(1e-6)).sqrt()
    cosine=pq/(pp*qq).clamp_min(1e-10).sqrt()
    rms=(pp+qq-2*pq).clamp_min(1e-8).sqrt()
    primary=(1-structure)+(1-corr)+.3*mae
    extra=(2*mae+rms+1-cosine)[:,:2]
    return ((primary*mask).sum()+(extra*mask[:,:2]).sum())/(2*mask.sum()+3*mask[:,:2].sum())


def batches(rows,n,side,rng,balance_modality=False,multiscale=False):
    # Sample a labeled channel first so densely labeled fields cannot dominate.
    pools=[[r for r in rows if r['mask'][i]] for i in range(4)]
    # Each labeled channel can be observed in a different mix of microscopes.
    # Sample only metadata available in training. Inference needs just the pixels.
    by_mode=[[[r for r in pool if r['modality']==mode]
              for mode in sorted({r['modality'] for r in pool})] for pool in pools]
    out_size=side
    while True:
        if multiscale:
            # Resample the entire paired crop together, with the same scale per batch.
            side=int(out_size*rng.choice((.75,1,1,1,1.25,1.5)))
        patches=[]; masks=[]
        for _ in range(n):
            if balance_modality:
                r=rng.choice(rng.choice(rng.choice(by_mode)))
            else:
                r=rng.choice(rng.choice(pools))
            a=r['data']
            y=rng.randrange(a.shape[-2]-side+1)
            x=rng.randrange(a.shape[-1]-side+1)
            crop=a[:,y:y+side,x:x+side].astype(np.float32)
            crop=np.rot90(crop,rng.randrange(4),axes=(1,2))
            if rng.random()<.5:
                crop=crop[:,:,::-1]
            crop[0]=np.clip((crop[0]-.5)*rng.uniform(.87,1.13)+rng.uniform(.46,.54),0,1)
            patches.append(crop)
            masks.append(r['mask'])
        images=torch.from_numpy(np.stack(patches))
        if side!=out_size:
            images=F.interpolate(images,size=(out_size,out_size),mode='bilinear',
                                 align_corners=False,antialias=True)
        yield images,torch.tensor(masks,dtype=torch.float32)


def training_rows(root,studies,focus_studies=None):
    rows=read(root,studies)
    if focus_studies:
        if not set(focus_studies).issubset(studies) or len(focus_studies)!=len(set(focus_studies)):
            raise ValueError('Extra planes must come from distinct training studies')
        fields={(r['study'],r['field']) for r in rows}
        extra=read(root.parent/'focus',focus_studies)
        if any((r['study'],r['field']) not in fields for r in extra):
            raise ValueError('Unknown focus field')
        rows.extend(extra)
    return rows


def device(name):
    if name=='auto':
        name='cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'
    return torch.device(name)


def train(args):
    torch.set_num_threads(4)
    dev=device(args.device)
    torch.manual_seed(args.seed)
    rows=training_rows(args.root,args.studies,args.focus_studies)
    validation=read(args.root,args.holdout)
    if args.init:
        prior=json.loads((args.init.parent/'config.json').read_text())
        if not set(prior['studies']).issubset(args.studies):
            raise ValueError('All pretraining studies must be included in the training split')
        if (args.width,args.context)!=(prior['width'],prior['context']):
            raise ValueError('Model architecture must match the initial checkpoint')
        if not set(prior['train_ids']).issubset({r['id'] for r in rows}):
            raise ValueError('Missing pretraining field')
    for key in ('study','input_digest','id'):
        if {r[key] for r in rows}&{r[key] for r in validation}:
            raise ValueError('Split overlap '+key)
    args.out.mkdir(exist_ok=False,parents=True)
    config={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()}
    if args.init:
        config['init_sha256']=hashlib.sha256(args.init.read_bytes()).hexdigest()
    config['train_digests']=[r['input_digest'] for r in rows]
    config.update(device=str(dev),channels=CHANNELS,torch_version=str(torch.__version__),
                  train_ids=[r['id'] for r in rows],held_out=[r['id'] for r in validation])
    (args.out/'config.json').write_text(json.dumps(config,indent=2))
    it=batches(rows,args.batch,args.patch,random.Random(args.seed),args.balance_modality,args.multiscale)
    net=load(args.init,dev).train() if args.init else Net(args.width,args.context).to(dev)
    opt=torch.optim.AdamW(net.parameters(),lr=args.lr,weight_decay=.0001)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,args.steps,eta_min=args.lr*.04)
    start=time.monotonic()
    print('training',args.method,dev,len(rows),'fields',sum(p.numel() for p in net.parameters()),'parameters',flush=True)
    for i in range(1,args.steps+1):
        batch,mask=next(it)
        batch=batch.to(dev)
        opt.zero_grad(set_to_none=True)
        err=loss(net(batch[:,:1]),batch[:,1:],mask.to(dev),args.method)
        err.backward()
        nn.utils.clip_grad_norm_(net.parameters(),2.)
        opt.step()
        sched.step()
        if i%50==0 or i in (1,args.steps):
            current=err.item()
            if not np.isfinite(current):
                raise ValueError('Nonfinite training loss')
            sec=round(time.monotonic()-start,2)
            print(i,round(current,5),sec,'s',flush=True)
            with (args.out/'progress.jsonl').open('a') as f:
                f.write(json.dumps(dict(step=i,batch_loss=current,seconds=sec))+'\n')
        if i in (args.steps//2,args.steps):
            state={k:v.detach().cpu() for k,v in net.state_dict().items()}
            temp=args.out/'tmp.pt'
            torch.save(dict(width=args.width,context=args.context,step=i,channels=CHANNELS,state=state,
                            studies=args.studies,train_digests=config['train_digests']),temp)
            temp.replace(args.out/f'step{i}.pt')


def load(path,dev):
    saved=torch.load(path,map_location='cpu',weights_only=True)
    if saved['channels']!=CHANNELS:
        raise ValueError('Unexpected channel order')
    model=Net(saved['width'],saved.get('context',False))
    model.load_state_dict(saved['state'])
    return model.eval().to(dev)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path('../../work/fields'))
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--studies',nargs='+',default=TRAIN)
    p.add_argument('--holdout',nargs='+',default=HOLDOUT)
    p.add_argument('--device',default='auto',choices=('auto','cpu','mps','cuda'))
    p.add_argument('--seed',type=int,default=2026)
    p.add_argument('--width',type=int,default=16)
    p.add_argument('--init',type=Path,help='Start from a compatible checkpoint with a fresh optimizer')
    p.add_argument('--lr',type=float,default=.002)
    p.add_argument('--context',action='store_true')
    p.add_argument('--balance-modality',action='store_true',help='Balance microscope types within each channel')
    p.add_argument('--multiscale',action='store_true',help='Sample paired crops at multiple magnifications')
    p.add_argument('--focus-studies',nargs='+',help='Also sample matching field IDs at annotated focal planes')
    p.add_argument('--steps',type=int,default=400)
    p.add_argument('--patch',type=int,default=128)
    p.add_argument('--batch',type=int,default=8)
    p.add_argument('--method',choices=('mae','mixed'),default='mixed')
    train(p.parse_args())
