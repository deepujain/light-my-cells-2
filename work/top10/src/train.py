import argparse,random,hashlib,copy,math,time,json,os
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from net import Scope
from learn import load,loss
from download import DEV,TRAIN,FRESH,CHECK

def rows(studies):
    return [r for p in sorted(Path('db').glob('s*.json')) if (r:=json.loads(p.read_text()))['study'] in studies]

def batch_source(train,dev,max_gb=36):
    loaded=[]
    size=0
    for r in train:
        if size+np.prod(r['shape'])*2>max_gb*1e9: continue
        a=np.load(Path('db')/(r['key']+'.npy'),allow_pickle=False)
        assert list(a.shape)==r['shape']
        t=torch.from_numpy(a.astype(np.float16)).to(dev).div_(4095.)
        size+=t.numel()*2
        loaded.append(dict(r,x=t))
    print('Loaded',len(loaded),round(size/1e9,3),'GB',flush=True)
    return loaded

def sample_loop(records,batch,patch,device,rng):
    pools=[]
    for c in range(4):
        valid=[r for r in records if r['mask'][c]]
        pools.append([[r for r in valid if r['mode']==m] for m in sorted({r['mode'] for r in valid})])
    eligible=[r for r in records if sum(r['mask'])]
    for r in eligible:
        idx=[0]+[k+1 for k,m in enumerate(r['mask']) if m]
        r['idx']=idx
    while True:
        side=int(patch*rng.choice([.75,1.,1.,1.,1.,1.25,1.5]))
        a=torch.zeros(batch,5,side,side,dtype=torch.float16,device=device)
        labels=[]
        for i in range(batch):
            if rng.random()<.85:
                group=rng.choices(pools,weights=[3,3,2,2])[0]
                r=rng.choice(rng.choice(group))
            else:r=rng.choice(eligible)
            t=r['x']
            h,w=t.shape[1:]
            sz=min(side,h,w)
            y=rng.randrange(h-sz+1);x=rng.randrange(w-sz+1)
            p=t[:,y:y+sz,x:x+sz]
            if sz!=side:
                p=F.interpolate(p[None].float(),size=side,mode='bilinear',align_corners=False)[0].half()
            # Match positive targets to their semantic indices. Unlabeled channels are masked.
            for source,index in enumerate(r['idx']): a[i,index].copy_(p[source])
            labels.append(r['mask'])
        a=a.float()
        if side!=patch:
            a=F.interpolate(a,size=patch,mode='bilinear',align_corners=False,antialias=True)
        if rng.random()<.5:a=a.flip(3)
        if rng.random()<.5:a=a.flip(2)
        if rng.random()<.5:a=a.transpose(2,3)
        x=a[:,:1]
        def noise():return torch.rand(batch,1,1,1,device=device)-.5
        x=(x-.5)*(1+noise()*.45)+.5+noise()*.12
        if rng.random()<.2:x=x+torch.randn_like(x)*.006
        yield x.clamp(0.,1.).contiguous(memory_format=torch.channels_last),a[:,1:],torch.tensor(labels,dtype=torch.float,device=device)

def criterion(p,y,m):
    p=p[:,:,16:-16,16:-16]
    y=y[:,:,16:-16,16:-16]
    # Penalize structural errors at native and coarser scales along with correlation and intensity errors.
    return .72*loss(p,y,m,'mixed')+.28*loss(F.avg_pool2d(p,4),F.avg_pool2d(y,4),m,'mixed')

@torch.no_grad()
def validate(net,valid,base=False):
    net.eval()
    stats=[]
    for x,y,m in valid:
        with torch.autocast('cuda',dtype=torch.bfloat16,enabled=x.is_cuda and not base):
            p=net(x)
        if base:p=p.pow(torch.tensor([1.5,1.65,1,1.6],device=x.device)[None,:,None,None])
        stats.append(criterion(p,y,m))
    return torch.stack(stats).mean().item()

def fit(a):
    torch.set_num_threads(4)
    torch.manual_seed(a.seed)
    rng=random.Random(a.seed)
    dev=torch.device(a.device)
    out=Path(a.out)
    out.mkdir(exist_ok=False,parents=True)
    train=rows(TRAIN)
    validation=rows(DEV)
    assert set(r['digest'] for r in train).isdisjoint(r['digest'] for r in validation)
    assert len(train)>=a.minimum and validation
    assert all(sum(r['mask'][i] for r in train)>0 for i in range(4))
    config={**vars(a),'torch':str(torch.__version__),'train':[r['key'] for r in train],'dev':[r['key'] for r in validation],'train_studies':sorted(set(r['study'] for r in train))}
    (out/'config.json').write_text(json.dumps(config,indent=2))
    print(len(train),len(validation),config['train_studies'],flush=True)
    data=batch_source(train,dev)
    val_data=batch_source(validation,dev)
    valid=[]
    for r in val_data:
        t=r['x'].float()
        s=min(512,t.shape[1]//32*32,t.shape[2]//32*32)
        y=(t.shape[1]-s)//2;x=(t.shape[2]-s)//2
        tile=t[:,y:y+s,x:x+s]
        target=torch.zeros(1,4,s,s,device=dev)
        for k,c in enumerate(i for i,z in enumerate(r['mask']) if z):target[0,c]=tile[k+1]
        valid.append((tile[None,:1],target,torch.tensor([r['mask']],device=dev).float()))
    baseline=validate(load(Path('average.pt'),dev),valid,True)
    print('V3 backbone on central crops',baseline,flush=True)
    model=Scope(a.width).to(dev,memory_format=torch.channels_last)
    if a.init:
        model.load_state_dict(torch.load(a.init,map_location='cpu',weights_only=True)['state'])
    ema=copy.deepcopy(model).eval().requires_grad_(False)
    ema_buffers=[v for v in ema.state_dict().values() if v.is_floating_point()]
    buffers=[v for v in model.state_dict().values() if v.is_floating_point()]
    opt=torch.optim.AdamW(model.parameters(),lr=a.lr,weight_decay=.0005,fused=dev.type=='cuda')
    sched=torch.optim.lr_scheduler.OneCycleLR(opt,max_lr=a.lr,total_steps=a.steps,pct_start=.08,div_factor=12.,final_div_factor=30.)
    print('parameters',sum(p.numel() for p in model.parameters()),flush=True)
    feeder=sample_loop(data,a.batch,a.patch,dev,rng)
    start=time.monotonic()
    best=math.inf
    def save(name,step):
        temp=out/'saving.tmp'
        torch.save(dict(state={k:v.cpu() for k,v in ema.state_dict().items()},width=a.width,step=step),temp)
        temp.replace(out/name)
    acc=[]
    for i in range(1,a.steps+1):
        x,y,m=next(feeder)
        opt.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.bfloat16,enabled=dev.type=='cuda'):
            p=model(x)
        err=criterion(p,y,m)
        err.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.5)
        opt.step();sched.step()
        with torch.no_grad():
            torch._foreach_lerp_(ema_buffers,buffers,max(.008,2/(i+1)))
        acc.append(err.detach())
        if i%100==0 or i in [1,10,a.steps] or i%a.eval==0:
            mean=torch.stack(acc).mean().item()
            assert math.isfinite(mean)
            acc=[]
            info=dict(step=i,train=mean,seconds=round(time.monotonic()-start,2),lr=opt.param_groups[0]['lr'])
            if i%a.eval==0 or i==a.steps:
                value=validate(ema,valid)
                info.update(validation=value,baseline=baseline)
                if value<best:
                    best=value
                    save('best.pt',i)
                save('latest.pt',i)
                if i in (a.steps//2,a.steps):save(f'step{i}.pt',i)
            print(json.dumps(info),flush=True)
            with (out/'history.jsonl').open('a') as f: f.write(json.dumps(info)+'\n')
    print('TRAINING COMPLETE',flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for key,x in dict(steps=12000,lr=.0017,seed=269,width=24,device='cuda',patch=384,batch=12,minimum=140,eval=500,out='first').items():
        p.add_argument('--'+key,type=type(x),default=x)
    p.add_argument('--init')
    fit(p.parse_args())
