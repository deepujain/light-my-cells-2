"""Fine-tune V4 with real focal offsets, structure specialists, and validation on disjoint studies."""
import argparse,random,copy,time,json,math
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from models import build
from objectives import objective
from train import batch_source,rows
from download import TRAIN,DEV,CHECK,FRESH

def inputs(x,m):
    return [0]+list(range(1+sum(m),x.shape[0]))

def batches(data,batch,side,dev,rng,special):
    pools=[]
    for i in range(4):
        bymod=[[r for r in data if r['mask'][i] and r['mode']==mode] for mode in ('dic','bf','pc')]
        pools.append([p for p in bymod if p])
    assert all(pools)
    while True:
        s=int(side*rng.choice([.75,1.,1.,1.,1.,1.25,1.5]))
        a=torch.zeros(batch,5,s,s,dtype=torch.float16,device=dev)
        labels=[]
        for i in range(batch):
            pool=rng.choices(pools,weights=special)[0]
            if pool[0][0]['mode']=='dic' and rng.random()<.43:r=rng.choice(pool[0])
            else:r=rng.choice(rng.choice(pool))
            t=r['x'];idx=inputs(t,r['mask'])
            ix=rng.choice(idx[1:]) if len(idx)>1 and rng.random()<.42 else 0
            h,w=t.shape[1:];sz=min(s,h,w)
            y=rng.randrange(h-sz+1);x=rng.randrange(w-sz+1)
            q=t[:,y:y+sz,x:x+sz]
            if sz!=s:q=F.interpolate(q[None].float(),size=s,mode='bilinear',align_corners=False)[0].half()
            a[i,0].copy_(q[ix])
            for j,k in enumerate(c for c,f in enumerate(r['mask']) if f):a[i,k+1].copy_(q[j+1])
            labels.append(r['mask'])
        a=a.float()
        if side!=s:a=F.interpolate(a,size=side,mode='bilinear',align_corners=False,antialias=True)
        if rng.random()<.5:a=a.flip(2)
        if rng.random()<.5:a=a.flip(3)
        if rng.random()<.5:a=a.transpose(2,3)
        x=a[:,:1]
        noise=lambda:torch.rand(batch,1,1,1,device=dev)-.5
        x=(x-.5)*(1+noise()*.85)+.5+noise()*.21
        if rng.random()<.38:
            shade=torch.rand(batch,1,3,3,device=dev)-.5
            x=x+F.interpolate(shade,side,mode='bicubic',align_corners=False)*.2
        if rng.random()<.15:x=x+torch.randn_like(x)*rng.uniform(.001,.007)
        yield x.clamp(0,1).contiguous(memory_format=torch.channels_last),a[:,1:],torch.tensor(labels,dtype=torch.float32,device=dev)

def validation(data,dev,side):
    group=[]
    for r in data:
        v=r['x'];h,w=v.shape[1:];s=min(side,h,w)//32*32
        y=(h-s)//2;x=(w-s)//2
        tile=v[:,y:y+s,x:x+s].float()
        target=torch.zeros(1,4,s,s,device=dev)
        for j,k in enumerate(c for c,f in enumerate(r['mask']) if f):target[0,k].copy_(tile[j+1])
        for idx in inputs(tile,r['mask']):
            group.append((tile[None,idx:idx+1],target,torch.tensor([r['mask']],device=dev,dtype=torch.float)))
    return group

@torch.no_grad()
def validate(model,group,dev):
    model.eval()
    stats=[]
    for x,y,m in group:
        with torch.autocast('cuda',enabled=dev.type=='cuda',dtype=torch.bfloat16):p=model(x)
        stats.append(objective(p,y,m,1.))
    return torch.stack(stats).mean().item()

def fit(a):
    dev=torch.device(a.device)
    torch.manual_seed(a.seed);rng=random.Random(a.seed);torch.set_num_threads(4)
    out=Path(a.out);out.mkdir(exist_ok=False)
    tr,va=rows(TRAIN),rows(DEV)
    assert len(tr)>=a.minimum and len(va)>=20
    assert set(TRAIN).isdisjoint(DEV+CHECK+FRESH)
    assert not {v for r in tr for v in r['input_hashes']}&{v for r in va for v in r['input_hashes']}
    data=batch_source(tr,dev,max_gb=46)
    val=validation(batch_source(va,dev),dev,448)
    cfg=dict(vars(a),train=[r['key'] for r in data],dev=[r['key'] for r in va],planes=sum(len(r['offsets']) for r in data))
    (out/'config.json').write_text(json.dumps(cfg,indent=2))
    print('Training fields, planes, validation fields',len(data),cfg['planes'],len(va),flush=True)
    net=build(a.kind)
    ck=torch.load(a.init,map_location='cpu',weights_only=True)
    mis=net.load_state_dict(ck['state'],strict=False)
    assert not mis.unexpected_keys and all(any(tag in k for tag in ('heads','mix','context','vq')) for k in mis.missing_keys)
    net=net.to(dev,memory_format=torch.channels_last)
    ema=copy.deepcopy(net).eval().requires_grad_(False)
    params=lambda n:[v for v in n.state_dict().values() if v.is_floating_point()]
    current,average=params(net),params(ema)
    assert len(current)==len(average)
    init=validate(ema,val,dev)
    opt=torch.optim.AdamW(net.parameters(),lr=a.lr,weight_decay=.0004,fused=dev.type=='cuda')
    sched=torch.optim.lr_scheduler.OneCycleLR(opt,a.lr,total_steps=a.steps,pct_start=.10,div_factor=8,final_div_factor=25)
    print('Initial validation',init,'params',sum(t.numel() for t in net.parameters()),flush=True)
    feed=batches(data,a.batch,a.patch,dev,rng,a.weights)
    weight=torch.tensor(a.weights,device=dev)[None]
    def save(file,step):
        tmp=out/'tmp'
        torch.save(dict(state={k:v.cpu() for k,v in ema.state_dict().items()},kind=a.kind,width=24,step=step),tmp)
        tmp.replace(out/file)
    best=float('inf');losses=[]
    start=time.monotonic()
    for i in range(1,a.steps+1):
        x,y,m=next(feed)
        opt.zero_grad(set_to_none=True)
        with torch.autocast('cuda',enabled=dev.type=='cuda',dtype=torch.bfloat16):pred=net(x)
        loss=objective(pred,y,m,weight)
        if a.kind=='quantized':loss=loss+.2*net.far.vq.penalty
        loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),1.5)
        opt.step();sched.step()
        with torch.no_grad():torch._foreach_lerp_(average,current,max(.008,2/(i+1)))
        losses.append(loss.detach())
        if i in (1,10,a.steps) or i%100==0 or i%a.eval==0:
            err=torch.stack(losses).mean().item();losses=[]
            assert math.isfinite(err)
            r=dict(step=i,train=err,lr=opt.param_groups[0]['lr'],elapsed=round(time.monotonic()-start,1))
            if i%a.eval==0 or i==a.steps:
                score=validate(ema,val,dev);assert math.isfinite(score)
                r.update(validation=score,start_loss=init)
                if score<best:save('best.pt',i);best=score
                save('last.pt',i)
            print(json.dumps(r),flush=True)
            with (out/'history.jsonl').open('a') as f:f.write(json.dumps(r)+'\n')
    print('COMPLETED',a.out,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k,v in dict(out='focus',init='v4.pt',kind='scope',seed=307,lr=.00028,steps=6000,eval=500,batch=10,patch=512,minimum=630,device='cuda').items():
        p.add_argument('--'+k,type=type(v),default=v)
    p.add_argument('--weights',type=float,nargs=4,default=[1.,1.25,1.,1.25])
    fit(p.parse_args())
