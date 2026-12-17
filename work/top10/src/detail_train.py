"""Focus the next run on structure and texture while preserving the shape estimates."""
import argparse
import train
from robust import aug
import torch
from torch.nn import functional as F
ref=train.criterion

def criterion(p,y,m):
    v=ref(p,y,m)
    if not torch.is_grad_enabled():return v
    # Ignore the tile boundary. Supervise the position of bright cellular structures
    # at several scales instead of penalizing only average intensity.
    pred=p[:,:,16:-16,16:-16]
    target=y[:,:,16:-16,16:-16]
    weights=m*m.new_tensor([.85,1.,1.8,1.7])
    def compare(x,t):
        x=x.flatten(2)
        t=t.flatten(2)
        x=x-x.mean(-1,keepdim=True)
        t=t-t.mean(-1,keepdim=True)
        energy=t.square().mean(-1)
        denom=((x.square().mean(-1)+1.e-6)*(energy+1.e-6)).sqrt()
        corr=(x*t).mean(-1)/denom
        info=weights*energy/(energy+.0003)
        return (info*(1-corr)).sum()/info.sum().clamp_min(.1)
    a=F.avg_pool2d(pred,4)
    b=F.avg_pool2d(target,4)
    lowa=F.avg_pool2d(a,9,1,4,count_include_pad=False)
    lowb=F.avg_pool2d(b,9,1,4,count_include_pad=False)
    return v+.28*compare(a,b)+.17*compare(a-lowa,b-lowb)

def vary(*args):
    rng=args[-1]
    for x,y,m in aug(*args):
        if rng.random()<.25:
            # Simulate smooth, nonuniform backgrounds without changing measured labels.
            small=F.avg_pool2d(x,16)
            shade=F.avg_pool2d(small,11,1,5,count_include_pad=False)
            high=x-F.interpolate(shade,scale_factor=16,mode='bilinear',align_corners=False)
            x=(high*rng.uniform(.88,1.38)+rng.uniform(.35,.6)).clamp(0,1)
        yield x,y,m
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k,v in dict(steps=11000,patch=640,width=24,lr=.00038,eval=500,batch=10,seed=383,minimum=400,device='cuda',out='detail').items():
        p.add_argument('--'+k,type=type(v),default=v)
    p.add_argument('--init',default='stage3/best.pt')
    train.criterion=criterion
    train.sample_loop=vary
    train.fit(p.parse_args())
