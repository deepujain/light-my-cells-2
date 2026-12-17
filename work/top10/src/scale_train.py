import argparse
import train
import robust
import torch
from torch.nn import functional as F
from scale_net import ScaleNet
criterion=train.criterion

def weighted(p,y,m):
    v=criterion(p,y,m)
    if not torch.is_grad_enabled():return v
    # Per-label foreground and background, masked so unknown fluorescence is never a negative.
    a=F.avg_pool2d(p,4).flatten(2)
    b=F.avg_pool2d(y,4).flatten(2)
    dot=(a*b).mean(2)
    overlap=(2*dot+.002)/(a.square().mean(2)+b.square().mean(2)+.002)
    contrast=(a-b).abs().mean(2)
    extra=1-overlap+contrast
    return v+.23*(extra*m).sum()/m.sum()
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k,v in dict(steps=14500,patch=512,width=24,lr=.00145,eval=500,batch=10,seed=1023,minimum=400,device='cuda',out='scale').items():
        p.add_argument('--'+k,type=type(v),default=v)
    p.add_argument('--init')
    train.Scope=ScaleNet
    train.criterion=weighted
    train.sample_loop=robust.aug
    train.fit(p.parse_args())
