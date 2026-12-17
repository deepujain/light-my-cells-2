"""Alternative training loss emphasizing full-image metrics under varying illumination."""
from pathlib import Path
import torch
from torch.nn import functional as F
import train
import argparse
validate_loss=train.criterion
feed=train.sample_loop
def aug(*args):
    rng=args[-1]
    for x,y,m in feed(*args):
        if rng.random()<.4:
            # Soft gradients simulate shading variations between transmitted-light acquisitions.
            a=torch.rand(x.size(0),1,3,3,device=x.device)-.5
            x=(x+F.interpolate(a,x.shape[-2:],mode='bicubic',align_corners=False)*.19).clamp(0,1)
        if rng.random()<.25:
            x=0.6*x+.4*F.avg_pool2d(x,3,1,1,count_include_pad=False)
        yield x,y,m

def robust(p,y,m):
    reference=validate_loss(p,y,m)
    if not torch.is_grad_enabled():return reference
    # Correct for different stain intensities across experiments. Pair the two
    # predicted percentiles with the measured ones on each label separately.
    def normalize(x):
        t=x[:,:,16:-16:6,16:-16:6].flatten(2)
        t=t.sort(-1).values
        lo=t[:,:,int(.02*t.shape[-1]),None,None]
        hi=t[:,:,int(.998*t.shape[-1]),None,None]
        return (x-lo)/(hi-lo).clamp(min=.10)
    py=normalize(p)
    yy=normalize(y)
    # Keep most of the raw intensity objective. Only evaluate the normalized
    # part on fields with visible signal in the current crop.
    exists=(y.amax(dim=(2,3))>.15).float()*m
    denom=exists.sum().clamp_min(1.)
    dist=F.smooth_l1_loss(py,yy,beta=.07,reduction='none').mean((2,3))
    detail=(F.avg_pool2d(py-yy,8).abs()).mean((2,3))
    return reference+(.5*dist*exists+.2*detail*exists).sum()/denom

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k,v in dict(steps=8000,patch=512,width=24,lr=.0004,eval=500,batch=12,seed=689,minimum=320,device='cuda',out='stage3').items():
        p.add_argument('--'+k,type=type(v),default=v)
    p.add_argument('--init')
    train.criterion=robust
    train.sample_loop=aug
    train.fit(p.parse_args())
