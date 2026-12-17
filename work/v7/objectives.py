import torch
from torch.nn import functional as F

def objective(p,y,m,weights):
    p=p[:,:,16:-16,16:-16]
    y=y[:,:,16:-16,16:-16]
    # Match spatial agreement at several scales without penalizing missing channels.
    def per_scale(a,b):
        a=a.flatten(2);b=b.flatten(2)
        ap=a.mean(-1);bp=b.mean(-1)
        aa=a.square().mean(-1);bb=b.square().mean(-1);ab=(a*b).mean(-1)
        va=(aa-ap.square()).clamp_min(0)
        vb=(bb-bp.square()).clamp_min(0)
        corr=(ab-ap*bp)/((va+1.e-6)*(vb+1.e-6)).sqrt()
        cos=ab/((aa+1.e-6)*(bb+1.e-6)).sqrt()
        confidence=vb/(vb+.00012)
        return confidence*(1.-corr)+.58*(1.-cos)*bb/(bb+.0002)
    x=F.avg_pool2d(p,4); t=F.avg_pool2d(y,4)
    c=.67*per_scale(p,y)+.33*per_scale(x,t)
    e=(p-y).abs().mean((2,3))
    rms=((p-y).square().mean((2,3))+1e-6).sqrt()
    a,b,aa,bb,ab=F.avg_pool2d(torch.cat((p,y,p*p,y*y,y*p),1),7,4).chunk(5,1)
    s=((2*a*b+.0001)*(2*(ab-a*b)+.0009))/((a*a+b*b+.0001)*((aa+bb-a*a-b*b).clamp_min(0)+.0009))
    high=lambda v:v-F.avg_pool2d(v,9,1,4,count_include_pad=False)
    detail=per_scale(high(x),high(t))
    loss=c+.35*(1-s.mean((2,3)))+1.35*e+.65*rms+.16*detail
    return (loss*m*weights).sum()/(m*weights).sum().clamp_min(1.)
