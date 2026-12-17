"""Residual U-Net, channel transformer and quantized bottleneck variants for virtual staining."""
import torch
import torch.nn as nn
from torch.nn import functional as F
from net import Scope,Residual,conv

class ChannelAttention(nn.Module):
    def __init__(self,c):
        super().__init__()
        self.norm=nn.GroupNorm(1,c)
        self.qkv=nn.Sequential(nn.Conv2d(c,3*c,1),nn.Conv2d(3*c,3*c,3,padding=1,groups=3*c))
        self.project=nn.Conv2d(c,c,1)
        self.temp=nn.Parameter(torch.full((1,4,1,1),2.))
        self.ff=nn.Sequential(nn.GroupNorm(1,c),nn.Conv2d(c,2*c,1),nn.GELU(),nn.Conv2d(2*c,c,1))
        self.alpha=nn.Parameter(torch.tensor(.1))
    def forward(self,x):
        b,c,h,w=x.shape
        q,k,v=self.qkv(self.norm(x)).reshape(b,3,4,-1,h*w).unbind(1)
        q=F.normalize(q,dim=-1,eps=1e-5)
        k=F.normalize(k,dim=-1,eps=1e-5)
        weights=(q@k.transpose(-1,-2)*self.temp).softmax(-1)
        a=self.project((weights@v).reshape(b,c,h,w))
        x=x+self.alpha*a
        return x+self.alpha*self.ff(x)

class Quantize(nn.Module):
    def __init__(self,c):
        super().__init__()
        self.enc=nn.Conv2d(c,32,1)
        self.book=nn.Parameter(F.normalize(torch.randn(128,32),dim=1))
        self.dec=nn.Conv2d(32,c,1)
        self.penalty=None
    def forward(self,x):
        y=F.normalize(self.enc(x).float().permute(0,2,3,1),dim=3)
        codes=F.normalize(self.book,dim=1)
        index=(y@codes.t()).argmax(-1)
        z=F.embedding(index,codes)
        if self.training:
            self.penalty=(z-y.detach()).square().mean()+.25*(y-z.detach()).square().mean()
            z=y+(z-y).detach()
        return x+self.dec(z.permute(0,3,1,2))

class Expert(Scope):
    def __init__(self,w,kind):
        super().__init__(w)
        self.kind=kind
        if kind=='attention':
            self.far.add_module('context',ChannelAttention(6*w))
            self.e3.add_module('mix',ChannelAttention(5*w))
        if kind=='quantized':
            self.far.add_module('vq',Quantize(6*w))
        # Four independent residual corrections from the shared decoder.
        self.heads=nn.Sequential(nn.Conv2d(w,32,1),nn.SiLU(),nn.Conv2d(32,32,3,padding=1,groups=4),nn.SiLU(),nn.Conv2d(32,16,1,groups=4))
        nn.init.zeros_(self.heads[-1].weight)
        nn.init.zeros_(self.heads[-1].bias)
        self.output=nn.Sequential(*list(self.output.children())[:2])
    def forward(self,x):
        def smooth(a,k):return F.avg_pool2d(a,k,1,k//2,count_include_pad=False)
        a=smooth(x,3)
        b=smooth(F.avg_pool2d(x,2),5)
        c=smooth(F.avg_pool2d(b,4),7)
        b=F.interpolate(b,scale_factor=2,mode='bilinear',align_corners=False)
        c=F.interpolate(c,scale_factor=8,mode='bilinear',align_corners=False)
        t=torch.cat([(x-.5)*2,(x-a)*12,(a-b)*6,(b-c)*3],1)
        y0=self.stem(F.pixel_unshuffle(t,2))
        y1=self.e1(y0); y2=self.e2(y1); y3=self.e3(y2)
        z=self.d0(self.d1(self.d2(self.d3(self.far(y3),y3),y2),y1),y0)
        return F.pixel_shuffle(self.output(z)+self.heads(z),2).float().sigmoid()

def build(kind,width=24):
    return Scope(width) if kind=='scope' else Expert(width,kind)

def restore(path,device='cpu'):
    ck=torch.load(path,weights_only=True,map_location='cpu')
    net=build(ck.get('kind','scope'),ck['width'])
    net.load_state_dict(ck['state'])
    return net.eval().to(device)
