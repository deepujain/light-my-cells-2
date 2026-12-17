"""Restore local structure using shading-corrected transmitted light and multiscale gradients."""
import torch
from torch import nn
from torch.nn import functional as F
from net import conv,Residual,Up

class ScaleNet(nn.Module):
    def __init__(self,w=24):
        super().__init__()
        self.stem=nn.Sequential(conv(8,w),Residual(w))
        self.e1=nn.Sequential(conv(w,2*w,3,2),Residual(2*w),Residual(2*w))
        self.e2=nn.Sequential(conv(2*w,3*w,3,2),Residual(3*w),Residual(3*w))
        self.e3=nn.Sequential(conv(3*w,5*w,3,2),Residual(5*w),Residual(5*w))
        self.context=nn.Sequential(conv(5*w,6*w,3,2),Residual(6*w),Residual(6*w),Residual(6*w))
        self.d3=Up(6*w,5*w)
        self.d2=Up(5*w,3*w)
        self.d1=Up(3*w,2*w)
        self.d0=Up(2*w,w)
        self.signal=nn.Sequential(conv(w,w),nn.Conv2d(w,4,1))
        nn.init.constant_(self.signal[1].bias,-2.)
    def forward(self,x):
        def avg(a,k=2):return F.avg_pool2d(a,k,k)
        def low(a,k):return F.avg_pool2d(a,k,1,k//2,count_include_pad=False)
        def up(a,k):return F.interpolate(a,scale_factor=k,mode='bilinear',align_corners=False)
        a=avg(x)
        b=low(a,5)
        c=up(low(avg(a,4),9),4)
        d=up(low(avg(a,16),7),16)
        e=(x-low(x,3)).abs()
        contrast=avg(e)
        # Use continuous orientation-invariant contrast hints to separate cell interiors from edges.
        features=torch.cat([(a-.5)*2,(a-b)*9,(b-c)*4,(c-d)*3,(a-d)*3,contrast*12,
                            low(contrast,5)*12,low((a-b).abs(),7)*6],1)
        x0=self.stem(features)
        x1=self.e1(x0)
        x2=self.e2(x1)
        x3=self.e3(x2)
        t=self.d3(self.context(x3),x3)
        t=self.d0(self.d1(self.d2(t,x2),x1),x0)
        return up(self.signal(t).float(),2).sigmoid()
