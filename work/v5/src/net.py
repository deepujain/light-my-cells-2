"""Multi-scale fluorescence restoration from transmitted light."""
import torch
import torch.nn as nn
import torch.nn.functional as F

def conv(cin,cout,k=3,stride=1):
    return nn.Sequential(nn.Conv2d(cin,cout,k,stride,k//2,bias=False),nn.BatchNorm2d(cout),nn.SiLU())

class Residual(nn.Module):
    def __init__(self,c):
        super().__init__()
        self.body=nn.Sequential(conv(c,c),nn.Conv2d(c,c,3,padding=1,bias=False),nn.BatchNorm2d(c))
        nn.init.constant_(self.body[-1].weight,.35)
    def forward(self,x):
        return self.body(x)+x

class Up(nn.Module):
    def __init__(self,hi,lo):
        super().__init__()
        self.reduce=conv(hi,lo,1)
        self.fuse=nn.Sequential(conv(2*lo,lo),Residual(lo))
    def forward(self,x,skip):
        y=F.interpolate(self.reduce(x),scale_factor=2,mode='nearest')
        return self.fuse(torch.cat([skip,y],1))

class Scope(nn.Module):
    def __init__(self,w=24):
        super().__init__()
        self.w=w
        self.stem=nn.Sequential(conv(16,w),Residual(w))
        self.e1=nn.Sequential(conv(w,2*w,3,2),Residual(2*w))
        self.e2=nn.Sequential(conv(2*w,3*w,3,2),Residual(3*w),Residual(3*w))
        self.e3=nn.Sequential(conv(3*w,5*w,3,2),Residual(5*w),Residual(5*w))
        self.far=nn.Sequential(conv(5*w,6*w,3,2),Residual(6*w),Residual(6*w))
        self.d3=Up(6*w,5*w)
        self.d2=Up(5*w,3*w)
        self.d1=Up(3*w,2*w)
        self.d0=Up(2*w,w)
        self.output=nn.Sequential(conv(w,w),nn.Conv2d(w,16,1),nn.PixelShuffle(2))
        nn.init.constant_(self.output[1].bias,-2.)
    def forward(self,x):
        # A raw plane and three local contrast bands. All features come from the input.
        def smooth(a,k): return F.avg_pool2d(a,k,1,k//2,count_include_pad=False)
        a=smooth(x,3)
        b=smooth(F.avg_pool2d(x,2),5)
        c=smooth(F.avg_pool2d(b,4),7)
        b=F.interpolate(b,scale_factor=2,mode='bilinear',align_corners=False)
        c=F.interpolate(c,scale_factor=8,mode='bilinear',align_corners=False)
        t=torch.cat([(x-.5)*2,(x-a)*12,(a-b)*6,(b-c)*3],1)
        y0=self.stem(F.pixel_unshuffle(t,2))
        y1=self.e1(y0)
        y2=self.e2(y1)
        y3=self.e3(y2)
        z=self.d3(self.far(y3),y3)
        z=self.d0(self.d1(self.d2(z,y2),y1),y0)
        return self.output(z).float().sigmoid()
