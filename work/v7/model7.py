"""Four gated specialist decoders with learned focus and modality conditioning."""
import torch
import torch.nn as nn
import torch.nn.functional as F
from models import Expert
class Specialist(nn.Module):
 def __init__(self,w):
    super().__init__()
    self.coarse=nn.Conv2d(3*w,64,1)
    self.fine=nn.Conv2d(w,64,1)
    self.condition=nn.Sequential(nn.Linear(6*w,64),nn.SiLU(),nn.Linear(64,68))
    self.spatial=nn.Conv2d(64,128,3,padding=1,groups=4)
    self.outputs=nn.Conv2d(64,16,1,groups=4)
    nn.init.zeros_(self.outputs.weight)
    nn.init.zeros_(self.outputs.bias)
 def forward(self,z,coarse,context):
    cond=self.condition(context.mean((2,3)))
    # Preserve separate feature banks for each structure.
    b=self.fine(z)+F.interpolate(self.coarse(coarse),scale_factor=4,mode='bilinear',align_corners=False)
    b=b*(1+.5*cond[:,4:,None,None].tanh())
    a,g=self.spatial(b).reshape(b.shape[0],4,2,16,*b.shape[2:]).unbind(2)
    return self.outputs(b+(a*g.sigmoid()).flatten(1,2)),cond[:,:4]
class FocusModel(Expert):
 def __init__(self,w):
    super().__init__(w,'attention')
    self.special=Specialist(w)
 def forward(self,x):
    avg=lambda v,k:F.avg_pool2d(v,k,1,k//2,count_include_pad=False)
    a=avg(x,3)
    b=avg(F.avg_pool2d(x,2),5)
    c=avg(F.avg_pool2d(b,4),7)
    b=F.interpolate(b,scale_factor=2,mode='bilinear',align_corners=False)
    c=F.interpolate(c,scale_factor=8,mode='bilinear',align_corners=False)
    u=torch.cat([(x-.5)*2,(x-a)*12,(a-b)*6,(b-c)*3],1)
    y0=self.stem(F.pixel_unshuffle(u,2))
    y1=self.e1(y0);y2=self.e2(y1);y3=self.e3(y2)
    ctx=self.far(y3)
    coarse=self.d2(self.d3(ctx,y3),y2)
    z=self.d0(self.d1(coarse,y1),y0)
    correction,aux=self.special(z,coarse,ctx)
    return F.pixel_shuffle(self.output(z)+self.heads(z)+correction,2).float().sigmoid(),aux
def model(path='../v5/records/attention/best.pt',new=False):
 ck=torch.load(path,map_location='cpu',weights_only=True)
 net=FocusModel(ck['width'])
 missing,unexpected=net.load_state_dict(ck['state'],strict=new)
 assert not unexpected and all(k.startswith('special.') for k in missing)
 return net.eval()
