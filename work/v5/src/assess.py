"""Full-resolution prediction and evaluation on separate studies. V3 and V4 are fixed."""
import math,sys,json,time,hashlib
from pathlib import Path
from collections import defaultdict
import numpy as np
import torch
from torch.nn import functional as F
from models import restore
from learn import load
from train import rows
from download import DEV,CHECK,FRESH,TRAIN
from runtime import CHANNELS
import argparse
splits={'dev':DEV,'check':CHECK,'fresh':FRESH}
def loadnet(name,dev):
    if name=="attflat":name="attention"
    if name=='v3':return load(Path('average.pt'),dev).eval()
    return restore('v4.pt' if name=='v4' else name+'/best.pt',dev)

def fields(group,device):
    data=rows(splits[group])
    assert set(r['study'] for r in data).isdisjoint(TRAIN)
    tr={x for r in rows(TRAIN) for x in r['input_hashes']}
    seen=set()
    for r in data:
        a=np.load(Path('db')/(r['key']+'.npy'))
        ids=[0]+list(range(1+sum(r['mask']),len(a)))
        truth=[c for c,x in enumerate(r['mask']) if x]
        y=torch.tensor(a[1:len(truth)+1].astype('float32'),device=device)/4095
        for k,idx in enumerate(ids):
            digest=hashlib.sha256(a[idx].tobytes()).hexdigest()
            assert digest==r['input_hashes'][k] and digest not in tr
            if digest in seen:continue
            seen.add(digest)
            x=torch.tensor(a[idx].astype('float32'),device=device)/4095
            row=dict(field=r['key'],study=r['study'],mode=r['mode'],offset=r['offsets'][k],primary=k==0,digest=digest)
            yield row,x,truth,y

def smooth(p):
    for _ in range(3):
        b=F.pad(p[None,None],(1,1,1,1),'reflect')[0,0]
        b=(b[:,:-2]+2*b[:,1:-1]+b[:,2:])*.25
        p=(b[:-2]+2*b[1:-1]+b[2:])*.25
    return p

def infer(model,x,name,flip=True,tile=1024):
    if name=="attflat":
        from lighting import adjust
        x=adjust(x,1.)
    h,w=x.shape
    if name=='whole':
        u=F.interpolate(x[None,None],(384,384),mode='bilinear',align_corners=False,antialias=True)
        u=F.pad(u,(16,16,16,16),'reflect')
        z=model(torch.cat([u,u.flip(3)])) if flip else model(u)
        pred=(z[0]+z[1].flip(2))*.5 if flip else z[0]
        return F.interpolate(pred[None,:,16:-16,16:-16],(h,w),mode='bilinear',align_corners=False)[0]
    halo=128
    if name=='v3':tile=864
    core=tile-2*halo
    step=16 if name=='v3' else 32
    def sz(v):return math.ceil(v/math.ceil(v/core)/step)*step
    dy,dx=sz(h),sz(w)
    a=F.pad(x[None,None],(halo,halo+(-w)%dx,halo,halo+(-h)%dy),'reflect')
    pred=x.new_empty(4,h,w)
    for i in range(0,h,dy):
        for j in range(0,w,dx):
            q=a[:,:,i:i+dy+2*halo,j:j+dx+2*halo]
            z=model(torch.cat([q,q.flip(3)])) if flip else model(q)
            p=(z[0]+z[1].flip(2))*.5 if flip else z[0]
            b=min(h-i,dy);c=min(w-j,dx)
            pred[:,i:i+b,j:j+c]=p[:,halo:halo+b,halo:halo+c]
    pred=pred.clamp(0,1)
    if name=='v3':
        pred=pred**x.new_tensor([1.5,1.65,1.,1.6])[:,None,None]
        for c in (2,3):pred[c]=smooth(pred[c])
    if name=='v4':pred=pred**x.new_tensor([1.2,1.2,1.25,1.4])[:,None,None]
    return pred

def normalize(v):
    # Exact implementation on normal-size cases. Use bounded samples for very large arrays.
    flat=v.flatten(1)
    z=torch.quantile(flat[:,::max(1,math.ceil(flat.size(1)/10000000))],v.new_tensor([.02,.998]),dim=1)
    lo,hi=[u[:,None,None] for u in z]
    return torch.where(hi>lo,(v-lo)/(hi-lo).clamp_min(1e-7),v)
def metrics(x,y,percentiles=True):
    # Batch x H x W, computed in fp32 with the same valid 7x7 SSIM windows as scikit-image.
    if percentiles:x,y=normalize(x),normalize(y)
    avg=lambda a:a.mean((1,2))
    ex,ey=avg(x),avg(y)
    xx,yy=x-ex[:,None,None],y-ey[:,None,None]
    def cos(u,v):return avg(u*v)/(avg(u*u)*avg(v*v)).sqrt().clamp_min(1e-12)
    corr=cos(xx,yy)
    delta=x-y
    span=lambda a:a.amax((1,2))-a.amin((1,2))
    r=torch.maximum(span(x),span(y)).clamp_min(1e-5)[:,None,None]
    c1=(.01*r)**2;c2=(.03*r)**2
    pool=lambda a:F.avg_pool2d(a.unsqueeze(1),7,1).squeeze(1)
    a,b=pool(x),pool(y)
    v=(pool(x*x)+pool(y*y)-a*a-b*b)*(49/48)
    cov=(pool(x*y)-a*b)*(49/48)
    ssim=avg((2*a*b+c1)*(2*cov+c2)/((a*a+b*b+c1)*(v+c2)))
    return torch.stack([ssim,corr,avg(delta.abs()),torch.linalg.vector_norm(delta,dim=(1,2)),1-cos(x,y)],1)
names=['SSIM','PCC','MAE','E_dist','C_dist']
def score(z,y,truth,percentiles=True):
    vals=metrics(torch.round(z[truth]*65535)/65535,y,percentiles).cpu().numpy()
    assert np.isfinite(vals).all()
    return {CHANNELS[c]+'.'+names[j]:float(v[j]) for c,v in zip(truth,vals) for j in range(5 if c<2 else 2)}
def write_json(p,obj):
    tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(obj,allow_nan=False,indent=1));tmp.replace(p)
@torch.inference_mode()
def cache(name,group,device):
    net=loadnet(name,device)
    target=Path('cache')/group/name;target.mkdir(parents=True,exist_ok=True)
    start=time.monotonic()
    rows=[]
    for row,x,truth,y in fields(group,device):
        pred=infer(net,x,name)
        row['scores']=score(pred,y,truth)
        row['direct']=score(pred,y,truth,False)
        row['truth']=truth
        # Decimate after inference for fast calibration comparisons.
        sample=torch.stack((pred[truth],y))[:,: ,::4,::4].half().cpu().numpy()
        np.save(target/(row['digest']+'.npy'),sample)
        rows.append(row)
        if len(rows)%20==0:print(group,name,len(rows),round(time.monotonic()-start,2),flush=True)
    write_json(target/'summary.json',rows)
    print(group,name,'evaluated',len(rows),'fields and planes',flush=True)
if __name__=='__main__':
    torch.set_num_threads(3)
    torch.backends.cuda.matmul.allow_tf32=True
    p=argparse.ArgumentParser()
    p.add_argument('names',nargs='+')
    p.add_argument('--group',default='dev',choices=splits)
    p.add_argument('--device',default='cuda')
    a=p.parse_args()
    for model in a.names:cache(model,a.group,a.device)
