"""Whole-field fine tuning with an extra margin and a 384-pixel global view."""
import numpy as np,torch
import fit
from pathlib import Path
from types import SimpleNamespace
from torch.nn import functional as F
sample=fit.batches

def resize(data,dev,max_gb=None):
    records=[]
    for r in data:
        a=np.load(Path('db')/(r['key']+'.npy'))
        v=torch.tensor(a.astype('float32'),device=dev)[None]/4095
        v=F.interpolate(v,(384,384),mode='bilinear',align_corners=False,antialias=True)[0]
        records.append(dict(r,x=v.half()))
    return records

def full_batch(data,batch,side,dev,rng,special):
    while True:
        ix=[rng.choice(data) for _ in range(batch)]
        if rng.random()<.5:
            dic=[r for r in data if r['mode']=='dic']
            ix[:batch//2]=[rng.choice(dic) for _ in range(batch//2)]
        a=torch.zeros(batch,5,384,384,device=dev)
        for i,r in enumerate(ix):
            v=r['x']
            inputs=fit.inputs(v,r['mask'])
            k=0 if len(inputs)==1 or rng.random()<.55 else rng.choice(inputs[1:])
            a[i,0].copy_(v[k])
            for j,c in enumerate(c for c,m in enumerate(r['mask']) if m):a[i,c+1].copy_(v[j+1])
        if rng.random()<.5:a=a.flip(3)
        if rng.random()<.5:a=a.flip(2)
        if rng.random()<.5:a=a.transpose(2,3)
        a=F.pad(a,(16,16,16,16),'reflect')
        x=a[:,:1]
        x=(x-.5)*(.6+.8*torch.rand(batch,1,1,1,device=dev))+.43+.14*torch.rand(batch,1,1,1,device=dev)
        if rng.random()<.25:x=x+.007*torch.randn_like(x)
        yield x.clamp(0,1).contiguous(memory_format=torch.channels_last),a[:,1:],torch.tensor([r['mask'] for r in ix],device=dev,dtype=torch.float)
if __name__=='__main__':
    fit.batch_source=resize
    fit.batches=full_batch
    fit.fit(SimpleNamespace(out='whole',init='focus/best.pt',kind='expert',seed=861,lr=.00048,steps=6000,eval=500,batch=12,patch=384,minimum=380,device='cuda',weights=[1.,1.25,1.,1.25]))
