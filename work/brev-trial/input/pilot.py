"""Test whether changing only the two fluorescence heads helps across studies."""
import argparse, json, random, time, hashlib
from pathlib import Path
import torch
import numpy as np
from learn import load, loss

p=argparse.ArgumentParser()
p.add_argument('--steps',type=int,default=600)
p.add_argument('--device',default='cuda')
p.add_argument('--batch',type=int,default=12)
p.add_argument('--out',type=Path,default=Path('results'))
p.add_argument('--quick',action='store_true')
a=p.parse_args()
a.out.mkdir(exist_ok=False)
torch.set_num_threads(4)
torch.manual_seed(927)
rng=random.Random(889)
dev=torch.device(a.device)
if dev.type=='cuda':
    print(torch.cuda.get_device_name(),flush=True)
    assert 'A100' in torch.cuda.get_device_name()
def read(split):
    with np.load(split+'.npz',allow_pickle=False) as data:
        images=torch.tensor(data['images'].astype('float32')/4095,device=dev)
        mask=torch.tensor(data['mask'],dtype=torch.float32,device=dev)
    return images,mask
base=Path('average.pt')
m=load(base,dev).eval()
m.requires_grad_(False)
m.head.requires_grad_(True)
prior=m.head.weight.detach().clone()
opt=torch.optim.Adam(m.head.parameters(),lr=.001)
steps=torch.optim.lr_scheduler.CosineAnnealingLR(opt,a.steps,eta_min=.00003)
powers=torch.tensor([1.5,1.65],device=dev)[None,:,None,None]
def predict(x):
    return m(x)[:,:2].pow(powers)
valid,vm=read('dev')
train,tm=read('train')
if a.quick:
    valid,vm=valid[:4],vm[:4]
pool=[np.flatnonzero(tm[:,i].cpu().numpy()).tolist() for i in range(2)]
@torch.no_grad()
def evaluate():
    total=[]
    for b in valid.split(a.batch):
        x=b[:,:1]
        y=((m(x)[:,:2]+m(x.flip(3))[:,:2].flip(3))*.5).pow(powers)
        total.append(y)
    y=torch.cat(total)
    t=valid[:,1:]
    score=loss(y,t,vm,'mixed')
    center=lambda x:x-x.mean((-1,-2),keepdim=True)
    u=center(y).flatten(2)
    v=center(t).flatten(2)
    corr=torch.nn.functional.cosine_similarity(u,v,dim=2)
    err=(y-t).abs().mean((-1,-2))
    ret={'validation_loss':score.item()}
    for k,arr in [('mae',err),('pcc',corr)]:
        ret[k]=((arr*vm).sum(0)/vm.sum(0).clamp_min(1)).tolist()
    return ret
def save(name,i):
    ckpt=torch.load(base,map_location='cpu',weights_only=True)
    ckpt.update(state={k:v.detach().cpu() for k,v in m.state_dict().items()},step=i)
    tmp=a.out/'partial.pt'
    torch.save(ckpt,tmp)
    tmp.replace(a.out/name)
history=[]
start=time.monotonic()
best=float('inf')
for i in range(a.steps+1):
    if i:
        ix=[rng.choice(pool[j%2]) for j in range(a.batch)]
        batch=train[ix]
        batch=torch.rot90(batch,rng.randrange(4),(2,3))
        if rng.random()<.5: batch=batch.flip(3)
        pred=predict(batch[:,:1])
        error=loss(pred,batch[:,1:],tm[ix],'mixed')+.003*(m.head.weight-prior).square().sum()
        if not torch.isfinite(error):raise ValueError('Nonfinite loss')
        opt.zero_grad(set_to_none=True)
        error.backward()
        opt.step()
        steps.step()
    if i in (0,a.steps) or i%100==0:
        row=dict(step=i,training_batch_loss=error.item() if i else None,**evaluate(),seconds=round(time.monotonic()-start,2))
        print(json.dumps(row),flush=True)
        history.append(row)
        if row['validation_loss']<best:
            best=row['validation_loss']
            save('best.pt',i)
        (a.out/'history.json').write_text(json.dumps(history,indent=2,allow_nan=False))
save('last.pt',a.steps)
assert torch.equal(m.head.weight[2:],prior[2:])
(a.out/'config.json').write_text(json.dumps(dict(steps=a.steps,batch=a.batch,device=str(dev),version=str(torch.__version__),init=hashlib.sha256(base.read_bytes()).hexdigest(),train_patches=len(train),validation_patches=len(vm)),indent=2))
print('COMPLETE',flush=True)
