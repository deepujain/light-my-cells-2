"""Controlled comparison with and without privileged in-focus information."""
from model7 import *
from objectives import objective
from data import CHANNELS,Path,json,np
import random,time,sys,math,copy
def train(mode,steps,device):
 torch.set_num_threads(3);torch.manual_seed(137);random.seed(137);np.random.seed(137)
 d=torch.device(device)
 net=model().to(d)
 # Batch norm statistics stay fixed on small, varied microscopy batches.
 net.requires_grad_(False)
 for layer in (net.d3,net.d2,net.d1,net.d0,net.heads,net.special):layer.requires_grad_(True)
 teacher=model().requires_grad_(False).to(d) if mode=='paired' else None
 opt=torch.optim.AdamW([dict(params=net.special.parameters(),lr=.0015),dict(params=[p for k,p in net.named_parameters() if p.requires_grad and not k.startswith('special.')],lr=.00007)],weight_decay=.001)
 sched=torch.optim.lr_scheduler.OneCycleLR(opt,max_lr=[.0015,.00007],total_steps=steps,pct_start=.12,div_factor=8)
 split=json.load(open('split.json'))
 rows=split['train'];blur=[r for r in rows if r['offset']];mito=[r for r in rows if 'mitochondria' in r['targets']]
 bystudy=[[r for r in rows if r['study']==s] for s in sorted({r['study'] for r in rows})]
 weights=torch.tensor([1.,1.8,1.,1.2],device=d)
 bank={}
 def batch(q,ix=None):
    batch=[]
    for r in q:
        k=r['key']
        if k not in bank:
            with np.load('cache/'+k+'.npz') as obj:bank[k]={s:obj[s] for s in ['x','y']+(['sharp'] if r['offset'] else [])}
        item=bank[k];i=random.randrange(10) if ix is None else ix
        batch.append((item['x'][i],item['y'][i],[c in r['targets'] for c in CHANNELS],['bf','dic','pc'].index(r['mode']),int(r['offset']>0),item.get('sharp',item['x'])[i]))
    x,y,m,mod,far,sharp=[torch.from_numpy(np.stack(t)).to(d,dtype=torch.float32) for t in zip(*batch)]
    x=x[:,None];sharp=sharp[:,None]
    if ix is None:
        axes=[v for v in (2,3) if random.random()<.5]
        if axes:x,y,sharp=[t.flip(axes) for t in (x,y,sharp)]
        if random.random()<.5:x,y,sharp=[t.transpose(2,3) for t in (x,y,sharp)]
    return x,y,m,mod.long(),far,sharp
 val=[batch(split['val'][i:i+3],ix) for i in range(0,9,3) for ix in (0,1)]
 @torch.no_grad()
 def validate():
    losses=[];pcc=[];masks=[]
    for x,y,m,*_ in val:
        p,_=net(x)
        losses.append(objective(p,y,m,weights))
        center=lambda t:t[:,:,16:-16,16:-16].flatten(2)-t[:,:,16:-16,16:-16].flatten(2).mean(-1,keepdim=True)
        pcc.append(F.cosine_similarity(center(p),center(y),dim=-1)*m);masks.append(m)
    return torch.stack(losses).mean().item(),(torch.cat(pcc).sum(0)/torch.cat(masks).sum(0)).tolist()
 print(mode,device,steps,'trainable',sum(p.numel() for p in net.parameters() if p.requires_grad),flush=True)
 best=float('inf');logs=[];start=time.time();running=[]
 for step in range(steps+1):
    if step:
        q=[random.choice(blur),random.choice(mito)]+[random.choice(random.choice(bystudy)) for _ in range(2)]
        x,y,m,mod,far,sharp=batch(q)
        opt.zero_grad(set_to_none=True)
        p,aux=net(x)
        direct=objective(p,y,m,weights)
        loss=direct+.025*F.cross_entropy(aux[:,:3],mod)+.02*F.binary_cross_entropy_with_logits(aux[:,3],far)
        if teacher is not None:
            with torch.no_grad():t,_=teacher(sharp[:1])
            # Only use a sharp teacher for channels that agree with the true reference.
            centered=lambda a:(a-a.mean((2,3),keepdim=True)).flatten(2)
            reliability=F.cosine_similarity(centered(t),centered(y[:1]),dim=2).clamp(0,1)*m[:1]
            loss=loss+.25*((1-F.cosine_similarity(centered(p[:1]),centered(t),dim=2))*reliability).sum()/reliability.sum().clamp_min(1.)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
        opt.step();sched.step()
        running.append(direct.detach())
    if step==1 or step%max(1,steps//8)==0 or step==steps:
        v,pc=validate()
        assert math.isfinite(v) and np.isfinite(pc).all()
        log=dict(step=step,loss=torch.stack(running).mean().item() if running else None,val=v,pcc=pc,seconds=round(time.time()-start,2))
        running=[];logs.append(log);print(log,flush=True)
        Path(mode+'.json').write_text(json.dumps(logs,indent=1))
        if v<best or step==steps:
            ck=dict(state={k:v.cpu() for k,v in net.state_dict().items()},width=net.w,step=step)
            if v<best:torch.save(ck,mode+'-best.pt');best=v
            if step==steps:torch.save(ck,mode+'-last.pt')
if __name__=='__main__':train(sys.argv[1],int(sys.argv[2]),sys.argv[3])
