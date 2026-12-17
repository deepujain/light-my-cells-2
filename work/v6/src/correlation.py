"""Fit study-grouped correction heads with matched losses. Only development data."""
from features import *
from refine import descriptor
import torch
import torch.nn.functional as F
torch.set_num_threads(2)
modes=['bf','dic','pc']
def gate(rows,features):
 x=torch.tensor(np.stack([features[r['key']]['sig'] for r in rows]))
 y=torch.tensor([modes.index(r['mode']) for r in rows])
 mu=x.mean(0);sd=x.std(0).clamp_min(1e-4)
 z=((x-mu)/sd).clamp(-3,3)
 # Ridge classifier. Low confidence interpolates smoothly across the three modes.
 t=F.one_hot(y,3).float()*3
 b=t.mean(0)
 w=torch.linalg.solve(z.T@z+3*torch.eye(z.shape[1]),z.T@(t-b))
 return dict(mean=mu.tolist(),std=sd.tolist(),coef=w.tolist(),bias=b.tolist())
def measures(p,y):
 a=p.detach().flatten(1)
 q=a.quantile(a.new_tensor([.02,.998]),dim=1)
 u=(p-q[0,:,None,None])/(q[1]-q[0]).clamp_min(1e-6)[:,None,None]
 avg=lambda x:x.mean((1,2))
 cos=lambda x,t:F.cosine_similarity(x.flatten(1),t.flatten(1),dim=1)
 center=lambda x:x-avg(x)[:,None,None]
 corr=cos(center(u),center(y))
 mx,my=[a.mean(-1) for a in (u,y)]
 dx,dy=[a-m[:,:,None] for a,m in ((u,mx),(y,my))]
 r=torch.maximum(u.amax((1,2))-u.amin((1,2)),y.amax((1,2))-y.amin((1,2))).detach()[:,None]
 c1=(.01*r)**2;c2=(.03*r)**2
 s=((2*mx*my+c1)*(2*(dx*dy).sum(-1)/48+c2)/((mx*mx+my*my+c1)*((dx*dx+dy*dy).sum(-1)/48+c2))).mean(1)
 return torch.stack([corr,s,avg(abs(u-y)),avg((u-y).square()).sqrt(),1-cos(u,y)],1)
def objective(v):
 return 5*(1-v[:,0])+.45*(1-v[:,1])+.55*v[:,2]+.25*v[:,3]+.75*v[:,4]
def data(rows,c,g,features):
 q=[r for r in rows if c in r['targets']]
 d=[features[r['key']] for r in q]
 x=torch.tensor(np.stack([z[c] for z in d]))
 y=torch.tensor(np.stack([z[c+'_target'] for z in d]))
 gate_values=torch.tensor(np.stack([descriptor(z['sig'],g) for z in d]))
 return q,x,y,gate_values
def fit(train,c,kind,g,features,steps):
 q,x,y,b=data(train,c,g,features)
 if kind=='single':b=b[:,:0]
 b=F.pad(b,(1,0),value=1.)
 w=torch.zeros(b.size(1),7,requires_grad=True)
 opt=torch.optim.Adam([w],lr=.025)
 weights=torch.tensor([1/sum(a['study']==r['study'] for a in q) for r in q])
 weights/=weights.sum()
 log=[]
 for step in range(steps+1):
    opt.zero_grad()
    # Use fixed patch subset per optimization step to reduce compute.
    sel=slice(None) if step%10==0 else slice(step%4,None,4)
    z=x[:,sel]
    pred=(z[...,0]+(z[...,1:]*(b@w)[:,None,None,:]).sum(-1)).clamp(0,1)
    v=measures(pred,y[:,sel])
    loss=(weights*objective(v)).sum()
    penalty=.09*w[0].square().sum()+.25*w[1:].square().sum()
    if step%10==0:
        log.append([step,loss.item(),*(v.detach()*weights[:,None]).sum(0).tolist()])
    if step==steps:break
    (loss+penalty).backward()
    opt.step()
    with torch.no_grad():w.clamp_(-.55,.55)
 assert torch.isfinite(w).all()
 return dict(weights=w.tolist(),**({'gate':g} if kind!='single' else {})),log
def run(rows,steps):
 features={r['key']:dict(np.load(out/(r['key']+'.npz'))) for r in rows}
 assert all(r['part']=='dev' for r in rows)
 history={};oof=[];models={}
 for fold in [0,1,2,3,4,-1]:
    test=[r for r in rows if r['fold']==fold]
    train=[r for r in rows if r['fold']!=fold]
    assert not set(r['study'] for r in train)&set(r['study'] for r in test)
    g=gate(train,features)
    for c in ['mitochondria','nucleus','actin','tubulin']:
        for kind in (['single','adaptive'] if c=='mitochondria' else ['single','adaptive']):
            spec,log=fit(train,c,kind,g,features,steps)
            key=f'{c}-{kind}-{fold}'
            history[key]=log;models[key]=spec
            if not any(c in r['targets'] for r in test):continue
            q,x,y,b=data(test,c,g,features)
            if kind=='single':b=b[:,:0]
            w=F.pad(b,(1,0),value=1.)@torch.tensor(spec['weights'])
            p=(x[...,0]+(x[...,1:]*w[:,None,None,:]).sum(-1)).clamp(0,1)
            for r,base,val,prob in zip(q,measures(x[...,0],y),measures(p,y),b):
                oof.append(dict(key=r['key'],study=r['study'],fold=fold,channel=c,kind=kind,base=base.tolist(),v6=val.tolist(),prob=prob.tolist()))
    print('fold',fold,len(train),len(test),flush=True)
 return history,oof,models
if __name__=='__main__':
 rows=json.load(open(sys.argv[1]))
 h,o,m=run(rows,int(sys.argv[2]))
 for name,data in [('history',h),('oof',o),('models',m)]:
    Path(sys.argv[3]+'-'+name+'.json').write_text(json.dumps(data,allow_nan=False))
