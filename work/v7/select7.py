"""Select a single shared specialist and a per-channel mix before scoring test labels."""
import json,numpy as np,hashlib
from pathlib import Path
from data import source,root,CHANNELS,scale
from refine import refine
from scoring import norm
v6cfg=json.load(open(root/'candidate.json'))['config']
def inputs(r):
 key=r['key']+'.npy'
 v=np.load(root/'pred'/key,mmap_mode='r')
 return {'V5':v,'V6':refine(v,scale(source(r)),v6cfg),**{k:np.load(Path('native')/k/key,mmap_mode='r') for k in ('paired','direct')}}
def values(p,y):
 avg=lambda a:np.mean(a,axis=1)
 ax=avg(p);ay=avg(y)
 vx=p-ax[:,None];vy=y-ay[:,None]
 span=max(np.ptp(p),np.ptp(y))
 c1=(.01*span)**2;c2=(.03*span)**2
 s=np.mean(((2*ax*ay+c1)*(2*np.sum(vx*vy,1)/48+c2))/((ax*ax+ay*ay+c1)*(np.sum(vx*vx+vy*vy,1)/48+c2)))
 cos=lambda u,v:np.mean(u*v)/max(1e-8,np.sqrt(np.mean(u*u)*np.mean(v*v)))
 return np.array([cos(p-p.mean(),y-y.mean()),s,np.mean(np.abs(p-y)),np.mean((p-y)**2)**.5,1-cos(p,y)])
def mix(a,b,w,power):
 if w==0:return a
 return (1-w)*a+w*np.power(b,np.float32(power))
def screen():
 store={c:{} for c in CHANNELS}
 for r in json.load(open('split.json'))['val']:
    v=inputs(r);rng=np.random.default_rng(int(r['digest'][:8],16))
    i,j=[rng.integers(0,n-6,(2048,1)) for n in r['shape']]
    ix=(i+np.arange(49)//7,j+np.arange(49)%7)
    for c in r['targets']:
        y=norm(source(r,c)[ix]);k=CHANNELS.index(c)
        pred={m:p[k][ix] for m,p in v.items()}
        d={'V6':values(norm(pred['V6']),y),'V5':values(norm(pred['V5']),y)}
        for name in ['paired','direct']:
            for exp in [1.,1.25]:
                for w in [.5,1.]:
                    a=mix(pred['V6'],pred[name],w,exp)
                    d[f'{name}/{w}/{exp}']=values(norm(a),y)
        store[c][r['study']]={m:x.tolist() for m,x in d.items()}
 Path('screen.json').write_text(json.dumps(store,indent=1))
 return store
def choose(store):
 utilities=[]
 for name in ('paired','direct'):
    total=0;config=[]
    for c in CHANNELS:
        cases=list(store[c].values())
        eligible=[(0.,0.,1.)]
        for m in cases[0]:
            if not m.startswith(name):continue
            _,w,e=m.split('/')
            delta=np.array([np.array(q[m])-q['V6'] for q in cases])
            if c in ['mitochondria','nucleus']:
                scores=delta@np.array([1.,.5,-1.5,-.75,-.6])
            else:scores=delta@np.array([1.,.65,0,0,0])
            robust=.5*scores.mean()+.5*np.median(scores)
            if delta[:,0].mean()>=0 and robust>0 and (c!='tubulin' or delta[:,1].mean()>=0):
                eligible.append((float(robust),float(w),float(e)))
        gain,w,e=max(eligible)
        total+=gain*(2 if c in ['nucleus','mitochondria'] else 1)
        config.append([w,e])
        print(name,c,len(cases),w,e,gain)
    utilities.append((total,name,config))
 total,name,cfg=max(utilities)
 spec=dict(branch=name,settings=cfg,channels=CHANNELS,sha256=hashlib.sha256(Path(name+'-last.pt').read_bytes()).hexdigest())
 p=Path('frozen.json')
 if p.exists():assert json.loads(p.read_text())==spec
 else:p.write_text(json.dumps(spec,indent=1))
 print(spec)
if __name__=='__main__':choose(screen())
