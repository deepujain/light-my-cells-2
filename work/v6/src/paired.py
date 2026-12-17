"""Native resolution scoring of the predeclared unseen studies and familiar fields."""
from protocol import *
from features import raw
from refine import refine
from scoring import score,CHANNELS
from runtime import scale
import time,numpy as np
def evaluate(r,cfg):
 k=r['key']
 v=np.load('pred/'+k+'.npy')
 x=scale(np.load('raw/'+k+'.npy'))
 p=refine(v,x,cfg)
 out={}
 for c in r['targets']:
    y=raw(r,c)
    j=CHANNELS.index(c)
    b=score(y,v[j])
    if not cfg[j]:
        assert np.array_equal(p[j],v[j])
        a=b
    else:a=score(y,p[j])
    out[c]={'V5':b,'V6':a}
 return out
def want(r):
 return (r['part']=='unseen' and r['field']==first(r['study'])) or (r['part']=='familiar' and r['offset']==0)
if __name__=='__main__':
 import sys
 for i in range(250):
    if Path('candidate.json').exists():break
    time.sleep(4)
 frozen=Path('candidate.json').read_bytes()
 cfg=json.loads(frozen)['config']
 tag=hashlib.sha256(frozen).hexdigest()
 dest=Path('paired');dest.mkdir(exist_ok=True)
 rows=[]
 for st in external+list(familiar):
    f=first(st) if st in external else familiar[st]
    path=Path('raw')/f'{st}-{f}.json'
    for i in range(350):
        if path.exists():break
        time.sleep(5)
    for k,item in json.load(open(path)).items():
        mode=k.split('_')[0]
        if mode not in INPUTS or (st in familiar and k!=mode):continue
        key=path.stem+'-'+k
        p=Path('pred')/(key+'.npy')
        for i in range(300):
            if p.exists():break
            time.sleep(5)
        if not p.exists():raise ValueError('no prediction '+key)
        row=dict(study=st,field=f,key=key,targets=[c for c in CHANNELS if c in json.load(open(path))])
        q=dest/(key+'.json')
        if not q.exists():
            t=time.time()
            scores=evaluate(row,cfg)
            q.write_text(json.dumps(dict(frozen=tag,scores=scores),allow_nan=False))
            print('scored',key,round(time.time()-t,1),flush=True)
        assert json.load(open(q))['frozen']==tag
        rows.append(key)
 data=manifest()
 test=[r for r in data if want(r)]
 assert sorted(rows)==sorted(r['key'] for r in test)
 assert pick(data)==json.load(open('dev.json'))
 Path('manifest.json').write_text(json.dumps(data,indent=1))
 Path('test.json').write_text(json.dumps(test,indent=1))
 print('verified',len(test))
