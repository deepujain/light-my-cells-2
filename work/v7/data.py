import numpy as np,json,hashlib
from pathlib import Path
from runtime import CHANNELS,scale,resize
root=Path('../v6/src')
records=json.load(open(root/'manifest.json'))
dev='02 15 21 36 45 51 58 62 72'.split()
def role(r):
 if r['part'] in ['unseen','familiar']:return r['part']
 return 'val' if r['study'] in dev else 'train'
def source(r,c=None):
 k=r['key'] if c is None else r['study']+'-'+r['field']+'-'+c
 return np.load(root/'raw'/(k+'.npy'),mmap_mode='r')
def input_plane(r):
 a=scale(source(r))
 if max(a.mean(0).std(),a.mean(1).std())>=.075:
    a=scale(a-resize(resize(a,16,16,True),*a.shape))
 return a
def split():
 groups={};seen={}
 for r in records:
    k=role(r)
    if k=='train' or (root/'pred'/(r['key']+'.npy')).exists():
        groups.setdefault(k,[]).append(r)
    for key in [r['study']+'-'+r['field'],r['digest']]:
        assert seen.setdefault(key,k)==k
 for k,q in groups.items():print(k,len(q),'planes',len({x['study'] for x in q}),'studies',sum(x['offset']>0 for x in q),'defocused')
 assert {r['key'] for r in groups['unseen']}=={r['key'] for r in json.load(open(root/'test.json')) if r['part']=='unseen'}
 return groups
def cache(r):
 p=Path('cache')/(r['key']+'.npz')
 if p.exists():return
 x=input_plane(r)
 rng=np.random.default_rng(int(r['digest'][:8],16))
 n=10 if role(r)=='train' else 6
 size=320
 coords=[tuple(rng.integers(0,m-size+1) for m in x.shape) for i in range(n)]
 def crop(a):return np.stack([a[i:i+size,j:j+size] for i,j in coords])
 t=np.zeros((n,4,size,size),np.float16)
 for c in r['targets']:
    a=source(r,c);lo,hi=np.percentile(a,[2,99.8])
    assert hi>lo
    t[:,CHANNELS.index(c)]=np.clip((crop(a).astype(np.float32)-lo)/(hi-lo),0,1)
 # Store paired sharp crops as privileged training inputs only.
 if r['offset'] and role(r)=='train':
    ref=input_plane(dict(r,key=r['key'].removesuffix('_far')))
 else:ref=x
 np.savez(p,x=crop(x).astype(np.float16),y=t,sharp=crop(ref).astype(np.float16))
if __name__=='__main__':
 from concurrent.futures import ThreadPoolExecutor
 Path('cache').mkdir(exist_ok=True)
 g=split()
 Path('split.json').write_text(json.dumps(g,indent=1))
 with ThreadPoolExecutor(3) as pool:
    for i,_ in enumerate(pool.map(cache,g['val']+g['train'])):
        if not i%20:print(i,flush=True)
