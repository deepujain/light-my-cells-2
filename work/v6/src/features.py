"""Collect deterministic spatial samples for supervised regression. No test labels."""
from pathlib import Path
import hashlib,sys,json,numpy as np
from runtime import scale,CHANNELS
from scoring import norm
from refine import signature,terms
out=Path('examples');out.mkdir(exist_ok=True)
def raw(r,c):
 return np.load('raw/'+r['study']+'-'+r['field']+'-'+c+'.npy')
def sample(r):
 assert r['part']=='dev'
 k=r['key']
 dest=out/(k+'.npz')
 if dest.exists():return
 v=np.load('pred/'+k+'.npy')
 image=scale(np.load('raw/'+k+'.npy'))
 rng=np.random.default_rng(int(r['digest'][:8],16))
 y,x=[rng.integers(0,n-6,size=(256,1)) for n in image.shape]
 idx=(y+np.arange(49)//7,x+np.arange(49)%7)
 d=dict(sig=signature(image))
 for c in r['targets']:
    d[c]=np.stack(list(terms(v,CHANNELS.index(c),idx)),axis=-1)
    d[c+'_target']=norm(raw(r,c))[idx].astype(np.float32)
 np.savez(dest,**d)
 print(k,flush=True)
if __name__=='__main__':
 for r in json.load(open('manifest.json')):
    if r['part']=='dev' and Path('pred/'+r['key']+'.npy').exists():sample(r)
