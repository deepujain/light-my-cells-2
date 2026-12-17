from pathlib import Path
import numpy as np,json,sys,time,hashlib
import runtime
base=Path('../../v5/release')
cfg=json.load(open(base/'bundle.json'))
out=Path('pred');out.mkdir(exist_ok=True)
def run(k):
 p=out/(k+'.npy')
 if p.exists():return
 x=runtime.scale(np.load('raw/'+k+'.npy'))
 t=time.time()
 v=runtime.predict(cfg,x,base)
 tmp=p.with_suffix('.tmp.npy');np.save(tmp,v);tmp.replace(p)
 print(k,x.shape,round(time.time()-t,2),flush=True)
if __name__=='__main__':
 for k in sys.argv[1:]:run(k)
