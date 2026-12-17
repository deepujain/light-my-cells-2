"""Screen postprocessing on the development data. The two evaluation groups stay untouched."""
from pathlib import Path
import json,sys
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from scipy.stats import rankdata
from scipy.ndimage import gaussian_filter
from evaluate import fields
from score import metrics,CHANNELS

def options(c):
    if c in ('actin','tubulin'):
        return [(p,s) for p in (1.,1.3,1.6,2.,.8) for s in (0.,1.25,2.5)]
    return [(p,0.) for p in (1.,1.25,1.5,1.75,2.,2.4,.8)]
def assess(q):
    key,idx,c,x,y,stride=q
    result={}
    ys=y[::stride,::stride]
    sigmas=sorted({s for _,s in options(c)})
    for sig in sigmas:
        a=(gaussian_filter(x,sig) if sig else x)[::stride,::stride]
        for p,s in options(c):
            if s!=sig:continue
            k=f'{p}_{s}'
            b=np.power(a,np.float32(p))
            result[k]=metrics(ys,np.rint(b*65535).astype('uint16'),c)
    return key,c,result

def analyze(name):
    folder=Path('..')/name/'dev'
    pending=[]
    data={}
    with ThreadPoolExecutor(3) as pool:
        for key,st,mode,im,truth in fields('dev'):
            a=np.load(folder/(key+'.npy'),mmap_mode='r')
            for i,c in enumerate(CHANNELS):
                if c not in truth:continue
                pending.append(pool.submit(assess,(key,i,c,a[i].astype('float32'),truth[c],3)))
            if len(pending)>8:
                for fut in pending:
                    label,c,res=fut.result()
                    data.setdefault(c,{})[label]=res
                pending=[]
        for fut in pending:
            label,c,res=fut.result()
            data.setdefault(c,{})[label]=res
    output={}
    for c,rows in data.items():
        keys=list(next(iter(rows.values())))
        cols=list(next(iter(rows.values()))[keys[0]])
        studies=sorted({key.split('_')[0] for key in rows})
        vals=np.array([[[r[o][col] for col in cols] for o in keys] for r in rows.values()])
        direction=np.array([1 if k.endswith(('SSIM','PCC')) else -1 for k in cols])
        bystudy=np.stack([np.mean(vals[[k.startswith(s+'_') for k in rows]],axis=0) for s in studies])
        mean=(vals.mean(0)+bystudy.mean(0))*.5
        collective=rankdata(-mean*direction,axis=0).mean(1)
        individual=rankdata(-bystudy*direction,axis=1).mean((0,2))
        order=np.argsort(collective+individual)
        output[c]={keys[i]:dict(avg=mean[i].tolist(),rank=float(collective[i]),by_study=float(individual[i])) for i in order}
        print(c,cols,[(keys[i],mean[i].round(4).tolist()) for i in order[:3]],flush=True)
    (folder/'calibration.json').write_text(json.dumps(output,indent=2))
if __name__=='__main__':analyze(sys.argv[1])
