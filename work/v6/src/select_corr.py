"""Guardrails for model selection. No external labels are read."""
import json,numpy as np,hashlib
from pathlib import Path
from runtime import CHANNELS
def read(s):return json.load(open(s))
def select():
 o=read('corr-oof.json');models=read('corr-models.json')
 choices=[];audit=[]
 for c in CHANNELS:
    best=0;choice=None
    for kind in (['single','adaptive'] if c=='mitochondria' else ['single','adaptive']):
        rows=[r for r in o if r['channel']==c and r['kind']==kind]
        studies=sorted({r['study'] for r in rows})
        d=np.stack([np.mean([np.array(r['v6'])-r['base'] for r in rows if r['study']==s],0) for s in studies])
        d*=np.array([1,1,-1,-1,-1])
        gains=d.mean(0)
        utility=d@np.array([1,.55,1.65,.75,.65])
        robust=min(np.delete(utility,i).mean() for i in range(len(utility)))
        ok=bool(gains[0]>=0 and gains[1]>=0 and np.sum(gains>0)>=3 and robust>0)
        print(c,kind,len(d),gains.round(5),round(robust,5),ok)
        audit.append(dict(channel=c,model=kind,studies=studies,oriented_gains=gains.tolist(),loo_min=float(robust),eligible=ok))
        if ok and robust>best:best=robust;choice=kind
    choices.append(choice)
 cfg=[models[f'{c}-{k}--1'] if k else None for c,k in zip(CHANNELS,choices)]
 data=dict(channels=CHANNELS,config=cfg,choices=choices,selection=audit)
 path=Path('corr-frozen.json')
 payload=json.dumps(data,allow_nan=False,indent=1)
 if path.exists():assert path.read_text()==payload
 else:path.write_text(payload)
 print(choices,hashlib.sha256(path.read_bytes()).hexdigest())
if __name__=='__main__':select()
