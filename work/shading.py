from pathlib import Path
import sys,json
sys.path.insert(0,'.')
import numpy as np
from scipy.ndimage import uniform_filter,gaussian_filter
from learn import load,read
from compare import predict,raw
from runtime import scale,calibrate,CHANNELS
from score import metrics
import torch
root=Path('../../work')
cfg=json.load(open('bundle.json'))
dev='mps'
net=load(Path(cfg['checkpoint']),dev)
rows=read(root/'fields',['58','02','21','57'])
results=[]
for r in rows:
 if r['study']!='58':continue
 p=raw(r,root)
 x=scale(p[r['modality']])
 corr=scale(x-uniform_filter(x,101))
 smooth=scale(gaussian_filter(corr,1.4))
 for k,a in [('input',x),('flat',corr),('smooth',smooth),('blend',scale(.25*corr+.75*smooth))]:
  pred=calibrate(predict(net,a,dev,False),cfg['tiling']['powers'])
  values={}
  for i,c in enumerate(CHANNELS):
   if c in p:
    values.update(metrics(p[c],np.rint(pred[i]*65535).astype(np.uint16),c))
  print(r['id'],k,[(m,round(v,3)) for m,v in values.items() if m.endswith(('PCC','SSIM'))],flush=True)
  results.append(dict(id=r['id'],mode=k,metrics=values))
Path('runs/shading-pilot.json').write_text(json.dumps(results,indent=2))
