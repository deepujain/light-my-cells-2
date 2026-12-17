"""Post-V4 exploratory test on development or repeat comparison images. Predictions cached before calibration."""
from evaluate import fields
from score import metrics,CHANNELS
import numpy as np,json,csv
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import sys
group=sys.argv[1] if len(sys.argv)>1 else 'dev'
assert group in ['dev','check']
root=Path('..')
def read(p):return json.loads(p.read_text())
config=read(root/'frozen-v4.json')
def test(task):
    st,key,i,c,target=task
    base,raw=[np.load(root/n/group/(key+'.npy'),mmap_mode='r')[i].astype('float32') for n in ['baseline','stage3']]
    v4=raw**config['powers'][i]
    rows=[]
    for w in ((0,.25,.5,.75,1) if group=="dev" else (0,.5 if c=="actin" else .75,1)):
        m=metrics(target,np.rint(((1-w)*base+w*v4)*65535).astype('uint16'),c)
        rows.append((key,st,c,w,m[c+'.PCC'],m[c+'.SSIM']))
    return rows
def tasks():
    for key,st,mode,im,truth in fields(group):
        for i,c in enumerate(CHANNELS):
            if c in ('actin','tubulin') and c in truth:yield st,key,i,c,truth[c]
with ThreadPoolExecutor(3) as pool:
    rows=[r for batch in pool.map(test,tasks()) for r in batch]
with open(f'../../../outputs/V5-Blend-{group}.csv','w') as f:
    w=csv.writer(f);w.writerow(['Field','Study','Channel','V4 weight','PCC','SSIM']);w.writerows(rows)
for c in ['actin','tubulin']:
    for mix in sorted({r[3] for r in rows if r[2]==c}):
        subset=[r for r in rows if r[2]==c and r[3]==mix]
        print(c,mix,np.mean([r[-2:] for r in subset],axis=0),len(subset))
