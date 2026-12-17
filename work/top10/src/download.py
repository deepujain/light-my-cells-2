"""Fetch only selected focus planes via HTTP range. Only public challenge data."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
import hashlib,json,io,zipfile,sys,os,time,shutil
import numpy as np,tifffile
from official_focus import table
from sample import fetch,member,directory
from prepare import ARCHIVES,SOURCE,PATTERN,INPUTS
from runtime import scale,CHANNELS
for f in json.loads(Path('hf-tree.json').read_text()):
    if f['path'].startswith('Study_') and f['path'].endswith('.zip'):
        ARCHIVES[f['path'][6:8]]=(f['size'],f['lfs']['oid'])
DEV='02 21 57 08 45 51 58'.split()
CHECK='09 14 15 19 22 28 36 39 43 60 62 64 72'.split()
FRESH='11 20 34 47 53 61 68 70'.split()
TRAIN='01 04 06 10 12 18 37 41 56 63 65 05 07 24 13 17 23 30 32 35 38 40 42 44 49 52 54 55 66 69 73 25 16 29 31 33 46 48 50 67 71'.split()
assert not set(TRAIN)&set(DEV+CHECK+FRESH)
root=Path('db')
root.mkdir(exist_ok=True)
def items(st):
    index=table(Path('.'),st)
    size,_=ARCHIVES[st]
    tail=root/('tail'+st)
    if not tail.exists() or (st=='25' and tail.stat().st_size<min(size,6291456)):
        n=min(size,6291456 if st=='25' else 1048576)
        tail.write_bytes(fetch(f'{SOURCE}/Study_{st}.zip',size-n,size))
    fields={}
    with directory(st,tail) as z:
        for item in z.infolist():
            m=PATTERN.fullmatch(Path(item.filename).name)
            if not m or '__MACOSX' in item.filename:continue
            f,c,d=m.groups()
            c=c.lower()
            if index.get(f,{}).get(c)==int(d):fields.setdefault(f,{})[c]=item
    good=[]
    for f,ch in sorted(fields.items(),key=lambda x:int(x[0])):
        modes=[m for m in INPUTS if m in ch]
        if len(modes)==1 and any(c in ch for c in CHANNELS):good.append((f,modes[0],ch))
    if not good: raise ValueError('no matching fields')
    n=3 if st in DEV+FRESH else 20 if st in ['01','04','25','29'] else 10
    return [(st,*good[k]) for k in (range(min(n,len(good))) if st in DEV+FRESH else np.linspace(0,len(good)-1,min(len(good),n),dtype=int))]
def build(q):
    st,f,mode,ch=q
    key='s'+st+'_'+f
    target=root/(key+'.json')
    if target.exists():return
    if shutil.disk_usage(root).free<12*1024**3:raise ValueError('disk reserve')
    images=[]
    files={}
    for c in [mode]+CHANNELS:
        if c not in ch:continue
        item=ch[c]
        name,data=member(st,root,item)
        image=tifffile.imread(io.BytesIO(data)).squeeze()
        assert image.ndim==2 and min(image.shape)>=384 and max(image.shape)<=10000
        files[c]=[name,hashlib.sha256(data).hexdigest()]
        images.append(np.rint(scale(image)*4095).astype('uint16'))
        (root/'members'/st/Path(name).name).unlink()
    array=np.stack(images)
    np.save(root/(key+'.npy'),array,allow_pickle=False)
    info=dict(study=st,field=f,key=key,mode=mode,files=files,shape=list(array.shape),mask=[int(c in ch) for c in CHANNELS],digest=hashlib.sha256(array[0].tobytes()).hexdigest())
    temp=target.with_suffix('.tmp')
    temp.write_text(json.dumps(info))
    temp.replace(target)
def main():
    tasks=[]
    studies=TRAIN+DEV if len(sys.argv)==1 else sys.argv[1:]
    with ThreadPoolExecutor(4) as pool:
        jobs={pool.submit(items,s):s for s in studies}
        for job in as_completed(jobs):
            try: tasks.extend(job.result())
            except Exception as e: print('index failed',jobs[job],str(e)[:240],flush=True)
    print('scheduled',len(tasks),sum(sum(t.compress_size for t in ch.values()) for _,_,_,ch in tasks)/1e9,'GB',flush=True)
    tasks.sort(key=lambda q: (q[0] not in DEV, int(q[1])%7))
    bad=0
    with ThreadPoolExecutor(5) as pool:
        jobs={pool.submit(build,q):q for q in tasks}
        for i,j in enumerate(as_completed(jobs)):
            try:j.result()
            except Exception as e:
                bad+=1
                print('field failed',jobs[j][:3],str(e)[:220],flush=True)
                if bad>=25:
                    for u in jobs:u.cancel()
                    break
            if i%10==0:print('processed',i+1,'errors',bad,flush=True)
    print('complete',len(list(root.glob('s*.json'))),'fields',flush=True)
if __name__=='__main__':main()
