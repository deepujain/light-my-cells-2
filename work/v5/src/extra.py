"""Fetch only selected focus planes via HTTP range. Only public challenge data."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
import hashlib,json,io,zipfile,sys,os,time,shutil
import numpy as np,tifffile
from official_focus import table
from multivolume import fetch,member,directory
from prepare import ARCHIVES,SOURCE,PATTERN,INPUTS
from runtime import scale,CHANNELS
for f in json.loads(Path('hf-tree.json').read_text()):
    if f['path'].startswith('Study_') and f['path'].endswith('.zip'):
        ARCHIVES[f['path'][6:8]]=(f['size'],f['lfs']['oid'])
DEV='02 21 57 08 45 51 58'.split()
CHECK='09 14 15 19 22 28 36 39 43 60 62 64 72'.split()
FRESH='03 11 20 34 47 53 61 68 70'.split()
TRAIN='26 27 01 04 06 10 12 18 37 41 56 63 65 05 07 24 13 17 23 30 32 35 38 40 42 44 49 52 54 55 66 69 73 25 16 29 31 33 46 48 50 67 71'.split()
assert not set(TRAIN)&set(DEV+CHECK+FRESH)
root=Path('db')
root.mkdir(exist_ok=True)
def items(st):
    index=table(Path('.'),st)
    size,_=ARCHIVES[st]
    tail=root/('tail'+st)
    if not tail.exists() or (st=='25' and tail.stat().st_size<min(size,6291456)):
        n=min(size,8388608 if st in ['25','26','27'] else 1048576)
        tail.write_bytes(fetch(f'{SOURCE}/Study_{st}.zip',size-n,size))
    fields={};levels={}
    with directory(st,tail) as z:
        for item in z.infolist():
            m=PATTERN.fullmatch(Path(item.filename).name)
            if not m or '__MACOSX' in item.filename:continue
            f,c,d=m.groups()
            c=c.lower()
            if c in INPUTS: levels.setdefault((f,c),{})[int(d)]=item
            if index.get(f,{}).get(c)==int(d):fields.setdefault(f,{})[c]=item
    good=[]
    for f,ch in sorted(fields.items(),key=lambda x:int(x[0])):
        modes=[m for m in INPUTS if m in ch]
        if len(modes)==1 and any(c in ch for c in CHANNELS):good.append((f,modes[0],ch))
    if not good: raise ValueError('no matching fields')
    n=(48 if st in ('25','26','27') else 35) if st in TRAIN else (6 if st in FRESH else 4)
    ids=np.linspace(0,len(good)-1,min(n,len(good)),dtype=int)
    if st in FRESH:ids=np.arange(3,min(len(good),3+n))
    out=[]
    for ix,k in enumerate(ids):
        f,mode,ch=good[k]
        avail=levels[f,mode]
        z=index[f][mode]
        extra=[]
        if mode=='dic' or (st in TRAIN and ix%3==0):
            opts=[zz for zz in sorted(avail) if zz!=z]
            if opts:
                far=max(opts,key=lambda h:abs(h-z))
                mid=min(opts,key=lambda h:abs(abs(h-z)-3))
                extra=[(zz,avail[zz]) for zz in dict.fromkeys([far,mid] if mode=='dic' else [mid])]
        out.append((st,f,mode,ch,z,extra))
    return out
def build(q):
    st,f,mode,ch,z,extra=q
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
        (root/'members'/st/Path(name).name).unlink(missing_ok=True)
    for zz,item in extra:
        name,data=member(st,root,item)
        im=tifffile.imread(io.BytesIO(data)).squeeze()
        assert im.shape==images[0].shape
        images.append(np.rint(scale(im)*4095).astype('uint16'))
        files['alt'+str(zz)]=[name,hashlib.sha256(data).hexdigest()]
        (root/'members'/st/Path(name).name).unlink(missing_ok=True)
    array=np.stack(images)
    np.save(root/(key+'.npy'),array,allow_pickle=False)
    info=dict(z=z,offsets=[0]+[abs(zz-z) for zz,_ in extra],input_hashes=[hashlib.sha256(images[j].tobytes()).hexdigest() for j in [0]+list(range(len(images)-len(extra),len(images)))],study=st,field=f,key=key,mode=mode,files=files,shape=list(array.shape),mask=[int(c in ch) for c in CHANNELS],digest=hashlib.sha256(array[0].tobytes()).hexdigest())
    temp=target.with_suffix('.tmp')
    temp.write_text(json.dumps(info))
    temp.replace(target)
def main():
    tasks=[]
    studies=TRAIN+DEV+CHECK+FRESH if len(sys.argv)==1 else sys.argv[1:]
    with ThreadPoolExecutor(4) as pool:
        jobs={pool.submit(items,s):s for s in studies}
        for job in as_completed(jobs):
            try: tasks.extend(job.result())
            except Exception as e: print('index failed',jobs[job],str(e)[:240],flush=True)
    print('scheduled',len(tasks),sum(sum(t.compress_size for t in ch.values()) for _,_,_,ch,_,_ in tasks)/1e9,'GB',flush=True)
    tasks.sort(key=lambda q: (q[0] not in DEV, q[0] in CHECK+FRESH, int(q[1])%7))
    bad=0
    with ThreadPoolExecutor(7) as pool:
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
