"""Reconstruct the original study split with official best-focus pairs, one row per field."""
import json, zipfile,hashlib,io
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import tifffile
from official_focus import table,SHA
from runtime import CHANNELS,scale
from sample import member
from prepare import PATTERN
ROOT=Path('../../work')
def entries(st):
    index=table(ROOT,st)
    found={}
    with zipfile.ZipFile(ROOT/('tail'+st)) as z:
        for item in z.infolist():
            m=PATTERN.fullmatch(Path(item.filename).name)
            if not m or '__MACOSX' in item.filename:continue
            f,c,d=m.groups()
            c=c.lower()
            if index.get(f,{}).get(c)==int(d):
                if c in found.setdefault(f,{}):raise ValueError('Duplicate')
                found[f][c]=item
    for r in json.loads((ROOT/'fields'/f'study{st}.json').read_text())['rows']:
        f=r['field']
        items=found.get(f,{})
        if r['modality'] in items and any(c in items for c in CHANNELS):
            yield r,items,index[f]

def collect(studies,download):
    dest=ROOT/'v3-train'
    todo=[]
    records={}
    for st in studies:
        records[st]=list(entries(st))
        missing={}
        for r,items,levels in records[st]:
            for item in items.values():
                p=ROOT/'members'/st/Path(item.filename).name
                if not p.exists():missing[item.filename]=item
        print(st,len(records[st]),'pairs;',len(missing),'missing planes',sum(item.compress_size for item in missing.values())//1000000,'MB',flush=True)
        todo.extend((st,item) for item in missing.values())
    if not download:return
    dest.mkdir(exist_ok=True)
    def one(args):
        st,item=args
        member(st,ROOT,item)
    with ThreadPoolExecutor(5) as pool:
        for i,_ in enumerate(pool.map(one,todo)):
            if i%10==0:print('Fetched',i+1,len(todo),flush=True)
    seen=set()
    for st in studies:
        rows=[]
        for r,items,levels in records[st]:
            row=dict(r,id='s'+st+'_f'+r['field']+'_official',levels=levels,z=levels[r['modality']],
                     mask=[int(c in items) for c in CHANNELS], files={k:v.filename for k,v in items.items()})
            data=np.zeros((5,*r['shape']),np.float32)
            for i,c in enumerate([r['modality']]+CHANNELS):
                if c not in items:continue
                _,b=member(st,ROOT,items[c])
                a=tifffile.imread(io.BytesIO(b)).squeeze()
                if list(a.shape)!=r['shape']:raise ValueError('Image size mismatch')
                data[i]=scale(a)
            digest=hashlib.sha256(data[0].tobytes()).hexdigest()
            if digest in seen:raise ValueError('Duplicate input')
            seen.add(digest)
            row.update(input_digest=digest)
            np.save(dest/(row['id']+'.npy'),data.astype(np.float16),allow_pickle=False)
            rows.append(row)
        (dest/('study'+st+'.json')).write_text(json.dumps(dict(rows=rows,focus_sha256=SHA),indent=2))
        print('Ready',st,len(rows),flush=True)

if __name__=='__main__':
    import sys
    plan=json.loads(Path('runs/confirmation-plan.json').read_text())
    collect(plan['training']+plan['development'],'--fetch' in sys.argv)
