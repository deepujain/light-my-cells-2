"""Match public first-edition focus annotations to overlapping mirror fields."""
import argparse
from collections import defaultdict,Counter
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import io
import json
from pathlib import Path
import subprocess
import zipfile
import numpy as np
import tifffile
from prepare import PATTERN
from runtime import scale,CHANNELS
from sample import member

TABLE='https://codeberg.org/FranceBioImaging/LightMyCellsDatabase/raw/commit/b5c31fa7a0b26b67dcc1a23d83a000793de9e387/data/data_z_correspondence.csv'
SHA='c966ad408ce8ecd8ebd0fc864c2f51ffa33e6a3650b031d2c14afa22a97ad392'


def load_table(path):
    if not path.exists():
        content=subprocess.check_output(['curl','-fsSL','--max-time','60',TABLE])
        if hashlib.sha256(content).hexdigest()!=SHA:
            raise ValueError('Unexpected table')
        path.write_bytes(content)
    if hashlib.sha256(path.read_bytes()).hexdigest()!=SHA:
        raise ValueError('Wrong table version')
    focus=defaultdict(set)
    with path.open() as f:
        rows=csv.reader(f)
        next(rows)
        for st,name,c,z,best in rows:
            if best and float(best).is_integer():
                focus[st.zfill(2),name.split('_')[1],c.lower()].add(int(float(best)))
    return focus


def match(root,st,table):
    data=json.loads((root/'fields'/f'study{st}.json').read_text())
    matches={}
    with zipfile.ZipFile(root/('tail'+st)) as z:
        for item in z.infolist():
            m=PATTERN.fullmatch(Path(item.filename).name)
            if m and '__MACOSX' not in item.filename:
                field,c,level=m.groups()
                key=(field,c.lower(),int(level))
                if key in matches:
                    raise ValueError('Duplicate file')
                matches[key]=item
    for r in data['rows']:
        ready={}
        for c in r['files']:
            ids=table[st,r['field'],c]
            if len(ids)==1:
                level=next(iter(ids))
                item=matches.get((r['field'],c,level))
                if item is not None:
                    ready[c]=(level,item)
        yield r,ready


def build(root,studies):
    table=load_table(root/'planes.csv')
    dest=root/'focus'
    dest.mkdir(exist_ok=True)
    summary={'source':TABLE,'sha256':SHA,'studies':{}}
    for st in studies:
        records=[]
        pairs=list(match(root,st,table))
        counts=Counter()
        for r,ready in pairs:
            for c in r['files']:
                counts['unmapped' if c not in ready else 'same' if ready[c][0]==r['z'] else 'changed']+=1
        valid=[(r,ready) for r,ready in pairs if r['modality'] in ready and len(ready)>1]
        todo=[item for r,ready in valid for _,item in ready.values()]
        print(st,counts,len(valid),'fields',flush=True)
        def fetch(item):
            return member(st,root,item)
        with ThreadPoolExecutor(4) as pool:
            images=dict(pool.map(fetch,todo))
        for r,ready in valid:
            levels={c:lev for c,(lev,item) in ready.items()}
            if set(ready)==set(r['files']) and set(levels.values())=={r['z']}:
                continue
            row=dict(r)
            row.update(id=f"s{st}_f{r['field']}_focus",z=levels[r['modality']],levels=levels,
                       files={c:item.filename for c,(_,item) in ready.items()},
                       mask=[int(c in ready) for c in CHANNELS])
            data=np.zeros((5,*r['shape']),dtype=np.float32)
            for idx,c in enumerate([r['modality'],*CHANNELS]):
                if c not in ready:
                    continue
                plane=tifffile.imread(io.BytesIO(images[row['files'][c]])).squeeze()
                if list(plane.shape)!=r['shape']:
                    raise ValueError('Incorrect shape')
                data[idx]=scale(plane)
            row['input_digest']=hashlib.sha256(data[0].tobytes()).hexdigest()
            np.save(dest/(row['id']+'.npy'),data.astype(np.float16),allow_pickle=False)
            records.append(row)
        summary['studies'][st]=dict(matches=dict(counts),rows=records)
        (dest/f'study{st}.json').write_text(json.dumps(summary['studies'][st],indent=2))
        del images
    (dest/'source.json').write_text(json.dumps(summary,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('studies',nargs='+')
    p.add_argument('--root',type=Path,default=Path('../../work'))
    args=p.parse_args()
    build(args.root,args.studies)
