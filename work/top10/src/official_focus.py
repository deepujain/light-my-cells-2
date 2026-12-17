"""Read the organizer's V3 focus tables and fetch only selected single-plane TIFFs."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import json, csv, hashlib, io, zipfile, subprocess
import numpy as np
import tifffile
from sample import fetch,member,directory,Slice
from prepare import SOURCE,ARCHIVES,PATTERN,INPUTS
from runtime import CHANNELS,scale

URL='https://seafile.lirmm.fr/d/6b9534811c8e4ed989a9/files/?p=%2FStudy_info_filenames_and_optimal_focus_V3.zip&dl=1'
SHA='7fa73d0bbfd51b93d5694b5d2ed35ebb89e8e7b58c5a4d2ae90b592e23e5a414'
def table(root,st):
    p=root/'official-focus-v3.zip'
    if not p.exists():
        p.write_bytes(subprocess.check_output(['curl','-fsSL','--max-filesize','2000000',URL]))
    if hashlib.sha256(p.read_bytes()).hexdigest()!=SHA:
        raise ValueError('Focus table differs from the version used for validation')
    with zipfile.ZipFile(p) as z:
        name,=[n for n in z.namelist() if n.endswith('/Study_'+st+'_best_focus.tsv') and '__MACOSX' not in n]
        lines=z.read(name).decode('utf-8-sig').splitlines()
    result={}
    for r in csv.DictReader(lines,delimiter='\t'):
        key=r['image_id']
        if key in result: raise ValueError('duplicate field '+key)
        result[key]={k[:-7].lower():int(float(v)) for k,v in r.items() if k.endswith('_best_z') and v and float(v).is_integer()}
    return result

def get_study(root,st,n=3,targets=('nucleus','mitochondria'),folder='v3-check'):
    data=table(root,st)
    size,_=ARCHIVES[st]
    tail=root/('tail'+st)
    if not tail.exists():
        block=fetch(f'{SOURCE}/Study_{st}.zip',size-524288,size)
        with zipfile.ZipFile(Slice(block,size-len(block))) as check: check.infolist()
        tail.write_bytes(block)
    found={}
    with directory(st,tail) as z:
        for item in z.infolist():
            m=PATTERN.fullmatch(Path(item.filename).name)
            if not m or '__MACOSX' in item.filename: continue
            f,c,d=m.groups()
            c=c.lower()
            if data.get(f,{}).get(c)==int(d):
                if c in found.setdefault(f,{}): raise ValueError('Ambiguous image')
                found[f][c]=item
    rows=[]
    for f in sorted(found,key=int):
        channels=found[f]
        modes=set(channels)&set(INPUTS)
        if len(modes)!=1 or not set(targets).issubset(channels):continue
        mode,=modes
        keys=[mode,*targets]
        with ThreadPoolExecutor(3) as pool:
            planes=dict(pool.map(lambda k:member(st,root,channels[k]),keys))
        files={k:channels[k].filename for k in keys}
        arrays=[tifffile.imread(io.BytesIO(planes[files[k]])).squeeze() for k in keys]
        if any(a.ndim!=2 or a.shape!=arrays[0].shape for a in arrays): raise ValueError('Invalid pair')
        rows.append(dict(id=f's{st}_f{f}_v3',field=f,study=st,modality=mode,files=files,
                         mask=[int(c in targets) for c in CHANNELS],levels={k:data[f][k] for k in keys},
                         shape=list(arrays[0].shape),input_digest=hashlib.sha256(scale(arrays[0]).tobytes()).hexdigest(),
                         sha256={k:hashlib.sha256(planes[files[k]]).hexdigest() for k in keys}))
        print(st,f,rows[-1]['levels'],flush=True)
        if len(rows)==n:break
    if len(rows)!=n:raise ValueError('Insufficient matched fields '+st)
    (root/folder).mkdir(exist_ok=True)
    (root/folder/f'study{st}.json').write_text(json.dumps(dict(rows=rows,focus=SHA),indent=2))
if __name__=='__main__':
    from calibration_cache import CHECK,ROOT
    for st in CHECK:get_study(ROOT,st)
