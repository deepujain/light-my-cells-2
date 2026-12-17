"""Selective verified range reads from the public challenge training archives."""
import io,struct,hashlib,json,zipfile,copy,sys,concurrent.futures as futures
from pathlib import Path
from official_focus import table,Slice,fetch,PATTERN,INPUTS,CHANNELS,np,tifffile
base='https://seafile.lirmm.fr/d/6b9534811c8e4ed989a9/files/?p=%2F{}&dl=1'
sizes={r['file_name']:r['size'] for r in json.load(open('../official-index.json'))['dirent_list']}
root=Path('raw'); root.mkdir(exist_ok=True)
def index(st):
 parts=sorted(k for k in sizes if k.startswith('Study_'+st+'.z'))
 size=sizes[parts[-1]]
 p=root/('tail'+st)
 if not p.exists():
    for n in [524288,4194304,12582912]:
        raw=fetch(base.format(parts[-1]),max(0,size-n),size)
        i=raw.rfind(b'PK\x05\x06')
        if i<0:raise ValueError('invalid zip ending')
        length=struct.unpack_from('<I',raw,i+12)[0]
        if length+98<=len(raw):break
    p.write_bytes(raw)
 buf=bytearray(p.read_bytes())
 if len(parts)>1 and buf[-42:-38]==b'PK\x06\x07':
    disk,offset,count=struct.unpack_from('<IQI',buf,len(buf)-38)
    assert disk==count-1==len(parts)-1 and offset==size-98
    struct.pack_into('<IQI',buf,len(buf)-38,0,offset,1)
 with zipfile.ZipFile(Slice(buf,size-len(buf))) as z:
    fields={}
    for a in z.infolist():
        m=PATTERN.fullmatch(Path(a.filename).name)
        if not m or '__MACOSX' in a.filename: continue
        f,c,d=m.groups()
        levels=fields.setdefault(f,{}).setdefault(c.lower(),{})
        assert int(d) not in levels
        levels[int(d)]=a
 return parts,fields
def read(parts,entry):
 j=entry.volume; start=entry.header_offset; raw=bytearray()
 while len(raw)<entry.compress_size+4096 and j<len(parts):
    k=parts[j]; stop=min(sizes[k],start+entry.compress_size+4096-len(raw))
    assert stop>start
    raw.extend(fetch(base.format(k),start,stop))
    start=0;j+=1
 # zipfile checks header, name and CRC using the original directory record
 with zipfile.ZipFile(io.BytesIO(),mode='w') as tmp:
    tmp.mode='r';tmp.fp=Slice(raw,entry.header_offset)
    a=copy.copy(entry);a._end_offset=entry.header_offset+len(raw)
    b=tmp.read(a)
 assert len(b)==entry.file_size
 return b
def choose(st):
 parts,fields=index(st)
 focus=table(Path('.'),st); tasks=[]
 for f in sorted(focus,key=int):
    if st=='03' and f not in ['53','55','56','57']:continue
    pairs={c:fields[f][c][z] for c,z in focus[f].items() if z in fields.get(f,{}).get(c,{})}
    if not set(INPUTS)&pairs.keys() or not set(CHANNELS)&pairs.keys():continue
    for mode in INPUTS:
        if mode not in pairs:continue
        zs=fields[f][mode]; far=max(zs,key=lambda z:abs(z-focus[f][mode]))
        if far!=focus[f][mode]:pairs[mode+'_far']=zs[far]
    tasks.append((st,f,parts,pairs))
 print(st,len(fields),len(tasks),[list(t[-1]) for t in tasks[:1]],flush=True)
 return tasks
def build(t):
 st,f,parts,pairs=t
 path=root/f'{st}-{f}.json'
 if path.exists():return
 info={};shape=None
 for c,e in pairs.items():
    target=root/f'{st}-{f}-{c}.npy'
    b=read(parts,e);a=tifffile.imread(io.BytesIO(b)).squeeze()
    if shape is None:shape=a.shape
    assert a.ndim==2 and a.shape==shape and np.isfinite(a).all() and a.max()>a.min()
    np.save(target,a,allow_pickle=False)
    info[c]=[e.filename,hashlib.sha256(b).hexdigest(),hashlib.sha256(a.tobytes()).hexdigest()]
 assert len(set(v[2] for v in info.values()))==len(info),'duplicate planes'
 path.write_text(json.dumps(info))
 print('verified',st,f,shape,flush=True)
if __name__=='__main__':
 with futures.ThreadPoolExecutor(4) as pool:
    tasks=[]
    for st,q in [(s,pool.submit(choose,s)) for s in sys.argv[1:]]:
        try:
            t=q.result();tasks.extend(t[:4 if st in ['03','74','75','84','85','86','87'] else 3])
        except Exception as e:print('index error',st,repr(e),flush=True)
    jobs={pool.submit(build,t):t[:2] for t in tasks}
    for q in futures.as_completed(jobs):
        if q.exception():print('failed',jobs[q],repr(q.exception()),flush=True)
