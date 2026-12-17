"""PCC sensitivity check on three local DIC fields. Only scoring changes between paired rows."""
from pathlib import Path
import json,sys,csv
import numpy as np,tifffile
release=Path('../v5/release')
sys.path.insert(0,str(release))
import runtime
def corr(a,b):
    x=a.astype(np.float64).ravel();y=b.astype(np.float64).ravel()
    x-=x.mean();y-=y.mean()
    return (x*y).mean()/np.sqrt(np.mean(x*x)*np.mean(y*y))
def norm(a):
    l,h=np.percentile(a,[2,99.8])
    assert h>l
    u=(a.astype('float64')-l)/(h-l)
    return (65535*u).astype(np.uint16),u
cfg=json.loads((release/'bundle.json').read_text())
with open('../../outputs/V6-Scoring-Check.csv','w') as f:
 w=csv.writer(f);w.writerow(['Study','Field','Structure','Unclipped uint16 PCC','Float PCC','Raw PCC','Change'])
 for s in ('02','21','58'):
    row=json.load(open('../v3-train/study'+s+'.json'))['rows'][0]
    def load(c):
        import io,hashlib,struct,zlib
        name,sha=json.load(open(f"../v5/records/db/s{s}_{row['field']}.json"))['files'][c]
        buf=(Path('../members')/s/Path(name).name).read_bytes()
        assert buf[:4]==b'PK\x03\x04'
        offset=30+sum(struct.unpack_from('<HH',buf,26))
        method=struct.unpack_from('<H',buf,8)[0]
        assert method in [0,8]
        data=zlib.decompress(buf[offset:],-15) if method==8 else buf[offset:offset+struct.unpack_from('<I',buf,18)[0]]
        assert hashlib.sha256(data).hexdigest()==sha
        return tifffile.imread(io.BytesIO(data)).squeeze()
    im=runtime.scale(load('dic'))
    print(s,im.shape,flush=True)
    preds=runtime.predict(cfg,im,release)
    for i,c in enumerate(runtime.CHANNELS):
        if c not in row['files']:continue
        raw=load(c);y=np.rint(preds[i]*65535).astype('uint16')
        a,b=norm(raw);x,z=norm(y)
        old,new,direct=corr(a,x),corr(b,z),corr(raw,y)
        assert abs(new-direct)<1e-9
        result=[s,row['field'],c,old,new,direct,new-old]
        w.writerow(result);f.flush();print(result,flush=True)
