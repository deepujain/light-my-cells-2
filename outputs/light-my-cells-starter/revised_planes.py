"""Use official Study 03 replacements for the four selected actin images that changed."""
import json,hashlib,io,zipfile
from pathlib import Path
import numpy as np
import tifffile
from sample import Slice,fetch,member
from runtime import scale,CHANNELS
from v3_pairs import entries,ROOT

URL='https://seafile.lirmm.fr/d/6b9534811c8e4ed989a9/files/?p=%2FStudy_03.zip&dl=1'
SIZE=1298145318
def revised(apply=False):
    cache=ROOT/'revised-03'
    cache.mkdir(exist_ok=True)
    tail=ROOT/'official-tail03'
    if not tail.exists():tail.write_bytes(fetch(URL,SIZE-524288,SIZE))
    with zipfile.ZipFile(tail) as z:
        idx={Path(it.filename).name:it for it in z.infolist() if it.filename.endswith('.tiff')}
    report=dict(source=URL,records={})
    for r,items,levels in entries('03'):
        for c,old in items.items():
            name=Path(old.filename).name
            it=idx[name]
            if it.CRC==old.CRC:continue
            if c!='actin':raise ValueError('Unexpected change')
            file=cache/name
            if not file.exists():
                start=SIZE-tail.stat().st_size+it.header_offset
                block=fetch(URL,start,min(SIZE,start+it.compress_size+4096))
                with zipfile.ZipFile(tail) as z:
                    original=z.fp
                    z.fp=Slice(block,it.header_offset)
                    try:b=z.read(it.filename)
                    finally:original.close()
                file.write_bytes(b)
            b=file.read_bytes()
            if zipfile.crc32(b)!=it.CRC:raise ValueError('CRC')
            _,before=member('03',ROOT,old)
            a=tifffile.imread(io.BytesIO(before)).squeeze()
            y=tifffile.imread(io.BytesIO(b)).squeeze()
            if list(y.shape)!=r['shape']:raise ValueError('Shape')
            stats=dict(sha256=hashlib.sha256(b).hexdigest(),crc32=it.CRC,pixels_changed=int(np.count_nonzero(a!=y)))
            print(name,stats,flush=True)
            report['records'][name]=stats
            if apply:
                plane=ROOT/'v3-train'/('s03_f'+r['field']+'_official.npy')
                data=np.load(plane,allow_pickle=False)
                data[CHANNELS.index(c)+1]=scale(y)
                np.save(plane,data,allow_pickle=False)
    if len(report['records'])!=4:raise ValueError('Unexpected revision')
    Path('runs/calibration/official-03.json').write_text(json.dumps(report,indent=2))
if __name__=='__main__':
    import sys
    revised('--apply' in sys.argv)
