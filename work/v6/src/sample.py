"""Reproducible small samples from the public training mirror via ZIP byte ranges."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import io
from pathlib import Path
import subprocess
import zipfile
from prepare import ARCHIVES, SOURCE, PATTERN, INPUTS, CHANNELS, extract


def fetch(url, start, end):
    n=end-start
    data=subprocess.check_output(['curl','-fsSL','--retry','2','--max-time','90','--range',
                                  f'{start}-{end-1}','--max-filesize',str(n),url])
    if len(data)!=n:
        raise ValueError('Incomplete byte range')
    return data


class Slice(io.BytesIO):
    def __init__(self, raw, offset):
        self.origin=offset
        super().__init__(raw)

    def tell(self):
        return super().tell()+self.origin

    def seek(self,pos,whence=0):
        return super().seek(pos-self.origin if whence==0 else pos,whence)+self.origin


def directory(st,tail):
    # ZIP64 locators have absolute offsets. Expose the remote file's coordinates
    # while keeping only its directory in memory.
    if ARCHIVES[st][0] >= 2**32:
        return zipfile.ZipFile(Slice(tail.read_bytes(),ARCHIVES[st][0]-tail.stat().st_size))
    return zipfile.ZipFile(tail)


def member(st, root, item):
    size,_=ARCHIVES[st]
    url=f"{SOURCE}/Study_{st}.zip"
    path=root/("study"+st+".zip")
    tail=root/("tail"+st)
    offset=size-tail.stat().st_size
    start=(offset if size < 2**32 else 0)+item.header_offset
    end=min(size,start+item.compress_size+4096)
    cache=root/'members'/st/Path(item.filename).name
    cache.parent.mkdir(parents=True,exist_ok=True)
    if not cache.exists() or cache.stat().st_size!=end-start:
        if path.exists() and path.stat().st_size>=end:
            with path.open('rb') as f:
                f.seek(start)
                raw=f.read(end-start)
        else:
            raw=fetch(url,start,end)
        partial=cache.with_suffix('.partial')
        partial.write_bytes(raw)
        partial.replace(cache)
    # ZipFile verifies the filename, compression stream and individual CRC32.
    with directory(st,tail) as reader:
        orig=reader.fp
        reader.fp=Slice(cache.read_bytes(),item.header_offset)
        try:
            data=reader.read(item.filename)
        finally:
            orig.close()
    return item.filename,data


def sample(st, root, dest, count):
    if count<1:
        raise ValueError('Need a positive field count')
    root.mkdir(exist_ok=True,parents=True)
    size,digest=ARCHIVES[st]
    url=f'{SOURCE}/Study_{st}.zip'
    tail=root/('tail'+st)
    if not tail.exists():
        partial=tail.with_suffix('.partial')
        partial.write_bytes(fetch(url,size-524288,size))
        with directory(st,partial) as check:
            check.infolist()
        partial.replace(tail)
    with directory(st,tail) as z:
        fields={}
        for item in z.infolist():
            match=PATTERN.fullmatch(Path(item.filename).name)
            if match and '__MACOSX' not in item.filename:
                f,c,lev=match.groups()
                fields.setdefault(f,{}).setdefault(int(lev),{})[c.lower()]=item
        take=[]
        for field,planes in sorted(fields.items(),key=lambda pair:int(pair[0])):
            levels=sorted(k for k,v in planes.items() if any(c in v for c in INPUTS))
            if not levels:
                continue
            selected=planes[levels[len(levels)//2]]
            if any(c in selected for c in CHANNELS):
                take.append(selected)
        # Fixed field selection independent of label content and scores.
        take=take[:count]
        def get(item):
            return member(st,root,item)
        todo=[item for files in take for item in files.values()]
        mini=root/f'subset-{st}.zip'
        if not todo:
            raise ValueError('No paired images in study '+st)
        partial=mini.with_suffix('.partial')
        with ThreadPoolExecutor(max_workers=4) as pool,zipfile.ZipFile(partial,'w') as archive:
            for name,data in pool.map(get,todo):
                archive.writestr(name,data)
        partial.replace(mini)
    extract(mini,st,dest,subset=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('studies',nargs='+',choices=list(ARCHIVES))
    p.add_argument('--count',type=int,default=8)
    p.add_argument('--root',type=Path,default=Path('../../work'))
    p.add_argument('--dest',type=Path,default=Path('../../work/fields'))
    args=p.parse_args()
    for st in args.studies:
        sample(st,args.root,args.dest,args.count)
