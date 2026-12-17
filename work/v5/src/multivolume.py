"""Read individual planes from the split study archives, validating every CRC."""
import json,struct,zipfile,copy,functools
from pathlib import Path
from sample import Slice,fetch,directory as standard_directory,member as standard_member
from prepare import SOURCE,ARCHIVES
sizes={x['path']:x['size'] for x in json.load(open('hf-tree.json'))}
parts={s:sorted(k for k in sizes if k.startswith('Study_'+s+'.z')) for s in ['26','27']}
@functools.lru_cache(2)
def taildata(st,tail):
    b=bytearray(tail.read_bytes())
    loc=b.rfind(b'PK\x06\x07')
    assert loc==len(b)-42 and b[loc-56:loc-52]==b'PK\x06\x06'
    disk,offset,n=struct.unpack_from('<IQI',b,loc+4)
    assert disk==n-1==len(parts[st])-1 and offset==ARCHIVES[st][0]-98
    # The central directory is entirely in the last volume. Present its locator
    # as a standalone directory. Per-entry volume and header offset remain intact.
    struct.pack_into('<IQI',b,loc+4,0,offset,1)
    return bytes(b)
def directory(st,tail):
    if st not in parts:return standard_directory(st,tail)
    raw=taildata(st,tail)
    return zipfile.ZipFile(Slice(raw,ARCHIVES[st][0]-len(raw)))
def member(st,root,item):
    if st not in parts:return standard_member(st,root,item)
    ix=item.volume; start=item.header_offset
    data=bytearray()
    while len(data)<item.compress_size+4096 and ix<len(parts[st]):
        file=parts[st][ix]
        end=min(sizes[file],start+item.compress_size+4096-len(data))
        assert end>start
        data.extend(fetch(SOURCE+'/'+file,start,end))
        start=0;ix+=1
    # Use the central entry and a local view of its header and compressed bytes.
    with directory(st,root/('tail'+st)) as reader:
        entry=copy.copy(item)
        entry._end_offset=item.header_offset+len(data)
        reader.fp.close()
        reader.fp=Slice(data,item.header_offset)
        payload=reader.read(entry)
    assert len(payload)==item.file_size
    return item.filename,payload
