"""Verify saved public ZIP members and pair raw planes using official focus tables."""
from acquire import *
import zlib
from runtime import scale
def unpack(path):
 b=path.read_bytes()
 assert b[:4]==b'PK\x03\x04'
 n=30+sum(struct.unpack_from('<HH',b,26))
 method=struct.unpack_from('<H',b,8)[0]
 crc,size,plain=struct.unpack_from('<III',b,14)
 assert method in [0,8]
 a=zlib.decompress(b[n:],-15) if method==8 else b[n:n+size]
 digest=hashlib.sha256(a).hexdigest()
 assert (crc and zlib.crc32(a)==crc) or digest in trusted,(path,crc)
 return tifffile.imread(io.BytesIO(a)).squeeze(),digest
trusted={v[1] for j in Path('../../v5/records/db').glob('s*.json') for v in json.load(open(j))['files'].values()}
if __name__=='__main__':
 for path in sorted(Path('../../members').iterdir()):
    st=path.name
    if st=='03':continue
    focus=table(Path('.'),st)
    for f,r in sorted(focus.items(),key=lambda t:int(t[0])):
        matches={m[2].lower():p for p in path.glob('image_'+f+'_*') if (m:=PATTERN.fullmatch(p.name)) and r.get(m[2].lower())==int(m[3])}
        if not matches.keys()&set(INPUTS) or not matches.keys()&set(CHANNELS):continue
        dest=root/f'{st}-{f}.json'
        if dest.exists():continue
        try:
            info={};shape=None
            for c,p in matches.items():
                a,d=unpack(p)
                if shape is None:shape=a.shape
                assert a.ndim==2 and shape==a.shape and a.max()>a.min()
                np.save(root/f'{st}-{f}-{c}.npy',a,allow_pickle=False)
                info[c]=[p.name,d,hashlib.sha256(a.tobytes()).hexdigest()]
            assert len(set(x[2] for x in info.values()))==len(info)
            dest.write_text(json.dumps(info))
            print('verified',st,f,shape)
        except Exception as e:print('skip',st,f,repr(e))
