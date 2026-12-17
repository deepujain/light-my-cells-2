from results import *
import zipfile
p=out/'V6-Research-Notes.md'
p.write_text(p.read_text().replace('All five mitochondrial measures deteriorated on that familiar group.','Four mitochondrial measures deteriorated in that group. Euclidean distance improved. Actin SSIM also fell, from 0.6941 to 0.6626, on the single familiar study with actin labels.'))
def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
container=out/'Light-My-Cells-2-Best-Focus-v6.tar.gz'
assert sha(container)==load(base/'upload.json')['archive_sha256']
files=[p,base/'offline-v6.json',base/'upload.json',base/'offline.sh',base/'results.py',base/'figures.py',base/'figstyle.py',base/'pack_local.py',base/'verify.log',base/'summary.log',base/'archive_v6.py']
files.extend(x for x in (base/'release').iterdir() if x.is_file() and x.name!='.DS_Store')
files.extend(x for x in src.iterdir() if x.suffix in ['.py','.sh','.json'])
files.extend((src/'paired').glob('*.json'))
files.extend((src/'raw').glob('*.json'))
for prefix in ['Training','Full-Image-Results','Study-Comparison','Fold-Comparison','Per-Plane']:
 files.extend(out.glob('V6-'+prefix+'*'))
hashes={str(f.relative_to(out.parent)):sha(f) for f in sorted(set(files))}
target=out/'Light-My-Cells-2-V6-Research.zip'
with zipfile.ZipFile(target,'w',zipfile.ZIP_DEFLATED,compresslevel=3) as z:
 for k in hashes:
    assert not any(s in k for s in ['cookies','forum','login','tokens','access.json','.npy','.tiff'])
    z.write(out.parent/k,k)
 z.writestr('SHA256SUMS.txt',''.join(v+'  '+k+'\n' for k,v in hashes.items()))
with zipfile.ZipFile(target) as z:
 for k,d in hashes.items():assert hashlib.sha256(z.read(k)).hexdigest()==d
print(len(hashes),target.stat().st_size)
(out/'V6-SHA256SUMS.txt').write_text(''.join(sha(p)+'  '+p.name+'\n' for p in (target,container)))
