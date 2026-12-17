from pathlib import Path
import hashlib
import zipfile
import re
root=Path.cwd()
archive=root.parent/'Light-My-Cells-Training.zip'
allowed={'.py','.md','.txt','.sh','.csv','.json','.jsonl','.png','.tif','.pt','.onnx'}
files=[p for p in sorted(root.rglob('*')) if p.is_file() and not p.is_symlink() and
       not any(a in ('__pycache__','.git','.venv') for a in p.parts)
       and (p.suffix in allowed or p.name in ('Dockerfile','.dockerignore'))]
files.append(root.parent/'Light-My-Cells-2-Poster.pdf')
for p in files:
 if p.suffix in {'.py','.sh','.txt','.json','.jsonl','.md'}:
  assert '/Users/' not in p.read_text(),p
 if p.suffix=='.md':
  for link in re.findall(r'\]\(([^)]+)\)',p.read_text()):
   if not link.startswith('http'):
    assert (p.parent/link).resolve() in files,(p,link)
digest={}
with zipfile.ZipFile(archive.with_suffix('.tmp'),'w',compression=zipfile.ZIP_DEFLATED,compresslevel=5) as z:
 for path in files:
  name=path.relative_to(root.parent).as_posix()
  data=path.read_bytes()
  digest[name]=hashlib.sha256(data).hexdigest()
  z.writestr(name,data)
 z.writestr('SHA256SUMS.txt',''.join(value+'  '+name+'\n' for name,value in digest.items()))
with zipfile.ZipFile(archive.with_suffix('.tmp')) as z:
 assert z.testzip() is None
 for name,value in digest.items():
  assert hashlib.sha256(z.read(name)).hexdigest()==value
archive.with_suffix('.tmp').replace(archive)
print('Verified files',len(files),'archive size',archive.stat().st_size)
