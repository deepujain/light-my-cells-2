"""Create and verify the local release. No browser launch or upload."""
from pathlib import Path
import gzip,json,hashlib,tarfile,shutil
root=Path(__file__).resolve().parent
out=root.parents[1]/'outputs'
src=root/'v5.tar'
dest=out/'Light-My-Cells-2-Best-Focus-v5.tar.gz'
def digest(s):
    with s:return hashlib.file_digest(s,'sha256').hexdigest()
details=json.loads((root/'offline-v5.json').read_text())
cases=details['cases']
assert len(cases)==4 and max(x['docker_wall_s'] for x in cases)<300
assert all(len(c['max_abs_error'])==4 and max(c['max_abs_error'].values())<.0002 for c in cases)
assert digest(src.open('rb'))==details['archive_sha256']
with tarfile.open(src) as t:
    m=json.load(t.extractfile('manifest.json'))[0]
    config=digest(t.extractfile(m['Config']))
    assert config==Path(m['Config']).name
with src.open('rb') as s,gzip.GzipFile(filename=str(dest),mode='wb',mtime=0,compresslevel=4) as f:
    shutil.copyfileobj(s,f)
assert digest(gzip.open(dest))==details['archive_sha256']
meta=dict(container_sha256=config,archive_sha256=digest(dest.open('rb')),bytes=dest.stat().st_size)
(root/'upload.json').write_text(json.dumps(meta,indent=1))
print(meta)
p=out/'V5-Research-Notes.md'
s=p.read_text().split('## Docker checks')[0].rstrip()
s+='\n\n## Docker checks\n\nThe Linux AMD64 archive ran without network access under a read-only filesystem, two CPUs and 6 GiB RAM. All 16 outputs passed the panimg import and pixel-spacing checks. The mean wall time was %.1f seconds. The five-minute limit applies to each case. Larger hidden cases may take longer.\n\n' % details['mean_wall_s']
s+='| Modality | Image size | Wall time |\n|---|---:|---:|\n'
for c in cases:
    s+='| %s | %d × %d | %.1f s |\n' % (c['modality'].upper(),*c['shape'],c['docker_wall_s'])
p.write_text(s)
