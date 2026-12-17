"""Assemble a self-contained research archive with a verified standalone CPU release."""
from pathlib import Path
import json,hashlib,zipfile,gzip,csv
here=Path(__file__).resolve().parent
out=here.parents[1]/'outputs'
def sha(file):
 with file.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
report=(here/'notes.md').read_text()
replication="""
## Replication on other fields

After freezing V7, we selected the next available defocused field by numeric ID in each of seven previously held-out studies. We skipped Study 75 because the available alternatives repeated its original in-focus images. These seven fields were separate from the first comparison and belonged to the same studies. This check measures variation between fields within a study. It cannot establish performance at new sites.

| Structure | Labeled fields | V6 PCC | V7 PCC | V6 SSIM | V7 SSIM |
|---|---:|---:|---:|---:|---:|
| Actin | 4 | 0.6666 | 0.7050 | 0.5571 | 0.5485 |
| Tubulin | 5 | 0.7498 | 0.7815 | 0.4427 | 0.4444 |

Three of four actin fields and three of five tubulin fields gained correlation. In Study 82 alone, tubulin improved from 0.7222 to 0.8558. The average increase across the other four tubulin fields was about 0.0063. The pattern is promising but uneven. Actin SSIM declined in three of four fields. V7-Replication.csv contains the individual measurements.

## Where to push next

The priority is a dedicated mitochondrial model trained with wider field context and more independent studies. The crop-level mitochondrial gain failed the full-image selection test, leaving all five mitochondrial scores at V6. For actin, test whether supervising local contrast and fine structures recovers SSIM while preserving the gain on defocused images. Keep the V7 tubulin prediction as a reference. Evaluate on newly reserved studies before using an official attempt.
"""
details=json.loads((here/'offline-v7.json').read_text())
cases=details['cases']
assert len(cases)==4 and max(c['docker_wall_s'] for c in cases)<300
assert all(len(c['max_abs_error'])==4 and max(c['max_abs_error'].values())<.0002 for c in cases)
docker=out/'Light-My-Cells-2-Best-Focus-v7.tar.gz'
assert sha(docker)==json.loads((here/'upload.json').read_text())['archive_sha256']
with gzip.open(docker,'rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==details['archive_sha256']
test="""
## Release checks

The Linux AMD64 image ran with two CPUs, 6 GiB memory, a read-only filesystem and networking disabled. All 16 outputs passed import and physical pixel-size checks. The four cases are compatibility tests. Larger unseen images and other hardware may take longer.

| Input | Height × width | Wall time |
|---|---:|---:|
"""
for c in cases:test+=f"| {c['modality'].upper()} | {c['shape'][0]} × {c['shape'][1]} | {c['docker_wall_s']:.1f} s |\n"
test+="\nAn additional local check used a 2048 × 2048 field with test spacing metadata. All four exported images agreed with the research implementation within 0.000008 on the unit intensity scale.\n"
report=report.replace('## Reproduction',replication+test+'\n## Reproduction')
(out/'V7-Research-Notes.md').write_text(report)
files=[p for p in here.iterdir() if p.is_file() and p.suffix in ['.py','.json','.sh']]
files+=[here/'notes.md',here/'paired-last.pt',here/'direct-last.pt']
for folder in ['release','metrics','replicate']:
 files.extend(p for p in (here/folder).iterdir() if p.is_file() and p.name!='.DS_Store')
files+=[p for p in out.glob('V7-*') if p.suffix in ['.md','.csv','.png','.pdf','.svg']]
files.append(here.parent/'v5/records/attention/best.pt')
zpath=out/'Light-My-Cells-2-V7-Research.zip'
manifest={str(f.relative_to(out.parent)):sha(f) for f in files}
with zipfile.ZipFile(zpath,'w',zipfile.ZIP_DEFLATED,compresslevel=3) as z:
 for k in sorted(manifest):
    assert not any(x in k for x in ['cookies','token','.npy','.npz','.tiff','auth.json'])
    z.write(out.parent/k,k)
 z.writestr('SHA256SUMS.txt',''.join(v+'  '+k+'\n' for k,v in manifest.items()))
with zipfile.ZipFile(zpath) as z:
 for k,d in manifest.items():assert hashlib.sha256(z.read(k)).hexdigest()==d
(out/'V7-SHA256SUMS.txt').write_text(''.join(sha(p)+'  '+p.name+'\n' for p in [docker,zpath]))
print('Verified',len(manifest),'files and the Docker archive')
