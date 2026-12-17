"""Assemble all V5 reproducibility artifacts and an integrity manifest without raw data."""
from pathlib import Path
import hashlib,zipfile
o=Path('../../outputs')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
base=Path('.')
extra=['../top10/release/'+n for n in ['runtime.py','Dockerfile','.dockerignore','offline_suite.py','validate_outputs.py','bundle.json']]
patterns=['pack_local.py','holdout.py','legacy-training.json','verify_result.py','figstyle.py','plots.py','stability.py','overview.py','dic_pairs.py','receipt.py','offline.sh','run_local.sh','*.md','history.json','collect.sh','upload.json','offline-v5.json','src/*.py','src/*.sh','src/*.pt','src/*.zip','src/hf-tree.json','release/*','release/.dockerignore','records/*.py','records/*.sh','records/*.pt','records/*.zip','records/*/last.pt','records/db/*.json','records/*/best.pt','records/*/config.json','records/*/history.jsonl','records/cache/dev/*/summary.json','records/packages.txt','records/*.json','records/*.log','records/frozen.sha256','records/manifest.sha256','records.sha256']
figures=[p for p in o.glob('V5-*') if p.suffix in ('.md','.png','.svg','.pdf','.csv','.json')]
archive=o/'V5-Research.zip'
with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED,compresslevel=3) as z:
    for p in sorted(set(p for mask in patterns for p in base.glob(mask) if p.is_file())):
        z.write(p,'work/v5/'+str(p))
    for name in ('Best-Focus-V4-Official.csv','Best-Focus-V4-By-Image.csv'):
        z.write(o/name,'outputs/'+name)
    for p in figures:z.write(p,'outputs/'+p.name)
    for p in extra:z.write(p,'work/'+p[3:])
with zipfile.ZipFile(archive) as z:
    assert z.testzip() is None
    for row in Path('records/manifest.sha256').read_text().splitlines():
        h,file=row.split('  ',1)
        assert hashlib.sha256(z.read('work/v5/records/'+file)).hexdigest()==h,file
    print(len(z.namelist()),archive.stat().st_size)
(o/'V5-SHA256.txt').write_text(''.join(sha(p)+'  '+p.name+'\n' for p in [archive,o/'Light-My-Cells-2-Best-Focus-v5.tar.gz']))
