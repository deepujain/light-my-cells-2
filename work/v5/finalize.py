"""Verify the final Docker archive and prepare a one-use Grand Challenge browser session."""
import gzip,hashlib,tarfile,json,shutil,sys
from pathlib import Path
root=Path(__file__).resolve().parent
out=root.parents[1]/'outputs'
filename='Light-My-Cells-2-Best-Focus-v5.tar.gz'
plain=root/'v5.tar'
details=json.loads((root/'offline-v5.json').read_text())
assert len(details['cases'])==4 and max(x['docker_wall_s'] for x in details['cases'])<300
assert details['archive_sha256']==hashlib.sha256(plain.read_bytes()).hexdigest()
with tarfile.open(plain) as t:
    m=json.load(t.extractfile('manifest.json'))[0]
    digest=hashlib.sha256(t.extractfile(m['Config']).read()).hexdigest()
    assert digest==Path(m['Config']).name
with plain.open('rb') as source,gzip.GzipFile(filename=str(out/filename),mode='wb',mtime=0,compresslevel=4) as f:
    shutil.copyfileobj(source,f)
assert hashlib.sha256(gzip.open(out/filename).read()).hexdigest()==details['archive_sha256']
h=hashlib.sha256((out/filename).read_bytes()).hexdigest()
md=dict(container_sha256=digest,archive_sha256=h,bytes=(out/filename).stat().st_size)
print(md)
(root/'upload.json').write_text(json.dumps(md,indent=1))
s=(root.parent/'post4.cjs').read_text().replace('post4-','post5-').replace('seq=400','seq=500').replace('Focus-v4','Focus-v5').replace('a034bae5ea92a139cee2dc3d2e7afa2cfb9dd60b7787db9aa820e050ceb575ba',h)
s=s.replace('if(submitted)throw',"""const sel=page.locator('#id_algorithm option:checked');
     const label=await sel.innerText();
     if(!label.includes('Best Focus V5')||!label.includes('Deepak Jain')||!value||!label.includes(value))throw Error('Unexpected image selection');
     if(submitted || fs.existsSync(file('posted')))throw""").replace('submitted=true;',"""fs.writeFileSync(file('posted'),JSON.stringify({id:value,at:new Date().toISOString()}),{flag:'wx',mode:0o600});
     submitted=true;""")
assert not (root.parent/'post5-posted.json').exists()
(root.parent/'post5.cjs').write_text(s)
