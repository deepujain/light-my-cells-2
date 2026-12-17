"""Verify the exact output archive contents before loading any local checkpoint."""
import tarfile, hashlib, json
from pathlib import Path
root=Path(__file__).resolve().parent
files=['config.json','best.pt','last.pt','history.json','training.log','packages.txt']
with tarfile.open(root/'results.tar','r:') as z:
    names=['results/'+f for f in files+['SHA256SUMS']]
    assert sorted(z.getnames())==sorted(names)
    assert all(item.isfile() and item.size<8_000_000 for item in z)
    data={f:z.extractfile('results/'+f).read() for f in files+['SHA256SUMS']}
hashes=dict()
for line in data['SHA256SUMS'].decode().splitlines():
    sha,f=line.split()
    hashes[f]=sha
assert sorted(hashes)==sorted(files)
for f in files:assert hashlib.sha256(data[f]).hexdigest()==hashes[f]
assert b'COMPLETE' in data['training.log']
assert json.loads(data['config.json'])['init']==hashlib.sha256((root/'input/average.pt').read_bytes()).hexdigest()
out=root/'results'
out.mkdir(exist_ok=True)
for name,blob in data.items():
    p=out/name
    if p.exists():assert p.read_bytes()==blob
    else:p.write_bytes(blob)
print('Six artifacts verified. Training steps:',json.loads(data['history.json'])[-1]['step'])
