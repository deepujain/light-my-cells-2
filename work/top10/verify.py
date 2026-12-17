import hashlib,tarfile,json,sys,shutil
from pathlib import Path
import torch
sys.path.insert(0,'src')
from net import Scope
from scale_net import ScaleNet
torch.set_num_threads(2)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
assert sha('results.tar')==Path('results.sha256').read_text().split()[0]
d=Path('records');d.mkdir(exist_ok=True)
with tarfile.open('results.tar') as t:
    for f in t:
        if f.isdir():continue
        assert f.isfile() and not f.name.startswith('/') and '..' not in Path(f.name).parts
        p=d/f.name
        assert p.resolve().is_relative_to(d.resolve())
        p.parent.mkdir(parents=True,exist_ok=True)
        if not p.exists():
            with p.open('xb') as w:shutil.copyfileobj(t.extractfile(f),w)
lines=(d/'manifest.sha256').read_text().splitlines()
for row in lines:
    h,file=row.split('  ',1)
    assert sha(d/file)==h,file
print('Verified SHA-256 on',len(lines),'files')
assert sha(d/'average.pt')==sha('src/average.pt')
meta={p.stem:read(p) for p in (d/'db').glob('*.json')}
a={};b={};history={};nst=0
for group in ['dev','check','new']:
    rows=read('baseline/'+group+'/summary.json')['rows']
    a[group]={r['study'] for r in rows}
    b[group]={r['digest'] for r in rows}
    assert len(b[group])==len(rows)
for name in ['warm','stage1','stage2','stage3','scale','detail']:
    folder=d/name
    cfg=read(folder/'config.json')
    rows=[json.loads(x) for x in (folder/'history.jsonl').read_text().splitlines()]
    best=min((r for r in rows if 'validation' in r),key=lambda r:r['validation'])
    history[name]=dict(cfg=cfg,history=rows)
    assert rows[-1]['step']==cfg['steps']
    assert set(cfg['train_studies'])=={meta[k]['study'] for k in cfg['train']}
    assert all(meta[k]['study'] in a['dev'] for k in cfg['dev'])
    a.setdefault('train',set()).update(cfg['train_studies'])
    b.setdefault('train',set()).update(meta[k]['digest'] for k in cfg['train'])
    print(name,len(cfg['train']),best['step'],best['validation'],best['baseline'])
    p=Path(name+'.pt')
    if not p.exists():shutil.copyfile(folder/'best.pt',p)
    assert sha(folder/'best.pt')==sha(p)
    for f in folder.glob('*.pt'):
        st=torch.load(f,map_location='cpu',weights_only=True)
        if f.name=='best.pt':assert st['step']==best['step']
        if f.name=='latest.pt':assert st['step']==cfg['steps']
        network=(ScaleNet if name=='scale' else Scope)(st['width'])
        network.load_state_dict(st['state'])
        assert all(torch.isfinite(q).all() for q in st['state'].values())
        nst+=1
for sets in [a,b]:
    print({k:len(v) for k,v in sets.items()})
    for k,s in sets.items():
        for j,v in sets.items():
            if k<j:assert not s.intersection(v),(k,j,s.intersection(v))
print('Verified',nst,'checkpoints and all study and input splits')
Path('history.json').write_text(json.dumps(history,indent=2))
