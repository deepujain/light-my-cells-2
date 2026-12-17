"""Local release checks for downloaded V5 records."""
from pathlib import Path
import sys,hashlib,json,math,statistics
import torch
sys.path.insert(0,'src')
from models import restore
root=Path(sys.argv[1] if len(sys.argv)>1 else 'records')
read=lambda p:json.loads(Path(p).read_text())
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
torch.set_num_threads(3)
lines=(root/'manifest.sha256').read_text().splitlines()
for r in lines:
    h,path=r.split('  ',1)
    assert sha(root/path)==h,path
for name in ['average.pt','v4.pt']:assert sha(root/name)==sha(Path('src')/name)
meta={p.stem:read(p) for p in (root/'db').glob('*.json')}
sources={}
history={}
studies={}
stages=['focus','whole','attention','quantized','structure','fiber']
for n in stages:
    d=root/n
    cfg=read(d/'config.json')
    steps=[json.loads(line) for line in (d/'history.jsonl').read_text().splitlines()]
    assert steps[-1]['step']==cfg['steps']
    assert all(math.isfinite(r['train']) for r in steps)
    best=min((r for r in steps if 'validation' in r),key=lambda r:r['validation'])
    history[n]=dict(cfg=cfg,history=steps)
    print(n,len(cfg['train']),cfg['planes'],cfg['steps'],best['step'],round(best['validation'],5))
    for stamp,i in [('best.pt',best['step']),('last.pt',cfg['steps'])]:
        f=d/stamp
        net=restore(f)
        assert torch.load(f,map_location='cpu',weights_only=True)['step']==i
        assert all(torch.isfinite(v).all() for v in net.state_dict().values())
        with torch.inference_mode():
            a=net(torch.rand(1,1,128,160)); assert a.shape==(1,4,128,160) and torch.isfinite(a).all()
    for k in cfg['train']:
        sources.setdefault('train',set()).update(meta[k]['input_hashes'])
        studies.setdefault('train',set()).add(meta[k]['study'])
frozen=read(root/'choices-frozen.json')
assert sha(root/'choices-frozen.json')==(root/'frozen.sha256').read_text().split()[0]
for group in ['dev','check','fresh']:
    d=read(root/f'paired-frozen-{group}.json')
    assert d['choices']==frozen
    rr=d['rows']
    assert set(rr)=={'v3','v4','combo0'}
    for v in rr:
        assert [r['digest'] for r in rr[v]]==[r['digest'] for r in rr['v4']]
        for x in rr[v]:
            assert all(math.isfinite(y) for y in list(x['scores'].values())+list(x['direct'].values()))
            assert x['digest'] in meta[x['field']]['input_hashes']
            sources.setdefault(group,set()).add(x['digest'])
            studies.setdefault(group,set()).add(x['study'])
    assert len(sources[group])==len(rr['v4'])
    print(group,len(studies[group]),len({r['field'] for r in rr['v4']}),len(sources[group]))
for sets in [sources,studies]:
    for i,s in sets.items():
        for j,t in sets.items():
            if i<j:assert not s&t,(i,j,s&t)
print('Verified files',len(lines),'nonoverlapping studies',sum(map(len,studies.values())))
Path('history.json').write_text(json.dumps(history,indent=1))

from holdout import paired,exclude
for group in ['dev','check','fresh']:
    rr=paired(group)['v4']
    assert not {r['study'] for r in rr}&(exclude|studies['train'])
    print('After checking V3',group,len({r['study'] for r in rr}),len({r['field'] for r in rr}),len(rr))
