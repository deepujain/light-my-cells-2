"""Run from the project root. Reuse the archived V3-equivalent first two channel scores."""
from pathlib import Path
import sys,os,json,hashlib
trial=Path(__file__).resolve().parent
project=trial.parents[1]/'outputs/light-my-cells-starter'
sys.path.insert(0,str(project))
os.chdir(project)
import torch,numpy as np
from learn import load,read,device
from runtime import scale,tiled,CHANNELS
from compare import raw
from focus_compare import score_case,summarize
from calibration_cache import fields,ROOT,CHECK,DEV
from score import aggregate
from focus_refine import BASE,digest
torch.set_num_threads(4)
out=trial/'results'
cfg=json.loads((out/'config.json').read_text())
assert cfg['init']==digest(BASE)
hist=json.loads((out/'history.json').read_text())
assert hist[-1]['step']==cfg['steps']
dev=device('auto')
base=load(BASE,'cpu')
for name in ['best','last']:
    m=load(out/(name+'.pt'),'cpu')
    for k,v in base.state_dict().items():
        z=m.state_dict()[k]
        assert torch.isfinite(z).all()
        assert torch.equal(v[2:],z[2:]) if k.startswith('head.') else torch.equal(v,z)
    assert torch.isfinite(m(torch.zeros((1,1,256,256)))).all()
print('Both checkpoints verified. Only the first two output heads could change.',flush=True)
step=min(hist,key=lambda x:x['validation_loss'])['step']
path=out/('best.pt' if step else 'last.pt')
model=load(path,dev)
print('Evaluating',path.name,'best step',step,dev,flush=True)
training=json.loads((BASE.parent/'config.json').read_text())
assert set(training['studies']).isdisjoint(CHECK+DEV) and not set(DEV)&set(CHECK)
report={'tested':path.name,'hash':digest(path),'best_step':step}
for tag,group,ref in [('development',read(ROOT/'v3-train',DEV),'focus-selection'),('heldout',fields(CHECK),'focus-unseen')]:
    ref=json.loads((Path('runs/calibration')/(ref+'.json')).read_text())
    assert digest(BASE)==ref['hashes']['v2']
    refs={r['id']:r for r in ref['cases']['v2']}
    assert set(refs)=={r['id'] for r in group}
    cases=[]
    with torch.inference_mode():
        for row in group:
            planes=raw(row,ROOT)
            if not set(CHANNELS[:2])&set(planes):continue
            im=scale(planes[row['modality']])
            assert hashlib.sha256(im.tobytes()).hexdigest()==row['input_digest']
            assert row['input_digest'] not in training['train_digests']
            pred=tiled(lambda x:model(torch.from_numpy(x).to(dev)).cpu().numpy(),im,**ref['settings'])
            values=score_case(planes,pred,CHANNELS[:2])
            assert all(np.isfinite(list(values.values())))
            cases.append(dict(id=row['id'],study=row['study'],metrics=values))
            print(tag,len(cases),row['id'],flush=True)
    result=aggregate(cases)
    old={k:ref['scores']['v2'][k] for k in result}
    assert len(old)==10
    delta=summarize(old,result)
    report[tag]=dict(delta=delta,cases=cases)
    print(delta,flush=True)
    (out/'full-fields.json').write_text(json.dumps(report,indent=2))
