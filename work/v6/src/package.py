"""Build a separate offline research candidate without changing the V5 release."""
from pathlib import Path
import numpy as np,h5py,hashlib,shutil,json
src=Path('../../v5/release')
dest=Path('../release')
dest.mkdir(exist_ok=True)
for name in ['model.h5','bundle.json','Dockerfile','.dockerignore','validate_outputs.py','offline_suite.py','config.json',*[p.name for p in src.glob('*.onnx')]]:
 shutil.copyfile(src/name,dest/name)
s=(src/'runtime.py').read_text()
s=s.replace('def predict(cfg,image,folder):',Path('refine.py').read_text()+'\ndef predict(cfg,image,folder):')
old='    return calibrate(out,[q[\'power\'] for q in cfg[\'mix\']],out=out)'
assert s.count(old)==1
s=s.replace(old,'    v='+old.split('return ')[1]+'\n    return refine(v,image,cfg["corrections"])')
(dest/'runtime.py').write_text(s)
spec=json.load(open('candidate.json'))
assert any(spec['config'])
cfg=json.load(open(src/'bundle.json'))
cfg.update(corrections=spec['config'],selection_sha256=hashlib.sha256(Path('candidate.json').read_bytes()).hexdigest())
(dest/'bundle.json').write_text(json.dumps(cfg,indent=1))
with h5py.File(dest/'model.h5','r+') as h:
 h.attrs['bundle']=json.dumps(cfg)
 for c,head in zip(cfg['channels'],spec['config']):
    if head:
        h.create_dataset('correction/'+c,data=np.array(head['weights']))
with h5py.File(dest/'model.h5') as h:
 assert json.loads(h.attrs['bundle'])==cfg
for n,h in cfg['graphs'].items():assert hashlib.sha256((dest/(n+'.onnx')).read_bytes()).hexdigest()==h
config=json.load(open(dest/'config.json'))
config['correction_studies']=sorted(set(x['study'] for x in json.load(open('dev.json'))))
(dest/'config.json').write_text(json.dumps(config,indent=1))
p=dest/'offline_suite.py'
p.write_text(p.read_text().replace('one held-out field per modality','smoke-test fields that may be in calibration').replace("check(row['study'] not in training['studies'], 'Field is from a training study')","check(row['study'] not in training['studies'], 'Unexpected backbone training study')"))
print('assembled',cfg['selection_sha256'])
