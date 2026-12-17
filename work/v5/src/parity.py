"""Check packaged ONNX tiling, flips, resizing and mixing against PyTorch on a real field."""
import sys,importlib.util
from assess import *
from blend import mix
from models import restore
torch.set_num_threads(4)
source=Path('..')/sys.argv[1];release=Path('..')/sys.argv[2]
spec=importlib.util.spec_from_file_location('testinference',release/'runtime.py')
runtime=importlib.util.module_from_spec(spec)
spec.loader.exec_module(runtime)
cfg=json.loads((release/'bundle.json').read_text())
def net(k):
    return loadnet(k,'cpu') if k in ('v3','v4') else restore(source/('attention' if k=='attflat' else k)/'best.pt')
with torch.inference_mode():
    p=next(Path('../../top10/src/db').glob('s20_*.npy'))
    raw=np.load(p)[0].astype('float32')/4095.
    x=raw[:897,:831].copy()
    y=runtime.predict(cfg,x,release)
    z=mix({k:infer(net(k),torch.tensor(x),k) for k in cfg['models']},{'channels':cfg['mix']}).numpy()
    d=abs(z-y)
    result=dict(test=p.stem,shape=list(y.shape),mean=float(d.mean()),maximum=float(d.max()),quantile_999=float(np.quantile(d,.999)))
    print(result)
    (release/'parity.json').write_text(json.dumps(result,indent=2))
    assert d.mean()<.00005 and np.quantile(d,.999)<.0005 and np.isfinite(y).all()
