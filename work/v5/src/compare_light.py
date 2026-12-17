"""Verify native vs deployment resizing on a large uneven image and at the detection threshold."""
import importlib.util,json
from pathlib import Path
import numpy as np
import torch
from lighting import adjust
torch.set_num_threads(3)
spec=importlib.util.spec_from_file_location('runtime',Path('../release/runtime.py'))
rt=importlib.util.module_from_spec(spec)
spec.loader.exec_module(rt)
results=[]
for shape in [(2044,2048),(933,803),(1024,1344)]:
    x=np.random.default_rng(391).uniform(0,.4,size=shape).astype('float32')
    x+=np.linspace(0,.6,shape[1],dtype='float32')
    a=adjust(torch.tensor(x),1.).numpy()
    z=x-rt.resize(rt.resize(x,16,16,True),*shape)
    lo,hi=np.percentile(z,[.5,99.9])
    b=((z-lo)/(hi-lo)).clip(0,1)
    error=np.max(abs(a-b))
    print(shape,error)
    assert error<.0001
    results.append(dict(shape=shape,maximum=float(error)))
    flat=torch.full(shape,.50)
    assert adjust(flat,1.) is flat
Path('../release/light-parity.json').write_text(json.dumps(results,indent=2))
