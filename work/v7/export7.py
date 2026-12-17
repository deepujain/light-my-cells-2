"""Export the selected weights and check tile parity against PyTorch."""
from pathlib import Path
import hashlib,shutil,json
import numpy as np, torch, onnxruntime as ort,onnx
from model7 import model
import runtime
spec=json.load(open('frozen.json'))
path=spec['branch']+'-last.pt'
assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==spec['sha256']
torch.set_num_threads(3)
class Output(torch.nn.Module):
 def __init__(self):
    super().__init__()
    self.net=model(path,True)
 def forward(self,x):return self.net(x)[0]
net=Output().eval()
dest=Path('release');dest.mkdir(exist_ok=True)
src=Path('../v6/release')
file=dest/'specialist.onnx'
torch.onnx.export(net,(torch.zeros(1,1,320,320),),str(file),opset_version=17,dynamo=False,input_names=['image'],output_names=['prediction'],dynamic_axes={k:{2:'height',3:'width'} for k in ['image','prediction']})
onnx.checker.check_model(str(file))
opts=ort.SessionOptions();opts.intra_op_num_threads=3
sess=ort.InferenceSession(str(file),opts,providers=['CPUExecutionProvider'])
errors={}
with torch.no_grad():
 for i,shape in enumerate([(320,320),(384,512),(544,640)]):
    a=np.random.default_rng(i).uniform(.1,.9,size=(1,1,*shape)).astype('float32')
    ref=net(torch.from_numpy(a)).numpy()
    got=sess.run(None,{'image':a})[0]
    errors[str(shape)]=float(np.max(np.abs(ref-got)))
assert max(errors.values())<.0001
print('max errors',errors,flush=True)
source=(src/'runtime.py').read_text()
assert source.count('return refine(v,image,cfg["corrections"])')==1
source=source.replace('return refine(v,image,cfg["corrections"])','''base=refine(v,image,cfg["corrections"])
    specialist=Path(folder)/'specialist.onnx'
    if hashlib.sha256(specialist.read_bytes()).hexdigest()!=cfg['specialist_sha256']:
        raise ValueError('Invalid specialist model')
    net7=ort.InferenceSession(str(specialist),opts,providers=['CPUExecutionProvider'])
    def specialist_forward(a):
        return net7.run(None,{'image':np.ascontiguousarray(a)})[0]
    plane=image
    if max(image.mean(0).std(),image.mean(1).std())>=.075:
        plane=scale(image-resize(resize(image,16,16,True),*image.shape))
    pred7=tiled(specialist_forward,plane,tile=928,halo=128,adaptive=True,flip=True)
    for j,(weight,power) in enumerate(cfg['settings']):
        if weight:
            base[j]=(1-weight)*base[j]+weight*np.power(pred7[j],np.float32(power))
    return base''')
compile(source,'runtime.py','exec')
(dest/'runtime.py').write_text(source)
cfg=json.load(open(src/'bundle.json'))
cfg['specialist_sha256']=hashlib.sha256(file.read_bytes()).hexdigest()
cfg['settings']=spec['settings']
cfg.pop('checkpoint',None)
for name,digest in cfg['graphs'].items():
 p=src/(name+'.onnx')
 assert hashlib.sha256(p.read_bytes()).hexdigest()==digest
 shutil.copyfile(p,dest/p.name)
(dest/'bundle.json').write_text(json.dumps(cfg,indent=1))
(dest/'Dockerfile').write_text((src/'Dockerfile').read_text().replace(' model.h5',''))
Path('parity.json').write_text(json.dumps(errors,indent=1))
