"""Export selected weights with a dynamic image shape. Keep the original V3 files intact."""
from pathlib import Path
import argparse,hashlib,json,shutil
import numpy as np,torch,onnx,onnxruntime as ort,h5py
from net import Scope
from scale_net import ScaleNet
from runtime import CHANNELS
from download import TRAIN
def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
def build(a):
    root=Path('../..').resolve()
    target=Path('..')/a.name
    target.mkdir(exist_ok=True)
    project=root.parent/'outputs/light-my-cells-starter'
    for k in ['Dockerfile','.dockerignore','validate_outputs.py','offline_suite.py','runtime.py']:
        shutil.copyfile(project/k,target/k)
    text=(target/'runtime.py').read_text().replace('limit < 16','limit < 32').replace('halo % 16','halo % 32').replace('tile % 16','tile % 32').replace('16 * ((n + 16 * count - 1) // (16 * count))','32 * ((n + 32 * count - 1) // (32 * count))').replace('origins 16 pixels','origins 32 pixels')
    if a.flip=='vertical':
        text=text.replace('inp[:,:,:,::-1]','inp[:,:,::-1,:]').replace(')[:,:,:,::-1]',')[:,:,::-1,:]')
    (target/'runtime.py').write_text(text)
    suite=(target/'offline_suite.py').read_text().replace("'--memory=2g'","'--memory=6g'").replace('memory_limit_gib=2','memory_limit_gib=6').replace('timeout=600','timeout=550')
    (target/'offline_suite.py').write_text(suite)
    src=Path('..')/(a.model+'.pt')
    ck=torch.load(src,map_location='cpu',weights_only=True)
    m=(ScaleNet if a.model=='scale' else Scope)(ck['width'])
    m.load_state_dict(ck['state'])
    m.eval()
    torch.set_num_threads(4)
    graph=target/'model.onnx'
    axes={2:'height',3:'width'}
    with torch.inference_mode():
        torch.onnx.export(m,(torch.zeros(1,1,384,384),),str(graph),input_names=['image'],output_names=['prediction'],opset_version=17,dynamo=False,dynamic_axes={'image':axes,'prediction':axes})
        onnx.checker.check_model(str(graph))
        opts=ort.SessionOptions()
        opts.intra_op_num_threads=4
        sess=ort.InferenceSession(str(graph),sess_options=opts,providers=['CPUExecutionProvider'])
        err=[]
        rng=np.random.default_rng(2032)
        for shape in [(352,416),(512,512),(1024,768)]:
            dummy=rng.random((1,1,*shape),dtype='float32')
            actual=sess.run(None,{'image':dummy})[0]
            expected=m(torch.from_numpy(dummy)).numpy()
            err.append(float(np.max(abs(actual-expected))))
        assert max(err)<.0001
    cfg=json.loads((project/'bundle.json').read_text())
    cfg.update(sha256=sha(graph),architecture=type(m).__name__,weights_sha256=sha(src),checkpoint='weights.pt',step=ck['step'],tiling=dict(tile=a.tile,halo=128,batch=1,adaptive=True,flip=a.flip!='none',powers=a.powers),max_abs_export_error=max(err))
    (target/'config.json').write_text(json.dumps(dict(studies=TRAIN)))
    (target/'bundle.json').write_text(json.dumps(cfg,indent=2))
    with h5py.File(target/'model.h5','w') as f:
        f.attrs['bundle']=json.dumps(cfg)
        f.attrs['width']=ck['width']
        state=f.create_group('state')
        for k,t in m.state_dict().items():state.create_dataset(k,data=t.detach().numpy())
    with h5py.File(target/'model.h5','r') as f:
        for k,t in m.state_dict().items():assert np.array_equal(t.numpy(),f['state'][k][()])
    shutil.copyfile(src,target/'weights.pt')
    print('Verified HDF5 weights and ONNX export',cfg['architecture'],ck['step'],err,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--name',required=True)
    p.add_argument('--model',required=True)
    p.add_argument('--powers',nargs=4,type=float,default=[1.,1.,1.,1.])
    p.add_argument('--tile',type=int,default=1024)
    p.add_argument('--flip',choices=['horizontal','vertical','none'],default='horizontal')
    build(p.parse_args())
