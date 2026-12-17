"""Reproducible multi-model export with dynamic ONNX validation."""
from pathlib import Path
import json,shutil,hashlib,sys,argparse,importlib.util
import numpy as np,torch,h5py,onnx,onnxruntime as ort
from models import restore
from learn import load
from download import TRAIN
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()

def runtime(template,dest):
    s=(template/'runtime.py').read_text()
    f=Path('fusion.py').read_text()
    old=Path('base_infer.py').read_text()
    s=s.replace('tile, halo, adaptive):','tile, halo, adaptive, step=32):').replace('adaptive=False):','adaptive=False, step=32):').replace('geometry((h,w), tile, halo, adaptive)','geometry((h,w), tile, halo, adaptive, step)').replace('32 * ((n + 32 * count - 1) // (32 * count))','step * ((n + step * count - 1) // (step * count))')
    s=s[:s.index('    graph=args.bundle')] + """    if cfg['channels']!=CHANNELS:raise ValueError('Channel order')
""" +s[s.index('    paths=[args.input'):]
    s=s[:s.index('    opts=ort.SessionOptions()')]+"    pred=predict(cfg,im,args.bundle)\n"+s[s.index('    for channel,arr in zip(CHANNELS,pred)'):]
    s=s.replace('def main():',old[old.index('def filtered_plane'):old.index('def filter_prediction')]+f+"\n\ndef main():")
    (dest/'runtime.py').write_text(s)
    suite=(template/'offline_suite.py').read_text()
    suite=suite.replace("for name in ['model.onnx', 'model.h5', 'runtime.py', 'bundle.json']:","for name in ['model.h5','runtime.py','bundle.json']+[p.name for p in Path('.').glob('*.onnx')]:")
    suite=suite.replace("graph_sha256=digest(Path('model.onnx'))","graphs={p.stem:digest(p) for p in Path('.').glob('*.onnx')}").replace("cfg['sha256']==info['graph_sha256']","cfg['graphs']==info['graphs']")
    suite=suite.replace("ref = tiled(lambda x:session.run(None, {'image':x})[0], image, **cfg['tiling'])","from runtime import predict\n        ref=predict(cfg,image,Path('.'))").replace("session = ort.InferenceSession('model.onnx', opts, providers=['CPUExecutionProvider'])","session=None")
    (dest/'offline_suite.py').write_text(suite)
    (dest/'Dockerfile').write_text((template/'Dockerfile').read_text().replace('model.onnx','*.onnx'))
    (dest/'.dockerignore').write_text((template/'.dockerignore').read_text().replace('model.onnx','*.onnx'))
    shutil.copyfile(template/'validate_outputs.py',dest/'validate_outputs.py')

def build(a):
    torch.set_num_threads(3)
    template=Path('../../top10/release')
    dest=Path('..')/a.output
    dest.mkdir(exist_ok=True)
    spec=json.loads((a.source/('choices-'+a.tag+'.json')).read_text())[a.index]
    cfg=json.loads((template/'bundle.json').read_text())
    cfg={k:cfg[k] for k in ['channels','directories','interface','tiling']}
    cfg['tiling']['powers']=[1.]*4
    cfg.update(checkpoint='model.h5',models=spec['models'],mix=spec['channels'],graphs={},weights={},max_error={})
    runtime(template,dest)
    for q in cfg['mix']:assert abs(sum(q['weights'].values())-1)<1e-7 and min(q['weights'].values())>0
    (dest/'config.json').write_text(json.dumps(dict(studies=TRAIN)))
    with h5py.File(dest/'model.h5','w') as h:
        for name in cfg['models']:
            p=Path('average.pt') if name=='v3' else Path('v4.pt') if name=='v4' else a.source/('attention' if name=='attflat' else name)/'best.pt'
            net=load(p,torch.device('cpu')).eval() if name=='v3' else restore(p)
            cfg['weights'][name]=sha(p)
            g=h.create_group(name)
            for k,v in net.state_dict().items():g.create_dataset(k,data=v.detach().numpy())
            path=dest/(name+'.onnx')
            sizes=[(416,416)] if name=='whole' else [(320,384),(512,416),(672,768)]
            dyn={2:'height',3:'width'}
            with torch.inference_mode():
                torch.onnx.export(net,(torch.zeros(1,1,*sizes[0]),),str(path),input_names=['image'],output_names=['prediction'],dynamic_axes={'image':dyn,'prediction':dyn},opset_version=17,dynamo=False)
                onnx.checker.check_model(str(path))
                opts=ort.SessionOptions();opts.intra_op_num_threads=3
                sess=ort.InferenceSession(str(path),opts,providers=['CPUExecutionProvider'])
                err=[]
                for size in sizes:
                    inp=np.random.default_rng(812).random((1,1,*size),dtype='float32')
                    y=net(torch.from_numpy(inp)).numpy()
                    z=sess.run(None,{'image':inp})[0]
                    err.append(float(np.max(np.abs(z-y))))
                print(name,err,flush=True)
                assert max(err)<.00015
                cfg['graphs'][name]=sha(path);cfg['max_error'][name]=max(err)
        h.attrs['bundle']=json.dumps(cfg)
    with h5py.File(dest/'model.h5') as h:
        assert json.loads(h.attrs['bundle'])==cfg
        for name in cfg['models']:
            assert all(np.isfinite(v[()]).all() for v in h[name].values())
    (dest/'bundle.json').write_text(json.dumps(cfg,indent=2))
    assert set(p.stem for p in dest.glob('*.onnx'))==set(cfg['models'])
    print('Verified',cfg['models'],dest)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('source',type=Path)
    p.add_argument('tag')
    p.add_argument('index',type=int)
    p.add_argument('output')
    build(p.parse_args())
