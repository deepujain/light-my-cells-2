"""Self-contained CPU runner for one 2D input. File names are locally configurable."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import tifffile

CHANNELS = ['nucleus','mitochondria','tubulin','actin']


def scale(raw):
    a = np.asarray(raw, dtype=np.float32)
    if a.ndim!=2 or min(a.shape)<2 or not np.isfinite(a).all():
        raise ValueError(f'Expected a finite grayscale plane, got {a.shape}')
    lo,hi = np.percentile(a, [0.5,99.9])
    if hi<=lo:
        lo,hi = a.min(),a.max()
    return np.clip((a-lo)/max(float(hi-lo),1e-6),0,1).astype(np.float32)


def tiled(forward, image, tile=640, halo=128, batch=1, flip=False, powers=None):
    # Crop unreliable borders. Align all tile origins with the pooling stride.
    step = tile-2*halo
    if step<4 or halo<0 or step%4 or tile%4 or batch<1:
        raise ValueError('Invalid tiling geometry')
    h,w = image.shape
    ph,pw = (-h)%step,(-w)%step
    canvas = np.pad(image,((halo,halo+ph),(halo,halo+pw)),mode='reflect')
    result = np.empty((4,h+ph,w+pw),np.float32)
    starts = [(y,x) for y in range(0,h,step) for x in range(0,w,step)]
    for off in range(0,len(starts),batch):
        coords=starts[off:off+batch]
        inp=np.stack([canvas[y:y+tile,x:x+tile] for y,x in coords])[:,None]
        pred=forward(inp)
        if flip:
            pred=(pred+forward(inp[:,:,:,::-1].copy())[:,:,:,::-1])*.5
        if pred.shape!=(len(coords),4,tile,tile) or not np.isfinite(pred).all():
            raise ValueError('Invalid model output')
        for (y,x),patch in zip(coords,pred):
            result[:,y:y+step,x:x+step]=patch[:,halo:halo+step,halo:halo+step]
    pred=np.clip(result[:,:h,:w],0,1)
    return calibrate(pred,powers) if powers else pred


def calibrate(pred,powers):
    if len(powers)!=4 or min(powers)<=0:
        raise ValueError('Expected four positive intensity exponents')
    return pred**np.asarray(powers,dtype=np.float32)[:,None,None]


def main():
    import onnxruntime as ort
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,default=Path('/input'))
    p.add_argument('--output',type=Path,default=Path('/output'))
    p.add_argument('--bundle',type=Path,default=Path(__file__).resolve().parent)
    args=p.parse_args()
    cfg=json.loads((args.bundle/'bundle.json').read_text())
    graph=args.bundle/'model.onnx'
    if hashlib.sha256(graph.read_bytes()).hexdigest()!=cfg['sha256'] or cfg['channels']!=CHANNELS:
        raise ValueError('Model integrity check failed')
    paths=[args.input] if args.input.is_file() else [i for i in args.input.rglob('*') if i.suffix.lower() in ('.tiff','.tif')]
    if len(paths)!=1:
        raise ValueError(f'Expected exactly one TIFF input. Found {len(paths)}')
    start=time.perf_counter()
    im=scale(tifffile.imread(paths[0]).squeeze())
    opts=ort.SessionOptions()
    opts.intra_op_num_threads=4
    opts.inter_op_num_threads=1
    sess=ort.InferenceSession(str(graph),sess_options=opts,providers=['CPUExecutionProvider'])
    pred=tiled(lambda x:sess.run(None,{'image':x})[0],im,**cfg['tiling'])
    for channel,arr in zip(CHANNELS,pred):
        dest=args.output/cfg['directories'][channel]
        dest.mkdir(parents=True,exist_ok=True)
        out=dest/'prediction.ome.tiff'
        tmp=dest/'prediction.part'
        tifffile.imwrite(tmp,np.rint(65535*arr).astype('uint16'),ome=True,
                         photometric='minisblack',metadata={'axes':'YX','Channel':{'Name':[channel]}})
        tmp.replace(out)
    print(json.dumps({'shape':list(pred.shape),'seconds':round(time.perf_counter()-start,3),
                      'interface':cfg['interface']}))


if __name__=='__main__':
    main()
