"""Compare the original and adaptive ONNX graphs across native sizes and tile boundaries."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import time
import zipfile

import numpy as np
import onnxruntime as ort
import tifffile
from runtime import scale, tiled, geometry, CHANNELS


def read_graph(folder):
    cfg=json.loads((folder/'bundle.json').read_text())
    graph=folder/'model.onnx'
    if hashlib.sha256(graph.read_bytes()).hexdigest()!=cfg['sha256']:
        raise ValueError('Incorrect graph')
    opts=ort.SessionOptions()
    opts.intra_op_num_threads=4
    opts.inter_op_num_threads=1
    return cfg,ort.InferenceSession(str(graph),opts,providers=['CPUExecutionProvider'])


def compute(pair, image):
    cfg,session=pair
    settings=cfg['tiling']
    dy,dx=geometry(image.shape,settings['tile'],settings['halo'],settings.get('adaptive',False))
    pixels=[]
    def forward(batch):
        pixels.append(batch.size)
        return session.run(None,{'image':batch})[0]
    start=time.monotonic()
    values=tiled(forward,image,**settings)
    return values,dict(core=[dy,dx],pixels=sum(pixels),tiles=len(pixels),seconds=round(time.monotonic()-start,4))


def cases(root):
    seen=set()
    # First field of each distinct geometry. No targets are read.
    for manifest in sorted((root/'fields').glob('study*.json')):
        row=json.loads(manifest.read_text())['rows'][0]
        shape=tuple(row['shape'])
        if shape in seen:
            continue
        seen.add(shape)
        with zipfile.ZipFile(root/f"subset-{row['study']}.zip") as archive:
            raw=archive.read(row['files'][row['modality']])
        image=scale(tifffile.imread(io.BytesIO(raw)).squeeze())
        if hashlib.sha256(image.tobytes()).hexdigest()!=row['input_digest']:
            raise ValueError('Input changed')
        yield row['id'],image
    rng=np.random.default_rng(2027)
    for h,w in [(2,3),(383,385),(607,609),(1217,865)]:
        yield f'random-{h}-{w}',rng.random((h,w),dtype=np.float32)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--original',type=Path,default=Path('runs/fixed-tiles'))
    p.add_argument('--root',type=Path,default=Path('../../work'))
    p.add_argument('--out',type=Path,default=Path('runs/tile-parity-v2.json'))
    args=p.parse_args()
    old=read_graph(args.original)
    new=read_graph(Path('.'))
    for k in ['checkpoint','channels','blend','directories']:
        if old[0][k]!=new[0][k]:
            raise ValueError('Unexpected change in '+k)
    reference=old[0]['tiling']
    reference['flip']=new[0]['tiling']['flip']
    if new[0]['tiling']!={**reference,'tile':864,'adaptive':True}:
        raise ValueError('Expected unchanged margins, flips, batching and powers')
    record=dict(original=old[0]['sha256'],adaptive=new[0]['sha256'],settings=new[0]['tiling'],cases=[])
    for n,(field,image) in enumerate(cases(args.root)):
        if n%2:
            b,adaptive=compute(new,image)
            a,fixed=compute(old,image)
        else:
            a,fixed=compute(old,image)
            b,adaptive=compute(new,image)
        if a.shape!=b.shape or a.shape!=(4,*image.shape):
            raise ValueError('Prediction shape mismatch')
        error={}
        for c,x,y in zip(CHANNELS,a,b):
            delta=np.abs(x-y)
            quant=np.abs(np.rint(x*65535)-np.rint(y*65535))
            error[c]=dict(max_abs=float(delta.max()),mean_abs=float(delta.mean()),
                          max_uint16=int(quant.max()),changed_pixels=int(np.count_nonzero(quant)))
            if not np.isfinite(delta).all() or delta.max()>1e-5 or quant.max()>1:
                raise ValueError(f'{field} {c} mismatch {error[c]}')
        print(field,fixed['tiles'],adaptive['tiles'],max(e['max_abs'] for e in error.values()),flush=True)
        record['cases'].append(dict(field=field,shape=list(image.shape),fixed=fixed,adaptive=adaptive,errors=error))
        del a,b
    args.out.write_text(json.dumps(record,indent=2,allow_nan=False))


if __name__=='__main__':
    main()
