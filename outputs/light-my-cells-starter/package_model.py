"""Bundle an inference-only graph and check numerical parity on a real field."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
import tifffile
from learn import load, read
from runtime import CHANNELS, scale, tiled
from compare import raw, predict

def export(args):
    torch.set_num_threads(4)
    net=load(args.checkpoint,'cpu')
    if args.blend:
        class Average(torch.nn.Module):
            def __init__(self,left,right):
                super().__init__()
                self.left,self.right=left,right
            def forward(self,x):
                return (self.left(x)+self.right(x))*.5
        net=Average(net,load(args.blend,'cpu')).eval()
    graph=Path('model.onnx')
    temp=Path('export-temp.onnx')
    dummy=torch.zeros(1,1,640,640)
    axes={0:'batch'}
    if args.adaptive:
        axes.update({2:'height',3:'width'})
    torch.onnx.export(net,(dummy,),str(temp),input_names=['image'],output_names=['prediction'],
                     opset_version=17,dynamo=False,
                     dynamic_axes={'image':axes,'prediction':axes})
    onnx.checker.check_model(str(temp))
    options=ort.SessionOptions()
    options.intra_op_num_threads=4
    session=ort.InferenceSession(str(temp),options,providers=['CPUExecutionProvider'])
    settings=dict(tile=640,halo=128,batch=1,flip=args.flip,powers=args.powers)
    if args.adaptive:
        settings.update(tile=864,adaptive=True)
    row=read(args.root/'fields',['02','21','57'])[0]
    planes=raw(row,args.root)
    image=planes[row['modality']]
    # Odd dimensions exercise partial tiles and reflection padding.
    sample=scale(image[:337,:495])
    reference=predict(net,sample,torch.device('cpu'),args.flip)
    if args.powers:
        from runtime import calibrate
        reference=calibrate(reference,args.powers)
    result=tiled(lambda x:session.run(None,{'image':x})[0],sample,**settings)
    delta=float(np.abs(reference-result).max())
    if not np.isfinite(delta) or delta>1e-4:
        raise ValueError(f'ONNX parity failed, error {delta}')
    temp.replace(graph)
    cfg=dict(channels=CHANNELS,tiling=settings,sha256=hashlib.sha256(graph.read_bytes()).hexdigest(),
             checkpoint=str(args.checkpoint),blend=str(args.blend) if args.blend else None,
             interface='Light My Cells 2 Best Focus',
             directories={c:f'images/{c}-fluorescence-ome-tiff' for c in CHANNELS},
             max_abs_export_error=delta)
    Path('bundle.json').write_text(json.dumps(cfg,indent=2))
    inputs=args.fixture or args.root/'offline-input'
    inputs.mkdir(exist_ok=True)
    tifffile.imwrite(inputs/'field.ome.tiff',image,ome=True,metadata={'axes':'YX'})
    print('max absolute difference',delta,'graph bytes',graph.stat().st_size)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('checkpoint',type=Path)
    p.add_argument('--root',type=Path,default=Path('../../work'))
    p.add_argument('--fixture',type=Path,help='Write the test input here')
    p.add_argument('--adaptive',action='store_true',help='Export a graph for size-adaptive rectangular tiles')
    p.add_argument('--flip',action='store_true')
    p.add_argument('--blend',type=Path)
    p.add_argument('--powers',nargs=4,type=float)
    export(p.parse_args())
