"""Check no-network container output against native host inference."""
import hashlib
import json
from pathlib import Path
import numpy as np
import tifffile
import onnxruntime as ort
from runtime import CHANNELS,scale,tiled

def main():
    root=Path('../../work')
    cfg=json.loads(Path('bundle.json').read_text())
    image=scale(tifffile.imread(root/'offline-input/field.ome.tiff'))
    opts=ort.SessionOptions()
    opts.intra_op_num_threads=4
    sess=ort.InferenceSession('model.onnx',opts,providers=['CPUExecutionProvider'])
    ref=tiled(lambda a:sess.run(None,{'image':a})[0],image,**cfg['tiling'])
    outputs=root/'offline-output'
    if len(list(outputs.rglob('*.tiff')))!=4:
        raise ValueError('Expected four output images')
    report={}
    for i,c in enumerate(CHANNELS):
        path=outputs/cfg['directories'][c]/'prediction.ome.tiff'
        with tifffile.TiffFile(path) as tf:
            a=tf.asarray()
            if not tf.is_ome or a.shape!=image.shape or a.dtype!=np.uint16 or np.ptp(a)==0:
                raise ValueError(f'Unexpected output {path}')
        err=float(np.max(np.abs(a.astype(np.float32)/65535.-ref[i])))
        if err>.0002:
            raise ValueError(f'Container error for {c} was {err}')
        report[c]=dict(shape=list(a.shape),dtype=str(a.dtype),max_abs_error=err,
                       sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    print(json.dumps(report,indent=2))
    Path('runs/container-check.json').write_text(json.dumps(report,indent=2))

if __name__=='__main__':
    main()
