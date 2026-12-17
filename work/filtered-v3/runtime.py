"""Self-contained CPU runner for one 2D input. File names are locally configurable."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import tifffile

CHANNELS = ['nucleus','mitochondria','tubulin','actin']

def filtered_plane(x):
    """Three separable binomial filters with reflection at the outer image boundary."""
    for _ in range(3):
        b=np.pad(x,((0,0),(1,1)),mode='reflect')
        b=(b[:,:-2]+2*b[:,1:-1]+b[:,2:])*.25
        b=np.pad(b,((1,1),(0,0)),mode='reflect')
        x=(b[:-2]+2*b[1:-1]+b[2:])*.25
    return x

def filter_prediction(pred):
    for i,c in enumerate(CHANNELS):
        if c in ('actin','tubulin'):
            pred[i]=filtered_plane(pred[i])
    return pred



def scale(raw):
    a = np.asarray(raw, dtype=np.float32)
    if a.ndim!=2 or min(a.shape)<2 or not np.isfinite(a).all():
        raise ValueError(f'Expected a finite grayscale plane, got {a.shape}')
    lo,hi = np.percentile(a, [0.5,99.9])
    if hi<=lo:
        lo,hi = a.min(),a.max()
    return np.clip((a-lo)/max(float(hi-lo),1e-6),0,1).astype(np.float32)


def geometry(shape, tile, halo, adaptive):
    """Choose a repeated core per axis. Pooling requires origins 16 pixels apart."""
    limit = tile - 2 * halo
    if limit < 16 or halo < 0 or halo % 16 or tile % 16:
        raise ValueError('Invalid tiling geometry')
    def axis(n):
        if not adaptive:
            return limit
        count = (n + limit - 1) // limit
        return 16 * ((n + 16 * count - 1) // (16 * count))
    return tuple(axis(n) for n in shape)


def tiled(forward, image, tile=640, halo=128, batch=1, flip=False, powers=None, adaptive=False):
    if batch < 1:
        raise ValueError('Invalid batch size')
    h, w = image.shape
    dy, dx = geometry((h,w), tile, halo, adaptive)
    th, tw = dy + 2*halo, dx + 2*halo
    ph, pw = (-h)%dy, (-w)%dx
    canvas = np.pad(image, ((halo,halo+ph),(halo,halo+pw)), mode='reflect')
    result = np.empty((4,h,w),np.float32)
    starts = [(y,x) for y in range(0,h,dy) for x in range(0,w,dx)]
    for off in range(0,len(starts),batch):
        coords = starts[off:off+batch]
        inp = np.stack([canvas[y:y+th,x:x+tw] for y,x in coords])[:,None]
        pred = forward(inp)
        if flip:
            pred = (pred+forward(inp[:,:,:,::-1].copy())[:,:,:,::-1])*.5
        if pred.shape!=(len(coords),4,th,tw) or not np.isfinite(pred).all():
            raise ValueError('Invalid model output')
        for (y,x),patch in zip(coords,pred):
            sy, sx = min(dy,h-y), min(dx,w-x)
            result[:,y:y+sy,x:x+sx] = patch[:,halo:halo+sy,halo:halo+sx]
    np.clip(result,0,1,out=result)
    if powers is not None:
        calibrate(result,powers,out=result)
    return result


def calibrate(pred,powers,out=None):
    if len(powers)!=4 or not np.isfinite(powers).all() or min(powers)<=0:
        raise ValueError('Expected four positive intensity exponents')
    return np.power(pred,np.asarray(powers,dtype=np.float32)[:,None,None],out=out)


def resolution_tags(spatial, page):
    # TIFF resolution is pixels per unit. OME physical size is length per pixel.
    units_mm={'nm':1e-6,'µm':.001,'μm':.001,'um':.001,'mm':1.,'cm':10.,'m':1000.}
    result=[]
    for axis in 'XY':
        key='PhysicalSize'+axis
        unit=units_mm.get(spatial.get(key+'Unit','µm'))
        if key in spatial and unit and float(spatial[key])>0 and np.isfinite(float(spatial[key])):
            result.append(10./(float(spatial[key])*unit))
        else:
            tag=page.tags.get(axis+'Resolution')
            ru=page.tags.get('ResolutionUnit')
            if tag and ru and ru.value in (2,3) and all(tag.value):
                result.append(tag.value[0]/tag.value[1]/(2.54 if ru.value==2 else 1))
            else:
                # A standard TIFF default for images that lack physical calibration.
                return {'resolution':(1,1),'resolutionunit':'INCH'}
    return {'resolution':tuple(result),'resolutionunit':'CENTIMETER'}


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
    import xmltodict
    with tifffile.TiffFile(paths[0]) as source:
        im=scale(source.asarray().squeeze())
        pixels={}
        if source.ome_metadata:
            ome=xmltodict.parse(source.ome_metadata,disable_entities=True)['OME']
            image=ome['Image']
            pixels=(image[0] if isinstance(image,list) else image)['Pixels']
        spatial={key[1:]:value for key,value in pixels.items()
                 if key in {'@PhysicalSizeX','@PhysicalSizeY','@PhysicalSizeXUnit','@PhysicalSizeYUnit',
                            '@PhysicalSizeZ','@PhysicalSizeZUnit'}}
        resolution=resolution_tags(spatial,source.pages[0])
    opts=ort.SessionOptions()
    opts.intra_op_num_threads=4
    opts.inter_op_num_threads=1
    sess=ort.InferenceSession(str(graph),sess_options=opts,providers=['CPUExecutionProvider'])
    pred=tiled(lambda x:sess.run(None,{'image':x})[0],im,**cfg['tiling'])
    filter_prediction(pred)
    for channel,arr in zip(CHANNELS,pred):
        dest=args.output/cfg['directories'][channel]
        dest.mkdir(parents=True,exist_ok=True)
        out=dest/paths[0].name
        tmp=dest/'prediction.part'
        tifffile.imwrite(tmp,np.rint(65535*arr).astype('uint16'),ome=True,
                         photometric='minisblack',tile=(128,128),**resolution,
                         metadata={**spatial,'axes':'YX','Channel':{'Name':[channel]}})
        tmp.replace(out)
    print(json.dumps({'shape':list(pred.shape),'seconds':round(time.perf_counter()-start,3),
                      'interface':cfg['interface']}))


if __name__=='__main__':
    main()
