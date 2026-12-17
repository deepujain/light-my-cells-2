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


def geometry(shape, tile, halo, adaptive, step=32):
    """Choose a repeated core per axis. Pooling requires origins 32 pixels apart."""
    limit = tile - 2 * halo
    if limit < 32 or halo < 0 or halo % 32 or tile % 32:
        raise ValueError('Invalid tiling geometry')
    def axis(n):
        if not adaptive:
            return limit
        count = (n + limit - 1) // limit
        return step * ((n + step * count - 1) // (step * count))
    return tuple(axis(n) for n in shape)


def tiled(forward, image, tile=640, halo=128, batch=1, flip=False, powers=None, adaptive=False, step=32):
    if batch < 1:
        raise ValueError('Invalid batch size')
    h, w = image.shape
    dy, dx = geometry((h,w), tile, halo, adaptive, step)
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


def filtered_plane(x):
    """Three separable binomial filters with reflection at the outer image boundary."""
    for _ in range(3):
        b=np.pad(x,((0,0),(1,1)),mode='reflect')
        b=(b[:,:-2]+2*b[:,1:-1]+b[:,2:])*.25
        b=np.pad(b,((1,1),(0,0)),mode='reflect')
        x=(b[:-2]+2*b[1:-1]+b[2:])*.25
    return x

"""Portable NumPy inference. The reference and whole-field branches retain separate input geometry."""
from pathlib import Path
import hashlib
import numpy as np

def resize_axis(x,n,axis,antialias):
    a=np.moveaxis(x,axis,-1)
    old=a.shape[-1]
    if old==n:return x
    step=old/n
    pos=(np.arange(n)+.5)*step-.5
    rad=max(1.,step) if antialias else 1.
    left=np.floor(pos).astype(np.int64)
    result=np.zeros((*a.shape[:-1],n),dtype=np.float32)
    denom=np.zeros(n,dtype=np.float32)
    for j in range(-int(np.ceil(rad))+1,int(np.ceil(rad))+1):
        k=left+j
        weight=np.maximum(0.,1.-np.abs(k-pos)/rad).astype('float32')
        if antialias:weight*=((k>=0)&(k<old))
        denom+=weight
        result+=a[...,k.clip(0,old-1)]*weight
    return np.moveaxis(result/denom,-1,axis)

def resize(x,h,w,aa=False):
    return resize_axis(resize_axis(x,w,-1,aa),h,-2,aa)

"""Small residual regression heads on top of the frozen V5 encoder and decoder."""
import numpy as np
def signature(image):
    # Image-level descriptor for inference when microscope mode is unknown.
    x=image[::3,::3]
    s=max(float(x.std()),1e-5)
    a=(x-x.mean())/s
    grad=lambda z:np.mean(np.abs(z))
    return np.array([x.mean(),s,np.mean(a**3),np.mean(np.abs(a)**4),grad(np.diff(a,axis=0)),grad(np.diff(a,axis=1)),grad(a[5:]-a[:-5]),grad(a[:,5:]-a[:,:-5]),np.std(x.mean(0))/s,np.std(x.mean(1))/s],np.float32)
def descriptor(sig,gate):
    z=np.clip((sig-np.array(gate['mean']))/np.array(gate['std']),-3,3)
    a=z@np.array(gate['coef'])+np.array(gate['bias'])
    v=np.exp(a-a.max())
    return (v/v.sum()).astype('float32')
def smooth(x,n):
    # Separable box filter with reflection. Bounded memory on native-size fields.
    for ax in (1,0):
        a=x.swapaxes(ax,0)
        b=np.pad(a,((n+1,n),(0,0)),mode='reflect').cumsum(axis=0,dtype=np.float64)
        x=((b[2*n+1:]-b[:-2*n-1])/(2*n+1)).astype(np.float32).swapaxes(0,ax)
        del b
    return x
def terms(v,c,idx=None):
    sample=lambda x:x if idx is None else x[idx]
    full=v[c];a=sample(full)
    lo,hi=np.percentile(full,[2,99.8]).astype(np.float32)
    span=max(float(hi-lo),1e-5)
    u=np.clip((a-lo)/span,0,1)
    yield a
    yield span*u*(1-u)
    yield span*u*(1-u)*(1-2*u)
    yield sample(smooth(full,3))-a
    yield sample(smooth(full,18))-a
    for i in range(4):
        if i!=c:
            z=sample(v[i])
            yield span*u*(1-u)*(z-.25)
def refine(v,image,config):
    result=v.copy()
    for c,spec in enumerate(config):
        if not spec:continue
        w=np.array(spec['weights'],dtype=np.float32)
        if 'gate' in spec:
            w=w[0]+descriptor(signature(image),spec['gate'])@w[1:]
        else:w=w[0]
        terms_iter=terms(v,c)
        next(terms_iter)
        for coef,feature in zip(w,terms_iter):
            result[c]+=coef*feature
    return np.clip(result,0,1)

def predict(cfg,image,folder):
    import onnxruntime as ort
    out=np.zeros((4,*image.shape),np.float32)
    for name in cfg['models']:
        file=Path(folder)/(name+'.onnx')
        if hashlib.sha256(file.read_bytes()).hexdigest()!=cfg['graphs'][name]:raise ValueError('Graph verification failed')
        opts=ort.SessionOptions()
        opts.intra_op_num_threads=4
        opts.inter_op_num_threads=1
        session=ort.InferenceSession(str(file),opts,providers=['CPUExecutionProvider'])
        def f(x):return session.run(None,{'image':np.ascontiguousarray(x)})[0]
        if name=='whole':
            u=np.pad(resize(image,384,384,True),16,mode='reflect')[None,None]
            p=(f(u)[0]+f(u[:,:,:,::-1])[0,:,:,::-1])*.5
            p=resize(p[:,16:-16,16:-16],*image.shape)
        else:
            field=image
            if name=='attflat' and max(image.mean(0).std(),image.mean(1).std())>=.075:
                bg=resize(resize(image,16,16,True),*image.shape)
                z=image-bg
                lo,hi=np.percentile(z,[.5,99.9])
                field=np.clip((z-lo)/max(hi-lo,1.e-6),0,1).astype(np.float32)
            p=tiled(f,field,tile=864 if name=='v3' else 1024,halo=128,adaptive=True,flip=True,step=16 if name=='v3' else 32)
            if name=='v3':
                calibrate(p,[1.5,1.65,1.,1.6],out=p)
                for i in (2,3):p[i]=filtered_plane(p[i])
            if name=='v4':calibrate(p,[1.2,1.2,1.25,1.4],out=p)
        for j,spec in enumerate(cfg['mix']):
            w=spec['weights'].get(name,0.)
            if w:out[j]+=p[j]*w
        del session,p
    if not np.isfinite(out).all():raise ValueError('Nonfinite prediction')
    np.clip(out,0.,1.,out=out)
    v=calibrate(out,[q['power'] for q in cfg['mix']],out=out)
    base=refine(v,image,cfg["corrections"])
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
    return base


def main():
    import onnxruntime as ort
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,default=Path('/input'))
    p.add_argument('--output',type=Path,default=Path('/output'))
    p.add_argument('--bundle',type=Path,default=Path(__file__).resolve().parent)
    args=p.parse_args()
    cfg=json.loads((args.bundle/'bundle.json').read_text())
    if cfg['channels']!=CHANNELS:raise ValueError('Channel order')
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
    pred=predict(cfg,im,args.bundle)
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
