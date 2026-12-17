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
    return calibrate(out,[q['power'] for q in cfg['mix']],out=out)
