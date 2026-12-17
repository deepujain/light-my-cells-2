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
