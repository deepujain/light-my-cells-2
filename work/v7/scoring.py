"""Five paired metrics. Published percentiles with a documented 7x7 SSIM proxy."""
import numpy as np
from skimage.metrics import structural_similarity
from runtime import CHANNELS
keys=['PCC','SSIM','MAE','E_dist','C_dist']
mock=[c+'.'+m for c in CHANNELS for m in (keys if c in CHANNELS[:2] else keys[:2])]
def norm(a):
 a=np.asarray(a,dtype=np.float64)
 assert a.ndim==2 and np.isfinite(a).all()
 low,high=np.percentile(a,[2,99.8])
 if high<=low:raise ValueError('degenerate percentile range')
 return (a-low)/(high-low)
def wrap(x):return (65535*x).astype(np.uint16).astype(np.float64)/65535
def cosine(a,b):
 d=np.sqrt((a*a).sum()*(b*b).sum())
 return float(np.clip((a*b).sum()/d,-1,1)) if d else 0.
def metrics(x,y):
 assert x.shape==y.shape
 err=x-y
 return dict(zip(keys,[cosine(x-x.mean(),y-y.mean()),float(structural_similarity(x,y,data_range=max(np.ptp(x),np.ptp(y)))),float(abs(err).mean()),float(np.sqrt((err*err).sum())),1.-cosine(x,y)]))
def score(y,p):
 x=norm(np.rint(np.clip(p,0,1)*65535).astype(np.uint16));y=norm(y)
 return {'float':metrics(x,y),'legacy':metrics(wrap(x),wrap(y))}
if __name__=='__main__':
 a=np.random.default_rng(165).normal(size=(96,96))
 b=np.sin(a)+a*.4
 d=metrics(norm(a),norm(b))
 assert abs(d['PCC']-np.corrcoef(a.ravel(),b.ravel())[0,1])<1e-12
 assert abs(metrics(wrap(norm(a)),wrap(norm(b)))['PCC']-d['PCC'])>.001
 assert abs(metrics(norm(a),norm(a))['SSIM']-1)<1e-9
 assert len(mock)==14 and len(keys)*len(CHANNELS)==20
 print('float, integer control, identity and metric masks OK')
