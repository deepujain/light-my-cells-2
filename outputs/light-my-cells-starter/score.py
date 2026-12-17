"""Local estimates of the 14 mock columns using the first edition's public scorer."""
from collections import defaultdict
import numpy as np
from skimage.metrics import structural_similarity
from scipy.stats import rankdata

from runtime import CHANNELS


def normalized(a):
    a = np.asarray(a,dtype=np.float64)
    a0,a1 = np.percentile(a,[2.,99.8])
    return (a-a0)/(a1-a0) if a1>a0 else a


def metrics(target,prediction,channel):
    x,y = normalized(target),normalized(prediction)
    if x.shape != y.shape or x.ndim!=2 or not np.isfinite(y).all() or not np.isfinite(x).all():
        raise ValueError('Nonfinite values or mismatched shapes')
    span = max(np.ptp(x), np.ptp(y))
    # Define constant-image behavior explicitly for stability.
    ssim = structural_similarity(x,y,data_range=span) if span else float(np.array_equal(x,y))
    def cos(a,b):
        mag=np.sqrt(np.sum(a*a)*np.sum(b*b))
        return float(np.clip(np.sum(a*b)/mag,-1,1)) if mag else 0.
    res = {'PCC':cos(x-x.mean(),y-y.mean()),'SSIM':float(ssim)}
    if channel in ('nucleus','mitochondria'):
        res.update(MAE=float(np.abs(x-y).mean()),E_dist=float(np.sqrt(np.sum((x-y)**2))),
                   C_dist=1-cos(x,y))
    return {channel+'.'+k:v for k,v in res.items()}


def aggregate(per_image):
    groups=defaultdict(list)
    for row in per_image:
        for k,v in row['metrics'].items():
            groups[k].append(v)
    return {k:float(np.mean(v)) for k,v in sorted(groups.items())}


def rank(scores):
    names=list(scores)
    if not names or any(len(scores[n])!=14 for n in names):
        raise ValueError('Need the same 14 metric columns for every candidate')
    positions={n:{} for n in names}
    for k in scores[names[0]]:
        direction=-1 if k.endswith(('.SSIM','.PCC')) else 1
        vals=[direction*scores[n][k] for n in names]
        for n,r in zip(names,rankdata(vals,method='average')):
            positions[n][k]=float(r)
    return {n:dict(mean_position=float(np.mean(list(p.values()))),positions=p) for n,p in positions.items()}
