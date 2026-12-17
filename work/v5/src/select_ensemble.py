"""Study-balanced channel-specific model selection using development images only."""
import itertools
from assess import *
from report import read
from scipy.stats import rankdata
from itertools import combinations
def opts(models):
    # Sparse mixtures only. A compact V3 path can complement one or two detailed models.
    for m in models:yield {m:1.}
    for m,n in combinations(models,2):
        for j in (.25,.5,.75):yield {m:j,n:1.-j}
    for m,n in combinations([k for k in models if k not in ['v3','whole']],2):
        if 'v3' in models:yield {m:.375,n:.375,'v3':.25}
        if 'whole' in models:yield {m:.375,n:.375,'whole':.25}
def powers(c):return [.8,1.,1.2,1.45,1.75] if c<2 else [.8,1.,1.3,1.6,2.]
def candidate_set(models,c):
    return [dict(weights=w,power=p) for w in opts(models) for p in powers(c)]
def score_options(cfg,truth,array,models,c):
    # Subsample the cached planes before screening. All finalists use native resolution.
    x=array.flatten(1)
    weights=x.new_tensor([[opt['weights'].get(m,0.) for m in models] for opt in cfg])
    power=x.new_tensor([opt['power'] for opt in cfg])[:,None,None]
    chunks=[]
    for i in range(0,len(cfg),36):
        w=weights[i:i+36]
        z=(w@x).reshape(-1,*truth.shape).clamp(0.,1.)**power[i:i+36]
        t=truth.unsqueeze(0).expand_as(z)
        a=metrics(z,t)
        b=metrics(z,t,False)
        # Evaluate intensity agreement under both preprocessing conventions.
        chunks.append(torch.stack([a,b],dim=1)[:,:,:5 if c<2 else 2])
    return torch.cat(chunks,0).cpu().numpy()
def aggregate(c,rows,cfg,values):
    # Use column ranks within each study, plus ranks of aggregate measurements.
    direction=np.array([-1.,-1.,1.,1.,1.])[:values.shape[-1]]
    cols=np.array([1.,1.45,1.,1.,1.3])[:values.shape[-1]]
    cols=cols/cols.sum()
    studies=sorted({r['study'] for r in rows})
    measures=values*direction
    def ranks(arr,axis):
        return ((rankdata(arr,axis=axis)-1)/max(len(cfg)-1,1)@cols)@np.array([.7,.3])
    def partial(sub):
        by=[]
        for s in studies:
            ix=[i for i,r in enumerate(rows) if r['study']==s and sub(r)]
            if ix:by.append(measures[ix].mean(0))
        if not by:return np.zeros(len(cfg))
        by=np.stack(by)
        return .6*ranks(by.mean(0),0)+.4*ranks(by,1).mean(0)
    result=.45*partial(lambda r:True)+.25*partial(lambda r:r['primary'])+.2*partial(lambda r:r['mode']=='dic')+.1*partial(lambda r:not r['primary'])
    # Prefer regularized mixtures over a single dramatic change in brightness.
    result+=np.array([.012*abs(math.log(a['power'])) for a in cfg])
    return [dict(**cfg[i],cost=float(result[i])) for i in np.argsort(result)]
def choose(report,models,tag):
    combos=[]
    for n in [1,2]:
        for pair in combinations([m for m in models if m not in ['whole','v3']],n):
            for extra in [[],['whole'],['v3'],['whole','v3']]:
                allowed=set(pair)|set(extra)
                if not allowed.issubset(models):continue
                best=[next(t for t in report[c] if set(t['weights'])<=allowed) for c in CHANNELS]
                used=sorted(set(k for b in best for k in b['weights']))
                cost=sum(w*t['cost'] for w,t in zip([5,5,2,2],best))/14
                objective=cost+sum(.009 if n in ('whole','v3') else .024 for n in used)
                combos.append(dict(models=used,cost=cost,regularized=objective,channels=best))
    choices=[];seen=set()
    for c in sorted(combos,key=lambda x:x['regularized']):
        desc=tuple(c['models'])
        if desc not in seen:choices.append(c);seen.add(desc)
    write_json(Path('choices-'+tag+'.json'),choices)
    for choice in choices[:5]:print(choice['models'],round(choice['cost'],4),flush=True)
    print('proposed',choices[0])
@torch.inference_mode()
def main(models,tag):
    base=Path('cache/dev')
    if tag=='all' and (base/'attflat/summary.json').exists():models=models+['attflat']
    records=[read(base/m/'summary.json') for m in models]
    rows=records[0]
    assert all([r['digest'] for r in rr]==[r['digest'] for r in rows] for rr in records)
    report={}
    for c,ch in enumerate(CHANNELS):
        subset=[r for r in rows if c in r['truth']]
        conf=candidate_set(models,c)
        val=[]
        for r in subset:
            idx=r['truth'].index(c)
            pairs=[np.load(base/m/(r['digest']+'.npy'),mmap_mode='r')[:,idx] for m in models]
            skip=2 if max(pairs[0].shape)>350 else 1
            arr=torch.as_tensor(np.stack([t[0,::skip,::skip] for t in pairs]),device='cuda',dtype=torch.float32)
            truth=torch.tensor(pairs[0][1,::skip,::skip].copy(),device='cuda',dtype=torch.float32)
            val.append(score_options(conf,truth,arr,models,c))
        assert np.isfinite(val).all()
        report[ch]=aggregate(c,subset,conf,np.stack(val))
        print(ch,len(val),len(conf),report[ch][0],flush=True)
    write_json(Path('screen-'+tag+'.json'),report)
    choose(report,models,tag)
if __name__=='__main__':main(sys.argv[2:],sys.argv[1])
