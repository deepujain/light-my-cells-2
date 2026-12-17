"""Rank finalist combinations on full development images, then freeze one before comparison."""
from report import *
import hashlib
from collections import Counter
keys=['nucleus','mitochondria','tubulin','actin']
def save(p,d):Path(p).write_text(json.dumps(d,indent=2,allow_nan=False))
def package():
    pool=read('choices-all.json')
    bank=[]
    def add(q):
        if any(q['channels']==x['channels'] for x in bank):return
        if 'quantized' in q['models']:return # Hard nearest-code decisions can change across runtimes.
        if len([k for k in q['models'] if k not in ('whole','v3')])>2:return
        bank.append(q)
    for q in pool[:8]:add(q)
    for m in ['attflat','whole','structure','fiber','attention','focus','v3','v4']:
        for q in pool:
            if m in q['models'] and 'quantized' not in q['models']:
                add(q);break
    for q in read('choices-early.json')[:2]:add(q)
    # Include the specialist pair even if it was not close to the top on decimated images.
    for m in ['attflat','attention','focus','v4','structure']:
        w=[{m:.65,'whole':.35},{m:.55,'v3':.45},{'whole':.65,'fiber':.35},{'fiber':.4,'v3':.6}]
        if m!='structure':w[2]={'whole':.65,m:.35};w[3]={m:.3,'v3':.7}
        add(dict(models=sorted({k for t in w for k in t}),channels=[dict(weights=x,power=p) for x,p in zip(w,[1.25,1.15,1.25,1.])]))
    save('choices-shortlist.json',bank)
    print('Candidates',len(bank),flush=True)
def score_delta(base,cand,ch):
    gs=[]
    for k,a in base.items():
        if not k.startswith(ch+'.'):continue
        m=k.split('.')[1]
        scale={'PCC':.055,'SSIM':.06,'C_dist':.045}.get(m,max(abs(a)*.16,1e-6))
        w={'PCC':1.45,'C_dist':1.3}.get(m,1.)
        gain=(cand[k]-a)*direction(k)/scale
        gs.append(w*np.tanh(gain))
    return float(np.mean(gs)) if gs else 0.
def quality(rows,ref,ch):
    total=0.
    for mode,weight in [('all',.4),('primary',.2),('offset',.1),('dic',.2),('dic_far',.1)]:
        for key,kw in [('scores',.7),('direct',.3)]:
            total+=weight*kw*score_delta(summarize(ref,key,mode),summarize(rows,key,mode),ch)
    return total
def freeze():
    d=read('paired-shortlist-dev.json')
    cand=d['choices']
    rows=d['rows']
    records=[]
    for j,q in enumerate(cand):
        vals=[quality(rows['combo'+str(j)],rows['v4'],ch) for ch in keys]
        records.append(dict(models=q['models'],scores=vals,channels=q['channels']))
    # Select individual branches from already verified full-resolution predictions.
    for k in ['v3','v4','focus','whole','attention','structure','fiber']:
        rr=read('cache/dev/'+k+'/summary.json')
        records.append(dict(models=[k],scores=[quality(rr,rows['v4'],ch) for ch in keys],channels=[dict(weights={k:1.},power=1.) for ch in keys]))
    choices=[]
    for candidate in records:
        allowed=set(candidate['models'])|{'v4','whole','v3'}
        if len(allowed-{'v3','whole'})>2:allowed.discard('v4')
        best=[]
        for c in range(4):
            opts=[q for q in records if set(q['channels'][c]['weights'])<=allowed]
            top=max(opts,key=lambda q:q['scores'][c]-.015*len(q['channels'][c]['weights']))
            best.append(dict(weights=top['channels'][c]['weights'],power=top['channels'][c]['power'],quality=top['scores'][c]))
        used=sorted(set(m for t in best for m in t['weights']))
        benefit=sum(t['quality']*w for t,w in zip(best,[5,5,2,2]))/14
        cost=sum(.008 if m in ['v3','whole'] else .025 for m in used)
        choices.append(dict(models=used,channels=best,benefit=benefit,penalized=benefit-cost))
    choices.sort(key=lambda q:q['penalized'],reverse=True)
    save('development-scores.json',records)
    save('choices-frozen.json',[choices[0]])
    print('Frozen',choices[0])
    print(hashlib.sha256(Path('choices-frozen.json').read_bytes()).hexdigest())
if __name__=='__main__':
    if sys.argv[1]=='shortlist':package()
    elif sys.argv[1]=='freeze':freeze()
