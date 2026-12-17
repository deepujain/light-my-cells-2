"""Recheck the two targeted channels and combine the four independent local assessments."""
import csv
from statistics import mean
from pathlib import Path
from cytoskeleton import TARGETS, OPTIONS, FOLDER, summary, choose
from cytoskeleton_data import members
from focus_refine import RUN, read_json, digest, BASE
from score import aggregate

def require(ok,message):
    if not ok:raise ValueError(message)
def verify():
    dev=read_json(FOLDER/'selection.json')
    check=read_json(FOLDER/'independent.json')
    source=read_json(FOLDER/'sources.json')
    require(check['hashes']==dev['hashes']==dict(model=digest(BASE),bundle=digest(Path('bundle.json'))),'Model changed')
    require(check['selection_sha256']==digest(FOLDER/'selection.json'),'Selection changed')
    require(not set(dev['input_digests']) & set(check['input_digests']),'Duplicate images')
    require(len(set(check['input_digests']))==21,'Expected 21 fields')
    reference=read_json(RUN/'focus-selection.json')['scores']['v2']
    independent=read_json(RUN/'focus-unseen.json')
    require(set(dict(members())).isdisjoint(independent['studies']),'Overlapping test studies')
    expected={(r['id'],st,c) for st,targets in members() for r in source[st]['rows'] for c in targets}
    require(expected=={(r['id'],r['study'],r['channel']) for r in check['rows']},'Incorrect cohort')
    require(set(check['input_digests'])=={r['input_digest'] for study in source.values() for r in study['rows']},'Unexpected images')
    scores=aggregate(independent['cases']['v2'])
    counts={k:sum(k in r['metrics'] for r in independent['cases']['v2']) for k in scores}
    ready=[]
    for c in TARGETS:
        d=summary(dev['rows'],c)
        s=summary(check['rows'],c)
        require(set(d)==set(OPTIONS) and d==dev['summary'][c] and s==check['summary'][c],'Wrong aggregate')
        choice=choose(d)
        require(dev['choices'][c]==choice==check['choices'][c],'Wrong finalist')
        require(set(s)=={'v2',choice},'Unexpected method on holdout')
        require(check['supported'][c]==(choice!='v2' and choose(s)==choice),'Wrong held-out decision')
        for k in ('PCC','SSIM'):
            key=c+'.'+k
            require(abs(reference[key]-d['v2'][k])<1e-5,'Version 2 did not reproduce')
            scores[key]=s['v2'][k]
            counts[key]=sum(r['channel']==c for r in check['rows'])
            require(counts[key]==15,'Expected 15 fields per cytoskeletal channel')
        print(c,choice,'baseline',s['v2'],'challenger',s[choice])
        if check['supported'][c]:ready.append(c)
    require(len(scores)==14,'Incomplete independent assessment')
    print('Validated candidate channels:',ready)
    return scores,counts

if __name__=='__main__':
    scores,counts=verify()
    with Path('../Best-Focus-Independent.csv').open('w') as f:
        w=csv.writer(f)
        w.writerow(['Channel','Metric','Local version 2 score','Better','Measured fields','Studies'])
        for key,score in sorted(scores.items()):
            c,k=key.split('.')
            w.writerow([c,k,round(score,7),'Higher' if k in ('PCC','SSIM') else 'Lower',counts[key],5 if c in TARGETS else 6])
