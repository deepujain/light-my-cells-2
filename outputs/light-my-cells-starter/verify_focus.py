"""Recompute rank decisions from saved per-image results without the image cache."""
import hashlib,json
from pathlib import Path
from score import aggregate,rank
from focus_compare import MODELS,RUN,summarize
from calibration_cache import DEV,CHECK
from official_focus import SHA

def check(value,msg):
    if not value:raise ValueError(msg)
def read(p):return json.loads(p.read_text())
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def verify():
    src=RUN/'focus-selection.json'
    dev=read(src)
    test=read(RUN/'focus-unseen.json')
    cfg=read(RUN/'refined/config.json')
    check(test['selection_sha256']==digest(src),'Selection changed')
    check(cfg['focus_sha256']==SHA and len(cfg['train_ids'])==90,'Invalid training manifest')
    check(not set(cfg['studies']) & (set(DEV)|set(CHECK)) and not set(DEV)&set(CHECK),'Study overlap')
    check(cfg['init_sha256']==digest(MODELS['v2']),'Wrong initialization')
    winner=dev['winner']
    check(set(dev['cases'])==set(MODELS) and set(test['cases'])=={'v2',winner},'Unexpected models')
    check(dev['settings']==test['settings']==read(Path('bundle.json'))['tiling'],'Inference changed')
    for report,studies,n,k in [(dev,DEV,30,14),(test,CHECK,18,10)]:
        check(report['studies']==studies,'Study mismatch')
        ids=None
        for name,rows in report['cases'].items():
            check(report['hashes'][name]==digest(MODELS[name]),'Weights changed')
            current=[r['id'] for r in rows]
            check(len(current)==len(set(current))==n and (ids is None or current==ids),'Unpaired or missing cases')
            ids=current
            check({r['study'] for r in rows}==set(studies),'Unexpected studies')
            check(all(r['id'].startswith('s'+r['study']+'_') for r in rows),'Incorrect field ID')
            values=aggregate(rows)
            check(values==report['scores'][name] and len(values)==k,'Metric mismatch')
            if name!='v2':
                check(summarize(report['scores']['v2'],values)==report['deltas'][name],'Comparison mismatch')
    ranks=rank(dev['scores'])
    check(ranks==dev['ranks'],'Ranking mismatch')
    order=sorted(['refined','midpoint'],key=lambda k:(not dev['deltas'][k]['passes'],ranks[k]['mean_position']))
    check(order[0]==winner and dev['development_pass']==dev['deltas'][winner]['passes'],'Wrong finalist')
    promote=dev['development_pass'] and test['deltas'][winner]['passes']
    check(test['held_out_pass']==promote,'Invalid decision')
    print('Verified',len(dev['cases']['v2']),'development and',len(test['cases']['v2']),'unseen fields')
    print('Candidate for offline tests',winner if promote else 'v2')
    return winner if promote else 'v2'
if __name__=='__main__':verify()
