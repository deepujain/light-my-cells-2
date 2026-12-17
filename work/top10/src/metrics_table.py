import json,sys,statistics,math,csv
from pathlib import Path
from compare_full import compare,read
from collections import defaultdict
def summary(name,group):
    rows=compare(name,group)
    ret={}
    ret['wins']=sum(r['gain']>0 for r in rows.values())
    for key in ('PCC','SSIM','MAE'):
        matches=[r for k,r in rows.items() if k.endswith(key)]
        ret[key]=round(statistics.mean(r['gain'] for r in matches),4)
        if key=='MAE':
            ret['MAE%']=round(100*statistics.mean(r['gain']/r['baseline'] for r in matches),1)
    ret['study_wins']=sum(sum(r['by_study'].get(s,0)>0 for r in rows.values() if s in r['by_study'])>sum(s in r['by_study'] for r in rows.values())/2 for s in set(s for r in rows.values() for s in r['by_study']))
    return ret
if __name__=='__main__':
    for name in sys.argv[1:]:
        for group in ('dev','check','new'):
            if (Path('..')/name/group/'summary.json').exists():
                print(name,group,summary(name,group))
