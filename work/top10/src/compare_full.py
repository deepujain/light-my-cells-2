"""Pair rows and compare all the columns, across fields and across studies."""
import json,sys,statistics
from pathlib import Path
from collections import defaultdict
def read(name,group):
    p=Path('..')/name/group
    return json.loads((p/'summary.json').read_text())
def compare(name,group,baseline='baseline'):
    a=read(baseline,group)
    b=read(name,group)
    assert len(a['rows'])==len(b['rows'])
    diffs=defaultdict(lambda:defaultdict(list))
    for x,y in zip(a['rows'],b['rows']):
        assert x['id']==y['id'] and x['digest']==y['digest'] and x['study']==y['study']
        for k,v in x['metrics'].items():
            diffs[k][x['study']].append((y['metrics'][k]-v)*(1 if k.endswith(('SSIM','PCC')) else -1))
    report={}
    for k,studies in sorted(diffs.items()):
        alldata=[v for vs in studies.values() for v in vs]
        bystudy={x:statistics.mean(y) for x,y in studies.items()}
        report[k]=dict(baseline=a['metrics'][k],value=b['metrics'][k],gain=statistics.mean(alldata),study_gain=statistics.mean(bystudy.values()),improved=sum(v>0 for v in bystudy.values()),count=len(studies),by_study=bystudy)
    return report
if __name__=='__main__':
    for name in sys.argv[1:]:
        for group in ['dev','check','new']:
            if not (Path('..')/name/group/'summary.json').exists():continue
            report=compare(name,group)
            (Path('..')/name/group/'comparison.json').write_text(json.dumps(report,indent=2))
            print(name,group,'wins',sum(r['gain']>0 for r in report.values()),'by study',sum(r['study_gain']>0 for r in report.values()))
            for k,r in report.items():print(f"{k:21s} {r['baseline']:8.4f} -> {r['value']:8.4f} gain {r['gain']:+8.4f} {r['improved']}/{r['count']} studies")
