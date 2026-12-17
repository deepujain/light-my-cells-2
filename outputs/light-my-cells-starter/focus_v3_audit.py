"""Compare the planes actually used with the official V3 table from the challenge."""
from pathlib import Path
from collections import Counter
from official_focus import table, SHA, URL
import json
def audit(root,ids):
    results={}
    for st in ids:
        known=table(root,st)
        rows=json.loads((root/'fields'/f'study{st}.json').read_text())['rows']
        focus=root/'focus'/f'study{st}.json'
        extra=json.loads(focus.read_text())['rows'] if focus.exists() else []
        counts=Counter()
        for r in rows+extra:
            for c in r['files']:
                official=known.get(r['field'],{}).get(c)
                used=r.get('levels',{}).get(c,r['z'])
                prefix='focus' if 'levels' in r else 'midpoint'
                counts[prefix+('_absent' if official is None else '_match' if used==official else '_different')]+=1
        results[st]=dict(counts)
    return dict(studies=results,counts=dict(sum((Counter(x) for x in results.values()),Counter())))
if __name__=='__main__':
    root=Path('../../work')
    plan=json.loads(Path('runs/confirmation-plan.json').read_text())
    result=dict(annotations=URL,sha256=SHA)
    for key in ('training','development'):
        result[key]=audit(root,plan[key])
        print(key,result[key]['counts'])
    Path('runs/calibration').mkdir(exist_ok=True)
    Path('runs/calibration/v3-audit.json').write_text(json.dumps(result,indent=2))
