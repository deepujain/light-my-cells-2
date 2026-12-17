"""Run the frozen pair once on six separately reserved studies."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from statistics import mean

from benchmark import compare
from compare import evaluate
from learn import training_rows
from runtime import CHANNELS


def check(value, message):
    if not value:
        raise ValueError(message)


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def summarize(plan, freeze, report):
    names=[k+'-cal' for k in freeze['models']]
    check(list(report['images'])==names and report['weights_sha256']==freeze['models'],'Wrong model pair')
    check(report['powers']==plan['baseline']['tiling']['powers'] and not report['crop']
          and not report['focus_eval'] and report['studies']==plan['studies'],'Wrong inference settings')
    left,right=names
    rows=report['images']
    for name in names:
        check([r['id'] for r in rows[name]]==freeze['fields'],'Fields changed')
        check(Counter(r['study'] for r in rows[name])=={s:plan['count'] for s in plan['studies']},
              'Wrong study frequencies')
    for a,b in zip(rows[left],rows[right]):
        check(a['metrics'].keys()==b['metrics'].keys(),'Labels differ between models')
    result=compare(*rows.items())
    means=result['channel_means']
    result['average_inference_seconds']={n:mean(r['seconds'] for r in items) for n,items in rows.items()}
    result['deltas']={k:result['scores'][right][k]-v for k,v in result['scores'][left].items()}
    result['by_study']={}
    for st in plan['studies']:
        score={}
        for metric in ('PCC','SSIM'):
            selected=[r for r in rows[left] if r['study']==st]
            differences=[b['metrics'][k]-a['metrics'][k] for a,b in zip(rows[left],rows[right])
                         if a['study']==st for k in a['metrics'] if k.endswith('.'+metric)]
            score[metric+'_delta']=mean(differences)
        result['by_study'][st]=dict(modality=selected[0]['modality'],**score)
    result['passes_numeric_rule']=(result['columns_won'].get(right,0)>result['columns_won'].get(left,0)
        and all(means[right][k]>=means[left][k] for k in ['PCC','SSIM']))
    return result


def run(args):
    plan=json.loads(Path('runs/confirmation-plan.json').read_text())
    inputs=[Path(plan['baseline']['checkpoint']),args.challenger]
    models={p.parent.name+'-'+p.stem:sha(p) for p in inputs}
    check(len(set(models.values()))==2,'Two different checkpoints required')
    check(not set(plan['studies']) & set(plan['development']+plan['training']),'Plan overlaps')
    manifest={}
    ids=[]
    digests=set()
    for st in plan['studies']:
        info=json.loads((args.root/'fields'/f'study{st}.json').read_text())
        manifest[st]=info
        check(len(info['rows'])==plan['count'],'Wrong field count')
        for r in sorted(info['rows'],key=lambda item:int(item['field'])):
            check(r['study']==st and r['input_digest'] not in digests,'Duplicate image or study mismatch')
            ids.append(r['id'])
            digests.add(r['input_digest'])
    for model in inputs:
        config=json.loads((model.parent/'config.json').read_text())
        check(set(config['studies'])==set(plan['training']),'Unapproved training study')
        check(not set(config['holdout'])&set(plan['studies']),'Prior validation overlap')
        known=training_rows(args.root/'fields',plan['training']+plan['development'],config.get('focus_studies'))
        check(not digests & {r['input_digest'] for r in known},'Duplicate image across splits')
    check({r['modality'] for s in manifest.values() for r in s['rows']}=={'pc','bf','dic'},'Missing modality')
    out=args.out
    freeze=dict(models=models,fields=ids,manifest=manifest,plan_sha256=sha(Path('runs/confirmation-plan.json')))
    out.mkdir(exist_ok=False,parents=True)
    (out/'frozen.json').write_text(json.dumps(freeze,indent=2))
    settings=argparse.Namespace(models=inputs,root=args.root,device=args.device,studies=plan['studies'],
        calibrated_only=True,flip=False,blend=None,powers=plan['baseline']['tiling']['powers'],
        size=0,focus_eval=None,audit=False,out=out/'predictions.json')
    evaluate(settings)
    result=summarize(plan,freeze,json.loads(settings.out.read_text()))
    (out/'summary.json').write_text(json.dumps(result,indent=2,allow_nan=False))
    print(result['columns_won'],result['channel_means'],result['passes_numeric_rule'])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('challenger',type=Path)
    p.add_argument('--root',type=Path,default=Path('../../work'))
    p.add_argument('--out',type=Path,default=Path('runs/confirmation'))
    p.add_argument('--device',default='auto')
    run(p.parse_args())
