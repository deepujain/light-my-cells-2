from pathlib import Path
import json, csv,statistics
base=Path('outputs/light-my-cells-starter')
run=base/'runs/calibration'
dev,check=[json.loads((run/f'focus-{file}.json').read_text()) for file in ['selection','unseen']]
def average(scores,key):
    return statistics.mean(v for k,v in scores.items() if k.endswith('.'+key))
with Path('outputs/Best-Focus-Local-Comparison.csv').open('w') as f:
    w=csv.writer(f)
    w.writerow(['Split','Metric','Direction','Available fields','Version 2','Fine-tuned','Equal weight blend','Blend gain vs version 2 (positive is better)'])
    for group,r in [('Development',dev),('Independent',check)]:
        for k,v in r['scores']['v2'].items():
            higher=k.endswith(('.PCC','.SSIM'))
            blend=r['scores']['midpoint'][k]
            w.writerow([group,k,'Higher' if higher else 'Lower',sum(k in row['metrics'] for row in r['cases']['v2']),v,r['scores'].get('refined',{}).get(k,''),blend,round((blend-v)*(1 if higher else -1),8)])
lines=['','## Observed scores','', '| Fields | Model | Mean correlation ↑ | Mean structural similarity ↑ | Mean absolute error ↓ | Wins vs version 2 |','|---|---|---:|---:|---:|---:|']
for label,r in [('Development',dev),('Independent',check)]:
    for model,s in r['scores'].items():
        name={'v2':'Version 2','midpoint':'Equal weight blend','refined':'Fine-tuned'}[model]
        n=len(s)
        gain=str(r['deltas'][model]['wins'])+' of '+str(n) if model!='v2' else 'Reference'
        lines.append('| '+label+' | '+name+' | '+' | '.join(f'{average(s,m):.4f}' for m in ['PCC','SSIM','MAE'])+' | '+gain+' |')
lines.extend(['','On development fields, correlation and similarity cover all four channels. On the independent fields both measures cover nucleus and mitochondria. Absolute error always covers nucleus and mitochondria only. Compare rows within each split.','','[Development report](runs/calibration/focus-selection.json) · [Independent report](runs/calibration/focus-unseen.json)','','## Consistency on new microscopes','','| Study | Modality | Metrics improved by the blend | Δ mean correlation | Δ mean structural similarity |','|---|---|---:|---:|---:|'])
for st,r in check['per_study'].items():
    mode={'09':'Bright field','14':'Bright field','15':'Phase contrast','28':'Phase contrast','19':'DIC','22':'DIC'}[st]
    lines.append(f"| {st} | {mode} | {r['wins']} of 10 | {r['PCC_gain']:+.4f} | {r['SSIM_gain']:+.4f} |")
lines.extend(['','Three fields per study. A positive delta favors the weight blend. The development results favored version 2, which remains the release candidate. No additional mock submission was made.',''])
p=base/'FOCUS_V3.md'
p.write_text(p.read_text().split('\n## Observed scores')[0].rstrip()+'\n'+'\n'.join(lines))
print('\n'.join(lines))
