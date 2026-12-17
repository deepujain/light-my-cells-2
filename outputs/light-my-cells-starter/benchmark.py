"""Compare frozen, calibrated predictions on exactly the same fields."""
import argparse
import json
from collections import Counter
from pathlib import Path
from statistics import mean

from score import aggregate, rank

FRESH = {'08','45','51','58'}
ORIGINAL = {'02','21','57'}


def compare(*groups):
    a=groups[0]
    scores = {name:aggregate(rows) for name,rows in groups}
    positions = rank(scores)
    primary = [k for k in scores[a[0]] if k.endswith(('.PCC','.SSIM'))]
    def best(k):
        leaders=[name for name,p in positions.items() if p['positions'][k]==1]
        return leaders[0] if leaders else 'tie'
    wins = dict(Counter(best(k) for k in scores[a[0]]))
    primary_wins = dict(Counter(best(k) for k in primary))
    averages = {n:{metric:mean(x for k,x in s.items() if k.endswith('.'+metric))
                     for metric in ('PCC','SSIM')} for n,s in scores.items()}
    counts = Counter(k.split('.')[0] for r in a[1] for k in r['metrics'] if k.endswith('.PCC'))
    return dict(fields=len(a[1]),labels=counts,columns_won=wins,pcc_ssim_won=primary_wins,
                channel_means=averages,mean_positions={n:v['mean_position'] for n,v in positions.items()},
                scores=scores)


def benchmark(files):
    candidates={}
    hashes={}
    powers={}
    match=None
    for file in files:
        report=json.loads(file.read_text())
        if report['crop'] or not report['powers'] or len(report['images'])!=1:
            raise ValueError('Use full images with calibration')
        name,=report['images']
        rows=report['images'][name]
        ids=[(r['id'],r['study'],r['modality'],sorted(r['metrics'])) for r in rows]
        if match is not None and ids!=match:
            raise ValueError('Field, modality or available label mismatch')
        if len({r['id'] for r in rows})!=len(rows) or Counter(r['study'] for r in rows)!=Counter(
                {s:3 if s in FRESH else 6 for s in FRESH|ORIGINAL}):
            raise ValueError('Expected 30 unique held-out fields')
        match=ids
        key=name.removesuffix('-cal')
        name=file.stem
        hashes[name]=report['weights_sha256'][key]
        powers[name]=report['powers']
        candidates[name]=rows
    if len(set((h,tuple(powers[n])) for n,h in hashes.items()))!=len(files) or len(files)<2:
        raise ValueError('Expected distinct candidates')
    summary={'checkpoints':hashes,'powers':powers}
    for label,studies in [('combined',ORIGINAL|FRESH),('fresh',FRESH),('previous',ORIGINAL)]:
        summary[label]=compare(*[(n,[r for r in rows if r['study'] in studies]) for n,rows in candidates.items()])
    return summary


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('files',type=Path,nargs="+")
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    summary=benchmark(args.files)
    args.out.write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    for s in ['combined','fresh','previous']:
        print(s,summary[s]['columns_won'],summary[s]['pcc_ssim_won'],summary[s]['channel_means'])
