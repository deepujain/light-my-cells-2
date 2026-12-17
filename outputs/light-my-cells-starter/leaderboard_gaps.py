"""Describe official metric positions of scored entries. No rank is assigned to local data."""
import argparse, csv, html, json, re
from pathlib import Path
from statistics import mean,median

def plain(cell):
    return ' '.join(html.unescape(re.sub('<[^>]+>','',cell)).split())
def analyze(board):
    labels=[k.split()[0] for k in board['headers'][5:]]
    if len(set(labels))!=14 or len(board['rows'])!=board['count']:raise ValueError('Incomplete leaderboard')
    rows=[]
    per_group={}
    mine=[]
    for row in board['rows']:
        cells=[plain(c) for c in row]
        group=cells[1].split(' (')[-1].rstrip(')')
        scores={}
        for key,txt in zip(labels,cells[5:19],strict=True):
            match=re.fullmatch(r'([-+0-9.eE]+)\s*\(([0-9.]+)\)',txt)
            if not match:raise ValueError('Unavailable score '+key)
            scores[key]=[float(x) for x in match.groups()]
        avg=mean(x[1] for x in scores.values())
        if abs(avg-float(cells[4]))>.051:raise ValueError('Unexpected scoring rule')
        rows.append(scores)
        per_group.setdefault(group,scores)
        if '/users/deepujain/' in row[1] or 'adfdb9b5-f319-4b38-ae43-488387a4fa6f' in row[4]:
            mine.append(dict(rank=cells[0],mean_position=float(cells[4]),metrics=scores))
    unique=list(per_group.values())
    if len(unique)<20:raise ValueError('Need 20 named teams or participants')
    result=[]
    for k in labels:
        def gap(r):
            top=mean(x[k][1] for x in r[:10])
            next_group=mean(x[k][1] for x in r[10:20])
            return top,next_group,next_group-top
        first,second,delta=gap(rows)
        result.append(dict(metric=k,better='higher' if k.endswith(('.SSIM','.PCC')) else 'lower',
                           top_ten_mean_rank=round(first,2),next_ten_mean_rank=round(second,2),
                           rank_gap=round(delta,2),one_per_group_rank_gap=round(gap(unique)[2],2),
                           leader_score=rows[0][k][0],top_ten_median_score=round(median(x[k][0] for x in rows[:10]),6)))
    return dict(count=len(rows),groups=len(unique),matches=mine,
                gaps=sorted(result,key=lambda r:-r['rank_gap']))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('table',type=Path)
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    data=analyze(json.loads(args.table.read_text()))
    print(data['count'],data['groups'],len(data['matches']))
    with args.out.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(data['gaps'][0]))
        w.writeheader()
        w.writerows(data['gaps'])
