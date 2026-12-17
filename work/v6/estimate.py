"""Counterfactual metric ranks on a snapshot. No prediction of new model performance."""
import html, re, json, csv, statistics as st
from pathlib import Path
root=Path(__file__).resolve().parent
out=root.parents[1]/'outputs'
board=json.loads((root/'board-current.json').read_text())
assert len(board['data'])==board['recordsTotal']
def clean(s):return ' '.join(html.unescape(re.sub('<[^>]*>','',s)).split())
metrics=[r['Metric'] for r in csv.DictReader(open(out/'Best-Focus-V3-Mock.csv'))]
rows=board['data']
v5,=[i for i,r in enumerate(rows) if 'b7483941-c08f-48c3-a2b6-b99c8ea7ada5' in r[4]]
val=[];rk=[]
for row in rows:
    fields=[tuple(map(float,re.fullmatch(r'([.0-9]+)\s+\(([.0-9]+)\)',clean(s)).groups())) for s in row[5:19]]
    val.append(dict(zip(metrics,[t[0] for t in fields])))
    rk.append(dict(zip(metrics,[t[1] for t in fields])))
    assert abs(float(clean(row[4]))-st.mean(rk[-1].values()))<.05001
print(board['when'],len(rows),'V5',v5+1,'sum',sum(rk[v5].values()),'tenth',sum(rk[9].values()))
pcc=[k for k in metrics if k.endswith('.PCC')]
rest=[k for k in metrics if k not in pcc]
assert all(max(r[k] for r in val)<.9 for k in pcc)
def scenario(name,new):
    copy=[r.copy() for r in rk]
    for k,rank in new.items():
        old=rk[v5][k]
        assert rank<=old
        for j,r in enumerate(copy):
            if j!=v5 and rank<=r[k]<old:r[k]+=1
        copy[v5][k]=rank
    scores=[sum(r.values()) for r in copy]
    score=scores[v5]
    lo=1+sum(x<score for x in scores);hi=sum(x<=score for x in scores)
    return [name,lo,hi,score,round(score/14,3),round(st.mean(copy[v5][k] for k in pcc),2),round(st.mean(copy[v5][k] for k in rest),2)]
names=['Scenario','Best place','Worst place with ties','Rank sum','Mean position','Mean of 4 PCC ranks','Mean of 10 other ranks']
rows_out=[scenario('V5',{})]
for m in [.65,.75,.8,.85,.9]:
    rows_out.append(scenario(f'All PCC at {m:.2f}',{k:1+sum(r[k]>m for r in val) for k in pcc}))
for m in [25,22,21,20,18,16,15,14,12,10]:
    rows_out.append(scenario(f'PCC 0.90 and other ranks capped at {m}',{k:1 if k in pcc else min(rk[v5][k],m) for k in metrics}))
for m in [20,15,12,10]:
    rows_out.append(scenario(f'All 14 ranks capped at {m}',{k:min(rk[v5][k],m) for k in metrics}))
for r in rows_out:print(r)
with (out/'V6-Rank-Scenarios.csv').open('w') as f:
    w=csv.writer(f); w.writerow(names);w.writerows(rows_out)
with (out/'V6-Metric-Targets.csv').open('w') as f:
    w=csv.writer(f);w.writerow(['Measure','Direction','V5 value','V5 rank','10th-best value for this measure','Median value among top 10 entries','Best value on board','Rank gap to 10th overall entry'])
    for k in metrics:
        high=k.endswith(('PCC','SSIM'))
        t=sorted((r[k] for r in val),reverse=high)
        row=[k,'higher' if high else 'lower',val[v5][k],rk[v5][k],t[9],round(st.median(r[k] for r in val[:10]),5),t[0],rk[v5][k]-rk[9][k]]
        print(row); w.writerow(row)
