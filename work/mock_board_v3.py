from pathlib import Path
import json, statistics, re, csv, sys
rows=[]
for n in range(int(sys.argv[1]),int(sys.argv[2])+1):
    snap=json.loads(Path(f'work/post3-{n}.json').read_text())
    assert snap['url'].endswith('mock-phase/leaderboard/')
    body=snap['text'].replace('\xa0',' ')
    start,end,count=map(int,re.search(r'Showing (\d+) to (\d+) of (\d+) entries',body).groups())
    assert start==len(rows)+1,(start,len(rows))
    columns=re.findall(r'^(\w+\.\w+) \(Position\)',body,re.M)[:14]
    assert len(columns)==14
    for line in body.splitlines():
        if not re.match(r'^\d+(st|nd|rd|th)\t',line):continue
        place,name,algorithm,date,overall,*values=[c.strip() for c in line.split('\t')]
        scores=[(float(score),float(rank.rstrip(')'))) for score,rank in [v.split(' (') for v in values]]
        assert len(scores)==14
        assert abs(statistics.mean(p for _,p in scores)-float(overall))<.051
        rows.append(dict(place=place,name=name,algorithm=algorithm,overall=float(overall),scores=scores))
    assert len(rows)==end
assert len(rows)==count
me,=[r for r in rows if 'deepujain' in r['name'].lower()]
p=Path('outputs/Best-Focus-V3-Mock.csv')
with p.open('w') as f:
    w=csv.writer(f)
    w.writerow(['Metric','Better','Deepak V3 score','V3 position','Leader score','Leader position','Top ten median score','Top ten median position','Best score'])
    for i,key in enumerate(columns):
        high=key.endswith(('PCC','SSIM'))
        w.writerow([key,'Higher' if high else 'Lower',*me['scores'][i],*rows[0]['scores'][i],*[round(statistics.median(r['scores'][i][j] for r in rows[:10]),6) for j in (0,1)],(max if high else min)(r['scores'][i][0] for r in rows)])
Path('work/mock-standings-v3.json').write_text(json.dumps(rows,indent=2))
print('Entries',count,'Top 10 cutoff',rows[9]['overall'])
for r in [me,rows[0],rows[9]]:
    print(r['place'],r['name'],r['overall'],[statistics.mean(s[1] for s in r['scores'][a:b]) for a,b in [(0,5),(5,10),(10,12),(12,14)]])
print(p.read_text())
