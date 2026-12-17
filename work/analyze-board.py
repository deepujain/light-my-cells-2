import re,json,html,statistics,csv
from pathlib import Path
from collections import defaultdict
root=Path('outputs/light-my-cells-starter/runs')
board=json.load(open('work/public-positions.json'))
def plain(cell):
 return ' '.join(html.unescape(re.sub('<[^>]+>','',cell)).split())
summary=[]
for row in board['rows']:
 r=[plain(c) for c in row]
 if len(r)<19:continue
 metrics={}
 for title,cell in zip(board['headers'][5:],r[5:19]):
  m=re.search(r'([0-9.e+-]+)\s*\(([0-9.]+)\)',cell)
  if not m:continue
  metrics[title.split()[0]]=dict(score=float(m[1]),position=float(m[2]))
 if len(metrics)!=14:continue
 means={channel:round(statistics.mean(m['position'] for key,m in metrics.items() if key.startswith(channel+'.')),3) for channel in ['nucleus','mitochondria','actin','tubulin']}
 summary.append(dict(rank=r[0],algorithm=r[2],mean=float(r[4]),means=means,metrics=metrics))
print('Rows parsed',len(summary),'from',board['count'])
print([(r['rank'],r['mean'],r['means']) for r in summary if 'Deepak Jain' in r['algorithm']])
selected=[r for i,r in enumerate(summary) if i<10 or 'Deepak Jain' in r['algorithm']]
(root/'mock-leaders.json').write_text(json.dumps(dict(date='2026-12-16',url='https://lightmycells2.grand-challenge.org/evaluation/mock-phase/leaderboard/',count=board['count'],selected=selected),indent=2))
with open('outputs/Best-Focus-Metrics.csv','w') as f:
 w=csv.writer(f)
 w.writerow(['Metric','Better','FAFO first place score','FAFO metric position','Best displayed score','Median of overall top ten','Deepak score','Deepak position'])
 for k in selected[0]['metrics']:
  high=k.endswith(('.SSIM','.PCC'))
  vals=[x['metrics'][k]['score'] for x in summary]
  v=selected[0]['metrics'][k]
  mine=next((r['metrics'][k] for r in selected if 'Deepak Jain' in r['algorithm']),{})
  w.writerow([k,'Higher' if high else 'Lower',v['score'],v['position'],(max if high else min)(vals),round(statistics.median(vals[:10]),6),mine.get('score'),mine.get('position')])
