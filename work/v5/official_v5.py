from figstyle import *
import html,re,sys,datetime
src=read(root/'board-v5.json')
v5id=sys.argv[1]
v4id='6f940634-7f66-4dcb-bd41-7a17fa86a000'
def clean(t):return ' '.join(html.unescape(re.sub('<[^>]*>','',t)).split())
metrics=[r['Metric'] for r in csv.DictReader(open(out/'Best-Focus-V3-Mock.csv'))]
rows=[]
for row in src['data']:
    r=list(map(clean,row))
    vals=[tuple(map(float,re.fullmatch(r'([.0-9]+)\s+\(([.0-9]+)\)',t).groups())) for t in r[5:19]]
    rows.append(dict(place=r[0],name=r[1],score=float(r[4]),values=vals,link=row[4]))
assert len(rows)==src['recordsTotal']
def find(eid):
    m=[r for r in rows if eid in r['link']]
    assert len(m)==1 and 'deepujain' in m[0]['name']
    return m[0]
a,b=find(v4id),find(v5id)
ten=rows[9]
official=read(out/'Best-Focus-V5-Official-Metrics.json')['aggregates']
for k,(value,rank) in zip(metrics,b['values']):
    ch,m=k.split('.')
    assert abs(official[ch][m]-value)<.000051,k
for r in (rows[0],ten,a,b):
    ranks=sum(v[1] for v in r['values'])
    print(r['name'],r['place'],r['score'],ranks/14)
    assert abs(r['score']-ranks/14)<=.05001
labels={'SSIM':'Structural similarity','PCC':'Pearson correlation','MAE':'Mean absolute error','E_dist':'Euclidean distance','C_dist':'Cosine distance'}
order=sorted(range(14),key=lambda i:(['nucleus','mitochondria','actin','tubulin'].index(metrics[i].split('.')[0]),list(labels).index(metrics[i].split('.')[1])))
with (out/'Best-Focus-V5-Official.csv').open('w') as f:
    w=csv.writer(f)
    w.writerow(['Metric','Better','V4 value','V4 rank','V5 value','V5 rank','Tenth value','Tenth rank','Rank gain'])
    for k in order:
        row=[metrics[k],'higher' if metrics[k].endswith(('SSIM','PCC')) else 'lower',*a['values'][k],*b['values'][k],*ten['values'][k],a['values'][k][1]-b['values'][k][1]]
        print(*row);w.writerow(row)
stamp=datetime.datetime.fromisoformat(src['when']).strftime('%d %b %Y   /   %H:%M PST').upper()
fig=plt.figure(figsize=(12,9.4))
t=fig.text
t(.025,.969,'LIGHT MY CELLS 2     /     BEST FOCUS     /     MOCK LEADERBOARD',weight='bold',color=green,fontsize=10.5)
t(.975,.969,'DEEPAK JAIN',ha='right',weight='bold',fontsize=11)
fig.add_artist(Line2D([.025,.975],[.947,.947],transform=fig.transFigure,color=grid,lw=1.2))
t(.025,.887,f"V5 placed {b['place']} out of {len(rows)} entries",weight='bold',fontsize=23)
t(.025,.839,f"Mean position     /     V5   {b['score']:.1f}          V4   {a['score']:.1f}          10th place   {ten['score']:.1f}          Leader   {rows[0]['score']:.1f}",fontsize=12,weight='bold',color=green)
ax=fig.add_axes([.025,.183,.95,.573]);ax.set_xlim(0,100);ax.set_ylim(13.6,-.6);ax.axis('off')
for x,l in [(0,'Structure'),(14,'Measurement'),(42,'V4 rank'),(53,'V5 rank'),(64,'10th rank'),(83,'Positions gained or lost')]:
    ax.text(x,-1.18,l,ha='left' if x<40 else 'center',weight='bold',fontsize=10.7)
for y in [-.56,4.5,9.5,11.5,13.55]:ax.axhline(y,color=grid,lw=1)
delta=[a['values'][k][1]-b['values'][k][1] for k in order]
for j,k in enumerate(order):
    ch,m=metrics[k].split('.')
    if j in (0,5,10,12):ax.text(0,j,ch.capitalize(),weight='bold',va='center',fontsize=10)
    ax.text(14,j,labels[m],va='center',fontsize=10.4)
    for x,r,c in [(42,a,gray),(53,b,blue),(64,ten,gray)]:
        ax.text(x,j,f"{r['values'][k][1]:g}",ha='center',va='center',fontsize=10.4,weight='bold' if x==53 else 'normal',color=c)
    v=delta[j];w=12*v/max(1,max(map(abs,delta)));col=green if v>0 else red if v<0 else gray
    ax.plot([83,83],[j-.5,j+.5],color='#9aafbc',lw=.9)
    ax.barh(j,w,left=83,height=.45,color=col)
    ax.text(83+w+(1 if v>=0 else -1),j,f'{v:+g}',color=col,va='center',ha='left' if v>=0 else 'right',weight='bold')
t(.025,.13,f"V5 ranked higher on {sum(d>0 for d in delta)} of 14 measures. Positive values show places gained over V4 on the same leaderboard.",fontsize=11)
t(.025,.086,'Lower ranks are better. Each entry’s mean position is the average of its 14 individual ranks.',color=gray,fontsize=10.5)
t(.025,.028,'Source  /  Grand Challenge, Best Focus mock leaderboard',fontsize=9.5,color=gray)
t(.975,.028,stamp,ha='right',fontsize=9.5,color=gray)
export(fig,'Best-Focus-V5-Official')
