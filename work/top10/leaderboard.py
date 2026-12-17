from figstyle import *
import html,re,datetime
src=read(root/'public_board.json')
stamp=datetime.datetime.fromisoformat(src['when']).strftime('%d %b %Y   /   %H:%M PST').upper()
def clean(t):return ' '.join(html.unescape(re.sub('<[^>]*>','',t)).split())
metrics=[r['Metric'] for r in csv.DictReader(open(out/'Best-Focus-V3-Mock.csv'))]
rows=[]
for row in src['data']:
    r=list(map(clean,row))
    vals=[tuple(map(float,re.fullmatch(r'([.0-9]+)\s+\(([.0-9]+)\)',t).groups())) for t in r[5:19]]
    assert len(vals)==14 and abs(sum(p for v,p in vals)/14-float(r[4]))<.050001
    rows.append((r[0],r[1],float(r[4]),vals))
assert len(rows)==src['recordsTotal']==74
v=next(i for i,t in enumerate(rows) if 'deepujain' in t[1])
assert v==49 and [sum(p for x,p in rows[i][3]) for i in [0,9,v]]==[82,209,690]
assert all(x[2]<=y[2] for x,y in zip(rows,rows[1:]))
with (out/'Best-Focus-Leaderboard.csv').open('w') as f:
    w=csv.writer(f)
    w.writerow(['Place','Entry','Mean Position','Sum of ranks']+[k+' '+suffix for k in metrics for suffix in ['value','rank']])
    for i,(place,name,score,vals) in enumerate(rows):
        w.writerow([place,name if i in (0,9,v) else '',score,sum(p for x,p in vals)]+[a for t in vals for a in t])
fig=plt.figure(figsize=(11,11.6))
t=fig.text
def line(y):fig.add_artist(Line2D([.025,.975],[y,y],transform=fig.transFigure,color=grid,lw=1.2))
t(.025,.975,'LIGHT MY CELLS 2     /     BEST FOCUS     /     MOCK LEADERBOARD',weight='bold',color=green,fontsize=10)
t(.975,.975,'DEEPAK JAIN',ha='right',weight='bold',fontsize=11)
line(.959)
t(.025,.912,'How V3 ranked across 74 entries',weight='bold',fontsize=23)
t(.025,.878,'V3 placed 50th. Its 14 metric ranks sum to 690, giving a mean position of 690 ÷ 14 = 49.3.',fontsize=12)
ax=fig.add_axes([.091,.618,.872,.219])
ax.set_ylim(0,76);ax.set_xlim(0,75)
ax.set_yticks([0,15,30,45,60,75]);ax.set_xticks([1,10,20,30,40,50,60,74])
ax.set_ylabel('Mean position   ·   lower is better',labelpad=9)
ax.set_xlabel('Overall leaderboard place',labelpad=7)
ax.set_axisbelow(True);ax.grid(axis='y',color=grid,lw=.7);ax.tick_params(length=0,pad=6)
ax.axvspan(0,10.5,color='#e9f5f2')
ax.plot(np.arange(1,len(rows)+1),[x[2] for x in rows],lw=1.4,color='#89a6b4',marker='o',ms=3.6)
for i,c,txt,xy in [(0,ink,'1st   FAFO     5.9',(2,55)),(9,green,'10th   UMCICTeam     14.9',(12,38)),(v,blue,'50th   V3     49.3',(32,65))]:
    y=rows[i][2]
    ax.scatter(i+1,y,color=c,s=90,ec='white',zorder=4)
    ax.annotate(txt,xy=(i+1,y),xytext=xy,fontsize=11,weight='bold',color=c,arrowprops=dict(arrowstyle='-',color=c,lw=1.1,shrinkB=6))
line(.554)
t(.025,.517,'The 14 ranks behind the score',fontsize=16,weight='bold')
t(.025,.487,'Each row counts equally. A point farther left indicates a better rank for that measurement.',fontsize=10.8,color=gray)
ax=fig.add_axes([.399,.124,.547,.321])
ax.set_xlim(-1,76);ax.set_ylim(13.65,-.65)
ax.set_xticks([1,10,20,30,40,50,60,74]);ax.set_yticks([]);ax.tick_params(length=0,pad=7)
ax.spines['left'].set_visible(False);ax.set_axisbelow(True);ax.grid(axis='x',color=grid,lw=.7)
for j in [4.5,9.5,11.5]:ax.axhline(j,xmin=-.68,xmax=1.035,color=grid,lw=.9,clip_on=False)
labels={'SSIM':'Structural similarity','PCC':'Pearson correlation','MAE':'Mean absolute error','E_dist':'Euclidean distance','C_dist':'Cosine distance'}
order=sorted(range(14),key=lambda i:(['nucleus','mitochondria','actin','tubulin'].index(metrics[i].split('.')[0]),list(labels).index(metrics[i].split('.')[1])))
for j,k in enumerate(order):
    ch,m=metrics[k].split('.')
    if j in [0,5,10,12]:ax.text(-.684,j,ch.capitalize(),transform=ax.get_yaxis_transform(),weight='bold',va='center',fontsize=10.3)
    ax.text(-.435,j,labels[m],transform=ax.get_yaxis_transform(),va='center',fontsize=10)
    x,y=[rows[i][3][k][1] for i in [9,v]]
    ax.plot([x,y],[j,j],color='#afc6ce',lw=1.6)
    for a,c,mark,dx,align in [(x,green,'D',-1.65,'right'),(y,blue,'o',1.65,'left')]:
        ax.scatter(a,j,marker=mark,s=41,c=c,zorder=4,ec='white',lw=.65)
        ax.text(a+dx,j,f'{a:g}',color=c,fontsize=9.5,ha=align,va='center',weight='bold',bbox=dict(fc='white',ec='none',pad=.25))
for x,c,label,m in [(.42,green,'10th place','D'),(.629,blue,'V3','o')]:
    fig.add_artist(Line2D([x],[.464],transform=fig.transFigure,color=c,marker=m,ms=7,lw=0))
    t(x+.015,.46,label,weight='bold',color=c)
ax.set_xlabel('Rank on each metric',labelpad=6)
line(.067)
t(.025,.04,'Higher similarity and correlation are better. Lower errors and distances are better.',color=gray,fontsize=10)
t(.025,.014,'Source  /  Grand Challenge, Best Focus mock leaderboard',fontsize=9,color=gray)
t(.975,.014,stamp,ha='right',fontsize=9,color=gray)
export(fig,'Best-Focus-Leaderboard')
