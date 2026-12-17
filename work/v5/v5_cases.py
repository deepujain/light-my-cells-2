from figstyle import *
from collections import Counter
from statistics import mean
from math import isclose
import zipfile
name='Best-Focus-V5-By-Image'
paths=[out/f'Best-Focus-{v}-Official-Metrics.json' for v in ('V4','V5')]
src=(Path.home()/'Downloads'/'metrics (2).json')
if src.exists():assert src.read_bytes()==paths[1].read_bytes()
a,b=map(read,paths)
r=list(csv.DictReader(open(out/'Best-Focus-V5-Official.csv')))
assert len(r)==14
img=sorted(t['image_name'] for t in a['results'])
tables=[{x['image_name']:x for x in d['results']} for d in [a,b]]
assert all(sorted(t)==img for t in tables)
for d,tab,version in zip([a,b],tables,['V4','V5']):
    assert d['transmitted_light']['DIC']==d['aggregates']
    for row in r:
        c,m=row['Metric'].split('.')
        val=d['aggregates'][c][m]
        assert abs(float(row[version+' value'])-val)<.000051
        assert isclose(val,mean(t[c][m] for t in tab.values() if t[c]))
        for im,z in zip(img,['13','0']):
            if tab[im][c]:assert d['z_deviation_tl'][c][z][m]==tab[im][c][m]
gap=Counter()
for row in r:gap[row['Metric'].split('.')[1]]+=int(float(row['V5 rank'])-float(row['Tenth rank']))
assert sum(gap.values())==308
labels={'SSIM':'Structural similarity','PCC':'Pearson correlation','MAE':'Mean absolute error','E_dist':'Euclidean distance','C_dist':'Cosine distance'}
def pair(x,y,c,m,up):
    if m not in x[c]:
        assert not y[c]
        return None
    p,q=x[c][m],y[c][m]
    return p,q,(q-p)*(1 if up else -1)
pairs=[]
with (out/(name+'.csv')).open('w') as f:
    w=csv.writer(f)
    w.writerow(['Metric','Better direction','Image','DIC z deviation','V4','V5','V5 minus V4','Outcome','V4 rank (76 entries)','V5 rank','10th entry rank','V5 rank minus 10th entry rank'])
    for row in r:
        c,m=row['Metric'].split('.')
        up=row['Better']=='higher'
        batch=[]
        for im,z in zip(img+['Official mean'],['13','0','']):
            v=pair(*([t[im] for t in tables] if z else [a['aggregates'],b['aggregates']]),c,m,up)
            batch.append(v)
            if v:
                p,q,s=v
                w.writerow([row['Metric'],row['Better'],im,z,p,q,q-p,'Improved' if s>0 else 'Declined' if s<0 else 'Unchanged']+(['']*4 if z else [row['V4 rank'],row['V5 rank'],row['Tenth rank'],float(row['V5 rank'])-float(row['Tenth rank'])]))
        pairs.append(batch)
counts=[(sum(v[2]>0 for v in group if v),sum(v is not None for v in group)) for group in zip(*pairs)]
assert counts==[(8,12),(6,12),(9,14)]
fig=plt.figure(figsize=(12,10))
t=fig.text
t(.025,.965,'LIGHT MY CELLS 2     /     BEST FOCUS     /     OFFICIAL MOCK RESULTS',weight='bold',color=green,fontsize=10.5)
t(.975,.965,'DEEPAK JAIN     /     17 DEC 2026',ha='right',weight='bold',fontsize=10.5)
fig.add_artist(Line2D([.025,.975],[.945,.945],transform=fig.transFigure,color=grid,lw=1.2))
t(.025,.897,'V5 improved on 9 of 14 mock leaderboard measures',weight='bold',fontsize=22)
t(.025,.857,'Each cell shows V4 → V5. Green indicates improvement and orange indicates a decline. A dash means no reference was available.',fontsize=10.8,color=gray)
ax=fig.add_axes([.025,.339,.95,.409])
ax.set_xlim(0,100);ax.set_ylim(13.6,-.6);ax.axis('off')
for x,title,sub in [(0,'Structure',''),(13,'Measure',''),(44.5,'Image 1   ·   offset 13','8 of 12 improved'),(66.5,'Image 2   ·   offset 0','6 of 12 improved'),(88.5,'Official mean','9 of 14 improved')]:
    ax.text(x,-2.15,title,weight='bold',ha='left' if x<35 else 'center',fontsize=11)
    ax.text(x,-1.15,sub,ha='center',color=gray,fontsize=10)
def fmt(v,m):
    if m=='E_dist':return f'{v/1e6:.2f}M'
    if m=='MAE':return f'{v:,.0f}'
    return f'{v:.4f}'
for i,(row,vs) in enumerate(zip(r,pairs)):
    c,m=row['Metric'].split('.')
    if i in [0,5,10,12]:ax.text(0,i,c.capitalize(),va='center',weight='bold',fontsize=10.2)
    ax.text(13,i,labels[m],va='center',fontsize=10.2)
    ax.text(32.6,i,'↑' if row['Better']=='higher' else '↓',va='center',ha='right',fontsize=12)
    for x,v in zip([44.5,66.5,88.5],vs):
        color,fg=('#f4f6f7',gray) if not v else ('#dcf1ea','#00594c') if v[2]>0 else ('#fce9db','#923d1b')
        ax.add_patch(plt.Rectangle((x-10.72,i-.475),21.44,.95,ec='none',fc=color))
        ax.text(x,i,'—' if not v else fmt(v[0],m)+' → '+fmt(v[1],m),ha='center',va='center',fontsize=10,weight='bold' if x>80 else 'normal',color=fg)
for y in [-.54,4.5,9.5,11.5,13.54]:ax.axhline(y,color=grid,lw=1.1)
t(.025,.307,'Arrows show the better direction. M means million. Both images used DIC microscopy. One image per offset cannot isolate the effect of focus.',fontsize=9.6,color=gray)
t(.025,.255,'Where V5 trails the tenth-place entry',fontsize=15,weight='bold')
t(.025,.217,'Pearson correlation and cosine distance account for 196 of the 308 rank points separating V5 from tenth place (63.6%).',fontsize=10.7)
ax=fig.add_axes([.025,.102,.95,.084])
ax.set_xlim(0,5);ax.set_ylim(0,1);ax.axis('off')
for i,(m,v) in enumerate(gap.most_common()):
    color=blue if i<2 else gray
    ax.text(i,.85,labels[m],fontsize=10.1,weight='bold')
    ax.barh(.51,.86*v/128,left=i,height=.12,color=color)
    ax.text(i,.065,str(v)+' points',color=color,fontsize=10.5,weight='bold')
t(.025,.045,'Rank points are the differences in metric ranks summed across structures on the same 76-entry leaderboard. The mean gap is 308 ÷ 14 = 22.0.',color=gray,fontsize=9.6)
t(.025,.012,'Source  /  Grand Challenge V4 and V5 evaluation files and Best Focus mock leaderboard, 02:34 PST',color=gray,fontsize=9.3)
export(fig,name)
with zipfile.ZipFile(out/'V5-Official-Comparison.zip','w',zipfile.ZIP_DEFLATED) as z:
    for p in [*paths,*out.glob(name+'.*'),out/'Best-Focus-V5-Official.png',out/'Best-Focus-V5-Official.csv',out/'Best-Focus-V5-Official.pdf']:z.write(p,p.name)
with zipfile.ZipFile(out/'V5-Official-Comparison.zip') as z: assert z.testzip() is None
print(counts,gap)
