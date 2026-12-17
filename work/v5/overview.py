from holdout import paired as clean_pairs
from figstyle import *
import sys
sys.path.insert(0,'src')
from report import summarize,direction
rows=[clean_pairs(k) for k in ('check','fresh')]
a,b=[summarize([r for group in rows for r in group[k]]) for k in ('v4','combo0')]
study={r['Metric']:r for r in csv.DictReader(open(out/'V5-Study-Sensitivity.csv')) if r['Group']=='combined' and r['Subset']=='all'}
official=list(csv.DictReader(open(out/'Best-Focus-V4-Official.csv')))
fig=plt.figure(figsize=(13.4,9.6))
t=fig.text
t(.03,.954,'LIGHT MY CELLS 2    /    BEST FOCUS     •     V5',color=green,weight='bold',fontsize=11)
t(.97,.954,'DEEPAK JAIN     /     16 DEC 2026',ha='right',weight='bold',fontsize=11)
t(.03,.883,'V5 improved all four correlations but lost structural detail',weight='bold',fontsize=21)
t(.03,.831,'Local results across 99 fields in 21 studies. The last two columns show official ranks from the 75-entry mock leaderboard.',color=gray,fontsize=11)
ax=fig.add_axes([.028,.197,.944,.567])
ax.set_xlim(0,100);ax.set_ylim(13.55,-.55);ax.axis('off')
for x,label in [(0,'Structure'),(14,'Measure'),(32,'V4 local'),(43,'V5 local'),(60,'Studies improved'),(80,'V4 rank'),(94,'10th entry')]:
    ax.text(x,-1.18,label,ha='left' if x<25 else 'center',weight='bold',fontsize=10.8,color=ink if x<75 else blue)
ax.axvline(73,color=grid,lw=1)
for j,row in enumerate(official):
    k=row['Metric']
    ch,m=k.split('.')
    n=int(study[k]['Studies']); win=int(study[k]['Better studies'])
    if j in (0,5,10,12):ax.text(0,j,ch.capitalize(),va='center',weight='bold')
    sign=direction(k)
    col=green if sign*(b[k]-a[k])>0 else red
    ax.text(14,j,{'SSIM':'SSIM','PCC':'Pearson r','MAE':'MAE','E_dist':'Euclidean','C_dist':'Cosine'}[m]+(' ↑' if sign>0 else ' ↓'),va='center')
    fmt='.1f' if m=='E_dist' else '.4f'
    for x,v,c in ((32,a[k],ink),(43,b[k],col)):
        ax.text(x,j,format(v,fmt),va='center',ha='center',color=c,weight='bold' if x==43 else 'normal')
    ax.barh(j,13,left=51,height=.39,color='#e5ecf0')
    ax.barh(j,13*win/n,left=51,height=.39,color=col)
    ax.text(70,j,f'{win}/{n}',ha='right',va='center',fontsize=10)
    for x,colname in ((80,'V4 rank'),(94,'Tenth rank')):
        ax.text(x,j,f"{float(row[colname]):g}",ha='center',va='center',color=blue,fontsize=11)
for j in (-.53,4.5,9.5,11.5,13.53):ax.axhline(j,color=grid,lw=1)
t(.03,.143,'Arrows indicate the preferred direction. Each study contributes equally where labels exist. Green shows gains and orange shows declines.',color=gray,fontsize=10.2)
t(.03,.099,'Local values use percentile normalization. SSIM measures structural similarity. MAE is mean absolute error. Euclidean and cosine are distances.',color=gray,fontsize=10.2)
t(.03,.044,'Official mean position     /     V4   43.6     •     10th entry   15.1     •     V5   unscored',color=blue,weight='bold',fontsize=11)
export(fig,'V5-Overview')
