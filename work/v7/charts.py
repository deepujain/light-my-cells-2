from figstyle import *
from matplotlib.patches import Rectangle
import sys
C=['nucleus','mitochondria','actin','tubulin']
order=['nucleus','mitochondria','tubulin','actin']
def get(name):return list(csv.DictReader((out/('V7-'+name+'.csv')).open()))
def canvas(title,subtitle):
 fig=plt.figure(figsize=(11.7,8.25))
 fig.text(.06,.944,'LIGHT MY CELLS 2    /    BEST FOCUS                                         DEEPAK JAIN     •     17 DEC 2026',color=green,weight='bold')
 fig.text(.06,.871,title,weight='bold',size=22)
 fig.text(.06,.824,subtitle,color=gray,size=11)
 return fig
def learn():
 rows=[]
 for model in ('paired','direct'):
    for d in read(model+'.json'):
        rows.append(dict(model=model,step=d['step'],training_loss=d['loss'],validation_loss=d['val'],**dict(zip(order,d['pcc']))))
 with (out/'V7-Learning.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
 fig=canvas('What did the sharp image teach the model?','The same 400 training steps ran twice. One run added guidance from a sharper view of the same field.')
 for j,title in enumerate(['Training loss','Validation loss']):
    ax=fig.add_axes([.097+.466*j,.558,.36,.181]);style(ax)
    ax.set_title(title,loc='left',fontsize=12,weight='bold',pad=10)
    for branch,col,label in [('direct',gray,'Direct'),('paired',green,'Sharp teacher')]:
        q=[r for r in rows if r['model']==branch and (j or r['step'])]
        ax.plot([r['step'] for r in q],[r[['training_loss','validation_loss'][j]] for r in q],color=col,label=label,lw=1.9,marker='o',ms=3.6,ls='--' if branch=='direct' else '-')
    if j:ax.axhline(rows[0]['validation_loss'],color=red,lw=1,ls=':')
    ax.set_xlabel('Optimizer step',fontsize=9)
    if not j:ax.legend(frameon=False,ncol=2,fontsize=8,loc='upper right')
 fig.text(.06,.401,'Standalone models on defocused images',fontsize=15,weight='bold')
 fig.text(.06,.363,'Study-weighted Pearson correlation on the unseen studies, before combining predictions with V6.',color=gray)
 a=get('Teacher-Test')
 ax=fig.add_axes([.06,.108,.88,.23]);ax.axis('off')
 for j,txt in enumerate(['Structure','Studies','Direct','Sharp teacher','Difference']):
    ax.text([0,.25,.4,.57,.80][j],.88,txt,weight='bold',fontsize=10,color=gray)
 for i,c in enumerate(C):
    q=[r for r in a if r['group']=='unseen' and r['channel']==c and int(r['offset'])>0]
    studies=sorted({r['study'] for r in q})
    x,y=np.mean([np.mean([[float(r[k]) for k in ('direct','paired')] for r in q if r['study']==s],axis=0) for s in studies],axis=0)
    ax.axhline(.795-i*.20,color=grid,lw=.7)
    for j,txt in enumerate([c.title(),len(studies),f'{x:.4f}',f'{y:.4f}',f'{y-x:+.4f}']):
        ax.text([0,.25,.4,.57,.80][j],.655-i*.20,txt,fontsize=11,weight='bold' if j in [0,4] else 'normal',color=ink if j<4 else green if y>x else red)
 fig.text(.06,.061,'Validation used two crops per study. Both runs finished above the starting loss. The table uses full images and a different metric.',fontsize=9,color=gray)
 fig.text(.06,.031,'Training loss shows the direct image term averaged since the previous point. The first update is shown separately.',fontsize=9,color=gray)
 export(fig,'V7-Training')
def compare():
 rows=get('Comparison')
 def row(c,m='PCC',g='unseen'):return next(r for r in rows if r['channel']==c and r['group']==g and r['metric']==m and r['convention']=='float')
 fig=canvas('V7 improves actin and tubulin correlation','Full-resolution results on eight studies held out of model training. The dotted line marks the 0.90 research target.')
 ax=fig.add_axes([.185,.48,.721,.282])
 for i,c in enumerate(C):
    r=row(c);y=3-i
    a,b,d=[float(r[v]) for v in ['V5','V6','V7']]
    ax.hlines(y,min(b,d),max(b,d),color=green,lw=2.6)
    ax.scatter(b,y,s=53,facecolor='white',edgecolor=gray,lw=1.6,zorder=3)
    ax.scatter(d,y,s=20 if b==d else 51,color=green,zorder=4)
    ax.text(d+.009,y,f'{d:.4f}',va='center',weight='bold',fontsize=10)
 ax.set_ylim(-.46,3.46);ax.set_xlim(.5,.94);ax.set_yticks([3,2,1,0],labels=[c.title() for c in C]);ax.spines[:].set_visible(False)
 ax.set_xticks([.5,.6,.7,.8,.9]);ax.tick_params(length=0,pad=7);ax.axvline(.9,ls=':',color=red);ax.grid(axis='x',color=grid,lw=.6);ax.set_axisbelow(True)
 ax.legend(handles=[Line2D([],[],color=gray,marker='o',markerfacecolor='white',lw=0,label='V6'),Line2D([],[],color=green,marker='o',lw=0,label='V7')],loc='upper center',bbox_to_anchor=(.48,-.11),frameon=False,ncol=2,fontsize=10)
 fig.text(.06,.351,'How the two changed structures performed',weight='bold',fontsize=14)
 ax=fig.add_axes([.06,.107,.88,.209]);ax.axis('off')
 for j,t in enumerate(['Measure','V5','V6','V7','Change vs V6','Studies improved']):ax.text([0,.23,.35,.47,.59,.81][j],.92,t,weight='bold',color=gray,fontsize=9)
 for i,(c,m) in enumerate([('actin','PCC'),('actin','SSIM'),('tubulin','PCC'),('tubulin','SSIM')]):
    r=row(c,m);a,b,d=[float(r[v]) for v in ['V5','V6','V7']]
    ax.axhline(.83-i*.2,color=grid,lw=.7)
    for j,t in enumerate([c.title()+' '+m,f'{a:.4f}',f'{b:.4f}',f'{d:.4f}',f'{d-b:+.4f}',r['better_studies']+' of '+r['studies']]):
        ax.text([0,.23,.35,.47,.59,.81][j],.694-i*.2,t,fontsize=10,color=ink if j!=4 else green if d>b else red,weight='bold' if j in [0,3] else 'normal')
 fig.text(.06,.057,'PCC measures correlation. SSIM measures structural similarity. Higher is better for both. Actin SSIM declined in three of five studies.',size=9,color=gray)
 fig.text(.06,.028,'Local estimates  •  One field per study  •  Floating-point percentile normalization  •  V7 has no official score',size=9,color=gray)
 export(fig,'V7-Results')
if __name__=='__main__':learn();compare()
