from figstyle import *
from results import load,src,names,measures,summary,collect,wins
import sys
palette=[blue,green,'#9457a5','#c76c26']
def header(title,sub):
 fig=plt.figure(figsize=(11.8,8.3))
 fig.text(.05,.95,'LIGHT MY CELLS 2    /    BEST FOCUS                                      DEEPAK JAIN     •     17 DEC 2026',fontsize=10,color=green,weight='bold')
 fig.text(.05,.887,title,fontsize=23,weight='bold')
 fig.text(.05,.842,sub,fontsize=11,color=gray)
 return fig
def line_chart(ax):
 ax.tick_params(length=0,pad=5,labelsize=9)
 ax.spines['left'].set_visible(False);ax.grid(axis='y',color=grid,lw=.65)
 ax.set_axisbelow(True)
def train():
 fig=header('Learning two corrections to V5','The V5 image models stayed fixed. Each new head learned how to adjust one fluorescence channel.')
 log=load(src/'corr-history.json')
 for j,c in enumerate(['mitochondria','actin']):
    ax=fig.add_axes([.085+j*.47,.555,.375,.18])
    line_chart(ax)
    ax.set_title(c.title()+'   /   training loss',loc='left',pad=14,weight='bold',fontsize=12)
    for model,col,txt in [('single',gray,'Single head'),('adaptive',green,'Mode-aware')]:
        a=np.array(log[c+'-'+model+'--1'])
        ax.plot(a[:,0],a[:,1],'-o',color=col,lw=2,ms=4,label=txt)
    ax.set_xlabel('Optimizer step')
    ax.legend(frameon=False,fontsize=8,ncol=2,loc='upper right')
 fig.text(.05,.395,'Which changes held up across studies?',fontsize=16,weight='bold')
 fig.text(.05,.358,'Mean change in sampled Pearson correlation when each study was held out of correction training.',color=gray)
 ax=fig.add_axes([.195,.135,.68,.178])
 vals=[load(src/p)['selection'] for p in ['frozen.json','candidate.json']]
 for j,(a,color,label) in enumerate(zip(vals,[red,green],['Balanced loss','Higher weight on correlation'])):
    xx=[next(q['oriented_gains'][0] for q in a if q['channel']==c and q['model']=='adaptive') for c in names]
    y=np.arange(4)[::-1]+(.155 if not j else -.155)
    ax.barh(y,xx,.24,color=color,label=label)
    for u,v in zip(xx,y):ax.text(u+(.00045 if u>=0 else -.00045),v,f'{u:+.4f}',ha='left' if u>=0 else 'right',va='center',fontsize=8,color=color)
 ax.set_yticks(np.arange(4)[::-1],labels=[s.title() for s in names])
 ax.set_xlim(-.040,.011);ax.axvline(0,color=ink,lw=.8)
 ax.spines[:].set_visible(False);ax.tick_params(length=0,pad=8);ax.set_xticks([])
 ax.legend(frameon=False,loc='upper center',bbox_to_anchor=(.5,-.04),ncol=2,fontsize=9)
 fig.text(.05,.034,'Five grouped folds  •  25 development studies  •  256 sampled windows per image  •  The two training losses have different scales.',fontsize=9,color=gray)
 export(fig,'V6-Training-Curves')
def report():
 rows=summary(collect(load(src/'test.json')))
 q=[r for r in rows if r['group']=='unseen' and r['normalization']=='float']
 get=lambda c,m:next(r for r in q if r['channel']==c and r['metric']==m)
 n,t,l=wins([r for r in q if r['mock14']])
 fig=header('V6 on eight unseen studies',f'Of the 14 measures on the mock leaderboard, {n} improved locally, {l} declined and {t} were unchanged.')
 ax=fig.add_axes([.055,.485,.89,.295]);ax.axis('off')
 for x,txt in zip([0,.23,.37,.5,.65,.82],['Structure','Studies','V5 PCC','V6 PCC','Change','Gap to 0.90']):
    ax.text(x,.9,txt,fontsize=10,color=gray,weight='bold')
 for i,c in enumerate(names):
    r=get(c,'PCC');y=.712-i*.189
    ax.axhline(y+.107,lw=.8,color=grid)
    for j,(x,tx) in enumerate(zip([0,.23,.37,.5,.65,.82],[c.title(),r['studies'],f"{r['V5']:.4f}",f"{r['V6']:.4f}",f"{r['gain']:+.4f}" if r['gain'] else '0',f"{.9-r['V6']:.4f}"])):
        col=(green if r['gain']>0 else red if r['gain']<0 else gray) if j==4 else ink
        ax.text(x,y,tx,va='center',fontsize=12,weight='bold' if j in (0,3) else 'normal',color=col)
 fig.text(.055,.464,'Metric changes by structure',fontsize=15,weight='bold')
 fig.text(.055,.43,'Green indicates improvement. Error reductions are positive. Dots mark the 14 mock measures.',color=gray)
 ax=fig.add_axes([.055,.159,.89,.235]);ax.axis('off')
 for j,title in enumerate(['Correlation','Similarity','Mean abs. error','Euclidean dist.','Cosine dist.']):
    ax.text(.275+.158*j,.9,title,ha='center',fontsize=9,weight='bold',color=gray)
 for i,c in enumerate(names):
    y=.708-.19*i
    ax.text(0,y,c.title(),va='center',fontsize=10,weight='bold')
    for j,m in enumerate(measures):
        r=get(c,m);v=r['gain'];x=.275+.158*j
        col=green if v>0 else red if v<0 else gray
        ax.add_patch(plt.Rectangle((x-.076,y-.082),.152,.164,facecolor=col,alpha=.09))
        txt=('0' if not v else f'{v:+.3f}' if j==3 else f'{v:+.5f}')
        ax.text(x,y,txt,ha='center',va='center',fontsize=10,color=col)
        if r['mock14']:ax.text(x-.067,y,'•',ha='center',va='center',color=col)
 fig.text(.055,.118,'Official mock history     V3   #52   /   50.6         V4   #46   /   44.2         V5   #32   /   37.1         V6   unsubmitted',fontsize=10.5,weight='bold')
 fig.text(.055,.074,'Ranks and mean positions use the same 76-entry snapshot. The local results above cannot predict an official rank.',color=gray,fontsize=9)
 fig.text(.055,.046,'Local protocol   •   Study-weighted means   •   Independent float normalization   •   7 × 7 SSIM approximation   •   One field per study',color=gray,fontsize=9)
 export(fig,'V6-Full-Image-Results')
if __name__=='__main__':
 if 'training' in sys.argv:train()
 else:report()
