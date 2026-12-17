from figstyle import *
from scipy.stats import rankdata
labels={'SSIM':'Structural similarity','PCC':'Pearson correlation','MAE':'Mean absolute error','E_dist':'Euclidean distance','C_dist':'Cosine distance'}
order=[ch+'.'+m for ch in ['nucleus','mitochondria','actin','tubulin'] for m in labels if ch in ['nucleus','mitochondria'] or m in ['PCC','SSIM']]
names=['baseline','stage1','stage2','stage3','scale','detail','tuned']
variants=['V3','A','B','C','D','E','V4']
def header(fig,headline,sub):
    t=fig.text
    t(.025,.97,'LIGHT MY CELLS 2     /     BEST FOCUS     /     LOCAL EVALUATION',weight='bold',color=green,fontsize=10)
    t(.975,.97,'DEEPAK JAIN     /     16 DEC 2026',ha='right',weight='bold',fontsize=10)
    fig.add_artist(Line2D([.025,.975],[.947,.947],transform=fig.transFigure,color=grid,lw=1.15))
    t(.025,.89,headline,weight='bold',fontsize=21)
    t(.025,.85,sub,fontsize=11,color=gray)
def devrank():
    runs=[read(root/n/'dev/summary.json') for n in names]
    assert all([r['digest'] for r in x['rows']]==[r['digest'] for r in runs[0]['rows']] for x in runs)
    mat=np.array([[x['metrics'][k] for x in runs] for k in order])
    ranks=rankdata(mat*np.array([-1 if k.endswith(('SSIM','PCC')) else 1 for k in order])[:,None],axis=1)
    print(ranks.mean(0))
    with (out/'V4-Development-Ranks.csv').open('w') as f:
        w=csv.writer(f)
        w.writerow(['Metric']+[n+' value' for n in names]+[n+' local rank' for n in names])
        for k,vals,r in zip(order,mat,ranks):w.writerow([k,*vals,*r])
        w.writerow(['Mean rank']+['']*7+list(ranks.mean(0)))
    fig=plt.figure(figsize=(11.75,9.1))
    header(fig,'V4 ranked first among seven local models','Each column uses the same 30 full images from seven development studies. Lower ranks are better.')
    ax=fig.add_axes([.369,.225,.606,.55])
    ax.set_xlim(-.5,6.5);ax.set_ylim(13.5,-.5);ax.axis('off')
    for j,(name,r) in enumerate(zip(variants,ranks.mean(0))):
        c=green if name=='V4' else blue if name=='V3' else ink
        ax.text(j,-1.0,name,ha='center',weight='bold',fontsize=12,color=c)
        ax.text(j,14.55,f'{r:.2f}',ha='center',weight='bold',fontsize=13,color=c)
    ax.text(-4.44,14.55,'Mean position among seven',fontsize=11,weight='bold')
    for i,(k,vs,rs) in enumerate(zip(order,mat,ranks)):
        ch,m=k.split('.')
        if i in [0,5,10,12]:ax.text(-4.44,i,ch.capitalize(),va='center',weight='bold',fontsize=10)
        ax.text(-2.95,i,labels[m],va='center',fontsize=10)
        ax.text(-.66,i,'↑' if m in ['PCC','SSIM'] else '↓',va='center',ha='right',weight='bold',fontsize=12)
        for j,(v,r) in enumerate(zip(vs,rs)):
            fc=['#007c68','#abe2d5','#d5efe8','#edf3f5','#f7eee8','#f7ddca','#f6c5a7'][int(r-1)]
            ax.add_patch(plt.Rectangle((j-.49,i-.48),.98,.96,color=fc,ec='none'))
            ax.text(j,i,f'{v:.1f}' if m=='E_dist' else f'{v:.4f}',va='center',ha='center',fontsize=10.3,color='white' if r==1 else ink,weight='bold' if r==1 else 'normal')
    for j in (4.5,9.5,11.5,13.56):ax.axhline(j,xmin=-.562,xmax=1,color=grid,lw=1.5,clip_on=False)
    fig.text(.025,.125,'Dark green marks the best value in each row. Arrows show whether higher or lower values are better.',fontsize=10.4)
    fig.text(.025,.086,'A   Multi-scale       B   More fields       C   Lighting variation       D   Contrast features       E   Fine detail       V4   C with calibration',fontsize=9.6,weight='bold')
    fig.text(.025,.037,'These ranks depend on the seven models compared here. Only Grand Challenge can compute an official rank on the hidden images.',color=gray,fontsize=10)
    export(fig,'V4-Development-Ranks')
if __name__=='__main__':devrank()
