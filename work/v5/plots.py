from holdout import paired as clean_pairs
"""Camera-ready V5 training curves plus official-metric proxies by study."""
from figstyle import *
import sys,statistics
sys.path.insert(0,str(root/'src'))
from report import summarize,direction
stages=['focus','whole','attention','quantized','structure','fiber']
titles=['Focal offsets','Whole image','Channel attention','Vector quantization','Nuclei and mitochondria','Actin and tubulin']
records=root/'records'
def head(fig,title,sub):
    t=fig.text
    t(.025,.966,'LIGHT MY CELLS 2     /     BEST FOCUS     /     V5',color=green,fontsize=10.5,weight='bold')
    t(.975,.966,'DEEPAK JAIN     /     16 DEC 2026',color=ink,fontsize=10.5,ha='right',weight='bold')
    fig.add_artist(Line2D([.025,.975],[.947,.947],transform=fig.transFigure,color=grid,lw=1.15))
    t(.025,.898,title,fontsize=21,weight='bold')
    t(.025,.86,sub,fontsize=10.7,color=gray)
def training():
    history=read(root/'history.json')
    fig,axes=plt.subplots(2,3,figsize=(13.5,9.5))
    head(fig,'Validation loss across six experiments','The dashed line shows the starting loss. The diamond marks the best checkpoint after training began. Four runs never beat their starting loss.')
    fig.subplots_adjust(left=.075,right=.97,bottom=.16,top=.739,wspace=.245,hspace=.71)
    with (out/'V5-Training-Steps.csv').open('w') as f:
        w=csv.writer(f)
        w.writerow(['Experiment','Training fields','Input planes','Step','Training loss','Validation loss','Starting loss','Learning rate','Elapsed seconds'])
        for ax,title,key in zip(axes.flat,titles,stages):
            h=history[key];cfg=h['cfg'];vals=h['history'];v=[z for z in vals if 'validation' in z]
            best=min(v,key=lambda z:z['validation'])
            for r in vals:w.writerow([key,len(cfg['train']),cfg['planes'],r['step'],r['train'],r.get('validation',''),best['start_loss'],r['lr'],r['elapsed']])
            style(ax)
            ax.plot([0]+[z['step'] for z in v],[best['start_loss']]+[z['validation'] for z in v],lw=1.7,color=blue,marker='o',ms=4)
            ax.axhline(best['start_loss'],color=gray,lw=.9,ls=(0,(4,3)))
            ax.scatter(best['step'],best['validation'],s=74,c=green,marker='D',edgecolor='white',zorder=5)
            ax.text(0,1.245,title,transform=ax.transAxes,fontsize=12.2,weight='bold')
            ax.text(0,1.095,f"Checkpoint   {best['validation']:.4f}   /   step {best['step']:,}",transform=ax.transAxes,fontsize=10.5,color=green,weight='bold')
            ax.set_xlabel('Optimizer step',labelpad=6)
            ax.margins(y=.16)
            ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
            if key in ['focus','quantized']:ax.set_ylabel('Validation loss',labelpad=6)
    fig.text(.025,.077,'The focal-offset experiment began from V4. Later experiments began from the best focal-offset checkpoint. Lower loss is better within a panel.',color=gray,fontsize=10)
    fig.text(.025,.038,'Whole-image validation uses a resized view. Other experiments use center crops. Study-balanced full-image comparisons determined the final blend.',color=gray,fontsize=10)
    export(fig,'V5-Validation')
    fig,axes=plt.subplots(2,3,figsize=(13.5,9.5))
    head(fig,'Training loss by optimizer step','Each point shows the mean training loss since the previous log entry. The experiments use different objectives, field samples and channel weights.')
    fig.subplots_adjust(left=.075,right=.97,bottom=.16,top=.739,wspace=.245,hspace=.71)
    for ax,title,key in zip(axes.flat,titles,stages):
        h=history[key];cfg=h['cfg'];vals=h['history']
        style(ax)
        ax.plot([z['step'] for z in vals],[z['train'] for z in vals],lw=1.55,color=blue)
        ax.text(0,1.245,title,transform=ax.transAxes,fontsize=12.2,weight='bold')
        ax.text(0,1.095,f"{len(cfg['train'])} fields   /   {cfg['planes']:,} planes   /   {cfg['steps']:,} steps",transform=ax.transAxes,fontsize=10.2,color=green,weight='bold')
        ax.set_xlabel('Optimizer step',labelpad=6)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
        if key in ['focus','quantized']:ax.set_ylabel('Training loss',labelpad=6)
    fig.text(.025,.066,'The first two observations summarize one and nine steps respectively. Subsequent observations average 90 or 100 steps. Vertical scales vary by panel.',color=gray,fontsize=10)
    export(fig,'V5-Training')
def paired():
    groups=['dev','check','fresh']
    files=[clean_pairs(g) for g in groups]
    labels={'SSIM':'Structural similarity','PCC':'Pearson correlation','MAE':'Mean absolute error','E_dist':'Euclidean distance','C_dist':'Cosine distance'}
    order=[c+'.'+m for c in ['nucleus','mitochondria','actin','tubulin'] for m in labels if c in ('nucleus','mitochondria') or m in ['PCC','SSIM']]
    with (out/'V5-Local-Metrics.csv').open('w') as f:
        w=csv.writer(f)
        w.writerow(['Study group','Subset','Intensity convention','Measure','Better','V3','V4','V5','Gain over V4 (+ better)','Fields','Studies','Planes','Studies improved vs V4'])
        for group,rr in zip(groups,files):
            for mode in ('all','primary','offset','dic','dic_far','bf','pc'):
                for key in ('scores','direct'):
                    v3,v4,v5=[summarize(rr[n],key,mode) for n in ('v3','v4','combo0')]
                    for k in order:
                        if k not in v4:continue
                        pairs=[(r,s) for r,s in zip(rr['v4'],rr['combo0']) if k in r[key] and summarize([r],key,mode)]
                        st={r['study'] for r,s in pairs}
                        wins=sum(sum((s[key][k]-r[key][k])*direction(k) for r,s in pairs if r['study']==i)>0 for i in st)
                        w.writerow([group,mode,key,k,'higher' if direction(k)>0 else 'lower',v3[k],v4[k],v5[k],(v5[k]-v4[k])*direction(k),len({r['field'] for r,s in pairs}),len(st),len(pairs),wins])
    fig=plt.figure(figsize=(13.6,9.6))
    head(fig,'V5 versus V4 on full microscope images','Each pair shows V4 → V5. Green indicates improvement and orange indicates a decline. Every study has equal weight for each measured channel.')
    ax=fig.add_axes([.025,.215,.95,.536]);ax.set_ylim(13.55,-.55);ax.set_xlim(0,100);ax.axis('off')
    for j,k in enumerate(order):
        ch,m=k.split('.')
        if j in (0,5,10,12):ax.text(0,j,ch.capitalize(),weight='bold',va='center',fontsize=10.5)
        ax.text(13,j,labels[m],fontsize=10.4,va='center')
        ax.text(30,j,'↑' if direction(k)>0 else '↓',ha='center',va='center',fontsize=11.5)
    for x,title,rr in zip((43,65.7,88.4),('Development','Comparison','Final local test'),files):
        a,b=[summarize(rr[m]) for m in ('v4','combo0')]
        wins=sum((b[k]-a[k])*direction(k)>0 for k in a)
        ax.text(x,-2.1,title,ha='center',fontsize=11.7,weight='bold')
        ax.text(x,-1.11,f"{wins}/{len(a)} better   ·   {len(rr['v4'])} planes",ha='center',fontsize=10,color=gray)
        print(title,wins,len(a),len(rr['v4']))
        for j,k in enumerate(order):
            positive=(b[k]-a[k])*direction(k)>0
            ax.add_patch(plt.Rectangle((x-11.1,j-.478),22.2,.956,fc='#dcf1ea' if positive else '#fce9db',ec='none'))
            fmt='.1f' if k.endswith('E_dist') else '.4f'
            ax.text(x,j,f'{a[k]:{fmt}} → {b[k]:{fmt}}',ha='center',va='center',color='#00594c' if positive else '#923d1b',fontsize=10.3)
    for y in [-.535,4.5,9.5,11.5,13.54]:ax.axhline(y,color=grid,lw=1.05)
    fig.text(.025,.155,'Arrows show the preferred direction. Measurements use percentile-normalized local images. Additional planes from the same field are correlated.',fontsize=10.3,color=gray)
    fig.text(.025,.108,'Only development fields were used to select the blend. The final test excludes Study 03 because V3 trained on it. The other eight studies use additional fields.',fontsize=10.3,color=gray)
    fig.text(.025,.061,'Grand Challenge uses separate test images. These values describe the local comparison and cannot be converted into official leaderboard ranks.',fontsize=10.3,color=gray)
    export(fig,'V5-Local-Comparison')
training()
paired()
