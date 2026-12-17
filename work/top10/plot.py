from figstyle import *
data=read(root/'history.json')
names=[n for n in ['stage1','stage2','stage3','scale','detail','fusion'] if n in data and any('validation' in row for row in data[n]['history'])]
with (out/'A100-Step-History.csv').open('w') as f:
    w=csv.writer(f)
    w.writerow(['Run','Fields','Steps planned','Step','Training loss','Validation loss','V3 validation reference','Learning rate','Elapsed training seconds'])
    for name in ['warm']+names:
        d=data[name];cfg=d['cfg']
        for r in d['history']:
            w.writerow([name,len(cfg['train']),cfg['steps'],r['step'],r['train'],r.get('validation',''),r.get('baseline',''),r['lr'],r['seconds']])
n=len(names)
fig,axs=plt.subplots(2,n,figsize=(max(11.8,n*4.25),8.25),squeeze=False)
fig.subplots_adjust(left=.067,right=.977,top=.697,bottom=.184,hspace=.47,wspace=.23)
fig.text(.015,.967,'LIGHT MY CELLS 2     /     BEST FOCUS',fontsize=10.5,color=green,fontweight='bold')
fig.text(.977,.967,'DEEPAK JAIN     /     16 DEC 2026',fontsize=10.5,color=ink,fontweight='bold',ha='right')
fig.add_artist(Line2D([.015,.977],[.944,.944],transform=fig.transFigure,color=grid,lw=1.25))
fig.text(.015,.879,'V4   /   Fluorescence prediction across training stages',fontsize=22,fontweight='bold')
fig.text(.015,.831,'Each stage has its own step count. Lower loss is better. The diamond marks the checkpoint with the lowest validation loss.',fontsize=11,color=gray)
labels={'stage1':'Multi-scale training','stage2':'Expanded dataset','stage3':'Lighting variation','scale':'Contrast features','detail':'Fine detail','fusion':'Fusion'}
for j,name in enumerate(names):
    d=data[name];cfg=d['cfg']
    steps=cfg['steps']
    rows=d['history']
    tr=[r for r in rows if r['step']>=100]
    val=[r for r in rows if 'validation' in r]
    best=min(val,key=lambda r:r['validation'])
    for ax in axs[:,j]:
        style(ax)
        ax.set_xlim(-.025*steps,steps*1.025)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4,integer=True))
        ax.tick_params(labelsize=9.5)
    a,b=axs[:,j]
    a.text(-.01,1.265,chr(65+j)+'    '+labels[name],transform=a.transAxes,fontsize=12.3,fontweight='bold')
    a.text(-.01,1.115,f"{len(cfg['train'])} fields   /   {cfg['patch']} × {cfg['patch']} px crops",transform=a.transAxes,fontsize=10,color=gray)
    a.plot([r['step'] for r in tr],[r['train'] for r in tr],color=blue,lw=1.5)
    a.set_ylabel('Training loss' if j==0 else '',color=blue,fontsize=11,fontweight='bold')
    a.yaxis.set_major_locator(MaxNLocator(nbins=5))
    b.set_ylabel('Validation loss' if j==0 else '',color=red,fontsize=11,fontweight='bold')
    b.plot([r['step'] for r in val],[r['validation'] for r in val],color=red,lw=1.6,marker='o',ms=3.7)
    b.axhline(y=best['baseline'],color=gray,ls=(0,(4,3)),lw=1.2)
    b.set_ylim(min(.24,min(r['validation'] for k in names for r in data[k]['history'] if 'validation' in r)-.013),max(.375,max(r['validation'] for k in names for r in data[k]['history'] if 'validation' in r)+.004))
    box=dict(fc='white',ec='none',pad=1.35)
    b.text(.025,best['baseline']+.006,f"V3 reference   {best['baseline']:.3f}",color=gray,transform=b.get_yaxis_transform(),fontsize=9.8,bbox=box)
    b.scatter([best['step']],[best['validation']],s=66,marker='D',color=green,edgecolor='white',zorder=4)
    b.text(.0,1.075,f"Best   {best['validation']:.4f}   /   step {best['step']:,}",color=green,fontsize=10.7,transform=b.transAxes,weight='bold')
    b.set_xlabel('Optimizer step',fontsize=10.5,labelpad=7)
fig.add_artist(Line2D([.015,.977],[.088,.088],transform=fig.transFigure,color=grid,lw=1.15))
fig.text(.015,.05,'Validation uses fixed center crops from 21 images across seven studies. The dashed line shows the V3 backbone with its intensity calibration, before output smoothing.',fontsize=9.5,color=gray)
fig.text(.015,.017,'Training objectives and scales vary. Validation uses one fixed measure. V4 uses the checkpoint from panel C at step 1,000 with per-channel intensity calibration.',fontsize=9.5,color=gray)
export(fig,'A100-Training-Curves')
