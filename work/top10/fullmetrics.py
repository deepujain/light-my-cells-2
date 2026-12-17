from devrank import *
import statistics as stats
from collections import defaultdict
def calc(pairs):
    z=defaultdict(list)
    for x,y in pairs:
        assert x['digest']==y['digest'] and x['metrics'].keys()==y['metrics'].keys()
        for k,v in x['metrics'].items():z[k].append((v,y['metrics'][k],x['study']))
    report={}
    for k,data in z.items():
        sign=1 if k.endswith(('SSIM','PCC')) else -1
        a,b=[stats.mean(x[i] for x in data) for i in (0,1)]
        studies={x[2] for x in data}
        wins=sum(sum(sign*(y-x) for x,y,s in data if s==st)>0 for st in studies)
        report[k]=(a,b,sign*(b-a),len(data),wins,len(studies))
    return report
count=lambda r:sum(a[2]>0 for a in r.values())
reports={}
with (out/'V4-Full-Image-Metrics.csv').open('w') as f:
    w=csv.writer(f)
    w.writerow(['Comparison','Subset','Metric','Better','V3','V4','Gain (+ is better)','Fields','Studies improved','Studies'])
    for g in ['dev','check','new']:
        b,v=[read(root/n/g/'summary.json') for n in ['baseline','tuned']]
        assert v['config']==read(root/'frozen-v4.json')
        pairs=list(zip(b['rows'],v['rows'],strict=True))
        reports[g]=calc(pairs)
        subset={'all':reports[g]}
        for tag in ['mode','study']:
            for q in sorted({x[tag] for x,y in pairs}):
                subset[tag+' '+q]=calc([(x,y) for x,y in pairs if x[tag]==q])
                if tag=='study':subset['omit '+q]=calc([(x,y) for x,y in pairs if x[tag]!=q])
        print(g,[(a,count(r),len(r)) for a,r in subset.items() if not a.startswith('study')])
        for sub,r in subset.items():
            for k in order:
                if k in r:w.writerow([g,sub,k,'higher' if k.endswith(('PCC','SSIM')) else 'lower',*r[k]])
r=reports['new']
fig=plt.figure(figsize=(12.5,9.5))
header(fig,f'V4 improved {count(r)} of 14 measures on the final local set','24 full images across eight studies   /   Same input for both models   /   Only measured channels contribute')
ax=fig.add_axes([.02,.246,.965,.523])
ax.set_ylim(13.5,-.5);ax.set_xlim(0,100);ax.axis('off')
for x,t in [(0,'Structure'),(14,'Measurement'),(39,'Fields'),(47,'V3'),(56,'V4'),(72,'Change'),(92,'Studies won')]:
    ax.text(x,-1.16,t,weight='bold',ha='left' if x<39 else 'center',color=blue if t=='V3' else green if t=='V4' else ink,fontsize=10.7)
for y in [-.54,4.5,9.5,11.5,13.53]:ax.axhline(y,color=grid,lw=1.1)
for j,k in enumerate(order):
    a,b,d,n,w,s=r[k]
    ch,m=k.split('.')
    if j in (0,5,10,12):ax.text(0,j,ch.capitalize(),weight='bold',va='center',fontsize=10)
    ax.text(14,j,labels[m],va='center',fontsize=10.2)
    high=m in ['SSIM','PCC']
    ax.text(34,j,'↑' if high else '↓',va='center',fontsize=11)
    for x,v,c in [(39,str(n),gray),(47,f'{a:.4f}' if m!='E_dist' else f'{a:.1f}',blue),(56,f'{b:.4f}' if m!='E_dist' else f'{b:.1f}',ink),(92,f'{w} / {s}',ink)]:
        ax.text(x,j,v,ha='center',va='center',fontsize=10.3,color=c)
    val=(b-a) if high else (b-a)/a*100
    extent=val*(36 if high else -.18)
    col=green if d>0 else red
    ax.plot([65,65],[j-.49,j+.49],lw=.85,c='#96a8b0')
    ax.barh(j,extent,left=65,height=.48,color=col)
    ax.text(76.3,j,f'{val:+.3f}' if high else f'{val:+.1f}%',va='center',color=col,weight='bold',fontsize=10)
fig.text(.021,.185,'Green bars point right for improvement. Orange points left for decline. Studies won counts studies with a better average.',fontsize=10.3)
fig.text(.021,.149,'Similarity and correlation show absolute change. Errors and distances show percentage change from V3 on a separate scale.',fontsize=10.3)
fig.text(.021,.094,'Local comparison only',fontsize=11,weight='bold')
fig.text(.021,.058,'The models use matched 12-bit inputs. Seven studies were new. Study 20 appeared in an earlier V3 experiment at another focus setting.',fontsize=10,color=gray)
fig.text(.021,.026,'The local scorer normalizes intensity per image. Its values cannot be converted to an official hidden-set score.',fontsize=10,color=gray)
export(fig,'V4-Full-Image-Metrics')
