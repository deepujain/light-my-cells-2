from select7 import *
import csv,time
from scoring import keys,score,mock,cosine
def wait_file(p):
 for _ in range(400):
    if p.exists():return
    time.sleep(2)
 raise TimeoutError(p)
def save(rows,name):
 with open('../../outputs/V7-'+name+'.csv','w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
def compare():
 wait_file(Path('frozen.json'))
 spec=json.load(open('frozen.json'));branch=spec['branch']
 assert hashlib.sha256(Path(branch+'-last.pt').read_bytes()).hexdigest()==spec['sha256']
 assert spec['channels']==CHANNELS
 split=json.load(open('split.json'))
 rows=[];ablation=[]
 dest=Path('metrics');dest.mkdir(exist_ok=True)
 for group in ['unseen','familiar']:
    for r in split[group]:
        k=r['key']
        for name in ['direct','paired']:wait_file(Path('native')/name/(k+'.npy'))
        path=dest/(k+'.json')
        v=inputs(r)
        scores=json.load(open(root/'paired'/(k+'.json')))['scores']
        for c in r['targets']:
            ix=CHANNELS.index(c); w,e=spec['settings'][ix]
            a=source(r,c)
            out=mix(v['V6'][ix],v[branch][ix],w,e)
            item=scores[c]
            item['V7']=score(a,out) if w else item['V6']
            # Pearson correlation of each stand-alone branch. Quantize as in deployment.
            y=a.astype('float64');y-=y.mean()
            raw={}
            for name in ['paired','direct']:
                x=np.rint(v[name][ix]*65535).astype('float64')
                raw[name]=cosine(x-x.mean(),y)
            ablation.append(dict(group=group,study=r['study'],plane=k,offset=r['offset'],channel=c,**raw))
            for conv in ['float','legacy']:
                for m in keys:
                    rows.append(dict(group=group,study=r['study'],plane=k,mode=r['mode'],offset=r['offset'],channel=c,metric=m,mock=int(c+'.'+m in mock),convention=conv,**{v:item[v][conv][m] for v in ('V5','V6','V7')}))
        path.write_text(json.dumps(scores,allow_nan=False))
        print(k,flush=True)
 save(rows,'Fields');save(ablation,'Teacher-Test')
 summary=[]
 for group in ['unseen','familiar','sharp','blurred','dic']:
    for conv in ['float','legacy']:
        for c in CHANNELS:
            for m in keys:
                q=[r for r in rows if r['convention']==conv and r['channel']==c and r['metric']==m and (group==r['group'] or (r['group']=='unseen' and (group==('sharp' if r['offset']==0 else 'blurred') or group=='dic'==r['mode'])))]
                if not q:continue
                ids=sorted(set(r['study'] for r in q))
                v=np.stack([np.mean([[r[z] for z in ['V5','V6','V7']] for r in q if r['study']==s],0) for s in ids])
                direction=1 if m in ['PCC','SSIM'] else -1
                gain=(v[:,2]-v[:,1])*direction
                loo=(gain.sum()-gain)/(len(ids)-1) if len(ids)>1 else [None]
                summary.append(dict(group=group,convention=conv,channel=c,metric=m,mock=q[0]['mock'],studies=len(ids),V5=v[:,0].mean(),V6=v[:,1].mean(),V7=v[:,2].mean(),gain_vs_V6=gain.mean(),gain_vs_V5=(v[:,2]-v[:,0]).mean()*direction,better_studies=int(sum(gain>0)),worst_loo=min(loo)))
 save(summary,'Comparison')
 for r in summary:
    if r['group']=='unseen' and r['convention']=='float' and r['metric']=='PCC':print(r)
 for group in ['unseen','familiar','sharp','blurred','dic']:
    for conv in ['float','legacy']:
        q=[r for r in summary if r['group']==group and r['convention']==conv and r['mock']]
        print(group,conv,[[sum(np.sign(r['gain_vs_'+version])==s for r in q) for s in (1,0,-1)] for version in ('V5','V6')])
if __name__=='__main__':compare()
