"""Summarize paired measurements with the study as the unit of replication."""
import csv,json,hashlib
from pathlib import Path
import numpy as np
base=Path(__file__).resolve().parent
out=base.parents[1]/'outputs'
src=base/'src'
def load(p):return json.loads(p.read_text())
names=['nucleus','mitochondria','actin','tubulin']
measures=['PCC','SSIM','MAE','E_dist','C_dist']
def save(name,rows):
 with (out/f'V6-{name}.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]))
    w.writeheader();w.writerows(rows)
def training():
 curves=[];screen=[]
 for run,title in [('final','Balanced'),('corr','Correlation weighted')]:
    for k,values in load(src/(run+'-history.json')).items():
        c,model,fold=k.split('-',2)
        for step,loss,pcc,ssim,mae,rms,cos in values:
            curves.append(dict(run=title,channel=c,head=model,excluded_fold=fold if fold!='-1' else 'none',step=step,loss=loss,PCC=pcc,SSIM=ssim,MAE=mae,RMSE=rms,C_dist=cos))
    for a in load(src/('candidate.json' if run=='corr' else 'frozen.json'))['selection']:
        screen.append(dict(run=title,channel=a['channel'],head=a['model'],studies=len(a['studies']),**dict(zip(['gain_'+m for m in ['PCC','SSIM','MAE','RMSE','C_dist']],a['oriented_gains'])),minimum_leave_one_out_utility=a['loo_min'],eligible=a['eligible']))
 save('Training',curves);save('Fold-Comparison',screen)
def collect(test):
 data=[]
 tag=hashlib.sha256((src/'candidate.json').read_bytes()).hexdigest()
 for r in test:
    pair=load(src/'paired'/(r['key']+'.json'))
    assert pair['frozen']==tag
    assert set(pair['scores'])==set(r['targets'])
    for c,vals in pair['scores'].items():
        for scale in ('float','legacy'):
            for m in measures:
                a,b=[vals[v][scale][m] for v in ['V5','V6']]
                assert np.isfinite([a,b]).all()
                data.append(dict(part=r['part'],study=r['study'],field=r['field'],plane=r['key'],mode=r['mode'],offset=r['offset'],normalization=scale,channel=c,metric=m,mock14=int(c in names[:2] or m in measures[:2]),V5=a,V6=b,gain=(b-a)*(1 if m in measures[:2] else -1)))
 return data
def summary(data):
 rng=np.random.default_rng(510)
 rows=[]
 groups=['unseen','familiar','dic','pc','bf','in focus','defocused']
 for group in groups:
    def keep(r):
        if group in ('unseen','familiar'):return r['part']==group
        if r['part']!='unseen':return False
        return r['mode']==group or group==('in focus' if r['offset']==0 else 'defocused')
    for scale in ['float','legacy']:
        for c in names:
            for m in measures:
                q=[r for r in data if r['normalization']==scale and r['channel']==c and r['metric']==m and keep(r)]
                if not q:continue
                studies=sorted({r['study'] for r in q})
                x=np.array([np.mean([[r['V5'],r['V6'],r['gain']] for r in q if r['study']==s],axis=0) for s in studies])
                a,b,g=x.mean(0)
                n=len(studies)
                extra=['']*4
                if n>=2:
                    d=x[:,2]
                    loo=(d.sum()-d)/(n-1)
                    boot=rng.choice(d,size=(10000,n)).mean(1)
                    extra=[*np.percentile(boot,[2.5,97.5]),min(loo),max(loo)]
                rows.append(dict(group=group,normalization=scale,channel=c,metric=m,mock14=q[0]['mock14'],studies=n,planes=len(q),V5=a,V6=b,gain=g,studies_better=int(sum(x[:,2]>0)),bootstrap_low=extra[0],bootstrap_high=extra[1],loo_min=extra[2],loo_max=extra[3]))
 return rows
def wins(rows):
 return tuple(sum(int(np.sign(r['gain']))==s for r in rows) for s in (1,0,-1))
if __name__=='__main__':
 training()
 test=load(src/'test.json')
 assert test==load(src/'audit.json')['heldout']
 data=collect(test);rows=summary(data)
 save('Per-Plane',data);save('Study-Comparison',rows)
 for scale in ['float','legacy']:
    for group in ('unseen','familiar','dic','in focus','defocused'):
        q=[r for r in rows if r['normalization']==scale and r['group']==group]
        print(group,scale,wins([r for r in q if r['mock14']]),wins(q))
        if group=='unseen' and scale=='float':
            for r in q:print(r['channel'],r['metric'],r['studies'],round(r['V5'],6),round(r['V6'],6),round(r['gain'],6),r['studies_better'])
