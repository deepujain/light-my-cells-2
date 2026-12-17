"""Full-resolution, study-separated model comparison. Never trains on evaluation fields."""
import sys,os,hashlib,json,time,argparse,math,zipfile,io
from pathlib import Path
import numpy as np,torch,tifffile
from net import Scope
from scale_net import ScaleNet
from learn import load,device
from download import DEV,CHECK,FRESH,TRAIN
from runtime import CHANNELS,scale
from score import metrics,aggregate
import base_infer
from sample import member,directory
from concurrent.futures import ThreadPoolExecutor
WORK=Path('../..')
def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
def fields(group):
    if group=='new':
        for p in sorted(Path('db').glob('s*.json')):
            row=json.loads(p.read_text())
            if row['study'] not in FRESH:continue
            a=np.load(p.with_suffix('.npy')).astype('float32')/4095.
            assert len(a)==1+sum(row['mask'])
            truth={k:v for k,v in zip([c for c,m in zip(CHANNELS,row['mask']) if m],a[1:])}
            yield row['key'],row['study'],row['mode'],a[0],truth
    else:
        for st in (DEV if group=='dev' else CHECK):
            source='v3-train' if group=='dev' else ('v3-check' if st in CHECK[:6] else 'cytoskeleton')
            rows=json.loads((WORK/source/('study'+st+'.json')).read_text())['rows']
            for row in rows:
                planes={}
                with directory(st,WORK/('tail'+st)) as z:
                    for key,name in row['files'].items():
                        if not (WORK/'members'/st/Path(name).name).exists():raise FileNotFoundError(name)
                        _,raw=member(st,WORK,z.getinfo(name))
                        planes[key]=tifffile.imread(io.BytesIO(raw)).squeeze()
                im=scale(planes.pop(row['modality']))
                assert hashlib.sha256(im.tobytes()).hexdigest()==row['input_digest']
                yield row['id'],st,row['modality'],im,planes

def tiled(net,im,dev,flip,block=1024,halo=128):
    h,w=im.shape
    core=block-2*halo
    dy=math.ceil(h/math.ceil(h/core)/32)*32
    dx=math.ceil(w/math.ceil(w/core)/32)*32
    data=np.pad(im,((halo,halo+(-h)%dy),(halo,halo+(-w)%dx)),mode='reflect')
    out=np.zeros((4,h,w),np.float32)
    for y in range(0,h,dy):
        for x in range(0,w,dx):
            a=torch.from_numpy(data[y:y+dy+2*halo,x:x+dx+2*halo].copy()).to(dev)[None,None]
            pred=net(a)
            if flip:pred=.5*(pred+net(a.flip(3)).flip(3))
            b=min(h-y,dy);c=min(w-x,dx)
            out[:,y:y+b,x:x+c]=pred[0,:,halo:halo+b,halo:halo+c].cpu().numpy()
    return out
def assess(pred,truth):
    ret={}
    for i,key in enumerate(CHANNELS):
        if key in truth:ret.update(metrics(truth[key],np.rint(pred[i]*65535.).astype('uint16'),key))
    return ret
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--name',required=True)
    p.add_argument('--model',type=Path)
    p.add_argument('--groups',nargs='+',default=['dev'])
    p.add_argument('--flip',action='store_true')
    p.add_argument('--powers',type=float,nargs=4,default=[1.]*4)
    p.add_argument('--cache',action='store_true')
    p.add_argument('--scale-net',action='store_true')
    p.add_argument('--limit',type=int)
    p.add_argument('--device',default='auto')
    a=p.parse_args()
    dev=device(a.device)
    torch.set_num_threads(4)
    if a.model:
        chk=torch.load(a.model,map_location='cpu',weights_only=True)
        model=(ScaleNet if a.scale_net else Scope)(chk['width'])
        model.load_state_dict(chk['state'])
        model=model.eval().to(dev)
        print(dev,a.model,chk['step'],flush=True)
    else:model=load(Path('average.pt'),dev)
    for group in a.groups:
        path=Path('..')/a.name/group
        path.mkdir(parents=True,exist_ok=True)
        config=dict(checkpoint=digest(a.model or Path('average.pt')),flip=a.flip if a.model else True,powers=a.powers if a.model else [1.5,1.65,1,1.6])
        if (path/'config.json').exists():assert json.loads((path/'config.json').read_text())==config
        (path/'config.json').write_text(json.dumps(config,indent=2))
        rows=[]; pending=[]
        def finish(job):
            row,f=job
            row['metrics']=f.result()
            assert all(math.isfinite(x) for x in row['metrics'].values())
            rows.append(row)
            (path/(row['id']+'.json')).write_text(json.dumps(row,indent=2))
        with torch.inference_mode(),ThreadPoolExecutor(2) as pool:
            for i,(key,st,mode,im,truth) in enumerate(fields(group)):
                if a.limit and i>=a.limit:break
                assert st not in TRAIN
                d=hashlib.sha256(np.rint(im*4095).astype('uint16').tobytes()).hexdigest()
                pr=path/(key+'.json')
                cache=path/(key+'.npy')
                if pr.exists() and (not a.cache or cache.exists()):
                    prev=json.loads(pr.read_text())
                    assert prev['digest']==d
                    rows.append(prev)
                    continue
                now=time.monotonic()
                if not a.model:
                    pred=base_infer.tiled(lambda x:model(torch.from_numpy(x).to(dev)).cpu().numpy(),im,tile=864,halo=128,batch=1,flip=True,powers=config['powers'],adaptive=True)
                    base_infer.filter_prediction(pred)
                else:
                    pred=tiled(model,im,dev,a.flip)
                    pred=np.power(pred,np.array(a.powers,np.float32)[:,None,None])
                assert np.isfinite(pred).all()
                if a.cache:np.save(cache,pred.astype(np.float16))
                elapsed=round(time.monotonic()-now,3)
                row=dict(id=key,study=st,mode=mode,digest=d,seconds=elapsed)
                pending.append((row,pool.submit(assess,pred,truth)))
                if len(pending)>=3:finish(pending.pop(0))
                print(group,i+1,key,elapsed,flush=True)
            for job in pending:finish(job)
        rows.sort(key=lambda r:r['id'])
        assert len(rows)==len(set(r['digest'] for r in rows))
        result=dict(config=config,rows=rows,metrics=aggregate(rows))
        (path/'summary.json').write_text(json.dumps(result,indent=2))
        print(group,result['metrics'],flush=True)
if __name__=='__main__':main()
