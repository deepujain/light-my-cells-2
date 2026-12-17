import argparse, json
from evaluate import *
from scipy.ndimage import uniform_filter
def adjusted(x,k):
    if not k:return x
    background=uniform_filter(x,size=k,mode='reflect')
    corr=x-background
    return scale(corr)
def run(name):
    dev=device('auto')
    torch.set_num_threads(4)
    ck=torch.load(Path('..')/(name+'.pt'),map_location='cpu',weights_only=True)
    model=(ScaleNet if name=='scale' else Scope)(ck['width'])
    model.load_state_dict(ck['state'])
    model=model.eval().to(dev)
    out=[]
    with torch.inference_mode():
        for key,st,mode,x,truth in fields('dev'):
            strength=max(float(x.mean(0).std()),float(x.mean(1).std()))
            if strength<.09:continue
            for k in [0,129,257,513]:
                y=adjusted(x,k)
                pred=tiled(model,y,dev,True)
                r=assess(pred,truth)
                out.append(dict(id=key,study=st,strength=strength,k=k,metrics=r))
                print(st,k,{n:round(v,3) for n,v in r.items() if n.endswith('.PCC')},flush=True)
    (Path('..')/name/'illumination.json').write_text(json.dumps(out,indent=2))
if __name__=='__main__':run(sys.argv[1])
