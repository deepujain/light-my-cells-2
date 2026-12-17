import numpy as np,torch,json,sys,time
from pathlib import Path
from data import input_plane
from model7 import model
from runtime import tiled
@torch.inference_mode()
def predict(name,part,device):
 path=Path(name+'-last.pt')
 dest=Path('native')/name;dest.mkdir(parents=True,exist_ok=True)
 net=model(path,True).to(device)
 def f(x):
    return net(torch.as_tensor(x,device=device))[0].cpu().numpy()
 t=time.time()
 for r in json.load(open('split.json'))[part]:
    out=dest/(r['key']+'.npy')
    if out.exists():continue
    p=tiled(f,input_plane(r),tile=928,halo=128,adaptive=True,flip=True)
    tmp=out.with_suffix('.tmp.npy');np.save(tmp,p);tmp.replace(out)
    print(name,part,r['key'],round(time.time()-t,2),flush=True)
if __name__=='__main__':
 torch.set_num_threads(3)
 for part in sys.argv[2:]:
    if part!='val':assert Path('frozen.json').exists()
    for name in ['paired','direct']:
        for _ in range(120):
            if Path(name+'-last.pt').exists():break
            time.sleep(3)
        predict(name,part,sys.argv[1])
