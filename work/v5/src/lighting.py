import torch
from torch.nn import functional as F
def adjust(x,strength):
    spread=max(x.mean(0).std(unbiased=False).item(),x.mean(1).std(unbiased=False).item())
    if spread<.075 or not strength:return x
    # Estimate smooth illumination from a reduced version of the full field.
    h,w=x.shape
    u=F.interpolate(x[None,None].cpu(),size=(16,16),mode='bilinear',antialias=True,align_corners=False)
    v=F.interpolate(u,size=(h,w),mode='bilinear',align_corners=False)[0,0].to(x.device)
    z=x-strength*v
    a,b=torch.quantile(z,z.new_tensor([.005,.999]))
    return ((z-a)/(b-a).clamp_min(1e-6)).clamp(0,1)
if __name__=='__main__':
    from assess import *
    from report import compare
    torch.set_num_threads(3)
    nets={k:loadnet(k,'cuda') for k in ['v3','v4','whole','attention']}
    rr=defaultdict(list)
    with torch.inference_mode():
        for r,x,truth,y in fields('dev','cuda'):
            if adjust(x,.8) is x:continue
            for k,net in nets.items():
                for j in (0,.7,1.):
                    z=infer(net,adjust(x,j),k)
                    name=k if j==0 else k+str(j)
                    rr[name].append(dict(r,scores=score(z,y,truth),direct=score(z,y,truth,False)))
    if rr:
        write_json(Path('lighting.json'),rr)
        print('Affected',len(rr['v4']),set(r['study'] for r in rr['v4']))
        compare(rr,True)
