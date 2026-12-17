"""Evaluate the exact blend and its references on matched full fields, including off-focus planes."""
from assess import *
from report import compare,read,summarize,direction
def mix(outputs,config):
    p=[]
    for c,choice in enumerate(config['channels']):
        z=sum(outputs[name][c]*w for name,w in choice['weights'].items())
        p.append(z.clamp(0,1)**choice['power'])
    return torch.stack(p)
def analyze(rows):
    compare(rows,True)
    for key in ('scores','direct'):
        for mode in ['all','dic','offset','primary']:
            base=summarize(rows['v4'],key,mode)
            print(key,mode,'vs V4',len(base),{m:sum((v-base[k])*direction(k)>0 for k,v in summarize(rr,key,mode).items()) for m,rr in rows.items()},flush=True)
@torch.inference_mode()
def main():
    torch.set_num_threads(3)
    torch.backends.cuda.matmul.allow_tf32=True
    p=argparse.ArgumentParser()
    p.add_argument('tag')
    p.add_argument('group',choices=splits)
    p.add_argument('--n',type=int,default=1)
    p.add_argument('--device',default='cuda')
    p.add_argument('--analyze',action='store_true')
    a=p.parse_args()
    out=Path(f'paired-{a.tag}-{a.group}.json')
    if a.analyze:analyze(read(out)['rows']);return
    options=read('choices-'+a.tag+'.json')[:a.n]
    allmodels=sorted({'v3','v4'}|set(k for r in options for k in r['models']))
    models={k:loadnet(k,a.device) for k in allmodels}
    results=defaultdict(list)
    start=time.monotonic()
    for i,(row,x,truth,y) in enumerate(fields(a.group,a.device)):
        bank={k:infer(net,x,k) for k,net in models.items()}
        candidates={'v3':bank['v3'],'v4':bank['v4']}
        candidates.update({'combo'+str(ix):mix(bank,m) for ix,m in enumerate(options)})
        for tag,pred in candidates.items():
            result=score(pred,y,truth)
            alt=score(pred,y,truth,False)
            results[tag].append(dict(row,scores=result,direct=alt))
        del bank,candidates,pred
        if i%10==0:print(a.group,i+1,round(time.monotonic()-start,2),flush=True)
    write_json(out,dict(choices=options,rows=results))
    analyze(results)
if __name__=='__main__':main()
