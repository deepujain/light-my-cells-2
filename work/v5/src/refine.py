"""Screen corrected illumination on development fields before locking a choice."""
from assess import *
from choose import quality,keys,save
from report import read
from lighting import adjust
@torch.inference_mode()
def main():
    torch.set_num_threads(3)
    base=read('paired-shortlist-dev.json')
    choice=read('choices-frozen.json')[0]
    rr=base['rows']['v4']
    nets={m:loadnet(m,'cuda') for m in choice['models']}
    from blend import mix
    tests=[0,.7,1.]
    data={str(a):[] for a in tests}
    for r,x,truth,y in fields('dev','cuda'):
        if adjust(x,.7) is x:continue
        for s in tests:
            z=adjust(x,s)
            bank={m:infer(net,z,m) for m,net in nets.items()}
            pred=mix(bank,choice)
            data[str(s)].append(dict(r,scores=score(pred,y,truth),direct=score(pred,y,truth,False)))
    if not data['0']:return
    print('Affected fields',len(data['0']),flush=True)
    save('lighting-scores.json',data)
    vals={s:[quality(data[str(s)],data['0'],ch) for ch in keys] for s in tests}
    print('Light correction scores',vals)
    strengths=[]
    for i,k in enumerate(keys):
        best=max(tests,key=lambda s:vals[s][i])
        strengths.append(best if vals[best][i]>.06 else 0)
    choice['lighting']=strengths
    save('choices-corrected.json',[choice])
    print('Light correction',strengths)
if __name__=='__main__':main()
