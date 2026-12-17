from pathlib import Path
import numpy as np,json
home=Path(__file__).resolve().parent
root=home.parent/'v3-train'
cfg=json.loads((home.parents[1]/'outputs/light-my-cells-starter/runs/averaged/config.json').read_text())
seen=set()
rng=np.random.default_rng(8291)
for split,studies,n in [('train',cfg['studies'],12),('dev',['02','21','57','08','45','51','58'],4)]:
 crops=[];masks=[];ids=[]
 for s in studies:
  for r in json.loads((root/f'study{s}.json').read_text())['rows']:
   assert s==r['study'] and r['input_digest'] not in seen
   if split=='dev':assert s not in cfg['studies'] and r['input_digest'] not in cfg['train_digests']
   seen.add(r['input_digest'])
   a=np.load(root/(r['id']+'.npy'),mmap_mode='r',allow_pickle=False)
   for j in range(n):
    y,x=rng.integers(0,np.array(a.shape[-2:])-255)
    v=a[:3,y:y+256,x:x+256].astype('f')
    assert np.isfinite(v).all() and v.min()>=0 and v.max()<=1
    crops.append(np.rint(v*4095).astype('uint16'));masks.append(r['mask'][:2]);ids.append([r['id'],int(y),int(x)])
 data=np.array(crops)
 print(split,data.shape,np.sum(masks,axis=0),flush=True)
 np.savez_compressed(home/'input'/split,images=data,mask=np.array(masks,dtype='uint8'))
 (home/(split+'_locations.json')).write_text(json.dumps(ids))
