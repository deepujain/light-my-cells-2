"""Predeclare external studies, fresh fields, and study-grouped folds for refinement."""
from acquire import *
from runtime import scale
from collections import Counter
external='75 77 78 80 82 83 85 87'.split()
familiar={'76':'2672','84':'2713','86':'2736'}
# V5 used 43 studies for training. All V3 studies are also blocked here.
records=Path('../../v5/records')
prior=set(json.load(open('../../v5/legacy-training.json'))['studies'])
for file in records.glob('*/config.json'):
 prior.update(x[1:3] for x in json.load(open(file))['train'])
assert not prior.intersection(external+list(familiar))
assert not {x.stem[1:3] for x in (records/'db').glob('s*.json')}.intersection(external+list(familiar))
folds=['02 36 51 09 74','19 39 57 62 76','21 15 43 08 84','22 45 64 20 79','58 28 60 14 72 81 86']
def split(st,f):
 if st in prior:return 'source',-1
 if st in external:return 'unseen',-1
 if familiar.get(st)==f:return 'familiar',-1
 return 'dev',next(i for i,group in enumerate(folds) if st in group.split())
def manifest():
 rows=[];used={};prior_hash={v for p in (records/'db').glob('s*.json') if p.stem[1:3] in prior for v in json.load(open(p))['input_hashes']}
 for file in sorted(root.glob('*.json')):
    st,f=file.stem.split('-')
    # These IDs have exactly the same in-focus arrays. Retain one group only.
    if file.stem in {'74-2475','74-2476','74-2477','75-2573','75-2574','75-2575'}:continue
    part,fold=split(st,f)
    files=json.load(open(file));focus=table(Path('.'),st)[f]
    targets=[c for c in CHANNELS if c in files]
    assert targets
    for k,(name,_,digest) in files.items():
        a=np.load(root/(file.stem+'-'+k+'.npy'),mmap_mode='r')
        assert hashlib.sha256(a.tobytes()).hexdigest()==digest
        assert used.setdefault(digest,file.stem)==file.stem,('image reuse',file.stem,used[digest])
        m=PATTERN.fullmatch(Path(name).name)
        assert m[1]==f and m[2].lower()==k.split('_')[0]
        if not k.endswith('_far'):assert int(m[3])==focus[k]
        if k in targets:continue
        mode=k.split('_')[0]
        assert mode in INPUTS
        quant=hashlib.sha256(np.rint(scale(a)*4095).astype('uint16').tobytes()).hexdigest()
        if part!='source':assert quant not in prior_hash and used.setdefault(quant,file.stem)==file.stem
        rows.append(dict(study=st,field=f,part=part,fold=fold,key=file.stem+'-'+k,mode=mode,offset=abs(int(m[3])-focus[mode]),targets=targets,shape=list(a.shape),digest=digest))
 return rows
if __name__=='__main__':
 rows=manifest()
 for part in ['dev','source','familiar','unseen']:
    q=[x for x in rows if x['part']==part]
    print(part,len(set(x['study'] for x in q)),len(set((x['study'],x['field']) for x in q)),len(q),Counter(c for x in q for c in x['targets']))
 Path('manifest.json').write_text(json.dumps(rows,indent=1))
