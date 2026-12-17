"""From this folder, replay the three selected stages with the saved exact field lists."""
import json,argparse,hashlib
from pathlib import Path
from types import SimpleNamespace
import train, robust
from download import TRAIN, DEV
def read(p):return json.loads(Path(p).read_text())
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--check-only',action='store_true')
    args=p.parse_args()
    index=read('../history.json')
    raw=train.rows
    pool=({p.stem:read(p) for p in Path('../records/db').glob('s*.json')} if args.check_only else {r['key']:r for r in raw(TRAIN+DEV)})
    for stage in ['stage1','stage2','stage3']:
        cfg=index[stage]['cfg']
        sets=[cfg['train'],cfg['dev']]
        assert all(pool[k]['study'] in g for keys,g in zip(sets,[TRAIN,DEV]) for k in keys)
        for group in sets:
            for k in group:
                obj=pool[k]
                file=Path('db')/(k+'.npy')
                expected=read(Path('../records/db')/(k+'.json'))
                assert obj['files']==expected['files'] and obj['digest']==expected['digest'],k
                if not args.check_only:
                    import numpy as np
                    z=np.load(file,mmap_mode='r',allow_pickle=False)
                    assert list(z.shape)==obj['shape'] and hashlib.sha256(z[0].tobytes()).hexdigest()==obj['digest']
        print(stage,len(sets[0]),len(sets[1]),'field records verified')
        if args.check_only:continue
        def rows(studies):
            assert studies in (TRAIN,DEV)
            return [pool[k] for k in sets[int(studies==DEV)]]
        train.rows=rows
        if stage=='stage3':
            train.criterion=robust.robust
            train.sample_loop=robust.aug
        train.fit(SimpleNamespace(**{k:v for k,v in cfg.items() if k not in ['train','dev','train_studies','torch']}))
if __name__=='__main__':main()
