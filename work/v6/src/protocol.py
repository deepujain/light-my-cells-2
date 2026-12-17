from pathlib import Path
import hashlib,json
from partition import table,external,familiar,manifest,INPUTS
from features import sample
def first(s):
 if s=='28':return '1863'  # first available paired field in local archive
 return min(table(Path('.'),s),key=int)
train='02 19 21 22 36 39 51 57 58 15 45 64 28 14 09 08 20 43 60 62 72 74 76 84 86'.split()
def pick(rows):
 dev=[r for r in rows if r['study'] in train and r['part']=='dev' and r['offset']==0 and r['field']==first(r['study'])]
 for s in train:
    if not any(r['study']==s for r in dev):raise ValueError('missing '+s)
 return dev
if __name__=='__main__':
 import time
 for i in range(150):
    if all(list(Path('pred').glob(st+'-*.npy')) for st in train) and Path('pred/74-2474-pc.npy').exists():break
    time.sleep(3)
 rows=manifest()
 dev=pick(rows)
 assert len(dev)==27
 for r in dev:sample(r)
 Path('dev.json').write_text(json.dumps(dev,indent=1))
 print('ready',len(dev))
