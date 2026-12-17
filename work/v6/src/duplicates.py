from pathlib import Path
import json
def duplicates():
 d={}
 for p in sorted(Path('raw').glob('*.json')):
    for k,info in json.load(open(p)).items():
        d.setdefault(info[2],[]).append((p.stem,k,info[0]))
 return [v for v in d.values() if len(v)>1]
if __name__=='__main__':
 for v in duplicates():print([p+' '+k for p,k,t in v])
