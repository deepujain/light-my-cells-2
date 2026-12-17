"""Average weights of a fine-tuned network and its parent with no extra inference cost."""
import argparse
import hashlib
import json
from pathlib import Path
import torch


def average(parent, child, out):
    config=json.loads((child.parent/'config.json').read_text())
    if hashlib.sha256(parent.read_bytes()).hexdigest()!=config.get('init_sha256'):
        raise ValueError('Expected direct parent of the fine-tuned checkpoint')
    a,b=[torch.load(p,weights_only=True,map_location='cpu') for p in (parent,child)]
    if any(a[k]!=b[k] for k in ['width','context','channels']) or a['state'].keys()!=b['state'].keys():
        raise ValueError('Checkpoints must have identical architecture and channels')
    for k,t in b['state'].items():
        if t.is_floating_point():
            b['state'][k]=(a['state'][k]+t)*.5
    config.update(out=str(out),averaged_with=str(parent),child=str(child),
                  child_sha256=hashlib.sha256(child.read_bytes()).hexdigest(),parent_fraction=.5)
    out.mkdir(exist_ok=False,parents=True)
    (out/'config.json').write_text(json.dumps(config,indent=2))
    torch.save(b,out/'average.pt')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('parent',type=Path)
    p.add_argument('child',type=Path)
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    average(args.parent,args.child,args.out)
