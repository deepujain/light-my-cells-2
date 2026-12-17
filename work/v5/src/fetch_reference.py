"""Verify public reference weights, retaining tensors only. Never run third-party checkpoint code."""
import urllib.request,json,hashlib,os,torch
from pathlib import Path
class MetadataOnly:
    pass
dest=Path('references')
dest.mkdir(exist_ok=True)
u='https://zenodo.org/api/records/23503019'
j=json.load(urllib.request.urlopen(u,timeout=25))
assert j["metadata"]["license"]["id"]=="cc-by-4.0"
files=[x for x in j["files"] if x["key"] in ["BF_to_"+c+".ckpt" for c in ["Actin","Tubulin","Nucleus","Mitochondria"]]]
assert len(files)==4
for x in sorted(files,key=lambda r:r['key']):
    name=x['key']
    raw=dest/(name if 'Actin' in name else name+'.raw')
    assert x['size']<800000000
    if not raw.exists():
        tmp=raw.with_suffix('.tmp')
        with urllib.request.urlopen(u+'/files/'+name+'/content',timeout=120) as r,open(tmp,'wb') as w:
            while True:
                block=r.read(4194304)
                if not block:break
                w.write(block)
        tmp.replace(raw)
    assert raw.stat().st_size==x['size'] and 'md5:'+hashlib.md5(raw.read_bytes()).hexdigest()==x['checksum']
    # Map only the legacy metadata dictionary key to a local inert class.
    only='pytorch_lightning.callbacks.model_checkpoint.ModelCheckpoint'
    assert set(torch.serialization.get_unsafe_globals_in_checkpoint(raw))<={only}
    with torch.serialization.safe_globals([(MetadataOnly,only)]):
        obj=torch.load(raw,map_location='cpu',weights_only=True)
    state={k:v for k,v in obj['state_dict'].items() if k.split('.')[0] in ['encoder','decoder','quant_conv','quantize','post_quant_conv']}
    assert all(type(v)==torch.Tensor and torch.isfinite(v).all() for v in state.values())
    torch.save({'state_dict':state},(dest/name).with_suffix('.pt'))
    print(name,x['checksum'],len(state),flush=True)
    del obj,state
