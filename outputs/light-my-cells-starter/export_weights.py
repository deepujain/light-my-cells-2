"""Preserve the full model state and architecture settings as HDF5 alongside ONNX."""
from pathlib import Path
import json
import h5py
import torch
import numpy as np
from learn import load

def export():
    config = json.loads(Path('bundle.json').read_text())
    if config['blend']:
        raise ValueError('This export expects one checkpoint')
    checkpoint = torch.load(config['checkpoint'], map_location='cpu', weights_only=True)
    net = load(config['checkpoint'], 'cpu')
    with h5py.File('model.h5', 'w') as f:
        f.attrs['bundle'] = json.dumps(config)
        f.attrs['width'] = checkpoint['width']
        f.attrs['context'] = bool(checkpoint.get('context',False))
        state = f.create_group('state')
        for key, tensor in net.state_dict().items():
            state.create_dataset(key, data=tensor.cpu().numpy())
    with h5py.File('model.h5', 'r') as f:
        restored = {k:torch.from_numpy(np.asarray(v[()])) for k,v in f['state'].items()}
        net.load_state_dict(restored, strict=True)
        for key,value in net.state_dict().items():
            if not torch.equal(value,checkpoint['state'][key]):
                raise ValueError(key)
        print(len(restored), 'HDF5 tensors verified')
if __name__=='__main__':
    export()
