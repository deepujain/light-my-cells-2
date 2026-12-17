"""Initialize a higher-capacity model by splitting feature maps of a trained network."""
import argparse
import hashlib
import json
from pathlib import Path
import torch
from learn import Net, load


def mapping(source, dest, rng):
    if dest < source:
        raise ValueError('Only widening is supported')
    indices = torch.arange(dest)*source//dest
    # Unequal shares break symmetry. Shares sum to 1 per source feature so the
    # next layer receives the original signal, even across concatenated skips.
    shares = .5+torch.rand(dest,generator=rng)
    shares /= torch.zeros(source).scatter_add_(0,indices,shares)[indices]
    return indices,shares


def widen(model,width,seed):
    rng=torch.Generator().manual_seed(seed)
    result=Net(width,context=model.context is not None).eval()
    layers=dict(result.named_modules())
    with torch.no_grad():
        for name,source in model.named_modules():
            layer=layers[name]
            if isinstance(source,torch.nn.Conv2d):
                out_idx,_=mapping(source.out_channels,layer.out_channels,rng)
                in_idx,shares=mapping(source.in_channels,layer.in_channels,rng)
                w=source.weight.index_select(0,out_idx).index_select(1,in_idx)
                layer.weight.copy_(w*shares[None,:,None,None])
                if layer.bias is not None:
                    layer.bias.copy_(source.bias[out_idx])
            if isinstance(source,torch.nn.BatchNorm2d):
                idx,_=mapping(source.num_features,layer.num_features,rng)
                for attr in ['weight','bias','running_mean','running_var']:
                    getattr(layer,attr).copy_(getattr(source,attr)[idx])
                layer.num_batches_tracked.copy_(source.num_batches_tracked)
    return result


def main(args):
    torch.set_num_threads(4)
    net=load(args.checkpoint,'cpu')
    cfg=json.loads((args.checkpoint.parent/'config.json').read_text())
    if args.width<=cfg['width']:
        raise ValueError('Width must increase')
    larger=widen(net,args.width,args.seed)
    with torch.inference_mode():
        example=torch.rand(2,1,192,224,generator=torch.Generator().manual_seed(args.seed))
        err=float((larger(example)-net(example)).abs().max())
    if not 0<=err<1e-5:
        raise ValueError(f'Initialization mismatch {err}')
    info=dict(parent=str(args.checkpoint),sha256=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
              seed=args.seed,max_error=err,parameters=sum(p.numel() for p in larger.parameters()))
    cfg.update(out=str(args.out),width=args.width,expansion=info)
    args.out.mkdir(exist_ok=False,parents=True)
    (args.out/'config.json').write_text(json.dumps(cfg,indent=2))
    torch.save(dict(width=args.width,context=cfg['context'],step=0,channels=cfg['channels'],
                    state=larger.state_dict(),studies=cfg['studies'],train_digests=cfg['train_digests']),
               args.out/'initial.pt')
    print(info)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('checkpoint',type=Path)
    p.add_argument('--width',type=int,default=24)
    p.add_argument('--seed',type=int,default=2031)
    p.add_argument('--out',required=True,type=Path)
    main(p.parse_args())
