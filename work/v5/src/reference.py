"""Separate comparison with CC BY 4.0 checkpoints from Zenodo 23503019.
Architecture reference https://github.com/trangle1302/lmc_GenCellPaint
This reimplementation uses tensor operations only and loads no third-party Python modules.
"""
from assess import *
def run(x,w):
    def conv(v,k,stride=1):
        h=w[k+'.weight']
        return F.conv2d(v,h,w[k+'.bias'],stride,0 if stride==2 else h.shape[-1]//2)
    def norm(v,k):
        return F.group_norm(v,32,w[k+'.weight'],w[k+'.bias'],eps=1e-6)
    def block(v,k):
        b=conv(F.silu(norm(v,k+'.norm1')),k+'.conv1')
        b=conv(F.silu(norm(b,k+'.norm2')),k+'.conv2')
        return b+(conv(v,k+'.nin_shortcut') if b.shape!=v.shape else v)
    def middle(v,path):
        k=path+'.mid.'
        a=block(v,k+'block_1')
        b=norm(a,k+'attn_1.norm')
        q,key,value=[conv(b,k+'attn_1.'+n).flatten(2).transpose(1,2) for n in 'qkv']
        att=(q@key.transpose(1,2)*(q.size(-1)**-.5)).softmax(-1)@value
        v=a+conv(att.transpose(1,2).reshape_as(a),k+'attn_1.proj_out')
        return block(v,k+'block_2')
    finish=lambda v,k:conv(F.silu(norm(v,k+'.norm_out')),k+'.conv_out')
    u=conv(x,'encoder.conv_in')
    for l in range(3):
        k=f'encoder.down.{l}.'
        for b in range(2):u=block(u,k+'block.'+str(b))
        if l!=2:u=conv(F.pad(u,(0,1,0,1)),k+'downsample.conv',2)
    z=conv(finish(middle(u,'encoder'),'encoder'),'quant_conv')
    emb=w['quantize.embedding.weight']
    v=z.permute(0,2,3,1)
    codes=(2*(v@emb.T)-emb.square().sum(1)).argmax(-1)
    q=F.embedding(codes,emb).permute(0,3,1,2)
    u=middle(conv(conv(q,'post_quant_conv'),'decoder.conv_in'),'decoder')
    for l in [2,1,0]:
        k=f'decoder.up.{l}.'
        for b in range(3):u=block(u,k+'block.'+str(b))
        if l:u=conv(F.interpolate(u,scale_factor=2,mode='nearest'),k+'upsample.conv')
    return finish(u,'decoder').clamp(-1,1)
@torch.inference_mode()
def main():
    base=Path('references')
    results={}
    for i,ch in enumerate(CHANNELS):
        file=base/('BF_to_'+ch.capitalize()+'.ckpt')
        obj=torch.load(file,map_location='cpu',weights_only=True)
        w={k:v.cuda() for k,v in obj['state_dict'].items() if k.split('.')[0] in ['encoder','decoder','quant_conv','quantize','post_quant_conv']}
        del obj
        for row,x,truth,y in fields('dev','cuda'):
            cur=results.setdefault(row['digest'],dict(row,scores={},direct={}))
            if i not in truth:continue
            v=(normalize(x[None]).clamp(0,1)*255).floor()
            u=F.interpolate(v[None],(256,256),mode='bilinear',align_corners=False).round()/127.5-1.
            small=(run(u.expand(-1,3,-1,-1),w)+1).mean(1,keepdim=True)*.5
            pred=F.interpolate(small,x.shape,mode='bilinear',align_corners=False)[0,0]
            target=y[truth.index(i)]
            for name in ['scores','direct']:
                vec=metrics(pred[None],target[None],name=='scores')[0]
                for j in range(5 if i<2 else 2):cur[name][ch+'.'+names[j]]=float(vec[j].item())
        print('Reference complete',ch,flush=True)
    target=Path('cache/dev/reference')
    target.mkdir(exist_ok=True,parents=True)
    write_json(target/'summary.json',list(results.values()))
if __name__=='__main__':
    torch.backends.cudnn.allow_tf32=True
    main()
