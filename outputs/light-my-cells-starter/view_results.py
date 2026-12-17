"""Plot actual unseen-field examples from the saved graph on the local machine."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
import onnxruntime as ort
from compare import raw,read,HOLDOUT
from runtime import CHANNELS,scale,tiled

def main():
    root=Path('../../work')
    cfg=json.loads(Path('bundle.json').read_text())
    sess=ort.InferenceSession('model.onnx',providers=['CPUExecutionProvider'])
    rows=read(root/'fields',HOLDOUT)
    fig,axes=plt.subplots(3,4,figsize=(11,8.7))
    fig.subplots_adjust(left=.095,right=.98,bottom=.065,top=.85,hspace=.08,wspace=.05)
    fig.text(.02,.955,'Can a model predict fluorescence from a single image?',fontsize=17,weight='bold',color='#162f44')
    fig.text(.02,.915,'Light My Cells 2   /   Local best-focus experiment   /   Four selected channels from three reserved fields',fontsize=10,color='#416174')
    cache={}
    for i,(c,st) in enumerate(zip(CHANNELS,['02','57','21','57'])):
        if st not in cache:
            row=sorted([r for r in rows if r['study']==st],key=lambda r:int(r['field']))[4]
            data=raw(row,root)
            im=scale(data[row['modality']])
            pred=tiled(lambda x:sess.run(None,{'image':x})[0],im,**cfg['tiling'])
            cache[st]=data,im,pred,row
        data,im,pred,row=cache[st]
        h,w=im.shape
        crop=np.s_[h//2-224:h//2+224,w//2-224:w//2+224]
        for j,a in enumerate([im,scale(data[c]),scale(pred[i])]):
            ax=axes[j,i]
            ax.imshow(a[crop],cmap='gray' if j==0 else 'magma',vmin=0,vmax=1)
            ax.set_xticks([]);ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
            if j==0:
                ax.set_title(c.title()+'  ·  '+st,fontsize=11,weight='bold')
            if i==0:
                ax.set_ylabel(['Input','Measured','Predicted'][j],fontsize=12,weight='bold',color='#16324a')
    fig.text(.02,.022,'448 × 448 center crops. Each plane is contrast-scaled independently for display. Scores use full fields.',fontsize=9,color='#416174')
    fig.savefig('runs/microscopy.png',dpi=145)
    plt.close(fig)

if __name__=='__main__':
    main()
