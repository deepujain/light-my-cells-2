from pathlib import Path
import numpy as np, json,sys
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import onnxruntime as ort
sys.path.insert(0,'outputs/light-my-cells-starter')
from runtime import scale,tiled
from compare import raw,read,HOLDOUT
root=Path('work')
folder=Path('outputs/light-my-cells-starter')
cfg=json.loads((folder/'bundle.json').read_text())
sess=ort.InferenceSession(str(folder/'model.onnx'),providers=['CPUExecutionProvider'])
rows=read(root/'fields',HOLDOUT)
cmap=LinearSegmentedColormap.from_list('copper',['#080f18','#37182a','#a53625','#ff7945','#ffcd7d','#fff7df'])
for f in ('2266','2267','47','48'):
    row=next(r for r in rows if r['field']==f)
    data=raw(row,root)
    im=scale(data[row['modality']])
    if 'actin' in data:
        a=scale(data['actin'])
        m=scale(data['mitochondria'])
        n=scale(data['nucleus'])
        composite=(np.power(a,.76)[:,:,None]*[.11,.91,.78]+np.power(m,1.1)[:,:,None]*[1,.35,.12]+np.power(n,1.2)[:,:,None]*[.25,.42,1.])
        plt.imsave(root/('hero'+f+'.png'),np.clip(composite,0,1))
    pred=tiled(lambda a:sess.run(None,{'image':a})[0],im,**cfg['tiling'])
    x,y,w={'47':(250,225,700),'48':(252,24,672),'2266':(0,56,730),'2267':(20,0,790)}[f]
    for idx,(a,cm) in enumerate([(im,'gray'),(scale(pred[1]),cmap),(scale(data['mitochondria']),cmap)]):
        plt.imsave(root/f'panel-{f}-{idx}.png',a[y:y+w,x:x+w],cmap=cm,vmin=0,vmax=1)
fig,axes=plt.subplots(4,3,figsize=(10,13))
for i,f in enumerate(('47','48','2266','2267')):
    for j in range(3):
        axes[i,j].imshow(plt.imread(root/f'panel-{f}-{j}.png'))
        axes[i,j].set_axis_off()
fig.tight_layout(pad=.3)
fig.savefig('work/proof-triptych.png',dpi=85)
