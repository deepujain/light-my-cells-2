from pathlib import Path
import numpy as np,json
import sys
sys.path.insert(0,'.')
import matplotlib.pyplot as plt
root=Path('../../work/fields')
rows=[]
for st in sys.argv[1:]:
 r=json.loads((root/f'study{st}.json').read_text())['rows']
 rows.extend(r[:3] if st=='58' else [r[0]])
fig,axes=plt.subplots(len(rows),4,figsize=(12,len(rows)*2.3),squeeze=False)
for i,r in enumerate(rows):
 arr=np.load(root/(r['id']+'.npy'),mmap_mode='r').astype(np.float32)
 for j,k in enumerate([0,1,2,4]):
  axes[i,j].imshow(arr[k],cmap='gray',vmin=0,vmax=1)
  axes[i,j].axis('off')
  if j==0:axes[i,j].set_title(r['id'])
 print(r['id'],r['modality'],np.round(arr[0].mean(),3),np.round(arr[0].std(),3),np.round(np.std(np.diff(arr[0])),4))
fig.tight_layout(pad=.2)
fig.savefig('../../work/fields-check.png',dpi=90)
