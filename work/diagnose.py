from pathlib import Path
import numpy as np,json
from scipy.ndimage import uniform_filter
src=Path('runs/sources.json')
studies=json.loads(src.read_text())
for st,s in studies.items():
 r=s['rows'][0]
 x=np.load('../../work/fields/'+r['id']+'.npy')[0].astype(np.float32)
 def std(x):return round(float(x.std()),4)
 def blur(w):return uniform_filter(x,w)
 hi=blur(3)-blur(17)
 mid=blur(17)-blur(101)
 lo=blur(151)
 print(st,r['modality'],std(x),std(x-blur(3)),std(hi),std(mid),std(lo),round(std(lo)/std(x),2),round(std(hi)/std(x-blur(3)),2))
