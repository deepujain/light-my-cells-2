"""Stage the filtered candidate in isolation. Preserve the unfiltered v2 archive."""
from pathlib import Path
import shutil,hashlib,json
import numpy as np
from verify_cytoskeleton import verify
from cytoskeleton import apply,FOLDER
from runtime import CHANNELS

def filtered_plane(x):
    """Three separable binomial filters with reflection at the outer image boundary."""
    for _ in range(3):
        b=np.pad(x,((0,0),(1,1)),mode='reflect')
        b=(b[:,:-2]+2*b[:,1:-1]+b[:,2:])*.25
        b=np.pad(b,((1,1),(0,0)),mode='reflect')
        x=(b[:-2]+2*b[1:-1]+b[2:])*.25
    return x

def filter_prediction(pred):
    for i,c in enumerate(CHANNELS):
        if c in ('actin','tubulin'):
            pred[i]=filtered_plane(pred[i])
    return pred

def test_filters():
    rng=np.random.default_rng(97)
    for h,w in [(2,2),(127,201),(1024,1344),(608,609)]:
        pred=rng.random((4,h,w),dtype=np.float32)
        result=filter_prediction(pred.copy())
        np.testing.assert_array_equal(pred[:2],result[:2])
        for i in (2,3):
            np.testing.assert_array_equal(apply(pred[i],'smooth'),result[i])
    np.testing.assert_array_equal(filtered_plane(np.ones((5,13),dtype='float32')),1.)

def edit(path,after,insert):
    old=path.read_text()
    if old.count(after)!=1:raise ValueError('Source changed '+str(path))
    path.write_text(old.replace(after,after+insert))

def stage():
    import inspect
    verify()
    test_filters()
    proof=json.loads((FOLDER/'independent.json').read_text())
    if proof['supported']!={'actin':True,'tubulin':True} or set(proof['choices'].values())!={'smooth'}:
        raise ValueError('Unvalidated channel')
    root=Path('../../work/filtered-v3')
    root.mkdir(parents=True,exist_ok=True)
    filenames=['Dockerfile','.dockerignore','runtime.py','model.h5','model.onnx','bundle.json',
               'offline_suite.py','validate_outputs.py','runs/averaged/config.json']
    for name in filenames:
        (root/name).parent.mkdir(exist_ok=True,parents=True)
        shutil.copy2(Path(name),root/name)
    body=inspect.getsource(filtered_plane)+'\n'+inspect.getsource(filter_prediction)
    edit(root/'runtime.py',"CHANNELS = ['nucleus','mitochondria','tubulin','actin']",'\n\n'+body)
    edit(root/'runtime.py',"pred=tiled(lambda x:sess.run(None,{'image':x})[0],im,**cfg['tiling'])","\n    filter_prediction(pred)")
    # Reference uses the exact implementation from the benchmark independently of the deployed function.
    edit(root/'offline_suite.py','from runtime import CHANNELS, scale, tiled, geometry','\n\n'+inspect.getsource(apply))
    edit(root/'offline_suite.py',"ref = tiled(lambda x:session.run(None, {'image':x})[0], image, **cfg['tiling'])",
        "\n        for i in (2,3):ref[i]=apply(ref[i],'smooth')")
    files={n:hashlib.sha256((root/n).read_bytes()).hexdigest() for n in filenames}
    (FOLDER/'runtime-v3.py').write_bytes((root/'runtime.py').read_bytes())
    (FOLDER/'stage-v3.json').write_text(json.dumps(files,indent=2))
    print('Filter parity passed. Model files unchanged.')
if __name__=='__main__':stage()
