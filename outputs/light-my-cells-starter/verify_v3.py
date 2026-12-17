"""Check the held-out evidence, unchanged network, Docker export and offline tests."""
import csv,gzip,hashlib,json,tarfile
from pathlib import Path
from statistics import mean
from verify_cytoskeleton import verify,require,FOLDER,read_json,digest
from build_v3 import test_filters

def verify_archive(archive):
    test_filters()
    baseline,counts=verify()
    selection=read_json(FOLDER/'independent.json')
    require(all(selection['supported'].values()),'No independent gains')
    suite=read_json(FOLDER/'offline-v3.json')
    previous=read_json(Path('runs/offline-v2.json'))
    files=read_json(FOLDER/'stage-v3.json')
    with gzip.open(archive,'rb') as f:
        require(hashlib.file_digest(f,'sha256').hexdigest()==suite['archive_sha256'],'Wrong release archive')
    require(archive.stat().st_size>0 and suite['graph_sha256']==previous['graph_sha256']==digest(Path('model.onnx')),'Changed network')
    with tarfile.open(archive) as tar:
        manifest,=json.load(tar.extractfile('manifest.json'))
        require('lmc-warp:filtered-v3' in manifest['RepoTags'],'Image tag')
        config=json.load(tar.extractfile(manifest['Config']))
        require((config['os'],config['architecture'])==('linux','amd64'),'Unexpected platform')
        require(config['config']['Entrypoint']==['python','/opt/warp/runtime.py'],'Unexpected entrypoint')
        with tarfile.open(fileobj=tar.extractfile(manifest['Layers'][-1])) as layer:
            for name in ('model.onnx','model.h5','runtime.py','bundle.json'):
                p=FOLDER/'runtime-v3.py' if name=='runtime.py' else Path(name)
                h=hashlib.sha256(layer.extractfile('opt/warp/'+name).read()).hexdigest()
                require(h==digest(p)==files[name],'Wrong image content '+name)
    require(not suite['network'] and suite['cpu_limit']==2 and suite['memory_limit_gib']==2,'Resources')
    require(len(suite['cases'])==4,'Missing test')
    for row,old in zip(suite['cases'],previous['cases'],strict=True):
        require(row['input_sha256']==old['input_sha256'],'Case changed')
        require(row['docker_wall_s']<300 and max(row['max_abs_error'].values())<.0002,'Runtime or accuracy')
        require(set(row['max_abs_error'])=={'nucleus','mitochondria','actin','tubulin'},'Missing output')
    print('Passed offline suite. Mean and max wall times',suite['mean_wall_s'],max(c['docker_wall_s'] for c in suite['cases']))
    with Path('../Best-Focus-Independent.csv').open('w') as f:
        w=csv.writer(f)
        w.writerow(['Channel','Metric','Local v2','Local v3','Better','Measured fields','Studies','Studies improved'])
        for key,base in sorted(baseline.items()):
            c,k=key.split('.')
            value,improved,n=base,0,6
            if c in selection['choices']:
                method=selection['choices'][c]
                value=selection['summary'][c][method][k]
                rows=[r for r in selection['rows'] if r['channel']==c]
                ids={r['study'] for r in rows}
                n=len(ids)
                improved=sum(mean(r['scores'][method][key]-r['scores']['v2'][key] for r in rows if r['study']==st)>0 for st in ids)
            w.writerow([c,k,round(base,7),round(value,7),'Higher' if k in ('PCC','SSIM') else 'Lower',counts[key],n,improved])
    print('SHA256',digest(archive))
if __name__=='__main__':verify_archive(Path('../Light-My-Cells-2-Best-Focus-v3.tar.gz'))
