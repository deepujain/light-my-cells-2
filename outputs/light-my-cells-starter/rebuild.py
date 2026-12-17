"""Reproduce the selected training stages and export a model in a fresh directory."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time

PROJECT = Path(__file__).resolve().parent


def record(path):
    return json.loads(path.read_text())


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def prepare_data(root, download):
    from sample import sample
    from focus_pairs import build, SHA
    metadata = record(PROJECT/'runs/sources.json')
    annotations = record(PROJECT/'runs/focus-provenance.json')
    plan = record(PROJECT/'runs/confirmation-plan.json')
    included = sorted(plan['training']+plan['development'])
    focus = sorted(annotations['study_records'])
    if SHA != annotations['sha256'] or not set(focus).issubset(included):
        raise ValueError('Unexpected annotation version or study')
    fields = root/'fields'
    if download:
        for st in included:
            sample(st,root,fields,len(metadata['study'+st]['rows']))
        build(root,focus)
    for st in included:
        expected = metadata['study'+st]
        actual = record(fields/('study'+st+'.json'))
        if actual['rows']!=expected['rows'] or actual['archive']!=expected['archive']:
            raise ValueError('Different input files in study '+st)
        if digest(root/f'subset-{st}.zip')!=actual['local_sha256']:
            raise ValueError('Damaged subset archive '+st)
    for st in focus:
        if record(root/'focus'/f'study{st}.json')!=annotations['study_records'][st]:
            raise ValueError('Different focus metadata for '+st)
    index=record(PROJECT/'runs/array-sha256.json')
    verified=set()
    for directory, studies in [(fields,included),(root/'focus',focus)]:
        for st in studies:
            for row in record(directory/f'study{st}.json')['rows']:
                path=directory/(row['id']+'.npy')
                key=path.relative_to(root).as_posix()
                if key in verified or digest(path)!=index.get(key):
                    raise ValueError('Unexpected or damaged training array '+key)
                verified.add(key)
    if verified!=set(index):
        raise ValueError('Incomplete data cache')
    return fields


def rebuild(args):
    out=args.out.resolve()
    data=args.data.resolve()
    if out.exists():
        raise FileExistsError('Choose a fresh output folder to preserve earlier runs')
    fields=prepare_data(data,args.download)
    out.mkdir(parents=True,exist_ok=False)
    def run(script,*options):
        subprocess.run([sys.executable,str(PROJECT/script),*map(str,options)],cwd=out,check=True)
    start=time.monotonic()
    parent=None
    history={}
    for stage in ['extended','diverse','focal']:
        cfg=record(PROJECT/'runs'/stage/'config.json')
        steps=2 if args.smoke else cfg['steps']
        options=['--out','runs/'+stage,'--root',fields,'--studies',*cfg['studies'],
                 '--holdout',*cfg['holdout'],'--device',args.device,'--steps',steps,
                 '--width',cfg['width'],'--patch',cfg['patch'],'--batch',cfg['batch'],
                 '--method',cfg['method'],'--seed',cfg['seed'],'--lr',cfg.get('lr',.002)]
        for flag in ('context','balance_modality','multiscale'):
            if cfg.get(flag):
                options.append('--'+flag.replace('_','-'))
        if cfg.get('focus_studies'):
            options.extend(['--focus-studies',*cfg['focus_studies']])
        if parent:
            options.extend(['--init',parent])
        run('learn.py',*options)
        parent=Path('runs')/stage/f'step{steps}.pt'
        actual=record(out/parent.parent/'config.json')
        if actual['train_ids']!=cfg['train_ids'] or actual['held_out']!=cfg['held_out']:
            raise ValueError('Training split changed for '+stage)
        history[stage]=dict(checkpoint=str(parent),sha256=digest(out/parent),steps=steps,device=actual['device'])
    run('average_weights.py',history['diverse']['checkpoint'],parent,'--out','runs/averaged')
    run('package_model.py','runs/averaged/average.pt','--root',data,'--powers',1.5,1.65,1,1.6,'--adaptive','--flip',
        '--fixture',out/'test-input')
    run('export_weights.py')
    for filename in ['runtime.py','Dockerfile','.dockerignore']:
        shutil.copy2(PROJECT/filename,out/filename)
    run('runtime.py','--bundle',out,'--input',out/'test-input','--output',out/'test-output')
    import tifffile
    import numpy as np
    cfg=record(out/'bundle.json')
    shape=tifffile.imread(out/'test-input/field.ome.tiff').shape
    for channel in cfg['channels']:
        with tifffile.TiffFile(out/'test-output'/cfg['directories'][channel]/'field.ome.tiff') as tf:
            if not tf.is_ome or tf.series[0].shape!=shape or tf.series[0].dtype!=np.uint16:
                raise ValueError('Output check failed for '+channel)
    report=dict(smoke=args.smoke,stages=history,elapsed_s=round(time.monotonic()-start,3),
                graph_sha256=digest(out/'model.onnx'),test_shape=list(shape),channels=cfg['channels'],
                max_abs_export_error=cfg['max_abs_export_error'])
    (out/'rebuild-report.json').write_text(json.dumps(report,indent=2))
    print('Smoke test only' if args.smoke else 'Training and export complete',out)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--data',type=Path,default=PROJECT.parent.parent/'work')
    p.add_argument('--download',action='store_true',help='Fetch or regenerate selected public pairs')
    p.add_argument('--smoke',action='store_true',help='Run two updates per stage to check the pipeline only')
    p.add_argument('--device',choices=['auto','mps','cpu','cuda'],default='auto')
    rebuild(p.parse_args())
