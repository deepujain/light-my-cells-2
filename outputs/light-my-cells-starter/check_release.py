"""Validate the local candidate, its frozen comparison and offline evidence."""
from pathlib import Path
import argparse
import hashlib
import gzip
import json
from confirm import summarize,check


def checksum(path):
    with (gzip.open(path,'rb') if path.suffix=='.gz' else path.open('rb')) as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def verify(archive,offline):
    def read(file):
        return json.loads(Path(file).read_text())
    plan=read('runs/confirmation-plan.json')
    frozen=read('runs/confirmation/frozen.json')
    predictions=read('runs/confirmation/predictions.json')
    check(frozen['plan_sha256']==checksum(Path('runs/confirmation-plan.json')),'Plan changed')
    summary=summarize(plan,frozen,predictions)
    check(summary==read('runs/confirmation/summary.json') and summary['passes_numeric_rule'],
          'Performance comparison is inconsistent or fails the selection rule')
    bundle=read('bundle.json')
    checkpoint=Path(bundle['checkpoint'])
    check(checksum(checkpoint)==frozen['models']['averaged-average'],'Wrong checkpoint')
    original=read('runs/fixed-tiles/bundle.json')
    check(original['tiling']==plan['baseline']['tiling'],'Reference settings have changed')
    check(original['checkpoint']==bundle['checkpoint'] and original['blend'] is None and bundle['blend'] is None,
          'Different networks in fixed and adaptive exports')
    check(bundle['tiling']=={**original['tiling'],'tile':864,'adaptive':True,'flip':True},'Unexpected adaptive settings')
    parity=read('runs/tile-parity-v2.json')
    check(parity['original']==checksum(Path('runs/fixed-tiles/model.onnx'))==original['sha256'] and
          parity['adaptive']==bundle['sha256'] and parity['settings']==bundle['tiling'],'Wrong parity evidence')
    sizes={tuple(row['shape']) for row in parity['cases'] if not row['field'].startswith('random-')}
    check(len(sizes)>=8 and len(parity['cases'])>=12,'Missing geometry cases')
    for row in parity['cases']:
        check(set(row['errors'])==set(bundle['channels']),'Missing parity channel')
        for err in row['errors'].values():
            check(0<=err['max_abs']<=1e-5 and 0<=err['max_uint16']<=1,'Tile error exceeds tolerance')
    check(bundle['max_abs_export_error']<1e-4,'ONNX export error too high')
    suite=read(offline)
    check(suite['archive_sha256']==checksum(archive),'Archive digest mismatch')
    check(suite['graph_sha256']==checksum(Path('model.onnx'))==bundle['sha256'],'Graph digest mismatch')
    check(suite['network'] is False and suite['platform']=='linux/amd64','Wrong test environment')
    check(suite['memory_limit_gib']==2 and suite['cpu_limit']==2,'Unexpected test limits')
    check(any(row['tile_shape']==[864,864] for row in suite['cases']),'Missing largest tile case')
    check(len(suite['cases'])==4 and {r['modality'] for r in suite['cases']}=={'bf','pc','dic'},
          'Missing test case')
    previous=read('runs/fixed-tiles/offline-suite.json')
    check(previous['graph_sha256']==original['sha256'],'Unexpected baseline')
    for old,case in zip(previous['cases'],suite['cases'][:3],strict=True):
        check(old['input_sha256']==case['input_sha256'],'Benchmark inputs differ')
    for case in suite['cases']:
        check(set(case['max_abs_error'])==set(bundle['channels']),'Missing channel')
        check(all(0<=v<.0002 for v in case['max_abs_error'].values()),'Unexpected host discrepancy')
    for split in ['development','separate']:
        comp=read('runs/flip-'+split+'.json')
        check(comp['weights_sha256']['averaged-average']==checksum(checkpoint),'Wrong flip checkpoint')
        check(comp['powers']==bundle['tiling']['powers'],'Wrong channel calibration')
        check(comp['rank']['averaged-average-flip-cal']['mean_position']<1.5,'Flip comparison failed')
    check(max(row['docker_wall_s'] for row in suite['cases'])<300,'Local case too slow')
    print('Verified local release',suite['archive_sha256'],suite['mean_wall_s'],'s mean wall time')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--archive',type=Path,default=Path('../Light-My-Cells-2-Best-Focus-v2.tar.gz'))
    p.add_argument('--offline',type=Path,default=Path('runs/offline-v2.json'))
    args=p.parse_args()
    verify(args.archive,args.offline)
