"""Verify the exported Docker archive and run one held-out field per modality."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import subprocess
import tarfile
import tempfile
import time
import xml.etree.ElementTree as ET
import zipfile

import numpy as np
import onnxruntime as ort
import tifffile
from runtime import CHANNELS, scale, tiled, geometry

def apply(x,method):
    if method=='v2':return x
    if method.startswith('gamma'):
        return np.power(x,np.float32(int(method[-2:])/10))
    def smooth(a):
        b=np.pad(a,((0,0),(1,1)),mode='reflect')
        b=(b[:,:-2]+2*b[:,1:-1]+b[:,2:])*.25
        b=np.pad(b,((1,1),(0,0)),mode='reflect')
        return (b[:-2]+2*b[1:-1]+b[2:])*.25
    a=smooth(x)
    if method=='soft':return a
    if method=='smooth':return smooth(smooth(a))
    if method=='detail':return np.clip(x+.5*(x-a),0,1)
    raise ValueError(method)



def check(value, message):
    if not value:
        raise ValueError(message)


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def inspect_archive(path, tag):
    with tarfile.open(path) as tar:
        def blob(key):
            stream = tar.extractfile(key)
            check(hashlib.file_digest(stream, 'sha256').hexdigest() == Path(key).name, key)
            return tar.extractfile(key)

        entry, = json.load(tar.extractfile('manifest.json'))
        check(tag in entry['RepoTags'], 'Unexpected image tag')
        config = json.load(blob(entry['Config']))
        check((config['os'], config['architecture']) == ('linux', 'amd64'), 'Wrong platform')
        for key in entry['Layers']:
            blob(key).close()
        with tarfile.open(fileobj=tar.extractfile(entry['Layers'][-1])) as layer:
            for name in ['model.onnx', 'model.h5', 'runtime.py', 'bundle.json']:
                check(layer.extractfile('opt/warp/' + name).read() == Path(name).read_bytes(),
                      'Local file differs from archive: ' + name)
    image, = json.loads(subprocess.check_output(['docker', 'image', 'inspect', tag]))
    check(image['RootFS']['Layers'] == config['rootfs']['diff_ids'], 'Different image layers')
    for key in ['User', 'Entrypoint', 'WorkingDir', 'Env', 'Cmd']:
        check(config['config'].get(key) == image['Config'].get(key), 'Different ' + key)
    return dict(archive_sha256=digest(path), image_id=image['Id'], graph_sha256=digest(Path('model.onnx')),
                archive_bytes=path.stat().st_size, platform='linux/amd64')


def run_case(root, cfg, session, row, image_id):
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        source = Path(tmp).resolve() / 'input'
        dest = source.parent / 'output'
        folder = source / 'images' / 'organelles-transmitted-light-ome-tiff'
        folder.mkdir(parents=True)
        dest.mkdir()
        dest.chmod(0o777)
        modality = row['modality']
        with zipfile.ZipFile(root / ('subset-' + row['study'] + '.zip')) as archive:
            raw = archive.read(row['files'][modality])
        (folder / 'case.ome.tiff').write_bytes(raw)
        image = scale(tifffile.imread(io.BytesIO(raw)).squeeze())
        check(list(image.shape) == row['shape'], 'Unexpected input shape')
        command = ['docker','run','--rm','--platform=linux/amd64','--network=none',
                   '--read-only','--cap-drop=ALL','--security-opt=no-new-privileges',
                   '--cpus=2','--memory=2g','--pids-limit=128',
                   '-v',str(source)+':/input:ro','-v',str(dest)+':/output:rw',image_id]
        start = time.monotonic()
        message = subprocess.check_output(command, timeout=600, text=True)
        elapsed = time.monotonic() - start
        timing = json.loads(message.splitlines()[-1])
        check(timing['shape'] == [4,*image.shape], 'Invalid reported shape')
        ref = tiled(lambda x:session.run(None, {'image':x})[0], image, **cfg['tiling'])
        for i in (2,3):ref[i]=apply(ref[i],'smooth')
        expected = [dest / cfg['directories'][c] / 'case.ome.tiff' for c in CHANNELS]
        check(set(expected) == {p for p in dest.rglob('*') if p.is_file()}, 'Unexpected outputs')
        with tifffile.TiffFile(io.BytesIO(raw)) as src:
            original=ET.fromstring(src.ome_metadata).find('.//{*}Pixels')
        errors = {}
        for i, path in enumerate(expected):
            with tifffile.TiffFile(path) as tf:
                a = tf.asarray()
                check(tf.is_ome and len(tf.series)==1 and tf.series[0].axes=='YX', str(path))
                check(tf.pages[0].is_tiled and tf.pages[0].tilewidth==tf.pages[0].tilelength==128,'Tile layout')
                pixels=ET.fromstring(tf.ome_metadata).find('.//{*}Pixels')
                for key, val in original.attrib.items():
                    if key.startswith('PhysicalSize'):
                        check(pixels.get(key)==val,'Pixel size mismatch '+key)
                channel, = ET.fromstring(tf.ome_metadata).findall('.//{*}Channel')
                check(channel.get('Name') == CHANNELS[i], 'Incorrect OME channel name')
            check(a.dtype == np.uint16 and a.shape == image.shape and np.ptp(a)>0, str(path))
            error = float(np.max(np.abs(a.astype(np.float32) / 65535 - ref[i])))
            check(np.isfinite(error) and error < .0002, 'Disagreement with host: '+str(error))
            errors[CHANNELS[i]] = error
        subprocess.run([str(root/'validation-env/bin/python'),'validate_outputs.py',str(dest)],check=True)
        settings=cfg['tiling']
        core=geometry(image.shape,settings['tile'],settings['halo'],settings.get('adaptive',False))
        tile_shape=[side+2*settings['halo'] for side in core]
        return dict(tile_shape=tile_shape,field=row['id'], modality=modality, shape=list(image.shape),
                    runtime_s=timing['seconds'], docker_wall_s=round(elapsed,3),
                    max_abs_error=errors, input_sha256=hashlib.sha256(raw).hexdigest())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--archive',type=Path,default=Path('../../work/best-focus-v2.tar'))
    p.add_argument('--tag',default='lmc-warp:best-focus-v2')
    p.add_argument('--root',type=Path,default=Path('../../work'))
    p.add_argument('--out',type=Path,default=Path('runs/offline-v2.json'))
    args = p.parse_args()
    cfg = json.loads(Path('bundle.json').read_text())
    info = inspect_archive(args.archive, args.tag)
    check(cfg['sha256']==info['graph_sha256'] and cfg['channels']==CHANNELS,'Invalid bundle')
    print(info, flush=True)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    session = ort.InferenceSession('model.onnx', opts, providers=['CPUExecutionProvider'])
    training = json.loads((Path(cfg['checkpoint']).parent / 'config.json').read_text())
    cases = []
    for study in ['02','57','08','21']:
        row = json.loads((args.root/'fields'/f'study{study}.json').read_text())['rows'][0]
        check(row['study'] not in training['studies'], 'Field is from a training study')
        result = run_case(args.root, cfg, session, row, info['image_id'])
        print(result, flush=True)
        cases.append(result)
    check({r['modality'] for r in cases} == {'bf','pc','dic'}, 'Missing modality')
    info.update(comparable_wall_s=round(np.mean([c['docker_wall_s'] for c in cases[:3]]),3),
                cases=cases, cpu_limit=2, memory_limit_gib=2, network=False,
                interface=cfg['interface'], mean_wall_s=round(np.mean([c['docker_wall_s'] for c in cases]),3))
    args.out.write_text(json.dumps(info,indent=2,allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
