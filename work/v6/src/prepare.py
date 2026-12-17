"""Check archive integrity and prepare paired 2D planes without extracting arbitrary files."""
import argparse
from collections import defaultdict
import hashlib
import io
import json
from pathlib import Path
import re
import zipfile

import numpy as np
import tifffile
from runtime import CHANNELS, scale

REV = 'fbf0de5f56089b2b9c5d3a072ed1b8995284dff8'
SOURCE = 'https://huggingface.co/datasets/developper669/lightmycells2/resolve/' + REV
ARCHIVES = {
 '36': (3946445138,'9d4feff2e3f3497021c34d10eedc8b28a26f85f7691753496fdbd965d4b15ed0'),
 '39': (2988320875,'c8a1d0c2187e98cc0a9df83a531788c33504be6c67a298ad7d4a64062e1d678c'),
 '43': (3972457594,'3833a9d7a197833c4512a2ecc73136be2ca5f5ed684d28343dfb3a7b42e6dde8'),
 '60': (6070930440,'e9fb471dc38f9459d861c401965dc09840197e739413218653ab6da1731878c3'),
 '62': (2654677500,'799da84f31435c7729e68cee099427a42250b06475ca15f300366e92aa1cd686'),
 '64': (3910637410,'f341c2a31b6690009bc6a40fc4f0e448e4316d97e9c13e5f011008722eb16c63'),
 '72': (7274791244,'c121f99d2a85891d2e5f72719559d990842cc65fe0cf088da76e05958997f61c'),
 '09': (3066051713,'e747ae4a9f6ad5f34be4e20ee01a3024f9f493abb5e6a492a5ef249b97baf1a7'),
 '14': (3198485101,'3f37c2a6acc250ac6994369bf5ad0fbbaf644b355688f9434a679e818ce4733a'),
 '15': (2126796359,'46ba567ef41150b2005395b6512a222e2265c17bcd0cc47d7b79fdd0b47dba95'),
 '19': (1270041606,'3e05be913fe1d9f4d96b24ef833b454bcee1844d59bdacedbbb47747a98201f1'),
 '22': (1122251211,'6524e5e11aca878853a84e8286705041cf33eb6baa543f05d798c79e7afb772b'),
 '28': (5232720027,'52c0940ff8850f22805c7bfbbe829c405511cbc5cd9b66ac214355e658cf6a10'),
 '13': (4088809322,'9dfc40a5d77d83dff6894b0870f764436c45a8aada7073c625c12558fed6a4dd'),
 '20': (1708920736,'14bb393ddd33ae199199a731b4fb835dfd2bda6129d0573ec3958becb84915ad'),
 '38': (3061806880,'90d31135fb5813d2ee6207a6f806122f7b68bf3059a2798d06365157888fdf33'),
 '42': (2431373474,'ed682128978d5c0431d9b637bf6fbd733745b7e9ad28051fe0c81d59618c3e16'),
 '66': (3975221155,'3790007cb9a226d324537080a3a36ec95363f340a1db25b9c4bfb43004f0eb63'),
 '73': (4179469301,'2d1022baeeff34b02231f3ff5b7f41afa35777ae8d9295ab924bc82d093ae587'),
 '05': (1039777526,'f9683bc83ecc35b3dccf59afad8689e92b08656d2d91fa6ec50a21a7eeaaf1d8'),
 '08': (3132596047,'4cf33bf6108080734bbbafc8e8649e4063cffd7e6e0c29b9e5cad22dc6ec4547'),
 '10': (4049402566,'cc9e413ebfec4ac85ede2e49584de95daa0ebc0d80f390f8b64c62d3a3d48f18'),
 '12': (3880844464,'6490454c713878789dac386eb28b2aceb2e899ca5349552bf9edbbcb3fddd635'),
 '41': (2997786910,'df8591259a2ef764eeeed8e7991018a9152a99655871286dc94f32278f04ec8a'),
 '45': (3631340940,'1b4a1d3bc5c770c6f7897e641e851fa146f381c75ac2d071ec78ba6ebc07c05d'),
 '51': (2766491382,'b2352fe140f7ea059af58537e36548ec24f13feae600030d170fd069771a5d3b'),
 '56': (1084019038,'392326c41d0f9fb9c3b1e30f7c3cb5c69bc2454abf3bcfdb46ad62c998d2cf2e'),
 '58': (1614828060,'15380361b132337d4f9beea877870978b3c49740557515b5b1824fc1ba8e992e'),
 '63': (2471925780,'eeee04fcc53979311e9ecfe2c5a1380ebbe0a1f8fb096b0d6785fe5b57fee885'),
 '65': (4145306817,'3c6b94b4e984b56f6bb2aa564c29b4227b66b43fba229712e7085a4aac681512'),
 '03': (1218883901,'ecc16e037e8a3aed5d5083033e86bc9c63e57000306e6bfb84396bc5d0b694a7'),
 '07': (1203189334,'9b689b5068d79aabf05666107609bf806cfd1884dca554111f33c292532d4009'),
 '18': (1347221462,'fc70669109cfb2ddc23f7d05e80c2a06e207ff1f6eac107daea8abf43804f4ca'),
 '24': (1312799334,'ccbd8cdb1326a1de8f45e87e62cf91776a4f8067dc67d463161544bf59a4cb82'),
 '01': (711833982,'b368cbb0769a5f492f918aa1123b9d8b497f05a015858835766b26cc9f1b1ff6'),
 '02': (705079688,'e346e88c9a9fde240addef36a758b5610df402204c8633af7865d6f7f6a5a345'),
 '04': (1505085095,'6a29f046284584d920c88685b0c7b362ccdc9e1ff21bf93b0adf7575aea98f8f'),
 '06': (863313560,'006e8a903232840ec2477e566986a419cf3d16f7fd416f10649d3c56fb74d122'),
 '21': (1150071264,'fa96e27914854768a0fface65d767f4107d19ed23b7305f5bcd441f14c1c2d5b'),
 '57': (978340341,'f46de7cbf99f0c30f643079ae41dbdadd1928a5054bff3dc41d4b5fa28dc31aa'),
}
INPUTS = ('bf','dic','pc')
PATTERN = re.compile(r'image_(\d+)_(bf|dic|pc|nucleus|mitochondria|actin|tubulin)_z(-?\d+)\.ome\.tiff?', re.I)


def extract(path, study, dest, subset=False):
    size, digest = ARCHIVES[study]
    if not subset and path.stat().st_size != size:
        raise ValueError(f'Incomplete {path}')
    with path.open('rb') as f:
        actual=hashlib.file_digest(f, 'sha256').hexdigest()
        if not subset and actual != digest:
            raise ValueError(f'Checksum mismatch {path}')
    dest.mkdir(exist_ok=True, parents=True)
    rows = []
    with zipfile.ZipFile(path) as z:
        groups = defaultdict(lambda: defaultdict(dict))
        for info in z.infolist():
            m = PATTERN.fullmatch(Path(info.filename).name)
            if not m or '__MACOSX' in info.filename:
                continue
            field, key, plane = m.groups()
            files = groups[field][int(plane)]
            if key.lower() in files or info.file_size > 256*1024**2:
                raise ValueError(info.filename)
            files[key.lower()] = info.filename
        for field, planes in sorted(groups.items()):
            levels = sorted(k for k, files in planes.items() if any(c in files for c in INPUTS))
            if not levels:
                continue
            # The central transmitted-light plane is an explicit approximation until
            # the organizers' focus metadata becomes available. Never choose by target.
            level = levels[len(levels)//2]
            files = planes[level]
            src = [c for c in INPUTS if c in files]
            if len(src)!=1 or not any(c in files for c in CHANNELS):
                continue
            key = f's{study}_f{field}_z{level}'
            def decode(name):
                raw = tifffile.imread(io.BytesIO(z.read(files[name]))).squeeze()
                return scale(raw)
            image = decode(src[0])
            data = np.zeros((5,*image.shape), dtype=np.float32)
            data[0] = image
            for i, c in enumerate(CHANNELS,1):
                if c in files:
                    t = decode(c)
                    if t.shape != image.shape:
                        raise ValueError(f'Shape mismatch in {key}')
                    data[i] = t
            # Float16 is only used for storage. Compute in float32.
            np.save(dest / (key+'.npy'), data.astype(np.float16), allow_pickle=False)
            rows.append(dict(id=key,study=study,field=field,z=level,modality=src[0],
                             shape=list(image.shape),mask=[int(c in files) for c in CHANNELS],
                             input_digest=hashlib.sha256(image.tobytes()).hexdigest(),
                             files=files))
    if not rows:
        raise ValueError(f'No paired fields in study {study}')
    record = dict(archive=f'{SOURCE}/Study_{study}.zip', source_sha256=digest, local_sha256=actual,
                  integrity='ZIP member CRC32' if subset else 'whole archive SHA256', rows=rows)
    (dest / f'study{study}.json').write_text(json.dumps(record, indent=2))
    print(f'Study {study}  {len(rows)} fields  {np.sum([r["mask"] for r in rows],0)}',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('studies', nargs='+', choices=list(ARCHIVES))
    p.add_argument('--root', type=Path, default=Path('../../work'))
    p.add_argument('--dest', type=Path, default=Path('../../work/fields'))
    args=p.parse_args()
    for st in args.studies:
        extract(args.root / ('study'+st+'.zip'), st, args.dest)
