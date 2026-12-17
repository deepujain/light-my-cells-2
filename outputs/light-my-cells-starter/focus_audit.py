"""Cross-check cached focal pairs against table, ZIP member and TIFF metadata."""
import argparse
from collections import Counter
import hashlib
import io
import json
from pathlib import Path
import xml.etree.ElementTree as ET
import zipfile
import numpy as np
import tifffile
from focus_pairs import load_table, TABLE, SHA
from sample import member, PATTERN


def audit(root):
    table=load_table(root/'planes.csv')
    summary={'source':TABLE,'sha256':SHA,'study_records':{}}
    checks=Counter()
    for p in sorted((root/'focus').glob('study*.json')):
        st=p.stem[-2:]
        study=json.loads(p.read_text())
        summary['study_records'][st]=study
        with zipfile.ZipFile(root/('tail'+st)) as z:
            for row in study['rows']:
                for c,name in row['files'].items():
                    f,channel,level=PATTERN.fullmatch(Path(name).name).groups()
                    if (f!=row['field'] or channel.lower()!=c or int(level)!=row['levels'][c]
                            or {int(level)}!=table[st,f,c]):
                        raise ValueError('Inconsistent annotation '+name)
                    if not (root/'members'/st/Path(name).name).exists():
                        raise FileNotFoundError(name)
                    _,content=member(st,root,z.getinfo(name))
                    with tifffile.TiffFile(io.BytesIO(content)) as tf:
                        if list(tf.series[0].shape)!=row['shape']:
                            raise ValueError('Unexpected shape '+name)
                        plane=ET.fromstring(tf.ome_metadata).find('.//{*}Plane')
                        if plane is None or 'TheZ' not in plane.attrib:
                            checks['missing_TheZ']+=1
                        elif int(plane.get('TheZ'))==int(level):
                            checks['matching_TheZ']+=1
                        else:
                            checks['other_TheZ']+=1
                        if (st,f,c)==('02','43','nucleus') and (root/'ebi-nucleus.ome.tiff').is_file():
                            a=tf.asarray()
                            b=tifffile.imread(root/'ebi-nucleus.ome.tiff')
                            if not np.array_equal(a,b):
                                raise ValueError('Public reference differs')
                            summary['pixel_check']=dict(file=name,sha256=hashlib.sha256(a.tobytes()).hexdigest(),
                                source='https://ftp.ebi.ac.uk/biostudies/fire/S-BIAD/047/S-BIAD1047/Files/Images/Study_2/image_43_Nucleus.ome.tiff')
    summary['metadata_counts']=dict(checks)
    print(summary['metadata_counts'])
    Path('runs/focus-provenance.json').write_text(json.dumps(summary,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path('../../work'))
    audit(p.parse_args().root)
