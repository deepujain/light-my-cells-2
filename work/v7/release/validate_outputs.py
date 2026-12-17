"""Verify TIFF socket output with panimg 0.20.0 and compare the encoded pixel sizes."""
from pathlib import Path
import sys
import math
import xml.etree.ElementTree as ET
import tifffile
from panimg.image_builders.tiff import GrandChallengeTiffFile, _load_with_tiff, image_builder_tiff
from panimg.exceptions import UnconsumedFilesException

def validate(root):
    paths=list(root.rglob('*.tiff'))
    if len(paths)!=4:
        raise ValueError('Expected four TIFFs')
    for p in paths:
        f=_load_with_tiff(gc_file=GrandChallengeTiffFile(path=p))
        f.validate()
        accepted=[]
        try:
            for image in image_builder_tiff(files={p}):
                accepted.append(image)
        except UnconsumedFilesException:
            # An optional secondary reader may be absent even when TIFF ingestion succeeded.
            if not accepted:
                raise
        if len(accepted)!=1 or accepted[0].consumed_files!={p.absolute()}:
            raise ValueError('panimg failed to consume '+str(p))
        with tifffile.TiffFile(p) as tf:
            pixel=ET.fromstring(tf.ome_metadata).find('.//{*}Pixels')
            for axis,size in [('X',f.voxel_width_mm),('Y',f.voxel_height_mm)]:
                key='PhysicalSize'+axis
                units={'µm':1e-3,'μm':1e-3,'nm':1e-6,'mm':1,'cm':10,'m':1000}
                if key in pixel.attrib:
                    expected=float(pixel.get(key))*units[pixel.get(key+'Unit','µm')]
                    if not math.isclose(size,expected,rel_tol=1e-5):
                        raise ValueError((p,axis,size,expected))
    print('panimg accepted four TIFFs and pixel sizes')
if __name__=='__main__':
    validate(Path(sys.argv[1]))
