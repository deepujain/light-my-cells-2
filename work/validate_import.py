from pathlib import Path
import tempfile
import panimg
from panimg.image_builders.tiff import image_builder_tiff
if __name__=='__main__':
    for label in ['output','v2']:
        root=Path('work/representative',label).resolve()
        with tempfile.TemporaryDirectory() as out:
            result=panimg.convert(input_directory=root,output_directory=Path(out),builders=[image_builder_tiff],post_processors=[])
            print(label, 'new images',len(result.new_images),'consumed',len(result.consumed_files), flush=True)
            print(str(result.file_errors)[:340])
