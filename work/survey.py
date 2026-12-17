import sys,json,zipfile,collections
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0,'outputs/light-my-cells-starter')
from sample import fetch, SOURCE, PATTERN
root=Path('work')
entries={i['path']:i for i in json.loads((root/'hf-tree.json').read_text())}
def scan(st):
 name='Study_'+st+'.zip'
 size=entries[name]['size']
 path=root/('tail'+st)
 try:
  if not path.exists():
   data=fetch(SOURCE+'/'+name,size-524288,size)
   path.write_bytes(data)
  with zipfile.ZipFile(path) as z:
   fields=collections.defaultdict(dict)
   for item in z.infolist():
    m=PATTERN.fullmatch(Path(item.filename).name)
    if m and '__MACOSX' not in item.filename:
     f,c,lev=m.groups()
     fields[f][c]=item.file_size
   print(st,len(fields),next(iter(fields.values()),z.namelist()[:2]),flush=True)
 except Exception as e:print(st,str(e)[:110],flush=True)
with ThreadPoolExecutor(4) as pool:list(pool.map(scan,sys.argv[1:]))
