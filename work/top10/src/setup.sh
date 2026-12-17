#!/bin/bash
set -eu
cd "$HOME/top10"
python3 - <<'PY'
import urllib.request,json,hashlib,zipfile,io,os
urls=json.load(urllib.request.urlopen("https://pypi.org/pypi/uv/0.8.22/json"))["urls"]
u=next(x for x in urls if 'manylinux' in x['filename'] and 'x86_64' in x['filename'])
d=urllib.request.urlopen(u['url']).read()
assert hashlib.sha256(d).hexdigest()==u["digests"]["sha256"]
z=zipfile.ZipFile(io.BytesIO(d))
with open("uv","wb") as f:f.write(z.read(next(i for i in z.namelist() if i.endswith('/uv'))))
os.chmod("uv",0o700)
PY
./uv venv --python /usr/bin/python3 env
./uv pip install --python env/bin/python numpy==1.26.4 tifffile==2024.8.30 imagecodecs==2024.9.22 scikit-image==0.24.0
./uv pip install --python env/bin/python torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
env/bin/python -c "import torch; print(torch.cuda.get_device_name())"
timeout 3000 env/bin/python -u download.py > download.log 2>&1
