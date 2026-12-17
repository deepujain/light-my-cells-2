set -eu
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PY=../../lmc-venv/bin/python
$PY -u protocol.py
$PY -u train_heads.py dev.json 60 final
$PY -u choose.py
