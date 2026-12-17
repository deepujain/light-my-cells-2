#!/bin/bash
set -euo pipefail
cd "$HOME/v5"
export OMP_NUM_THREADS=3
export OPENBLAS_NUM_THREADS=1
until test -s cache/dev/fiber/summary.json; do sleep 12; done
python=env/bin/python
date -u
$python -u select_ensemble.py all v4 v3 focus whole attention quantized structure fiber
$python -u choose.py shortlist
$python -u blend.py shortlist dev --n 40 >shortlist.log
$python -u choose.py freeze
date -u
sha256sum choices-frozen.json > frozen.sha256
for group in dev check fresh; do
    sha256sum -c frozen.sha256
    $python -u blend.py frozen "$group" >"score-$group.log"
    echo "Finished $group"
    tail -8 "score-$group.log"
done
date -u
echo 'EVALUATION COMPLETE'
