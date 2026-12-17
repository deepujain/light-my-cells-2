#!/bin/bash
set -euo pipefail
PYTHON=${PYTHON:-../../work/lmc-venv/bin/python}
DEVICE=${DEVICE:-auto}
TRAIN=(01 03 04 05 06 07 10 12 18 24 41 56 63 65)
DEV=(02 21 57 08 45 51 58)
FOCUS=(03 04 05 06 07 10 12 18 24)
if [[ ! -f runs/expanded/initial.pt ]]; then
  "$PYTHON" widen.py runs/averaged/average.pt --out runs/expanded
fi
train_capacity_variant() {
  "$PYTHON" learn.py --out "runs/$1" --init "$2" --width "$3" --context --studies "${TRAIN[@]}" \
    --holdout "${DEV[@]}" --focus-studies "${FOCUS[@]}" --balance-modality --device "$DEVICE" \
    --patch 224 --batch 5 --steps 1200 --lr .00016 --seed 2032
}
train_capacity_variant capacity24 runs/expanded/initial.pt 24
train_capacity_variant capacity16 runs/averaged/average.pt 16
"$PYTHON" compare.py runs/capacity24/step1200.pt runs/capacity16/step1200.pt runs/averaged/average.pt \
  --studies "${DEV[@]}" --focus-eval 02 21 08 --powers 1.5 1.65 1 1.6 --calibrated-only \
  --device "$DEVICE" --out runs/capacity-comparison.json
