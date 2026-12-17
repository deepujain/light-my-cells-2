#!/bin/bash
# Run from the project folder in a clean copy containing the original selected checkpoint.
set -euo pipefail
PYTHON=${PYTHON:-../../work/lmc-venv/bin/python}
DEVICE=${DEVICE:-auto}
TRAIN=(01 03 04 05 06 07 10 12 18 24 41 56 63 65)
DEV=(02 21 57 08 45 51 58)
FOCUS=(03 04 05 06 07 10 12 18 24)
PARENT=runs/diverse/step1600.pt
"$PYTHON" focus_pairs.py 02 21 08 "${FOCUS[@]}"
"$PYTHON" focus_audit.py
train_opts=(--context --studies "${TRAIN[@]}" --holdout "${DEV[@]}" --patch 224 --batch 5
  --steps 1200 --device "$DEVICE" --seed 2029 --init "$PARENT" --lr 0.00028 --balance-modality --multiscale)
"$PYTHON" learn.py "${train_opts[@]}" --out runs/scales
"$PYTHON" learn.py "${train_opts[@]}" --out runs/focal --focus-studies "${FOCUS[@]}"
"$PYTHON" refresh_stats.py "$PARENT" --out runs/native-control --device "$DEVICE"
"$PYTHON" refresh_stats.py runs/focal/step1200.pt --out runs/native-focal --device "$DEVICE"
"$PYTHON" average_weights.py "$PARENT" runs/focal/step1200.pt --out runs/averaged
evaluate_focus_model() {
  "$PYTHON" compare.py "$1" --studies "${DEV[@]}" --calibrated-only --powers 1.5 1.65 1 1.6 \
    --focus-eval 02 21 08 --device "$DEVICE" --out "runs/$2.json"
}
evaluate_focus_model "$PARENT" focus-control
evaluate_focus_model runs/scales/step1200.pt focus-scales
evaluate_focus_model runs/focal/step1200.pt focus-added
evaluate_focus_model runs/native-control/native.pt native-control
evaluate_focus_model runs/native-focal/native.pt native-focal
evaluate_focus_model runs/averaged/average.pt focus-average
"$PYTHON" benchmark.py runs/{focus-control,focus-scales,focus-added,native-control,native-focal,focus-average}.json --out runs/focus-comparison.json
