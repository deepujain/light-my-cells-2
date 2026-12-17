#!/bin/bash
set -eu
for m in focus whole attention quantized structure fiber; do
  until grep -qs "COMPLETED $m" "$m.log"; do sleep 8; done
  if ! test -f "cache/dev/$m/summary.json"; then env/bin/python -u assess.py "$m"; fi
  echo "evaluated $m"
done
env/bin/python report.py dev v3 v4 focus whole attention quantized structure fiber
