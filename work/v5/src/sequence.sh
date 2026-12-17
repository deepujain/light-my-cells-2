#!/bin/bash
set -eu
cd "$HOME/v5"
until test -x env/bin/python && test -s download.log; do sleep 5; done
until env/bin/python -c "from download import TRAIN,DEV;from pathlib import Path; counts=lambda ss:sum(1 for p in Path('db').glob('s*.json') if p.name[1:3] in ss);print(counts(TRAIN),counts(DEV));assert counts(TRAIN)>=340 and counts(DEV)>=24" 2>/dev/null; do sleep 10; done
run_stage(){
    stage="$1"
    shift
    if grep -qs 'COMPLETED' "$stage.log";then return;fi
    echo "begin $stage" "$(date -u)"
    env/bin/python -u fit.py --out "$stage" "$@" > "$stage.log" 2>&1
    grep "COMPLETED" "$stage.log"
}
run_stage focus --steps 4500 --minimum 340 --lr .00024 --patch 512
until grep -q '^complete ' download.log; do sleep 10; done
run_stage attention --init focus/best.pt --kind attention --steps 6500 --patch 512 --batch 10 --lr .00034 --seed 379
run_stage quantized --init focus/best.pt --kind quantized --steps 3500 --patch 512 --lr .00026 --seed 411
run_stage structure --init focus/best.pt --kind expert --steps 6500 --patch 640 --batch 8 --lr .00032 --seed 521 --weights 1.5 2.3 .55 .55
run_stage fiber --init focus/best.pt --kind expert --steps 6000 --patch 512 --batch 12 --lr .00032 --seed 547 --weights .45 .6 1.5 2.3
echo 'ALL COMPLETE'
