#!/bin/bash
set -eu
cd "$HOME/v5"
grep -q 'EVALUATION COMPLETE' final-eval.log
grep -q 'ALL COMPLETE' sequence.log
./uv pip freeze --python env/bin/python > packages.txt
sha256sum *.py *.sh *.log *.json *.pt packages.txt official-focus-v3.zip db/*.json cache/dev/*/summary.json frozen.sha256 focus/* whole/* attention/* quantized/* structure/* fiber/* >manifest.sha256
tar -cf records.tar manifest.sha256 *.py *.sh *.log *.json *.pt packages.txt official-focus-v3.zip db/*.json cache/dev/*/summary.json frozen.sha256 focus whole attention quantized structure fiber
sha256sum records.tar
du -h records.tar
date -u
