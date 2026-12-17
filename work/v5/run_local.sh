#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export MPLCONFIGDIR="$PWD/mplconfig"
mkdir -p "$MPLCONFIGDIR"
../lmc-venv/bin/python stability.py > sensitivity.log
cat sensitivity.log
../lmc-venv/bin/python plots.py
cd src
../../lmc-venv/bin/python make_package.py ../records frozen 0 release
../../lmc-venv/bin/python parity.py records release
