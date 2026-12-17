#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"/release
tag=lmc-warp:best-focus-v5
docker build --platform=linux/amd64 -t "$tag" .
docker save -o ../v5.tar "$tag"
../../lmc-venv/bin/python -u offline_suite.py --archive ../v5.tar --root ../.. --out ../offline-v5.json --tag "$tag"
