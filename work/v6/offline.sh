#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"/release
tag=lmc-warp:best-focus-v6
docker build --platform=linux/amd64 -t "$tag" .
docker save -o ../v6.tar "$tag"
../../lmc-venv/bin/python -u offline_suite.py --archive ../v6.tar --root ../.. --out ../offline-v6.json --tag "$tag"
