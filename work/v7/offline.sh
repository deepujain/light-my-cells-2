#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"/release
tag=lmc-warp:best-focus-v7
docker build --platform=linux/amd64 -t "$tag" .
docker save -o ../v7.tar "$tag"
../../lmc-venv/bin/python -u offline_suite.py --archive ../v7.tar --root ../.. --out ../offline-v7.json --tag "$tag"
