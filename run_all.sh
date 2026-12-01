#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
python -m unittest discover -s tests
python leak.py
python bench_ours.py
python bench_base.py
