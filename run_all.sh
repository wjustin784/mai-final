#!/usr/bin/env bash
# 3 datasets x 4 methods. Usage: bash run_all.sh [LIMIT] [extra run.py args]
set -euo pipefail
cd "$(dirname "$0")"
LIMIT="${1:-300}"; shift || true
python run.py --dataset visualpuzzles doyouseeme mathvision \
              --method baseline pai vti vcd --limit "$LIMIT" "$@"
python summarize.py
