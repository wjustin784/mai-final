#!/usr/bin/env bash
# Noise floor and boundary signals (docs/boundary_experiment.md). Each part needs one GPU and can run on its own:
#   bash run_boundary.sh quick      a few questions of every part, into runs_boundary_quick/ (not committed)
#   bash run_boundary.sh signals | reworded | sample1 | sample2
#   bash run_boundary.sh all        the four parts one after another
#   bash run_boundary.sh tables     tables only, no GPU
# Safe to interrupt: the same command continues where it stopped.
set -euo pipefail
cd "$(dirname "$0")"
PY="${PYTHON:-python}"
OUT=runs_boundary; N=300

part() {
    local gen=("$PY" run.py --dataset visualpuzzles doyouseeme mathvision --limit "$N" --out "$OUT")
    case "$1" in
        signals)  "$PY" boundary.py --limit "$N" --out "$OUT/signals" ;;
        reworded) "${gen[@]}" --method baseline --tag reworded --set prompt=cot_reworded ;;
        sample1)  "${gen[@]}" --method sample --tag sample1 --set sample.draw=1 ;;
        sample2)  "${gen[@]}" --method sample --tag sample2 --set sample.draw=2 ;;
        tables)   mkdir -p "$OUT"; "$PY" analyze_boundary.py --runs "$OUT" > "$OUT/tables.md"; echo "Done: $OUT/tables.md" ;;
        *)        echo "usage: bash run_boundary.sh quick|signals|reworded|sample1|sample2|all|tables" >&2; exit 2 ;;
    esac
}

case "${1:-}" in
    quick) OUT=runs_boundary_quick; N=8
           "$PY" -m unittest tests.test_boundary
           for p in signals reworded sample1 sample2 tables; do part "$p"; done ;;
    all)   for p in signals reworded sample1 sample2 tables; do part "$p"; done ;;
    *)     part "${1:-}" ;;
esac
