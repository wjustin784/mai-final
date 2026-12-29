#!/usr/bin/env bash
# PAI / VCD probe experiments (docs/probe_experiment.md). Needs the same GPU environment as run_all.sh.
#   bash run_probe.sh quick    a few questions of everything, into runs_probe_quick/ (not committed)
#   bash run_probe.sh          the full experiment, into runs_probe/
# Safe to interrupt: the same command continues where it stopped.
set -euo pipefail
cd "$(dirname "$0")"
if [[ "${1:-}" == quick ]]; then
    OUT=runs_probe_quick; SCENES=8; ALTERED=8; ORIGINAL=8; FACTS_LIMIT=(--limit 40); PROBE=(--limit 8)
elif [[ $# -eq 0 ]]; then
    OUT=runs_probe; SCENES=180; ALTERED=240; ORIGINAL=120; FACTS_LIMIT=(); PROBE=()
else
    echo "usage: bash run_probe.sh [quick]" >&2; exit 2
fi
PY="${PYTHON:-python}"
ATTN=(--method pai --tag pai_attn --set pai.use_cfg=false)
CFG=(--method pai --tag pai_cfg --set pai.use_attn=false)
S=(--dataset scenes_none scenes_correct scenes_wrong --limit "$SCENES" --out "$OUT")
V=(--dataset vlmbias --limit "$ALTERED" --out "$OUT")
F=(--dataset visualpuzzles mathvision --facts facts/facts_all.json --out "$OUT/facts" "${FACTS_LIMIT[@]}")

"$PY" -m unittest tests.test_probe
"$PY" probe.py --out "$OUT/probe" "${PROBE[@]}"
"$PY" run.py "${S[@]}" --method baseline pai vcd
"$PY" run.py "${V[@]}" --method baseline vcd pai
"$PY" run.py --dataset vlmbias_original --limit "$ORIGINAL" --out "$OUT" --method baseline vcd pai
"$PY" run.py "${S[@]}" "${ATTN[@]}"
"$PY" run.py "${S[@]}" "${CFG[@]}"
"$PY" run.py "${F[@]}" "${ATTN[@]}"
"$PY" run.py "${F[@]}" "${CFG[@]}"
"$PY" run.py "${V[@]}" --method vcd --tag vcd_n700 --set vcd.noise_step=700
"$PY" run.py "${V[@]}" --method vcd --tag vcd_n900 --set vcd.noise_step=900
"$PY" analyze_probe.py --runs "$OUT" > "$OUT/tables.md"
echo "Done: $OUT/tables.md"
