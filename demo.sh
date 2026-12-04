#!/usr/bin/env bash
# Quick live demo (~10-20 s): Task 1 + Task 2 + evaluation on the real video,
# without the slow settings comparison. Then opens the key outputs.
#   ./demo.sh                      -> real video with saved settings
#   ./demo.sh my_params.json       -> same video with settings you just edited
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
PY="$ROOT/.venv/bin/python"
VIDEO="$ROOT/data/vtest/vtest.avi"
GT="$ROOT/data/vtest/vtest_gt.csv"
PARAMS="${1:-$ROOT/params_vtest.json}"
OUT="$ROOT/outputs/demo"
[[ -f "$VIDEO" ]] || "$ROOT/get_data.sh"
TOL=$("$PY" -c "import json,sys;print(json.load(open(sys.argv[1]))['evaluation']['match_tolerance_frames'])" "$PARAMS")

echo "== Task 1: background subtraction + morphology"
"$PY" "$ROOT/src/task1_foreground.py" --video "$VIDEO" --params "$PARAMS" --out "$OUT/task1" > /dev/null
echo "== Task 2: tracking + line counting"
"$PY" "$ROOT/src/task2_count.py" --video "$VIDEO" --params "$PARAMS" --out "$OUT/task2" > /dev/null
echo "== Evaluation against the hand-made ground truth (30 crossings)"
"$PY" "$ROOT/src/evaluate.py" --pred "$OUT/task2/pred_events.csv" --gt "$GT" --out "$OUT/eval" --tol "$TOL" --frames 795

if [[ "$(uname)" == "Darwin" && -z "${NO_OPEN:-}" ]]; then
  open "$(ls "$OUT"/task1/stages_frame*.png | sed -n 2p)" "$OUT/task2/task2_counting.mp4" "$OUT/eval/cumulative_counts.png"
fi
echo "Outputs in $OUT"
