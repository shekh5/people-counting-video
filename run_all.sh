#!/usr/bin/env bash
# Runs the whole pipeline on one video.
#
#   ./run_all.sh                     -> synthetic test video (made first if missing)
#   ./run_all.sh my_video.mp4        -> any video; settings are worked out automatically
#                                       (saved as params_<name>.json, reused next time)
#   ./run_all.sh my_video.mp4 my_gt.csv params_x.json
#                                    -> choose the ground-truth file and/or settings yourself
#
# Ground truth defaults to <video name>_gt.csv next to the video. If it exists,
# the run also measures counting error and compares settings.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
PY="$ROOT/.venv/bin/python"
abspath() { [[ "$1" = /* ]] && echo "$1" || echo "$PWD/$1"; }

if [[ $# -eq 0 ]]; then
  VIDEO="$ROOT/data/synthetic/synthetic.mp4"
  GT="$ROOT/data/synthetic/synthetic_gt.csv"
  PARAMS="$ROOT/params.json"
  [[ -f "$VIDEO" ]] || "$PY" "$ROOT/src/make_synthetic.py" --out "$ROOT/data/synthetic"
else
  VIDEO="$(abspath "$1")"
  [[ -f "$VIDEO" ]] || { echo "Video not found: $VIDEO"; exit 1; }
  GT="$(abspath "${2:-${1%.*}_gt.csv}")"
  PARAMS="${3:-}"
fi
NAME="$(basename "${VIDEO%.*}")"
OUT="$ROOT/outputs/$NAME"

if [[ -z "$PARAMS" ]]; then
  PARAMS="$ROOT/params_$NAME.json"
  if [[ -f "$PARAMS" ]]; then
    echo "== Using saved settings $PARAMS (delete it to re-detect)"
  else
    echo "== Working out settings from the video"
    "$PY" "$ROOT/src/auto_params.py" --video "$VIDEO" --out "$PARAMS" --base "$ROOT/params.json"
    echo "   Check the line in ${PARAMS%.json}_preview.png; edit $PARAMS to change it."
  fi
else
  PARAMS="$(abspath "$PARAMS")"
fi

MASKS=()
[[ "$VIDEO" == "$ROOT/data/synthetic/"* ]] && MASKS=(--gt-masks "$ROOT/data/synthetic/synthetic_gt_masks.npz")
TOL=$("$PY" -c "import json,sys;print(json.load(open(sys.argv[1]))['evaluation']['match_tolerance_frames'])" "$PARAMS")
FRAMES=$("$PY" -c "import cv2,sys;print(int(cv2.VideoCapture(sys.argv[1]).get(cv2.CAP_PROP_FRAME_COUNT)))" "$VIDEO")

echo "== Task 1: foreground detection"
"$PY" "$ROOT/src/task1_foreground.py" --video "$VIDEO" --params "$PARAMS" --out "$OUT/task1" ${MASKS[@]+"${MASKS[@]}"} > /dev/null
echo "== Task 2: line counting"
"$PY" "$ROOT/src/task2_count.py" --video "$VIDEO" --params "$PARAMS" --out "$OUT/task2"
cp "$PARAMS" "$OUT/params_used.json"

if [[ -f "$GT" ]]; then
  echo "== Evaluation vs ground truth ($GT)"
  "$PY" "$ROOT/src/evaluate.py" --pred "$OUT/task2/pred_events.csv" --gt "$GT" --out "$OUT/eval" --tol "$TOL" --frames "$FRAMES"
  echo "== Parameter comparison"
  "$PY" "$ROOT/src/sweep.py" --video "$VIDEO" --gt "$GT" --out "$OUT/sweep" --params "$PARAMS" --tol "$TOL" ${MASKS[@]+"${MASKS[@]}"}
  rm -rf "$OUT/sweep/_tmp"
else
  echo "No ground truth at $GT, so counting error was not measured. To make it:"
  echo "  \"$PY\" \"$ROOT/src/annotate.py\" --video \"$VIDEO\" --out \"$GT\" --params \"$PARAMS\""
fi
echo "Done -> $OUT"
