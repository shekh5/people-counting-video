#!/usr/bin/env bash
# Runs the whole pipeline on one video.
#   ./run_all.sh                                  -> synthetic test video (makes it first)
#   ./run_all.sh data/vtest/vtest.avi data/vtest/vtest_gt.csv params_vtest.json
#        -> real video + your manual annotations + its own params (3rd arg optional)
set -euo pipefail
cd "$(dirname "$0")"
PY=.venv/bin/python
VIDEO=${1:-data/synthetic/synthetic.mp4}
GT=${2:-data/synthetic/synthetic_gt.csv}
PARAMS=${3:-params.json}
MASKS=""
if [[ "$VIDEO" == data/synthetic/* ]]; then
  [[ -f "$VIDEO" ]] || $PY src/make_synthetic.py --out data/synthetic
  MASKS="--gt-masks data/synthetic/synthetic_gt_masks.npz"
fi
NAME=$(basename "${VIDEO%.*}")
OUT=outputs/$NAME
TOL=$($PY -c "import json;print(json.load(open('$PARAMS'))['evaluation']['match_tolerance_frames'])")
FRAMES=$($PY -c "import cv2,sys;print(int(cv2.VideoCapture(sys.argv[1]).get(cv2.CAP_PROP_FRAME_COUNT)))" "$VIDEO")

cd src
P=../.venv/bin/python
echo "== Task 1: foreground detection"; $P task1_foreground.py --video ../$VIDEO --params ../$PARAMS --out ../$OUT/task1 $( [[ -n "$MASKS" ]] && echo "--gt-masks ../data/synthetic/synthetic_gt_masks.npz" )
echo "== Task 2: line counting";        $P task2_count.py --video ../$VIDEO --params ../$PARAMS --out ../$OUT/task2
cp ../$PARAMS ../$OUT/params_used.json
if [[ -f ../$GT ]]; then
  echo "== Evaluation vs ground truth"; $P evaluate.py --pred ../$OUT/task2/pred_events.csv --gt ../$GT --out ../$OUT/eval --tol $TOL --frames $FRAMES
  echo "== Parameter comparison";       $P sweep.py --video ../$VIDEO --gt ../$GT --out ../$OUT/sweep --params ../$PARAMS --tol $TOL $( [[ -n "$MASKS" ]] && echo "--gt-masks ../data/synthetic/synthetic_gt_masks.npz" )
  rm -rf ../$OUT/sweep/_tmp
else
  echo "No ground truth at $GT - make it with: .venv/bin/python src/annotate.py --video $VIDEO --out $GT --params $PARAMS"
fi
echo "Done -> $OUT"
