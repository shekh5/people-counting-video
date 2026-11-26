# Project 41 — People / Vehicle Counting in Video

Fixed camera → background subtraction + morphology (Task 1) → centroid tracking + virtual line counting, evaluated against manual ground truth (Task 2).

## Setup
```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

## Run
```bash
./run_all.sh                                   # synthetic test video (known answers)
./run_all.sh data/myvideo.mp4 data/myvideo_gt.csv   # real video + your annotations
```
Make the ground truth for a real video (opens a window; `d`=in, `u`=out, `q`=save):
```bash
.venv/bin/python src/annotate.py --video data/myvideo.mp4 --out data/myvideo_gt.csv
```

## Files
| file | what it does |
|---|---|
| `params.json` | every parameter (background model, morphology, area filter, tracker, line) |
| `src/task1_foreground.py` | Task 1: blur → MOG2/KNN/frame-diff → shadow removal → opening → closing → area filter |
| `src/task2_count.py` | Task 2: centroid tracker + line-crossing counter with hysteresis |
| `src/annotate.py` | manual ground-truth tool |
| `src/evaluate.py` | count error, event precision/recall/F1, cumulative-count plot |
| `src/sweep.py` | one-change-at-a-time comparison of settings |
| `src/make_synthetic.py` | synthetic test video with exact ground truth (counts + masks) |
| `src/common.py` | video I/O, line geometry, labelled image grids |

## Outputs (`outputs/<video>/`)
- `task1/stages_frameNNNNN.png` — labelled intermediate stages (a)–(f)
- `task1/task1_detections.mp4` — boxes + final mask side by side
- `task2/task2_counting.mp4` — line, IDs, trails, live counts
- `task2/pred_events.csv`, `counts_per_frame.csv`
- `eval/evaluation_table.md`, `evaluation.json`, `cumulative_counts.png`
- `sweep/sweep_table.md`, `sweep_f1.png`
- `params_used.json` — exact settings of the run

## Libraries
OpenCV (Apache-2.0), NumPy (BSD), Matplotlib (PSF-based). Cite them in the report.
