# Project 41 — People / Vehicle Counting in Video

Fixed camera → background subtraction + morphology (Task 1) → centroid tracking + virtual line counting, evaluated against manual ground truth (Task 2).

## Setup
```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

## Get the real video
```bash
./get_data.sh        # downloads OpenCV's sample pedestrian video to data/vtest/vtest.avi (7.8 MB)
```

## Run
```bash
./run_all.sh                                   # synthetic test video (known answers)
./run_all.sh data/vtest/vtest.avi data/vtest/vtest_gt.csv params_vtest.json   # real video
```
Make the ground truth for a real video (opens a window; `d`=in, `u`=out, `q`=save):
```bash
.venv/bin/python src/annotate.py --video data/vtest/vtest.avi --out data/vtest/vtest_gt.csv --params params_vtest.json
```

## Files
| file | what it does |
|---|---|
| `params.json` | every parameter (background model, morphology, area filter, tracker, line) — synthetic video |
| `params_vtest.json` | same, for the real video: vertical line at 40% width, min_area 300, 1 s match tolerance |
| `get_data.sh` | downloads the real video (not stored in the repo) |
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

## Data
- `data/vtest/vtest.avi` — OpenCV sample data, https://github.com/opencv/opencv/blob/4.x/samples/data/vtest.avi (768×576, 10 fps, 795 frames). Downloaded by `get_data.sh`, not committed.
- `data/synthetic/` — made by `src/make_synthetic.py`.

## Libraries
OpenCV (Apache-2.0), NumPy (BSD), Matplotlib (PSF-based). Cite them in the report.
