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
Works from any folder; video paths can be anywhere.
```bash
./run_all.sh                          # synthetic test video (known answers)
./run_all.sh path/to/any_video.mp4    # any fixed-camera video, settings found automatically
./run_all.sh data/vtest/vtest.avi     # the real test video (uses saved params_vtest.json)
```
For a new video, `src/auto_params.py` watches the first 1200 frames and writes `params_<name>.json` plus `params_<name>_preview.png` (the tracks it saw and the line it chose). It decides:
- **line direction**: across the main direction people move in
- **line position**: the place the most tracks cross (between 20 % and 80 % of the frame)
- **min_area**: 20 % of the typical blob size; **tracker step**: 8 % of the frame size
- **match tolerance**: 1 second of frames (from the video's fps)

Check the preview. To move the line, edit `params_<name>.json` and run again; the saved file is reused. Delete it to detect again.

Ground truth (optional) is read from `<video name>_gt.csv` next to the video. If it exists, the run also measures counting error and compares settings. Make it by hand (opens a window; `d`=in, `u`=out, `z`=undo, **`q`=save**):
```bash
.venv/bin/python src/annotate.py --video path/to/any_video.mp4 --out path/to/any_video_gt.csv --params params_any_video.json
```
A different ground-truth file or settings file can be given as the 2nd and 3rd arguments.

Check the own NumPy morphology against OpenCV (writes `outputs/verify_scratch.json`):
```bash
.venv/bin/python src/verify_scratch.py --video data/vtest/vtest.avi
```

## Report PDF
```bash
.venv/bin/python src/make_report_pdf.py --name "Your Name" --roll "Roll No"   # REPORT.md -> REPORT.pdf with figures
```

## Demo
```bash
./demo.sh            # ~12 s: Task 1 + Task 2 + evaluation on the real video, opens the outputs
./demo.sh my.json    # same with edited settings
```
Study and Q&A guide for the demonstration: [DEMO_GUIDE.md](DEMO_GUIDE.md).

## Files
| file | what it does |
|---|---|
| `params.json` | every parameter (background model, morphology, area filter, tracker, line) — synthetic video |
| `params_vtest.json` | same, for the real video: vertical line at 40% width, min_area 300, 1 s match tolerance |
| `get_data.sh` | downloads the real video (not stored in the repo) |
| `src/from_scratch.py` | own NumPy morphology + own single-Gaussian background model |
| `src/verify_scratch.py` | checks own morphology against OpenCV pixel by pixel |
| `src/task1_foreground.py` | Task 1: blur → MOG2/KNN/frame-diff → shadow removal → opening → closing → area filter |
| `src/task2_count.py` | Task 2: centroid tracker + line-crossing counter with hysteresis |
| `src/auto_params.py` | works out settings (line, min_area, tolerance) from a new video |
| `src/annotate.py` | manual ground-truth tool |
| `src/evaluate.py` | count error, event precision/recall/F1, cumulative-count plot |
| `src/sweep.py` | one-change-at-a-time comparison of settings, with tuning/test split (choose on first half, report on second) |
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
