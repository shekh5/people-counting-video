# People Counting in Fixed-Camera Video — Report

> Sections marked **[TODO real video]** need numbers from your real video after you annotate it.
> Synthetic-video results below are measured by running `./run_all.sh`.

## 1. Problem statement and objectives
Count people (or vehicles) crossing a virtual line in a fixed-camera video, using classical computer vision (no deep learning).
- **Task 1:** separate moving objects from the static scene with background subtraction, then clean the mask with morphology.
- **Task 2:** track the cleaned blobs, count line crossings by direction, and measure the counting error against manually annotated ground truth.

## 2. Dataset and preprocessing
**Synthetic test video** (`src/make_synthetic.py`): 640×360, 25 fps, 750 frames (30 s), 20 true crossings (11 down/"in", 9 up/"out"), exact per-pixel masks every 5th frame (138 masks). Contains sensor noise, lighting drift, a swaying "tree", cast shadows, two people walking side by side, one person stopping for 6 s, and two people walking parallel to the line (must not count). Used for development and for Task 1 pixel metrics, which a real video cannot give.

**Real video:** `vtest.avi`, OpenCV sample data (github.com/opencv/opencv, `samples/data/vtest.avi`). 768×576, 10 fps, 795 frames (79.5 s). Fixed elevated camera over a footpath crossing a lawn; pedestrians walk mostly left↔right, alone and in pairs; people are present from frame 0 (so the median bootstrap matters). Counting line: vertical at 40 % of the width, left of the lamp post (`params_vtest.json`); "in" = moving right, "out" = moving left.
Ground truth **[TODO]**: annotate with `src/annotate.py` (key press at the frame each person's body centre crosses the line). State who annotated and how many crossings.

**Preprocessing:** optional resize (`resize_width`), 5×5 Gaussian blur (suppresses sensor noise), and a *median bootstrap*: the pixel-wise median of 60 frames spread across the video is fed to the background model first, so people present at frame 0 do not become "ghosts".

## 3. Methodology and parameters
```
frame → blur → background subtractor → drop shadows → opening → closing → contours + area filter
      → centroid tracker → side-of-line test with hysteresis → in/out counts → compare with ground truth
```
| group | parameter | value | why |
|---|---|---|---|
| background | method | MOG2 | per-pixel Gaussian mixture, adapts to lighting, labels shadows |
| | history / varThreshold | 500 / 25 | ~20 s memory at 25 fps; default sensitivity |
| morphology | shadow_threshold | 200 | MOG2 marks shadow = 127, foreground = 255 |
| | opening kernel | 3×3 ellipse, 1 iter | removes isolated noise pixels |
| | closing kernel | 7×7 ellipse, 1 iter | joins fragments of one person |
| detection | min / max area | 400 / 60000 px | rejects leaves/noise and whole-frame changes |
| tracking | max_dist / max_missed / min_hits | 60 px / 10 frames / 3 | person moves ≤ ~5 px/frame; survive short drop-outs; ignore 1-frame blobs |
| line | p1, p2 / hysteresis | (0,0.5)→(1,0.5) / 4 px | horizontal mid-line; dead band stops jitter double-counts |
| evaluation | match tolerance | 25 frames (1 s) | annotation timing differs from centroid timing |

## 4. Implementation
- **Task 1** — `ForegroundDetector.process()` in `src/task1_foreground.py` returns every stage (raw, no_shadow, opened, closed, final) and the detections, so each stage can be saved and scored.
- **Task 2** — `CentroidTracker.update()` matches detections to tracks by greedy nearest distance; `LineCounter.update()` computes each track's signed distance to the line and counts a crossing when its side flips (outside the hysteresis band). Optional `area_split` counts a blob ~2× typical size as 2 people.
- **Evaluation** — `src/evaluate.py` reports count error and event-level TP/FP/FN (a prediction matches a true event of the same direction within 25 frames). Event matching matters because one miss plus one false count gives count error 0.

## 5. Results
### Task 1 — pixel accuracy per stage (synthetic, 138 masks)
| stage | precision | recall | F1 |
|---|---|---|---|
| raw MOG2 (shadows counted) | 0.561 | 0.968 | 0.711 |
| shadows removed | 0.884 | 0.963 | 0.922 |
| + opening | 0.885 | 0.963 | 0.922 |
| + closing | 0.880 | 0.964 | 0.920 |
| final (area filter) | 0.880 | 0.946 | 0.912 |

Shadow removal is the largest gain (+0.21 F1). Opening/closing change little here because synthetic people are solid colour and do not fragment — expect a bigger effect on real video. Figure: `outputs/synthetic/task1/stages_frame00217.png`.

### Task 2 — counting (synthetic)
| direction | true | predicted | count error | TP | FP | FN | precision | recall | F1 |
|---|---|---|---|---|---|---|---|---|---|
| in | 11 | 10 | 1 (9.1%) | 10 | 0 | 1 | 1.00 | 0.91 | 0.95 |
| out | 9 | 7 | 2 (22.2%) | 7 | 0 | 2 | 1.00 | 0.78 | 0.88 |
| all | 20 | 17 | 3 (15.0%) | 17 | 0 | 3 | 1.00 | 0.85 | 0.92 |

All errors are under-counts; no false counts. Figure: `outputs/synthetic/eval/cumulative_counts.png`.

### Comparisons (one change at a time, synthetic)
| variant | predicted | count error | count F1 | Task 1 pixel F1 |
|---|---|---|---|---|
| baseline | 17 | 3 | 0.919 | 0.912 |
| no morphology | 19 | 1 | 0.974 | 0.914 |
| shadows kept | 16 | 4 | 0.889 | 0.704 |
| big closing (11×2 + dilate) | 16 | 4 | 0.889 | 0.854 |
| KNN subtractor | 17 | 3 | 0.919 | 0.909 |
| frame differencing | 1 | 19 | 0.095 | 0.004 |
| min_area 1500 | 1 | 19 | 0.095 | 0.275 |
| tracker max_dist 25 | 16 | 4 | 0.889 | 0.912 |
| + split merged blobs by area | 19 | 1 | 0.923 | 0.912 |

Full table: `outputs/synthetic/sweep/sweep_table.md`. Caution: these settings were compared on the same video they are scored on, so the best one is optimistic; confirm on the real video.

### Real video (vtest.avi) — before ground truth
Measured: the pipeline counts **11 in (right) and 16 out (left)**, runs at ~219 frames/s on a laptop, and finds 5.0 blobs per frame on average. Stage grids: `outputs/vtest/task1/stages_frame*.png` (shadow removal clearly visible in panel b→c). Counting video: `outputs/vtest/task2/task2_counting.mp4`.
Whether 27 is right is **not known yet** — it needs the manual ground truth.
**[TODO]** after annotating, run `./run_all.sh data/vtest/vtest.avi data/vtest/vtest_gt.csv params_vtest.json` and paste `outputs/vtest/eval/evaluation_table.md` and `outputs/vtest/sweep/sweep_table.md` here.

## 6. Failure cases, limitations, improvements
Observed on the synthetic video (frames from `task2_counting.mp4`):
- **Merging:** people walking side by side, or two people passing each other at the line, form one blob → counted once (or the opposite-direction one is lost). Larger closing kernels make this worse. Splitting by blob area recovers 2 of 3 misses but adds 1 false count.
- **Frame differencing** only detects the moving edges of uniform-coloured objects; the blobs are too small and break up, so almost nothing passes the area filter.
- **Area threshold** is scene-specific: 1500 px removes almost every person at this resolution.
- **Stopped people** are slowly absorbed into the background (learning rate) and reappear as ghosts when they leave.
- **Shadows** that MOG2 does not label (strong/coloured) join people or create blobs.
- Limitations: nearest-centroid tracking swaps IDs in crowds; one line gives no information about occlusion; parameters depend on camera height and resolution.
- Improvements: Kalman filter + Hungarian matching; counting zone instead of a line; watershed or distance-transform splitting of merged blobs; a learned person detector (e.g. HOG+SVM or a CNN) for crowded scenes.

Seen on the real video (from `task2_counting.mp4`, to be confirmed against ground truth): pairs walking together form one box (e.g. frame 100, track #8; frame 500, track #32); a person crossing in front of the lamp post can split into two blobs. **[TODO]** add confirmed cases with frame numbers.

## 7. Conclusion and references
**[TODO]** 3–4 sentences: final count error and F1 on the real video, the main failure mode, the most useful improvement.

References:
1. Z. Zivkovic, "Improved adaptive Gaussian mixture model for background subtraction," ICPR 2004. (MOG2)
2. Z. Zivkovic, F. van der Heijden, "Efficient adaptive density estimation per image pixel for the task of background subtraction," Pattern Recognition Letters, 2006. (KNN)
3. OpenCV, https://opencv.org — `createBackgroundSubtractorMOG2/KNN`, morphology, contours.
4. NumPy, Matplotlib.
5. OpenCV sample video `vtest.avi`, https://github.com/opencv/opencv/blob/4.x/samples/data/vtest.avi
