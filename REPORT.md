# People Counting in Fixed-Camera Video — Report

> All numbers below are measured by `./run_all.sh` (synthetic) and
> `./run_all.sh data/vtest/vtest.avi data/vtest/vtest_gt.csv params_vtest.json` (real video).

## 1. Problem statement and objectives
Count people (or vehicles) crossing a virtual line in a fixed-camera video, using classical computer vision (no deep learning).
- **Task 1:** separate moving objects from the static scene with background subtraction, then clean the mask with morphology.
- **Task 2:** track the cleaned blobs, count line crossings by direction, and measure the counting error against manually annotated ground truth.

## 2. Dataset and preprocessing
**Synthetic test video** (`src/make_synthetic.py`): 640×360, 25 fps, 750 frames (30 s), 20 true crossings (11 down/"in", 9 up/"out"), exact per-pixel masks every 5th frame (138 masks). Contains sensor noise, lighting drift, a swaying "tree", cast shadows, two people walking side by side, one person stopping for 6 s, and two people walking parallel to the line (must not count). Used for development and for Task 1 pixel metrics, which a real video cannot give.

**Real video:** `vtest.avi`, OpenCV sample data (github.com/opencv/opencv, `samples/data/vtest.avi`). 768×576, 10 fps, 795 frames (79.5 s). Fixed elevated camera over a footpath crossing a lawn; pedestrians walk mostly left↔right, alone and in pairs; people are present from frame 0 (so the median bootstrap matters). Counting line: vertical at 40 % of the width, left of the lamp post (`params_vtest.json`); "in" = moving right, "out" = moving left.
Ground truth: annotated by hand by the author with `src/annotate.py` (key press at the frame a person's body centre crosses the line), one pass over the whole video. **30 crossings: 13 in (right), 17 out (left)**, frames 74–780 (`data/vtest/vtest_gt.csv`). Single annotator, so annotation errors are possible (see §6).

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

**Automatic settings for a new video** (`src/auto_params.py`): a first pass of detection + tracking over up to 1200 frames measures the main direction of motion (total horizontal vs vertical track movement), the position that the most tracks cross, and the median blob area. From these it sets the line (perpendicular to the main motion), `min_area` (20 % of the median blob), the tracker step (8 % of the frame size) and the match tolerance (1 s). Measured check: on the synthetic video the automatic settings give the same result as the hand-set ones (17/20, F1 0.919). On vtest it chose a vertical line, as set by hand. Scored with the line at the annotated position (40 %), the automatic settings also give the same result as the hand-set ones (27/30, F1 0.596). It placed the line itself at 50 % width, where 15 of 34 observed tracks cross; that position has no ground truth.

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

### Real video (vtest.avi) — counting vs manual ground truth (1 s match tolerance)
| direction | true | predicted | count error | TP | FP | FN | precision | recall | F1 |
|---|---|---|---|---|---|---|---|---|---|
| in (right) | 13 | 11 | 2 (15.4%) | 6 | 5 | 7 | 0.55 | 0.46 | 0.50 |
| out (left) | 17 | 16 | 1 (5.9%) | 11 | 5 | 6 | 0.69 | 0.65 | 0.67 |
| all | 30 | 27 | 3 (10.0%) | 17 | 10 | 13 | 0.63 | 0.57 | 0.60 |

**The total count is close (10 % error) but only 17 of 30 crossings are matched one-to-one.** Misses and false counts partly cancel, which is why event matching is reported and not only the total. Ignoring direction raises F1 to 0.70 (20 matched): 3 crossings (frames 74, 168, 378) were detected at the right time but with the opposite direction. Matched events are on average 2.1 frames (0.2 s) from the annotation. Processing speed ≈ 220 frames/s. Figures: `outputs/vtest/eval/cumulative_counts.png`, `outputs/vtest/task1/stages_frame*.png`, video `outputs/vtest/task2/task2_counting.mp4`.

### Real video — comparisons (one change at a time)
| variant | predicted | count error | TP | FP | FN | F1 |
|---|---|---|---|---|---|---|
| baseline (`params_vtest.json`) | 27 | 3 | 17 | 10 | 13 | 0.596 |
| no morphology / opening only | 27 | 3 | 17 | 10 | 13 | 0.596 |
| shadows kept | 24 | 6 | 13 | 11 | 17 | 0.481 |
| big closing (11×2 + dilate) | 28 | 2 | 16 | 12 | 14 | 0.552 |
| KNN subtractor | 26 | 4 | 17 | 9 | 13 | 0.607 |
| frame differencing | 26 | 4 | 16 | 10 | 14 | 0.571 |
| no median bootstrap | 23 | 7 | 15 | 8 | 15 | 0.566 |
| min_area 1500 | 11 | 19 | 7 | 4 | 23 | 0.341 |
| no hysteresis | 30 | 0 | 19 | 11 | 11 | 0.633 |
| tracker max_dist 25 | 24 | 6 | 14 | 10 | 16 | 0.519 |
| + split merged blobs by area | 42 | 12 | 19 | 23 | 11 | 0.528 |

Wider dead bands were also tried (8, 12, 16, 24 px): F1 fell to 0.58, 0.58, 0.55, 0.49. What carries over from the synthetic video: shadow removal and the median bootstrap clearly help; a large closing kernel and a too-large area threshold hurt. What does not: splitting blobs by area helped on synthetic data but over-counts here (42 vs 30), because real people's blob sizes vary with distance from the camera. "No hysteresis" gets the exact total (30) but still only 19/30 matched, so its zero count error is partly luck. All variants are scored on the same video, so none was adopted as the new default.

## 6. Failure cases, limitations, improvements
Observed on the synthetic video (frames from `task2_counting.mp4`):
- **Merging:** people walking side by side, or two people passing each other at the line, form one blob → counted once (or the opposite-direction one is lost). Larger closing kernels make this worse. Splitting by blob area recovers 2 of 3 misses but adds 1 false count.
- **Frame differencing** only detects the moving edges of uniform-coloured objects; the blobs are too small and break up, so almost nothing passes the area filter.
- **Area threshold** is scene-specific: 1500 px removes almost every person at this resolution.
- **Stopped people** are slowly absorbed into the background (learning rate) and reappear as ghosts when they leave.
- **Shadows** that MOG2 does not label (strong/coloured) join people or create blobs.
- Limitations: nearest-centroid tracking swaps IDs in crowds; one line gives no information about occlusion; parameters depend on camera height and resolution.
- Improvements: Kalman filter + Hungarian matching; counting zone instead of a line; watershed or distance-transform splitting of merged blobs; a learned person detector (e.g. HOG+SVM or a CNN) for crowded scenes.

Seen on the real video (checked against the ground truth and the counting video):
- **Track lingering on the line:** track #11 flips side 5 times (frames 71, 91, 92, 93, 169) while hovering at the line near the traffic cone; this produces false counts and the wrong direction at frame 74 (the person is clearly moving right; the tool said left). A wider dead band did not fix it (see above).
- **Merged pairs:** people walking together form one box (e.g. frame 100, track #8; frame 500, track #32) → one crossing counted for two people. Missed crossings cluster where several people cross close together (frames 724, 757–780).
- **Direction disagreements** at frames 168 and 378 were not resolved by inspection; either the tracker or the annotation may be wrong. A second annotator would settle it.
- Far-away people near the top of the path are small, so the area filter and closing kernel cannot suit near and far people at once.

## 7. Conclusion and references
Background subtraction (MOG2) with shadow removal and light morphology separates pedestrians well in a fixed-camera scene: on a synthetic video with exact masks it reaches pixel F1 0.91, and shadow removal alone adds +0.21. Counting by line crossing gets the total within 10 % on the real video (27 vs 30 hand-annotated crossings), but only 57 % of individual crossings are matched in time and direction (F1 0.60), because misses and false counts cancel out. The main failure modes are merged blobs for people walking together and tracks that hover on the line. The most useful next steps are a better tracker (Kalman filter + Hungarian matching), a counting zone instead of a single line, and a person detector for groups.

References:
1. Z. Zivkovic, "Improved adaptive Gaussian mixture model for background subtraction," ICPR 2004. (MOG2)
2. Z. Zivkovic, F. van der Heijden, "Efficient adaptive density estimation per image pixel for the task of background subtraction," Pattern Recognition Letters, 2006. (KNN)
3. OpenCV, https://opencv.org — `createBackgroundSubtractorMOG2/KNN`, morphology, contours.
4. NumPy, Matplotlib.
5. OpenCV sample video `vtest.avi`, https://github.com/opencv/opencv/blob/4.x/samples/data/vtest.avi
