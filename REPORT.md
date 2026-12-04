# People Counting in Fixed-Camera Video — Technical Report
**Project 41 · Digital Image and Video Processing**

> Every number in this report is measured by the code in this repository:
> `./run_all.sh` (synthetic video) and `./run_all.sh data/vtest/vtest.avi` (real video).
> Section 4.4 gives versions and hardware.

## 1. Problem statement and objectives
Count people crossing a virtual line in a fixed-camera video, using classical image and video processing (no deep learning).
- **Task 1:** detect moving foreground objects by background subtraction, then clean the mask with morphology.
- **Task 2:** track the cleaned blobs, count line crossings by direction, and measure counting error against manually annotated ground truth.

## 2. Dataset and preprocessing
| | Real video | Synthetic video |
|---|---|---|
| Source | `vtest.avi`, OpenCV sample data [9] | made by `src/make_synthetic.py` (seed 7) |
| Size | 768×576, 10 fps, 795 frames (79.5 s) | 640×360, 25 fps, 750 frames (30 s) |
| Ground truth | **30 crossings** (13 right, 17 left), annotated by hand | 20 crossings (11 down, 9 up) + 138 exact pixel masks, known by construction |
| Used for | the main evaluation (Task 2) | pixel-level Task 1 evaluation; development |

**Why this real video:** fixed camera; pedestrians as the counted object; public and citable; contains the situations the method must handle (cast shadows, people walking in pairs, people already in view at frame 0, fluttering barrier tape); short enough to annotate every crossing by hand.

**Why a synthetic video as well:** a real video has no per-pixel ground truth, so Task 1 masks cannot be scored on it. The synthetic scene has exact masks and adds controlled difficulties: sensor noise (σ = 4), lighting drift (±5 %), a swaying "tree", cast shadows, two people walking side by side, a person who stops for 6 s, and two people walking parallel to the line (who must not be counted).

**Annotation protocol (real video):** `src/annotate.py` plays the video with the counting line drawn on it. The annotator pauses or steps frame by frame and presses a key at the frame where a person's body centre crosses the line (`d` = right, `u` = left). One annotator, one pass. Output: `data/vtest/vtest_gt.csv`.

**Preprocessing:** 5×5 Gaussian blur (suppresses sensor noise before per-pixel statistics); a *median bootstrap*, where the pixel-wise median of 60 frames spread over the video is fed to the background model first. A person standing in one place for less than half of the sampled frames does not appear in the median, so the model starts from an empty scene instead of learning the people visible at frame 0 as background.

## 3. Methodology
```
frame → blur → background model → remove shadows → opening → closing → contours + area filter     (Task 1)
      → centroid tracker → side-of-line test with dead band → in/out events → match to ground truth (Task 2)
```

### 3.1 Background subtraction (Task 1)
**MOG2** (Zivkovic [1], based on Stauffer–Grimson [2]), used as the main method. Each pixel's colour history is modelled as a mixture of up to 5 Gaussians, each with a weight π, mean μ and variance σ².
- A new value *x* **matches** a component if its squared Mahalanobis distance (x−μ)²/σ² is below `varThreshold` (25, i.e. within 5 σ).
- The **background** is the set of heaviest components whose weights add up to 90 %. A pixel matching none of them is foreground (255).
- **Update** with learning rate α = 1/`history` (1/500): the matched component's π, μ and σ² move towards *x*; weights of unmatched components decay; components whose weight drops below zero are removed. The number of components per pixel therefore adapts automatically.
- **Shadows** (value 127): a foreground pixel that is a *darker copy* of a background component, meaning a brightness ratio between 0.5 and 1 and a small colour distortion [3]. Thresholding the mask at 200 keeps 255 and drops 127.

**Own single-Gaussian model** (`src/from_scratch.py`, `RunningGaussian`), written in NumPy as a simpler relative of MOG2 (Wren et al. [4]). Each pixel has one Gaussian (μ, σ²). A pixel is foreground if any channel satisfies |x−μ| > 2.5 σ. It is labelled shadow if it is foreground, its brightness ratio r = ‖x‖/‖μ‖ is in [0.5, 0.95], and its colour distortion ‖x − rμ‖/‖μ‖ < 0.1 (Horprasert et al. [5]). Only background pixels are updated (μ ← (1−α)μ + αx, σ² ← (1−α)σ² + α(x−μ)², α = 0.01, σ ≥ 4), so people do not fade into the background.

**Baselines:** OpenCV's KNN subtractor [6], and frame differencing (|frame − previous frame| > 25).

### 3.2 Morphological cleanup (Task 1)
For a binary mask A and a structuring element B:
- erosion A ⊖ B = {z : B shifted to z fits entirely inside A} (minimum under B)
- dilation A ⊕ B = {z : B shifted to z overlaps A} (maximum under B)
- **opening** (A ⊖ B) ⊕ B removes specks smaller than B and keeps larger shapes (3×3 ellipse here)
- **closing** (A ⊕ B) ⊖ B fills gaps and holes smaller than B, joining the fragments of one person (7×7 ellipse)

Implemented both with OpenCV and with own NumPy code (`src/from_scratch.py`): sliding window plus minimum or maximum over the element's pixels, with border padding chosen to match OpenCV. Connected regions are then found as external contours [7]; regions whose area is outside [`min_area`, `max_area`] are discarded.

### 3.3 Tracking and counting (Task 2)
- **Centroid tracker:** each frame, every detection is paired with the nearest existing track (greedy, closest pairs first) if it is within `max_dist`. Unmatched detections start new tracks. Tracks unseen for more than `max_missed` frames are deleted.
- **Line crossing:** for line a→b and centroid p, the signed distance is s = ((b−a) × (p−a)) / ‖b−a‖. Its sign says which side of the line p is on. A crossing is counted when a track's side flips, provided the track has at least `min_hits` detections. A dead band |s| ≤ 4 px keeps the previous side, so jitter on the line is not counted twice. Direction comes from the sign change ("in" = towards the right-hand side of a→b).

### 3.4 Evaluation protocol
- **Count error:** |predicted − true| per direction, absolute and in %.
- **Event matching:** a prediction matches a ground-truth crossing if it has the same direction and is within 1 s of it (10 frames real, 25 synthetic). Each crossing is matched at most once (greedy, closest first). This gives TP / FP / FN, precision, recall and F1. Event matching is reported because count error alone hides errors: one miss plus one false count gives count error 0.
- **Pixel metrics (synthetic only):** precision, recall and F1 of each mask stage against the exact masks.
- **No tuning on test data.** The real video's parameters (`params_vtest.json`: line position, `min_area` = 300, tolerance) were fixed *before* the ground truth was made: git shows the file committed on 2026-11-26 and never changed, and the annotations committed on 2026-12-04. The synthetic video served as the development set (e.g. the 7×7 closing kernel was chosen there). For the comparison of settings, the crossings are split in time: frames 0–396 are the **tuning part** (10 crossings) and frames 397–794 the **test part** (20 crossings). A setting is chosen only on the tuning part, and the test part is used only to report. The background model and tracker still run over the whole video, because they need frames in order; only the scoring is split.

### 3.5 Parameters
| group | parameter | synthetic | real (vtest) | reason |
|---|---|---|---|---|
| background | method / history / varThreshold | MOG2 / 500 / 25 | same | ~20–50 s memory; 5 σ match |
| | shadow threshold on mask | 200 | same | keeps 255 (object), drops 127 (shadow) |
| morphology | opening | 3×3 ellipse, 1× | same | removes 1–2 px noise |
| | closing | 7×7 ellipse, 1× | same | joins body parts; larger merges neighbours (§5.4) |
| detection | min / max area | 400 / 60000 px | 300 / 60000 px | well below a typical person blob (median ≈ 1190 px on vtest, measured by `auto_params.py`) |
| tracking | max_dist / max_missed / min_hits | 60 px / 10 / 3 | same | a walker moves far less than 60 px between frames; survive short drop-outs; ignore 1–2 frame blobs |
| line | position | horizontal, 50 % height | vertical, 40 % width | across the main walking direction |
| | dead band | 4 px | same | stops jitter double counts |
| evaluation | match tolerance | 25 frames | 10 frames | 1 s at each video's fps |

**Automatic settings for new videos** (`src/auto_params.py`): a first pass of detection and tracking adds up horizontal and vertical track movement to find the main walking direction, places the line across it where the most tracks cross, and sets `min_area` to 20 % of the median blob. Measured check: on the synthetic video it reproduces the hand-set result (17/20, F1 0.919). On vtest it also picks a vertical line; scored at the annotated position, it gives the same result (27/30, F1 0.596).

## 4. Implementation
### 4.1 Task 1 — `src/task1_foreground.py`, `src/from_scratch.py`
`ForegroundDetector.process()` returns every intermediate stage (raw, shadows removed, opened, closed, final) as well as the detections, so each stage is saved as a labelled figure and scored separately. `params.json` selects the background model (`MOG2`, `KNN`, `FRAMEDIFF`, or own `GAUSS`) and the morphology implementation (`opencv` or own `numpy`).

### 4.2 Task 2 — `src/task2_count.py`, `src/evaluate.py`, `src/sweep.py`
`CentroidTracker.update()` and `LineCounter.update()` implement §3.3. `evaluate.py` implements §3.4 and plots cumulative counts. `sweep.py` runs 15 variants that each change one setting and applies the tuning/test protocol.

### 4.3 Verification of the own implementations — `src/verify_scratch.py`
The own NumPy morphology was compared with OpenCV on 25 masks (20 real MOG2 masks from vtest, 5 random), across erosion, dilation, opening and closing, ellipse and rectangle elements, sizes 3/5/7/11, and 1 and 2 iterations: **64 cases, 0 mismatched pixels** (`outputs/verify_scratch.json`). Speed per 768×576 mask for a 7×7 opening: NumPy 1.2 ms vs OpenCV 0.21 ms. Using the NumPy version in the full pipeline gives identical counts (§5.4).

### 4.4 Reproducibility
- Software: Python 3.14.7, OpenCV 5.1.0 (opencv-python), NumPy 2.5.5, Matplotlib 3.11.2.
- Hardware for timings: Apple M4, 16 GB RAM, macOS 26.6.2; single process.
- Speed of Task 1, including writing the output video: 229 frames/s on vtest, 445 frames/s on the synthetic video.
- Commands: `./get_data.sh` then `./run_all.sh` and `./run_all.sh data/vtest/vtest.avi`. All parameters used are saved with each run (`outputs/*/params_used.json`). A fresh clone from GitHub reproduces the numbers below.

## 5. Results
### 5.1 Task 1 — intermediate outputs
Labelled stage figures (a) input, (b) raw mask with grey shadows, (c) shadows removed, (d) opening, (e) closing, (f) final boxes: `outputs/vtest/task1/stages_frame*.png` and `outputs/synthetic/task1/stages_frame*.png`. On vtest, panel (b) shows large grey shadows at the feet, which panel (c) removes.

### 5.2 Task 1 — pixel accuracy per stage (synthetic, 138 exact masks)
| stage | precision | recall | F1 |
|---|---|---|---|
| raw MOG2 (shadows counted as object) | 0.561 | 0.968 | 0.711 |
| shadows removed | 0.884 | 0.963 | 0.922 |
| + opening | 0.885 | 0.963 | 0.922 |
| + closing | 0.880 | 0.964 | 0.920 |
| final (area filter) | 0.880 | 0.946 | 0.912 |

Shadow removal is the largest gain (+0.21 F1, by raising precision from 0.56 to 0.88). Opening and closing change little here because synthetic people are solid colour and do not fragment. The area filter costs a little recall (0.964 → 0.946): some of the small blobs it removes belong to real people.

### 5.3 Task 2 — counting vs manual ground truth (real video)
| direction | true | predicted | count error | TP | FP | FN | precision | recall | F1 |
|---|---|---|---|---|---|---|---|---|---|
| in (right) | 13 | 11 | 2 (15.4 %) | 6 | 5 | 7 | 0.55 | 0.46 | 0.50 |
| out (left) | 17 | 16 | 1 (5.9 %) | 11 | 5 | 6 | 0.69 | 0.65 | 0.67 |
| **all** | **30** | **27** | **3 (10.0 %)** | **17** | **10** | **13** | **0.63** | **0.57** | **0.60** |

**The total is within 10 %, but only 17 of 30 crossings are matched one-to-one.** Misses and false counts partly cancel. Ignoring direction raises F1 to 0.70 (20 matched): 3 crossings were found at the right time with the opposite direction. Matched events are on average 2.1 frames (0.2 s) from the annotation. Synthetic video for comparison: 17/20 counted, 0 false counts, F1 0.92. Figures: `outputs/vtest/eval/cumulative_counts.png`, video `outputs/vtest/task2/task2_counting.mp4`.

### 5.4 Comparative analysis (real video, one change at a time)
F1 on the whole video, the tuning part (10 crossings) and the test part (20 crossings):

| variant | predicted (of 30) | F1 all | F1 tune | F1 test |
|---|---|---|---|---|
| **baseline** (`params_vtest.json`) | 27 | 0.596 | 0.435 | **0.706** |
| own NumPy morphology | 27 | 0.596 | 0.435 | 0.706 |
| no morphology / opening only | 27 | 0.596 | 0.435 | 0.706 |
| big closing (11×2 + dilate) | 28 | 0.552 | 0.300 | 0.684 |
| shadows kept | 24 | 0.481 | 0.200 | 0.647 |
| no median bootstrap | 23 | 0.566 | 0.400 | 0.667 |
| KNN subtractor | 26 | 0.607 | 0.455 | 0.706 |
| frame differencing | 26 | 0.571 | 0.435 | 0.667 |
| own single-Gaussian model | 28 | 0.448 | 0.190 | 0.595 |
| min_area 100 | 28 | 0.586 | 0.417 | 0.706 |
| min_area 1500 | 11 | 0.341 | 0.267 | 0.385 |
| tracker max_dist 25 | 24 | 0.519 | 0.364 | 0.625 |
| no dead band (hysteresis 0) | 30 | 0.633 | 0.500 | 0.722 |
| split merged blobs by area | 42 | 0.528 | 0.435 | 0.571 |

**Selection by the protocol:** the best setting on the tuning part is "no dead band" (F1 0.50 vs 0.435). On the untouched test part it gives F1 0.722 vs the baseline's 0.706, and count error 4 vs 6. The gain is one crossing, small enough to be within annotation noise, so the baseline is kept and this is reported as a candidate improvement.

**What the comparison shows:**
- **Shadow removal** and the **median bootstrap** help on both videos. Without shadow removal fewer people are counted (24 vs 27); the likely cause (not measured separately) is shadows joining neighbouring people into one blob.
- **Closing** is a trade-off: 7×7 is harmless, while 11×11 ×2 plus dilation merges people walking together (fewer matched crossings on both videos).
- **The own NumPy morphology** gives exactly the same counts as OpenCV, as the pixel check in §4.3 predicts.
- **The own single-Gaussian model** is *better* than MOG2 on the synthetic video (F1 0.947 vs 0.919, whose background is unimodal) but *worse* on the real one (0.448 vs 0.596). The reason is visible in `outputs/vtest/task1/mog2_vs_own_gaussian_frame00230.png`: the red-and-white barrier tape flutters between two colours, so one Gaussian per pixel cannot fit it and the tape is marked as foreground and merges with a person. MOG2 gives that pixel a second component and absorbs it. This is the practical reason for a *mixture* model.
- **Splitting blobs by area** helps on synthetic data (people all the same size) but over-counts on the real video (42 vs 30), because blob size there depends on distance from the camera.
- **min_area** must match the scene scale: 1500 px removes most real pedestrians (11 of 30 counted).

Full tables: `outputs/*/sweep/sweep_table.md`; selection record: `outputs/*/sweep/selection.json`. The synthetic tuning/test split (15/5 crossings) has too few test crossings to separate settings (most score 1.0), so it is not used for conclusions.

## 6. Failure cases, limitations and improvements
**Failure cases observed on the real video** (from the counting video, with frame numbers):
1. **A track hovering on the line.** Track #11 flips sides 5 times (frames 71, 91, 92, 93, 169) near the traffic cone. This gives false counts and the wrong direction at frame 74 (the person is clearly walking right). Wider dead bands (8–24 px) did not help: F1 0.58 → 0.49.
2. **Merged pairs.** People walking together form one blob (frame 100, track #8; frame 500, track #32), so one crossing is counted for two people. Misses cluster where several people cross close together (frames 724, 757–780).
3. **A multimodal background** (fluttering tape) is detected as motion by the single-Gaussian model (§5.4).
4. **Unresolved direction disagreements** at frames 168 and 378: either the tracker or the annotation is wrong. A second annotator would settle this.

**Failure cases on the synthetic video:** two people passing each other on the line merge and one is lost; frame differencing finds only the moving *edges* of uniform-coloured people, so the blobs are too small to pass the area filter (1/20 counted).

**Limitations:** a single annotator and a single real scene (30 crossings), so the reported differences of one or two crossings are not significant; greedy nearest-centroid tracking swaps identities in groups; people standing still for long are absorbed into the background (learning rate) and leave a "ghost" when they move away; the parameters depend on camera height and resolution.

**Improvements:** a Kalman filter with Hungarian matching (smoother tracks, fewer flips on the line); a counting *zone* (enter one side, leave the other) instead of a line; splitting merged blobs with a distance transform plus watershed; a person detector (HOG+SVM or a CNN) for groups; a second annotator and more videos.

## 7. Conclusion
MOG2 background subtraction with shadow removal and light morphology separates pedestrians well: pixel F1 0.91 on a synthetic video with exact masks, where shadow removal alone adds +0.21. Own NumPy implementations of the morphology (pixel-identical to OpenCV) and of a single-Gaussian background model confirm the mechanism; the latter also shows why a mixture model is needed when the background has more than one appearance. On the real video, line-crossing counting gets the total within 10 % (27 vs 30 hand-annotated crossings), but only 57 % of crossings are matched in time and direction (F1 0.60; 0.71 on the held-out test part), because misses and false counts cancel. The main failure modes are merged blobs for people walking together and tracks that hover on the line. Better tracking and a counting zone are the most useful next steps.

## References
1. Z. Zivkovic, "Improved adaptive Gaussian mixture model for background subtraction," *ICPR*, 2004. (MOG2)
2. C. Stauffer, W. E. L. Grimson, "Adaptive background mixture models for real-time tracking," *CVPR*, 1999.
3. A. Prati, I. Mikić, M. M. Trivedi, R. Cucchiara, "Detecting moving shadows: algorithms and evaluation," *IEEE TPAMI*, 25(7), 2003.
4. C. R. Wren, A. Azarbayejani, T. Darrell, A. P. Pentland, "Pfinder: real-time tracking of the human body," *IEEE TPAMI*, 19(7), 1997.
5. T. Horprasert, D. Harwood, L. S. Davis, "A statistical approach for real-time robust background subtraction and shadow detection," *ICCV Frame-Rate Workshop*, 1999.
6. Z. Zivkovic, F. van der Heijden, "Efficient adaptive density estimation per image pixel for the task of background subtraction," *Pattern Recognition Letters*, 27(7), 2006. (KNN)
7. S. Suzuki, K. Abe, "Topological structural analysis of digitized binary images by border following," *CVGIP*, 30(1), 1985. (contours)
8. R. C. Gonzalez, R. E. Woods, *Digital Image Processing*, Pearson. (morphology)
9. OpenCV sample video `vtest.avi`, https://github.com/opencv/opencv/blob/4.x/samples/data/vtest.avi
10. Libraries: OpenCV (https://opencv.org), NumPy, Matplotlib.
