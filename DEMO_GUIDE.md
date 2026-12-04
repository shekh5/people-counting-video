# Demo and Viva Guide — Project 41

The marking rewards **understanding**: explaining the algorithms, the parameter choices, the results and the limitations. Use this guide to learn the project, not to memorise it. Every result quoted here was measured on the real video (`vtest.avi`, 30 hand-annotated crossings) unless marked "synthetic".

---

## 1. The live demo (about 3 minutes)

```bash
./demo.sh
```
It runs in about 12 seconds and opens three things. Show them in this order and say:

| Show | Say |
|---|---|
| **Stage figure** (6 panels) | "(a) input. (b) MOG2's raw mask: white = moving, grey = shadow. (c) shadows removed by thresholding at 200. (d) opening removes specks. (e) closing joins body parts. (f) blobs that pass the area filter, with boxes." |
| **Counting video** | "Each blob gets an ID. The trail is its path. When a track's centre changes side of the yellow line, I count one crossing in that direction." |
| **Cumulative plot** + table in the terminal | "Solid = my hand annotations, dashed = the program. The total is 27 vs 30, a 10 % error, but only 17 crossings match one-to-one, F1 0.60. Misses and false counts partly cancel, which is why I report event matching and not only the total." |

Then do **one live change** (§6), for example:
```bash
cp params_vtest.json my.json      # edit "min_area": 300 -> 1500 in my.json
./demo.sh my.json                 # counted drops to 11 of 30
```

---

## 2. How the algorithms work, in plain words

### Task 1 — finding what moves

**Background subtraction (MOG2).**
- *Idea:* the camera does not move, so learn what each pixel usually looks like. Anything that looks different now is moving.
- *Analogy:* a security guard who has watched the same corridor for weeks notices anything that wasn't there before.
- *How:* each pixel keeps up to **5 bell curves (Gaussians)** of the colours it has shown, each with a weight saying how often that colour appears.
  - A new colour within 5 standard deviations of a heavy curve is **background**; otherwise it is **foreground**.
  - With every frame the curves drift towards new values, at a learning rate of 1/history = 1/500, so slow lighting changes are absorbed.
- *Why several curves?* A pixel can have two normal appearances, such as the barrier tape flapping red/white. One curve can't fit both; two can.

**Shadow detection.**
- A shadow is the background, only **darker**: brightness 50–100 % of normal, and the colour direction almost unchanged. MOG2 marks such pixels grey (127) instead of white (255).
- I keep only values above 200, so shadows are dropped.

**Morphology** (on the black/white mask):
- **Erosion:** a pixel stays white only if *all* pixels under the small shape (the structuring element) are white. Objects shrink, and specks vanish.
- **Dilation:** a pixel becomes white if *any* pixel under the shape is white. Objects grow, and gaps close.
- **Opening = erosion then dilation:** removes specks smaller than the shape and keeps big objects at their size. *Analogy:* sanding off burrs.
- **Closing = dilation then erosion:** fills holes and gaps smaller than the shape, joining a person's broken parts. *Analogy:* filling cracks with putty.

**Contours + area filter:** find each connected white region, then discard it if its area is below `min_area` (noise) or above `max_area` (a whole-frame change).

**My own versions** (`src/from_scratch.py`): erosion and dilation written in NumPy as a sliding window with a min or max over the shape's pixels. They match OpenCV on 64 test cases with 0 pixels different. Also a one-Gaussian-per-pixel background model with the same kind of shadow test.

### Task 2 — counting

**Centroid tracker:** each frame, pair every blob with the nearest existing track if it is within 60 px. Unpaired blobs start new tracks; tracks unseen for more than 10 frames are deleted. *Analogy:* matching people in two photos taken a moment apart by who is closest to where.

**Line crossing:**
- For line a→b and blob centre p, compute s = (b−a) × (p−a) / |b−a|. Its **sign** says which side of the line p is on.
- When a track's sign flips, that is one crossing. Minus-to-plus is "in" (right), plus-to-minus is "out" (left).
- **Dead band:** if |s| ≤ 4 px the side is not updated, so a centre wobbling on the line is not counted twice. *Analogy:* a turnstile that must turn fully before it clicks.

**Evaluation:**
- A program crossing **matches** a hand-marked one if it has the same direction and is within 1 second (10 frames). Each one is used once.
- That gives TP (matched), FP (program counted, nobody crossed), FN (person crossed, program missed).
- precision = TP/(TP+FP), recall = TP/(TP+FN), F1 = their harmonic mean.

**No tuning on test data:** the settings for this video were saved (26 Nov) before I annotated it (4 Dec). For comparing settings, I choose on the first half of the video's crossings (10) and report on the second half (20).

---

## 3. Parameter choices — what, why, and what happens if changed

| Parameter | Value | Why | If changed (measured, real video) |
|---|---|---|---|
| `blur_ksize` | 5 | averages away sensor noise before per-pixel statistics | — |
| `history` | 500 | slow learning (1/500 per frame), so people are not absorbed while walking | 50: F1 0.70 on the whole video, but not chosen (see Q11) |
| `var_threshold` | 25 (5 σ) | OpenCV default region; strict enough to ignore noise | 10: 32 counted, 14 false (F1 0.58); 60: no change |
| `shadow_threshold` | 200 | keeps 255 (object), drops 127 (shadow) | 100 (keep shadows): 24 counted, F1 0.48 |
| opening | 3×3, once | removes 1–2 px specks | 7×7: 29 counted, F1 0.64 |
| closing | 7×7, once | joins body parts | 11×11 twice + dilate: F1 0.55 (merges pairs) |
| `min_area` | 300 px | well below a person (median blob ≈ 1190 px) | 1500: only 11 counted (F1 0.34); 100: 28 counted |
| `max_dist` | 60 px | a walker moves far less than this between frames | 25: 24 counted, F1 0.52 (tracks break) |
| `max_missed` | 10 frames | survive short drop-outs (occlusion) | 2: 25 counted, F1 0.55 |
| `hysteresis_px` | 4 px | stops jitter double counts | 0: 30 counted, F1 0.63; 8–24 px: F1 0.58 → 0.49 |
| line | vertical, 40 % width | people walk left/right; left of the lamp post | horizontal centre: counts a different flow (26 lawn crossings), not comparable |
| match tolerance | 10 frames | 1 s at 10 fps; annotation timing ≠ centroid timing | — |

---

## 4. Results — what the numbers mean

| Result | Number | Meaning |
|---|---|---|
| Synthetic, Task 1 pixel F1 | 0.71 → 0.92 | shadow removal is the biggest single improvement |
| Synthetic, counting | 17/20, 0 false, F1 0.92 | all 3 errors are merges (people side by side or passing) |
| Real, count error | 27 vs 30 (10 %) | the total looks good… |
| Real, matched crossings | 17 of 30, F1 0.60 | …but individual crossings are often wrong; errors cancel |
| Real, ignoring direction | F1 0.70 | 3 crossings were found at the right time but with the wrong direction |
| Real, test half | F1 0.71 | the protocol's held-out score |
| Own morphology vs OpenCV | 0 pixels different | own implementation is correct |
| Own single Gaussian | synthetic 0.95, real 0.45 | fine for simple backgrounds, fails on flapping tape |
| Speed | 229 frames/s | Apple M4; far faster than real time (10 fps) |

---

## 5. Limitations and failure cases (with evidence)
1. **Merged pairs:** two people walking together become one blob, so one count (frames 100 and 500; misses cluster at 724, 757–780).
2. **A track hovering on the line:** track #11 flips side 5 times near the cone (frames 71–169), giving false counts and the wrong direction at frame 74.
3. **Multimodal background:** the flapping tape breaks the one-Gaussian model (`outputs/vtest/task1/mog2_vs_own_gaussian_frame00230.png`).
4. **Single annotator, one scene, 30 crossings:** differences of 1–2 crossings are not significant.
5. **Stopped people** are absorbed into the background over time and leave a "ghost" when they move away.

**Improvements:** a Kalman filter + Hungarian matching; a counting zone instead of a line; watershed splitting of merged blobs; a person detector; more videos and a second annotator.

---

## 6. Live-change exercises (practise these before the demo)
Copy the settings file, change **one** value, run `./demo.sh my.json`, and read the `all` row.

| Change in `my.json` | Expected counted / F1 | Explain |
|---|---|---|
| `"min_area": 1500` | 11 / 0.34 | most people are smaller than 1500 px, so they are filtered out |
| `"shadow_threshold": 100` | 24 / 0.48 | shadows are kept and join neighbours into one blob (likely cause) |
| `"close_ksize": 11, "close_iter": 2, "dilate_iter": 1` | 28 / 0.55 | blobs grow and merge people walking together |
| `"var_threshold": 10` | 32 / 0.58 | more sensitive: noise becomes blobs, 14 false counts |
| `"max_dist": 25` | 24 / 0.52 | tracks break when people move fast, so crossings are lost |
| `"hysteresis_px": 0` | 30 / 0.63 | jitter can now count; the total looks perfect, but that is partly luck |
| `"method": "GAUSS"` | 28 / 0.45 | own one-Gaussian model; the tape becomes "motion" |
| add `"impl": "numpy"` inside `"morphology"` | 27 / 0.60 | own morphology gives exactly the same result as OpenCV |

**Where to change things in code** (in case you're asked to modify the code itself):

| Want to change | File : line |
|---|---|
| order of Task 1 steps | `src/task1_foreground.py:89` `process()` |
| background model choice | `src/task1_foreground.py:42` `ForegroundDetector.__init__` |
| own morphology / own Gaussian | `src/from_scratch.py:17` `_window_op`, `:55` `RunningGaussian` |
| tracker matching | `src/task2_count.py:36` `CentroidTracker.update` |
| crossing rule / dead band | `src/task2_count.py:89` `LineCounter.update` |
| side-of-line formula | `src/common.py:61` `signed_distance` |
| matching tolerance and metrics | `src/evaluate.py:34` `match`, `:49` `evaluate` |

---

## 7. Likely questions and short answers

1. **Why background subtraction rather than frame differencing?** Frame differencing compares only with the previous frame, so a uniformly coloured person shows only their moving *edges*. On the synthetic video it found 1 of 20 crossings. A background model compares with the learned empty scene, so the whole person shows.
2. **What does MOG2 add over a single Gaussian?** Several Gaussians per pixel, so a pixel can have more than one normal appearance (flapping tape, leaves). Measured: one Gaussian gives F1 0.45 on the real video vs 0.60 for MOG2.
3. **How are shadows detected?** A shadow pixel is darker than the background (ratio 0.5–1) with almost the same colour direction. MOG2 marks it 127; I keep only values above 200.
4. **Opening vs closing?** Opening = erode then dilate, which removes small specks. Closing = dilate then erode, which fills small gaps. The order matters because each step undoes the other's size change but not what was removed or filled.
5. **Why a 7×7 closing and not bigger?** Bigger kernels join nearby people into one blob. 11×11 twice lowered F1 from 0.60 to 0.55.
6. **Why does the total look good while F1 is only 0.60?** Errors in both directions cancel: 10 false counts and 13 misses net out to only 3. Event matching exposes this.
7. **How do you know the direction?** The sign of the cross product flips from − to + (moving right) or + to − (moving left).
8. **Why the dead band?** Without it, a centre wobbling on the line counts again and again.
9. **What is the median bootstrap?** The median of 60 frames over the video is a picture of the empty scene, because a passing person is absent in most of those frames. Without it, people present at frame 0 become "ghosts". Measured: 23 counted instead of 27.
10. **Did you tune on the test data?** No. The settings were committed before the annotations. Comparisons are chosen on the first half of the crossings and reported on the second half.
11. **`history` 50 gives F1 0.70. Why not use it?** That number is from the whole video, including the test half. Choosing it would be tuning on test data. It is a candidate to confirm on a new video.
12. **Biggest weakness?** Groups: blobs merge, so counts are lost. The fix is better tracking or a person detector.
13. **Why did splitting blobs by area fail on the real video?** It assumes everyone is the same size. Real people look smaller far from the camera, so big near people were counted as two (42 counted vs 30).
14. **How did you check your own morphology?** Against OpenCV on 25 masks and 64 settings: 0 pixels different (`src/verify_scratch.py`).
15. **Is it real-time?** Yes: 229 frames/s on an Apple M4, and the video is 10 fps.
16. **Why a synthetic video too?** It has exact per-pixel ground truth, so Task 1 masks can be scored. A real video has none.
17. **How did you annotate?** With `src/annotate.py`: I stepped through the video and pressed a key at the frame each person's centre crossed the line. 30 crossings, one annotator.
