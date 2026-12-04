| variant | change | true | predicted | count_error | TP | FP | FN | precision | recall | f1 |
|---|---|---|---|---|---|---|---|---|---|---|
| baseline (params.json) | - | 30 | 27 | 3 | 17 | 10 | 13 | 0.63 | 0.567 | 0.596 |
| no morphology | morphology.open_ksize=1, morphology.close_ksize=1, morphology.dilate_iter=0 | 30 | 27 | 3 | 17 | 10 | 13 | 0.63 | 0.567 | 0.596 |
| opening only | morphology.close_ksize=1, morphology.dilate_iter=0 | 30 | 27 | 3 | 17 | 10 | 13 | 0.63 | 0.567 | 0.596 |
| shadows kept | morphology.shadow_threshold=100 | 30 | 24 | 6 | 13 | 11 | 17 | 0.542 | 0.433 | 0.481 |
| big closing (11x2 + dilate) | morphology.close_ksize=11, morphology.close_iter=2, morphology.dilate_iter=1 | 30 | 28 | 2 | 16 | 12 | 14 | 0.571 | 0.533 | 0.552 |
| KNN subtractor | background.method=KNN | 30 | 26 | 4 | 17 | 9 | 13 | 0.654 | 0.567 | 0.607 |
| frame differencing | background.method=FRAMEDIFF | 30 | 26 | 4 | 16 | 10 | 14 | 0.615 | 0.533 | 0.571 |
| no median bootstrap | preprocess.bootstrap_median_frames=0 | 30 | 23 | 7 | 15 | 8 | 15 | 0.652 | 0.5 | 0.566 |
| min_area 100 | detection.min_area=100 | 30 | 28 | 2 | 17 | 11 | 13 | 0.607 | 0.567 | 0.586 |
| min_area 1500 | detection.min_area=1500 | 30 | 11 | 19 | 7 | 4 | 23 | 0.636 | 0.233 | 0.341 |
| no hysteresis | line.hysteresis_px=0 | 30 | 30 | 0 | 19 | 11 | 11 | 0.633 | 0.633 | 0.633 |
| tracker max_dist 25 | tracking.max_dist=25 | 30 | 24 | 6 | 14 | 10 | 16 | 0.583 | 0.467 | 0.519 |
| + split merged blobs by area | tracking.area_split=True | 30 | 42 | 12 | 19 | 23 | 11 | 0.452 | 0.633 | 0.528 |
