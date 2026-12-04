| variant | change | true | predicted | count_error | TP | FP | FN | precision | recall | f1 | tune_f1 | tune_count_error | test_f1 | test_count_error | pixel_f1_final_mask |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline (settings file) | - | 20 | 17 | 3 | 17 | 0 | 3 | 1.0 | 0.85 | 0.919 | 0.889 | 3 | 1.0 | 0 | 0.9121 |
| no morphology | morphology.open_ksize=1, morphology.close_ksize=1, morphology.dilate_iter=0 | 20 | 19 | 1 | 19 | 0 | 1 | 1.0 | 0.95 | 0.974 | 0.966 | 1 | 1.0 | 0 | 0.9137 |
| opening only | morphology.close_ksize=1, morphology.dilate_iter=0 | 20 | 19 | 1 | 19 | 0 | 1 | 1.0 | 0.95 | 0.974 | 0.966 | 1 | 1.0 | 0 | 0.9139 |
| shadows kept | morphology.shadow_threshold=100 | 20 | 16 | 4 | 16 | 0 | 4 | 1.0 | 0.8 | 0.889 | 0.889 | 3 | 0.889 | 1 | 0.7043 |
| big closing (11x2 + dilate) | morphology.close_ksize=11, morphology.close_iter=2, morphology.dilate_iter=1 | 20 | 16 | 4 | 16 | 0 | 4 | 1.0 | 0.8 | 0.889 | 0.846 | 4 | 1.0 | 0 | 0.8543 |
| KNN subtractor | background.method=KNN | 20 | 17 | 3 | 17 | 0 | 3 | 1.0 | 0.85 | 0.919 | 0.889 | 3 | 1.0 | 0 | 0.9091 |
| frame differencing | background.method=FRAMEDIFF | 20 | 1 | 19 | 1 | 0 | 19 | 1.0 | 0.05 | 0.095 | 0.125 | 14 | 0.0 | 5 | 0.0042 |
| no median bootstrap | preprocess.bootstrap_median_frames=0 | 20 | 17 | 3 | 17 | 0 | 3 | 1.0 | 0.85 | 0.919 | 0.889 | 3 | 1.0 | 0 | 0.913 |
| min_area 100 | detection.min_area=100 | 20 | 17 | 3 | 17 | 0 | 3 | 1.0 | 0.85 | 0.919 | 0.889 | 3 | 1.0 | 0 | 0.9199 |
| min_area 1500 | detection.min_area=1500 | 20 | 1 | 19 | 1 | 0 | 19 | 1.0 | 0.05 | 0.095 | 0.125 | 14 | 0.0 | 5 | 0.2752 |
| no hysteresis | line.hysteresis_px=0 | 20 | 17 | 3 | 17 | 0 | 3 | 1.0 | 0.85 | 0.919 | 0.889 | 3 | 1.0 | 0 | 0.9121 |
| tracker max_dist 25 | tracking.max_dist=25 | 20 | 16 | 4 | 16 | 0 | 4 | 1.0 | 0.8 | 0.889 | 0.846 | 4 | 1.0 | 0 | 0.9121 |
| + split merged blobs by area | tracking.area_split=True | 20 | 19 | 1 | 18 | 1 | 2 | 0.947 | 0.9 | 0.923 | 0.897 | 1 | 1.0 | 0 | 0.9121 |
| own Gaussian model (GAUSS) | background.method=GAUSS | 20 | 18 | 2 | 18 | 0 | 2 | 1.0 | 0.9 | 0.947 | 0.929 | 2 | 1.0 | 0 | 0.8962 |
| own NumPy morphology | morphology.impl=numpy | 20 | 17 | 3 | 17 | 0 | 3 | 1.0 | 0.85 | 0.919 | 0.889 | 3 | 1.0 | 0 | 0.9121 |
