"""Check that the own NumPy morphology (from_scratch.py) gives exactly the same
pixels as OpenCV, on real foreground masks and on random masks, and time both.

Usage: python src/verify_scratch.py --video data/vtest/vtest.avi --out outputs/verify_scratch.json
"""
import argparse
import time

import cv2
import numpy as np

import from_scratch as fs
from common import iter_frames, save_json

OPS = {
    "erode": (fs.erode, lambda m, k, it: cv2.erode(m, k, iterations=it)),
    "dilate": (fs.dilate, lambda m, k, it: cv2.dilate(m, k, iterations=it)),
    "opening": (fs.opening, lambda m, k, it: cv2.morphologyEx(m, cv2.MORPH_OPEN, k, iterations=it)),
    "closing": (fs.closing, lambda m, k, it: cv2.morphologyEx(m, cv2.MORPH_CLOSE, k, iterations=it)),
}


def masks_from_video(video, n=20):
    sub = cv2.createBackgroundSubtractorMOG2(500, 25, True)
    out = []
    for i, f in iter_frames(video):
        m = sub.apply(cv2.GaussianBlur(f, (5, 5), 0))
        if i >= 60 and i % 30 == 0:
            out.append(np.where(m > 200, 255, 0).astype(np.uint8))
        if len(out) >= n:
            break
    return out


def main(video, out):
    rng = np.random.default_rng(0)
    masks = masks_from_video(video)
    masks += [np.where(rng.random((240, 320)) > 0.7, 255, 0).astype(np.uint8) for _ in range(5)]
    rows, total_bad = [], 0
    for name, (mine, ref) in OPS.items():
        for shape in [cv2.MORPH_ELLIPSE, cv2.MORPH_RECT]:
            for k in [3, 5, 7, 11]:
                se = cv2.getStructuringElement(shape, (k, k))
                for it in [1, 2]:
                    bad, t_mine, t_ref = 0, 0.0, 0.0
                    for m in masks:
                        t0 = time.perf_counter(); a = mine(m, se, it); t_mine += time.perf_counter() - t0
                        t0 = time.perf_counter(); b = ref(m, se, it); t_ref += time.perf_counter() - t0
                        bad += int(np.count_nonzero(a != b))
                    total_bad += bad
                    rows.append(dict(op=name, element="ellipse" if shape == cv2.MORPH_ELLIPSE else "rect",
                                     ksize=k, iterations=it, masks=len(masks), mismatched_pixels=bad,
                                     ms_per_mask_numpy=round(1000 * t_mine / len(masks), 2),
                                     ms_per_mask_opencv=round(1000 * t_ref / len(masks), 3)))
    res = dict(cases=len(rows), total_mismatched_pixels=total_bad, rows=rows)
    save_json(res, out)
    print(f"{len(rows)} cases x {len(masks)} masks: {total_bad} mismatched pixels in total")
    for r in rows:
        if r["element"] == "ellipse" and r["iterations"] == 1:
            print(f"  {r['op']:8s} k={r['ksize']:2d}: numpy {r['ms_per_mask_numpy']:7.2f} ms, opencv {r['ms_per_mask_opencv']:6.3f} ms")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--out", default="outputs/verify_scratch.json")
    a = ap.parse_args()
    main(a.video, a.out)
