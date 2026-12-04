"""Task 1: moving-object (foreground) detection with background subtraction
and morphological cleanup.

Pipeline per frame:
  input -> Gaussian blur -> background subtractor (MOG2 / KNN / frame difference)
        -> drop shadow pixels (threshold) -> opening (remove specks)
        -> closing (fill gaps inside a person) -> dilation -> contour area filter

Usage:
  python src/task1_foreground.py --video data/x.mp4 --out outputs/x/task1 [--gt-masks gt_masks.npz]
"""
import argparse
import os
import time

import cv2
import numpy as np

import from_scratch as fs
from common import (grid, iter_frames, load_params, make_writer, open_video,
                    put_label, resize_frame, save_json)

STAGES = ["raw", "no_shadow", "opened", "closed", "final"]


class FrameDiff:
    """Baseline: difference between consecutive frames (no background model)."""

    def __init__(self, threshold):
        self.prev = None
        self.t = threshold

    def apply(self, frame, learningRate=-1):
        g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if self.prev is None:
            self.prev = g
        d = cv2.absdiff(g, self.prev)
        self.prev = g
        return np.where(d > self.t, 255, 0).astype(np.uint8)


class ForegroundDetector:
    def __init__(self, p):
        self.p = p
        bg = p["background"]
        if bg["method"] == "MOG2":
            self.sub = cv2.createBackgroundSubtractorMOG2(
                history=bg["history"], varThreshold=bg["var_threshold"],
                detectShadows=bg["detect_shadows"])
        elif bg["method"] == "KNN":
            self.sub = cv2.createBackgroundSubtractorKNN(
                history=bg["history"], dist2Threshold=bg["dist2_threshold"],
                detectShadows=bg["detect_shadows"])
        elif bg["method"] == "FRAMEDIFF":
            self.sub = FrameDiff(bg["framediff_threshold"])
        elif bg["method"] == "GAUSS":     # own implementation, see from_scratch.py
            self.sub = fs.RunningGaussian(alpha=bg.get("gauss_alpha", 0.01),
                                          k_sigma=bg.get("gauss_k_sigma", 2.5))
        else:
            raise ValueError(bg["method"])
        self.lr = bg["learning_rate"]
        m = p["morphology"]
        self.k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (m["open_ksize"],) * 2) if m["open_ksize"] > 1 else None
        self.k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (m["close_ksize"],) * 2) if m["close_ksize"] > 1 else None
        self.k_dil = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        # "opencv" = cv2.morphologyEx, "numpy" = own code in from_scratch.py (same output)
        if m.get("impl", "opencv") == "numpy":
            self.open_fn, self.close_fn, self.dilate_fn = fs.opening, fs.closing, fs.dilate
        else:
            self.open_fn = lambda x, k, it: cv2.morphologyEx(x, cv2.MORPH_OPEN, k, iterations=it)
            self.close_fn = lambda x, k, it: cv2.morphologyEx(x, cv2.MORPH_CLOSE, k, iterations=it)
            self.dilate_fn = lambda x, k, it: cv2.dilate(x, k, iterations=it)

    def _pre(self, frame):
        k = self.p["preprocess"]["blur_ksize"]
        return cv2.GaussianBlur(frame, (k, k), 0) if k > 1 else frame

    def bootstrap(self, frames):
        """Teach the model an empty-scene image before processing starts.
        The pixel-wise median of frames spread over the video removes people who
        are only passing through, so the model does not start with 'ghosts'."""
        if not frames or isinstance(self.sub, FrameDiff):
            return
        median = np.median(np.stack(frames), axis=0).astype(np.uint8)
        med = self._pre(median)
        for _ in range(30):
            self.sub.apply(med, learningRate=0.1)

    def process(self, frame):
        """Returns (stages dict, detections list). Each detection:
        dict(x, y, w, h, cx, cy, area)."""
        m = self.p["morphology"]
        raw = self.sub.apply(self._pre(frame), learningRate=self.lr)
        # MOG2/KNN/GAUSS mark shadows as 127 and foreground as 255: keep only 255.
        _, no_shadow = cv2.threshold(raw, m["shadow_threshold"], 255, cv2.THRESH_BINARY)
        opened = self.open_fn(no_shadow, self.k_open, m["open_iter"]) if self.k_open is not None else no_shadow
        closed = self.close_fn(opened, self.k_close, m["close_iter"]) if self.k_close is not None else opened
        if m["dilate_iter"] > 0:
            closed = self.dilate_fn(closed, self.k_dil, m["dilate_iter"])

        d = self.p["detection"]
        contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        final = np.zeros_like(closed)
        dets = []
        for c in contours:
            area = cv2.contourArea(c)
            if not (d["min_area"] <= area <= d["max_area"]):
                continue
            cv2.drawContours(final, [c], -1, 255, -1)
            x, y, w, h = cv2.boundingRect(c)
            mo = cv2.moments(c)
            cx, cy = (mo["m10"] / mo["m00"], mo["m01"] / mo["m00"]) if mo["m00"] else (x + w / 2, y + h / 2)
            dets.append(dict(x=x, y=y, w=w, h=h, cx=cx, cy=cy, area=area))
        stages = dict(raw=raw, no_shadow=no_shadow, opened=opened, closed=closed, final=final)
        return stages, dets


def sample_for_bootstrap(video, p, k):
    if k <= 0:
        return []
    cap, _, n = open_video(video)
    idx = np.linspace(0, max(n - 1, 0), k).astype(int)
    out = []
    for i in idx:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, f = cap.read()
        if ok:
            out.append(resize_frame(f, p["preprocess"]["resize_width"]))
    cap.release()
    return out


def make_detector(video, p):
    det = ForegroundDetector(p)
    det.bootstrap(sample_for_bootstrap(video, p, p["preprocess"]["bootstrap_median_frames"]))
    return det


def draw_detections(frame, dets, color=(0, 255, 0)):
    out = frame.copy()
    for d in dets:
        cv2.rectangle(out, (d["x"], d["y"]), (d["x"] + d["w"], d["y"] + d["h"]), color, 2)
    return out


def pixel_scores(pred, gt):
    tp = int(np.count_nonzero((pred > 0) & gt))
    fp = int(np.count_nonzero((pred > 0) & ~gt))
    fn = int(np.count_nonzero((pred == 0) & gt))
    return tp, fp, fn


def prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return dict(precision=round(p, 4), recall=round(r, 4), f1=round(f, 4))


def run(video, params, out_dir, gt_masks=None, n_grids=6, write_video=True):
    p = load_params(params) if isinstance(params, str) else params
    os.makedirs(out_dir, exist_ok=True)
    _, fps, n = open_video(video)
    det = make_detector(video, p)

    gt = None
    if gt_masks:
        z = np.load(gt_masks)
        gt = {int(i): m.astype(bool) for i, m in zip(z["frames"], z["masks"])}
    acc = {s: [0, 0, 0] for s in STAGES}

    grid_at = set(np.linspace(n * 0.15, n * 0.85, n_grids).astype(int).tolist())
    writer = None
    n_dets, t0 = [], time.time()
    for i, frame in iter_frames(video, p["preprocess"]["resize_width"]):
        stages, dets = det.process(frame)
        n_dets.append(len(dets))
        overlay = draw_detections(frame, dets)
        put_label(overlay, f"frame {i}  objects {len(dets)}")

        if write_video:
            if writer is None:
                h, w = frame.shape[:2]
                writer = make_writer(os.path.join(out_dir, "task1_detections.mp4"), fps, (w * 2, h))
            writer.write(np.hstack([overlay, cv2.cvtColor(stages["final"], cv2.COLOR_GRAY2BGR)]))

        if i in grid_at:
            img = grid([frame, stages["raw"], stages["no_shadow"], stages["opened"], stages["closed"], overlay],
                       ["(a) input", "(b) raw BG-sub (grey=shadow)", "(c) shadows removed",
                        "(d) opening", "(e) closing (+ dilation if set)", "(f) final boxes (area filter)"])
            cv2.imwrite(os.path.join(out_dir, f"stages_frame{i:05d}.png"), img)

        if gt is not None and i in gt:
            for s in STAGES:
                tp, fp, fn = pixel_scores(stages[s], gt[i])
                acc[s][0] += tp; acc[s][1] += fp; acc[s][2] += fn
    elapsed = time.time() - t0
    if writer:
        writer.release()

    summary = dict(video=os.path.basename(video), frames=len(n_dets), processing_fps=round(len(n_dets) / elapsed, 1),
                   mean_objects_per_frame=round(float(np.mean(n_dets)), 2), params=p)
    if gt is not None:
        summary["pixel_metrics_by_stage"] = {s: prf(*acc[s]) for s in STAGES}
    save_json(summary, os.path.join(out_dir, "task1_summary.json"))
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--params", default="params.json")
    ap.add_argument("--out", required=True)
    ap.add_argument("--gt-masks", default=None, help="optional .npz of ground-truth masks (synthetic video)")
    a = ap.parse_args()
    s = run(a.video, a.params, a.out, a.gt_masks)
    print({k: v for k, v in s.items() if k != "params"})
