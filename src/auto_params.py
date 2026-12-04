"""Work out params for a new video automatically, instead of editing JSON by hand.

What it measures (from a quick first pass over the video):
  * fps, resolution            -> match tolerance (= 1 s of frames), tracker step size
  * how tracks move            -> line orientation: across the main direction of motion
  * where tracks go            -> line position: the place that the most tracks cross
  * typical blob size          -> min_area (small fraction of a typical person/vehicle)
It writes a params file plus a preview image (chosen line + the tracks it saw),
so you can check the choice by eye before trusting the counts.

Usage:
  python src/auto_params.py --video data/x.mp4 --out params_x.json
"""
import argparse
import os

import cv2
import numpy as np

from common import iter_frames, load_params, open_video, put_label, resize_frame, save_json
from task1_foreground import ForegroundDetector, sample_for_bootstrap
from task2_count import CentroidTracker


def observe(video, p, max_frames):
    """Run detection + tracking on the first frames; return finished tracks and blob areas."""
    det = ForegroundDetector(p)
    det.bootstrap(sample_for_bootstrap(video, p, p["preprocess"]["bootstrap_median_frames"]))
    tracker = CentroidTracker(p["tracking"]["max_dist"], p["tracking"]["max_missed"])
    paths, areas, first = {}, [], None
    for i, frame in iter_frames(video, p["preprocess"]["resize_width"]):
        if i >= max_frames:
            break
        if first is None:
            first = frame.copy()
        _, dets = det.process(frame)
        for tid, t in tracker.update(dets).items():
            if t["updated"]:
                paths.setdefault(tid, []).append(t["c"])
                areas.append(t["box"]["area"])
    return [np.array(v) for v in paths.values()], np.array(areas), first


def best_position(tracks, axis, size):
    """Line position (fraction 0.2..0.8) that the most tracks cross along `axis` (0=x, 1=y).
    `size` is the frame width (axis 0) or height (axis 1) in pixels."""
    cands = np.linspace(0.2, 0.8, 25)
    lo = np.array([t[:, axis].min() for t in tracks]) / size
    hi = np.array([t[:, axis].max() for t in tracks]) / size
    scores = [int(np.sum((lo < c) & (hi > c))) for c in cands]
    # ties -> the candidate closest to the centre of the frame
    best = max(range(len(cands)), key=lambda k: (scores[k], -abs(cands[k] - 0.5)))
    return float(cands[best]), scores[best]


def auto(video, base_params="params.json", max_frames=1200):
    p = load_params(base_params)
    _, fps, n = open_video(video)
    cap = cv2.VideoCapture(video)
    ok, f0 = cap.read()
    cap.release()
    w0 = f0.shape[1]
    if w0 > 1280:                                   # big videos: shrink for speed
        p["preprocess"]["resize_width"] = 960
    f0 = resize_frame(f0, p["preprocess"]["resize_width"])
    h, w = f0.shape[:2]

    p["tracking"]["max_dist"] = int(round(0.08 * max(w, h)))
    p["detection"]["min_area"] = int(0.0003 * w * h)          # permissive for the first pass
    p["detection"]["max_area"] = int(0.3 * w * h)
    tracks, areas, first = observe(video, p, max_frames)

    # keep tracks that lived >= 1/2 s and actually moved (> 5 % of the frame)
    moving = [t for t in tracks if len(t) >= max(5, fps / 2)
              and np.hypot(*(t[-1] - t[0])) > 0.05 * max(w, h)]
    notes = dict(frames_observed=min(n, max_frames), fps=fps, size=[w, h], moving_tracks=len(moving))
    if len(moving) < 3:
        notes["warning"] = "too few moving objects seen; kept default horizontal line"
        horiz_motion = False
    else:
        dx = sum(abs(t[-1, 0] - t[0, 0]) for t in moving)
        dy = sum(abs(t[-1, 1] - t[0, 1]) for t in moving)
        horiz_motion = dx > dy
        notes["total_motion_px"] = dict(horizontal=round(float(dx)), vertical=round(float(dy)))

    if horiz_motion:      # people move left/right -> vertical line, "in" = moving right
        pos, crossing = best_position(moving, 0, w) if moving else (0.5, 0)
        p["line"].update(p1=[round(pos, 3), 1.0], p2=[round(pos, 3), 0.0], names={"in": "right", "out": "left"})
    else:                 # people move up/down -> horizontal line, "in" = moving down
        pos, crossing = best_position(moving, 1, h) if moving else (0.5, 0)
        p["line"].update(p1=[0.0, round(pos, 3)], p2=[1.0, round(pos, 3)], names={"in": "down", "out": "up"})
    notes["tracks_crossing_chosen_line"] = crossing

    if len(areas) >= 20:
        typical = float(np.median(areas))
        p["detection"]["min_area"] = int(max(50, 0.2 * typical))
        notes["median_blob_area_px"] = round(typical)
    p["evaluation"]["match_tolerance_frames"] = int(round(fps))
    p["_auto_notes"] = notes

    # preview: the tracks seen + the chosen line
    prev = first.copy()
    for t in moving:
        cv2.polylines(prev, [t.astype(np.int32)], False, (255, 128, 0), 2)
    a = (int(p["line"]["p1"][0] * (w - 1)), int(p["line"]["p1"][1] * (h - 1)))
    b = (int(p["line"]["p2"][0] * (w - 1)), int(p["line"]["p2"][1] * (h - 1)))
    cv2.line(prev, a, b, (0, 255, 255), 3)
    put_label(prev, f"auto line: {len(moving)} tracks seen, {crossing} cross it   "
                    f"in={p['line']['names']['in']}  min_area={p['detection']['min_area']}")
    return p, prev


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--out", required=True, help="params file to write, e.g. params_x.json")
    ap.add_argument("--base", default="params.json", help="defaults for everything not measured")
    ap.add_argument("--frames", type=int, default=1200, help="how many frames to watch")
    a = ap.parse_args()
    p, prev = auto(a.video, a.base, a.frames)
    save_json(p, a.out)
    img = os.path.splitext(a.out)[0] + "_preview.png"
    cv2.imwrite(img, prev)
    print(f"wrote {a.out} and {img}")
    print("line:", p["line"], "\nmin_area:", p["detection"]["min_area"], " tolerance:",
          p["evaluation"]["match_tolerance_frames"], "\nnotes:", p["_auto_notes"])
