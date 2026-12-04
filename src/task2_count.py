"""Task 2: count objects crossing a virtual line.

Steps per frame:
  Task 1 detections -> centroid tracker (gives each object an ID across frames)
  -> for each track, which side of the line is it on? A change of side = one crossing.
  A small 'hysteresis' band around the line stops jitter from counting twice.

Direction names: with the line drawn from p1 to p2, "in" = moving to the right-hand
side of p1->p2. For the default left-to-right horizontal line, "in" = moving DOWN.
Readable names for each direction go in params.json -> line.names.

Usage:
  python src/task2_count.py --video data/x.mp4 --out outputs/x/task2
"""
import argparse
import csv
import os

import cv2
import numpy as np

from common import (iter_frames, line_pixels, load_params, make_writer, open_video,
                    put_label, save_json, signed_distance, within_segment)
from task1_foreground import make_detector


class CentroidTracker:
    """Greedy nearest-centroid matching between frames."""

    def __init__(self, max_dist, max_missed):
        self.max_dist = max_dist
        self.max_missed = max_missed
        self.tracks = {}
        self.next_id = 1

    def update(self, dets):
        ids = list(self.tracks)
        pairs = []
        for ti, tid in enumerate(ids):
            tx, ty = self.tracks[tid]["c"]
            for di, d in enumerate(dets):
                dist = np.hypot(d["cx"] - tx, d["cy"] - ty)
                if dist <= self.max_dist:
                    pairs.append((dist, tid, di))
        pairs.sort()
        used_t, used_d = set(), set()
        for _, tid, di in pairs:
            if tid in used_t or di in used_d:
                continue
            used_t.add(tid); used_d.add(di)
            t = self.tracks[tid]
            t["c"] = (dets[di]["cx"], dets[di]["cy"])
            t["box"] = dets[di]
            t["hits"] += 1
            t["missed"] = 0
            t["trail"].append(tuple(map(int, t["c"])))
            t["updated"] = True
        for tid in ids:
            if tid not in used_t:
                self.tracks[tid]["missed"] += 1
                self.tracks[tid]["updated"] = False
                if self.tracks[tid]["missed"] > self.max_missed:
                    del self.tracks[tid]
        for di, d in enumerate(dets):
            if di not in used_d:
                self.tracks[self.next_id] = dict(c=(d["cx"], d["cy"]), box=d, hits=1, missed=0,
                                                 trail=[(int(d["cx"]), int(d["cy"]))],
                                                 side=0, updated=True)
                self.next_id += 1
        return self.tracks


class LineCounter:
    def __init__(self, a, b, hysteresis, min_hits, area_split=False):
        self.a, self.b = a, b
        self.h = hysteresis
        self.min_hits = min_hits
        self.area_split = area_split
        self.areas = []          # blob areas seen so far, to estimate one person's size
        self.counts = {"in": 0, "out": 0}

    def people_in_blob(self, area):
        """Optional fix for merged blobs: a blob about twice the typical size
        counts as two people. Typical size = median blob area seen so far."""
        if not self.area_split or len(self.areas) < 20:
            return 1
        return max(1, int(round(area / np.median(self.areas))))

    def update(self, tracks, frame_idx):
        events = []
        for tid, t in tracks.items():
            if not t["updated"] or not within_segment(t["c"], self.a, self.b):
                continue
            d = signed_distance(t["c"], self.a, self.b)
            side = 1 if d > self.h else (-1 if d < -self.h else 0)
            if side == 0:            # inside the dead band: keep previous side
                continue
            self.areas.append(t["box"]["area"])
            if t["side"] != 0 and side != t["side"] and t["hits"] >= self.min_hits:
                direction = "in" if side == 1 else "out"
                for _ in range(self.people_in_blob(t["box"]["area"])):
                    self.counts[direction] += 1
                    events.append(dict(frame=frame_idx, track_id=tid, direction=direction,
                                       x=round(t["c"][0], 1), y=round(t["c"][1], 1)))
            t["side"] = side
        return events


def draw(frame, tracks, counter, i, names=None):
    names = names or {"in": "in", "out": "out"}
    out = frame.copy()
    cv2.line(out, counter.a, counter.b, (0, 255, 255), 2)
    for tid, t in tracks.items():
        if not t["updated"]:
            continue
        b = t["box"]
        cv2.rectangle(out, (b["x"], b["y"]), (b["x"] + b["w"], b["y"] + b["h"]), (0, 255, 0), 2)
        cv2.polylines(out, [np.array(t["trail"][-30:], np.int32)], False, (255, 128, 0), 2)
        put_label(out, f"#{tid}", (b["x"], max(b["y"] - 20, 0)), scale=0.45)
    put_label(out, f"frame {i}   IN ({names['in']}) {counter.counts['in']}   OUT ({names['out']}) {counter.counts['out']}",
              scale=0.6, color=(0, 255, 255))
    return out


def run_counting(video, p, out_dir=None, write_video=True):
    """Runs Task 1 + Task 2. Returns (events, per-frame cumulative counts)."""
    _, fps, _ = open_video(video)
    det = make_detector(video, p)
    tr = p["tracking"]
    tracker = CentroidTracker(tr["max_dist"], tr["max_missed"])
    counter, writer, events, cum = None, None, [], []
    for i, frame in iter_frames(video, p["preprocess"]["resize_width"]):
        if counter is None:
            h, w = frame.shape[:2]
            a, b = line_pixels(p["line"], w, h)
            counter = LineCounter(a, b, p["line"]["hysteresis_px"], tr["min_hits"],
                                  tr.get("area_split", False))
            if write_video and out_dir:
                writer = make_writer(os.path.join(out_dir, "task2_counting.mp4"), fps, (w, h))
        _, dets = det.process(frame)
        tracks = tracker.update(dets)
        for e in counter.update(tracks, i):
            e["time_s"] = round(i / fps, 2)
            events.append(e)
        cum.append((i, counter.counts["in"], counter.counts["out"]))
        if writer:
            writer.write(draw(frame, tracks, counter, i, p["line"].get("names")))
    if writer:
        writer.release()
    return events, cum, fps


def write_csv(rows, path, fields):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: r[k] for k in fields})


def run(video, params, out_dir):
    p = load_params(params) if isinstance(params, str) else params
    os.makedirs(out_dir, exist_ok=True)
    events, cum, fps = run_counting(video, p, out_dir)
    write_csv(events, os.path.join(out_dir, "pred_events.csv"), ["frame", "time_s", "track_id", "direction", "x", "y"])
    write_csv([dict(frame=f, cum_in=a, cum_out=b) for f, a, b in cum],
              os.path.join(out_dir, "counts_per_frame.csv"), ["frame", "cum_in", "cum_out"])
    summary = dict(video=os.path.basename(video), frames=len(cum), fps=fps,
                   count_in=cum[-1][1] if cum else 0, count_out=cum[-1][2] if cum else 0,
                   line=p["line"], tracking=p["tracking"])
    save_json(summary, os.path.join(out_dir, "task2_summary.json"))
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--params", default="params.json")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    print(run(a.video, a.params, a.out))
