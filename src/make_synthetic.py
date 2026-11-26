"""Make a synthetic fixed-camera test video whose true answers are known exactly.

Why: lets us test the pipeline and measure pixel-level accuracy for Task 1
(real videos have no per-pixel ground truth). It is NOT a replacement for the
real video + manual annotation required by the brief.

What is in the scene (each item stresses one part of the pipeline):
  * textured background, sensor noise, slow lighting drift  -> background model
  * a swaying 'tree' patch                                  -> opening + area filter
  * people (body + head) with cast shadows                  -> shadow removal
  * people crossing the line both ways, at different speeds -> counting
  * two people walking side by side                         -> merge failure case
  * one person who stops for ~6 s                           -> absorbed into background
  * people walking sideways above the line                  -> must NOT be counted

Outputs: <out>/synthetic.mp4, synthetic_gt.csv (frame,direction), synthetic_gt_masks.npz
"""
import argparse
import csv
import os

import cv2
import numpy as np

W, H, FPS, N = 640, 360, 25, 750
LINE_Y = int(0.5 * (H - 1))


def background(rng):
    base = np.zeros((H, W, 3), np.float32)
    grad = np.linspace(90, 150, H, dtype=np.float32)[:, None]
    base[:] = np.dstack([grad * 0.9, grad, grad * 1.05])
    tex = cv2.GaussianBlur(rng.normal(0, 18, (H, W)).astype(np.float32), (0, 0), 3)
    base += tex[..., None]
    for _ in range(8):  # static objects (benches, bins, building edges)
        x, y = rng.integers(0, W - 60), rng.integers(0, H - 40)
        cv2.rectangle(base, (int(x), int(y)), (int(x + rng.integers(20, 80)), int(y + rng.integers(10, 40))),
                      tuple(float(c) for c in rng.integers(40, 200, 3)), -1)
    for x in range(0, W, 80):  # paving lines
        cv2.line(base, (x, 0), (x + 40, H), (110, 115, 120), 1)
    return base


def make_people(rng):
    P = []

    def add(start, x, vy, vx=0.0, stop_at=None, stop_len=0, y0=None):
        w, h = int(rng.integers(20, 30)), int(rng.integers(48, 66))
        y = y0 if y0 is not None else (-h if vy > 0 else H + h)
        P.append(dict(start=start, x=float(x), y=float(y), vx=vx, vy=vy, w=w, h=h,
                      color=tuple(float(c) for c in rng.integers(20, 235, 3)),
                      stop_at=stop_at, stop_len=stop_len, stopped=0))

    t = 40
    for k in range(16):                       # ordinary walkers, both directions
        vy = float(rng.uniform(1.6, 3.2)) * (1 if k % 2 == 0 else -1)
        add(t, rng.uniform(60, W - 60), vy, vx=float(rng.uniform(-0.4, 0.4)))
        t += int(rng.integers(15, 35))
    add(200, 300, 2.2); add(200, 300 + 26, 2.2)      # side by side, touching -> merge case
    add(260, 150, 4.5)                                 # fast walker
    add(120, 480, -1.8, stop_at=80, stop_len=150)      # stops for 6 s, above the line
    add(300, -40, 0.0, vx=2.5, y0=70)                  # sideways, never crosses
    add(420, W + 40, 0.0, vx=-2.0, y0=95)              # sideways, never crosses
    return P


def step(p, f):
    if f < p["start"]:
        return True        # not entered yet
    if p["stop_at"] is not None and p["stopped"] < p["stop_len"] and abs(p["y"] - p["stop_at"]) < abs(p["vy"]):
        p["stopped"] += 1
    else:
        p["x"] += p["vx"]; p["y"] += p["vy"]
    return -100 < p["y"] < H + 100 and -100 < p["x"] < W + 100


def render(bg, people, f, rng):
    img = bg * (1.0 + 0.05 * np.sin(2 * np.pi * f / 400))         # lighting drift
    tree = img[30:130, 540:620].copy()                            # swaying tree
    img[30:130, 540:620] = np.roll(tree, int(round(4 * np.sin(f * 0.35))), axis=1)
    mask = np.zeros((H, W), np.uint8)
    for p in people:
        if f < p["start"]:
            continue
        cx, cy, w, h = int(p["x"]), int(p["y"]), p["w"], p["h"]
        sh = np.zeros((H, W), np.uint8)                            # shadow: darker ground
        cv2.ellipse(sh, (cx + 14, cy + int(h * 0.45)), (int(w * 0.9), int(h * 0.18)), 0, 0, 360, 255, -1)
        img[sh > 0] *= 0.6
    for p in people:
        if f < p["start"]:
            continue
        cx, cy, w, h = int(p["x"]), int(p["y"]), p["w"], p["h"]
        body = np.zeros((H, W), np.uint8)
        cv2.ellipse(body, (cx, cy), (w // 2, int(h * 0.38)), 0, 0, 360, 255, -1)
        cv2.circle(body, (cx, cy - int(h * 0.48)), max(w // 3, 5), 255, -1)
        img[body > 0] = p["color"]
        mask |= body
    img += rng.normal(0, 4, img.shape).astype(np.float32)          # sensor noise
    return np.clip(img, 0, 255).astype(np.uint8), mask


def main(out):
    os.makedirs(out, exist_ok=True)
    rng = np.random.default_rng(7)
    bg = background(rng)
    people = make_people(rng)
    vw = cv2.VideoWriter(os.path.join(out, "synthetic.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    events, gt_frames, gt_masks = [], [], []
    alive = [True] * len(people)
    for f in range(N):
        for k, p in enumerate(people):
            if alive[k]:
                prev_y = p["y"]
                alive[k] = step(p, f)
                if f >= p["start"] and (prev_y - LINE_Y) * (p["y"] - LINE_Y) < 0:
                    events.append((f, "in" if p["y"] > prev_y else "out"))
        frame, mask = render(bg, [p for k, p in enumerate(people) if alive[k]], f, rng)
        vw.write(frame)
        if f >= 60 and f % 5 == 0:
            gt_frames.append(f); gt_masks.append(mask > 0)
    vw.release()
    with open(os.path.join(out, "synthetic_gt.csv"), "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["frame", "direction"]); w.writerows(events)
    np.savez_compressed(os.path.join(out, "synthetic_gt_masks.npz"), frames=np.array(gt_frames), masks=np.array(gt_masks))
    print(f"wrote {N} frames, {len(events)} true crossings "
          f"(in={sum(e[1]=='in' for e in events)}, out={sum(e[1]=='out' for e in events)}), {len(gt_frames)} GT masks")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/synthetic")
    main(ap.parse_args().out)
