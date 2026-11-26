"""Shared helpers: parameters, video I/O, line geometry, drawing."""
import json
import os

import cv2
import numpy as np


def load_params(path):
    with open(path) as f:
        return json.load(f)


def save_json(obj, path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)


def open_video(path):
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise SystemExit(f"Cannot open video: {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    return cap, fps, n


def resize_frame(frame, width):
    """Resize to a fixed width (keeps aspect ratio). width=0 means no resize."""
    if not width or frame.shape[1] == width:
        return frame
    h = int(round(frame.shape[0] * width / frame.shape[1]))
    return cv2.resize(frame, (width, h), interpolation=cv2.INTER_AREA)


def iter_frames(path, resize_width=0):
    cap, _, _ = open_video(path)
    i = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        yield i, resize_frame(frame, resize_width)
        i += 1
    cap.release()


def make_writer(path, fps, size):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    return cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, size)


def line_pixels(line_cfg, w, h):
    """Line endpoints are given as fractions of the frame size in params.json."""
    p1 = (int(line_cfg["p1"][0] * (w - 1)), int(line_cfg["p1"][1] * (h - 1)))
    p2 = (int(line_cfg["p2"][0] * (w - 1)), int(line_cfg["p2"][1] * (h - 1)))
    return p1, p2


def signed_distance(p, a, b):
    """Signed perpendicular distance of point p from line a->b (pixels).
    Positive = right-hand side when walking from a to b (below a left-to-right line)."""
    ax, ay = a
    bx, by = b
    px, py = p
    cross = (bx - ax) * (py - ay) - (by - ay) * (px - ax)
    return cross / (np.hypot(bx - ax, by - ay) + 1e-9)


def within_segment(p, a, b):
    """True if p projects onto the segment a-b (not beyond its ends)."""
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    t = np.dot(np.asarray(p, float) - a, b - a) / (np.dot(b - a, b - a) + 1e-9)
    return 0.0 <= t <= 1.0


def put_label(img, text, org=(8, 8), scale=0.55, color=(255, 255, 255), bg=(0, 0, 0)):
    """Text with a filled background box so it stays readable on any frame."""
    (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
    x, y = org
    cv2.rectangle(img, (x - 4, y - 4), (x + tw + 4, y + th + base + 2), bg, -1)
    cv2.putText(img, text, (x, y + th), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)
    return img


def to_bgr(img):
    return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR) if img.ndim == 2 else img


def grid(panels, labels, cols=3, width=360):
    """Tile labelled panels (grayscale or colour) into one image."""
    tiles = []
    for img, lab in zip(panels, labels):
        t = resize_frame(to_bgr(img).copy(), width)
        tiles.append(put_label(t, lab))
    while len(tiles) % cols:
        tiles.append(np.zeros_like(tiles[0]))
    rows = [np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)]
    return np.vstack(rows)
