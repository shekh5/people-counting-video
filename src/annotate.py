"""Manual ground-truth annotation of line crossings.

Plays the video with the counting line drawn on it. You press a key at the
frame where a person's body centre crosses the line.

Keys:
  space   pause / play          d   mark crossing "in"
  .  ,    step 1 frame fwd/back u   mark crossing "out"
  (direction names for your line are shown on screen, from params line.names)
  ]  [    jump 25 frames        z   undo last mark
  + -     faster / slower       q   save and quit

Saves CSV: frame,direction  (same format evaluate.py reads).

Usage:
  python src/annotate.py --video data/x.mp4 --out data/x_gt.csv
"""
import argparse
import csv
import os

import cv2

from common import line_pixels, load_params, open_video, put_label, resize_frame


def main(video, out, params):
    """Arguments: video path, output CSV, params file (line position is read from it)."""
    p = load_params(params)
    cap, fps, n = open_video(video)
    marks = []
    if os.path.exists(out):
        with open(out) as f:
            marks = [(int(r["frame"]), r["direction"]) for r in csv.DictReader(f)]
        print(f"loaded {len(marks)} existing marks from {out}")
    i, playing, delay = 0, False, int(1000 / fps)
    while True:
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ok, frame = cap.read()
        if not ok:
            i, playing = max(n - 1, 0), False
            cap.set(cv2.CAP_PROP_POS_FRAMES, i); ok, frame = cap.read()
            if not ok:
                break
        frame = resize_frame(frame, p["preprocess"]["resize_width"])
        h, w = frame.shape[:2]
        a, b = line_pixels(p["line"], w, h)
        cv2.line(frame, a, b, (0, 255, 255), 2)
        n_in = sum(1 for _, d in marks if d == "in")
        n_out = len(marks) - n_in
        put_label(frame, f"frame {i}/{n-1}  {'PLAY' if playing else 'PAUSE'}  in={n_in} out={n_out}")
        near = [f"{fr}:{d}" for fr, d in marks if abs(fr - i) <= 12]
        if near:
            put_label(frame, "marked here: " + " ".join(near), (8, 36), color=(0, 255, 0))
        nm = p["line"].get("names", {"in": "in", "out": "out"})
        put_label(frame, f"d=in({nm['in']}) u=out({nm['out']}) z=undo space=play ,/. step [/] jump q=save",
                  (8, h - 28), scale=0.45)
        cv2.imshow("annotate", frame)
        k = cv2.waitKey(delay if playing else 0) & 0xFF
        if k == ord("q"):
            break
        elif k == ord(" "):
            playing = not playing
        elif k == ord("."):
            i = min(i + 1, n - 1)
        elif k == ord(","):
            i = max(i - 1, 0)
        elif k == ord("]"):
            i = min(i + 25, n - 1)
        elif k == ord("["):
            i = max(i - 25, 0)
        elif k in (ord("+"), ord("=")):
            delay = max(1, delay // 2)
        elif k == ord("-"):
            delay = min(500, delay * 2)
        elif k == ord("d"):
            marks.append((i, "in")); print("in  @", i)
        elif k == ord("u"):
            marks.append((i, "out")); print("out @", i)
        elif k == ord("z") and marks:
            print("undo", marks.pop())
        elif playing:
            i += 1
    cv2.destroyAllWindows()
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    with open(out, "w", newline="") as f:
        wr = csv.writer(f); wr.writerow(["frame", "direction"]); wr.writerows(sorted(marks))
    print(f"saved {len(marks)} crossings to {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--params", default="params.json")
    a = ap.parse_args()
    main(a.video, a.out, a.params)
