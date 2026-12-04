"""Compare parameter settings / methods on a video that has ground truth.

Each variant changes ONE thing from params.json, so its effect is isolated.

Tune/test protocol (the brief forbids tuning on test data):
  the video's crossings are split in time at --split-frame (default: half the video).
  * TUNE part (frames before the split): used to choose the best variant.
  * TEST part (frames from the split on): used only to report the result,
    for the baseline and for the chosen variant. Nothing is chosen on it.
  The background model and tracker still run over the whole video, because
  they need the frames in order; only the scoring is split.

Output: sweep.csv, sweep_table.md, sweep_f1.png, selection.json

Usage:
  python src/sweep.py --video data/x.mp4 --gt data/x_gt.csv --out outputs/x/sweep [--gt-masks m.npz]
"""
import argparse
import copy
import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import cv2

from common import load_params, save_json
from evaluate import evaluate
from task1_foreground import run as run_task1
from task2_count import run_counting

VARIANTS = {
    "baseline (settings file)": {},
    "no morphology": {"morphology.open_ksize": 1, "morphology.close_ksize": 1, "morphology.dilate_iter": 0},
    "opening only": {"morphology.close_ksize": 1, "morphology.dilate_iter": 0},
    "shadows kept": {"morphology.shadow_threshold": 100},
    "big closing (11x2 + dilate)": {"morphology.close_ksize": 11, "morphology.close_iter": 2, "morphology.dilate_iter": 1},
    "KNN subtractor": {"background.method": "KNN"},
    "frame differencing": {"background.method": "FRAMEDIFF"},
    "no median bootstrap": {"preprocess.bootstrap_median_frames": 0},
    "min_area 100": {"detection.min_area": 100},
    "min_area 1500": {"detection.min_area": 1500},
    "no hysteresis": {"line.hysteresis_px": 0},
    "tracker max_dist 25": {"tracking.max_dist": 25},
    "+ split merged blobs by area": {"tracking.area_split": True},
    "own Gaussian model (GAUSS)": {"background.method": "GAUSS"},
    "own NumPy morphology": {"morphology.impl": "numpy"},
}


def apply(p, changes):
    q = copy.deepcopy(p)
    for key, v in changes.items():
        a, b = key.split(".")
        q[a][b] = v
    return q


def part(events, lo, hi):
    return [e for e in events if lo <= e["frame"] < hi]


def main(video, gt_csv, out, params, gt_masks, tol, split=None):
    from evaluate import read_events
    os.makedirs(out, exist_ok=True)
    base = load_params(params)
    gt = read_events(gt_csv)
    if split is None:
        split = int(cv2.VideoCapture(video).get(cv2.CAP_PROP_FRAME_COUNT)) // 2
    big = 10 ** 9
    rows = []
    for name, ch in VARIANTS.items():
        p = apply(base, ch)
        events, _, _ = run_counting(video, p, write_video=False)
        r = evaluate(events, gt, tol)["all"]
        rt = evaluate(part(events, 0, split), part(gt, 0, split), tol)["all"]
        rs = evaluate(part(events, split, big), part(gt, split, big), tol)["all"]
        row = dict(variant=name, change=", ".join(f"{k}={v}" for k, v in ch.items()) or "-",
                   true=r["true_count"], predicted=r["predicted_count"], count_error=r["count_error"],
                   TP=r["TP"], FP=r["FP"], FN=r["FN"], precision=r["precision"], recall=r["recall"], f1=r["f1"],
                   tune_f1=rt["f1"], tune_count_error=rt["count_error"],
                   test_f1=rs["f1"], test_count_error=rs["count_error"])
        if gt_masks:
            s = run_task1(video, p, os.path.join(out, "_tmp"), gt_masks, n_grids=0, write_video=False)
            row["pixel_f1_final_mask"] = s["pixel_metrics_by_stage"]["final"]["f1"]
        rows.append(row)
        print(f"{name:32s} pred={row['predicted']:3d} err={row['count_error']:2d} F1={row['f1']}"
              f"   tune F1={row['tune_f1']}  test F1={row['test_f1']}")

    # choose on TUNE only (strictly better than baseline, else keep baseline)
    best = rows[0]
    for r in rows[1:]:
        if r["tune_f1"] > best["tune_f1"]:
            best = r
    sel = dict(split_frame=split,
               tune_true_crossings=len(part(gt, 0, split)), test_true_crossings=len(part(gt, split, big)),
               chosen_on_tune=best["variant"], chosen_tune_f1=best["tune_f1"],
               baseline_test_f1=rows[0]["test_f1"], baseline_test_count_error=rows[0]["test_count_error"],
               chosen_test_f1=best["test_f1"], chosen_test_count_error=best["test_count_error"])
    save_json(sel, os.path.join(out, "selection.json"))
    print("selection (tune -> test):", sel)

    with open(os.path.join(out, "sweep.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    cols = list(rows[0])
    with open(os.path.join(out, "sweep_table.md"), "w") as f:
        f.write("| " + " | ".join(cols) + " |\n|" + "---|" * len(cols) + "\n")
        for r in rows:
            f.write("| " + " | ".join(str(r[c]) for c in cols) + " |\n")
    fig, ax = plt.subplots(figsize=(8, 5))
    names = [r["variant"] for r in rows][::-1]
    ax.barh(names, [r["test_f1"] for r in rows][::-1], color="tab:blue", label="counting F1 (test part)")
    if gt_masks:
        ax.scatter([r["pixel_f1_final_mask"] for r in rows][::-1], names, color="tab:orange", zorder=3, label="Task 1 pixel F1")
    ax.set_xlim(0, 1); ax.set_xlabel("score"); ax.legend(loc="lower right")
    ax.set_title("Effect of each setting (one change at a time)")
    fig.tight_layout(); fig.savefig(os.path.join(out, "sweep_f1.png"), dpi=130); plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--gt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--params", default="params.json")
    ap.add_argument("--gt-masks", default=None)
    ap.add_argument("--tol", type=int, default=25)
    ap.add_argument("--split-frame", type=int, default=None,
                    help="crossings before this frame = tuning part, from it on = test part (default: half)")
    a = ap.parse_args()
    main(a.video, a.gt, a.out, a.params, a.gt_masks, a.tol, a.split_frame)
