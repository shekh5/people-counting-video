"""Compare predicted crossing events with manually annotated ground truth.

Ground-truth CSV format (made by annotate.py, or by hand):
  frame,direction
  132,in
  210,out

Metrics:
  * count error per direction: |predicted total - true total|, and as % of true total
  * event matching: a prediction matches a true event if same direction and
    |frame difference| <= tolerance; each event can match once.
    -> TP, FP, FN, precision, recall, F1. (Count error alone can hide mistakes:
       one missed + one false count gives error 0; event matching exposes it.)

Usage:
  python src/evaluate.py --pred outputs/x/task2/pred_events.csv --gt data/x_gt.csv --out outputs/x/eval
"""
import argparse
import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common import save_json


def read_events(path):
    with open(path) as f:
        return [dict(frame=int(r["frame"]), direction=r["direction"].strip()) for r in csv.DictReader(f)]


def match(pred, gt, tol):
    pairs = []
    for pi, p in enumerate(pred):
        for gi, g in enumerate(gt):
            if p["direction"] == g["direction"] and abs(p["frame"] - g["frame"]) <= tol:
                pairs.append((abs(p["frame"] - g["frame"]), pi, gi))
    pairs.sort()
    up, ug, matched = set(), set(), []
    for d, pi, gi in pairs:
        if pi in up or gi in ug:
            continue
        up.add(pi); ug.add(gi); matched.append((pi, gi, d))
    return matched, [i for i in range(len(pred)) if i not in up], [i for i in range(len(gt)) if i not in ug]


def evaluate(pred, gt, tol):
    res = {}
    for direction in ["in", "out", "all"]:
        P = [e for e in pred if direction == "all" or e["direction"] == direction]
        G = [e for e in gt if direction == "all" or e["direction"] == direction]
        m, fp, fn = match(P, G, tol)
        tp = len(m)
        prec = tp / len(P) if P else 0.0
        rec = tp / len(G) if G else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        res[direction] = dict(
            true_count=len(G), predicted_count=len(P),
            count_error=abs(len(P) - len(G)),
            count_error_pct=round(100 * abs(len(P) - len(G)) / len(G), 1) if G else None,
            TP=tp, FP=len(fp), FN=len(fn),
            precision=round(prec, 3), recall=round(rec, 3), f1=round(f1, 3),
            mean_frame_offset=round(sum(d for *_, d in m) / tp, 1) if tp else None,
            missed_gt_frames=[G[i]["frame"] for i in fn],
            false_pred_frames=[P[i]["frame"] for i in fp])
    res["tolerance_frames"] = tol
    return res


def plot_cumulative(pred, gt, n_frames, path):
    fig, ax = plt.subplots(figsize=(8, 4))
    for direction, color in [("in", "tab:blue"), ("out", "tab:orange")]:
        for evs, style, name in [(gt, "-", "ground truth"), (pred, "--", "predicted")]:
            fr = sorted(e["frame"] for e in evs if e["direction"] == direction)
            xs = [0] + [f for f in fr for _ in (0, 1)] + [n_frames]
            ys = [0] + [v for k in range(len(fr)) for v in (k, k + 1)] + [len(fr)]
            ax.plot(xs, ys, style, color=color, label=f"{direction} – {name}")
    ax.set_xlabel("frame"); ax.set_ylabel("cumulative crossings")
    ax.set_title("Cumulative line crossings: predicted vs ground truth")
    ax.legend(); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def table(res):
    lines = ["| direction | true | predicted | count error | error % | TP | FP | FN | precision | recall | F1 |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for d in ["in", "out", "all"]:
        r = res[d]
        lines.append(f"| {d} | {r['true_count']} | {r['predicted_count']} | {r['count_error']} | {r['count_error_pct']} | "
                     f"{r['TP']} | {r['FP']} | {r['FN']} | {r['precision']} | {r['recall']} | {r['f1']} |")
    return "\n".join(lines)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True)
    ap.add_argument("--gt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tol", type=int, default=25)
    ap.add_argument("--frames", type=int, default=None, help="video length, for the plot")
    a = ap.parse_args()
    pred, gt = read_events(a.pred), read_events(a.gt)
    res = evaluate(pred, gt, a.tol)
    os.makedirs(a.out, exist_ok=True)
    save_json(res, os.path.join(a.out, "evaluation.json"))
    with open(os.path.join(a.out, "evaluation_table.md"), "w") as f:
        f.write(table(res) + "\n")
    n = a.frames or max([e["frame"] for e in pred + gt] + [1]) + 25
    plot_cumulative(pred, gt, n, os.path.join(a.out, "cumulative_counts.png"))
    print(table(res))
