# pyright: basic, reportAttributeAccessIssue=false, reportCallIssue=false, reportArgumentType=false
"""Rewrite the result rows of docs/report/task2.md and task3.md from the per-run metric files.

Usage  python scripts/best_run_report.py RESULTS_DIR
RESULTS_DIR holds improve/extra_metrics_task12_by_seed.csv and improve/extra_metrics_task3_by_seed.csv.
Each neural model is shown by its run with the best validation score (lowest pooled validation
RMSE for Task 2, highest validation exact match for Task 3). The test set never selects a run.
Every changed cell is printed."""

import sys
from pathlib import Path

import pandas as pd

R = Path(sys.argv[1])
D = Path("docs/report")
e = pd.read_csv(R / "improve/extra_metrics_task12_by_seed.csv")
e = e[(e.task == 2) & e.seed.astype(str).str.isdigit()].assign(seed=lambda d: d.seed.astype(int))
x = pd.read_csv(R / "improve/extra_metrics_task3_by_seed.csv")
x = x[x.seed.astype(str).str.isdigit()].assign(seed=lambda d: d.seed.astype(int))


def t2(model, split):
    g = e[e.model == model]
    s = int(g[g.split == "val"].set_index("seed").RMSE.idxmin())
    r = g[(g.seed == s) & (g.split == split)].iloc[0]
    return [f"{r.R2:.4f}", f"{r.NSE:.4f}", f"{r.MAE:.2f}", f"{r.RMSE:.2f}", f"{r.pearson_r2:.4f}"]


def t3(variant, setting):
    g = x[(x.variant == variant) & (x.setting == setting)]
    s = int(g[g.split == "val"].set_index("seed").exact_match.idxmax())
    return g[(g.seed == s) & (g.split == "test")].iloc[0], s


T2 = {
    "Persistence": "persistence",
    "Seasonal daily": "seasonal_daily",
    "Seasonal weekly": "seasonal_weekly",
    "Seasonal ridge regression": "ridge",
    "Window ridge regression": "ridge_window",
    "SR-LSTM": "seq2seq",
}
T3 = {
    "Attentive VGG-GRU": "I0",
    "VGG-GRU with mean pooling": "pooled_GRU",
    "Multi-head CNN": "multihead_CNN",
    "CRNN-CTC": "CRNN_CTC",
    "RSTA-GRU": "B4_ResNet18",
}
SET = {"A": "A_oracle_crop", "B": "B_whole_image"}


def key(cell, table):
    for k in sorted(table, key=len, reverse=True):
        if cell.startswith(k):
            return table[k]
    return None


def rewrite(path, fn):
    lines = path.read_text().split("\n")
    cap, n = "", 0
    for i, ln in enumerate(lines):
        if ln.startswith("TABLE "):
            cap = ln
        if not ln.startswith("| ") or ln.startswith("| ---"):
            continue
        cells = [c.strip() for c in ln.strip().strip("|").split("|")]
        new = fn(cap, cells)
        if new and new != cells:
            for a, b in zip(cells, new):
                if a != b:
                    print(
                        f"{path.name}: {cells[0]} {cells[1] if len(cells) > 1 else ''}: {a} -> {b}"
                    )
                    n += 1
            lines[i] = "| " + " | ".join(new) + " |"
    path.write_text("\n".join(lines))
    return n


def f2(cap, c):
    if "results pooled" not in cap:
        return None
    m = key(c[0], T2)
    if not m:
        return None
    return [c[0], *t2(m, "test" if "test results" in cap else "val")]


def f3(cap, c):
    if "sequence metrics" in cap and c[0] in SET:
        r, _ = t3(key(c[1], T3), SET[c[0]])
        return [
            *c[:3],
            f"{r.exact_match * 100:.2f}",
            f"{r.char_accuracy * 100:.2f}",
            f"{r.length_accuracy * 100:.2f}",
            f"{r.norm_edit_distance:.4f}",
        ]
    if "digit regression" in cap and c[0] in SET:
        r, _ = t3(key(c[1], T3), SET[c[0]])
        return [
            *c[:3],
            f"{r.tp_R2:.4f}",
            f"{r.tp_MAE:.3f}",
            f"{r.tp_RMSE:.3f}",
            f"{r.tp_pearson_r2:.4f}",
        ]
    if "sentinel" in cap and key(c[0], T3):
        r, _ = t3(key(c[0], T3), "B_whole_image")
        return [
            *c[:2],
            f"{r.sent_R2:.4f}",
            f"{r.sent_MAE:.3f}",
            f"{r.sent_RMSE:.3f}",
            f"{r.sent_pearson_r2:.4f}",
        ]
    return None


print("changed", rewrite(D / "task2.md", f2), rewrite(D / "task3.md", f3))
for v in T3.values():
    for st in SET.values():
        g = x[(x.variant == v) & (x.setting == st)]
        if len(g):
            r, s = t3(v, st)
            vv = g[(g.seed == s) & (g.split == "val")].exact_match.iloc[0]
            print(
                st,
                v,
                "seed",
                s,
                "val EM",
                round(vv * 100, 2),
                "test EM",
                round(r.exact_match * 100, 2),
                "sent",
                round(r.sent_R2, 4),
                round(r.sent_RMSE, 3),
            )
