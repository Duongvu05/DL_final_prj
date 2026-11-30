# pyright: basic, reportAttributeAccessIssue=false, reportCallIssue=false, reportArgumentType=false
"""Rewrite the result rows of docs/report/task2.md and task3.md from the exported metrics.

Usage  python scripts/best_run_report.py [--results results]

Reads results/metrics/task2_by_run.csv and task3_by_run.csv (scripts/export_metrics.py). Each
neural model is shown by its run with the best validation score, the lowest pooled validation
RMSE for Task 2 and the highest validation exact match for Task 3. The test set never selects
a run. A table row is matched by its model name in the first cell and the table by its caption.
Every changed cell is printed, so a second call that prints nothing means the report is current.
"""

import argparse
from pathlib import Path

import pandas as pd

D = Path("docs/report")
T2 = {  # first table cell -> run name
    "Persistence": "persistence",
    "Seasonal daily": "seasonal_daily",
    "Seasonal weekly": "seasonal_weekly",
    "Seasonal ridge regression": "ridge",
    "Window ridge regression": "ridge_window",
    "SR-LSTM": "seq2seq",
}
T3 = {  # first table cell -> Setting A run name. Setting B adds "_whole".
    "Attentive VGG-GRU": "cnn_attention_gru",
    "VGG-GRU with mean pooling": "cnn_pool_gru",
    "Multi-head CNN": "multihead_cnn",
    "CRNN-CTC": "crnn_ctc",
    "RSTA-GRU": "rsta_gru",
}


def key(cell: str, table: dict[str, str]) -> str | None:
    for k in sorted(table, key=len, reverse=True):
        if cell.startswith(k):
            return table[k]
    return None


def best(df: pd.DataFrame, model: str, split: str, col: str, lowest: bool) -> pd.Series:
    """Row of `split` from the run of `model` with the best validation `col`."""
    g = df[df.model == model]
    v = g[g.split == "val"].set_index("seed")[col]
    seed = int(v.idxmin() if lowest else v.idxmax())
    return g[(g.seed == seed) & (g.split == split)].iloc[0]


def run_name(cell: str, cap: str) -> str | None:
    base = key(cell, T3)
    if base is None:
        return None
    if base == "rsta_gru" or "Setting A" in cap:
        return base
    return base + "_whole"


def task2_row(t2: pd.DataFrame, cap: str, c: list[str]) -> list[str] | None:
    m = key(c[0], T2)
    if "results pooled" not in cap or m is None:
        return None
    r = best(t2, m, "test" if "test results" in cap else "val", "RMSE", lowest=True)
    return [
        c[0],
        f"{r.R2:.4f}",
        f"{r.NSE:.4f}",
        f"{r.MAE:.2f}",
        f"{r.RMSE:.2f}",
        f"{r.pearson_r2:.4f}",
    ]


def task3_row(t3: pd.DataFrame, cap: str, c: list[str]) -> list[str] | None:
    m = run_name(c[0], cap)
    if m is None or "Setting" not in cap:
        return None
    r = best(t3, m, "test", "exact_match", lowest=False)
    if "sequence metrics" in cap:
        vals = [r.exact_match * 100, r.char_accuracy * 100, r.length_accuracy * 100]
        return [*c[:2], *(f"{v:.2f}" for v in vals), f"{r.norm_edit_distance:.4f}"]
    pre = "sentinel" if "sentinel" in cap else "valid" if "digit regression" in cap else None
    if pre is None:
        return None
    return [
        *c[:2],
        f"{r[pre + '_R2']:.4f}",
        f"{r[pre + '_MAE']:.3f}",
        f"{r[pre + '_RMSE']:.3f}",
        f"{r[pre + '_pearson_r2']:.4f}",
    ]


def rewrite(path: Path, fn) -> int:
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
            for a, b in zip(cells, new, strict=True):
                if a != b:
                    print(f"{path.name}: {cells[0]}: {a} -> {b}")
                    n += 1
            lines[i] = "| " + " | ".join(new) + " |"
    path.write_text("\n".join(lines))
    return n


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results", default="results")
    a = ap.parse_args()
    t2 = pd.read_csv(Path(a.results) / "metrics/task2_by_run.csv")
    t3 = pd.read_csv(Path(a.results) / "metrics/task3_by_run.csv")
    n2 = rewrite(D / "task2.md", lambda cap, c: task2_row(t2, cap, c))
    n3 = rewrite(D / "task3.md", lambda cap, c: task3_row(t3, cap, c))
    print(f"changed cells, task2.md {n2}, task3.md {n3}")


if __name__ == "__main__":
    main()
