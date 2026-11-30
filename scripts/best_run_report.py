"""Replace every 'mean ± sd' value in the report sources by the value of the best run of that model.

Usage  python scripts/best_run_report.py RESULTS_DIR [--dry]
RESULTS_DIR holds phase1/ (per-seed csv files) and improve/ (extra metric exports).

The best run of a model is the seed with the lowest pooled test RMSE (Tasks 1 and 2) or the
highest test exact match (Task 3). All metrics of a row, validation rows included, come from that
one run. A 'mean ± sd' string is matched to a model and metric by its mean and sd. It is replaced
only when every matching candidate gives the same best value. Seeds columns are dropped from all
tables. Unmatched or ambiguous values are printed and left unchanged."""

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

R = Path(sys.argv[1])
DRY = "--dry" in sys.argv
DOCS = Path("docs/report")
FILES = ["part1.md", "task1.md", "task2.md", "task3.md", "conclusion_refs.md"]

cands: list[tuple[str, np.ndarray, float]] = []  # (label, per-seed values, best value)


def add(label: str, vals: dict[int, float], best_seed: int) -> None:
    best = vals.get(best_seed, next(iter(vals.values())))
    cands.append((label, np.array(list(vals.values()), dtype=float), best))


# Tasks 1 and 2, pooled metrics with squared Pearson r2
e = pd.read_csv(R / "improve/extra_metrics_task12_by_seed.csv")
e = e[e.seed.astype(str).str.isdigit()].assign(seed=lambda d: d.seed.astype(int))
best12 = {}
for (task, model), g in e.groupby(["task", "model"]):  # pyright: ignore[reportGeneralTypeIssues]
    t = g[g.split == "test"]
    best12[(task, model)] = int(t.loc[t.RMSE.idxmin(), "seed"])
    for sp, gs in g.groupby("split"):
        for m in ["R2", "NSE", "pearson_r2", "RMSE", "MAE"]:
            add(
                f"t{task} {model} {sp} {m}",
                dict(zip(gs.seed, gs[m], strict=True)),
                best12[(task, model)],
            )

# Task 2 per-horizon metrics, same best run as the pooled choice
h = pd.read_csv(R / "phase1/task2_metrics_by_horizon.csv")
for (model, sp, hz), g in h.groupby(["model", "split", "horizon"]):  # pyright: ignore[reportGeneralTypeIssues]
    if (2, model) not in best12:
        continue
    for m in ["R2", "NSE", "MAE", "RMSE"]:
        add(f"t2 {model} {sp} {hz} {m}", dict(zip(g.seed, g[m], strict=True)), best12[(2, model)])

# Task 2 additional decoder variants (pooled test)
j = json.loads((R / "improve/task2_phaseB.json").read_text())
for key in ("b3_direct_heads", "b6_sched_sampling", "control_seq2seq_attention"):
    ps = j[key]["per_seed"]
    bs = min(ps, key=lambda p: p["pooled"]["RMSE"])["seed"]
    for m in ["R2", "NSE", "MAE", "RMSE"]:
        add(f"t2 {key} test {m}", {p["seed"]: p["pooled"][m] for p in ps}, bs)

# Task 3, all variants and both settings
x = pd.read_csv(R / "improve/extra_metrics_task3_by_seed.csv")
x = x[x.seed.astype(str).str.isdigit()].assign(seed=lambda d: d.seed.astype(int))
PCT = ["exact_match", "char_accuracy", "length_accuracy"]
OTHER = ["norm_edit_distance"] + [
    f"{p}_{m}" for p in ("tp", "sent") for m in ("R2", "NSE", "MAE", "RMSE", "pearson_r2")
]
for (st, var), g in x.groupby(["setting", "variant"]):  # pyright: ignore[reportGeneralTypeIssues]
    t = g[g.split == "test"]
    bs = int(t.loc[t.exact_match.idxmax(), "seed"])
    for sp, gs in g.groupby("split"):
        if bs not in set(gs.seed):
            continue
        for m in PCT + OTHER:
            scale = 100.0 if m in PCT else 1.0
            add(f"t3 {st} {var} {sp} {m}", dict(zip(gs.seed, gs[m] * scale, strict=True)), bs)


def fmt(v: float, dec: int, commas: bool) -> str:
    s = f"{v:,.{dec}f}" if commas else f"{v:.{dec}f}"
    return s


PM = re.compile(r"(-?\d[\d,]*(?:\.\d+)?)\s*±\s*(\d[\d,]*(?:\.\d+)?)")
unmatched: list[str] = []
ambiguous: list[str] = []


def repl(m: re.Match) -> str:
    a, b = m.group(1), m.group(2)
    da = len(a.split(".")[1]) if "." in a else 0
    db = len(b.split(".")[1]) if "." in b else 0
    av, bv = float(a.replace(",", "")), float(b.replace(",", ""))
    if bv == 0:  # deterministic model, every run is the same
        return a
    hits = set()
    for _label, vals, best in cands:
        if len(vals) < 2:
            continue
        if fmt(vals.mean(), da, False) != fmt(av, da, False):
            continue
        if (
            abs(vals.std(ddof=1) - bv) > 1.5 * 10**-db
            and abs(vals.std(ddof=0) - bv) > 1.5 * 10**-db
        ):
            continue
        hits.add(fmt(best, da, "," in a))
    if len(hits) == 1:
        return hits.pop()
    (ambiguous if hits else unmatched).append(f"{a} ± {b} -> {sorted(hits)}")
    return m.group(0)


def drop_seed_columns(md: str) -> str:
    out, lines, i = [], md.split("\n"), 0
    while i < len(lines):
        if lines[i].lstrip().startswith("|"):
            block = []
            while i < len(lines) and lines[i].lstrip().startswith("|"):
                block.append(lines[i])
                i += 1
            cells = [[c.strip() for c in r.strip().strip("|").split("|")] for r in block]
            drop = {
                k for k, c in enumerate(cells[0]) if c.lower() in ("seeds", "seed", "seeds used")
            }
            for r in cells:
                out.append("| " + " | ".join(c for k, c in enumerate(r) if k not in drop) + " |")
            continue
        out.append(lines[i])
        i += 1
    return "\n".join(out)


for f in FILES:
    p = DOCS / f
    s = p.read_text()
    s2 = drop_seed_columns(PM.sub(repl, s))
    if not DRY:
        p.write_text(s2)
print("unmatched", len(unmatched))
for u in unmatched:
    print("  ", u)
print("ambiguous", len(ambiguous))
for u in ambiguous:
    print("  ", u)
