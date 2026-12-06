# pyright: basic, reportAttributeAccessIssue=false, reportArgumentType=false, reportCallIssue=false
"""Collect every finished run into the metric tables used by the report.

Usage  python scripts/export_metrics.py [--results results]

Reads results/runs/task2/<model>/seed<k> and results/runs/task3/<model>/seed<k> and writes
results/metrics/

- task2_by_run.csv      pooled R2, NSE, MAE, RMSE and squared Pearson r2 per run and split
- task2_by_horizon.csv  the same metrics per forecast step t+1 to t+5
- task3_by_run.csv      exact match, character accuracy, length accuracy, normalized edit
                        distance, and R2, NSE, MAE, RMSE, r2 under the valid-position and the
                        sentinel conventions, per run and split (primary decoding)
- task3_decoding.csv    test and validation exact match of every decoding of the GRU decoders
                        (greedy, primary beam and the rescorings of scripts/rescore_task3.py)

All metrics are recomputed from the saved predictions, so the tables never depend on how a
run summarized itself. Missing runs are skipped.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from loguru import logger

from dl_final_prj.metrics import pearson_r2, regression_report, sentinel_report, sequence_report


def setting_of(model: str) -> str:
    """Whole-image (Setting B) runs carry "_whole" in their name, and RSTA-GRU is Setting B only."""
    return "B_whole_image" if "_whole" in model or model == "rsta_gru" else "A_oracle_crop"


def runs(root: Path, task: int):
    """(model, seed, run directory) of every finished run of a task."""
    for d in sorted((root / "runs" / f"task{task}").glob("*/seed*")):
        if (d / "metrics.json").exists():
            yield d.parent.name, int(d.name.removeprefix("seed")), d


def spec_of(d: Path) -> dict:
    f = d / "spec.json"
    return json.loads(f.read_text()) if f.exists() else {}


def train_info(spec: dict) -> dict:
    return {k: spec.get(k) for k in ("n_params", "epochs_run", "best_epoch", "train_seconds")}


def task2(root: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows, hrows = [], []
    for model, seed, d in runs(root, 2):
        info = train_info(spec_of(d))
        met = json.loads((d / "metrics.json").read_text())
        for split in ("val", "test"):
            z = np.load(d / f"pred_{split}.npz")
            y, p = z["y_true"], z["y_pred"]
            rep = regression_report(y, p)
            rows.append(
                {"model": model, "seed": seed, "split": split, "R2": rep["R2"], "NSE": rep["NSE"],
                 "MAE": rep["MAE"], "RMSE": rep["RMSE"], "pearson_r2": pearson_r2(y, p), **info}
            )  # fmt: skip
            for h, r in met[split].items():
                hrows.append({"model": model, "seed": seed, "split": split, "horizon": h, **r})
    return pd.DataFrame(rows), pd.DataFrame(hrows)


def load_pred(path: Path) -> tuple[list[str], list[str]]:
    rows = json.loads(path.read_text())
    return [r["target"] for r in rows], [r["pred"] for r in rows]


def valid_position_pearson(targets: list[str], preds: list[str]) -> float:
    """Squared Pearson r of (true digit, predicted digit) over the true positions. A missing
    predicted digit is coded as 0, as in metrics.sequence_report."""
    yt, yp = [], []
    for t, p in zip(targets, preds, strict=True):
        for j, c in enumerate(t):
            yt.append(int(c))
            yp.append(int(p[j]) if j < len(p) and p[j].isdigit() else 0)
    return pearson_r2(np.array(yt), np.array(yp))


def task3(root: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows, dec = [], []
    for model, seed, d in runs(root, 3):
        info = train_info(spec_of(d))
        base = {"model": model, "setting": setting_of(model), "seed": seed}
        met = json.loads((d / "metrics.json").read_text())
        for split in ("val", "test"):
            t, p = load_pred(d / f"pred_{split}.json")
            seq, sen = sequence_report(t, p), sentinel_report(t, p)
            rows.append(
                {**base, "split": split, "n_images": len(t), "exact_match": seq["exact_match"],
                 "char_accuracy": seq["char_accuracy"], "length_accuracy": seq["length_accuracy"],
                 "norm_edit_distance": seq["norm_edit_distance"],
                 "valid_R2": seq["R2"], "valid_NSE": seq["NSE"], "valid_MAE": seq["MAE"],
                 "valid_RMSE": seq["RMSE"], "valid_pearson_r2": valid_position_pearson(t, p),
                 "sentinel_R2": sen["R2"], "sentinel_NSE": sen["NSE"], "sentinel_MAE": sen["MAE"],
                 "sentinel_RMSE": sen["RMSE"], "sentinel_pearson_r2": sen["pearson_r2"], **info}
            )  # fmt: skip
            dec.append({**base, "split": split, "decoding": "primary", **_em(met, split)})
            if f"{split}_greedy" in met:
                dec.append(
                    {**base, "split": split, "decoding": "greedy", **_em(met, f"{split}_greedy")}
                )
        f = d / "rescoring.json"
        if f.exists():  # secondary decodings of scripts/rescore_task3.py
            rs = json.loads(f.read_text())
            for name, m in rs["methods"].items():
                for split in ("val", "test"):
                    if isinstance(m.get(split), dict):
                        hp = m.get("hyperparameter") or {}
                        lam = hp.get("value") if isinstance(hp, dict) else None
                        dec.append({**base, "split": split, "decoding": name, "lambda": lam,
                                    "exact_match": m[split]["exact_match"]})  # fmt: skip
    return pd.DataFrame(rows), pd.DataFrame(dec)


def _em(met: dict, key: str) -> dict:
    return {"exact_match": met[key]["exact_match"]}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results", default="results")
    a = ap.parse_args()
    root = Path(a.results)
    out = root / "metrics"
    out.mkdir(parents=True, exist_ok=True)
    t2, t2h = task2(root)
    t2.to_csv(out / "task2_by_run.csv", index=False)
    t2h.to_csv(out / "task2_by_horizon.csv", index=False)
    t3, t3d = task3(root)
    t3.to_csv(out / "task3_by_run.csv", index=False)
    t3d.to_csv(out / "task3_decoding.csv", index=False)
    logger.info(f"wrote {len(t2)} Task 2 rows and {len(t3)} Task 3 rows to {out}")


if __name__ == "__main__":
    main()
