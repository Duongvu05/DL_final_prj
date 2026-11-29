# pyright: basic, reportAttributeAccessIssue=false, reportArgumentType=false, reportCallIssue=false, reportIndexIssue=false, reportOptionalSubscript=false
"""Extra metrics for the report (Codex round 5, 2026-11-30).

1. Squared Pearson correlation r2 next to the SSE-based R2 (= NSE) for Tasks 1, 2 and 3, on the
   validation and test splits, per seed and mean over seeds.
2. Task 3 penalty-aware sentinel metrics (plan 5.3 primary convention, metrics.sentinel_report).
   The R2, NSE, MAE and RMSE columns of the older tables score only the valid true positions
   and a missing digit as 0, so extra digits are invisible there.

Usage: python scripts/export_extra_metrics.py   (writes results/improve/extra_metrics_*.csv)
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from loguru import logger

from dl_final_prj.metrics import pearson_r2, regression_report, sentinel_report, sequence_report

ROOT = Path("results")
SEEDS = (0, 1, 2)

T12 = {
    1: [
        ("phase1", m)
        for m in (
            "persistence",
            "seasonal_daily",
            "seasonal_weekly",
            "ridge",
            "ridge_window",
            "bigru",
            "bigru_attention",
        )
    ],
    2: [
        ("phase1", m)
        for m in (
            "persistence",
            "seasonal_daily",
            "seasonal_weekly",
            "ridge",
            "ridge_window",
            "seq2seq",
            "seq2seq_attention",
        )
    ]
    + [("improve", m) for m in ("b3_direct_heads", "b6_sched_sampling")],
}


def n_params(d: Path) -> int | None:
    f = d / "spec.json"
    return json.loads(f.read_text()).get("n_params") if f.exists() else None


def task12() -> pd.DataFrame:
    rows = []
    for task, models in T12.items():
        for phase, m in models:
            for s in SEEDS:
                d = ROOT / phase / "runs" / f"task{task}" / m / f"seed{s}"
                if not (d / "metrics.json").exists():
                    continue
                for sp in ("val", "test"):
                    z = np.load(d / f"pred_{sp}.npz")
                    y, p = z["y_true"], z["y_pred"]
                    rep = regression_report(y, p)
                    rows.append({"task": task, "model": m, "split": sp, "seed": s, "n_params": n_params(d),
                                 "R2": rep["R2"], "NSE": rep["NSE"], "pearson_r2": pearson_r2(y, p),
                                 "RMSE": rep["RMSE"], "MAE": rep["MAE"]})  # fmt: skip
    # derived Task 2 forecasts built from the registered ones
    for sp in ("val", "test"):
        ridge = np.load(ROOT / "phase1/runs/task2/ridge_window/seed0" / f"pred_{sp}.npz")
        att = [
            np.load(ROOT / "phase1/runs/task2/seq2seq_attention" / f"seed{s}" / f"pred_{sp}.npz")
            for s in SEEDS
        ]
        y = att[0]["y_true"]
        avg = np.mean([a["y_pred"] for a in att], axis=0)
        for name, p in (
            ("seq2seq_attention_3seed_average", avg),
            ("blend_0.25_ridge_0.75_attention_average", 0.25 * ridge["y_pred"] + 0.75 * avg),
        ):
            rep = regression_report(y, p)
            rows.append({"task": 2, "model": name, "split": sp, "seed": "avg", "n_params": None,
                         "R2": rep["R2"], "NSE": rep["NSE"], "pearson_r2": pearson_r2(y, p),
                         "RMSE": rep["RMSE"], "MAE": rep["MAE"]})  # fmt: skip
    return pd.DataFrame(rows)


# setting -> list of (label, phase, run, pred stem prefix) ; stem + "_val" / "_test" resolved below
T3 = {
    "A_oracle_crop": [
        ("I0", "phase1", "cnn_attention_gru", "pred"),
        ("I1", "phase1", "cnn_attention_gru", "bidir"),
        ("I2", "improve", "i2_rrc", "pred"),
        ("I3", "improve", "i3_ls", "pred"),
        ("pooled_GRU", "phase1", "cnn_pool_gru", "pred"),
        ("multihead_CNN", "phase1", "multihead_cnn", "pred"),
        ("CRNN_CTC", "phase1", "crnn_ctc", "pred"),
    ],
    "B_whole_image": [
        ("I0", "phase1", "cnn_attention_gru_whole", "pred"),
        ("I1", "phase1", "cnn_attention_gru_whole", "bidir"),
        ("I2", "improve", "i2_rrc_whole", "pred"),
        ("I3", "improve", "i3_ls_whole", "pred"),
        ("I4", "improve", "i4_stn_whole", "pred"),
        ("I5", "improve", "i5_res96_whole", "pred"),
        ("I6", "improve", "i6_combo_whole", "pred"),
        ("B4_ResNet18", "improve", "b4_resnet_whole", "pred"),
        ("B5_CTC_aux", "improve", "b5_ctc_whole", "pred"),
        ("R18-L", "improve", "c1_r18l_whole", "pred"),
        ("VGG-H", "improve", "c2_vgg_h_whole", "pred"),
        ("SS2D", "improve", "c3_ss2d_whole", "pred"),
        ("SS2D_ctrl", "improve", "c3g_gru_ctrl_ss2d_whole", "pred"),
        ("Zigzag", "improve", "c4_zigzag_whole", "pred"),
        ("Zigzag_ctrl", "improve", "c4g_gru_ctrl_zigzag_whole", "pred"),
        ("pooled_GRU", "phase1", "cnn_pool_gru_whole", "pred"),
        ("multihead_CNN", "phase1", "multihead_cnn_whole", "pred"),
        ("CRNN_CTC", "phase1", "crnn_ctc_whole", "pred"),
    ],
}


def load_pred(path: Path):
    rows = json.loads(path.read_text())
    return [r["target"] for r in rows], [r["pred"] for r in rows]


def true_position_pearson(t: list[str], p: list[str]) -> float:
    yt, yp = [], []
    for a, b in zip(t, p, strict=True):
        for j, c in enumerate(a):
            yt.append(int(c))
            yp.append(int(b[j]) if j < len(b) and b[j].isdigit() else 0)
    return pearson_r2(np.array(yt), np.array(yp))


def task3() -> pd.DataFrame:
    rows = []
    for setting, items in T3.items():
        for label, phase, run, kind in items:
            for s in SEEDS:
                d = ROOT / phase / "runs" / "task3" / run / f"seed{s}"
                for sp in ("val", "test"):
                    f = d / (
                        f"pred_{sp}_bidir_rescore.json" if kind == "bidir" else f"pred_{sp}.json"
                    )
                    if not f.exists():
                        continue
                    t, p = load_pred(f)
                    sen = sentinel_report(t, p)
                    seq = sequence_report(t, p)
                    rows.append({"setting": setting, "variant": label, "run": run, "split": sp, "seed": s,
                                 "n_params": n_params(d), "n_images": len(t),
                                 "exact_match": float(np.mean([a == b for a, b in zip(t, p, strict=True)])),
                                 "tp_R2": seq["R2"], "tp_NSE": seq["NSE"], "tp_MAE": seq["MAE"], "tp_RMSE": seq["RMSE"],
                                 "char_accuracy": seq["char_accuracy"], "length_accuracy": seq["length_accuracy"],
                                 "norm_edit_distance": seq["norm_edit_distance"],
                                 "tp_pearson_r2": true_position_pearson(t, p),
                                 "sent_R2": sen["R2"], "sent_NSE": sen["NSE"], "sent_MAE": sen["MAE"],
                                 "sent_RMSE": sen["RMSE"], "sent_pearson_r2": sen["pearson_r2"]})  # fmt: skip
    # five-crop inference on I6 (test only, predictions of the multi-crop run)
    for s in SEEDS:
        f = ROOT / "improve/multicrop" / f"i6_combo_whole_seed{s}_multicrop_pred_test.json"
        ref = ROOT / "improve/runs/task3/i6_combo_whole" / f"seed{s}" / "pred_test.json"
        if f.exists() and ref.exists():
            t, _ = load_pred(ref)
            p = json.loads(f.read_text())
            sen = sentinel_report(t, p)
            seq = sequence_report(t, p)
            rows.append({"setting": "B_whole_image", "variant": "I6+5crop", "run": "i6_combo_whole", "split": "test",
                         "seed": s, "n_params": n_params(ref.parent), "n_images": len(t),
                         "tp_R2": seq["R2"], "tp_NSE": seq["NSE"], "tp_MAE": seq["MAE"], "tp_RMSE": seq["RMSE"],
                         "char_accuracy": seq["char_accuracy"], "length_accuracy": seq["length_accuracy"],
                         "norm_edit_distance": seq["norm_edit_distance"],
                         "exact_match": float(np.mean([a == b for a, b in zip(t, p, strict=True)])),
                         "tp_pearson_r2": true_position_pearson(t, p), "sent_R2": sen["R2"], "sent_NSE": sen["NSE"],
                         "sent_MAE": sen["MAE"], "sent_RMSE": sen["RMSE"], "sent_pearson_r2": sen["pearson_r2"]})  # fmt: skip
    return pd.DataFrame(rows)


def main() -> None:
    out = ROOT / "improve"
    a = task12()
    a.to_csv(out / "extra_metrics_task12_by_seed.csv", index=False)
    ga = a.groupby(["task", "model", "split"], sort=False)[
        ["R2", "NSE", "pearson_r2", "RMSE", "MAE"]
    ].agg(["mean", "std"])
    ga.columns = [f"{c}_{s}" for c, s in ga.columns]
    ga["n_seeds"] = a.groupby(["task", "model", "split"], sort=False).size()
    ga.reset_index().to_csv(out / "extra_metrics_task12.csv", index=False)
    b = task3()
    b.to_csv(out / "extra_metrics_task3_by_seed.csv", index=False)
    cols = [
        "exact_match",
        "char_accuracy",
        "length_accuracy",
        "norm_edit_distance",
        "tp_R2",
        "tp_NSE",
        "tp_MAE",
        "tp_RMSE",
        "tp_pearson_r2",
        "sent_R2",
        "sent_NSE",
        "sent_MAE",
        "sent_RMSE",
        "sent_pearson_r2",
        "n_params",
    ]
    gb = b.groupby(["setting", "variant", "split"], sort=False)[cols].agg(["mean", "std"])
    gb.columns = [f"{c}_{s}" for c, s in gb.columns]
    gb["n_seeds"] = b.groupby(["setting", "variant", "split"], sort=False).size()
    gb.reset_index().to_csv(out / "extra_metrics_task3.csv", index=False)
    logger.info(
        "\n"
        + ga.reset_index()[["task", "model", "split", "R2_mean", "pearson_r2_mean", "n_seeds"]]
        .query("split == 'test'")
        .round(4)
        .to_string(index=False)
    )
    logger.info(
        "\n"
        + gb.reset_index()[
            [
                "setting",
                "variant",
                "split",
                "exact_match_mean",
                "sent_R2_mean",
                "sent_RMSE_mean",
                "sent_pearson_r2_mean",
                "n_seeds",
            ]
        ]
        .query("split == 'test'")
        .round(4)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
