"""Task 2 Phase B evaluation (Codex ideas 2, 3 and 6, 2026-11-29).

Idea 2 needs no training. The three seed predictions of the attentive seq2seq are averaged in kW
and blended with the full-window ridge. The ridge weight comes from {0, .25, .5, .75, 1} by pooled
validation RMSE, ties to the larger ridge weight. Ideas 3 and 6 are trained variants. Each is
compared with the registered attentive seq2seq on pooled, horizon 1 and horizon 5 test RMSE and
the pre-registered keep rules.

Usage: python scripts/task2_phaseB.py   (reads results/phase1 and results/improve, writes
results/improve/task2_phaseB.json)
"""

import json
from pathlib import Path

import numpy as np

from dl_final_prj.metrics import horizon_report
from dl_final_prj.stats import bootstrap_forecast_diff

ROOT = Path("results")
SEEDS = (0, 1, 2)
WEIGHTS = (0.0, 0.25, 0.5, 0.75, 1.0)
BLOCK = 168
REPS = 10_000


def load(phase: str, model: str, seed: int, split: str):
    z = np.load(ROOT / phase / "runs" / "task2" / model / f"seed{seed}" / f"pred_{split}.npz")
    return z["y_true"], z["y_pred"]


def seeds_with(phase: str, model: str) -> list[int]:
    return [
        s
        for s in SEEDS
        if (ROOT / phase / "runs" / "task2" / model / f"seed{s}" / "metrics.json").exists()
    ]


def rmse(y, p) -> float:
    return float(np.sqrt(np.mean((p - y) ** 2)))


def summarize(phase: str, model: str) -> dict | None:
    seeds = seeds_with(phase, model)
    if not seeds:
        return None
    rows = []
    for s in seeds:
        y, p = load(phase, model, s, "test")
        rep = horizon_report(y, p)
        rows.append({"seed": s, "pooled": rep["pooled"], **{h: rep[h] for h in ("h1", "h5")}})
    f = lambda key, m: [r[key][m] for r in rows]  # noqa: E731
    return {
        "seeds": seeds,
        "pooled_rmse_mean": float(np.mean(f("pooled", "RMSE"))),
        "pooled_rmse_std": float(np.std(f("pooled", "RMSE"), ddof=1)) if len(rows) > 1 else 0.0,
        "pooled_mae_mean": float(np.mean(f("pooled", "MAE"))),
        "pooled_r2_mean": float(np.mean(f("pooled", "R2"))),
        "h1_rmse_mean": float(np.mean(f("h1", "RMSE"))),
        "h5_rmse_mean": float(np.mean(f("h5", "RMSE"))),
        "per_seed": rows,
    }


def main() -> None:
    out: dict = {}
    ridge_val = load("phase1", "ridge_window", 0, "val")
    ridge_test = load("phase1", "ridge_window", 0, "test")
    att = {
        sp: [load("phase1", "seq2seq_attention", s, sp) for s in SEEDS] for sp in ("val", "test")
    }
    avg = {sp: np.mean([p for _, p in att[sp]], axis=0) for sp in ("val", "test")}
    y_val, y_test = att["val"][0][0], att["test"][0][0]

    # idea 2, seed ensemble with ridge protection
    val_rmse = {w: rmse(y_val, w * ridge_val[1] + (1 - w) * avg["val"]) for w in WEIGHTS}
    best = sorted(WEIGHTS, key=lambda w: (round(val_rmse[w], 9), -w))[0]
    blend = best * ridge_test[1] + (1 - best) * avg["test"]
    out["idea2_ensemble_blend"] = {
        "val_rmse_by_ridge_weight": val_rmse,
        "ridge_weight": best,
        "test_rmse": {
            "ridge_window": rmse(y_test, ridge_test[1]),
            "seed_average_only": rmse(y_test, avg["test"]),
            "blend": rmse(y_test, blend),
        },
        "blend_vs_ridge_bootstrap": bootstrap_forecast_diff(
            y_test, blend, ridge_test[1], BLOCK, REPS
        ),
        "keep": bool(best < 1.0 and rmse(y_test, blend) <= rmse(y_test, ridge_test[1]) - 1.0),
    }

    # ideas 3 and 6, trained variants versus the registered attentive seq2seq
    ctrl = summarize("phase1", "seq2seq_attention")
    assert ctrl is not None
    out["control_seq2seq_attention"] = ctrl
    for name in ("b3_direct_heads", "b6_sched_sampling"):
        s = summarize("improve", name)
        out[name] = s
        if s is None or len(s["seeds"]) < len(SEEDS):
            continue
        d_pool = ctrl["pooled_rmse_mean"] - s["pooled_rmse_mean"]
        d_h5 = ctrl["h5_rmse_mean"] - s["h5_rmse_mean"]
        d_h1 = s["h1_rmse_mean"] - ctrl["h1_rmse_mean"]
        s["keep_rule"] = {
            "pooled_gain_kw": d_pool,
            "h5_gain_kw": d_h5,
            "h1_worsening_kw": d_h1,
            "keep": bool(d_pool >= 1.0 and d_h5 >= 2.0 and d_h1 <= 0.5),
            "beats_ridge_window": bool(s["pooled_rmse_mean"] <= rmse(y_test, ridge_test[1])),
        }
        avg_new = np.mean([load("improve", name, sd, "test")[1] for sd in SEEDS], axis=0)
        s["seed_average_vs_control_average_bootstrap"] = bootstrap_forecast_diff(
            y_test, avg_new, avg["test"], BLOCK, REPS
        )
    dst = ROOT / "improve" / "task2_phaseB.json"
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(out, indent=1, default=float))
    print(
        json.dumps(
            {k: v for k, v in out.items() if k != "control_seq2seq_attention"},
            indent=1,
            default=float,
        )[:3000]
    )


if __name__ == "__main__":
    main()
