# pyright: basic, reportAttributeAccessIssue=false, reportArgumentType=false, reportCallIssue=false, reportIndexIssue=false, reportOptionalSubscript=false
"""Task 3 Phase B export (Setting B whole image). Every row has the parameter count and the
number of seeds. Paired image bootstrap (10,000 replicates) on the seeds two variants share.

Variants. I0 and I6 are the registered reference and the I2-I5 combination. B4 ResNet-18, B5 CTC
auxiliary loss, multi-crop inference, and the round 4 parameter-matched controls and Mamba models
(configs/improve_task3_phaseB2.yaml, seed 0 only). Pairs are listed in PAIRS.

Usage: python scripts/export_phaseB.py   (writes results/improve/phaseB_*.csv)
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from loguru import logger

from dl_final_prj.metrics import per_sample_losses, sequence_report
from dl_final_prj.stats import bootstrap_image_diff, holm

METRICS = ["exact_match", "char_accuracy", "length_accuracy", "norm_edit_distance", "CER",
           "R2", "NSE", "MAE", "RMSE"]  # fmt: skip
# id -> (phase, run name, prediction stem or ("multicrop", tag), description)
VARIANTS = {
    "I0": ("phase1", "cnn_attention_gru_whole", "pred_test", "Phase 1 reference, VGG-BN, 64x64"),
    "I6": (
        "improve",
        "i6_combo_whole",
        "pred_test",
        "I2+I3+I4+I5, VGG-BN, 96/80 input (reference)",
    ),
    "I6+5crop": ("multicrop", "i6_combo_whole", "multicrop", "I6 with five-crop inference"),
    "B4": ("improve", "b4_resnet_whole", "pred_test", "ResNet-18 encoder on the I6 recipe"),
    "B5": ("improve", "b5_ctc_whole", "pred_test", "I6 plus auxiliary CTC loss 0.3"),
    "R18-L": ("improve", "c1_r18l_whole", "pred_test", "ResNet-18 narrowed to the I6 budget"),
    "VGG-H": ("improve", "c2_vgg_h_whole", "pred_test", "VGG-BN widened to the B4 budget"),
    "SS2D": ("improve", "c3_ss2d_whole", "pred_test", "two-layer SS2D Mamba mixer (4 scans)"),
    "SS2D-ctrl": ("improve", "c3g_gru_ctrl_ss2d_whole", "pred_test", "BiGRU mixer, SS2D budget"),
    "Zigzag": ("improve", "c4_zigzag_whole", "pred_test", "two-layer zigzag Mamba mixer"),
    "Zigzag-ctrl": (
        "improve",
        "c4g_gru_ctrl_zigzag_whole",
        "pred_test",
        "BiGRU mixer, zigzag budget",
    ),
}
# (variant, control, why, primary). Same total parameters unless noted.
PAIRS = [
    ("B4", "I6", "ResNet-18 vs I6 (twice the parameters)", True),
    ("R18-L", "I6", "ResNet-18 at the I6 budget vs I6", True),
    ("B4", "VGG-H", "ResNet-18 vs VGG-BN at the 12.9M budget", True),
    ("VGG-H", "I6", "VGG-BN widened to 12.9M vs I6", False),
    ("B5", "I6", "auxiliary CTC loss", True),
    ("I6+5crop", "I6", "five-crop inference", True),
    ("SS2D", "SS2D-ctrl", "SS2D Mamba vs BiGRU mixer, same parameters", True),
    ("Zigzag", "Zigzag-ctrl", "zigzag Mamba vs BiGRU mixer, same parameters", True),
    ("SS2D", "I6", "SS2D Mamba vs I6 (different parameters)", False),
    ("Zigzag", "I6", "zigzag Mamba vs I6 (different parameters)", False),
]


def rd(root: Path, phase: str, name: str, seed: int) -> Path:
    return root / phase / "runs" / "task3" / name / f"seed{seed}"


def load(root: Path, vid: str, seed: int, ref_targets: list[str] | None):
    phase, name, stem, _ = VARIANTS[vid]
    if phase == "multicrop":
        f = root / "improve" / "multicrop" / f"{name}_seed{seed}_multicrop_pred_test.json"
        if not f.exists() or ref_targets is None:
            return None
        return ref_targets, json.loads(f.read_text())
    f = rd(root, phase, name, seed) / f"{stem}.json"
    if not f.exists():
        return None
    rows = json.loads(f.read_text())
    return [r["target"] for r in rows], [r["pred"] for r in rows]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results", default="results")
    ap.add_argument("--reps", type=int, default=10_000)
    a = ap.parse_args()
    root = Path(a.results)
    out = root / "improve"
    ref = load(root, "I6", 0, None)
    ref_targets = ref[0] if ref else None
    rows, preds = [], {}
    for vid, (phase, name, _stem, desc) in VARIANTS.items():
        for s in (0, 1, 2):
            got = load(root, vid, s, ref_targets)
            if got is None:
                continue
            t, p = got
            preds[(vid, s)] = (t, p)
            rep = sequence_report(t, p)
            if phase == "multicrop":
                spec = json.loads((rd(root, "improve", name, s) / "spec.json").read_text())
            else:
                spec = json.loads((rd(root, phase, name, s) / "spec.json").read_text())
            rows.append({"variant": vid, "description": desc, "run": name, "seed": s,
                         "n_params": spec["n_params"], "train_seconds": spec.get("train_seconds"),
                         **{k: rep[k] for k in METRICS}})  # fmt: skip
    by_seed = pd.DataFrame(rows)
    by_seed.to_csv(out / "phaseB_by_seed.csv", index=False)
    g = by_seed.groupby(["variant", "description", "n_params"], sort=False)
    summ = g[METRICS].agg(["mean", "std"])
    summ.columns = [f"{c}_{s}" for c, s in summ.columns]
    summ["n_seeds"] = g.size()
    summ["seeds"] = g["seed"].agg(lambda x: ",".join(str(int(v)) for v in sorted(x)))
    summ["train_seconds_mean"] = g["train_seconds"].mean()
    summ = summ.reset_index()
    summ.to_csv(out / "phaseB_summary.csv", index=False)

    tests = []
    for v, c, why, primary in PAIRS:
        seeds = [s for s in (0, 1, 2) if (v, s) in preds and (c, s) in preds]
        if not seeds:
            continue
        cur = [per_sample_losses(*preds[(v, s)]) for s in seeds]
        con = [per_sample_losses(*preds[(c, s)]) for s in seeds]
        assert all(preds[(v, s)][0] == preds[(c, s)][0] for s in seeds), "test order differs"
        avg = lambda ls: {k: np.mean([x[k] for x in ls], 0) for k in ls[0]}  # noqa: E731
        boot = bootstrap_image_diff(avg(cur), avg(con), reps=a.reps, seed=11)
        pv = summ[summ.variant == v].iloc[0].n_params
        pc = summ[summ.variant == c].iloc[0].n_params
        for metric, r in boot.items():
            tests.append({"variant": v, "control": c, "why": why, "metric": metric,
                          "seeds": ",".join(map(str, seeds)), "n_params_variant": int(pv),
                          "n_params_control": int(pc), "param_ratio": pv / pc,
                          "primary": primary, **r})  # fmt: skip
    t = pd.DataFrame(tests)
    if len(t):
        t["p_holm"] = np.nan
        m = (t.metric == "exact_match") & t.primary
        if m.any():
            t.loc[m, "p_holm"] = holm(t.loc[m, "p_value"].tolist())
        t.to_csv(out / "phaseB_tests.csv", index=False)
    show = summ[["variant", "n_params", "n_seeds", "seeds", "exact_match_mean", "exact_match_std"]]
    logger.info("\n" + show.to_string(index=False))
    if len(t):
        logger.info(
            "\n"
            + t[t.metric == "exact_match"][
                [
                    "variant",
                    "control",
                    "seeds",
                    "param_ratio",
                    "diff",
                    "ci_low",
                    "ci_high",
                    "p_value",
                    "p_holm",
                ]
            ].to_string(index=False)
        )


if __name__ == "__main__":
    main()
