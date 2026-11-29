# pyright: basic, reportAttributeAccessIssue=false, reportIndexIssue=false, reportArgumentType=false, reportOperatorIssue=false, reportCallIssue=false, reportOptionalMemberAccess=false, reportGeneralTypeIssues=false, reportReturnType=false, reportOptionalSubscript=false, reportAssignmentType=false
"""Task 2 error analysis. When does the full-window ridge lose to the deep seq2seq, and when does it win.

Exports per (origin, horizon) errors of ridge_window and the deep models on val and test with
origin and target-hour features, then conditional RMSE tables with paired block-bootstrap
intervals (blocks of 168 origins, 2000 replicates) of the loss difference deep - ridge.
Feature cut points (terciles) come from the training rows only.

Usage: python scripts/task2_error_analysis.py   (reads results/phase1 and results/improve,
writes results/improve/task2_analysis/*.csv and summary.md)
"""

import json
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from dateutil.easter import easter

from dl_final_prj.electricity import ElectricityData
from dl_final_prj.fast import block_bootstrap_means
from dl_final_prj.stats import dm_test

ROOT = Path("results")
OUT = ROOT / "improve" / "task2_analysis"
SEEDS = (0, 1, 2)
H = 5
BLOCK, REPS = 168, 2000
MODELS = {  # name -> (phase, run name, seed-averaged or single)
    "ridge": ("phase1", "ridge_window"),
    "s2s": ("phase1", "seq2seq"),
    "s2s_att": ("phase1", "seq2seq_attention"),
    "direct": ("improve", "b3_direct_heads"),
    "sched": ("improve", "b6_sched_sampling"),
}


def pt_holidays(years) -> set[date]:
    """Portuguese national holidays. Corpus Christi, 5 Oct, 1 Nov and 1 Dec were suspended
    for 2013 to 2015."""
    out = set()
    for y in years:
        e = easter(y)
        out |= {date(y, 1, 1), date(y, 4, 25), date(y, 5, 1), date(y, 6, 10), date(y, 8, 15)}
        out |= {date(y, 12, 8), date(y, 12, 25), e, e - timedelta(days=2)}
        if not 2013 <= y <= 2015:
            out |= {e + timedelta(days=60), date(y, 10, 5), date(y, 11, 1), date(y, 12, 1)}
    return out


def load_preds(phase: str, run: str):
    ps = []
    for s in SEEDS:
        d = ROOT / phase / "runs" / "task2" / run / f"seed{s}"
        if not (d / "metrics.json").exists():
            continue
        out = {}
        for sp in ("val", "test"):
            z = np.load(d / f"pred_{sp}.npz")
            out[sp] = (z["origin"], z["y_true"], z["y_pred"])
        ps.append(out)
    if not ps:
        return None
    return {
        sp: (ps[0][sp][0], ps[0][sp][1], np.mean([p[sp][2] for p in ps], axis=0))
        for sp in ("val", "test")
    }


def terciles(x_train: np.ndarray) -> tuple[float, float]:
    return float(np.quantile(x_train, 1 / 3)), float(np.quantile(x_train, 2 / 3))


def tercile_label(x: np.ndarray, cuts: tuple[float, float]) -> np.ndarray:
    return np.where(x <= cuts[0], "low", np.where(x <= cuts[1], "mid", "high"))


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    d = ElectricityData(Path("data/processed/electricity_hourly.npz"), 168, (1, 2, 3, 4, 5), "cpu")
    y = d.y_raw
    hours = d.hours
    train_rows = np.arange(*d.bounds["train"])
    # origin features from the past only (known at forecast time)
    level = y.copy()
    vol = pd.Series(y).rolling(24).std().to_numpy()
    dev_week = y - np.roll(y, 168)
    dev_day = y - np.roll(y, 24)
    cut = {
        "level": terciles(level[train_rows]),
        "vol": terciles(vol[train_rows[train_rows > 24]]),
        "dev_week": terciles(dev_week[train_rows[train_rows > 168]]),
        "dev_day": terciles(dev_day[train_rows[train_rows > 24]]),
    }
    years = range(int(hours.year.min()), int(hours.year.max()) + 1)
    hol = pt_holidays(years)
    preds = {m: load_preds(*spec) for m, spec in MODELS.items()}
    preds = {m: p for m, p in preds.items() if p is not None}

    long = []
    for sp in ("val", "test"):
        origin, ytrue, _ = preds["ridge"][sp]
        for k in range(H):
            row = origin + k + 1
            tgt = hours[row]
            df = pd.DataFrame(
                {
                    "split": sp,
                    "origin": origin,
                    "h": k + 1,
                    "target_hour": tgt,
                    "y_true": ytrue[:, k],
                    "hod": tgt.hour,
                    "dow": tgt.dayofweek,
                    "weekend": (tgt.dayofweek >= 5).astype(int),
                    "holiday": np.array([t.date() in hol for t in tgt]).astype(int),
                    "month": tgt.month,
                    "season": np.array(
                        [
                            "DJF",
                            "DJF",
                            "MAM",
                            "MAM",
                            "MAM",
                            "JJA",
                            "JJA",
                            "JJA",
                            "SON",
                            "SON",
                            "SON",
                            "DJF",
                        ]
                    )[tgt.month - 1],
                    "level": tercile_label(level[origin], cut["level"]),
                    "level_kw": level[origin],
                    "vol": tercile_label(vol[origin], cut["vol"]),
                    "dev_week": tercile_label(dev_week[origin], cut["dev_week"]),
                    "dev_day": tercile_label(dev_day[origin], cut["dev_day"]),
                }
            )
            for m, p in preds.items():
                df[f"pred_{m}"] = p[sp][2][:, k]
            long.append(df)
    long = pd.concat(long, ignore_index=True)
    long["part_of_day"] = pd.cut(
        long.hod, [-1, 5, 11, 17, 23], labels=["night", "morning", "afternoon", "evening"]
    ).astype(str)
    long["daytype"] = np.where(
        long.holiday == 1, "holiday", np.where(long.weekend == 1, "weekend", "weekday")
    )
    for m in preds:
        long[f"se_{m}"] = (long[f"pred_{m}"] - long.y_true) ** 2
    long.to_csv(OUT / "errors_long.csv.gz", index=False)

    # conditional table, deep = seed-averaged attentive seq2seq, paired with the ridge
    conds = [
        "h",
        "part_of_day",
        "hod",
        "daytype",
        "dow",
        "level",
        "vol",
        "dev_week",
        "dev_day",
        "season",
        "month",
    ]
    rows = []
    rng_seed = 0
    for sp in ("val", "test"):
        s = long[long.split == sp].sort_values(["origin", "h"]).reset_index(drop=True)
        origin_idx = s.origin.to_numpy()
        for c in conds:
            for v in s[c].unique():
                m = (s[c] == v).to_numpy()
                diff = (s["se_s2s_att"] - s["se_ridge"]).to_numpy()
                # per-origin sums so a block of consecutive origins is resampled together
                uo = np.unique(origin_idx)
                pos = np.searchsorted(uo, origin_idx)
                num = np.bincount(pos, weights=diff * m, minlength=len(uo))
                den = np.bincount(pos, weights=m.astype(float), minlength=len(uo))
                cols = np.stack([num, den], 1)
                boot = block_bootstrap_means(cols, BLOCK, REPS, rng_seed)
                ratio = boot[:, 0] / np.maximum(boot[:, 1], 1e-9)
                point = num.sum() / max(den.sum(), 1e-9)
                r = {"split": sp, "cond": c, "value": v, "n": int(m.sum())}
                for mm in preds:
                    r[f"rmse_{mm}"] = float(np.sqrt(s.loc[m, f"se_{mm}"].mean()))
                r["mse_diff_att_minus_ridge"] = float(point)
                r["ci_low"], r["ci_high"] = (
                    float(np.percentile(ratio, 2.5)),
                    float(np.percentile(ratio, 97.5)),
                )
                r["deep_wins"] = bool(r["ci_high"] < 0)
                r["ridge_wins"] = bool(r["ci_low"] > 0)
                rows.append(r)
    tab = pd.DataFrame(rows)
    tab.to_csv(OUT / "conditional_rmse.csv", index=False)

    # daily table, worst days
    long["day"] = long.target_hour.dt.date
    day = (
        long.groupby(["split", "day"])
        .agg(
            n=("y_true", "size"),
            se_ridge=("se_ridge", "mean"),
            se_att=("se_s2s_att", "mean"),
            mean_load=("y_true", "mean"),
            daytype=("daytype", "first"),
        )
        .reset_index()
    )
    day["rmse_ridge"], day["rmse_att"] = np.sqrt(day.se_ridge), np.sqrt(day.se_att)
    day["diff_mse"] = day.se_att - day.se_ridge
    day.to_csv(OUT / "daily.csv", index=False)

    # summary
    lines = ["# Task 2 error analysis summary", ""]
    for sp in ("train", "val", "test"):
        lo, hi = d.bounds[sp]
        seg = y[lo:hi]
        lines.append(
            f"- {sp}: rows {lo}-{hi}, {hours[lo]} to {hours[hi - 1]}, mean {seg.mean():.1f} kW, std {seg.std():.1f}, min {seg.min():.1f}, max {seg.max():.1f}"
        )
    lines.append(f"- tercile cut points from train: {json.dumps(cut)}")
    lines.append("")
    for sp in ("val", "test"):
        s = long[long.split == sp]
        per = s.groupby("origin")[[f"se_{m}" for m in preds]].mean()
        lines.append(f"## {sp} overall pooled RMSE")
        lines.append(", ".join(f"{m} {np.sqrt(per[f'se_{m}'].mean()):.2f}" for m in preds))
        dm = dm_test(per["se_s2s_att"].to_numpy(), per["se_ridge"].to_numpy(), 24)
        lines.append(
            f"DM s2s_att vs ridge (squared loss, lag 24) mean diff {dm['mean_diff']:.1f}, p {dm['p_value']:.3f}"
        )
        lines.append("")
    for sp in ("val", "test"):
        lines.append(
            f"## {sp} conditions where deep (s2s_att, seed average) beats or loses to ridge (95% block bootstrap CI excludes 0)"
        )
        t = tab[(tab.split == sp) & (tab.deep_wins | tab.ridge_wins)]
        for _, r in t.iterrows():
            who = "deep wins" if r.deep_wins else "ridge wins"
            lines.append(
                f"- {r.cond}={r.value} (n={r.n}) {who}, MSE diff {r.mse_diff_att_minus_ridge:.0f} [{r.ci_low:.0f}, {r.ci_high:.0f}], RMSE ridge {r.rmse_ridge:.1f} deep {r.rmse_s2s_att:.1f}"
            )
        lines.append("")
    (OUT / "summary.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
