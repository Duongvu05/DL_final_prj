# pyright: basic, reportAttributeAccessIssue=false, reportArgumentType=false, reportCallIssue=false, reportIndexIssue=false, reportOptionalSubscript=false, reportOperatorIssue=false
"""Report figures drawn from the exported CSV files (docs/figures/*.png and .svg).

timeline, Task 2 condition plot and worst days, Task 3 forest plot, validation versus test, and
the decoding comparison. The architecture figures are drawn in draw.io (docs/figures/*.drawio).

Usage: python scripts/make_report_figures.py --results <dir with improve/ phase1/ manifests/>
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

INK, GRID = "#1b1b1b", "#e3e3df"
C = {
    "blue": "#2a6fdb",
    "orange": "#e8702a",
    "green": "#2a9d5c",
    "grey": "#8a8a85",
    "red": "#c9372c",
    "purple": "#7a4fd0",
}
plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#555", "axes.grid": True, "grid.color": GRID, "axes.axisbelow": True,
                     "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150, "svg.fonttype": "none"})  # fmt: skip


NAMES = {  # clear model names used in every figure and table of the report
    "I0": "Attentive VGG-GRU",
    "I1": "VGG-GRU + bidirectional rescoring",
    "I2": "VGG-GRU + random resized crop",
    "I3": "VGG-GRU + label smoothing",
    "I4": "VGG-GRU + spatial transformer",
    "I5": "VGG-GRU + 96-px input",
    "I6": "Improved VGG-GRU",
    "B4": "ResNet-18 GRU",
    "B4_ResNet18": "ResNet-18 GRU",
    "B5": "Improved VGG-GRU + CTC loss",
    "B5_CTC_aux": "Improved VGG-GRU + CTC loss",
    "R18-L": "ResNet-18 GRU (narrow)",
    "VGG-H": "Improved VGG-GRU (wide)",
    "SS2D": "VGG + SS2D Mamba mixer",
    "SS2D-ctrl": "VGG + BiGRU mixer (SS2D control)",
    "SS2D_ctrl": "VGG + BiGRU mixer (SS2D control)",
    "Zigzag": "VGG + zigzag Mamba mixer",
    "Zigzag-ctrl": "VGG + BiGRU mixer (zigzag control)",
    "Zigzag_ctrl": "VGG + BiGRU mixer (zigzag control)",
    "I6+5crop": "Improved VGG-GRU + five crops",
    "CRNN_CTC": "CRNN-CTC",
    "multihead_CNN": "Multi-head CNN",
    "pooled_GRU": "VGG-GRU, mean pooling",
}


def nm(x: str) -> str:
    return NAMES.get(x, x)


def save(fig, out: Path, name: str) -> None:
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{name}.png", bbox_inches="tight", dpi=200)
    fig.savefig(out / f"{name}.svg", bbox_inches="tight")
    plt.close(fig)


def timeline(R: Path, out: Path) -> None:
    sp = json.loads((R / "manifests/split_manifest.json").read_text())["task2"]["splits"]
    fig, ax = plt.subplots(figsize=(7.2, 2.0))
    cols = {"train": C["blue"], "val": C["orange"], "test": C["green"]}
    names = {"train": "train", "val": "validation", "test": "test"}
    for name in ("train", "val", "test"):
        lo, hi = sp[name]["rows"]
        ax.barh(0, hi - lo, left=lo, color=cols[name], height=0.5, edgecolor="white")
        n = sp[name]["n_windows"]
        if name == "train":
            ax.text(
                (lo + hi) / 2,
                0,
                f"train\n{n:,} windows",
                ha="center",
                va="center",
                color="white",
                fontsize=8,
                fontweight="bold",
            )
        else:
            ax.text(
                (lo + hi) / 2,
                0.42,
                f"{names[name]}\n{n:,} windows",
                ha="center",
                va="bottom",
                color=cols[name],
                fontsize=8,
                fontweight="bold",
            )
        ax.text(
            lo, -0.38, sp[name]["first_hour"][:10], ha="center", va="top", fontsize=7.5, color=INK
        )
    ax.text(
        sp["test"]["rows"][1], -0.38, "2015-01-01", ha="center", va="top", fontsize=7.5, color=INK
    )
    ax.set_yticks([])
    ax.set_xlim(-900, sp["test"]["rows"][1] + 900)
    ax.set_ylim(-1.1, 1.3)
    ax.set_xlabel(
        "hourly row index of the series (35,064 hours of MT_235, 2011 to 2014)", labelpad=14
    )
    ax.grid(False)
    ax.spines["left"].set_visible(False)
    save(fig, out, "fig_timeline")


def task2_cond(R: Path, out: Path) -> None:
    t = pd.read_csv(R / "improve/task2_analysis/conditional_rmse.csv")
    keep = {
        "h": "horizon",
        "part_of_day": "part of day",
        "daytype": "day type",
        "level": "load level",
        "vol": "volatility",
        "dev_week": "dev. from last week",
        "season": "season",
    }
    t = t[t.cond.isin(keep)].copy()
    t["value"] = t.value.astype(str)
    t["label"] = [f"{keep[c]} = {v}" for c, v in zip(t.cond, t.value, strict=True)]
    t["order"] = t.cond.map({k: i for i, k in enumerate(keep)})
    labels = t.drop_duplicates("label").sort_values(["order", "value"]).label.tolist()
    ypos = {lab: len(labels) - 1 - i for i, lab in enumerate(labels)}
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 6.6), sharey=True)
    for ax, sp in zip(axes, ("val", "test"), strict=True):
        d = t[t.split == sp].copy()
        y = d.label.map(ypos).to_numpy()
        col = np.where(d.deep_wins, C["green"], np.where(d.ridge_wins, C["red"], C["grey"]))
        ax.hlines(y, d.ci_low, d.ci_high, color=col, lw=1.6)
        ax.scatter(d.mse_diff_att_minus_ridge, y, color=col, s=16, zorder=3)
        ax.axvline(0, color=INK, lw=0.8)
        ax.set_title("validation" if sp == "val" else "test", fontsize=10)
        ax.set_xlabel(
            "MSE difference (kW²), neural model minus window ridge\nnegative means the neural model is better"
        )
        ax.set_xlim(-9000, 6000)
    axes[0].set_yticks(list(ypos.values()))
    axes[0].set_yticklabels(list(ypos.keys()), fontsize=9)
    fig.suptitle(
        "Where the neural model beats the window ridge (green) or loses (red), 95% block bootstrap",
        fontsize=10,
    )
    save(fig, out, "fig_task2_cond")


def task2_days(R: Path, out: Path) -> None:
    d = pd.read_csv(R / "improve/task2_analysis/daily.csv")
    d = d[d.split == "test"].copy()
    d["gap"] = d.se_att - d.se_ridge
    top = d.reindex(d.gap.abs().sort_values(ascending=False).index).head(10).sort_values("day")
    fig, ax = plt.subplots(figsize=(7.4, 3.4))
    x = np.arange(len(top))
    ax.bar(x - 0.2, top.rmse_ridge, 0.4, color=C["orange"], label="window ridge regression")
    ax.bar(x + 0.2, top.rmse_att, 0.4, color=C["blue"], label="LSTM encoder-decoder with attention")
    ax.set_xticks(x)
    ax.set_xticklabels(
        [f"{a[5:]}\n{b}" for a, b in zip(top.day, top.daytype, strict=True)], fontsize=7.5
    )
    ax.set_ylabel("daily RMSE (kW)")
    ax.legend(frameon=False)
    ax.set_title("Ten test days with the largest MSE gap (month-day and day type)", fontsize=9.5)
    save(fig, out, "fig_task2_days")


def forest(R: Path, out: Path) -> None:
    t = pd.read_csv(R / "improve/phaseB_tests.csv")
    t = t[t.metric == "exact_match"].copy()
    t["label"] = (
        t.variant.map(nm)
        + "\nvs "
        + t.control.map(nm)
        + "\n(seeds "
        + t.seeds.astype(str).str.replace(",", "+")
        + ", params x"
        + t.param_ratio.round(2).astype(str)
        + ")"
    )
    t = t.iloc[::-1].reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    y = np.arange(len(t))
    multi = t.seeds.astype(str).str.len() > 1
    col = np.where(multi, C["blue"], C["orange"])
    ax.hlines(y, t.ci_low * 100, t.ci_high * 100, color=col, lw=2)
    ax.scatter(t["diff"] * 100, y, color=col, s=24, zorder=3)
    ax.axvline(0, color=INK, lw=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels(t.label, fontsize=7.2)
    ax.set_xlabel("difference in exact match (percentage points), 95% paired image bootstrap")
    ax.scatter([], [], color=C["blue"], label="three seeds averaged")
    ax.scatter([], [], color=C["orange"], label="one seed (seed 0)")
    ax.legend(frameon=False, loc="lower right", fontsize=8)
    save(fig, out, "fig_task3_forest")


def valtest(R: Path, out: Path) -> None:
    e = pd.read_csv(R / "improve/extra_metrics_task3.csv")
    b = e[e.setting == "B_whole_image"]
    v = b[b.split == "val"].set_index("variant").exact_match_mean * 100
    t = b[b.split == "test"].set_index("variant").exact_match_mean * 100
    names = [n for n in t.index if n in v.index]
    top = [n for n in names if v[n] >= 93.3]
    low = [n for n in names if n not in top]
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.4), gridspec_kw={"width_ratios": [1, 1.15]})
    ax = axes[0]
    ax.scatter([v[n] for n in low], [t[n] for n in low], color=C["blue"], s=26)
    offs_low = {  # only a few labels, the baselines sit in one cluster near 72 percent
        "multihead_CNN": (6, 3),
        "I5": (6, 3),
        "I2": (-55, 9),
        "I4": (6, 13),
        "I1": (6, -9),
    }
    for n in low:
        if n in offs_low:
            ax.annotate(
                nm(n), (v[n], t[n]), textcoords="offset points", xytext=offs_low[n], fontsize=7
            )
    ax.annotate(
        "baselines and label smoothing\n(about 72%)",
        (92.6, 72.0),
        textcoords="offset points",
        xytext=(-95, -32),
        fontsize=7,
        arrowprops={"arrowstyle": "-", "color": INK, "lw": 0.6},
    )
    ax.scatter([v[n] for n in top], [t[n] for n in top], color=C["orange"], s=26)
    ax.set_title("all Setting B variants", fontsize=9.5)
    ax.set_xlabel("validation exact match (%)")
    ax.set_ylabel("test exact match (%)")
    ax = axes[1]
    ax.scatter([v[n] for n in top], [t[n] for n in top], color=C["orange"], s=30)
    offs = {
        "B4_ResNet18": (-60, 6),
        "R18-L": (5, -10),
        "B5_CTC_aux": (5, 3),
        "VGG-H": (5, -4),
        "SS2D_ctrl": (-62, 3),
        "Zigzag": (5, -8),
        "Zigzag_ctrl": (-62, -10),
        "I6": (5, -10),
        "I6+5crop": (5, 4),
        "SS2D": (6, -10),
    }
    for n in top:
        ax.annotate(
            nm(n), (v[n], t[n]), textcoords="offset points", xytext=offs.get(n, (5, 3)), fontsize=7
        )
    ax.set_ylim(78.9, 81.8)
    ax.set_title("zoom on the top group, validation spans 0.4 points, test spans 2.5", fontsize=9.5)
    ax.set_xlabel("validation exact match (%)")
    fig.suptitle("Validation exact match against test exact match (Setting B)", fontsize=10)
    save(fig, out, "fig_task3_valtest")


def decoding(R: Path, out: Path) -> None:
    d = pd.read_csv(R / "phase1/task3_metrics_by_seed.csv")
    keep = {
        "test_greedy": "greedy (diagnostic)",
        "test_beam_primary": "beam (primary)",
        "test_mbr_edit_secondary": "MBR edit",
        "test_length_rescore_secondary": "length rescoring",
        "test_dram_fb_secondary": "DRAM forward-backward",
    }
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.4))
    for ax, (setting, model) in zip(
        axes,
        (("A_oracle_crop", "cnn_attention_gru"), ("B_whole_image", "cnn_attention_gru_whole")),
        strict=True,
    ):
        s = d[(d.model == model) & d.split.isin(keep)]
        g = s.groupby("split").exact_match.agg(["mean", "std"]).reindex(list(keep))
        ax.bar(
            range(len(g)),
            g["mean"] * 100,
            yerr=g["std"] * 100,
            color=[C["grey"], C["blue"], C["green"], C["orange"], C["purple"]],
            capsize=3,
        )
        ax.set_xticks(range(len(g)))
        ax.set_xticklabels([keep[k] for k in g.index], rotation=28, ha="right", fontsize=7.5)
        lo = (g["mean"] * 100).min()
        ax.set_ylim(lo - 1.5, (g["mean"] * 100).max() + 1.0)
        ax.set_title(setting.replace("_", " "), fontsize=9.5)
        ax.set_ylabel("test exact match (%)")
    save(fig, out, "fig_task3_decoding")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="docs/figures")
    a = ap.parse_args()
    R, out = Path(a.results), Path(a.out)
    for f in (timeline, task2_cond, task2_days, forest, valtest, decoding):
        f(R, out)
        print("wrote", f.__name__)


if __name__ == "__main__":
    main()
