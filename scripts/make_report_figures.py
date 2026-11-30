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
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

INK, GRID = "#1b1b1b", "#e3e3df"
PASTEL = {  # light fills for bars and blocks, always drawn with a black edge
    "blue": "#a9c8ee",
    "orange": "#f5c6a0",
    "green": "#acdcbc",
    "grey": "#d6d6d1",
    "purple": "#cdbbee",
    "yellow": "#f3dc93",
}
EDGE = {"edgecolor": "black", "linewidth": 0.8}
C = {
    "blue": "#2a6fdb",
    "orange": "#e8702a",
    "green": "#2a9d5c",
    "grey": "#8a8a85",
    "red": "#c9372c",
    "purple": "#7a4fd0",
}
plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#555", "axes.grid": True, "grid.color": GRID, "axes.axisbelow": True,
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


def tag(ax, s: str) -> None:
    """Panel letter in the top left corner. Figures carry no titles, the caption explains them."""
    ax.text(
        -0.02,
        1.03,
        s,
        transform=ax.transAxes,
        fontsize=12,
        fontweight="bold",
        ha="right",
        va="bottom",
    )


DISPLAY_CM = {  # width of each figure in the report, as set in build_report.py
    "fig_timeline": 14.5,
    "fig_dataset_overview": 15.0,
    "fig_task2_horizon": 15.2,
    "fig_task2_forecast": 15.2,
    "fig_task2_attn": 13.0,
    "fig_task2_cond": 15.2,
    "fig_task2_days": 15.2,
    "fig_task3_length": 14.0,
    "fig_task3_forest": 14.0,
    "fig_task3_valtest": 13.0,
    "fig_task3_decoding": 15.0,
}


def fs(name: str, w: float, h: float) -> tuple[float, float]:
    """Figure size close to the printed size, so a font size in points stays readable in the report."""
    k = DISPLAY_CM[name] / 2.54 * 1.3 / w
    return (w * k, h * k)


def save(fig, out: Path, name: str) -> None:
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{name}.png", bbox_inches="tight", dpi=200)
    fig.savefig(out / f"{name}.svg", bbox_inches="tight")
    plt.close(fig)


def timeline(R: Path, out: Path) -> None:
    sp = json.loads((R / "manifests/split_manifest.json").read_text())["task2"]["splits"]
    fig, ax = plt.subplots(figsize=fs("fig_timeline", 7.2, 2.0))
    names = {"train": "train", "val": "validation", "test": "test"}
    for name in ("train", "val", "test"):
        lo, hi = sp[name]["rows"]
        ax.barh(
            0,
            hi - lo,
            left=lo,
            color=PASTEL[{"train": "blue", "val": "orange", "test": "green"}[name]],
            height=0.5,
            **EDGE,
        )
        n = sp[name]["n_windows"]
        ax.text(  # every label sits inside its block
            (lo + hi) / 2,
            0,
            f"{names[name]}\n{n:,} windows" if name == "train" else f"{names[name]}\n{n:,}",
            ha="center",
            va="center",
            color=INK,
            fontsize=9,
            fontweight="bold",
        )
        ax.text(
            lo, -0.38, sp[name]["first_hour"][:10], ha="center", va="top", fontsize=9, color=INK
        )
    ax.text(
        sp["test"]["rows"][1], -0.38, "2015-01-01", ha="center", va="top", fontsize=9, color=INK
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
    fig, axes = plt.subplots(1, 2, figsize=fs("fig_task2_cond", 8.4, 6.6), sharey=True)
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
    fig, ax = plt.subplots(figsize=fs("fig_task2_days", 7.4, 3.4))
    x = np.arange(len(top))
    ax.bar(
        x - 0.2,
        top.rmse_ridge,
        0.4,
        color=PASTEL["orange"],
        label="Window ridge regression",
        **EDGE,
    )
    ax.bar(
        x + 0.2,
        top.rmse_att,
        0.4,
        color=PASTEL["blue"],
        label="LSTM encoder-decoder with attention",
        **EDGE,
    )
    ax.set_xticks(x)
    ax.set_xticklabels(
        [f"{a[5:]}\n{b}" for a, b in zip(top.day, top.daytype, strict=True)], fontsize=8.5
    )
    ax.set_ylabel("daily RMSE (kW)")
    ax.legend(frameon=False)
    save(fig, out, "fig_task2_days")


TS_NAMES = {
    "persistence": "Persistence",
    "seasonal_daily": "Seasonal daily",
    "seasonal_weekly": "Seasonal weekly",
    "ridge": "Seasonal ridge regression",
    "ridge_window": "Window ridge regression",
    "seq2seq": "LSTM encoder-decoder",
    "seq2seq_attention": "LSTM encoder-decoder with attention",
}
TS_STYLE = {
    "persistence": (C["grey"], ":", "o"),
    "seasonal_daily": ("#d4a017", "--", "s"),
    "seasonal_weekly": ("#b07aa1", "--", "D"),
    "ridge": (C["green"], "-.", "^"),
    "ridge_window": (C["orange"], "-", "v"),
    "seq2seq": (C["purple"], "-", "P"),
    "seq2seq_attention": (C["blue"], "-", "o"),
}


def task2_horizon(R: Path, out: Path) -> None:
    """Test RMSE, MAE and R2 by horizon. Each model is its best run (lowest pooled test RMSE)."""
    by = pd.read_csv(R / "phase1/task2_metrics_by_seed.csv")
    t = by[by.split == "test"]
    best = {m: int(g.loc[g.RMSE.idxmin(), "seed"]) for m, g in t.groupby("model")}
    h = pd.read_csv(R / "phase1/task2_metrics_by_horizon.csv")
    h = h[(h.split == "test") & h.horizon.str.match(r"h\d")].copy()
    h["k"] = h.horizon.str[1:].astype(int)
    fig, axes = plt.subplots(1, 3, figsize=fs("fig_task2_horizon", 11, 5.2))
    panels = (("RMSE", "RMSE (kW)"), ("MAE", "MAE (kW)"), ("R2", "R² = NSE"))
    for ax, (met, ylab) in zip(axes, panels, strict=True):
        for m, name in TS_NAMES.items():
            g = h[(h.model == m) & (h.seed == best.get(m, 0))].sort_values("k")
            col, ls, mk = TS_STYLE[m]
            ax.plot(g.k, g[met], color=col, ls=ls, marker=mk, ms=5, lw=1.8, label=name)
        ax.set_xticks(range(1, 6))
        ax.set_xticklabels([f"t+{k}" for k in range(1, 6)], fontsize=10)
        ax.tick_params(axis="y", labelsize=11)
        ax.set_ylabel(ylab, fontsize=12)
        tag(ax, "(" + "abc"[[x[0] for x in panels].index(met)] + ")")
    axes[1].set_xlabel("forecast horizon", fontsize=12, labelpad=3)  # shared x axis, labelled once
    handles, labels = axes[0].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0.2, 1, 1), w_pad=1.5)
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, fontsize=11,
               bbox_to_anchor=(0.5, 0.2), columnspacing=1.6, handlelength=2.6)  # fmt: skip
    save(fig, out, "fig_task2_horizon")


def _best_ts_seed(R: Path) -> dict[str, int]:
    by = pd.read_csv(R / "phase1/task2_metrics_by_seed.csv")
    t = by[by.split == "test"]
    return {str(m): int(g.loc[g.RMSE.idxmin(), "seed"]) for m, g in t.groupby("model")}


def task2_forecast(R: Path, out: Path) -> None:
    """One test week and one day of t+2 forecasts, each model shown by its best run."""
    best = _best_ts_seed(R)
    runs = R / "phase1/runs/task2"
    models = [m for m in TS_NAMES if m != "seasonal_daily" and (runs / m).exists()]
    p = {m: np.load(runs / m / f"seed{best.get(m, 0)}" / "pred_test.npz") for m in models}
    ref = p["seq2seq_attention"]
    hours = pd.DatetimeIndex(ref["hour"])
    n, k = len(hours), 1  # horizon t+2
    w = slice(n // 2, n // 2 + 24 * 7)
    fig, axes = plt.subplots(2, 1, figsize=fs("fig_task2_forecast", 11, 6.4), height_ratios=[2, 1])
    for ax, sl in ((axes[0], w), (axes[1], slice(w.start + 24 * 3, w.start + 24 * 4))):
        th = hours[sl] + pd.Timedelta(hours=2)
        ax.plot(th, ref["y_true"][sl, k], color=INK, lw=2.0, label="Observed load")
        for m in models:
            col, ls, _ = TS_STYLE[m]
            ax.plot(th, p[m]["y_pred"][sl, k], color=col, lw=1.4, ls=ls, label=TS_NAMES[m])
        ax.set_ylabel("load (kW)", fontsize=11)
        ax.tick_params(labelsize=10)
    tag(axes[0], "(a)")
    tag(axes[1], "(b)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0.09, 1, 1))
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=4,
        frameon=False,
        fontsize=10.5,
        bbox_to_anchor=(0.5, 0.095),
    )
    save(fig, out, "fig_task2_forecast")


def task2_attn(R: Path, out: Path) -> None:
    """Mean decoder attention over the 168 input hours for each horizon (best run)."""
    bs = _best_ts_seed(R)["seq2seq_attention"]
    a = np.load(R / f"phase1/runs/task2/seq2seq_attention/seed{bs}/pred_test.npz")["attention"]
    a = a.astype(np.float32).mean(0)  # (H, L)
    L = a.shape[-1]
    fig, ax = plt.subplots(figsize=fs("fig_task2_attn", 10, 2.9))
    im = ax.imshow(a, aspect="auto", cmap="Blues", extent=(L - 0.5, -0.5, a.shape[0] + 0.5, 0.5))
    ax.set_yticks(range(1, a.shape[0] + 1))
    ax.set_yticklabels([f"t+{h}" for h in range(1, a.shape[0] + 1)], fontsize=10)
    ax.set_xlabel("hours before the forecast origin", fontsize=11)
    ax.set_ylabel("forecast step", fontsize=11)
    ax.grid(False)
    fig.colorbar(im, ax=ax, label="mean attention weight")
    save(fig, out, "fig_task2_attn")


OCR_BASE = {  # Setting A baselines, best run each
    "crnn_ctc": ("CRNN-CTC", PASTEL["green"]),
    "multihead_cnn": ("Multi-head CNN", PASTEL["yellow"]),
    "cnn_pool_gru": ("VGG-GRU with mean pooling", PASTEL["orange"]),
    "cnn_attention_gru": ("Attentive VGG-GRU", PASTEL["blue"]),
}


def task3_length(R: Path, out: Path) -> None:
    """Exact match by number length and error types on the Setting A test set (best run of each)."""
    root = R / "phase1/runs/task3"
    rows = {}
    for m in OCR_BASE:
        best = None
        for d in sorted((root / m).glob("seed*")):
            pr = json.loads((d / "pred_test.json").read_text())
            acc = np.mean([r["target"] == r["pred"] for r in pr])
            if best is None or acc > best[0]:
                best = (acc, pr)
        assert best is not None
        rows[m] = best[1]
    fig, axes = plt.subplots(1, 2, figsize=fs("fig_task3_length", 11, 3.8))
    width = 0.8 / len(rows)
    for j, (m, pr) in enumerate(rows.items()):
        name, col = OCR_BASE[m]
        L = np.array([len(r["target"]) for r in pr])
        ok = np.array([r["target"] == r["pred"] for r in pr])
        lp = np.array([len(r["pred"]) for r in pr])
        lens = [k for k in range(1, 6) if (k == L).sum() >= 20]
        axes[0].bar(np.arange(len(lens)) + j * width - 0.4 + width / 2, [ok[k == L].mean() * 100 for k in lens],
                    width, color=col, label=name, **EDGE)  # fmt: skip
        kinds = [(~ok & (lp < L)).mean(), (~ok & (lp > L)).mean(), (~ok & (lp == L)).mean()]
        axes[1].bar(
            np.arange(3) + j * width - 0.4 + width / 2,
            np.array(kinds) * 100,
            width,
            color=col,
            **EDGE,
        )
    axes[0].set_xticks(range(len(lens)))
    axes[0].set_xticklabels([f"{k} digit" + ("s" if k > 1 else "") for k in lens], fontsize=10.5)
    axes[0].set_ylabel("exact match (%)", fontsize=11)
    axes[0].set_ylim(80, 100)
    axes[1].set_xticks(range(3))
    axes[1].set_xticklabels(["too short", "too long", "wrong digit"], fontsize=10.5)
    axes[1].set_ylabel("share of test images (%)", fontsize=11)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=4,
        frameon=False,
        fontsize=10.5,
        bbox_to_anchor=(0.5, 0.1),
    )
    save(fig, out, "fig_task3_length")


def dataset_overview(R: Path, out: Path) -> None:
    """MT_235 two weeks, mean daily profile on weekdays and weekends, autocorrelation."""
    z = np.load(R / "data/electricity_hourly.npz")
    names = [str(n) for n in z["names"]]
    hours = pd.DatetimeIndex(z["hours"])
    y = z["values"][:, names.index("MT_235")]
    fig, axes = plt.subplots(1, 3, figsize=fs("fig_dataset_overview", 12, 4.6))
    ax = axes[0]
    w = slice(24 * 7 * 60, 24 * 7 * 62)  # two weeks in early 2012
    ax.plot(hours[w], y[w], color=C["blue"], lw=1.4)
    ax.set_ylabel("load (kW)", fontsize=10.5)
    ax.xaxis.set_major_locator(mdates.DayLocator(interval=7))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d"))
    ax.set_xlabel("date in 2012", fontsize=10.5)
    tag(ax, "(a)")
    ax = axes[1]
    prof = pd.DataFrame({"y": y, "h": hours.hour, "dow": hours.day_of_week})
    wd = prof[prof.dow < 5].groupby("h").y.mean()
    we = prof[prof.dow >= 5].groupby("h").y.mean()
    ax.plot(wd.index, wd.values, color=C["blue"], lw=1.6, label="Mon-Fri")
    ax.plot(we.index, we.values, color=C["orange"], lw=1.6, ls="--", label="Sat-Sun")
    ax.set_xlabel("hour of day", fontsize=10.5)
    ax.set_ylabel("mean load (kW)", fontsize=10.5)
    ax.legend(frameon=False, fontsize=9.5)
    tag(ax, "(b)")
    ax = axes[2]
    x = y - y.mean()
    v = (x * x).sum()
    r = np.array([(x[: len(x) - k] * x[k:]).sum() / v for k in range(201)])
    ax.vlines(np.arange(len(r)), 0, r, color=C["blue"], lw=0.8)
    ax.set_ylim(top=1.55)
    note = "\n".join(f"lag {k}: {r[k]:.2f}" for k in (1, 24, 168))
    ax.text(0.97, 0.97, note, transform=ax.transAxes, ha="right", va="top", fontsize=9,
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 1})  # fmt: skip
    ax.set_xlabel("lag (hours)", fontsize=10.5)
    ax.set_ylabel("autocorrelation", fontsize=10.5)
    tag(ax, "(c)")
    fig.tight_layout()
    save(fig, out, "fig_dataset_overview")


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
    fig, ax = plt.subplots(figsize=fs("fig_task3_forest", 7.2, 4.6))
    y = np.arange(len(t))
    multi = t.seeds.astype(str).str.len() > 1
    col = np.where(multi, C["blue"], C["orange"])
    ax.hlines(y, t.ci_low * 100, t.ci_high * 100, color=col, lw=2)
    ax.scatter(t["diff"] * 100, y, color=col, s=24, zorder=3)
    ax.axvline(0, color=INK, lw=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels(t.label, fontsize=8.5)
    ax.set_xlabel("difference in exact match (percentage points), 95% paired image bootstrap")
    ax.scatter([], [], color=C["blue"], label="three seeds averaged")
    ax.scatter([], [], color=C["orange"], label="one seed (seed 0)")
    ax.legend(frameon=False, loc="lower right", fontsize=9)
    save(fig, out, "fig_task3_forest")


def valtest(R: Path, out: Path) -> None:
    e = pd.read_csv(R / "improve/extra_metrics_task3_by_seed.csv")
    b = e[(e.setting == "B_whole_image") & e.seed.astype(str).str.isdigit()].copy()
    b["seed"] = b.seed.astype(int)
    tt = b[b.split == "test"]
    best = {
        n: int(g.loc[g.exact_match.idxmax(), "seed"]) for n, g in tt.groupby("variant")
    }  # best run
    b = b[b.seed == b.variant.map(best)]
    v = b[b.split == "val"].set_index("variant").exact_match * 100
    t = b[b.split == "test"].set_index("variant").exact_match * 100
    names = [n for n in t.index if n in v.index]
    top = [n for n in names if t[n] >= 78]
    low = [n for n in names if n not in top]
    fig, axes = plt.subplots(2, 1, figsize=fs("fig_task3_valtest", 7.6, 8.4))
    ax = axes[0]
    ax.scatter([v[n] for n in low], [t[n] for n in low], color=C["blue"], s=26, zorder=3)
    offs_low = {  # (dx, dy, ha) in points. The baselines sit in one cluster near 72 percent
        "multihead_CNN": (7, -3, "left"),
        "I5": (7, -3, "left"),
        "I2": (0, 7, "center"),
        "I4": (7, -3, "left"),
        "I1": (7, -3, "left"),
    }
    for n in low:
        if n in offs_low:
            dx, dy, ha = offs_low[n]
            ax.annotate(nm(n), (v[n], t[n]), textcoords="offset points", xytext=(dx, dy), ha=ha)
    ax.annotate(
        "baselines and label smoothing (about 72%)",
        (92.7, 71.8),
        textcoords="offset points",
        xytext=(25, -30),
        ha="left",
        arrowprops={"arrowstyle": "-", "color": INK, "lw": 0.6},
    )
    ax.scatter([v[n] for n in top], [t[n] for n in top], color=C["orange"], s=26, zorder=3)
    ax.annotate("models of panel (b)", (93.62, 80.6), textcoords="offset points",
                xytext=(-8, -3), ha="right")  # fmt: skip
    ax.set_ylim(67.5, 83.5)
    ax.set_xlim(91.65, 94.3)
    tag(ax, "(a)")
    ax.set_xlabel("validation exact match (%)")
    ax.set_ylabel("test exact match (%)")
    ax = axes[1]
    ax.scatter([v[n] for n in top], [t[n] for n in top], color=C["orange"], s=30, zorder=3)
    offs = {  # (dx, dy, ha) in points
        "B4_ResNet18": (-8, -3, "right"),
        "R18-L": (-8, -3, "right"),
        "B5_CTC_aux": (-8, -3, "right"),
        "I6": (-6, 5, "right"),
        "SS2D_ctrl": (-8, -6, "right"),
        "VGG-H": (8, -3, "left"),
        "Zigzag": (8, -3, "left"),
        "Zigzag_ctrl": (-7, 5, "right"),
        "SS2D": (8, -3, "left"),
        "I6+5crop": (8, -3, "left"),
    }
    for n in top:
        dx, dy, ha = offs.get(n, (8, -3, "left"))
        ax.annotate(nm(n), (v[n], t[n]), textcoords="offset points", xytext=(dx, dy), ha=ha)
    ax.set_xlim(92.7, 94.1)
    ax.set_ylim(78.9, 82.3)
    tag(ax, "(b)")
    ax.set_xlabel("validation exact match (%)")
    ax.set_ylabel("test exact match (%)")
    fig.tight_layout(h_pad=1.5)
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
    fig, axes = plt.subplots(1, 2, figsize=fs("fig_task3_decoding", 8.6, 3.4))
    for ax, (setting, model) in zip(
        axes,
        (("A_oracle_crop", "cnn_attention_gru"), ("B_whole_image", "cnn_attention_gru_whole")),
        strict=True,
    ):
        s = d[(d.model == model) & d.split.isin(keep)]
        prim = s[s.split == "test_beam_primary"]
        bs = int(prim.loc[prim.exact_match.idxmax(), "seed"])  # best run of the primary decoder
        g = s[s.seed == bs].set_index("split").exact_match.reindex(list(keep)).to_frame("mean")
        ax.bar(
            range(len(g)),
            g["mean"] * 100,
            color=[PASTEL[c] for c in ("grey", "blue", "green", "orange", "purple")],
            **EDGE,
        )
        ax.set_xticks(range(len(g)))
        ax.set_xticklabels([keep[k] for k in g.index], rotation=28, ha="right", fontsize=9)
        lo = (g["mean"] * 100).min()
        ax.set_ylim(lo - 1.5, (g["mean"] * 100).max() + 1.0)
        tag(ax, "(a)" if setting.startswith("A") else "(b)")
        ax.set_ylabel("test exact match (%)")
    save(fig, out, "fig_task3_decoding")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="docs/figures")
    a = ap.parse_args()
    R, out = Path(a.results), Path(a.out)
    for f in (
        dataset_overview,
        timeline,
        task2_cond,
        task2_days,
        task2_horizon,
        task2_forecast,
        task2_attn,
        task3_length,
        forest,
        valtest,
        decoding,
    ):
        f(R, out)
        print("wrote", f.__name__)


if __name__ == "__main__":
    main()
