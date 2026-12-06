"""High resolution SVHN attention examples for the report (Task 3, fig_task3_examples).

Usage  python scripts/make_examples_figure.py [--results results] [--svhn-dir data/processed/svhn]
           [--out docs/figures/fig_task3_examples.png]

Reads the test predictions and attention maps of the Attentive VGG-GRU trained with random
resized crop (runs cnn_attention_gru_rrc and cnn_attention_gru_rrc_whole, the run with the
best validation exact match of each) and the test images of the SVHN caches. Each photo is
upsampled with Lanczos and each attention map with bicubic interpolation, so the figure stays
sharp when it is printed at text width."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

IDX = [1, 6, 20]  # two correct sequences and one error, the same images in both settings
SETTINGS = [  # run, cache suffix of the test images, panel label
    ("cnn_attention_gru_rrc", "", "(a)"),
    ("cnn_attention_gru_rrc_whole", "_full", "(b)"),
]
UP = 8  # integer upsampling factor of the 54x54 center crop


def sharp(img: np.ndarray) -> np.ndarray:
    im = Image.fromarray(img).resize(
        (img.shape[1] * UP, img.shape[0] * UP), Image.Resampling.LANCZOS
    )
    return np.asarray(im)


def best_run(results: Path, model: str) -> Path:
    """Run directory with the highest validation exact match."""
    by = pd.read_csv(results / "metrics/task3_by_run.csv")
    v = by[(by.model == model) & (by.split == "val")]
    return results / "runs/task3" / model / f"seed{int(v.set_index('seed').exact_match.idxmax())}"


def main(results: Path, svhn_dir: Path, out: Path) -> None:
    fig = plt.figure(figsize=(10.5, 2.15 * 6 + 1.0))
    ratios = [0.28, 1, 1, 1, 0.28, 1, 1, 1]  # a thin header row above each setting
    gs = fig.add_gridspec(
        8,
        5,
        height_ratios=ratios,
        hspace=0.32,
        wspace=0.04,
        left=0.01,
        right=0.99,
        top=0.99,
        bottom=0.01,
    )
    for s, (model, suffix, title) in enumerate(SETTINGS):
        run = best_run(results, model)
        preds = json.loads((run / "pred_test.json").read_text())
        att = np.load(run / "attention_test.npz")["attention"].astype(np.float32)
        imgs = np.load(svhn_dir / f"test{suffix}_images.npy", mmap_mode="r")
        g = round(att.shape[-1] ** 0.5)
        for r, i in enumerate(IDX):
            row = s * 4 + 1 + r
            img = sharp(np.asarray(imgs[i])[5:59, 5:59])  # the center 54x54 evaluation crop
            ok = preds[i]["target"] == preds[i]["pred"]
            axes = [fig.add_subplot(gs[row, c]) for c in range(5)]
            axes[0].imshow(img)
            kind = "correct" if ok else "error"
            axes[0].set_title(
                f"{kind}: true {preds[i]['target']}, pred {preds[i]['pred'] or '-'}",
                fontsize=10,
                loc="left",
            )
            if r == 0:
                head = fig.add_subplot(gs[s * 4, :])
                head.axis("off")
                head.text(0, 0.2, title, fontsize=12, fontweight="bold", va="bottom")
            for k in range(4):
                ax = axes[k + 1]
                if k > len(preds[i]["pred"]):
                    ax.axis("off")
                    continue
                ax.imshow(img)
                heat = att[i, k].reshape(g, g)
                ax.imshow(
                    heat,
                    cmap="magma",
                    alpha=0.55,
                    extent=(0, img.shape[1], img.shape[0], 0),
                    interpolation="bicubic",
                )
                ch = preds[i]["pred"][k] if k < len(preds[i]["pred"]) else "EOS"
                ax.set_title(f"step {k + 1}: {ch}", fontsize=10)
            for ax in axes:
                ax.set_xticks([])
                ax.set_yticks([])
                for sp in ax.spines.values():
                    sp.set_visible(False)
    fig.savefig(out, dpi=220)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results", default="results")
    ap.add_argument("--svhn-dir", default="data/processed/svhn")
    ap.add_argument("--out", default="docs/figures/fig_task3_examples.png")
    a = ap.parse_args()
    main(Path(a.results), Path(a.svhn_dir), Path(a.out))
