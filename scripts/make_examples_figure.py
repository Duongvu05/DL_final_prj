"""High resolution SVHN attention examples for the report (Task 3).

Usage  python scripts/make_examples_figure.py DIR OUT.png
DIR holds imgs.npz (keys crop, whole, rows in the order of IDX) and for each setting
<tag>.pred.json and <tag>.att.npz of one run (tags i2_rrc and i2_rrc_whole).
Each photo is upsampled with Lanczos and each attention map with bicubic interpolation, so the
figure stays sharp when it is printed at text width."""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

IDX = [1, 6, 20]  # two correct sequences and one error, the same images in both settings
SETTINGS = [
    ("i2_rrc", "crop", "Setting A, oracle crop"),
    ("i2_rrc_whole", "whole", "Setting B, whole image"),
]
UP = 8  # integer upsampling factor of the 54x54 center crop


def sharp(img: np.ndarray) -> np.ndarray:
    im = Image.fromarray(img).resize(
        (img.shape[1] * UP, img.shape[0] * UP), Image.Resampling.LANCZOS
    )
    return np.asarray(im)


def main(d: Path, out: Path) -> None:
    imgs = np.load(d / "imgs.npz")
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
    for s, (tag, key, title) in enumerate(SETTINGS):
        preds = json.loads((d / f"{tag}.pred.json").read_text())
        att = np.load(d / f"{tag}.att.npz")["attention"].astype(np.float32)
        g = round(att.shape[-1] ** 0.5)
        for r, i in enumerate(IDX):
            row = s * 4 + 1 + r
            img = sharp(imgs[key][r][5:59, 5:59])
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
    main(Path(sys.argv[1]), Path(sys.argv[2]))
