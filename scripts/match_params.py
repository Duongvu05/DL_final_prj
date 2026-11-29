# pyright: basic, reportOptionalSubscript=false, reportReturnType=false, reportArgumentType=false
"""Parameter-matched controls for the Task 3 Phase B study (Codex round 4, 2026-11-30).

Counts all trainable parameters (encoder, STN, mixer, decoder, heads) and searches
  R18-L  the ResNet-18 width that matches the I6 VGG budget (6,391,640)
  VGG-H  the VGG-BN width that matches the ResNet-18 budget (12,873,176)
  the BiGRU hidden size that matches each Mamba mixer model.
Two models are budget matched when the counts differ by at most 0.5 percent.
"""

import json

from dl_final_prj.ocr_mamba import (
    GRUMixerAttentionGRURecognizer,
    SS2DAttentionGRURecognizer,
    ZigzagAttentionGRURecognizer,
)
from dl_final_prj.ocr_models import AttentionGRURecognizer
from dl_final_prj.ts_models import count_params

DEC = {"hidden": 256, "attn_dim": 256, "emb_dim": 64}
I6 = {**DEC, "input_size": 80, "stn_out": 80, "label_smoothing": 0.05}
MAMBA = {
    "kind": "mamba1",
    "n_layers": 2,
    "d_state": 16,
    "d_conv": 4,
    "expand": 2,
    "static": False,
    "scan": "parallel",
}
TARGET_I6, TARGET_B4 = 6_391_640, 12_873_176


def n_att(**kw) -> int:
    return count_params(AttentionGRURecognizer(**{**I6, **kw}))


def best_width(backbone: str, target: int) -> tuple[float, int]:
    best = None
    for k in range(100, 2000):
        w = k / 1000
        n = n_att(backbone=backbone, width=w)
        if best is None or abs(n - target) < abs(best[1] - target):
            best = (w, n)
    return best


def main() -> None:
    out = {"I6_vgg": n_att(), "B4_resnet": n_att(backbone="resnet")}
    out["R18-L"] = best_width("resnet", TARGET_I6)
    out["VGG-H"] = best_width("vgg", TARGET_B4)
    for name, cls in (
        ("ss2d", SS2DAttentionGRURecognizer),
        ("zigzag", ZigzagAttentionGRURecognizer),
    ):
        m = cls(**I6, d_model=128, pos_emb=True, mamba=MAMBA)
        target = count_params(m)
        best = None
        for gh in range(32, 400):
            c = GRUMixerAttentionGRURecognizer(
                **I6, d_model=128, pos_emb=True, gru_hidden=gh, gru_layers=2, gru_direction="bi"
            )
            n = count_params(c)
            if best is None or abs(n - target) < abs(best[1] - target):
                best = (gh, n)
        out[name] = {
            "params": target,
            "gru_control_hidden": best[0],
            "gru_control_params": best[1],
            "rel_diff": best[1] / target - 1,
        }
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
