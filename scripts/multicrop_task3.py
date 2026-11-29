"""Phase B idea 1 (Codex, 2026-11-29). Five-crop inference for the frozen I6 whole-image model.

For every image the model sees the center crop and four corner crops of the 96x96 canvas
(80x80 each). Each crop gives a beam n-best list. The candidates are the union of the lists.
Every candidate is scored under every crop with the teacher-forced length-normalized
log-probability. The mean over crops picks the answer. The "center" configuration is the plain
primary beam of the center crop. The crop set (center, five_crop) and the beam width (3, 5, 10)
are chosen jointly on validation by exact match averaged over the seeds. Ties go to fewer crops,
then the smaller beam. The chosen configuration is applied unchanged to the test split.

Usage: python scripts/multicrop_task3.py --model i6_combo_whole --seeds 0 1 2
Writes results/improve/multicrop/<model>.json and per-seed predictions.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import yaml
from loguru import logger

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_ocr

from dl_final_prj.engine import pick_device
from dl_final_prj.metrics import sequence_report
from dl_final_prj.ocr_models import build
from dl_final_prj.svhn import crop_batch

WIDTHS = (3, 5, 10)
CROPSETS = ("center", "five_crop")


def offsets(size: int, crop: int, cropset: str) -> list[tuple[int, int]]:
    m = size - crop
    c = (m // 2, m // 2)
    if cropset == "center":
        return [c]
    return [c, (0, 0), (0, m), (m, 0), (m, m)]


def views(split, idx: torch.Tensor, offs: list[tuple[int, int]]) -> list[torch.Tensor]:
    imgs = split.images[idx.to(split.device)]
    out = []
    for top, left in offs:
        o = torch.tensor([[top, left]] * len(idx), device=split.device)
        x = crop_batch(imgs, o, split.crop).float() / 255.0
        out.append((x - split.mean) / split.std)
    return out


@torch.no_grad()
def decode(model, split, cropset: str, width: int, bs: int, amp: bool) -> list[str]:
    model.eval()
    offs = offsets(split.size, split.crop, cropset)
    preds: list[str] = []
    for i in range(0, len(split), bs):
        idx = torch.arange(i, min(i + bs, len(split)))
        xs = views(split, idx, offs)
        hyps_per_crop = []
        for x in xs:
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                h, _ = model.nbest(x, width)
            hyps_per_crop.append([[p for p, *_ in row] for row in h])
        if cropset == "center":
            preds += [row[0] if row else "" for row in hyps_per_crop[0]]
            continue
        cands = []
        for b in range(len(idx)):
            seen: list[str] = []
            for hc in hyps_per_crop:
                for s in hc[b]:
                    if s not in seen:
                        seen.append(s)
            cands.append(seen)
        total = [np.zeros(len(c)) for c in cands]
        for x in xs:
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                sc = model.score_strings(x, cands)
            for b, row in enumerate(sc):
                ntok = np.array([len(s) + 1 for s in cands[b]], dtype=float)
                total[b] += np.array(row) / ntok
        preds += [c[int(np.argmax(t))] if c else "" for c, t in zip(cands, total)]
    return preds


def load_model(run_dir: Path, cfg: dict, mcfg: dict, device: str):
    ck = torch.load(run_dir / "ckpt.pt", map_location="cpu", weights_only=False)
    if not ck.get("stopped", False):
        raise SystemExit(f"{run_dir} is not a finished run")
    extra = {"length_loss_weight": cfg["length_loss_weight"]}
    model = build(mcfg["kind"], mcfg.get("args"), cfg["max_len"], False, **extra)
    model.load_state_dict(run_ocr.strip_compile_prefix(ck["best_state"]))
    return model.to(device).eval()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="i6_combo_whole")
    ap.add_argument("--config", default="configs/improve_task3_whole96.yaml")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--runs", default="results/improve/runs/task3")
    ap.add_argument("--out", default="results/improve/multicrop")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    cfg = yaml.safe_load(Path(a.config).read_text())
    mcfg = cfg["models"][a.model]
    cfg = {**cfg, **(mcfg.get("data") or {})}
    device = pick_device()
    amp = device == "cuda"
    data = run_ocr.load_data(cfg, Path(cfg["svhn_dir"]), device, a.smoke, train=False)
    bs = 256
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    val_exact: dict[str, list[float]] = {}
    for s in a.seeds:
        model = load_model(Path(a.runs) / a.model / f"seed{s}", cfg, mcfg, device)
        for cs in CROPSETS:
            for w in WIDTHS:
                p = decode(model, data["val"], cs, w, bs, amp)
                ex = float(np.mean([x == y for x, y in zip(p, data["val"].labels)]))
                val_exact.setdefault(f"{cs}/{w}", []).append(ex)
                logger.info(f"seed{s} val {cs} beam{w} exact {ex:.4f}")
    mean_val = {k: float(np.mean(v)) for k, v in val_exact.items()}
    # joint selection, ties to fewer crops and then the smaller beam
    order = sorted(
        mean_val,
        key=lambda k: (
            -round(mean_val[k], 12),
            CROPSETS.index(k.split("/")[0]),
            int(k.split("/")[1]),
        ),
    )
    chosen = order[0]
    center_best = max(
        (k for k in mean_val if k.startswith("center/")),
        key=lambda k: (round(mean_val[k], 12), -int(k.split("/")[1])),
    )
    logger.info(f"validation choice {chosen}, center control {center_best}")

    result = {
        "model": a.model,
        "val_exact_by_seed": val_exact,
        "val_exact_mean": mean_val,
        "chosen": chosen,
        "center_control": center_best,
        "test": {},
    }
    for s in a.seeds:
        model = load_model(Path(a.runs) / a.model / f"seed{s}", cfg, mcfg, device)
        row = {}
        for tag, key in (("control", center_best), ("multicrop", chosen)):
            cs, w = key.split("/")
            p = decode(model, data["test"], cs, int(w), bs, amp)
            row[tag] = {"config": key, "metrics": sequence_report(data["test"].labels, p)}
            (out / f"{a.model}_seed{s}_{tag}_pred_test.json").write_text(json.dumps(p))
        result["test"][f"seed{s}"] = row
        logger.info(
            f"seed{s} test control {row['control']['metrics'].get('exact_match')} "
            f"multicrop {row['multicrop']['metrics'].get('exact_match')}"
        )
    (out / f"{a.model}.json").write_text(json.dumps(result, indent=1, default=float))


if __name__ == "__main__":
    main()
