"""Phase 2 Task 3 token-mixer recognizers (ocr_mamba) and their run_ocr.py integration."""

import importlib.util
import itertools
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from dl_final_prj.mamba import BiMamba, Mamba1Mixer, MambaBlock
from dl_final_prj.ocr_mamba import (
    D_MODEL,
    GRU_HIDDEN,
    P0_PARAMS,
    P0_PARTS,
    PARAM_TOL,
    BiGRULayer,
    BiGRUMixer,
    BiMambaLayer,
    GreedyDecodeExport,
    GRUMixerAttentionGRURecognizer,
    MambaAttentionGRURecognizer,
    MixerAttentionGRURecognizer,
    VisionBiMamba,
    rel_param_diff,
)
from dl_final_prj.ocr_models import (
    BEAM_WIDTHS,
    AttentionGRURecognizer,
    build,
    primary_mode,
    search_widths,
)
from dl_final_prj.svhn import MAX_LEN, decode, prepare, prepare_whole
from dl_final_prj.ts_models import count_params
from test_svhn import load_run_ocr, ocr_batch, write_raw

ROOT = Path(__file__).resolve().parents[1]
CFG_PATH = ROOT / "configs" / "phase2_task3.yaml"
WHOLE_PATH = ROOT / "configs" / "phase2_task3_whole.yaml"
CFG = yaml.safe_load(CFG_PATH.read_text())
CFG_WHOLE = yaml.safe_load(WHOLE_PATH.read_text())
P1_CFG = yaml.safe_load((ROOT / "configs" / "phase1_task3.yaml").read_text())
P1_WHOLE = yaml.safe_load((ROOT / "configs" / "phase1_task3_whole.yaml").read_text())
MODELS = ["t3_m0", "t3_m1", "t3_m2", "t3_m3", "t3_m4"]
D = 128  # plan 2.3 token width (d_model) of every Phase 2 Task 3 model
# exact trainable parameter counts, also recorded in configs/phase2_task3.yaml
N_PARAMS = {
    "t3_m0": 6_198_546,
    "t3_m1": 6_197_814,
    "t3_m2": 6_197_650,
    "t3_m3": 6_133_010,
    "t3_m4": 6_196_754,
}
LATE_PARAMS = 6_166_034  # t3_m0 with `mamba: {fusion: late}` (the older BiMamba design)
# settings keys (and the title) that may differ between a crop and a whole-image config
SETTING_KEYS = {"cache_suffix", "stress_split", "title"}


def make(name: str, seed: int = 0, cfg: dict = CFG) -> MixerAttentionGRURecognizer:
    torch.manual_seed(seed)
    m = cfg["models"][name]
    model = build(m["kind"], m["args"], cfg["max_len"], length_loss_weight=0.2)
    assert isinstance(model, MixerAttentionGRURecognizer)
    return model


@pytest.mark.parametrize("cfg,p1", [(CFG, P1_CFG), (CFG_WHOLE, P1_WHOLE)])
def test_config_matches_phase1_except_models(cfg, p1):
    skip = ("models", "phase", "compile")
    assert {k: v for k, v in cfg.items() if k not in skip} == {
        k: v for k, v in p1.items() if k not in skip
    }
    assert cfg["phase"] == "phase2" and "phase" not in p1
    assert cfg["compile"] is True and "compile" not in p1


def test_whole_config_differs_only_by_setting_keys_and_names():
    assert sorted(CFG["models"]) == MODELS
    assert sorted(CFG_WHOLE["models"]) == [f"{n}_whole" for n in MODELS]
    for n in MODELS:
        assert CFG_WHOLE["models"][f"{n}_whole"] == CFG["models"][n], n
    keys = set(CFG) | set(CFG_WHOLE)
    diff = {k for k in keys if k not in CFG or k not in CFG_WHOLE or CFG[k] != CFG_WHOLE[k]}
    assert diff == SETTING_KEYS | {"models"}
    assert "cache_suffix" not in CFG and "stress_split" not in CFG
    assert CFG_WHOLE["cache_suffix"] == "_full" and CFG_WHOLE["stress_split"] is None
    assert CFG_WHOLE["results_root"] == CFG["results_root"] == "results"
    assert CFG_WHOLE["phase"] == "phase2" and CFG_WHOLE["fit"] == CFG["fit"]


@pytest.mark.parametrize("name", MODELS)
def test_shapes_backward_and_decoding_modes(name):
    model = make(name)
    b = ocr_batch(["123", "4", "56789"])
    logits, length_logits, att = model(b.images, b.tokens)
    assert logits.shape == (3, 6, 13) and length_logits.shape == (3, 5)
    assert att is not None and att.shape == (3, 6, 49)
    loss = model.loss(b)
    loss.backward()
    assert torch.isfinite(loss) and loss.dtype == torch.float32
    missing = [n for n, p in model.named_parameters() if p.requires_grad and p.grad is None]
    assert not missing
    model.eval()
    with torch.no_grad():
        assert model.modes == ("greedy", "length", "beam3", "beam5", "beam10")
        assert primary_mode(model, 5) == "beam5" and search_widths(model) == BEAM_WIDTHS
        for mode in model.modes:
            preds, aux = model.predict(b.images, mode)
            assert len(preds) == 3 and all(p.isdigit() for p in preds)
            assert all(1 <= len(p) <= MAX_LEN for p in preds)
            if mode != "length":  # greedy and every beam width return their attention
                torch.testing.assert_close(aux["attention"].sum(-1), torch.ones(3, 6))


@pytest.mark.parametrize("name", ["t3_m0", "t3_m1"])
def test_length_constraint_and_beam_width_one(name):
    model = make(name, seed=1).eval()
    b = ocr_batch(["1"] * 5, seed=2)
    with torch.no_grad():
        want = torch.tensor([1, 2, 3, 4, 5])
        ids, _ = model.greedy(b.images, constrain=True, lengths=want)
        assert [len(decode(s)) for s in ids.tolist()] == want.tolist()
        greedy, aux = model.predict(b.images, "greedy")
        ids, att = model.beam(b.images, 1)
        assert [decode(s) for s in ids.tolist()] == greedy
        # equal up to EOS (after it greedy keeps decoding and a finished beam reads PAD)
        for i, s in enumerate(greedy):
            torch.testing.assert_close(att[i, : len(s) + 1], aux["attention"][i, : len(s) + 1])
        ids5, att5 = model.beam(b.images, 5)
        _, _, forced = model(b.images, ids5)  # the attention of the chosen beam
        torch.testing.assert_close(att5, forced, atol=1e-5, rtol=1e-4)


@pytest.mark.parametrize("cfg,suffix", [(CFG, ""), (CFG_WHOLE, "_whole")])
def test_parameter_counts_match_m0_within_5_percent(cfg, suffix):
    counts = {n: count_params(make(n + suffix, cfg=cfg)) for n in MODELS}
    assert counts == N_PARAMS
    # plan 2.3: T3-M0 is budget matched to the Phase 1 cnn_attention_gru (T3-P0)
    assert count_params(build("attention")) == P0_PARAMS
    assert abs(rel_param_diff(counts["t3_m0"], P0_PARAMS)) < 0.001 < PARAM_TOL
    for n in MODELS[1:]:  # and every control to T3-M0
        assert abs(rel_param_diff(counts[n], counts["t3_m0"])) < PARAM_TOL, n
    # the token mixers themselves are matched too (M1 and M2 within 1%)
    mix = {n: make(n + suffix, cfg=cfg).param_breakdown()["token_mixer"] for n in MODELS}
    assert abs(mix["t3_m1"] / mix["t3_m0"] - 1) < 0.01
    assert abs(mix["t3_m2"] / mix["t3_m0"] - 1) < 0.01
    # M1: hidden 141 is the closest BiGRU width to M0
    m1 = cfg["models"]["t3_m1" + suffix]["args"]
    assert m1["gru_hidden"] == GRU_HIDDEN and m1["d_model"] == D_MODEL == D
    gaps = {
        h: abs(
            count_params(GRUMixerAttentionGRURecognizer(**(m1 | {"gru_hidden": h})))
            - counts["t3_m0"]
        )
        for h in (GRU_HIDDEN - 1, GRU_HIDDEN + 1)
    }
    assert all(g > abs(counts["t3_m1"] - counts["t3_m0"]) for g in gaps.values())
    # a 2-layer forward-only M3 would be at the edge of 5% with half the Mamba mixers
    m3 = cfg["models"]["t3_m3" + suffix]["args"]
    plain = MambaAttentionGRURecognizer(**(m3 | {"mamba": m3["mamba"] | {"n_layers": 2}}))
    assert -0.05 < rel_param_diff(count_params(plain), counts["t3_m0"]) < -0.045


def test_m3_keeps_the_m0_mixer_config_and_mixer_count():
    """T3-M3 changes only the scan direction: same mixers (width, state), same count."""
    m0, m3 = make("t3_m0").encoder.mixer, make("t3_m3").encoder.mixer
    assert isinstance(m0, VisionBiMamba) and isinstance(m3, VisionBiMamba)
    mix0, mix3 = m0.ssm_mixers(), m3.ssm_mixers()
    assert len(mix0) == len(mix3) == 4
    shapes = lambda ms: [{n: p.shape for n, p in m.named_parameters()} for m in ms]  # noqa: E731
    assert shapes(mix0) == shapes(mix3)
    assert all(isinstance(m, Mamba1Mixer) and m.d_inner == 2 * D for m in mix3)
    assert m3.direction == "forward" and m3.n_layers == 4


def test_breakdown_and_mixer_types():
    m0, m1 = make("t3_m0"), make("t3_m1")
    assert isinstance(m0, MambaAttentionGRURecognizer)
    assert isinstance(m1, GRUMixerAttentionGRURecognizer)
    assert isinstance(m0.encoder.mixer, VisionBiMamba)
    assert isinstance(m1.encoder.mixer, BiGRUMixer) and m1.encoder.mixer.hidden == 141
    b0, b1 = m0.param_breakdown(), m1.param_breakdown()
    assert b0["total"] == count_params(m0) and b1["total"] == count_params(m1)
    for part in ("cnn", "token_projection", "position_embeddings", "decoder_and_heads"):
        assert b0[part] == b1[part], part
    assert b0["position_embeddings"] == 2 * 7 * D and b0["token_projection"] == 512 * D + D
    assert "Mamba1Mixer" in m0.encoder.describe_mixer()
    assert "inside every layer" in m0.encoder.describe_mixer()
    assert "GRU" in m1.encoder.describe_mixer()


def test_p0_parts_and_the_m0_vs_p0_split():
    p0 = build("attention")
    pos = p0.encoder.row.numel() + p0.encoder.col.numel()
    cnn = count_params(p0.encoder.cnn)
    assert {
        "cnn": cnn,
        "position_embeddings": pos,
        "decoder_and_heads": P0_PARAMS - cnn - pos,
    } == P0_PARTS
    assert sum(P0_PARTS.values()) == P0_PARAMS
    b0 = make("t3_m0").param_breakdown()
    assert b0["cnn"] == P0_PARTS["cnn"]
    # M0 matches P0 in total only: smaller positions and decoder, plus projection and mixer
    moved = P0_PARTS["position_embeddings"] + P0_PARTS["decoder_and_heads"]
    moved -= b0["position_embeddings"] + b0["decoder_and_heads"]
    assert moved == 602_112
    assert moved - b0["token_projection"] - b0["token_mixer"] == P0_PARAMS - b0["total"]


def test_m0_and_m1_share_the_per_layer_fusion_skeleton():
    """Both mixers fuse the two directions inside every residual layer (concat + Linear),
    so layer 2 of M0 sees both directions, as layer 2 of the M1 BiGRU does."""
    mx0, mx1 = make("t3_m0").encoder.mixer, make("t3_m1").encoder.mixer
    assert isinstance(mx0, VisionBiMamba) and isinstance(mx1, BiGRUMixer)
    assert len(mx0.layers) == len(mx1.layers) == 2
    for l0, l1 in zip(mx0.layers, mx1.layers, strict=True):
        assert isinstance(l0, BiMambaLayer) and isinstance(l1, BiGRULayer)
        assert l1.rnn.bidirectional and l1.rnn.num_layers == 1
        assert l0.proj.in_features == 2 * D and l0.proj.out_features == D
        assert l1.proj.out_features == D
    # layer 1's output at the first token already depends on the last token (reverse scan),
    # so layer 2's forward mixer reads both directions
    torch.manual_seed(4)
    t = torch.randn(1, 49, D)
    t2 = t.clone()
    t2[:, -1] = -t2[:, -1]
    fwd_only = make("t3_m3").encoder.mixer
    assert isinstance(fwd_only, VisionBiMamba)
    with torch.no_grad():
        first, causal = mx0.layers[0], fwd_only.layers[0]
        assert (first(t)[:, 0] - first(t2)[:, 0]).abs().max() > 1e-6  # small dt at init
        torch.testing.assert_close(causal(t)[:, 0], causal(t2)[:, 0], rtol=0, atol=0)
    # the old late-fusion design stays available through `fusion: late`
    m0 = CFG["models"]["t3_m0"]["args"]
    late = MambaAttentionGRURecognizer(**(m0 | {"mamba": m0["mamba"] | {"fusion": "late"}}))
    assert isinstance(late.encoder.mixer, BiMamba) and count_params(late) == LATE_PARAMS
    assert "late fusion" in late.encoder.describe_mixer()
    with pytest.raises(ValueError, match="fusion"):
        MambaAttentionGRURecognizer(mamba={"fusion": "middle"})


def test_mamba_layer_paths_agree_and_forward_layer_is_a_mamba_block():
    torch.manual_seed(5)
    x = torch.randn(2, 49, 32)
    bi = VisionBiMamba(32, n_layers=2, direction="bi", kind="mamba1").eval()
    with torch.no_grad():
        y, diag = bi(x, diagnostics=True)
        torch.testing.assert_close(y, bi(x)[0])
        torch.testing.assert_close(y, bi.features(x))
    assert diag["dt_mean"].shape == (2, 2, 2, 49) and diag["directions"] == ["forward", "reverse"]
    # the reverse dt is mapped back to original token order: layer 1 reverse == mixer on flip
    layer = bi.layers[0]
    assert isinstance(layer, BiMambaLayer)
    with torch.no_grad():
        dt_r = layer.bwd.forward_diag(torch.flip(layer.norm(x), dims=[1]))[1].mean(-1)
    torch.testing.assert_close(diag["dt_mean"][:, 1, 0], torch.flip(dt_r, dims=[1]))
    # a forward-only layer is exactly mamba.MambaBlock
    fl = BiMambaLayer(32, "forward", "mamba1", d_state=16, d_conv=4, expand=2).eval()
    blk = MambaBlock(32, kind="mamba1", d_state=16, d_conv=4, expand=2).eval()
    sd = {k.replace("fwd.", "mixer."): v for k, v in fl.state_dict().items()}
    blk.load_state_dict(sd)
    with torch.no_grad():
        torch.testing.assert_close(fl(x), blk(x))


def test_phase1_build_is_unchanged():
    m = build("attention")
    assert type(m) is AttentionGRURecognizer and count_params(m) == 6_202_898
    assert m.encoder.dim == 512


def test_static_selection_is_input_independent():
    m2, m0 = make("t3_m2").eval(), make("t3_m0").eval()
    u1, u2 = torch.randn(2, 49, D), torch.randn(2, 49, D)
    mixers = m2.encoder.mixer.ssm_mixers()  # type: ignore[union-attr]
    assert len(mixers) == 4
    for mixer in mixers:
        assert isinstance(mixer, Mamba1Mixer) and mixer.static
        _, _, dt1, b1, c1 = mixer.ssm_inputs(u1)
        _, _, dt2, b2, c2 = mixer.ssm_inputs(u2)
        for x, y in ((dt1, dt2), (b1, b2), (c1, c2)):
            torch.testing.assert_close(x, y)
        assert not hasattr(mixer, "x_proj") and not hasattr(mixer, "dt_proj")
    sel = m0.encoder.mixer.ssm_mixers()[0]  # type: ignore[union-attr]
    assert isinstance(sel, Mamba1Mixer) and not sel.static
    assert not torch.allclose(sel.ssm_inputs(u1)[2], sel.ssm_inputs(u2)[2])
    images = ocr_batch(["1", "2"]).images
    dt_static = m2.mixer_diagnostics(images)["dt_mean"]
    assert dt_static.shape == (2, 2, 2, 49)
    torch.testing.assert_close(dt_static, dt_static[:1, :, :, :1].expand_as(dt_static))
    dt_sel = m0.mixer_diagnostics(images)["dt_mean"]
    assert dt_sel.shape == (2, 2, 2, 49) and bool((dt_sel > 0).all())
    assert dt_sel.std() > 0


def test_forward_only_is_causal_and_bi_is_not():
    m0, m3 = make("t3_m0").eval(), make("t3_m3").eval()
    mx3 = m3.encoder.mixer
    assert isinstance(mx3, VisionBiMamba) and mx3.direction == "forward"
    assert not any(hasattr(layer, "bwd") or hasattr(layer, "proj") for layer in mx3.layers)
    torch.manual_seed(3)
    t = torch.randn(1, 49, D)
    t2 = t.clone()
    t2[:, 30] += 1.0
    with torch.no_grad():
        f1, f2 = m3.encoder.mixer(t)[0], m3.encoder.mixer(t2)[0]
        b1, b2 = m0.encoder.mixer(t)[0], m0.encoder.mixer(t2)[0]
    torch.testing.assert_close(f1[:, :30], f2[:, :30])
    assert (f1[:, 30:] - f2[:, 30:]).abs().max() > 1e-4
    assert (b1[:, :30] - b2[:, :30]).abs().max() > 1e-4  # the reverse scan sees token 30
    images = ocr_batch(["12", "3"]).images
    diag = m3.mixer_diagnostics(images)
    assert diag["dt_mean"].shape == (2, 1, 4, 49) and diag["directions"] == ["forward"]


def test_position_embedding_removal():
    m0, m4 = make("t3_m0").eval(), make("t3_m4").eval()
    assert m4.encoder.row is None and m4.encoder.col is None
    assert count_params(m0) - count_params(m4) == 2 * 7 * D
    missing, unexpected = m4.load_state_dict(m0.state_dict(), strict=False)
    assert not missing and sorted(unexpected) == ["encoder.col", "encoder.row"]
    images = ocr_batch(["12", "3"]).images
    with torch.no_grad():
        t0, t4 = m0.encoder.tokens(images), m4.encoder.tokens(images)
        assert m0.encoder.row is not None and m0.encoder.col is not None
        pos = (m0.encoder.row[:, None] + m0.encoder.col[None]).reshape(1, 49, D)
        torch.testing.assert_close(t0 - pos, t4)
        assert not torch.allclose(m0.encoder(images), m4.encoder(images))
        m0.encoder.row.zero_()
        m0.encoder.col.zero_()
        torch.testing.assert_close(m0.encoder(images), m4.encoder(images))


def test_position_embeddings_follow_raster_order():
    m0 = make("t3_m0").eval()
    enc = m0.encoder
    assert enc.row is not None and enc.col is not None
    with torch.no_grad():
        enc.proj.weight.zero_()
        enc.proj.bias.zero_()
        t = enc.tokens(torch.zeros(1, 3, 54, 54))
    for i, j in ((0, 0), (2, 5), (6, 6)):
        torch.testing.assert_close(t[0, i * 7 + j], enc.row[i] + enc.col[j])


def test_gru_mixer_has_no_mamba_diagnostics():
    m1 = make("t3_m1").eval()
    assert m1.mixer_diagnostics(ocr_batch(["1"]).images) == {}


def test_bf16_autocast_keeps_mixer_in_fp32():
    m0 = make("t3_m0")
    b = ocr_batch(["12", "345"])
    with torch.autocast("cpu", dtype=torch.bfloat16):
        tokens = m0.encoder(b.images)
        loss = m0.loss(b)
    assert tokens.dtype == torch.float32 and loss.dtype == torch.float32
    loss.backward()
    assert torch.isfinite(loss)


@pytest.mark.parametrize("batch", [1, 4])  # batch 1 is the edge-profiling shape
@pytest.mark.parametrize("name", ["t3_m0"])
def test_onnx_export_greedy_decode_opset17(name, batch, tmp_path):
    """Exports CNN + Mamba mixer + the whole unrolled greedy decode as one graph.

    Needs onnx (and onnxruntime for the parity run), which are not in the dev group yet:
    uv run --with onnx --with onnxruntime pytest tests/test_ocr_mamba.py -k onnx
    """
    if importlib.util.find_spec("onnx") is None:
        pytest.skip("onnx is not installed, torch.onnx.export needs it")
    model = make(name, seed=10)  # an init whose greedy ids vary between images and steps
    with torch.no_grad():
        # BatchNorm statistics from data (at init the CNN output barely depends on the image)
        # and sharper logits, so the ids vary between images and steps
        for mod in model.modules():
            if isinstance(mod, torch.nn.BatchNorm2d):
                mod.momentum = None
        model.train()
        model.encoder(ocr_batch(["1"] * 16, seed=6).images)
        model.eval()
        model.out.weight.mul_(30.0)
    wrapper = GreedyDecodeExport(model).eval()
    x4 = ocr_batch(["1", "22", "333", "4444"], seed=5).images
    x = x4[:batch]
    with torch.no_grad():
        assert len(set(wrapper(x4).flatten().tolist())) > 2
        ref = wrapper(x)
        ref_tokens = model.encoder(x)
    assert ref.shape == (batch, MAX_LEN + 1)
    path, enc_path = tmp_path / f"{name}_greedy.onnx", tmp_path / f"{name}_encoder.onnx"
    kw = {"opset_version": 17, "dynamo": False, "input_names": ["images"]}
    torch.onnx.export(wrapper, (x,), str(path), output_names=["ids"], **kw)
    torch.onnx.export(model.encoder, (x,), str(enc_path), output_names=["tokens"], **kw)
    import onnx

    for p in (path, enc_path):
        graph = onnx.load(str(p))
        onnx.checker.check_model(graph)
        # standard ONNX ops only: no custom domains, no complex tensors, no loops
        assert all(n.domain in ("", "ai.onnx") for n in graph.graph.node)
        assert not {"Loop", "Scan", "If"} & {n.op_type for n in graph.graph.node}
    if importlib.util.find_spec("onnxruntime") is None:
        pytest.skip("onnxruntime is not installed, export checked without a parity run")
    import onnxruntime as ort

    run = lambda p: ort.InferenceSession(str(p), providers=["CPUExecutionProvider"]).run(  # noqa: E731
        None, {"images": x.numpy()}
    )[0]
    np.testing.assert_array_equal(run(path), ref.numpy())
    np.testing.assert_allclose(run(enc_path), ref_tokens.numpy(), atol=1e-4, rtol=1e-4)


# --- run_ocr.py end to end ------------------------------------------------------------


@pytest.fixture(scope="module")
def cache(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("svhn")
    raw = write_raw(tmp / "raw", {"train": 40, "extra": 40, "test": 12})
    prepare(raw, tmp / "cache", size=64, workers=1)
    return tmp / "cache"


def run_ocr(model: str, cache: Path, out: Path, config: Path, *extra: str, smoke: bool = True):
    env = os.environ | {"CUDA_VISIBLE_DEVICES": ""}
    cmd = [sys.executable, "scripts/run_ocr.py", "--model", model, "--seed", "0"]
    cmd += ["--config", str(config), "--cache", str(cache), "--out", str(out), *extra]
    cmd += ["--smoke"] if smoke else []
    return subprocess.run(cmd, check=True, cwd=ROOT, env=env, capture_output=True, text=True)


@pytest.mark.parametrize("model", ["t3_m0", "t3_m1"])
def test_run_ocr_smoke(model, cache, tmp_path):
    run_ocr(model, cache, tmp_path, ROOT / "configs" / "phase2_task3.yaml")
    run = tmp_path / "smoke" / "runs" / "task3" / model / "seed0"
    metrics = json.loads((run / "metrics.json").read_text())
    spec = json.loads((run / "spec.json").read_text())
    history = json.loads((run / "history.json").read_text())
    want = {"val", "test", "val_greedy", "test_greedy", "test_length_constrained"}
    want |= {"test_whole", "test_whole_greedy"}
    assert set(metrics) == want | {"decoding"}
    dec = metrics["decoding"]
    assert dec["primary"] == "beam" and set(dec["val_by_width"]) == {"3", "5", "10"}
    assert metrics["val"]["exact_match"] == dec["val_by_width"][str(dec["width"])]
    assert len(history) == 2 and spec["epochs_run"] == 2
    assert (
        spec["n_params"] == N_PARAMS[model] == spec["architecture"]["n_params_breakdown"]["total"]
    )
    assert spec["phase"] == "phase2" and spec["teacher_forcing"] == "full"
    pm = spec["param_match"]
    assert pm["t3_p0_cnn_attention_gru_params"] == P0_PARAMS
    assert pm["t3_p0_parts"] == P0_PARTS
    assert pm["rel_diff_vs_t3_p0"] == pytest.approx(N_PARAMS[model] / P0_PARAMS - 1)
    assert spec["kind"] == CFG["models"][model]["kind"]
    assert spec["vocabulary"]["size"] == 13 and spec["length_head"].startswith(f"Linear({D}, 5)")
    assert spec["architecture"]["decoder_token_dim"] == D
    assert spec["param_match"]["tolerance"] == PARAM_TOL
    # compile: true in the config, inactive on CPU, recorded in spec.json and the fingerprint
    assert spec["compile"]["requested"] is True and spec["compile"]["active"] is False
    assert json.loads((run / "fingerprint.json").read_text())["compile"] is True
    assert spec["architecture"]["position_embeddings"].startswith("learned row/col")
    assert set(spec["decoding_modes"]) == want
    assert spec["decoding"]["mode"] == dec["mode"] == f"beam{dec['width']}"
    for key in want:
        preds = json.loads((run / f"pred_{key}.json").read_text())
        n = spec["n_images"]["val" if key.startswith("val") else "test"]
        assert len(preds) == n and all(len(r["pred"]) <= MAX_LEN for r in preds)
    att = np.load(run / "attention_test.npz")
    assert att["attention"].shape == att["attention_greedy"].shape == (12, 6, 49)
    assert str(att["mode"]) == dec["mode"]
    # --eval-only from ckpt.pt gives the same evaluation and leaves the checkpoint alone
    ck = (run / "ckpt.pt").read_bytes()
    out = run_ocr(model, cache, tmp_path, ROOT / "configs" / "phase2_task3.yaml", "--eval-only")
    assert "test (beam" in out.stderr and (run / "ckpt.pt").read_bytes() == ck
    assert "compile: requested but not active on cpu" in out.stderr
    spec2 = json.loads((run / "spec.json").read_text())
    assert spec2["eval_only"]["compile"] == spec["compile"]
    again = json.loads((run / "metrics.json").read_text())
    assert {k: v for k, v in again.items() if k != "decoding"} == {
        k: v for k, v in metrics.items() if k != "decoding"
    }
    assert again["decoding"]["val_by_width"] == dec["val_by_width"]
    has_dt = (run / "mamba_dt_test.npz").exists()
    assert has_dt == (model == "t3_m0")
    if model == "t3_m0":
        d = np.load(run / "mamba_dt_test.npz")
        assert d["dt_mean"].shape == (12, 2, 2, 49) and (d["dt_mean"] > 0).all()
        assert d["directions"].tolist() == ["forward", "reverse"] and not bool(d["static"])
        assert spec["mamba_diagnostics"]["file"] == "mamba_dt_test.npz"
    else:
        assert spec["mamba_diagnostics"] is None
        assert "GRU" in spec["architecture"]["token_mixer"]


def test_compile_is_off_on_cpu_and_keeps_state_dict_keys():
    ro = load_run_ocr()
    for name in ("t3_m0", "t3_m1"):  # Mamba and the BiGRU control are treated alike
        model = make(name)
        keys = list(model.state_dict())
        assert ro.apply_compile(model, CFG, "cpu") == {
            "requested": True,
            "active": False,
            "target": ro.COMPILE_TARGET,
            "eager_in_mixer": [] if name == "t3_m0" else ["GRU"],
            "timing_note": ro.COMPILE_TIMING_NOTE,
        }
        assert model.encoder.mixer._compiled_call_impl is None  # untouched on CPU
        assert ro.apply_compile(model, CFG | {"compile": False}, "cuda")["active"] is False
        assert model.encoder.mixer._compiled_call_impl is None
        # what a CUDA run does (compilation itself happens lazily at the first call)
        ro.compile_mixer(model)
        assert model.encoder.mixer._compiled_call_impl is not None
        assert list(model.state_dict()) == keys  # no _orig_mod prefix, same ckpt.pt keys
        fresh = make(name)
        fresh.load_state_dict(model.state_dict())
        # a torch.compile(module) wrapper adds _orig_mod., which --eval-only strips
        wrapped = make(name)
        wrapped.encoder.mixer = torch.compile(wrapped.encoder.mixer)  # type: ignore[assignment]
        assert any("_orig_mod." in k for k in wrapped.state_dict())
        assert list(ro.strip_compile_prefix(wrapped.state_dict())) == keys
    assert ro.compile_requested({}) is False  # default off (Phase 1 configs)
    with pytest.raises(SystemExit, match="token-mixer"):
        ro.apply_compile(build("attention"), CFG, "cpu")
    assert ro.apply_compile(build("attention"), P1_CFG, "cuda")["active"] is False


@pytest.mark.parametrize("name", ["t3_m0", "t3_m1"])
def test_compiled_mixer_traces_and_matches_eager_on_cpu(name):
    """Compiles the mixer as a CUDA run does, with the aot_eager backend (no inductor on
    CPU). Dynamo tracing of the parallel scan and the fp32 region, the backward pass and the
    force_eager diagnostics must work before the A100 runs."""
    ro = load_run_ocr()
    torch._dynamo.reset()
    eager, model = make(name).eval(), make(name).eval()
    ro.compile_mixer(model, backend="aot_eager")
    b = ocr_batch(["12", "345", "6"])
    with torch.no_grad():
        torch.testing.assert_close(model.encoder(b.images), eager.encoder(b.images))
        pred, aux = model.predict(b.images, "beam3")
        ref_pred, ref_aux = eager.predict(b.images, "beam3")
        assert pred == ref_pred
        torch.testing.assert_close(aux["attention"], ref_aux["attention"])
    counters = torch._dynamo.utils.counters
    assert counters["stats"]["unique_graphs"] > 0  # the mixer really went through Dynamo
    rnn_breaks = sum(n for r, n in counters["graph_break"].items() if "GRU" in r)
    assert (rnn_breaks > 0) == (ro.eager_in_mixer(model) == ["GRU"])  # see COMPILE_TARGET
    model.train()
    eager.train()
    torch.manual_seed(1)  # the same dropout masks in both models
    loss = model.loss(b)
    torch.manual_seed(1)
    ref = eager.loss(b)
    torch.testing.assert_close(loss, ref)
    loss.backward()
    ref.backward()
    for (k, p), q in zip(model.named_parameters(), eager.parameters()):
        assert p.grad is not None and torch.isfinite(p.grad).all(), k
        torch.testing.assert_close(p.grad, q.grad, rtol=1e-4, atol=1e-5)
    model.eval()
    with torch.compiler.set_stance("force_eager"):
        diag = model.mixer_diagnostics(b.images)
    assert ("dt_mean" in diag) == (name == "t3_m0")
    torch._dynamo.reset()


@pytest.fixture(scope="module")
def whole_cache(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("svhn_whole")
    raw = write_raw(tmp / "raw", {"train": 40, "extra": 40, "test": 12})
    prepare(raw, tmp / "cache", size=64, workers=1)
    prepare_whole(raw, tmp / "cache", size=64)
    return tmp / "cache"


@pytest.mark.parametrize("setting", ["crop", "whole"])
def test_run_ocr_smoke_m0_in_both_settings(setting, whole_cache, tmp_path):
    whole = setting == "whole"
    model = "t3_m0_whole" if whole else "t3_m0"
    run_ocr(model, whole_cache, tmp_path, WHOLE_PATH if whole else CFG_PATH)
    run = tmp_path / "smoke" / "runs" / "task3" / model / "seed0"
    metrics = json.loads((run / "metrics.json").read_text())
    spec = json.loads((run / "spec.json").read_text())
    fp = json.loads((run / "fingerprint.json").read_text())
    stress = {"test_whole", "test_whole_greedy"}
    assert (stress <= set(metrics)) is not whole
    assert spec["setting"] == ("whole_image" if whole else "oracle_crop")
    assert spec["cache_suffix"] == ("_full" if whole else "")
    assert spec["crop_protocol"]["stress_split"] == (None if whole else "test_whole")
    assert fp["data"]["path"].endswith("train_full_images.npy" if whole else "train_images.npy")
    assert spec["n_params"] == N_PARAMS["t3_m0"] and spec["phase"] == "phase2"
    assert spec["compile"]["requested"] is True and spec["compile"]["active"] is False
    assert spec["compile"]["eager_in_mixer"] == []
    assert fp["compile"] is True and fp["config"]["compile"] is True
    assert spec["architecture"]["d_model"] == D and (run / "mamba_dt_test.npz").exists()
    ck = torch.load(run / "ckpt.pt", map_location="cpu", weights_only=False)
    assert list(ck["best_state"]) == list(make("t3_m0").state_dict())


def test_run_ocr_full_run_goes_to_phase2(cache, tmp_path):
    cfg = dict(CFG)
    cfg["fit"] = CFG["fit"] | {"epochs": 1}
    cfg["models"] = {"t3_m2": CFG["models"]["t3_m2"]}
    path = tmp_path / "cfg.yaml"
    path.write_text(yaml.safe_dump(cfg))
    run_ocr("t3_m2", cache, tmp_path / "results", path, smoke=False)
    run = tmp_path / "results" / "phase2" / "runs" / "task3" / "t3_m2" / "seed0"
    spec = json.loads((run / "spec.json").read_text())
    assert spec["smoke"] is False and spec["epochs_run"] == 1
    assert spec["n_images"]["train"] == 74  # no smoke limit
    assert not (tmp_path / "results" / "phase1").exists()
    dt = np.load(run / "mamba_dt_test.npz")
    assert bool(dt["static"]) and np.allclose(dt["dt_mean"], dt["dt_mean"][:1, :, :, :1])
    out = run_ocr("t3_m2", cache, tmp_path / "results", path, smoke=False)
    assert "already done" in out.stderr


@pytest.mark.parametrize("model,scan", [("t3_m3", "loop"), ("t3_m1", None)])
def test_run_ocr_bench_times_steps_and_writes_nothing(model, scan, cache, tmp_path):
    env = os.environ | {"CUDA_VISIBLE_DEVICES": ""}
    cmd = [sys.executable, "scripts/run_ocr.py", "--model", model, "--seed", "0", "--config"]
    cmd += [str(ROOT / "configs" / "phase2_task3.yaml"), "--cache", str(cache)]
    cmd += ["--out", str(tmp_path), "--bench", "1", "--bench-warmup", "0"]
    cmd += ["--scan", scan] if scan else []
    out = subprocess.run(cmd, check=True, cwd=ROOT, env=env, capture_output=True, text=True)
    line = next(x for x in out.stderr.splitlines() if "bench {" in x)
    res = json.loads(line.split("bench ", 1)[1])
    assert res["model"] == model and res["scan"] == (scan if scan else None)
    assert res["ms_per_step"] > 0 and res["n_train"] == 74 and res["batch_size"] == 64
    assert res["train_h_per_run"] == pytest.approx(2 * res["ms_per_step"] / 1000 * 16 / 3600)
    assert not any(tmp_path.iterdir())  # no run directory
    bad = subprocess.run(
        [*cmd[: cmd.index("--bench")], "--scan", "loop"], cwd=ROOT, env=env, capture_output=True
    )
    assert bad.returncode != 0  # --scan without --bench is refused


def test_scan_orders_cover_the_grid_and_zigzag_is_continuous():
    from dl_final_prj.ocr_mamba import scan_orders

    for scan, n in (("ss2d", 4), ("zigzag", 2)):
        orders = scan_orders((4, 5), scan)
        assert len(orders) == n
        for o in orders:
            assert sorted(o.tolist()) == list(range(20))  # a permutation of the 20 tokens
    snake = scan_orders((4, 5), "zigzag")[0].tolist()
    for a, b in itertools.pairwise(snake):
        ra, ca, rb, cb = a // 5, a % 5, b // 5, b % 5
        assert abs(ra - rb) + abs(ca - cb) == 1  # neighbours on the path are image neighbours
    col = scan_orders((4, 5), "ss2d")[2].tolist()
    assert col[:4] == [0, 5, 10, 15]  # column-major scan reads the first column top to bottom


def test_scan_mamba_shapes_inverse_permutation_and_gradient():
    import torch

    from dl_final_prj.ocr_mamba import ScanMamba

    torch.manual_seed(0)
    for scan in ("ss2d", "zigzag"):
        m = ScanMamba(16, (3, 4), scan_pattern=scan, n_layers=2, d_state=4, expand=1, scan="loop")
        x = torch.randn(2, 12, 16, requires_grad=True)
        y, diag = m(x)
        assert y.shape == x.shape and diag == {}
        y.sum().backward()
        assert x.grad is not None and torch.isfinite(x.grad).all()
        # a changed token must change tokens of the same image only, not the other sample
        x2 = x.detach().clone()
        x2[0, 5] += 1.0
        y2, _ = m(x2)
        assert torch.allclose(y[1], y2[1], atol=1e-5)
        assert not torch.allclose(y[0], y2[0])


def test_ss2d_recognizer_trains_one_step_with_resnet_and_stn():
    import torch

    from dl_final_prj.ocr_mamba import SS2DAttentionGRURecognizer
    from dl_final_prj.svhn import DIGIT0, EOS, PAD

    m = SS2DAttentionGRURecognizer(
        hidden=16,
        attn_dim=16,
        d_model=16,
        input_size=48,
        stn_out=48,
        backbone="resnet",
        width=0.25,
        label_smoothing=0.05,
        mamba={"d_state": 4, "expand": 1, "scan": "loop", "n_layers": 1},
    )
    assert m.encoder.grid == (6, 6)

    class B:
        images = torch.randn(2, 3, 48, 48)
        tokens = torch.tensor(
            [[DIGIT0 + 1, EOS, PAD, PAD, PAD, PAD], [DIGIT0, DIGIT0 + 2, EOS, PAD, PAD, PAD]]
        )
        lengths = torch.tensor([0, 1])

    loss = m.loss(B())
    loss.backward()
    assert torch.isfinite(loss)


def test_build_knows_the_scan_mixer_kinds():
    from dl_final_prj.ocr_models import build

    for kind in ("ss2d_attention", "zigzag_attention"):
        m = build(
            kind,
            {
                "hidden": 16,
                "attn_dim": 16,
                "d_model": 16,
                "input_size": 48,
                "stn_out": 48,
                "mamba": {"d_state": 4, "expand": 1, "scan": "loop", "n_layers": 1},
            },
        )
        assert m.encoder.mixer_name == kind.split("_")[0]
