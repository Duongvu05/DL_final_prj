# ruff: noqa: RUF001
"""Generate the architecture diagrams as draw.io files (docs/figures/*.drawio).

The diagrams follow the model code (src/dl_final_prj/ts_models.py, ocr_models.py). Open the
files in draw.io (a local copy runs in docker, see docs/figures/README.md) and export with
scripts/drawio_export.py. Usage  python scripts/make_drawio.py
"""

import itertools
from pathlib import Path
from xml.sax.saxutils import escape

OUT = Path("docs/figures")
STYLES = {
    "in": "rounded=1;whiteSpace=wrap;html=1;fillColor=#e8f0fe;strokeColor=#4a78c2;fontSize=13;",
    "enc": "rounded=1;whiteSpace=wrap;html=1;fillColor=#e3f4e8;strokeColor=#3b8f5a;fontSize=13;",
    "dec": "rounded=1;whiteSpace=wrap;html=1;fillColor=#fdebd8;strokeColor=#c9772c;fontSize=13;",
    "att": "rounded=1;whiteSpace=wrap;html=1;fillColor=#f0e6fa;strokeColor=#7a4fd0;fontSize=13;",
    "out": "rounded=1;whiteSpace=wrap;html=1;fillColor=#fde7e7;strokeColor=#c0392b;fontSize=13;",
    "op": "ellipse;whiteSpace=wrap;html=1;fillColor=#ffffff;strokeColor=#555555;fontSize=13;",
    "note": "text;html=1;whiteSpace=wrap;align=left;verticalAlign=top;fontSize=12;fontColor=#444444;",
    "title": "text;html=1;whiteSpace=wrap;align=left;verticalAlign=middle;fontSize=15;fontStyle=1;",
    "group": "rounded=1;whiteSpace=wrap;html=1;fillColor=none;strokeColor=#9a9a9a;dashed=1;verticalAlign=top;align=left;spacingLeft=8;fontSize=13;fontStyle=2;fontColor=#555555;",
    "ablate": "rounded=1;whiteSpace=wrap;html=1;fillColor=#f7f7f7;strokeColor=#777777;dashed=1;fontSize=12;",
    "main": "rounded=1;whiteSpace=wrap;html=1;fillColor=#e3f4e8;strokeColor=#1f6f3f;strokeWidth=3;fontSize=15;fontStyle=1;",
}


class Diagram:
    def __init__(self, name: str, w: int = 1200, h: int = 700) -> None:
        self.name, self.w, self.h = name, w, h
        self.cells: list[str] = []
        self.n = 1

    @staticmethod
    def _lab(label: str) -> str:
        """XML-escaped HTML label, line breaks as <br>."""
        return escape(label).replace("\n", "&lt;br&gt;")

    def _id(self) -> str:
        self.n += 1
        return f"c{self.n}"

    def box(
        self, label: str, x: int, y: int, w: int, h: int, kind: str = "in", cid: str | None = None
    ) -> str:
        cid = cid or self._id()
        if kind == "title" or (kind == "note" and w >= 900):
            return cid  # titles and full-width footnotes go into the report caption instead
        self.cells.append(
            f'<mxCell id="{cid}" value="{self._lab(label)}" style="{STYLES[kind]}" vertex="1" parent="1"><mxGeometry x="{x}" y="{y}" width="{w}" height="{h}" as="geometry"/></mxCell>'
        )
        return cid

    def edge(self, a: str, b: str, label: str = "", dashed: bool = False, style: str = "") -> None:
        st = (
            "edgeStyle=orthogonalEdgeStyle;rounded=1;html=1;endArrow=block;endFill=1;strokeColor=#333333;fontSize=11;"
            + ("dashed=1;" if dashed else "")
            + style
        )
        self.cells.append(
            f'<mxCell id="{self._id()}" value="{self._lab(label)}" style="{st}" edge="1" parent="1" source="{a}" target="{b}"><mxGeometry relative="1" as="geometry"/></mxCell>'
        )

    def save(self) -> Path:
        xml = (
            f'<mxfile host="local" version="24.0"><diagram name="{self.name}" id="{self.name}"><mxGraphModel dx="{self.w}" dy="{self.h}" grid="1" gridSize="10" guides="1" tooltips="1" connect="1" arrows="1" fold="1" page="1" pageScale="1" pageWidth="{self.w}" pageHeight="{self.h}" math="0" shadow="0"><root><mxCell id="0"/><mxCell id="1" parent="0"/>'
            + "".join(self.cells)
            + "</root></mxGraphModel></diagram></mxfile>"
        )
        OUT.mkdir(parents=True, exist_ok=True)
        p = OUT / f"{self.name}.drawio"
        p.write_text(xml)
        return p


def task2() -> None:
    d = Diagram("fig_task2_arch", 1300, 780)
    d.box(
        "Task 2. Residual attentive LSTM encoder-decoder, five forecasts t+1 to t+5",
        20,
        10,
        900,
        30,
        "title",
    )
    x_in = d.box(
        "Past window x\n[B, 168, 11]\nstandardized y, y(s-24), y(s-48), y(s-168)\nand 7 calendar channels",
        20,
        70,
        230,
        95,
        "in",
    )
    enc = d.box(
        "LSTM encoder\n2 layers, hidden 64, dropout 0.2\noutputs [B, 168, 64]\nfinal (h, c) of the top layer",
        310,
        70,
        240,
        95,
        "enc",
    )
    att = d.box(
        "Additive attention (Bahdanau)\nscore = vᵀ tanh(W_q h + W_k enc), softmax over the 168 input hours\ncontext [B, 64] at every step, attention map [B, 5, 168]",
        640,
        70,
        560,
        95,
        "att",
    )
    d.edge(x_in, enc)
    d.edge(enc, att, "encoder keys and values")
    grp = d.box(
        "LSTM decoder, one LSTMCell (hidden 64) unrolled over five steps",
        290,
        235,
        930,
        150,
        "group",
    )
    cells = []
    for k in range(1, 6):
        cells.append(
            d.box(f"step t+{k}\nLSTMCell\nhidden 64", 320 + (k - 1) * 180, 285, 130, 70, "dec")
        )
    for a, b in itertools.pairwise(cells):
        d.edge(a, b, "(h, c)")
    ins = d.box(
        "Inputs of step k\nprevious residual r(t+k-1)\n(true value with teacher forcing 1.0 in training, own prediction at test)\ntarget-hour features [B, 5, 10]\nlearned horizon embedding k (16)",
        20,
        235,
        230,
        150,
        "in",
    )
    d.edge(ins, grp)
    d.edge(enc, grp, "initial (h, c)")
    d.edge(att, grp, "context")
    heads = d.box(
        "Output layer Linear([h_k, context_k]) gives the standardized residual r̂ for t+1 ... t+5, shape [B, 5]",
        290,
        445,
        930,
        55,
        "out",
    )
    d.edge(grp, heads)
    base = d.box(
        "Daily seasonal base\nb24(t+k) = y(t+k-24), kW, shape [B, 5]\nknown at the origin because k < 24",
        20,
        560,
        330,
        75,
        "in",
    )
    plus = d.box("+", 640, 570, 50, 50, "op")
    out = d.box(
        "Final forecast [B, 5] kW\nŷ(t+k) = b24(t+k) + r̂(t+k)·σ_r + μ_r\nk = 1, 2, 3, 4, 5",
        800,
        555,
        400,
        80,
        "out",
    )
    d.edge(heads, plus)
    d.edge(base, plus)
    d.edge(plus, out)
    d.box(
        "Loss. Mean squared error on the standardized residuals, equal weight on the five steps. AdamW, learning rate 5e-4, batch size 128, up to 60 epochs. Parameters 110,033 with attention and 76,945 without.",
        20,
        690,
        1180,
        40,
        "note",
    )
    d.save()


def task1() -> None:
    d = Diagram("fig_task1_arch", 1300, 560)
    d.box("Task 1. Residual attentive BiGRU, one forecast at t+2", 20, 10, 800, 30, "title")
    x_in = d.box(
        "Past window x\n[B, 168, 11]\nstandardized y, y(s-24), y(s-48), y(s-168)\nand 7 calendar channels",
        20,
        70,
        230,
        95,
        "in",
    )
    enc = d.box(
        "Bidirectional GRU encoder\n2 layers, hidden 64 per direction, dropout 0.2\noutputs [B, 168, 128]\nfinal state [B, 128] (forward and backward)",
        310,
        70,
        280,
        95,
        "enc",
    )
    att = d.box(
        "Additive attention\nquery = final state, keys = 168 outputs\nscore MLP of 128 units, softmax over time\ncontext [B, 128], map [B, 168]",
        650,
        70,
        280,
        95,
        "att",
    )
    tf = d.box(
        "Target-hour features [B, 10]\ncalendar of t+2 (7)\nstandardized y(t+2-24), y(t+2-48), y(t+2-168)",
        20,
        225,
        230,
        90,
        "in",
    )
    d.edge(x_in, enc)
    d.edge(enc, att, "keys")
    cat = d.box(
        "Concatenate [final state, context, target-hour features]\n[B, 266]",
        310,
        240,
        620,
        55,
        "dec",
    )
    d.edge(enc, cat, "final state")
    d.edge(att, cat, "context")
    d.edge(tf, cat)
    head = d.box(
        "Head. LayerNorm, Linear(266 to 128), GELU, Dropout 0.2, Linear(128 to 1)\nstandardized residual r̂ [B, 1]",
        310,
        345,
        620,
        60,
        "out",
    )
    d.edge(cat, head)
    base = d.box("Daily seasonal base\nb24 = y(t+2-24), kW [B, 1]", 20, 440, 230, 60, "in")
    plus = d.box("+", 640, 440, 50, 50, "op")
    out = d.box("Forecast ŷ(t+2) = b24 + r̂·σ_r + μ_r\nkW [B, 1]", 820, 435, 330, 60, "out")
    d.edge(head, plus)
    d.edge(base, plus)
    d.edge(plus, out)
    d.box(
        "Loss mean squared error on the standardized residual. AdamW, learning rate 5e-4, batch 256, up to 50 epochs. Parameters 171,925 with attention and 122,261 without.",
        20,
        515,
        1180,
        30,
        "note",
    )
    d.save()


def generic() -> None:
    d = Diagram("fig_generic_encdec", 1100, 420)
    d.box("Encoder-decoder with attention", 20, 10, 600, 30, "title")
    xs = [d.box(f"x{i}", 40 + i * 110, 300, 80, 40, "in") for i in range(1, 5)]
    hs = [d.box(f"h{i}", 40 + i * 110, 200, 80, 40, "enc") for i in range(1, 5)]
    for a, b in zip(xs, hs, strict=True):
        d.edge(a, b)
    for a, b in itertools.pairwise(hs):
        d.edge(a, b)
    att = d.box(
        "Attention\nweights α(k, i) = softmax(score(s(k), h(i)))\ncontext c(k) = Σ α(k, i) h(i)",
        520,
        90,
        300,
        70,
        "att",
    )
    for h in hs:
        d.edge(h, att, "", dashed=True)
    ss = [d.box(f"s{k}", 620 + (k - 1) * 120, 200, 80, 40, "dec") for k in range(1, 4)]
    ys = [d.box(f"ŷ{k}", 620 + (k - 1) * 120, 300, 80, 40, "out") for k in range(1, 4)]
    for a, b in zip(ss, ys, strict=True):
        d.edge(a, b)
    for a, b in itertools.pairwise(ss):
        d.edge(a, b)
    d.edge(att, ss[0], "context", dashed=True)
    d.edge(hs[-1], ss[0], "final state")
    d.box(
        "Encoder reads the input sequence. The decoder emits one output per step and attends over all encoder states. The previous output (or the true value in teacher forcing) is fed back.",
        40,
        360,
        980,
        40,
        "note",
    )
    d.save()


def task3() -> None:
    d = Diagram("fig_task3_arch", 1500, 900)
    d.box(
        "Task 3. Image-to-sequence recognizer, CNN encoder with an attentive GRU decoder",
        20,
        10,
        1000,
        30,
        "title",
    )
    a = d.box(
        "Setting A, oracle crop\nunion of the digit boxes, enlarged 1.3 times\n64x64 cache, 54x54 crop, RGB [B, 3, 54, 54]",
        20,
        60,
        280,
        85,
        "in",
    )
    b = d.box(
        "Setting B, whole image, no box\nresized to 96x96 (64x64 for the baseline)\nrandom-resized crop 80x80 in training\ncenter crop at test, RGB [B, 3, 80, 80]",
        20,
        170,
        280,
        100,
        "in",
    )
    stn = d.box(
        "Affine spatial transformer\n(improved models, identity start)\n[B, 3, 80, 80]",
        370,
        105,
        220,
        90,
        "att",
    )
    d.edge(a, stn)
    d.edge(b, stn)
    cnn = d.box(
        "CNN encoder\nVGG-BN, 4 stages (64, 128, 256, 512)\nor ResNet-18, stride-1 stem, no max-pool\nthree 2x2 reductions\nmap [B, C, 10, 10]  (7x7 for 54x54 input)",
        660,
        90,
        290,
        120,
        "enc",
    )
    d.edge(stn, cnn)
    tok = d.box(
        "Flatten, add learned row and column embeddings\ntokens [B, 100, C], C = 512",
        1020,
        105,
        300,
        90,
        "enc",
    )
    d.edge(cnn, tok)
    dec = d.box(
        "Attentive GRU decoder, 2 layers, hidden 256\nstep k input = [embedding(previous token) 64, context]\nadditive attention over the tokens (256), query = top hidden\ninitial state = tanh(Linear(mean token))",
        660,
        300,
        400,
        110,
        "dec",
    )
    d.edge(tok, dec, "tokens")
    logits = d.box(
        "Linear([h_k, context_k])\ncharacter logits [B, 6, 13]\n10 digits, SOS, EOS, PAD",
        660,
        450,
        400,
        70,
        "out",
    )
    d.edge(dec, logits)
    ln = d.box(
        "Length head\nLinear(C to 5) on the mean token\nauxiliary loss, weight 0.2",
        1120,
        300,
        260,
        70,
        "out",
    )
    d.edge(tok, ln, "mean token", dashed=True)
    bs = d.box(
        "Beam search\nwidth 3, 5 or 10 chosen on validation\ndigits only, at most 5, then EOS",
        660,
        570,
        400,
        80,
        "dec",
    )
    d.edge(logits, bs)
    pred = d.box(
        "Predicted digit string, 1 to 5 digits\nsecondary decodings. MBR, length rescoring, DRAM right-to-left rescoring",
        660,
        700,
        400,
        70,
        "out",
    )
    d.edge(bs, pred)
    d.box(
        "The length head only shapes the encoder and is used by the length rescoring decoding.",
        1120,
        380,
        260,
        50,
        "note",
    )
    d.box(
        "Training. Cross-entropy with teacher forcing, label smoothing 0.05 in the improved models. AdamW, learning rate 3e-4, batch 64, 16 epochs, step decay at 10. Checkpoint chosen by validation exact match.",
        20,
        800,
        1360,
        40,
        "note",
    )
    d.box("Encoder alternatives and ablations (same decoder)", 20, 330, 560, 360, "group")
    d.box(
        "Improved VGG-GRU encoder\nVGG-BN, 6,391,640 parameters\n(reference)",
        40,
        380,
        230,
        60,
        "ablate",
    )
    d.box(
        "ResNet-18 GRU encoder\n12,873,176 parameters\nbest Setting B model",
        300,
        380,
        250,
        60,
        "main",
    )
    d.box("ResNet-18 GRU (narrow)\n6,387,620 parameters", 40, 460, 230, 50, "ablate")
    d.box("Improved VGG-GRU (wide)\n12,863,624 parameters", 300, 460, 250, 50, "ablate")
    d.box(
        "Mixer between tokens and decoder (dashed)\nSS2D Mamba four scans, 6,917,464\nzigzag Mamba snake path, 6,385,496\ncontrols BiGRU mixer, same size",
        40,
        530,
        510,
        80,
        "ablate",
    )
    d.box(
        "The CTC variant adds a CTC loss (weight 0.3) on the token columns\nfive-crop inference averages beam scores of five crops",
        40,
        625,
        510,
        55,
        "ablate",
    )
    d.save()


if __name__ == "__main__":
    task1()
    task2()
    generic()
    task3()
    print("wrote drawio files in", OUT)
