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
    "heading": "text;html=1;whiteSpace=wrap;align=center;verticalAlign=middle;fontSize=22;fontStyle=1;fontColor=#142b79;",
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
        "Task 2. Residual LSTM encoder-decoder, five forecasts t+1 to t+5",
        20,
        10,
        900,
        30,
        "title",
    )
    x_in = d.box(
        "Past window x\n[B, 168, 11]\nstandardized y, y(s-24), y(s-48),\ny(s-168)\nand 7 calendar channels",
        20,
        70,
        265,
        95,
        "in",
    )
    enc = d.box(
        "LSTM encoder\n2 layers, hidden 64, dropout 0.2\nreads the 168-hour window\nfinal (h, c) of the top layer",
        310,
        70,
        240,
        95,
        "enc",
    )
    d.edge(x_in, enc)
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
    heads = d.box(
        "Output layer Linear(h_k) gives the standardized residual r̂ for t+1 ... t+5, shape [B, 5]",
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
        "Loss. Mean squared error on the standardized residuals, equal weight on the five steps. AdamW, learning rate 5e-4, batch size 128, up to 60 epochs. 76,945 parameters.",
        20,
        690,
        1180,
        40,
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
    """RSTA-GRU, the proposed Task 3 model (residual spatial-transformer attentive GRU)."""
    d = Diagram("fig_task3_arch", 1400, 720)
    inp = d.box(
        "Whole SVHN image, no box\nresized to 96x96\ntraining random crop 80x80\nwith random resized crop\ntest center crop 80x80\nRGB [B, 3, 80, 80]",
        20,
        40,
        250,
        130,
        "in",
    )
    stn = d.box(
        "Affine spatial transformer\nidentity start, no box labels\noutput [B, 3, 80, 80]",
        320,
        60,
        240,
        90,
        "att",
    )
    d.edge(inp, stn)
    cnn = d.box(
        "ResNet-18 encoder\nstride-1 stem, no max-pool\nfour residual stages\nmap [B, 512, 10, 10]",
        610,
        45,
        270,
        120,
        "main",
    )
    d.edge(stn, cnn)
    tok = d.box(
        "Flatten, add learned row and\ncolumn embeddings\ntokens [B, 100, 512]",
        930,
        60,
        260,
        90,
        "enc",
    )
    d.edge(cnn, tok)
    dec = d.box(
        "Attentive GRU decoder, 2 layers, hidden 256\nstep k input = [embedding(previous token) 64, context]\nadditive attention over the 100 tokens, query = top hidden\ninitial state = tanh(Linear(mean token))",
        610,
        240,
        440,
        110,
        "dec",
    )
    d.edge(tok, dec, "tokens")
    ln = d.box(
        "Length head\nLinear(512 to 5) on the mean token\nauxiliary loss, weight 0.2",
        1100,
        250,
        270,
        80,
        "out",
    )
    d.edge(tok, ln, "mean token", dashed=True)
    logits = d.box(
        "Linear([h_k, context_k])\ncharacter logits [B, 6, 13]\n10 digits, SOS, EOS, PAD",
        610,
        400,
        440,
        70,
        "out",
    )
    d.edge(dec, logits)
    bs = d.box(
        "Beam search\nwidth 3, 5 or 10 chosen on validation\ndigits only, at most 5, then EOS",
        610,
        510,
        440,
        80,
        "dec",
    )
    d.edge(logits, bs)
    pred = d.box("Predicted digit string, 1 to 5 digits", 610, 630, 440, 50, "out")
    d.edge(bs, pred)
    d.box(
        "RSTA-GRU\n12,873,176 trainable parameters\n\nTraining\ncross-entropy with teacher forcing\nlabel smoothing 0.05 on characters and length\nrandom resized crop, area 0.70 to 1.00\nAdamW, learning rate 3e-4, batch 64\n16 epochs, step decay at epoch 10\ncheckpoint chosen by validation exact match",
        20,
        240,
        520,
        260,
        "note",
    )
    d.save()


if __name__ == "__main__":
    task2()
    generic()
    task3()
    print("wrote drawio files in", OUT)
