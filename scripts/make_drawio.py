# ruff: noqa: RUF001
"""Generate the generic encoder-decoder diagram (fig_generic_encdec.drawio, Figure 1).

The SR-LSTM diagram (fig_lstm_load_forecasting.drawio) and the Attentive VGG-GRU diagram
(fig_svhn_recognition.drawio) are edited by hand in draw.io. Export a .drawio file to PDF with
scripts/drawio_export.py and a local draw.io (see docs/figures/README.md).

Usage  python scripts/make_drawio.py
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


if __name__ == "__main__":
    generic()
    print("wrote drawio files in", OUT)
