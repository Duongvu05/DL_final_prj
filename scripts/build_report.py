# pyright: basic, reportMissingImports=false, reportAttributeAccessIssue=false, reportArgumentType=false, reportCallIssue=false, reportIndexIssue=false, reportOptionalMemberAccess=false
"""Build the course report .docx from the section files in docs/report/ and the course template.

The cover page (first section) of the template is kept. Everything after it is replaced by the
body generated from the Markdown subset (headings, EQ lines, TABLE and FIG tags, pipe tables,
bullets, **bold**). Body text is Times New Roman 12.5 pt with 1.25 line spacing, headings bold.

Usage: python scripts/build_report.py --template "Final Major Assignment Report 2026.docx" \
           --out docs/report/DL_Final_Group12_Report.docx
Needs python-docx.
"""

import argparse
import re
from pathlib import Path

import docx
from docx.enum.section import WD_ORIENT, WD_SECTION
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt

FONT = "Times New Roman"
BODY_PT = 12.5  # body text and headings
LINE_SPACING = 1.25
SECTIONS = ["part1.md", None, "task2.md", "task3.md", "conclusion_refs.md"]
FIG = {  # id -> (file, width in cm)
    "fig_generic_encdec": ("fig_generic_encdec.png", 14.5),
    "fig_timeline": ("fig_timeline.png", 14.5),
    "fig_dataset_overview": ("fig_dataset_overview.png", 15.0),
    "fig_task2_arch": ("fig_lstm_load_forecasting.png", 16.0),
    "fig_task2_horizon": ("fig_task2_horizon.png", 15.2),
    "fig_task2_forecast": ("fig_task2_forecast.png", 15.2),
    "fig_task2_days": ("fig_task2_days.png", 15.2),
    "fig_task3_examples": ("fig_task3_examples.png", 13.5),
    "fig_task3_arch": ("fig_svhn_recognition.png", 16.0),
    "fig_task3_length": ("fig_task3_length.png", 14.0),
    "fig_task3_decoding": ("fig_task3_decoding.png", 15.0),
}
LANDSCAPE_FIGS: set[str] = set()  # no landscape sections, they left half-empty pages
LABELS = {
    "Title": "Title:",
    "Research objectives": "Research objectives:",
    "Input": "Input of the problem:",
    "Output": "Output of the problem:",
    "Main steps": "Summary of the main steps:",
}
HEADINGS = {
    "2. Task 2": "2. Task 2 – Forecasting Multiple Consecutive Future Time Points",  # noqa: RUF001
    "3. Task 3": "3. Task 3 – Image-to-Sequence Prediction",  # noqa: RUF001
}


def set_font(run, size=BODY_PT, bold=None, italic=None) -> None:
    run.font.name = FONT
    run._element.rPr.rFonts.set(qn("w:eastAsia"), FONT)
    run.font.size = Pt(size)
    if bold is not None:
        run.bold = bold
    if italic is not None:
        run.italic = italic


SUB = re.compile(
    r"(?<![A-Za-z0-9])([A-Za-z\u0394\u03c3\u03c6\u03bc\u03b1\u03b2])_(\([^)]*\)|[A-Za-z0-9<]+)"
)


def clean(text: str) -> str:
    """Markdown links to 'text (url)' and backticks removed."""
    text = re.sub(r"\[([^\]]+)\]\((https?://[^)]+)\)", r"\1 (\2)", text)
    return text.replace("`", "")


def add_text(par, text: str, size=BODY_PT, bold=False, italic=False) -> None:
    """Runs with **bold** segments and subscripts such as x_t or h_(t-1)."""
    text = clean(text)
    for i, part in enumerate(re.split(r"\*\*(.+?)\*\*", text)):
        if not part:
            continue
        pos = 0
        for m in SUB.finditer(part):
            if m.start() > pos:
                set_font(par.add_run(part[pos : m.start()]), size, bold or i % 2 == 1, italic)
            set_font(par.add_run(m.group(1)), size, bold or i % 2 == 1, True)
            sub = par.add_run(m.group(2).strip("()"))
            set_font(sub, size, bold or i % 2 == 1, True)
            sub.font.subscript = True
            pos = m.end()
        if pos < len(part):
            set_font(par.add_run(part[pos:]), size, bold or i % 2 == 1, italic)


def add_math(par, text: str, size=12) -> None:
    """Plain Unicode math with _x, _(...) subscripts and ^x, ^(...) superscripts."""
    pos = 0
    for m in re.finditer(r"([_^])(\(([^)]*)\)|[A-Za-z0-9+\-]+)", text):
        if m.start() > pos:
            set_font(par.add_run(text[pos : m.start()]), size, italic=True)
        body = m.group(3) if m.group(3) is not None else m.group(2)
        r = par.add_run(body)
        set_font(r, size, italic=True)
        if m.group(1) == "_":
            r.font.subscript = True
        else:
            r.font.superscript = True
        pos = m.end()
    if pos < len(text):
        set_font(par.add_run(text[pos:]), size, italic=True)


def para(
    doc, text="", size=BODY_PT, bold=False, italic=False, align=None, before=0, after=6, keep=False
):
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.space_before, pf.space_after, pf.line_spacing = Pt(before), Pt(after), LINE_SPACING
    if keep:
        pf.keep_with_next = True
    if align is not None:
        p.alignment = align
    if text:
        add_text(p, text, size, bold, italic)
    return p


LOWER_BETTER = re.compile(r"\b(RMSE|MAE|Norm edit)\b")
HIGHER_BETTER = re.compile(r"(R²|r²|\bNSE\b|Exact|acc\b)")


def with_arrow(h: str) -> str:
    """Mark a metric column header with the better direction, up for higher and down for lower."""
    if LOWER_BETTER.search(h):
        return h + "\u00a0↓"  # no-break space keeps the arrow on the same line
    if HIGHER_BETTER.search(h):
        return h + "\u00a0↑"
    return h


def rank_marks(rows: list[list[str]]) -> dict[tuple[int, int], str]:
    """Best value of each metric column in bold, second best underlined.

    Only columns whose header names a metric with a known direction are ranked. Rows that share
    the first cell of a "Setting" column are ranked together, so each setting is ranked on its own.
    """
    marks: dict[tuple[int, int], str] = {}
    head = rows[0]
    by_setting = head[0].strip().lower() == "setting"
    groups: dict[str, list[int]] = {}
    for i in range(1, len(rows)):
        groups.setdefault(rows[i][0] if by_setting else "", []).append(i)
    for j, h in enumerate(head):
        lower = bool(LOWER_BETTER.search(h))
        if not lower and not HIGHER_BETTER.search(h):
            continue
        for idx in groups.values():
            vals = {}
            for i in idx:
                try:
                    vals[i] = float(rows[i][j].replace(",", ""))
                except (ValueError, IndexError):
                    continue
            order = sorted(set(vals.values()), reverse=not lower)
            for i, v in vals.items():
                if v == order[0]:
                    marks[(i, j)] = "best"
                elif len(order) > 1 and v == order[1]:
                    marks[(i, j)] = "second"
    return marks


def add_table(doc, rows: list[list[str]], width_cm: float = 15.2) -> None:
    n = max(len(r) for r in rows)
    t = doc.add_table(rows=len(rows), cols=n)
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.autofit = False
    size = 9 if n <= 6 else (8 if n <= 9 else 6.5)
    lens = []
    for j in range(n):
        longest = max(len(clean(r[j])) if j < len(r) else 0 for r in rows)
        head = (
            max((len(w) for w in clean(rows[0][j]).split()), default=3) if j < len(rows[0]) else 3
        )
        lens.append(min(max(longest, head + 2, 6) + 2, 34))
    total = sum(lens)
    cm = [width_cm * x / total for x in lens]
    # never break a header word, take the room from the columns that have spare width
    need = [
        (max((len(w) for w in clean(rows[0][j]).split()), default=1) + 1) * size * 0.021 + 0.25
        for j in range(n)
    ]
    short = sum(max(0.0, need[j] - cm[j]) for j in range(n))
    spare = sum(max(0.0, cm[j] - need[j]) for j in range(n))
    if short > 0 and spare > short:
        cm = [
            need[j] if cm[j] < need[j] else cm[j] - (cm[j] - need[j]) * short / spare
            for j in range(n)
        ]
    widths = [Cm(c) for c in cm]
    for j, col in enumerate(t.columns):  # the grid widths decide the layout in Word and LibreOffice
        col.width = widths[j]
    for row in t.rows:
        for j, c in enumerate(row.cells):
            c.width = widths[j]
    num = re.compile(r"[-+0-9.,%±\s/]+")
    numeric = [  # a number column has only numbers in its body cells
        j > 0 and all(num.fullmatch(r[j].strip()) for r in rows[1:] if j < len(r) and r[j].strip())
        for j in range(n)
    ]
    marks = rank_marks(rows)
    for i, row in enumerate(rows):
        for j in range(n):
            cell = t.cell(i, j)
            cell.text = ""
            p = cell.paragraphs[0]
            p.paragraph_format.space_after = Pt(0)
            p.paragraph_format.line_spacing = 1.0
            if len(rows) <= 12 and i < len(rows) - 1:  # keep short tables on one page
                p.paragraph_format.keep_with_next = True
            txt = row[j] if j < len(row) else ""
            if i == 0:
                txt = with_arrow(txt)
            add_text(p, txt, size, bold=(i == 0))
            mark = marks.get((i, j))
            for r in p.runs:
                if mark == "best":
                    r.bold = True
                elif mark == "second":
                    r.underline = True
            cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            if i == 0 or numeric[j]:  # header and number columns centered, text columns left
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            else:
                p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    # repeat the header row on every page
    trPr = t.rows[0]._tr.get_or_add_trPr()
    h = OxmlElement("w:tblHeader")
    h.set(qn("w:val"), "true")
    trPr.append(h)
    para(doc, "", size=6, after=4)


def new_section(doc, landscape: bool) -> None:
    sec = doc.add_section(WD_SECTION.NEW_PAGE)
    w, h = sec.page_width, sec.page_height
    if landscape != (w > h):
        sec.page_width, sec.page_height = h, w
    sec.orientation = WD_ORIENT.LANDSCAPE if landscape else WD_ORIENT.PORTRAIT
    m = Cm(2.0) if landscape else Cm(3.175)
    sec.left_margin = sec.right_margin = m
    sec.top_margin = sec.bottom_margin = Cm(2.0) if landscape else sec.top_margin
    for el in sec._sectPr.findall(qn("w:pgNumType")):  # keep counting pages, do not restart
        sec._sectPr.remove(el)


def parse_table(lines: list[str]) -> list[list[str]]:
    rows = []
    for ln in lines:
        cells = [c.strip() for c in ln.strip().strip("|").split("|")]
        if all(re.fullmatch(r":?-{2,}:?", c) for c in cells if c):
            continue
        rows.append(cells)
    n = max((len(r) for r in rows), default=0)
    rows = [r + [""] * (n - len(r)) for r in rows]
    keep = [
        j for j in range(n) if any(r[j] for r in rows)
    ]  # drop columns that are empty everywhere
    return [[r[j] for j in keep] for r in rows]


def renumber(texts: list[str]) -> list[str]:
    """Number tables and figures 1..N in order of appearance and fix every in-text reference,
    so a section can drop items without leaving gaps."""
    tmap: dict[str, int] = {}
    fmap: dict[str, int] = {}
    for t in texts:
        for ln in t.splitlines():
            m = re.match(r"^TABLE\s+Table\s+(\d+[A-Z]?)\.", ln)
            if m:
                tmap.setdefault(m.group(1), len(tmap) + 1)
            m = re.match(r"^FIG\s+\S+\s*\|\s*Figure\s+(\d+[A-Z]?)\.", ln)
            if m:
                fmap.setdefault(m.group(1), len(fmap) + 1)

    def sub(m: re.Match) -> str:
        kind, num = m.group(1), m.group(2)
        mp = tmap if kind == "Table" else fmap
        if num not in mp:
            print("WARNING reference to a missing", kind, num)
            return m.group(0)
        return f"{kind} {mp[num]}"

    return [re.sub(r"\b(Table|Figure)\s+(\d+[A-Z]?)\b", sub, t) for t in texts]


def render(doc, md: str, figdir: Path) -> None:
    lines = md.splitlines()
    i = 0
    first_part = True
    while i < len(lines):
        ln = lines[i].rstrip()
        if not ln.strip():
            i += 1
            continue
        if ln.startswith("# "):
            txt = ln[2:].strip()
            br = doc.add_paragraph()
            if not first_part:
                br.add_run().add_break(WD_BREAK.PAGE)
            first_part = False
            para(doc, txt, BODY_PT, bold=True, before=6, after=8, keep=True)
        elif ln.startswith("## "):
            txt = ln[3:].strip()
            for k, v in HEADINGS.items():
                if txt.startswith(k):
                    txt = v
            para(doc, txt, BODY_PT, bold=True, before=10, after=6, keep=True)
        elif ln.startswith("#### "):
            para(doc, ln[5:].strip(), 12, bold=True, italic=True, before=6, after=3, keep=True)
        elif ln.startswith("### "):
            para(doc, ln[4:].strip(), BODY_PT, bold=True, before=8, after=4, keep=True)
        elif ln.startswith("EQ "):
            p = para(doc, "", align=WD_ALIGN_PARAGRAPH.CENTER, after=4)
            add_math(p, ln[3:].strip())
        elif ln.startswith("TABLE "):
            cap = ln[6:].strip()
            j = i + 1
            while j < len(lines) and not lines[j].strip():
                j += 1
            tbl = []
            while j < len(lines) and lines[j].lstrip().startswith("|"):
                tbl.append(lines[j])
                j += 1
            rows = parse_table(tbl)
            ncol = max(len(r) for r in rows)
            # wide tables are split into column groups that share the first three columns,
            # so every table fits the portrait text block with no landscape section
            if ncol >= 10:
                chunks = [list(range(3, min(3 + 4, ncol)))]
                while chunks[-1][-1] + 1 < ncol:
                    chunks.append(list(range(chunks[-1][-1] + 1, min(chunks[-1][-1] + 5, ncol))))
                groups = [[0, 1, 2, *c] for c in chunks]
            else:
                groups = [list(range(ncol))]
            for gi, cols in enumerate(groups):
                c = cap
                if len(groups) > 1:
                    c = re.sub(r"^(Table \d+)", rf"\1 (part {gi + 1} of {len(groups)})", cap)
                cp = para(
                    doc, c, 11, italic=True, align=WD_ALIGN_PARAGRAPH.CENTER, before=6, after=3
                )
                cp.paragraph_format.keep_with_next = True
                sub = [[r[k] if k < len(r) else "" for k in cols] for r in rows]
                add_table(doc, sub, 15.2)
            i = j
            continue
        elif ln.startswith("FIG "):
            m = re.match(r"FIG\s+(\S+)\s*\|\s*(.*)", ln)
            fid, cap = m.group(1), m.group(2)
            f, w = FIG[fid]
            land = fid in LANDSCAPE_FIGS
            if land:
                new_section(doc, True)
                w = 23.5
            p = para(doc, "", align=WD_ALIGN_PARAGRAPH.CENTER, before=6, after=2, keep=True)
            p.add_run().add_picture(str(figdir / f), width=Cm(w))
            para(doc, cap, 11, italic=True, align=WD_ALIGN_PARAGRAPH.CENTER, after=8)
            if land:
                new_section(doc, False)
        elif ln.lstrip().startswith("|"):
            tbl = []
            while i < len(lines) and lines[i].lstrip().startswith("|"):
                tbl.append(lines[i])
                i += 1
            add_table(doc, parse_table(tbl))
            continue
        elif ln.strip() in LABELS:
            para(doc, LABELS[ln.strip()], BODY_PT, bold=True, before=4, after=2, keep=True)
        elif ln.startswith("- "):
            p = para(doc, "", after=2)
            p.paragraph_format.left_indent = Cm(0.9)
            p.paragraph_format.first_line_indent = Cm(-0.5)
            add_text(p, "• " + ln[2:].strip())
        elif re.match(r"^\[\d+\]", ln):
            p = para(doc, "", after=3)
            p.paragraph_format.left_indent = Cm(0.9)
            p.paragraph_format.first_line_indent = Cm(-0.9)
            add_text(p, ln.strip())
        else:
            para(doc, ln.strip(), BODY_PT, align=WD_ALIGN_PARAGRAPH.JUSTIFY, after=6)
        i += 1


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--template", default="Final Major Assignment Report 2026.docx")
    ap.add_argument("--src", default="docs/report")
    ap.add_argument("--figures", default="docs/figures")
    ap.add_argument("--out", default="docs/report/DL_Final_Group12_Report.docx")
    ap.add_argument(
        "--topic",
        default="Multi-step electricity load forecasting with a seasonal-residual LSTM encoder-decoder and image-to-sequence recognition of street view house numbers",
    )
    ap.add_argument("--instructor", default="Nguyen Thi Kim Ngan")
    ap.add_argument("--students", default="Duong Ngoc Vu")
    ap.add_argument("--date", default="Hanoi, December 2026")
    a = ap.parse_args()
    doc = docx.Document(a.template)
    body = doc.element.body
    paras = list(doc.paragraphs)
    # cover page. fill topic, instructor, students, date
    logo = Path(a.figures) / "neu_logo.png"
    if logo.exists():  # university logo in the empty paragraph under the faculty name
        paras[2].alignment = WD_ALIGN_PARAGRAPH.CENTER
        paras[2].add_run().add_picture(str(logo), width=Cm(2.6))
    topic = paras[6]
    topic.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = topic.add_run(a.topic)
    set_font(r, 16, bold=True)
    for idx, val in ((7, a.instructor), (8, a.students)):
        paras[idx].paragraph_format.left_indent = Cm(0)  # template indents these lines by 8 cm
        paras[idx].alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = paras[idx].add_run(" " + val)
        set_font(r, 14)
    runs = paras[15].runs
    runs[1].text = a.date
    for r in runs[2:]:
        r.text = ""
    # remove the template body (everything after the cover section break)
    for p in paras[16:]:
        body.remove(p._p)
    for p in paras[9:13]:  # spacer lines so the topic and the logo keep the date inside the frame
        body.remove(p._p)
    body_sec = doc.sections[-1]  # wider text block so wide tables and diagrams fit in portrait
    body_sec.left_margin = body_sec.right_margin = Cm(2.5)
    src, figdir = Path(a.src), Path(a.figures)
    texts = renumber([(src / n).read_text() for n in SECTIONS if n is not None])
    it = iter(texts)
    for name in SECTIONS:
        if name is None:
            para(
                doc,
                "Part 2: Practical Implementation",
                BODY_PT,
                bold=True,
                before=6,
                after=8,
                keep=True,
            )
            continue
        render(doc, next(it), figdir)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    doc.save(a.out)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
