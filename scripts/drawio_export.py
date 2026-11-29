# pyright: basic, reportMissingImports=false, reportAttributeAccessIssue=false, reportOptionalMemberAccess=false
"""Render a .drawio file with the local draw.io viewer (127.0.0.1:8093) in headless Chromium and print it to a one-page vector PDF.

Usage  python scripts/drawio_export.py in.drawio out.pdf   (needs playwright and the local draw.io container)"""

import html
import json
import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

src, out = Path(sys.argv[1]), Path(sys.argv[2])
base = "http://127.0.0.1:8093"
xml = src.read_text()
cfg = {
    "highlight": "#0000ff",
    "nav": False,
    "resize": False,
    "toolbar": "",
    "xml": xml,
    "border": 10,
}
page_html = f"""<!doctype html><html><head><meta charset="utf-8"><style>html,body{{margin:0;background:#fff}}</style></head>
<body><div class="mxgraph" data-mxgraph="{html.escape(json.dumps(cfg))}"></div>
<script src="{base}/js/viewer-static.min.js"></script></body></html>"""
tmp = out.with_suffix(".viewer.html")
tmp.write_text(page_html)
with sync_playwright() as p:
    b = p.chromium.launch()
    pg = b.new_page()
    pg.goto(f"file://{tmp.resolve()}")
    pg.wait_for_selector("svg", timeout=20000)
    pg.wait_for_timeout(800)
    box = pg.evaluate(
        "(() => { const s = document.querySelector('.mxgraph svg'); const r = s.getBoundingClientRect(); return [r.width, r.height]; })()"
    )
    w, h = box
    pg.pdf(
        path=str(out),
        width=f"{w + 20}px",
        height=f"{h + 20}px",
        print_background=True,
        page_ranges="1",
    )
    b.close()
tmp.unlink()
print("wrote", out, "size", out.stat().st_size, "diagram px", box)
