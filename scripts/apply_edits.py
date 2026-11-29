"""Apply 'EDIT <file> | FIND: <text> | REPLACE: <text>' lines (reviewer output) to docs/report/*.md.

Usage  python scripts/apply_edits.py edits.md [--dry]
Prints applied, missing and ambiguous edits. A FIND text must occur exactly once."""

import re
import sys
from pathlib import Path

root = Path("docs/report")
dry = "--dry" in sys.argv
ok = miss = amb = 0
for ln in Path(sys.argv[1]).read_text().splitlines():
    m = re.match(r"^\s*`?EDIT\s+(\S+)\s*\|\s*FIND:\s*(.*?)\s*\|\s*REPLACE:\s*(.*?)`?\s*$", ln)
    if not m:
        continue
    name, find, rep = m.group(1).strip("`"), m.group(2), m.group(3)
    f = root / name
    if not f.exists():
        print("NOFILE", name)
        continue
    txt = f.read_text()
    n = txt.count(find)
    if n == 0:
        miss += 1
        print("MISSING", name, "|", find[:90])
    elif n > 1:
        amb += 1
        print("AMBIGUOUS", n, name, "|", find[:90])
    else:
        ok += 1
        if not dry:
            f.write_text(txt.replace(find, rep, 1))
print(f"applied {ok}, missing {miss}, ambiguous {amb}")
