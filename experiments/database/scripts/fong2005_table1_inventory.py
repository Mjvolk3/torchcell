# experiments/database/scripts/fong2005_table1_inventory.py
"""G3 inventory for Fong 2005: Table I of the article is the only per-strain release.

Reads the sha256-pinned OCR text (paper.md) of fongSilicoDesignAdaptive2005c, checks the
hash against the mirror manifest, counts Table I's rows and prints them.
"""

import hashlib
import json
import os.path as osp
import re

from dotenv import load_dotenv

load_dotenv()
KEY = "fongSilicoDesignAdaptive2005c"
root = osp.join(osp.expandvars("$DATA_ROOT"), "torchcell-library", KEY)
text = open(osp.join(root, "paper.md")).read()
sha = hashlib.sha256(text.encode()).hexdigest()
pinned = {f["path"]: f["sha256"] for f in json.load(open(osp.join(root, "manifest.json")))["files"]}
assert sha == pinned["paper.md"], (sha, pinned["paper.md"])
rows = [
    [c.strip() for c in ln.strip().strip("|").split("|")]
    for ln in text.splitlines()
    if re.match(r"\| (Unevolved wild-type|pta-)", ln)
]
assert all(len(r) == 7 for r in rows)
evolved = [r for r in rows if r[0].startswith("pta-")]
print(f"paper.md sha256 {sha}")
print(f"Table I rows: {len(rows)} (evolved {len(evolved)}, wild-type {len(rows) - len(evolved)})")
for r in rows:
    print(r)
