"""G3 inventory for Pereira 2014 (wheat-straw hydrolysate): per-record rows in SI Tables S1 and S2,
and the per-mutant cells of the paper's Table 1.

Run: python experiments/database/scripts/pereira2014_inventory.py
A record row is a row whose column K holds a susceptibility level ('-' or '--'). A Table 1
record is one WSH or SH cell ('-', '--' or '(n.i)') of a four-cell row of the one
<table> in the mirrored paper.md.
"""
import collections
import hashlib
import os.path as osp
import warnings

import openpyxl
from dotenv import load_dotenv
import os
import re

load_dotenv()
KEY = "pereiraGenomewideScreeningSaccharomyces2014"
SI = osp.join(os.environ["DATA_ROOT"], "torchcell-library", KEY, "si")

warnings.simplefilter("ignore")
for name in ("si1.xlsx", "si2.xlsx"):
    path = osp.join(SI, name)
    ws = openpyxl.load_workbook(path).active
    rows = []
    for r in ws.iter_rows(min_row=8):
        a, k = r[0].value, r[10].value
        if a is not None and k is not None:
            rows.append((str(a).strip(), str(k).strip()))
    genes = collections.Counter(g for g, _ in rows)
    print(name, hashlib.sha256(open(path, "rb").read()).hexdigest())
    print("  record rows:", len(rows), "levels:", dict(collections.Counter(k for _, k in rows)))
    print("  distinct genes:", len(genes), "repeated:", {g: c for g, c in genes.items() if c > 1})

paper = osp.join(os.environ["DATA_ROOT"], "torchcell-library", KEY, "paper.md")
text = open(paper, encoding="utf-8").read()
cells = [
    re.findall(r"<td[^>]*>(.*?)</td>", row)
    for row in re.findall(r"<tr>(.*?)</tr>", text)
]
genes = [c for c in cells[1:] if len(c) == 4]
calls = collections.Counter(c[i].strip() for c in genes for i in (2, 3))
print("paper.md", hashlib.sha256(open(paper, "rb").read()).hexdigest())
print("  Table 1 mutant rows:", len(genes), "cells:", 2 * len(genes), "calls:", dict(calls))
