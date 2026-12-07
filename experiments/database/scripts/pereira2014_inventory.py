"""G3 inventory for Pereira 2014 (wheat-straw hydrolysate): per-record rows in SI Tables S1 and S2.

Run: python experiments/database/scripts/pereira2014_inventory.py
A record row is a row whose column K holds a susceptibility level ('-' or '--').
"""
import collections
import hashlib
import os.path as osp
import warnings

import openpyxl
from dotenv import load_dotenv
import os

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
