# experiments/database/scripts/newman2006_release_inventory.py
"""G3 inventory of the Newman 2006 release (Nature 441:840, doi 10.1038/nature04785).

Counts rows and per-record values in the two .xls supplements (si3 = Supplementary
Table S1, si4 = Supplementary Table S2) straight from the mirror files.
Usage: python experiments/database/scripts/newman2006_release_inventory.py [DATA_ROOT]
"""

import hashlib
import os
import sys

import pandas as pd

root = sys.argv[1] if len(sys.argv) > 1 else os.environ["DATA_ROOT"]
si = os.path.join(root, "torchcell-library", "newmanSinglecellProteomicAnalysis2006", "si")


def sha(path: str) -> str:
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


s1 = pd.read_excel(os.path.join(si, "si3.xls"), header=None, skiprows=4)
s2 = pd.read_excel(os.path.join(si, "si4.xls"), header=None, skiprows=4)
print("si3.xls", sha(os.path.join(si, "si3.xls")))
print("S1 rows (ORFs)", len(s1), "unique", s1[0].nunique())
cols = {3: "abundance YEPD", 5: "abundance SD", 23: "CV YEPD", 25: "CV SD"}
for c, n in cols.items():
    print(f"  {n}: {int(s1[c].notna().sum())} values")
print("si4.xls", sha(os.path.join(si, "si4.xls")))
print("S2 rows (ORFs)", len(s2), "GFP log2 ratios", int(s2[1].notna().sum()),
      "mRNA log2 ratios", int(s2[2].notna().sum()))
