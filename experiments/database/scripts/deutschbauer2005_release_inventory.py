"""G3 inventory of the Deutschbauer 2005 web supplement (OrfGeneData.txt, TagData.txt).

usage: python deutschbauer2005_release_inventory.py <dir holding OrfGeneData.txt and TagData.txt>
Counts released rows and per-column non-ND values, with sha256 of each file.
"""
import csv
import hashlib
import sys
from pathlib import Path

d = Path(sys.argv[1])
for name, cols in (
    ("OrfGeneData.txt", ["het_ypd_A", "het_ypd_B", "HET_AV", "hom_ypd_C", "hom_ypd_D", "HOM_AV", "het_mm_B", "hom_mm_D"]),
    ("TagData.txt", ["ypd_HET_poolA_fit", "ypd_HET_poolB_fit", "ypd_HOM_poolC_fit", "ypd_HOM_poolD_fit", "mm_HET_poolB_fit", "mm_HOM_poolD_fit"]),
):
    p = d / name
    print(name, hashlib.sha256(p.read_bytes()).hexdigest())
    rows = list(csv.DictReader(p.open(encoding="latin-1"), delimiter="\t"))
    print(" rows", len(rows))
    for c in cols:
        print(" ", c, "non-ND", sum(1 for r in rows if r[c].strip() not in ("ND", "")))
