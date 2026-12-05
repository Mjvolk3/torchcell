# experiments/database/scripts/sun2013_release_inventory.py
# [[experiments.database.scripts.sun2013_release_inventory]]
# https://github.com/Mjvolk3/torchcell/tree/main/experiments/database/scripts/sun2013_release_inventory.py
"""Count the Sun 2013 (Mol Cell) cDTA release off the mirrored SI files.

si2.xlsx is Table S2 (one row per condition), si3/si4/si5.txt are Tables S3-S5 (one row
per ORF, CR line endings, 12 columns per strain-vs-wild-type comparison).
"""

import os
import os.path as osp
import re

import openpyxl
from dotenv import load_dotenv

load_dotenv()
SI = osp.join(
    os.environ["DATA_ROOT"], "torchcell-library/sunGlobalAnalysisEukaryotic2013/si"
)

wb = openpyxl.load_workbook(osp.join(SI, "si2.xlsx"), read_only=True)
rows = list(wb.active.iter_rows(values_only=True))
print("S2 conditions:", len(rows) - 1)
for name in ("si3", "si4", "si5"):
    with open(osp.join(SI, f"{name}.txt"), encoding="latin-1", newline="") as fh:
        lines = [x for x in re.split(r"\r\n|\r|\n", fh.read()) if x.strip()]
    header = lines[0].split("\t")
    folds = [c for c in header if c.startswith("fold (real)")]
    print(
        name,
        "orf rows:",
        len(lines) - 1,
        "columns:",
        len(header),
        "comparisons:",
        len(folds),
    )
