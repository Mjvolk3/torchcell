# experiments/database/scripts/sun2013_table_identity.py
# [[experiments.database.scripts.sun2013_table_identity]]
# https://github.com/Mjvolk3/torchcell/tree/main/experiments/database/scripts/sun2013_table_identity.py
"""Measure which quantity each of Sun 2013 Tables S3 to S5 holds.

The legends of Tables S3 to S5 are not in the mirror (the publisher page answers 403),
so the assignment the loader uses is measured from the pinned files, two ways:

1. Table S2 defines its columns in its own notes and gives one global fold per
   comparison. For each per-ORF table, the median over ORFs of ``fold (real)`` is
   compared with every Table S2 fold column, over the 46 deletion comparisons, and the
   mean absolute difference per column is printed (smallest first).
2. Per ORF and per sample column, ``a = -ln(1 - S4/S3) / 6 - S5`` is computed; if S3
   is the total level, S4 the labeled level and S5 the degradation rate per minute
   under a 6 min pulse, ``a`` is one constant per column (the dilution by growth), so
   its 10th to 90th percentile spread is printed for three columns.
"""

import math
import os
import os.path as osp
import statistics

import openpyxl
from dotenv import load_dotenv

from torchcell.datasets.scerevisiae import sun2013 as m

load_dotenv()
RAW = osp.join(os.environ["DATA_ROOT"], m.RAW_DIR_REL)

workbook = openpyxl.load_workbook(osp.join(RAW, m.S2_RELPATH), read_only=True)
s2_rows = list(workbook.active.iter_rows(values_only=True))
print("Table S2 notes:", [row[16] for row in s2_rows if row[16]])
fold_columns = [c for c in m.S2_HEADER[2:] if not c.endswith(".sd")]
deletions = [c for c in m.DESIGN if c.kind == "deletion"]

tables = {}
for relpath, quantity in m.TABLE_QUANTITY.items():
    _, blocks = m.read_table(osp.join(RAW, relpath), relpath)
    tables[quantity] = blocks
    difference = dict.fromkeys(fold_columns, 0.0)
    for comparison in deletions:
        median = statistics.median(
            blocks[comparison.index].contrast["fold_change"].values()
        )
        row = s2_rows[comparison.index + 1]
        for column in fold_columns:
            difference[column] += abs(row[m.S2_HEADER.index(column)] - median) / len(
                deletions
            )
    ranked = sorted(difference.items(), key=lambda item: item[1])
    print(relpath, "->", quantity, [(c, round(d, 4)) for c, d in ranked[:3]])

for index, side in ((0, "sample"), (0, "reference"), (46, "sample")):
    total = getattr(tables["total_level"][index], side).center
    labeled = getattr(tables["labeled_level"][index], side).center
    rate = getattr(tables["mrna_degradation_rate"][index], side).center
    a = sorted(
        -math.log(1 - labeled[orf] / total[orf]) / 6 - rate[orf]
        for orf in rate
        if labeled[orf] < total[orf]
    )
    print(
        m.DESIGN[index].condition,
        side,
        f"n={len(a)} a: p10={a[len(a) // 10]:.5f} "
        f"median={statistics.median(a):.5f} p90={a[9 * len(a) // 10]:.5f}",
    )
