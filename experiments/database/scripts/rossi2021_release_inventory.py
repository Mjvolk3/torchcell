# experiments/database/scripts/rossi2021_release_inventory.py
"""Count the Rossi 2021 GSE147927 sample list (si7.xlsx, sheet GEO_GPL19756_GSE147927)."""
import collections
import os.path as osp
import sys

import openpyxl

path = sys.argv[1] if len(sys.argv) > 1 else osp.join(
    "/scratch/projects/torchcell-scratch/torchcell-library",
    "rossiHighresolutionProteinArchitecture2021/si/si7.xlsx",
)
ws = openpyxl.load_workbook(path, read_only=True, data_only=True)["GEO_GPL19756_GSE147927"]
rows = [r for r in ws.iter_rows(min_row=2, values_only=True) if r[1]]
print("samples", len(rows))
print("assays", dict(collections.Counter(r[0] for r in rows)))
print("targets", len({r[5] for r in rows}))
