#!/usr/bin/env python
# experiments/database/scripts/sharifpoor2012_inventory.py
# [[experiments.database.scripts.sharifpoor2012_inventory]]
# https://github.com/Mjvolk3/torchcell/tree/main/experiments/database/scripts/sharifpoor2012_inventory.py
r"""G3 inventory of the Sharifpoor 2012 supplement (si/si3.xlsx).

Reads, read-only, the mirrored workbook and prints, per sheet, the released data-row
count (rows with a non-empty first cell after the header row) and the sha256 of the file.

Run from the repo root: python -I experiments/database/scripts/sharifpoor2012_inventory.py
"""
import hashlib
import os
import os.path as osp

import openpyxl
from dotenv import load_dotenv

load_dotenv()
KEY = "sharifpoorFunctionalWiringYeast2012"
HEADER_FIRST = {
    "Table S3-SDL dataset": "Kinase (ORF)",
    "Table S4-SDL confirmed": "Kinase (ORF)",
    "Table S5-GS": "Gene Name",
    "Table S7-SGA dataset": "Query ORF",
    "Table S1-List of yeast kinases": "Kinase (ORF)",
}


def main() -> None:
    path = osp.join(os.environ["DATA_ROOT"], "torchcell-library", KEY, "si", "si3.xlsx")
    with open(path, "rb") as f:
        print("sha256", hashlib.sha256(f.read()).hexdigest())
    wb = openpyxl.load_workbook(path, read_only=True)
    for ws in wb:
        rows = [r for r in ws.iter_rows(values_only=True) if r and r[0] not in (None, "")]
        first = HEADER_FIRST.get(ws.title)
        n = None
        if first is not None:
            idx = [i for i, r in enumerate(rows) if str(r[0]).strip() == first]
            n = len(rows) - idx[0] - 1 if idx else None
        print(f"{ws.title!r}: non-empty-first-cell rows={len(rows)} data_rows={n}")


if __name__ == "__main__":
    main()
