"""G3 inventory of the Decourty 2021 SI zip: one row per worksheet, plus the S5 value count.

Usage: python experiments/database/scripts/decourty2021_release_inventory.py <si1_extract_dir>
The zip is extracted by the caller into a fresh directory; this reads S2 and S5 only.
"""

import os
import os.path as osp
import sys

import openpyxl


def main(root: str) -> None:
    for f in sorted(x for x in os.listdir(root) if x.endswith(".xlsx")):
        wb = openpyxl.load_workbook(osp.join(root, f), read_only=True)
        for ws in wb.worksheets:
            print(f, ws.title, ws.max_row, ws.max_column)
    wb = openpyxl.load_workbook(osp.join(root, "S5_Table.xlsx"), read_only=True)
    rows = list(wb["table"].iter_rows(values_only=True))
    cells = [v for r in rows[1:] for v in r[4:]]
    missing = sum(v is None or v in ("", "NA") for v in cells)
    print("S5 targets", len(rows) - 1, "screens", len(rows[0]) - 4)
    print("S5 cells", len(cells), "missing", missing, "numeric", len(cells) - missing)
    wb = openpyxl.load_workbook(osp.join(root, "S2_Table.xlsx"), read_only=True)
    print(
        "S2 replicate screens", len(list(wb["table"].iter_rows(values_only=True))) - 1
    )


if __name__ == "__main__":
    main(sys.argv[1])
