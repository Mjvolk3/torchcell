# experiments/database/scripts/diss2018_g3_inventory.py
"""G3 inventory for Diss and Lehner 2018 (dissGeneticLandscapePhysical2018): data rows per SI table."""
import os.path as osp
import sys
import openpyxl

LIB = "/scratch/projects/torchcell-scratch/torchcell-library/dissGeneticLandscapePhysical2018/si"
TABLES = {"si1.xlsx": "table1.txt", "si3.xlsx": "Table3.txt", "si4.xlsx": "Table4.txt"}


def main() -> None:
    total = 0
    for f, sheet in TABLES.items():
        wb = openpyxl.load_workbook(osp.join(LIB, f), read_only=True)
        rows = wb[sheet].iter_rows(values_only=True)
        header = next(rows)
        n = sum(1 for r in rows if any(c is not None for c in r))
        total += n
        print(f, sheet, "data rows", n, "header", list(header)[:12])
    print("total data rows", total)


if __name__ == "__main__":
    sys.exit(main())
