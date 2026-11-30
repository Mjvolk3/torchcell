# experiments/database/scripts/momen_roknabadi2020_inventory.py
"""Inventory of the Momen-Roknabadi 2020 release (gate G3): rows per released SI table.

Reads the mirrored SI under the library key and prints released row counts, the
columns of the per-gRNA frequency table and the per-sheet shapes of the gene tables.
"""

import csv
import os
import os.path as osp
import sys

import pandas as pd
from dotenv import load_dotenv

KEY = "momen-roknabadiInducibleCRISPRInterference2020"


def main() -> None:
    load_dotenv()
    si = osp.join(os.environ["DATA_ROOT"], "torchcell-library", KEY, "si")
    for name in ["si5.csv", "si6.csv", "si7.csv", "si9.csv", "si10.csv"]:
        with open(osp.join(si, name), newline="", encoding="utf-8-sig") as fh:
            rows = list(csv.reader(fh))
        print(f"{name}: {len(rows) - 1} data rows, {len(rows[0])} columns")
        if name == "si7.csv":
            print("  columns:", rows[0][1:])
    for name in ["si4.xlsx", "si8.xls"]:
        for sheet, df in pd.read_excel(osp.join(si, name), sheet_name=None).items():
            print(f"{name} [{sheet}]: {df.shape[0]} rows x {df.shape[1]} columns")
    sys.exit(0)


if __name__ == "__main__":
    main()
