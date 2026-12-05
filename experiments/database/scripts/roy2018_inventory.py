# experiments/database/scripts/roy2018_inventory.py
"""G3 inventory of the Roy 2018 (MAGESTIC) release: counts rows in the mirrored SI."""
import os.path as osp

import openpyxl

LIB = "/scratch/projects/torchcell-scratch/torchcell-library/royMultiplexedPrecisionGenome2018/si"

if __name__ == "__main__":
    wb = openpyxl.load_workbook(osp.join(LIB, "si3.xlsx"), read_only=True)
    for ws in wb:
        print(ws.title, ws.max_row, ws.max_column)
    with open(osp.join(LIB, "si2.md")) as f:
        t1 = [x for x in f if x.startswith("| ") and "| yKR" in x]
    print("si2 Supplementary Table 1 plate rows:", len(t1))
