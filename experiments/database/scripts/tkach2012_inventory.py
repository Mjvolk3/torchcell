# experiments/database/scripts/tkach2012_inventory.py
"""G3 inventory for Tkach 2012 (ncb2549): count released rows in the SI workbooks."""

import os.path as osp

import xlrd

LIB = "/scratch/projects/torchcell-scratch/torchcell-library/tkachDissectingDNADamage2012/si"


def orf_rows(path: str, sheet: str) -> int:
    s = xlrd.open_workbook(osp.join(LIB, path)).sheet_by_name(sheet)
    return sum(1 for r in range(s.nrows) if str(s.cell_value(r, 0)).startswith("Y"))


if __name__ == "__main__":
    print("S1 abundance ORFs (control/MMS/HU medians, log2 ratios):", orf_rows("si2.xls", "Abundance Measurements"))
    print("S2 localization-scored ORFs (control/MMS/HU calls):", orf_rows("si3.xls", "Localization scoring"))
