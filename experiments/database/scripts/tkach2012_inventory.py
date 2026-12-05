# experiments/database/scripts/tkach2012_inventory.py
"""G3 inventory for Tkach 2012 (ncb2549): count released rows in the SI workbooks."""

import os.path as osp

import xlrd

LIB = "/scratch/projects/torchcell-scratch/torchcell-library/tkachDissectingDNADamage2012/si"


def orf_rows(path: str, sheet: str) -> int:
    s = xlrd.open_workbook(osp.join(LIB, path)).sheet_by_name(sheet)
    return sum(1 for r in range(s.nrows) if str(s.cell_value(r, 0)).startswith("Y"))


def s1_cells() -> dict[str, dict[str, int]]:
    """Table S1 numeric and ``NA`` cells per value column (the loader's two stores)."""
    s = xlrd.open_workbook(osp.join(LIB, "si2.xls")).sheet_by_name("Abundance Measurements")
    columns = {"Control": 2, "MMS": 4, "MMS ratio log2": 5, "HU": 7, "HU ratio log2": 8}
    counts: dict[str, dict[str, int]] = {}
    for name, col in columns.items():
        cells = [s.cell(r, col) for r in range(4, s.nrows)]
        counts[name] = {
            "number": sum(c.ctype == xlrd.XL_CELL_NUMBER for c in cells),
            "NA": sum(c.value == "NA" for c in cells),
        }
    return counts


def s2_localization_calls() -> dict[str, int]:
    """Table S2 non-empty localization descriptions per condition (held out)."""
    s = xlrd.open_workbook(osp.join(LIB, "si3.xls")).sheet_by_name("Localization scoring")
    columns = {"Control Localization": 5, "MMS Localization": 6, "HU Localization": 7}
    return {
        name: sum(1 for r in range(4, s.nrows) if str(s.cell_value(r, col)).strip())
        for name, col in columns.items()
    }


def s8_sga_rows() -> int:
    """Table S8 CMR1 (YDL156W) negative-interaction rows with an SGA score (held out)."""
    s = xlrd.open_workbook(osp.join(LIB, "si9.xls")).sheet_by_index(0)
    return sum(1 for r in range(4, s.nrows) if s.cell(r, 6).ctype == xlrd.XL_CELL_NUMBER)


if __name__ == "__main__":
    print("S1 abundance ORFs (control/MMS/HU medians, log2 ratios):", orf_rows("si2.xls", "Abundance Measurements"))
    print("S2 localization-scored ORFs (control/MMS/HU calls):", orf_rows("si3.xls", "Localization scoring"))
    cells = s1_cells()
    print("S1 cells per column:", cells)
    print("S1 abundance numbers:", sum(cells[c]["number"] for c in ("Control", "MMS", "HU")))
    print("S1 log2 ratio numbers:", sum(cells[c]["number"] for c in ("MMS ratio log2", "HU ratio log2")))
    calls = s2_localization_calls()
    print("S2 localization calls (not stored):", calls, "total", sum(calls.values()))
    print("S8 CMR1 SGA rows (not stored):", s8_sga_rows())
