"""G3 inventory for flynnComprehensiveFitnessMaps2020: count released selection coefficients.

Usage: python -I experiments/database/scripts/flynn2020_inventory.py
"""
import os.path as osp
import openpyxl

SI = "/scratch/projects/torchcell-scratch/torchcell-library/flynnComprehensiveFitnessMaps2020/si"


def count(fname: str) -> dict:
    ws = openpyxl.load_workbook(osp.join(SI, fname), read_only=True)["Selection coefficients"]
    rows = list(ws.iter_rows(min_row=2, max_col=8, values_only=True))
    rows = [r for r in rows if r[0] is not None]
    cols = {}
    for j in range(3, 8):
        n = sum(1 for r in rows if isinstance(r[j], (int, float)))
        if n:
            cols[j] = n
    return {"rows": len(rows), "numeric_s_per_col": cols}


if __name__ == "__main__":
    for f in ("si1.xlsx", "si3.xlsx"):
        print(f, count(f))
