# experiments/database/scripts/kofoed2015_table_s4_alignment.py
"""Row-alignment check of Kofoed 2015 Table S4 (si7.xls, barcode microarray).

Table S4 carries a scrapate block (Gene, Downtag control, Uptag control) and a
competitive-growth block (Gene, Tag, then Ctrl Avg / Exp Avg / STDEV CTRL /
STDEV Exp for 37C, 34C, 30c, 25c). Each tag's scrapate intensity is an
independent reading of the same barcode, so it should correlate with that
row's control and experiment intensities at every temperature. This script
prints the Pearson correlation of log2(x + 1) between the scrapate value the
row's (Gene, Tag) label names and each competitive-growth column, the
correlation between temperature blocks, and the share of rows above the
paper's intensity cutoff of 100 in each control column.

Run: python experiments/database/scripts/kofoed2015_table_s4_alignment.py
"""

import os
import os.path as osp
import sys

import numpy as np
import xlrd
from dotenv import load_dotenv

load_dotenv()

SI7 = osp.join(
    os.environ["DATA_ROOT"],
    "torchcell-library/kofoedUpdatedCollectionSequence2015/si/si7.xls",
)
TEMPS = ("37C", "34C", "30c", "25c")


def corr(x: np.ndarray, y: np.ndarray) -> float:
    return float(np.corrcoef(x, y)[0, 1])


def main() -> int:
    sheet = xlrd.open_workbook(SI7).sheet_by_index(0)
    rows = [sheet.row_values(r) for r in range(5, sheet.nrows)]
    scrapate = {r[0]: (r[1], r[2]) for r in rows if r[0] != ""}
    growth = [r[4:] for r in rows if r[4] != ""]
    values = np.log2(np.array([r[2:] for r in growth], dtype=float) + 1.0)
    raw = np.array([r[2:] for r in growth], dtype=float)
    keep, scr = [], []
    for i, r in enumerate(growth):
        v = scrapate.get(r[0], ("N/A", "N/A"))[0 if r[1] == "downtag" else 1]
        if isinstance(v, float):
            keep.append(i)
            scr.append(np.log2(v + 1.0))
    s = np.array(scr)
    print(f"competitive-growth rows: {len(growth)}; with a scrapate value: {len(s)}")
    print("block  r(scrapate,Ctrl)  r(scrapate,Exp)  r(Ctrl,Exp)  share Ctrl>100")
    for k, t in enumerate(TEMPS):
        c, e = values[:, 4 * k], values[:, 4 * k + 1]
        print(
            f"{t:5s}  {corr(s, c[keep]):16.3f}  {corr(s, e[keep]):15.3f}  "
            f"{corr(c, e):11.3f}  {float((raw[:, 4 * k] > 100).mean()):14.3f}"
        )
    print("r(Ctrl, Ctrl) between blocks:")
    for a in range(4):
        for b in range(a + 1, 4):
            r = corr(values[:, 4 * a], values[:, 4 * b])
            print(f"  {TEMPS[a]} vs {TEMPS[b]}: {r:.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
