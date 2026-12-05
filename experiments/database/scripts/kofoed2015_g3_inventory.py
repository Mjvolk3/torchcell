# experiments/database/scripts/kofoed2015_g3_inventory.py
"""G3 inventory of the Kofoed 2015 supplement (G3 10.1534/g3.115.019174).

Counts data rows per SI table. si4..si9 are Tables S1..S6 (si1.html index).
Run: python experiments/database/scripts/kofoed2015_g3_inventory.py
"""
import os.path as osp
import sys

import xlrd
from dotenv import load_dotenv

load_dotenv()
import os

SI = osp.join(
    os.environ["DATA_ROOT"],
    "torchcell-library/kofoedUpdatedCollectionSequence2015/si",
)


def sheet(n: int) -> xlrd.sheet.Sheet:
    return xlrd.open_workbook(osp.join(SI, f"si{n}.xls")).sheet_by_index(0)


def main() -> int:
    s1 = sheet(4)
    n_s1 = sum(1 for r in range(4, s1.nrows) if s1.cell_value(r, 0) not in ("", "BLANK"))
    s3 = sheet(6)
    n_s3 = s3.nrows - 3
    s4 = sheet(7)
    rows = [s4.row_values(r) for r in range(5, s4.nrows)]
    n_scrapate = sum(1 for r in rows if r[0])
    n_tag = sum(1 for r in rows if r[4])
    s5 = sheet(8)
    n_s5 = sum(1 for r in range(3, s5.nrows) if s5.cell_value(r, 0))
    print(f"S1 plate map: {n_s1} allele rows")
    print(f"S3 sequence variants: {n_s3} rows, {len({s3.cell_value(r, 0) for r in range(3, s3.nrows)})} genes")
    print(f"S4 scrapate rows: {n_scrapate}; competitive growth gene-tag rows: {n_tag} x 4 temps (37,34,30,25C) = {4 * n_tag} measurements")
    print(f"S5 P-body rows (significant alleles only): {n_s5}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
