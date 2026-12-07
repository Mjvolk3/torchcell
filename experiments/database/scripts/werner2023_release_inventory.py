# experiments/database/scripts/werner2023_release_inventory.py
"""G3 inventory of Werner 2023 (doi 10.1126/sciadv.adj0053) data S1.

Counts, per worksheet of ``adj0053_Data_S1.xlsx`` (member of ``si/si2.zip`` in the
library mirror), the sampled rows (a strain is named and a time is stated) and the
rows that carry a numeric beta-ketoadipate measurement. Reads the workbook from the
zip in memory; nothing is extracted.
"""
import io
import json
import sys
import zipfile
from pathlib import Path

import openpyxl

KEY = "wernerLigninConversionVketoadipic2023"
SHEETS = {
    # sheet: (strain col name, time col name, BKA col name)
    "CJ263 p-coumarate": ("Strain", "Time (h)", "Beta-keto-adipate"),
    "AW299 and AW311 p-coumarate": ("Strain", "Time (h)", "B-keto-adipate"),
    "CJ263, AW299 and AW311 ferulate": ("Strain", "Time (h)", "Beta-keto-adipate"),
    "AW299 and AW311 mixed feed": ("Strain", "Time (h)", "Beta-keto-adipate"),
    "AW299 lignin": ("Strain", "Time (h)", "Beta-ketoadipate, measured in solution (g/L)"),
}


def num(x: object) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def main(data_root: str) -> dict:
    zpath = Path(data_root) / "torchcell-library" / KEY / "si" / "si2.zip"
    with zipfile.ZipFile(zpath) as z:
        wb = openpyxl.load_workbook(
            io.BytesIO(z.read("adj0053_Data_S1.xlsx")), read_only=True, data_only=True
        )
    out: dict = {}
    for name, (scol, tcol, bcol) in SHEETS.items():
        rows = list(wb[name].iter_rows(values_only=True))
        h = next(i for i, r in enumerate(rows) if scol in r and tcol in r)
        hdr = list(rows[h])
        si, ti, bi = hdr.index(scol), hdr.index(tcol), hdr.index(bcol)
        body = rows[h + 1 :]
        sampled = [r for r in body if r[si] and num(r[ti])]
        out[name] = {
            "sampled_rows": len(sampled),
            "bka_numeric_rows": sum(num(r[bi]) for r in sampled),
        }
    # shake flasks: two header rows; BKA is the sixth sub-column of (mM)
    rows = list(wb["Shake flasks"].iter_rows(values_only=True))
    body = rows[2:]
    sampled = [r for r in body if r[0] and num(r[3])]
    out["Shake flasks"] = {
        "sampled_rows": len(sampled),
        "bka_numeric_rows": sum(num(r[10]) for r in sampled),
    }
    out["total_sampled_rows"] = sum(v["sampled_rows"] for v in out.values())
    out["total_bka_numeric_rows"] = sum(
        v["bka_numeric_rows"] for k, v in out.items() if isinstance(v, dict)
    )
    return out


if __name__ == "__main__":
    print(json.dumps(main(sys.argv[1]), indent=1))
