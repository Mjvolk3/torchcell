# experiments/database/scripts/dutta2026_release_inventory.py
"""G3 inventory of the Dutta 2026 release: which SI sheet holds which records.

Reads si/si3.xlsx of the literature mirror (Supplementary data 1-12) and prints,
as JSON, the per-record sheets: data 2 (proof-of-concept, 16 compounds) and data 6A
(633-compound NPDepo screen), with row, strain, compound and condition counts, and the
compound names of data 4 (written to the path given as the optional argument).
"""

import json
import os.path as osp
import sys
from collections import Counter

import openpyxl
from dotenv import load_dotenv

load_dotenv()
KEY = "duttaPopulationscaleChemicalResponse2026"
XLSX = osp.join(osp.expandvars("$DATA_ROOT"), "torchcell-library", KEY, "si", "si3.xlsx")


def rows(ws, header_row_text):
    it = ws.iter_rows(values_only=True)
    for r in it:
        if header_row_text in r:
            header = list(r)
            start = header.index(header_row_text)
            header = header[start:]
            break
    else:
        raise ValueError(f"no header starting {header_row_text!r} in {ws.title}")
    for r in it:
        r = r[start:]
        if any(c is not None for c in r):
            yield dict(zip(header, r))


def main() -> None:
    wb = openpyxl.load_workbook(XLSX, read_only=True)
    out: dict = {"file": XLSX}
    d2 = list(rows(wb["Supplementary data 2"], "strain"))
    out["data2"] = {
        "rows": len(d2),
        "strains": len({r["strain"] for r in d2}),
        "conditions": len({r["condition"] for r in d2}),
        "compounds": len({r["compound"] for r in d2}),
        "null_log2fc": sum(r["log2fc"] is None for r in d2),
        "categories": dict(Counter(r["category"] for r in d2)),
    }
    d6 = list(rows(wb["Supplementary data 6"], "sub_lib"))
    d6 = [r for r in d6 if r["strain"] is not None]
    out["data6A"] = {
        "rows": len(d6),
        "strains": len({r["strain"] for r in d6}),
        "compounds": len({r["compound"] for r in d6}),
        "comp_ids": len({r["comp_id"] for r in d6}),
        "null_fitness": sum(r["Fitness value"] is None for r in d6),
        "exact_zero": sum(r["Fitness value"] == 0 for r in d6),
        "duplicate_strain_comp_id": sum(
            v > 1 for v in Counter((r["strain"], r["comp_id"]) for r in d6).values()
        ),
    }
    d4 = list(rows(wb["Supplementary data 4"], "Well"))
    names = [r["Name"] for r in d4 if r["Name"]]
    out["data4"] = {"rows": len(d4), "names": len(names), "unique": len(set(names))}
    d1 = list(rows(wb["Supplementary data 1"], "Strain_id"))
    out["data1"] = {"rows": len([r for r in d1 if r["Strain_id"]])}
    print(json.dumps(out, indent=1))
    if len(sys.argv) > 1:
        with open(sys.argv[1], "w") as f:
            f.write("\n".join(sorted(set(names))))


if __name__ == "__main__":
    main()
