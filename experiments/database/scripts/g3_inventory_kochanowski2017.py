# experiments/database/scripts/g3_inventory_kochanowski2017.py
"""G3 inventory for Kochanowski 2017 (MSB 13:903): counts per-record cells in the EV tables.

Reads the mirrored supplementary workbooks (si4 = Table EV3, si7 = Table EV6) and prints
the number of released promoter-activity and metabolite-concentration values.
Usage: python experiments/database/scripts/g3_inventory_kochanowski2017.py
"""

import os
import os.path as osp

import openpyxl
from dotenv import load_dotenv

load_dotenv()
KEY = "kochanowskiFewRegulatoryMetabolites2017"
SI = osp.join(os.environ["DATA_ROOT"], "torchcell-library", KEY, "si")


def num(c: object) -> bool:
    return isinstance(c, (int, float)) and not isinstance(c, bool)


def rows(f: str, sheet: str) -> list[tuple]:
    wb = openpyxl.load_workbook(osp.join(SI, f), read_only=True, data_only=True)
    return list(wb[sheet].iter_rows(values_only=True))


def main() -> None:
    r = rows("si4.xlsx", "EV table 3 - 1")
    body = [x for x in r[7:] if isinstance(x[0], str) and x[0].strip()]
    mean = sum(num(c) for x in body for c in x[1:27])
    sd = sum(num(c) for x in body for c in x[32:58])
    print(f"EV3-1 steady state: {len(body)} promoters, {mean} mean values, {sd} SD values")
    r = rows("si4.xlsx", "EV table 3 - 4")
    body = [x for x in r[16:] if isinstance(x[0], str) and x[0].strip()]
    mean = sum(num(c) for x in body for c in x[1:7])
    print(f"EV3-4 stress: {len(body)} promoters, {mean} mean values")
    for s in ("EV table 3 - 5", "EV table 3 - 6"):
        r = rows("si4.xlsx", s)
        print(f"{s}: {sum(num(c) for x in r for c in x)} numeric cells (growth rates, Crp vs WT)")
    r = rows("si7.xlsx", "EV table 6 - 1")
    hdr = next(i for i, x in enumerate(r) if x[2] == "Metabolite name") if any(
        x[2] == "Metabolite name" for x in r
    ) else None
    print(f"EV6-1: {sum(num(c) for x in r for c in x)} numeric cells, header row {hdr}")


if __name__ == "__main__":
    main()
