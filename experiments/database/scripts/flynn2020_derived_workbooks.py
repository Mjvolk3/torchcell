"""Show that the Flynn 2020 workbooks the loader does not read hold no new record.

The loader reads Figure 1-source data 1 (si1.xlsx) and Figure 2-source data 1
(si3.xlsx). The other figure source-data workbooks are checked here, cell for cell:
si5.xlsx (Figure 4), si6.xlsx (Figure 5) and si7.xlsx (Figure 6) repeat per-variant
coefficients from si1/si3; si2.xlsx (Figure 1-source data 2) and si4.xlsx (Figure 3)
are per-position averages. si9.xlsx is the oligo table.

Usage: python -I experiments/database/scripts/flynn2020_derived_workbooks.py
"""

import os
import os.path as osp
from typing import Any

import openpyxl

SI = osp.join(
    os.environ.get("DATA_ROOT", "/scratch/projects/torchcell-scratch"),
    "torchcell-library/flynnComprehensiveFitnessMaps2020/si",
)
STRESS = ("Nitrogen Depletion", "Salt", "Ethanol", "Diamide", "37°C")


def rows(name: str, sheet: str | None = None) -> list[tuple[Any, ...]]:
    """Every row of one sheet (the first sheet when none is named), header included."""
    wb = openpyxl.load_workbook(osp.join(SI, name), read_only=True)
    ws = wb[sheet] if sheet else wb.worksheets[0]
    out = list(ws.iter_rows(values_only=True))
    wb.close()
    return out


def same(a: Any, b: Any) -> bool:
    """Equal floats, or the same released no-value string."""
    if isinstance(a, float) and isinstance(b, float):
        return abs(a - b) < 1e-12
    return a == b


def main() -> None:
    """Print, per derived sheet, its variant rows and how many differ from si1/si3."""
    s1 = rows("si1.xlsx", "Selection coefficients")
    s3 = rows("si3.xlsx", "Selection coefficients")
    standard = {(r[1], r[2]): r[3] for r in s1[1:] if r[0]}
    stress = {(r[1], r[2]): dict(zip(STRESS, r[3:8])) for r in s3[1:] if r[0]}

    n = bad = 0
    for r in rows("si5.xlsx")[1:]:
        if r[0] is None:
            continue
        key = (r[0], r[2])
        n += 1
        bad += not (same(r[3], standard[key]) and same(r[4], stress[key]["37°C"]))
    print(f"si5.xlsx 'ts mutants': {n} rows, {bad} differ from si1/si3")

    for sheet, column in (("37C", "37°C"), ("Diamide", "Diamide")):
        n = bad = 0
        for r in rows("si6.xlsx", sheet)[1:]:
            if r[0] is None:
                continue
            n += 1
            bad += not same(r[3], stress[(r[0], r[2])][column])
        print(f"si6.xlsx {sheet!r}: {n} rows, {bad} differ from si3")

    n = bad = 0
    for r in rows("si7.xlsx")[1:]:
        if r[0] is None:
            continue
        key = (r[0], r[1].strip())
        n += 1
        expected = [standard[key], *(stress[key][c] for c in STRESS)]
        bad += not all(same(a, b) for a, b in zip(r[2:8], expected, strict=True))
    print(f"si7.xlsx: {n} rows, {bad} differ from si1/si3")

    for name in ("si2.xlsx", "si4.xlsx", "si9.xlsx"):
        r = rows(name)
        print(f"{name}: header {[c for c in r[0] if c is not None]}, {len(r)} rows")


if __name__ == "__main__":
    main()
