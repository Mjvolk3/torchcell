# experiments/database/scripts/faure2022_release_inventory.py
"""G3 inventory for Faure 2022 (ddPCA): counts rows of the per-record SI tables.

Usage: python experiments/database/scripts/faure2022_release_inventory.py
Reads si9.xlsx (Table S6, fitness per variant and assay) and si10.xlsx (Table S7,
inferred free energies per single/double variant) from the library mirror.
"""
import collections
import os
import os.path as osp

import openpyxl
from dotenv import load_dotenv

load_dotenv()
SI = osp.join(
    os.environ["DATA_ROOT"],
    "torchcell-library/faureMappingEnergeticAllosteric2022/si",
)


def count(path: str, sheet: str, keys: tuple[int, int]) -> collections.Counter:
    wb = openpyxl.load_workbook(path, read_only=True)
    c: collections.Counter = collections.Counter()
    for r in wb[sheet].iter_rows(min_row=2, values_only=True):
        if r[0] is None and r[1] is None:
            continue
        c[(r[keys[0]], r[keys[1]])] += 1
    return c


s6 = count(osp.join(SI, "si9.xlsx"), "TableS6", (0, 1))
s7 = count(osp.join(SI, "si10.xlsx"), "TableS7", (18, 4))
print("TableS6 (protein, assay):", sum(s6.values()), dict(s6))
print("TableS7 (protein, mut_order):", sum(s7.values()), dict(s7))
