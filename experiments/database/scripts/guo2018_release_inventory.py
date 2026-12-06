# experiments/database/scripts/guo2018_release_inventory.py
"""G3 inventory of the Guo 2018 (Nat Biotechnol 36:540) release: rows per table.

Reads the three xlsx data tables of the raw mirror (si4 = Supplementary Data 1 sgs1 tiling
deletions, si5 = Supplementary Data 2 Sgs1 amino-acid substitutions under 5/10/20/40 mM HU,
si6 = Supplementary Data 3 ORF/smORF deletions under essentiality, heat, HU, fluconazole
screens) and prints rows with a guide+donor/target name, per sheet, as JSON.
Run: python experiments/database/scripts/guo2018_release_inventory.py
"""

import json
import os
import os.path as osp

import openpyxl
from dotenv import load_dotenv

load_dotenv()
KEY = "guoHighthroughputCreationFunctional2018"
SI = osp.join(os.environ["DATA_ROOT"], "torchcell-raw", KEY, "si")
TABLES = {"si4.xlsx": 1, "si5.xlsx": 4, "si6.xlsx": 4}  # conditions per table

out: dict = {}
for name, n_cond in TABLES.items():
    wb = openpyxl.load_workbook(osp.join(SI, name), read_only=True)
    out[name] = {
        ws.title: sum(1 for r in list(ws.iter_rows(values_only=True))[2:] if r[0] is not None)
        for ws in wb
    }
per_rep = {
    "sgs1_tiling": out["si4.xlsx"]["Sheet1"] * 2,
    "sgs1_aa_substitution": out["si5.xlsx"]["Replicate 1"] * 4
    + out["si5.xlsx"]["Replicate 2"] * 4,
    "orf_smorf": out["si6.xlsx"]["Replicate 1"] * 4 + out["si6.xlsx"]["Replicate 2"] * 4,
}
print(json.dumps({"rows_per_sheet": out, "per_replicate_records": per_rep,
                  "per_replicate_total": sum(per_rep.values())}, indent=1))
