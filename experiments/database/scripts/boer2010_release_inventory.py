# experiments/database/scripts/boer2010_release_inventory.py
# [[experiments.database.scripts.boer2010_release_inventory]]
# https://github.com/Mjvolk3/torchcell/tree/main/experiments/database/scripts/boer2010_release_inventory.py
"""G3 inventory of the Boer 2010 supplement, counted off the mirrored bytes.

Reads ``si/`` of the library key (captured from PMC by ``scripts/lit_capture_si.py``) and
writes ``experiments/database/results/boer2010_release_inventory.json``.

Run: ``PYTHONPATH=$WT python experiments/database/scripts/boer2010_release_inventory.py``
"""

from __future__ import annotations

import hashlib
import json
import os
import os.path as osp
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

KEY = "boerGrowthlimitingIntracellularMetabolites2010"
OUT = Path(__file__).resolve().parents[1] / "results" / "boer2010_release_inventory.json"
FILES = {
    "si3.xls": "Table S1 (compounds included / excluded)",
    "si4.xls": "Table S2 (raw ion counts, extraction-method comparison)",
    "si5.xls": "Table S3 (klett, cell count, cell volume per condition)",
    "si6.txt": "Data Set 1 (log2 relative concentration, 25 conditions)",
    "si7.txt": "Data Set 2 (normalized ion counts, per sample)",
}


def main() -> None:
    load_dotenv()
    si = Path(os.environ["DATA_ROOT"]) / "torchcell-library" / KEY / "si"
    out: dict = {"citation_key": KEY, "files": {}}
    for name, role in FILES.items():
        raw = (si / name).read_bytes()
        out["files"][name] = {
            "role": role,
            "bytes": len(raw),
            "sha256": hashlib.sha256(raw).hexdigest(),
        }
    ds1 = pd.read_csv(si / "si6.txt", sep="\t", skiprows=[1])
    cond = [c for c in ds1.columns if c not in ("Metabolite", "KEGG", "GWEIGHT")]
    vals = ds1[cond]
    out["data_set_1"] = {
        "metabolites": len(ds1),
        "conditions": len(cond),
        "cells": int(vals.size),
        "cells_present": int(vals.notna().sum().sum()),
    }
    ds2 = pd.read_csv(si / "si7.txt", sep="\t", index_col=0)
    meta = ["Month", "Which", "Gr", "Nutr", "Exp/Ref", "Method"]
    ion = ds2.drop(columns=meta)
    out["data_set_2"] = {
        "samples": len(ds2),
        "metabolite_columns": ion.shape[1],
        "cells": int(ion.size),
        "cells_present": int(ion.notna().sum().sum()),
        "cells_at_floor_300": int((ion == 300).sum().sum()),
        "by_nutr": {k: int(v) for k, v in ds2["Nutr"].value_counts().items()},
        "by_exp_ref": {k: int(v) for k, v in ds2["Exp/Ref"].value_counts().items()},
        "by_method": {k: int(v) for k, v in ds2["Method"].value_counts().items()},
    }
    s1 = pd.read_excel(si / "si3.xls", sheet_name=None)
    out["table_s1_rows"] = {k: len(v) for k, v in s1.items()}
    s2 = pd.read_excel(si / "si4.xls", sheet_name=None, header=None)
    out["table_s2_rows"] = {k: len(v) - 1 for k, v in s2.items()}
    OUT.write_text(json.dumps(out, indent=2) + "\n")
    print(osp.relpath(OUT), json.dumps(out["data_set_2"]))


if __name__ == "__main__":
    main()
