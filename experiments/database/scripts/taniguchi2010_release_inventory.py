#!/usr/bin/env python
# experiments/database/scripts/taniguchi2010_release_inventory.py
# [[experiments.database.scripts.taniguchi2010_release_inventory]]
# https://github.com/Mjvolk3/torchcell/tree/main/experiments/database/scripts/taniguchi2010_release_inventory.py
r"""G3 inventory of the Taniguchi 2010 Science supplement (si/si2.zip, manual_browser).

Counts rows per sheet of the deposited tables and the non-empty per-record values in
Table S1 (Protein, RNA FISH) and Table S6 (per-gene protein distribution statistics).
Table S4 is a three-row table printed in the SOM text (si/si1.md), not in the zip. Run
from the repo root::

    python experiments/database/scripts/taniguchi2010_release_inventory.py

Writes ``experiments/database/results/taniguchi2010_release_inventory.json``.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import pandas as pd
from dotenv import load_dotenv

from torchcell.literature.manifest import sha256_file

KEY = "taniguchiQuantifyingColiProteome2010"
TABLES = ("TableS1", "TableS2", "TableS3", "TableS5", "TableS6")
S6_PROTEIN = ("Mean_Protein", "SD_Protein", "Noise_Protein", "A_Protein", "B_Protein")


def main() -> None:
    load_dotenv()
    si2 = Path(os.environ["DATA_ROOT"]) / "torchcell-library" / KEY / "si" / "si2"
    out: dict[str, Any] = {"citation_key": KEY, "tables": {}}
    for name in TABLES:
        path = si2 / f"{name}.xls"
        sheets = pd.read_excel(path, sheet_name=None)
        out["tables"][name] = {
            "sha256": sha256_file(path),
            "sheets": {k: [int(v.shape[0]), int(v.shape[1])] for k, v in sheets.items()},
        }
    s1 = pd.read_excel(si2 / "TableS1.xls")
    s6 = pd.read_excel(si2 / "TableS6.xls")
    out["s1_genes"] = int(len(s1))
    out["s1_protein_nonempty"] = int(s1["Protein"].notna().sum())
    out["s1_rnafish_nonempty"] = int(s1["RNA FISH"].notna().sum())
    out["s6_genes"] = int(len(s6))
    out["s6_unique_bnumbers"] = int(s6["B Number"].nunique())
    out["s6_protein_nonempty"] = {c: int(s6[c].notna().sum()) for c in S6_PROTEIN}
    out["s6_rnafish_mean_nonempty"] = int(s6["Mean_RNA FISH"].notna().sum())
    out["s6_rnaseq_mean_nonempty"] = int(s6["Mean_RNAseq"].notna().sum())
    dest = Path("experiments/database/results/taniguchi2010_release_inventory.json")
    dest.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")
    print(json.dumps({k: v for k, v in out.items() if k != "tables"}, indent=1))


if __name__ == "__main__":
    main()
