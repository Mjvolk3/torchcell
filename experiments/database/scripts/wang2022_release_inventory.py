# experiments/database/scripts/wang2022_release_inventory.py
# [[experiments.database.scripts.wang2022_release_inventory]]
# https://github.com/Mjvolk3/torchcell/tree/main/experiments/database/scripts/wang2022_release_inventory.py
"""Count the Wang 2022 (GEO GSE210032) release off the pinned raw-mirror bytes.

Reads the single file the series publishes (log2 normalized counts, genes x cells) and
writes genes, cells, cells per age group (column prefix A/B/C = 2 h, 16 h, 36 h) and the
non-zero fraction to ``experiments/database/results/wang2022_release_inventory.json``.
"""

from __future__ import annotations

import gzip
import json
import os
import os.path as osp
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

FILE = "GSE210032_Log2NormCounts_1W-A37B43C45_H2_NoERCC_CSV.csv.gz"
OUT = Path(__file__).resolve().parents[1] / "results" / "wang2022_release_inventory.json"


def main() -> None:
    load_dotenv()
    path = osp.join(
        os.environ["DATA_ROOT"],
        "torchcell-raw/wangSinglecellRNAseqReveals2022/data",
        FILE,
    )
    with gzip.open(path, "rt") as fh:
        df = pd.read_csv(fh, index_col="Geneid")
    groups = df.columns.str[0].value_counts().sort_index().to_dict()
    result = {
        "file": FILE,
        "genes": int(df.shape[0]),
        "cells": int(df.shape[1]),
        "cells_per_group_prefix": {str(k): int(v) for k, v in groups.items()},
        "distinct_gene_ids": int(df.index.nunique()),
        "nonzero_fraction": float((df.values > 0).mean()),
        "values": int(df.size),
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
