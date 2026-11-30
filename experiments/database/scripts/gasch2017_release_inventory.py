# experiments/database/scripts/gasch2017_release_inventory.py
# [[experiments.database.scripts.gasch2017_release_inventory]]
# https://github.com/Mjvolk3/torchcell/tree/main/experiments/database/scripts/gasch2017_release_inventory.py
"""Count the Gasch 2017 (GSE102475) release off the sha256-pinned raw mirror bytes.

Writes ``experiments/database/results/gasch2017_release_inventory.json``: gene rows,
cell columns, cells per condition (from the released column names), and the zero and
missing entries, so the gate's expected record count has a script behind it.

Usage::

    PYTHONPATH=$WT python experiments/database/scripts/gasch2017_release_inventory.py
"""

from __future__ import annotations

import gzip
import hashlib
import json
import os
import os.path as osp
from collections import Counter
from pathlib import Path

from dotenv import load_dotenv

OUT = Path(__file__).resolve().parents[1] / "results" / "gasch2017_release_inventory.json"
REL = "data/GSE102475_GASCH_NaCl-scRNAseq_NormData.txt.gz"
SHA256 = "7959f3fcebd73c2bc390a31f973891097e8273117d27082119a532891302c05d"


def main() -> None:
    load_dotenv()
    path = osp.join(
        os.environ["DATA_ROOT"], "torchcell-raw", "gaschSinglecellRNASequencing2017", REL
    )
    raw = Path(path).read_bytes()
    assert hashlib.sha256(raw).hexdigest() == SHA256
    lines = gzip.decompress(raw).decode().splitlines()
    header = lines[0].split("\t")
    cells = header[1:]
    rows = [ln.split("\t") for ln in lines[1:]]
    assert all(len(r) == len(header) for r in rows)
    values = [v for r in rows for v in r[1:]]
    result = {
        "file": REL,
        "sha256": SHA256,
        "gene_rows": len(rows),
        "distinct_gene_ids": len({r[0] for r in rows}),
        "cell_columns": len(cells),
        "distinct_cell_columns": len(set(cells)),
        "cells_by_condition": dict(Counter(c.split("_")[1] for c in cells)),
        "cells_by_prefix": dict(Counter(c.split("_")[0] for c in cells)),
        "matrix_entries": len(values),
        "zero_entries": sum(float(v) == 0 for v in values),
        "nonnumeric_entries": sum(v in ("", "NA", "NaN") for v in values),
    }
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
