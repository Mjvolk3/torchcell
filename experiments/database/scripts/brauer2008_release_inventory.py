# experiments/database/scripts/brauer2008_release_inventory.py
# [[experiments.database.scripts.brauer2008_release_inventory]]
# https://github.com/Mjvolk3/torchcell/tree/main/experiments/database/scripts/brauer2008_release_inventory.py
"""G3 inventory for Brauer 2008: counts the GEO series GSE8825 off its series matrix.

The paper's data are on GEO GSE8825 (GPL884, 36 two-channel Agilent arrays, Cy5 sample
vs Cy3 reference). The files are not yet in the raw mirror; this script downloads the
series matrix to a temp dir, counts samples and probe rows, and writes
``experiments/database/results/brauer2008_release_inventory.json``.

Usage: PYTHONPATH=$WT python experiments/database/scripts/brauer2008_release_inventory.py
"""

import gzip
import hashlib
import json
import os.path as osp
import tempfile
import urllib.request
from pathlib import Path

URL = "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE8nnn/GSE8825/matrix/GSE8825_series_matrix.txt.gz"
OUT = Path(__file__).resolve().parents[1] / "results" / "brauer2008_release_inventory.json"


def main() -> None:
    with tempfile.TemporaryDirectory() as d:
        path = osp.join(d, "m.txt.gz")
        urllib.request.urlretrieve(URL, path)
        raw = Path(path).read_bytes()
        lines = gzip.decompress(raw).decode().splitlines()
    samples = next(l for l in lines if l.startswith("!Sample_geo_accession")).split("\t")[1:]
    start = lines.index("!series_matrix_table_begin")
    end = lines.index("!series_matrix_table_end")
    header = lines[start + 1].split("\t")
    rows = end - start - 2
    cells = 0
    missing = 0
    for l in lines[start + 2 : end]:
        vals = l.split("\t")[1:]
        cells += len(vals)
        missing += sum(1 for v in vals if v in ("", "null", "NA"))
    result = {
        "series": "GSE8825",
        "platform": "GPL884",
        "source_url": URL,
        "sha256": hashlib.sha256(raw).hexdigest(),
        "samples": len(samples),
        "matrix_columns": len(header) - 1,
        "probe_rows": rows,
        "value_cells": cells,
        "missing_cells": missing,
    }
    OUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
