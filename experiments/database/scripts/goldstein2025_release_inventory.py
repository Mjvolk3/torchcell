# experiments/database/scripts/goldstein2025_release_inventory.py
# [[experiments.database.scripts.goldstein2025_release_inventory]]
# https://github.com/Mjvolk3/torchcell/tree/main/experiments/database/scripts/goldstein2025_release_inventory.py
"""G3 inventory of the Goldstein, Hale, Ehrenreich 2025 figshare deposit (10.25386/genetics.29150642).

Lists the deposit's files from the figshare API (scriptable, CC BY 4.0) and counts the
rows of the per-record tables from files downloaded into ``--dir``: Supplemental
Information 10 (respiratory aTc lineages) and 11 (respiratory control lineages), the
lineage-level fitness tables, plus the per-gRNA tables 1-4.

Usage::

    python -I experiments/database/scripts/goldstein2025_release_inventory.py --dir <scratch>/dl
"""

from __future__ import annotations

import argparse
import json
import urllib.request
import zipfile
from pathlib import Path

ARTICLE = "https://api.figshare.com/v2/articles/29150642"


def count_rows(path: Path) -> int:
    """Data rows (header excluded) of a csv or a single-member zip of one."""
    if path.suffix == ".zip":
        with zipfile.ZipFile(path) as z:
            with z.open(z.namelist()[0]) as f:
                return sum(1 for _ in f) - 1
    with path.open("rb") as f:
        return sum(1 for _ in f) - 1


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    a = ap.parse_args()
    meta = json.load(urllib.request.urlopen(ARTICLE, timeout=60))
    out: dict[str, object] = {"license": meta["license"]["name"], "files": []}
    for f in meta["files"]:
        p = Path(a.dir) / f["name"]
        rows = count_rows(p) if p.is_file() and p.name.startswith("Supplemental_Information") else None
        out["files"].append(  # type: ignore[union-attr]
            {"name": f["name"], "bytes": f["size"], "md5": f["computed_md5"], "rows": rows}
        )
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
