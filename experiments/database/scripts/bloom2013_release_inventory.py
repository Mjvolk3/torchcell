# experiments/database/scripts/bloom2013_release_inventory.py
"""G3 inventory for Bloom 2013 (nature11867): counts the released per-segregant files.

Reads BYxRM_PhenoData.txt and BYxRM_GenoData.txt, fetched from
http://genomics-pubs.princeton.edu/YeastCross_BYxRM/data.shtml into the directory
given as argv[1], and prints their sha256, shapes and non-missing cell counts.
Usage: python experiments/database/scripts/bloom2013_release_inventory.py <dir>
"""

import csv
import hashlib
import json
import sys
from pathlib import Path


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main(d: Path) -> dict[str, object]:
    pheno = d / "BYxRM_PhenoData.txt"
    geno = d / "BYxRM_GenoData.txt"
    rows = list(csv.reader(pheno.open(), delimiter="\t"))
    traits = rows[0][1:]
    cells = [c for r in rows[1:] for c in r[1:]]
    missing = sum(1 for c in cells if c in ("NA", "", "NaN"))
    geno_rows = [ln.rstrip("\n").split("\t") for ln in geno.open()]
    return {
        "pheno_sha256": sha256(pheno),
        "geno_sha256": sha256(geno),
        "segregants": len(rows) - 1,
        "traits": len(traits),
        "pheno_cells": len(cells),
        "pheno_missing": missing,
        "pheno_non_missing": len(cells) - missing,
        "markers": len(geno_rows) - 1,
        "geno_segregant_columns": len(geno_rows[0]) - 1,
    }


if __name__ == "__main__":
    print(json.dumps(main(Path(sys.argv[1])), indent=2))
