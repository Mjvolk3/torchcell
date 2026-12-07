# experiments/database/scripts/jakobson2025_release_inventory.py
"""G3 inventory for Jakobson 2025 (PRIDE PXD062635, Zenodo 14933903).

Lists the files of both public deposits and, given a local copy of
report.pg_matrix.tsv (member of result_all-segregants.zip), counts the released
protein-group x run cells. Usage:
  python jakobson2025_release_inventory.py <out.json> [pg_matrix.tsv]
"""
import csv
import hashlib
import json
import sys
import urllib.request

PRIDE = "https://www.ebi.ac.uk/pride/ws/archive/v2/projects/PXD062635/files?pageSize=100&page={}"
ZENODO = "https://zenodo.org/api/records/14933903"


def get(url: str) -> object:
    with urllib.request.urlopen(url, timeout=120) as r:
        return json.load(r)


out: dict = {"pride": [], "zenodo": []}
page = 0
while True:
    batch = get(PRIDE.format(page))
    if not batch:
        break
    out["pride"] += [
        {"name": f["fileName"], "bytes": f["fileSizeBytes"], "category": f["fileCategory"]["value"]}
        for f in batch  # type: ignore[union-attr]
    ]
    page += 1
out["zenodo"] = [
    {"name": f["key"], "bytes": f["size"], "checksum": f["checksum"]}
    for f in get(ZENODO)["files"]  # type: ignore[index]
]
if len(sys.argv) > 2:
    path = sys.argv[2]
    with open(path, newline="") as fh:
        rd = csv.reader(fh, delimiter="\t")
        header = next(rd)
        rows = list(rd)
    out["pg_matrix"] = {
        "sha256": hashlib.sha256(open(path, "rb").read()).hexdigest(),
        "protein_groups": len(rows),
        "runs": len(header) - 5,
        "nonnull_cells": sum(1 for r in rows for v in r[5:] if v not in ("", "NaN")),
    }
json.dump(out, open(sys.argv[1], "w"), indent=1)
print(len(out["pride"]), "PRIDE files;", out.get("pg_matrix"))
