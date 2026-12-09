# experiments/database/scripts/brettner2024_release_inventory.py
# [[experiments.database.scripts.brettner2024_release_inventory]]
# https://github.com/Mjvolk3/torchcell/tree/main/experiments/database/scripts/brettner2024_release_inventory.py
"""G3 inventory of GEO GSE251966 (Brettner 2024, SPLiT-seq in yeasts), counted off the bytes.

Usage::

    python experiments/database/scripts/brettner2024_release_inventory.py <dir with the
        extracted GSE251966_RAW.tar members> <GSE251966_RAW.tar> [--write]

Per sample (GSM): barcode rows in the matrix, barcodes with at least one count, matrix
nonzeros, feature rows, whether any value is non-integer (STARsolo UniqueAndMult-Uniform
spreads multimapping reads fractionally).
"""

from __future__ import annotations

import gzip
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parents[1] / "results" / "brettner2024_release_inventory.json"


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main() -> None:
    d, tar = Path(sys.argv[1]), Path(sys.argv[2])
    out: dict = {"tar_sha256": sha256(tar), "tar_bytes": tar.stat().st_size, "samples": {}}
    for mtx in sorted(d.glob("*_UniqueAndMult-Uniform.mtx.gz")):
        stem = mtx.name.replace("_UniqueAndMult-Uniform.mtx.gz", "")
        with gzip.open(mtx, "rt") as f:
            line = f.readline()
            while line.startswith("%"):
                line = f.readline()
            n_feat, n_bc, nnz = (int(x) for x in line.split())
            a = np.loadtxt(f, dtype=np.float64, usecols=(0, 1, 2))
        cells = np.unique(a[:, 1])
        with gzip.open(d / f"{stem}_features.tsv.gz", "rt") as f:
            feats = [row.rstrip("\n").split("\t")[0] for row in f]
        with gzip.open(d / f"{stem}_barcodes.tsv.gz", "rt") as f:
            n_barcode_rows = sum(1 for _ in f)
        out["samples"][stem] = {
            "matrix_features": n_feat,
            "matrix_barcodes": n_bc,
            "barcode_rows": n_barcode_rows,
            "nnz": nnz,
            "barcodes_with_counts": int(cells.size),
            "n_feature_rows": len(feats),
            "non_integer_values": bool(np.any(a[:, 2] != np.round(a[:, 2]))),
            "sum_counts": float(a[:, 2].sum()),
            "feature_sha256": hashlib.sha256("\n".join(sorted(feats)).encode()).hexdigest(),
            "non_sgd_feature_prefixes": sorted({x.split("_")[0] for x in feats if not x.startswith("Y")})[:5],
        }
    out["total_barcodes_with_counts"] = sum(s["barcodes_with_counts"] for s in out["samples"].values())
    print(json.dumps(out, indent=1))
    if "--write" in sys.argv:
        OUT.write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
