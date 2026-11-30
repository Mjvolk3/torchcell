# experiments/database/scripts/urbonaite2021_release_inventory.py
"""Inventory of the Urbonaite 2021 GEO GSE165686 release (gate G3).

Counts the released cells, features and nonzero matrix entries off the raw-mirror bytes,
writes the raw mirror's manifest.json (source URL, sha256, retrieval) and the counts to
experiments/database/results/urbonaite2021_release_inventory.json.

    PYTHONPATH=$WT python experiments/database/scripts/urbonaite2021_release_inventory.py
"""

import collections
import datetime
import gzip
import hashlib
import json
import os.path as osp
from pathlib import Path

KEY = "urbonaiteYeastoptimizedSinglecellTranscriptomics2021"
DOI = "10.1038/s42003-021-02320-w"
RAW = Path("/scratch/projects/torchcell-scratch/torchcell-raw") / KEY
BASE = "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE165nnn/GSE165686/suppl/"
FILES = [
    "GSE165686_barcodes.tsv.gz",
    "GSE165686_features.tsv.gz",
    "GSE165686_metadata.tsv.gz",
    "GSE165686_yeastdropseq_dge.mtx.gz",
]
OUT = Path(__file__).resolve().parents[1] / "results" / "urbonaite2021_release_inventory.json"


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def lines(name: str) -> list[str]:
    with gzip.open(RAW / "data" / name, "rt") as f:
        return f.read().splitlines()


def main() -> None:
    meta = lines(FILES[2])
    cond = collections.Counter(r.split("\t")[1] for r in meta[1:])
    mtx = [l for l in lines(FILES[3]) if not l.startswith("%")]
    n_feat, n_cell, nnz = (int(x) for x in mtx[0].split())
    assert len(mtx) - 1 == nnz
    result = {
        "barcode_rows": len(lines(FILES[0])),
        "feature_rows": len(lines(FILES[1])),
        "metadata_cells": len(meta) - 1,
        "cells_per_condition": dict(cond),
        "mtx_features": n_feat,
        "mtx_cells": n_cell,
        "mtx_nonzero_entries": nnz,
        "sha256": {f: sha(RAW / "data" / f) for f in FILES},
    }
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(result, indent=1) + "\n")
    today = datetime.date.today().isoformat()
    files = [
        {
            "path": f"data/{f}",
            "role": "raw_data",
            "bytes": osp.getsize(RAW / "data" / f),
            "sha256": result["sha256"][f],
            "source": BASE + f,
            "zotero_md5": None,
            "retrieval": {
                "method": "direct_url",
                "source_url": BASE + f,
                "retriever": "torchcell.literature.retrieve.direct_url",
                "params": {"url": BASE + f},
                "sha256": result["sha256"][f],
                "retrieved_at": today,
                "last_check": None,
            },
            "processing": None,
        }
        for f in FILES
    ]
    manifest = {
        "version": 1,
        "citation_key": KEY,
        "doi": DOI,
        "title": "A yeast-optimized single-cell transcriptomics platform elucidates how mycophenolic acid and guanine alter global mRNA levels",
        "library_id": None,
        "zotero_item_key": None,
        "collections": [],
        "files": files,
        "si_data_sources": [BASE],
        "si_expected": FILES,
        "provenance_complete": True,
        "created_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    }
    (RAW / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
