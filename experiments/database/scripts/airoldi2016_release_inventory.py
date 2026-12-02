# experiments/database/scripts/airoldi2016_release_inventory.py
# [[experiments.database.scripts.airoldi2016_release_inventory]]
# https://github.com/Mjvolk3/torchcell/tree/main/experiments/database/scripts/airoldi2016_release_inventory.py
"""G3 inventory for Airoldi 2016 (GEO GSE57293): retrieve, pin and count the release.

Retrieves the four per-platform series matrices into the raw mirror
(``torchcell-raw/airoldiSteadystateDynamicGene2016/data/``), writes the raw manifest with
a ``direct_url`` retrieval record per file, and writes the counted inventory to
``experiments/database/results/airoldi2016_release_inventory.json``. Counts come from the
bytes: samples per matrix, probe rows, non-null cells, and the sample titles.

Usage::

    PYTHONPATH=$WT python experiments/database/scripts/airoldi2016_release_inventory.py
"""

from __future__ import annotations

import gzip
import json
import os
import os.path as osp
from datetime import UTC, datetime
from pathlib import Path

from dotenv import load_dotenv

from torchcell.literature.manifest import (
    ArtifactRecord,
    Manifest,
    RetrievalMethod,
    RetrievalRecord,
    sha256_file,
    write_manifest,
)
from torchcell.literature.retrieve import direct_url

KEY = "airoldiSteadystateDynamicGene2016"
GSE = "GSE57293"
BASE = f"https://ftp.ncbi.nlm.nih.gov/geo/series/GSE57nnn/{GSE}/matrix/"
PLATFORMS = ("GPL7293", "GPL9294", "GPL11382", "GPL16244")
OUT = Path(__file__).resolve().parents[1] / "results" / "airoldi2016_release_inventory.json"


def _parse(path: Path) -> dict:
    meta: dict[str, list[str]] = {}
    probes = 0
    cells = 0
    nonnull = 0
    in_table = False
    with gzip.open(path, "rt") as fh:
        for line in fh:
            line = line.rstrip("\n")
            if line.startswith("!series_matrix_table_begin"):
                in_table = True
                header = next(fh).rstrip("\n").split("\t")
                n = len(header) - 1
                continue
            if line.startswith("!series_matrix_table_end"):
                break
            if in_table:
                vals = line.split("\t")[1:]
                probes += 1
                cells += len(vals)
                nonnull += sum(v not in ("", "null", "NA") for v in vals)
            elif line.startswith("!Sample_"):
                meta[line.split("\t")[0]] = [
                    v.strip('"') for v in line.split("\t")[1:]
                ]
    return {
        "samples": n,
        "probe_rows": probes,
        "cells": cells,
        "non_null_cells": nonnull,
        "channel_count": sorted(set(meta["!Sample_channel_count"])),
        "titles": meta["!Sample_title"],
        "geo_accessions": meta["!Sample_geo_accession"],
    }


def main() -> None:
    load_dotenv()
    root = Path(os.environ["DATA_ROOT"]) / "torchcell-raw" / KEY
    (root / "data").mkdir(parents=True, exist_ok=True)
    files = []
    out: dict = {"citation_key": KEY, "series": GSE, "matrices": {}}
    now = datetime.now(UTC).isoformat()
    for gpl in PLATFORMS:
        name = f"{GSE}-{gpl}_series_matrix.txt.gz"
        dest = root / "data" / name
        if not dest.is_file():
            dest.write_bytes(direct_url(BASE + name))
        sha = sha256_file(dest)
        files.append(
            ArtifactRecord(
                path=f"data/{name}",
                role="raw_data",
                bytes=dest.stat().st_size,
                sha256=sha,
                source=BASE + name,
                retrieval=RetrievalRecord(
                    method=RetrievalMethod.direct_url,
                    source_url=BASE + name,
                    retriever="torchcell.literature.retrieve.direct_url",
                    params={"url": BASE + name},
                    sha256=sha,
                    retrieved_at=now,
                ),
            )
        )
        info = _parse(dest)
        info["sha256"] = sha
        out["matrices"][gpl] = info
    out["total_samples"] = sum(m["samples"] for m in out["matrices"].values())
    out["total_non_null_cells"] = sum(
        m["non_null_cells"] for m in out["matrices"].values()
    )
    write_manifest(
        root,
        Manifest(
            citation_key=KEY,
            doi="10.1091/mbc.e14-05-1013",
            title="Steady-state and dynamic gene expression programs in Saccharomyces "
            "cerevisiae in response to variation in environmental nitrogen",
            files=files,
            si_data_sources=[BASE],
            si_expected=[f"{GSE}-{g}_series_matrix.txt.gz" for g in PLATFORMS],
            provenance_complete=True,
            created_at=now,
        ),
    )
    OUT.write_text(json.dumps(out, indent=2) + "\n")
    print(osp.relpath(OUT), out["total_samples"], out["total_non_null_cells"])


if __name__ == "__main__":
    main()
