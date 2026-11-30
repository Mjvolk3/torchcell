# experiments/database/scripts/nadalribelles2019_release_inventory.py
# [[experiments.database.scripts.nadalribelles2019_release_inventory]]
# https://github.com/Mjvolk3/torchcell/tree/main/experiments/database/scripts/nadalribelles2019_release_inventory.py
"""Gate G3 inventory for Nadal-Ribelles 2019 (GEO GSE122392).

Fetches the two released supplementary tables into the raw mirror
(``torchcell-raw/<key>/data/``), writes the mirror ``manifest.json`` with one
``direct_url`` retrieval record per file, and counts rows and cell columns off the
bytes. The release holds ERCC-normalized expression per cell, not raw UMI counts.

Usage::

    PYTHONPATH=$WT python experiments/database/scripts/nadalribelles2019_release_inventory.py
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

KEY = "nadal-ribellesSensitiveHighthroughputSinglecell2019"
DOI = "10.1038/s41564-018-0346-9"
BASE = "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE122nnn/GSE122392/suppl/"
FILES = (
    "GSE122392_normExpression_YPD_NatMicro.tab.gz",
    "GSE122392_normExpression_YJM_NatMicro.tab.gz",
)
OUT = Path(__file__).resolve().parents[1] / "results" / "nadalribelles2019_release_inventory.json"


def main() -> None:
    load_dotenv()
    root = Path(os.environ["DATA_ROOT"]) / "torchcell-raw" / KEY
    (root / "data").mkdir(parents=True, exist_ok=True)
    records: list[ArtifactRecord] = []
    counts: dict[str, dict[str, int]] = {}
    for name in FILES:
        dest = root / "data" / name
        if not dest.is_file():
            dest.write_bytes(direct_url(BASE + name))
        sha = sha256_file(dest)
        url = BASE + name
        records.append(
            ArtifactRecord(
                path=f"data/{name}",
                role="raw_data",
                bytes=dest.stat().st_size,
                sha256=sha,
                source=url,
                retrieval=RetrievalRecord(
                    method=RetrievalMethod.direct_url,
                    source_url=url,
                    retriever="torchcell.literature.retrieve.direct_url",
                    params={"url": url},
                    sha256=sha,
                    retrieved_at=datetime.now(UTC).date().isoformat(),
                ),
            )
        )
        with gzip.open(dest, "rt") as fh:
            header = fh.readline().rstrip("\n").split("\t")
            rows = sum(1 for _ in fh)
        counts[name] = {
            "gene_rows": rows,
            "cell_columns": len(header) - 2,
            "values": rows * (len(header) - 2),
        }
    manifest = Manifest(
        citation_key=KEY,
        doi=DOI,
        files=records,
        si_data_sources=["https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE122392"],
        si_expected=["GSE122392 supplementary files (2 normExpression tables)"],
        created_at=datetime.now(UTC).isoformat(),
    )
    write_manifest(root, manifest)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(counts, indent=2) + "\n")
    print(json.dumps(counts, indent=2))


if __name__ == "__main__":
    main()
