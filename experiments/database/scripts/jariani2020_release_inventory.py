# experiments/database/scripts/jariani2020_release_inventory.py
# [[experiments.database.scripts.jariani2020_release_inventory]]
# https://github.com/Mjvolk3/torchcell/tree/main/experiments/database/scripts/jariani2020_release_inventory.py
"""Mirror the Jariani 2020 GEO release (GSE144820) and count what it holds (gate G3).

Retrieves the five ``processed_counts`` files out of ``GSE144820_RAW.tar`` with
``torchcell.literature.retrieve.tar_member`` (container sha256 pinned), writes them and
their retrieval records into ``$DATA_ROOT/torchcell-raw/jarianiNewProtocolSinglecell2020``,
then reads each table and writes cells (columns or rows, measured), genes and the nonzero
count to ``experiments/database/results/jariani2020_release_inventory.json``.

Usage::

    PYTHONPATH=$WT python experiments/database/scripts/jariani2020_release_inventory.py
"""

from __future__ import annotations

import gzip
import json
import os
import os.path as osp
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

from torchcell.literature.manifest import (
    ArtifactRecord,
    RetrievalMethod,
    RetrievalRecord,
    sha256_file,
)
from torchcell.literature.manual_deposit import extend_manifest
from torchcell.literature.retrieve import tar_member

KEY = "jarianiNewProtocolSinglecell2020"
URL = "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE144nnn/GSE144820/suppl/GSE144820_RAW.tar"
CONTAINER_SHA256 = "12114c897156ed51ae7fe529bec30cab08a5a293ae92c8ef25c4e16f8d4411a6"
MEMBERS = {
    "GSM4297054_processed_counts_glu_6h.csv.gz": "glucose-6h",
    "GSM4297055_processed_counts_glu_12h.csv.gz": "glucose-12h",
    "GSM4297056_processed_counts_inlag_1h.csv.gz": "lag-1h",
    "GSM4297057_processed_counts_inlag_3h.csv.gz": "lag-3h",
    "GSM4297058_processed_counts_mix_glu_mal.csv.gz": "mix-glucose-maltose",
}
OUT = Path(__file__).resolve().parents[1] / "results" / "jariani2020_release_inventory.json"


def main() -> None:
    load_dotenv()
    root = Path(osp.join(os.environ["DATA_ROOT"], "torchcell-raw", KEY))
    (root / "data").mkdir(parents=True, exist_ok=True)
    records = []
    for name in MEMBERS:
        dest = root / "data" / name
        if not dest.exists():
            dest.write_bytes(tar_member(URL, name, CONTAINER_SHA256))
        sha = sha256_file(dest)
        records.append(
            ArtifactRecord(
                path=f"data/{name}",
                role="raw_data",
                bytes=dest.stat().st_size,
                sha256=sha,
                source=URL,
                retrieval=RetrievalRecord(
                    method=RetrievalMethod.direct_url,
                    source_url=URL,
                    retriever="torchcell.literature.retrieve.tar_member",
                    params={"url": URL, "member": name, "container_sha256": CONTAINER_SHA256},
                    sha256=sha,
                    retrieved_at=datetime.now(UTC).date().isoformat(),
                ),
            )
        )
    extend_manifest(
        root,
        records,
        citation_key=KEY,
        doi="10.7554/eLife.55320",
        title="A new protocol for single-cell RNA-seq reveals stochastic gene expression during lag phase in budding yeast",
    )
    out = {"container_sha256": CONTAINER_SHA256, "source": URL, "samples": {}}
    for name, label in MEMBERS.items():
        path = root / "data" / name
        with gzip.open(path, "rt") as fh:
            header = fh.readline().rstrip("\n").split(",")
        df = pd.read_csv(path, index_col=0)
        out["samples"][label] = {
            "file": name,
            "header_first_fields": header[:3],
            "rows": int(df.shape[0]),
            "columns": int(df.shape[1]),
            "row_labels_head": [str(x) for x in df.index[:3]],
            "column_labels_head": [str(x) for x in df.columns[:3]],
            "nonzero_entries": int((df.values != 0).sum()),
            "total_umis": int(df.values.sum()),
        }
    OUT.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
