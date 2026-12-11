"""Deposit the Spellman 1998 raw files (GEO GSE22-GSE25 family SOFT) into the raw mirror.

Run: python experiments/database/scripts/spellman1998_deposit_raw.py <scratch_dir>
Fetches each family SOFT file with torchcell.literature.retrieve.direct_url, writes it
to $DATA_ROOT/torchcell-raw/<key>/data/ and writes manifest.json with one record per file.
"""

import hashlib
import os
import sys
from datetime import UTC, datetime
from pathlib import Path

from torchcell.literature.manifest import (
    ROLE_RAW_DATA,
    ArtifactRecord,
    Manifest,
    RetrievalMethod,
    RetrievalRecord,
)
from torchcell.literature.retrieve import direct_url

KEY = "spellmanComprehensiveIdentificationCell1998"
SERIES = {22: "Alpha-factor block-release", 23: "cdc15 block-release",
          24: "Elutriation time course", 25: "Cyclin overexpression"}


def main(scratch: str) -> None:
    root = Path(os.environ["DATA_ROOT"]) / "torchcell-raw" / KEY
    (root / "data").mkdir(parents=True, exist_ok=True)
    now = datetime.now(UTC).isoformat()
    records = []
    for n, label in SERIES.items():
        url = (f"https://ftp.ncbi.nlm.nih.gov/geo/series/GSEnnn/GSE{n}/soft/"
               f"GSE{n}_family.soft.gz")
        data = direct_url(url)
        sha = hashlib.sha256(data).hexdigest()
        dest = root / "data" / f"GSE{n}_family.soft.gz"
        dest.write_bytes(data)
        records.append(ArtifactRecord(
            path=f"data/{dest.name}", role=ROLE_RAW_DATA, bytes=len(data), sha256=sha,
            source=url, original_filename=dest.name,
            retrieval=RetrievalRecord(
                method=RetrievalMethod.direct_url, source_url=url,
                retriever="torchcell.literature.retrieve.direct_url",
                params={"url": url}, sha256=sha, retrieved_at=now)))
        print(f"GSE{n} {label}: {len(data)} bytes {sha}")
    manifest = Manifest(
        citation_key=KEY, doi="10.1091/mbc.9.12.3273",
        title="Comprehensive identification of cell cycle-regulated genes of the yeast "
        "Saccharomyces cerevisiae by microarray hybridization",
        files=records,
        si_data_sources=[f"https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE{n}"
                         for n in SERIES],
        si_expected=[], provenance_complete=True, created_at=now)
    (root / "manifest.json").write_text(manifest.model_dump_json(indent=2))


if __name__ == "__main__":
    main(sys.argv[1])
