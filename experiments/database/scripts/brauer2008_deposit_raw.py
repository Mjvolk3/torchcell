# experiments/database/scripts/brauer2008_deposit_raw.py
# [[experiments.database.scripts.brauer2008_deposit_raw]]
# https://github.com/Mjvolk3/torchcell/tree/main/experiments/database/scripts/brauer2008_deposit_raw.py
"""Retrieve GEO GSE8825's series matrix and family SOFT file into the raw mirror,
each with a retrieval record.

Usage: PYTHONPATH=$WT python experiments/database/scripts/brauer2008_deposit_raw.py
"""

import os
from datetime import UTC, datetime
from pathlib import Path

from dotenv import load_dotenv

from torchcell.literature.manifest import (
    ArtifactRecord,
    Manifest,
    RetrievalMethod,
    RetrievalRecord,
    sha256_file,
)
from torchcell.literature.retrieve import direct_url

KEY = "brauerCoordinationGrowthRate2008"
GEO = "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE8nnn/GSE8825"
#: (mirror relpath, source URL). The series matrix carries VALUE only; the family SOFT
#: carries the GPL884 platform table (feature number -> released name) and, per sample,
#: VALUE plus the processed and mean signals of both channels.
FILES = (
    ("data/GSE8825_series_matrix.txt.gz", f"{GEO}/matrix/GSE8825_series_matrix.txt.gz"),
    ("data/GSE8825_family.soft.gz", f"{GEO}/soft/GSE8825_family.soft.gz"),
)


def _record(rel: str, url: str, dest: Path, retrieved_at: str) -> ArtifactRecord:
    sha = sha256_file(dest)
    return ArtifactRecord(
        path=rel,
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
            retrieved_at=retrieved_at,
        ),
    )


def main() -> None:
    """Deposit each file once; a file already in the mirror keeps its record."""
    load_dotenv()
    root = Path(os.environ["DATA_ROOT"]) / "torchcell-raw" / KEY
    manifest_path = root / "manifest.json"
    now = datetime.now(UTC).isoformat()
    kept: dict[str, ArtifactRecord] = {}
    created_at = now
    if manifest_path.exists():
        old = Manifest.model_validate_json(manifest_path.read_text())
        kept = {record.path: record for record in old.files}
        created_at = old.created_at
    records: list[ArtifactRecord] = []
    for rel, url in FILES:
        dest = root / rel
        if rel in kept and dest.exists():
            if sha256_file(dest) != kept[rel].sha256:
                raise RuntimeError(f"{dest} differs from its manifest record; refusing")
            records.append(kept[rel])
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(direct_url(url))
        records.append(_record(rel, url, dest, now))
    manifest = Manifest(
        citation_key=KEY,
        doi="10.1091/mbc.e07-08-0779",
        title="Coordination of Growth Rate, Cell Cycle, Stress Response, and Metabolic Activity in Yeast",
        files=records,
        si_data_sources=[url for _, url in FILES],
        si_expected=[rel.rsplit("/", 1)[-1] for rel, _ in FILES],
        provenance_complete=True,
        created_at=created_at,
    )
    manifest_path.write_text(manifest.model_dump_json(indent=2))
    for record in records:
        print(root / record.path, record.sha256)


if __name__ == "__main__":
    main()
