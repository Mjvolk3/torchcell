# experiments/database/scripts/brauer2008_deposit_raw.py
# [[experiments.database.scripts.brauer2008_deposit_raw]]
# https://github.com/Mjvolk3/torchcell/tree/main/experiments/database/scripts/brauer2008_deposit_raw.py
"""Retrieve GEO GSE8825's series matrix into the raw mirror with a retrieval record.

Usage: PYTHONPATH=$WT python experiments/database/scripts/brauer2008_deposit_raw.py
"""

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
)
from torchcell.literature.retrieve import direct_url

KEY = "brauerCoordinationGrowthRate2008"
URL = "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE8nnn/GSE8825/matrix/GSE8825_series_matrix.txt.gz"
REL = "data/GSE8825_series_matrix.txt.gz"


def main() -> None:
    load_dotenv()
    root = Path(os.environ["DATA_ROOT"]) / "torchcell-raw" / KEY
    dest = root / REL
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(direct_url(URL))
    sha = sha256_file(dest)
    now = datetime.now(UTC).isoformat()
    rec = ArtifactRecord(
        path=REL,
        role="raw_data",
        bytes=dest.stat().st_size,
        sha256=sha,
        source=URL,
        retrieval=RetrievalRecord(
            method=RetrievalMethod.direct_url,
            source_url=URL,
            retriever="torchcell.literature.retrieve.direct_url",
            params={"url": URL},
            sha256=sha,
            retrieved_at=now,
        ),
    )
    manifest = Manifest(
        citation_key=KEY,
        doi="10.1091/mbc.e07-08-0779",
        title="Coordination of Growth Rate, Cell Cycle, Stress Response, and Metabolic Activity in Yeast",
        files=[rec],
        si_data_sources=[URL],
        si_expected=["GSE8825_series_matrix.txt.gz"],
        provenance_complete=True,
        created_at=now,
    )
    (root / "manifest.json").write_text(manifest.model_dump_json(indent=2))
    print(root, sha)


if __name__ == "__main__":
    main()
