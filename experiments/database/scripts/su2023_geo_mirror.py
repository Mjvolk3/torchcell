# experiments/database/scripts/su2023_geo_mirror.py
"""Mirror the Su 2023 GEO TPM matrix (GSE201387) into the raw mirror for the G3 inventory."""

import os
import os.path as osp
from datetime import date
from pathlib import Path

from dotenv import load_dotenv

from torchcell.literature.manifest import (
    ArtifactRecord,
    RetrievalMethod,
    RetrievalRecord,
    sha256_file,
)
from torchcell.literature.manual_deposit import extend_manifest
from torchcell.literature.retrieve import direct_url

KEY = "suTranscriptomicChangesSingle2023"
URL = (
    "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE201nnn/GSE201387/suppl/"
    "GSE201387_yeast.tpm.tsv.gz"
)


def main() -> None:
    load_dotenv()
    root = Path(osp.join(os.environ["DATA_ROOT"], "torchcell-raw", KEY))
    dest = root / "data" / "GSE201387_yeast.tpm.tsv.gz"
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists():
        dest.write_bytes(direct_url(URL))
    sha = sha256_file(dest)
    record = ArtifactRecord(
        path="data/GSE201387_yeast.tpm.tsv.gz",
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
            retrieved_at=date.today().isoformat(),
        ),
    )
    extend_manifest(
        root,
        [record],
        citation_key=KEY,
        doi="10.1186/s12864-023-09184-w",
        title="Transcriptomic changes in single yeast cells under various stress conditions",
    )
    print(dest, sha)


if __name__ == "__main__":
    main()
