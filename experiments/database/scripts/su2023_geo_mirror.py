# experiments/database/scripts/su2023_geo_mirror.py
"""Mirror the Su 2023 GEO release (GSE201387) into the raw mirror.

Four files: the TPM matrix, the per-library HTSeq count archive, and the two
per-platform series matrices that carry each library's treatment and sample type.
"""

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
GEO = "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE201nnn/GSE201387"
URLS = (
    f"{GEO}/suppl/GSE201387_yeast.tpm.tsv.gz",
    f"{GEO}/suppl/GSE201387_RAW.tar",
    f"{GEO}/matrix/GSE201387-GPL13821_series_matrix.txt.gz",
    f"{GEO}/matrix/GSE201387-GPL17342_series_matrix.txt.gz",
)


def main() -> None:
    load_dotenv()
    root = Path(osp.join(os.environ["DATA_ROOT"], "torchcell-raw", KEY))
    records = []
    for url in URLS:
        name = url.rsplit("/", 1)[1]
        dest = root / "data" / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        if not dest.exists():
            dest.write_bytes(direct_url(url))
        sha = sha256_file(dest)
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
                    retrieved_at=date.today().isoformat(),
                ),
            )
        )
        print(dest, sha)
    extend_manifest(
        root,
        records,
        citation_key=KEY,
        doi="10.1186/s12864-023-09184-w",
        title="Transcriptomic changes in single yeast cells under various stress conditions",
    )


if __name__ == "__main__":
    main()
