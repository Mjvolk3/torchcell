# experiments/database/scripts/albert2018_retrieve_source_data.py
"""Retrieve Albert 2018 (eLife 35471) Source data 1-3 into the raw mirror and pin them.

Source data 1 expression values, 2 covariates, 3 genotypes (the files a loader consumes).
URLs come from https://api.elifesciences.org/articles/35471 (eLife CDN, scriptable).
Run: python experiments/database/scripts/albert2018_retrieve_source_data.py
"""

import os
from datetime import date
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
from torchcell.literature.si_data import download_file

KEY = "albertGeneticsTransregulatoryVariation2018"
BASE = "https://cdn.elifesciences.org/articles/35471/"
FILES = (
    "elife-35471-data1-v2.zip",
    "elife-35471-data2-v2.xlsx",
    "elife-35471-data3-v2.zip",
)

load_dotenv()
root = Path(os.environ["DATA_ROOT"]) / "torchcell-raw" / KEY
records = []
for name in FILES:
    dest = download_file(BASE + name, root / "data" / name)
    sha = sha256_file(dest)
    records.append(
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
                retrieved_at=date.today().isoformat(),
            ),
        )
    )
write_manifest(
    root,
    Manifest(
        citation_key=KEY,
        doi="10.7554/eLife.35471",
        title="Genetics of trans-regulatory variation in gene expression",
        files=records,
    ),
)
print(root, [r.sha256[:12] for r in records])
