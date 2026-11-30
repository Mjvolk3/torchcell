# experiments/database/scripts/mukherjee2021_raw_mirror_manifest.py
"""Write the raw-mirror manifest for Mukherjee 2021 (CRISPRi x acetic acid).

The paper's Data availability statement points at the authors' GitHub repository; the
five BIG_DATA workbooks were downloaded from it into
$DATA_ROOT/torchcell-raw/<key>/data/ and are pinned here by sha256.
Run: python experiments/database/scripts/mukherjee2021_raw_mirror_manifest.py
"""

import os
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

KEY = "mukherjeeCRISPRInterferenceScreen2021"
BASE = "https://raw.githubusercontent.com/mukherjeevaskar267/CRISPRi_Screening_AceticAcid/main/BIG_DATA/"
FILES = ["Data1.xlsx", "Data2.xlsx", "Data3.xlsx", "Data4.xlsx", "Data5.xlsx"]
RETRIEVED_AT = "2026-11-30"


def main() -> None:
    load_dotenv()
    root = Path(os.environ["DATA_ROOT"]) / "torchcell-raw" / KEY
    records = []
    for name in FILES:
        path = root / "data" / name
        sha = sha256_file(path)
        url = BASE + name
        records.append(
            ArtifactRecord(
                path=f"data/{name}",
                role="raw_data",
                bytes=path.stat().st_size,
                sha256=sha,
                source=url,
                retrieval=RetrievalRecord(
                    method=RetrievalMethod.direct_url,
                    source_url=url,
                    retriever="torchcell.literature.retrieve.direct_url",
                    params={"url": url},
                    sha256=sha,
                    retrieved_at=RETRIEVED_AT,
                ),
            )
        )
    manifest = Manifest(
        citation_key=KEY,
        doi="10.1128/msystems.00418-21",
        title="A CRISPR Interference Screen of Essential Genes Reveals that Proteasome Regulation Dictates Acetic Acid Tolerance in Saccharomyces cerevisiae",
        files=records,
    )
    print(write_manifest(root, manifest))


if __name__ == "__main__":
    main()
