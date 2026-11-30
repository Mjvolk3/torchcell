# experiments/database/scripts/mcglincy2021_fetch_raw.py
# [[experiments.database.scripts.mcglincy2021_fetch_raw]]
# https://github.com/Mjvolk3/torchcell/tree/main/experiments/database/scripts/mcglincy2021_fetch_raw.py
"""Fetch the McGlincy 2021 SI files into the raw mirror and write its manifest.json.

Each file is read from the PMC Article Datasets bucket with
``torchcell.literature.retrieve.pmc_cloud_object``, checked against the sha256 the
library mirror recorded for the same object, and deposited with a per-file record.
"""

import hashlib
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
)
from torchcell.literature.retrieve import pmc_cloud_object, pmc_cloud_url

load_dotenv()
KEY = "mcglincyGenomescaleCRISPRInterference2021"
DOI = "10.1186/s12864-021-07518-0"
TITLE = "A genome-scale CRISPR interference guide library enables comprehensive phenotypic profiling in yeast"
PREFIX = "PMC7986282.1/12864_2021_7518_MOESM"
#: relpath -> (MOESM number, extension, role, sha256 recorded by the library mirror)
FILES = {
    "si/si1.txt": (1, "txt", "si_data", "85130f3d25a6e37ddeb4918e1c2833b1da40233ae8108687c462022786ccb5c4"),
    "si/si2.pdf": (2, "pdf", "si_pdf", "1ef74f495d5f176c1b3d239bb11f5730bbc9570f005b351a52aa5283b9a651d4"),
    "si/si3.txt": (3, "txt", "si_data", "859979e7f24432e67ca488fde80bfec3a15020ec6a3a8bd5c4ab2519b6df1d4f"),
    "si/si4.txt": (4, "txt", "si_data", "573bdfee7b6d9d134798835a9b2b878641fe96adee5926c0edd6cd0efb366c17"),
    "si/si5.txt": (5, "txt", "si_data", "7a6b3643f1b9ec17c212cd6d5d1932f8213e56259ec616257f82212edeeed41c"),
    "si/si6.xlsx": (6, "xlsx", "si_data", "a4905ea5b8f823d72332d8e72a15aa43a0750c22aa59b442e07581da52623ad7"),
    "si/si7.pdf": (7, "pdf", "si_pdf", "827193364c208042656d2a3131d14b269e93a60d9692c115d6b0f1b6b4637ce9"),
    "si/si8.pdf": (8, "pdf", "si_pdf", "9186ec046e4c7c25037786fe3af49d978d7cf58b07929a9b589ec15a1255fe6c"),
}


def main() -> None:
    root = Path(os.environ["DATA_ROOT"]) / "torchcell-raw" / KEY
    now = datetime.now(UTC).isoformat()
    records = []
    for rel, (n, ext, role, want) in FILES.items():
        obj = f"{PREFIX}{n}_ESM.{ext}"
        data = pmc_cloud_object(obj)
        got = hashlib.sha256(data).hexdigest()
        if got != want:
            raise RuntimeError(f"{rel}: sha256 {got} != library {want}")
        dest = root / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)
        url = pmc_cloud_url(obj)
        records.append(
            ArtifactRecord(
                path=rel,
                role=role,
                bytes=len(data),
                sha256=got,
                source=url,
                original_filename=osp.basename(obj),
                retrieval=RetrievalRecord(
                    method=RetrievalMethod.pmc_cloud,
                    source_url=url,
                    retriever="torchcell.literature.retrieve.pmc_cloud_object",
                    params={"key": obj},
                    sha256=got,
                    retrieved_at=now,
                ),
            )
        )
    manifest = Manifest(
        citation_key=KEY,
        doi=DOI,
        title=TITLE,
        files=records,
        si_data_sources=[pmc_cloud_url(f"{PREFIX}1_ESM.txt").rsplit("/", 1)[0]],
        created_at=now,
    )
    (root / "manifest.json").write_text(manifest.model_dump_json(indent=2))
    print(f"deposited {len(records)} files under {root}")


if __name__ == "__main__":
    main()
