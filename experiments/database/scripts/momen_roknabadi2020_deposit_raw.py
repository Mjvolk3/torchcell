# experiments/database/scripts/momen_roknabadi2020_deposit_raw.py
"""Deposit the raw mirror for Momen-Roknabadi 2020: re-fetch each SI data file from the
PMC Article Datasets bucket, verify it against the library mirror sha256, write the
files and ``manifest.json`` under ``$DATA_ROOT/torchcell-raw/<key>/``.
"""

import hashlib
import os
import os.path as osp
from datetime import UTC, datetime

from dotenv import load_dotenv

from torchcell.literature.manifest import ArtifactRecord, Manifest, RetrievalRecord
from torchcell.literature.retrieve import pmc_cloud_object, pmc_cloud_url

KEY = "momen-roknabadiInducibleCRISPRInterference2020"
DOI = "10.1038/s42003-020-01452-9"
TITLE = (
    "An inducible CRISPR interference library for genetic interrogation of "
    "Saccharomyces cerevisiae biology"
)
PMC = "PMC7695836.1"
FILES = {  # relpath -> (MOESM file, sha256 recorded in the library mirror)
    "si/si4.xlsx": ("42003_2020_1452_MOESM4_ESM.xlsx", "2a18cede977a205b24992daaf09d65e7cf4604927f933ea379468d4b16efab0c"),
    "si/si5.csv": ("42003_2020_1452_MOESM5_ESM.csv", "53f9e45fbc85e8bbd09341493fc0b989223a6e6543951aa9a30886e54e84e761"),
    "si/si6.csv": ("42003_2020_1452_MOESM6_ESM.csv", "0fa51859d167938723434a9d427856479b38733148b3bed72ebc31c4f9a7323f"),
    "si/si7.csv": ("42003_2020_1452_MOESM7_ESM.csv", "1b01c499fc43423b7fa382c233774db65c7f9bb314e793c5470fb4a980f71b90"),
    "si/si8.xls": ("42003_2020_1452_MOESM8_ESM.xls", "cb845a039a8d5415d600e5df04e2e8028cc98f0a85658c5af7ad93d4c998fd6b"),
    "si/si9.csv": ("42003_2020_1452_MOESM9_ESM.csv", "1315764badc9a3974c69c1c5a2cd7c9ad9aeaa61eb38fc2e56a4e494c77303d9"),
}


def main() -> None:
    load_dotenv()
    root = osp.join(os.environ["DATA_ROOT"], "torchcell-raw", KEY)
    now = datetime.now(UTC).isoformat()
    records = []
    for rel, (name, sha) in FILES.items():
        obj = f"{PMC}/{name}"
        data = pmc_cloud_object(obj)
        got = hashlib.sha256(data).hexdigest()
        if got != sha:
            raise RuntimeError(f"{rel}: fetched sha256 {got} != library {sha}")
        dest = osp.join(root, rel)
        os.makedirs(osp.dirname(dest), exist_ok=True)
        with open(dest, "wb") as fh:
            fh.write(data)
        url = pmc_cloud_url(obj)
        records.append(
            ArtifactRecord(
                path=rel,
                role="si_data",
                bytes=len(data),
                sha256=got,
                source=url,
                original_filename=name,
                retrieval=RetrievalRecord(
                    method="pmc_cloud",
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
        si_data_sources=["https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE159409"],
        provenance_complete=True,
        created_at=now,
    )
    with open(osp.join(root, "manifest.json"), "w") as fh:
        fh.write(manifest.model_dump_json(indent=2))
    print(f"deposited {len(records)} files to {root}")


if __name__ == "__main__":
    main()
