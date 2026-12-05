# experiments/database/scripts/sun2013_deposit_raw.py
# [[experiments.database.scripts.sun2013_deposit_raw]]
# https://github.com/Mjvolk3/torchcell/tree/main/experiments/database/scripts/sun2013_deposit_raw.py
"""Deposit the Sun 2013 SI files into the raw mirror, reusing the library mirror's records.

The five Mol Cell SI files (mmc1-mmc5) were fetched by
``torchcell.literature.retrieve.elsevier_mmc`` into the library mirror, which recorded the
retrieval and sha256 of each. This copies them (sha256 verified, idempotent) into
``torchcell-raw/<key>/si/`` and writes the raw mirror manifest with those records.
"""

import os
import os.path as osp
import shutil
from datetime import UTC, datetime

from dotenv import load_dotenv

from torchcell.data.experiment_dataset import file_sha256
from torchcell.literature.manifest import Manifest

load_dotenv()
KEY = "sunGlobalAnalysisEukaryotic2013"
FILES = ["si/si1.pdf", "si/si2.xlsx", "si/si3.txt", "si/si4.txt", "si/si5.txt"]
root = os.environ["DATA_ROOT"]
lib = osp.join(root, "torchcell-library", KEY)
raw = osp.join(root, "torchcell-raw", KEY)

with open(osp.join(lib, "manifest.json")) as fh:
    src = Manifest.model_validate_json(fh.read())
by_path = {f.path: f for f in src.files}
records = []
for rel in FILES:
    rec = by_path[rel]
    if file_sha256(osp.join(lib, rel)) != rec.sha256:
        raise RuntimeError(f"{rel}: library file differs from its recorded sha256")
    dest = osp.join(raw, rel)
    os.makedirs(osp.dirname(dest), exist_ok=True)
    if osp.exists(dest):
        if file_sha256(dest) != rec.sha256:
            raise RuntimeError(f"{dest} exists with a different sha256")
    else:
        shutil.copy2(osp.join(lib, rel), dest)
    records.append(rec)

manifest = Manifest(
    citation_key=KEY,
    doi=src.doi,
    title=src.title,
    files=records,
    si_data_sources=src.si_data_sources,
    si_expected=[],
    provenance_complete=True,
    created_at=datetime.now(UTC).isoformat(),
)
with open(osp.join(raw, "manifest.json"), "w") as fh:
    fh.write(manifest.model_dump_json(indent=2))
print("deposited", len(records), "files to", raw)
