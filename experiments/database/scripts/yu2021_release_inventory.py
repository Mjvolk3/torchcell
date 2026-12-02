# experiments/database/scripts/yu2021_release_inventory.py
# [[experiments.database.scripts.yu2021_release_inventory]]
# https://github.com/Mjvolk3/torchcell/tree/main/experiments/database/scripts/yu2021_release_inventory.py
"""G3 inventory for Yu 2021 (eLife 65722): retrieve Supplementary file 1 and count it.

Pins eLife's Supplementary file 1 (xlsx; sheets a to e) into the raw mirror under
``torchcell-raw/yuQuantifyingAbsoluteGene2021/data/`` with a ``direct_url`` retrieval
record, then prints the gate's inventory (sheet row and column counts) as JSON.

Usage::

    PYTHONPATH=$WT python experiments/database/scripts/yu2021_release_inventory.py
"""

from __future__ import annotations

import json
import os
import os.path as osp
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv

from torchcell.candidates import gates
from torchcell.literature import retrieve
from torchcell.literature.manifest import (
    ArtifactRecord,
    Manifest,
    RetrievalMethod,
    RetrievalRecord,
    sha256_file,
    write_manifest,
)

KEY = "yuQuantifyingAbsoluteGene2021"
URL = "https://cdn.elifesciences.org/articles/65722/elife-65722-supp1-v2.xlsx"
REL = "data/elife-65722-supp1-v2.xlsx"


def main() -> None:
    load_dotenv()
    root = Path(os.environ["DATA_ROOT"]) / "torchcell-raw" / KEY
    dest = root / REL
    if not dest.is_file():
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(retrieve.direct_url(URL))
    sha = sha256_file(dest)
    record = ArtifactRecord(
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
            retrieved_at=datetime.now(timezone.utc).isoformat(),
        ),
    )
    write_manifest(
        root,
        Manifest(
            citation_key=KEY,
            doi="10.7554/eLife.65722",
            title="Quantifying absolute gene expression profiles reveals distinct "
            "regulation of central carbon metabolism genes in yeast",
            files=[record],
            si_data_sources=[URL],
        ),
    )
    inv = gates.inventory(KEY, os.environ["DATA_ROOT"])
    assert inv is not None
    print(json.dumps(inv.model_dump(mode="json"), indent=1)[:4000])


if __name__ == "__main__":
    main()
