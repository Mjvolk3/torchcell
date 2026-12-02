#!/usr/bin/env python
# experiments/database/scripts/aulakh2025_release_inventory.py
# [[experiments.database.scripts.aulakh2025_release_inventory]]
# https://github.com/Mjvolk3/torchcell/tree/main/experiments/database/scripts/aulakh2025_release_inventory.py
r"""G3 inventory of the Aulakh 2025 Zenodo deposit.

Fetches the two supplementary workbooks of the Zenodo record the paper names
(concept DOI 10.5281/zenodo.10708991, which resolves to record 18428635), pins their
sha256 in the raw-mirror manifest, and counts rows per sheet. Run from the repo root::

    python experiments/database/scripts/aulakh2025_release_inventory.py

Writes ``experiments/database/results/aulakh2025_release_inventory.json``.
"""

from __future__ import annotations

import json
import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd
from dotenv import load_dotenv

from torchcell.literature.manifest import (
    ROLE_SI_DATA,
    ArtifactRecord,
    Manifest,
    RetrievalMethod,
    RetrievalRecord,
    sha256_file,
)
from torchcell.literature.retrieve import direct_url

KEY = "aulakhMolecularLandscapeCellular2025"
DOI = "10.1016/j.cels.2025.101319"
RECORD = "https://zenodo.org/api/records/18428635/files/{}/content"
FILES = (
    "metallica_manuscript_supplementary_tables.xlsx",
    "metallica_manuscript_supplementary_tables_M.xlsx",
)


def main() -> None:
    load_dotenv()
    root = Path(os.environ["DATA_ROOT"]) / "torchcell-raw" / KEY
    (root / "si").mkdir(parents=True, exist_ok=True)
    today = datetime.now(UTC).date().isoformat()
    records = []
    inventory: dict[str, dict[str, Any]] = {}
    for name in FILES:
        dest = root / "si" / name
        url = RECORD.format(name)
        if not dest.exists():
            dest.write_bytes(direct_url(url))
        digest = sha256_file(dest)
        records.append(
            ArtifactRecord(
                path=f"si/{name}",
                role=ROLE_SI_DATA,
                bytes=dest.stat().st_size,
                sha256=digest,
                source=url,
                retrieval=RetrievalRecord(
                    method=RetrievalMethod.direct_url,
                    source_url=url,
                    retriever="torchcell.literature.retrieve.direct_url",
                    params={"url": url},
                    sha256=digest,
                    retrieved_at=today,
                ),
            )
        )
        sheets = pd.read_excel(dest, sheet_name=None, header=None)
        inventory[name] = {
            "sha256": digest,
            "sheets": {
                k: [int(v.shape[0] - 1), int(v.shape[1])] for k, v in sheets.items()
            },
        }
    (root / "manifest.json").write_text(
        Manifest(
            citation_key=KEY,
            doi=DOI,
            title="The molecular landscape of cellular metal ion biology",
            library_id="6582362",
            zotero_item_key="Q6HFG4YN",
            files=records,
            si_data_sources=[],
            si_expected=[],
            provenance_complete=True,
            created_at=datetime.now(UTC).isoformat(),
        ).model_dump_json(indent=2)
    )
    st = pd.read_excel(root / "si" / FILES[0], sheet_name="ST_15")
    inventory["ST_15_summary"] = {
        "rows": int(len(st)),
        "orfs": int(st.ORF.nunique()),
        "conditions": sorted(st.condition.unique()),
        "duplicate_orf_condition": int(st.duplicated(["ORF", "condition"]).sum()),
        "observation_count_min": int(st.observation_count.min()),
    }
    out = Path("experiments/database/results/aulakh2025_release_inventory.json")
    out.write_text(json.dumps(inventory, indent=2, default=str))


if __name__ == "__main__":
    main()
