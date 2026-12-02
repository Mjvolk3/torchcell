# experiments/database/scripts/blank2005_g3_inventory.py
"""G3 inventory for Blank 2005: write the raw-mirror manifest for the three Springer ESM
files and count the released per-mutant flux sheets and reactions.

Run from the repo root with the worktree on PYTHONPATH. The files were fetched from
static-content.springer.com (springer_esm, directly scriptable) on 2026-12-02.
"""

import hashlib
import os
import os.path as osp
from datetime import UTC, datetime

import xlrd
from dotenv import load_dotenv

from torchcell.literature.manifest import (
    ArtifactRecord,
    Manifest,
    ROLE_SI_DATA,
    RetrievalMethod,
    RetrievalRecord,
)

CK = "blankLargescale13CfluxAnalysis2005"
BASE = "https://static-content.springer.com/esm/art%3A10.1186%2Fgb-2005-6-6-r49/MediaObjects/"
FILES = [
    ("13059_2005_1084_MOESM1_ESM.xls", "Additional data file 1: reaction classification"),
    ("13059_2005_1084_MOESM2_ESM.doc", "Additional data file 2: flux model"),
    ("13059_2005_1084_MOESM3_ESM.xls", "Additional data file 3: per-mutant net fluxes"),
]


def main() -> None:
    load_dotenv()
    root = osp.join(os.environ["DATA_ROOT"], "torchcell-raw", CK)
    now = datetime.now(UTC).isoformat()
    recs = []
    for name, _ in FILES:
        p = osp.join(root, "data", name)
        sha = hashlib.sha256(open(p, "rb").read()).hexdigest()
        url = BASE + name
        recs.append(
            ArtifactRecord(
                path=f"data/{name}",
                role=ROLE_SI_DATA,
                bytes=osp.getsize(p),
                sha256=sha,
                source=url,
                retrieval=RetrievalRecord(
                    method=RetrievalMethod.springer_esm,
                    source_url=url,
                    retriever="torchcell.literature.retrieve.springer_esm",
                    params={"url": url},
                    sha256=sha,
                    retrieved_at=now,
                ),
            )
        )
    m = Manifest(
        citation_key=CK,
        doi="10.1186/gb-2005-6-6-r49",
        title="Large-scale 13C-flux analysis reveals mechanistic principles of metabolic network robustness to null mutations in yeast",
        files=recs,
        si_data_sources=[BASE + n for n, _ in FILES],
        si_expected=[d for _, d in FILES],
        provenance_complete=True,
        created_at=now,
    )
    with open(osp.join(root, "manifest.json"), "w") as f:
        f.write(m.model_dump_json(indent=2))
    wb = xlrd.open_workbook(osp.join(root, "data", FILES[2][0]))
    total = 0
    for s in wb.sheets():
        n = sum(
            1
            for r in range(9, s.nrows)
            if s.cell_value(r, 1) in ("i", "r") and isinstance(s.cell_value(r, 3), float)
        )
        total += n
        print(s.name, s.cell_value(2, 1), n)
    print("sheets", len(wb.sheets()), "reaction flux rows", total)


if __name__ == "__main__":
    main()
