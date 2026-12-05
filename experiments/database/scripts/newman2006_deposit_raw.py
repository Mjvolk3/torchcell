# experiments/database/scripts/newman2006_deposit_raw.py
"""Fetch the Newman 2006 data supplements (S1, S2) from Springer ESM into the raw mirror.

Usage: PYTHONPATH=<worktree> python experiments/database/scripts/newman2006_deposit_raw.py [DATA_ROOT]
"""

import hashlib
import os
import sys
from datetime import UTC, datetime
from pathlib import Path

from torchcell.literature.manifest import ROLE_RAW_DATA, ArtifactRecord, Manifest, RetrievalRecord
from torchcell.literature.retrieve import springer_esm

CK = "newmanSinglecellProteomicAnalysis2006"
BASE = "https://static-content.springer.com/esm/art%3A10.1038%2Fnature04785/MediaObjects/"
FILES = {
    "si/si3.xls": ("41586_2006_BFnature04785_MOESM3_ESM.xls", "8bbda9e9b7779273d6ad49c5e849f66fd3bfd6afce15aa530accd1e5713e14ab"),
    "si/si4.xls": ("41586_2006_BFnature04785_MOESM4_ESM.xls", "f3485f6542e6e62d99bdc8dad1e6d0efb0e658afe99bb3af56614b2f834fa17f"),
}
root = Path(sys.argv[1] if len(sys.argv) > 1 else os.environ["DATA_ROOT"]) / "torchcell-raw" / CK
now = datetime.now(UTC).isoformat()
records = []
for rel, (name, want) in FILES.items():
    url = BASE + name
    data = springer_esm(url)
    got = hashlib.sha256(data).hexdigest()
    if got != want:
        raise RuntimeError(f"{rel}: sha256 {got} != pinned {want}")
    dest = root / rel
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(data)
    records.append(ArtifactRecord(
        path=rel, role=ROLE_RAW_DATA, bytes=len(data), sha256=got, source=url,
        original_filename=name,
        retrieval=RetrievalRecord(method="springer_esm", source_url=url,
            retriever="torchcell.literature.retrieve.springer_esm",
            params={"url": url}, sha256=got, retrieved_at=now),
    ))
m = Manifest(citation_key=CK, doi="10.1038/nature04785",
    title="Single-cell proteomic analysis of S. cerevisiae reveals the architecture of biological noise",
    files=records, si_data_sources=[BASE + n for n, _ in FILES.values()],
    si_expected=[], provenance_complete=True, created_at=now)
(root / "manifest.json").write_text(m.model_dump_json(indent=2))
print(root, [r.sha256[:12] for r in records])
