# experiments/database/scripts/goldstein2025_deposit_raw_mirror.py
# [[experiments.database.scripts.goldstein2025_deposit_raw_mirror]]
# https://github.com/Mjvolk3/torchcell/tree/main/experiments/database/scripts/goldstein2025_deposit_raw_mirror.py
"""Copy the Goldstein 2025 figshare deposit (10.25386/genetics.29150642) into the raw mirror.

Every file is checked against figshare's md5, hashed with sha256, copied to
``$DATA_ROOT/torchcell-raw/goldsteinGlobalEpistasisBudding2025/`` and listed in its
``manifest.json`` with a ``direct_url`` retrieval record. Tables sit under ``data/`` and
the supplement PDF under ``si/``, the prefixes the G3 inventory reads.

Usage::

    python -I experiments/database/scripts/goldstein2025_deposit_raw_mirror.py --dir <scratch>/dl
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import urllib.request
from datetime import UTC, datetime
from pathlib import Path

from torchcell.literature.manifest import (
    ArtifactRecord,
    Manifest,
    RetrievalMethod,
    RetrievalRecord,
)

CITATION_KEY = "goldsteinGlobalEpistasisBudding2025"
DOI = "10.1093/genetics/iyaf136"
ARTICLE = "https://api.figshare.com/v2/articles/29150642"
RETRIEVER = "torchcell.literature.retrieve.direct_url"


def _hash(path: Path, algo: str) -> str:
    h = hashlib.new(algo)
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--data-root", default=os.environ.get("DATA_ROOT"))
    a = ap.parse_args()
    root = Path(a.data_root) / "torchcell-raw" / CITATION_KEY
    root.mkdir(parents=True, exist_ok=True)
    meta = json.load(urllib.request.urlopen(ARTICLE, timeout=60))
    now = datetime.now(UTC).isoformat()
    records: list[ArtifactRecord] = []
    for f in meta["files"]:
        src = Path(a.dir) / f["name"].replace(" ", "_")
        if _hash(src, "md5") != f["computed_md5"]:
            raise RuntimeError(f"{src} md5 differs from figshare {f['computed_md5']}")
        sha = _hash(src, "sha256")
        is_pdf = f["name"].endswith(".pdf")
        rel = ("si/" if is_pdf else "data/") + f["name"].replace(" ", "_")
        dest = root / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists():
            if _hash(dest, "sha256") != sha:
                raise RuntimeError(f"{dest} exists with a different sha256")
        else:
            shutil.copy2(src, dest)
        records.append(
            ArtifactRecord(
                path=rel,
                role="si_pdf" if is_pdf else "si_data",
                bytes=dest.stat().st_size,
                sha256=sha,
                source=f["download_url"],
                original_filename=f["name"],
                retrieval=RetrievalRecord(
                    method=RetrievalMethod.direct_url,
                    source_url=f["download_url"],
                    retriever=RETRIEVER,
                    params={"url": f["download_url"]},
                    sha256=sha,
                    retrieved_at=now,
                ),
            )
        )
    manifest = Manifest(
        citation_key=CITATION_KEY,
        doi=DOI,
        title=meta["title"],
        files=records,
        si_data_sources=["https://doi.org/10.25386/genetics.29150642", ARTICLE],
        provenance_complete=True,
        created_at=now,
    )
    (root / "manifest.json").write_text(manifest.model_dump_json(indent=2))
    print(root, len(records))


if __name__ == "__main__":
    main()
