# experiments/database/scripts/xiao2014_mirror_paper.py
# [[experiments.database.scripts.xiao2014_mirror_paper]]
# https://github.com/Mjvolk3/torchcell/tree/main/experiments/database/scripts/xiao2014_mirror_paper
"""Deposit Xiao 2014's article PDF and its MinerU 4.2.3 OCR into the raw mirror.

The gate stage mirrored only the Springer/PMC SI (``si/si1.docx``) into
``$DATA_ROOT/torchcell-raw/xiaoGenomewideRNAiScreen2014/``. The loader also needs the
article's Tables 1 and 2 (main-text growth rates), which live in the paper OCR
(``paper.md``) held in the literature mirror
(``$DATA_ROOT/torchcell-library/xiaoGenomewideRNAiScreen2014/``). This copies the
publisher PDF and that OCR into the raw mirror, each sha256-pinned, and rewrites
``manifest.json`` to carry all three artifacts with their provenance (the existing
``si/si1.docx`` record is preserved verbatim).

Idempotent by sha256: a file already present with the pinned digest is kept; one
present with another digest is refused. Run once:

    python experiments/database/scripts/xiao2014_mirror_paper.py
"""

from __future__ import annotations

import hashlib
import os
import shutil
from datetime import UTC, datetime
from pathlib import Path

from dotenv import load_dotenv

from torchcell.literature.manifest import (
    ROLE_PAPER_OCR,
    ROLE_PAPER_PDF,
    ArtifactRecord,
    Manifest,
    ProcessingRecord,
    RetrievalMethod,
    RetrievalRecord,
)

CITATION_KEY = "xiaoGenomewideRNAiScreen2014"
DOI = "10.1186/1754-6834-7-78"
TITLE = (
    "Genome-wide RNAi screen reveals the E3 SUMO-protein ligase gene SIZ1 as a novel "
    "determinant of furfural tolerance in Saccharomyces cerevisiae"
)
PDF_SHA256 = "ed88cbabf41ca3aff61b5e4fd7e69d963df85c7052717de0d4433ef870538c9c"
PAPER_MD_SHA256 = "3ac3d99f39323a1fdcf823b41e7b04c52907922d39848d5d1a6884c62694a77e"
SI_DOCX_SHA256 = "e0fb2efbc3b4088ecca09f2b9b726b8511b44a341f9dd4b2e37f69021be6c4da"
ZOTERO_PDF_ATTACHMENT = "IS82YPKR"
RETRIEVED_AT = "2026-12-07"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    load_dotenv()
    data_root = Path(os.environ["DATA_ROOT"])
    library = data_root / "torchcell-library" / CITATION_KEY
    raw = data_root / "torchcell-raw" / CITATION_KEY

    deposits = (
        (library / "paper.pdf", raw / "paper.pdf", PDF_SHA256),
        (library / "paper.md", raw / "paper.md", PAPER_MD_SHA256),
    )
    for source, dest, expected in deposits:
        actual = _sha256(source)
        if actual != expected:
            raise RuntimeError(
                f"{source} has sha256 {actual}, not the pinned {expected}"
            )
        if dest.exists():
            if _sha256(dest) != expected:
                raise RuntimeError(f"{dest} exists with a different sha256; refusing")
        else:
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, dest)

    si = raw / "si" / "si1.docx"
    if not si.exists() or _sha256(si) != SI_DOCX_SHA256:
        raise RuntimeError(f"the SI docx is missing or altered in the mirror: {si}")

    existing = Manifest.model_validate_json((raw / "manifest.json").read_text())
    si_record = next(f for f in existing.files if f.path == "si/si1.docx")

    files = [
        ArtifactRecord(
            path="paper.pdf",
            role=ROLE_PAPER_PDF,
            bytes=(raw / "paper.pdf").stat().st_size,
            sha256=PDF_SHA256,
            source=f"zotero:attachment:{ZOTERO_PDF_ATTACHMENT}",
            retrieval=RetrievalRecord(
                method=RetrievalMethod.zotero_attachment,
                source_url=f"https://doi.org/{DOI}",
                retriever="torchcell.literature.capture (Zotero attachment mirror)",
                params={
                    "citation_key": CITATION_KEY,
                    "zotero_attachment_key": ZOTERO_PDF_ATTACHMENT,
                },
                sha256=PDF_SHA256,
                retrieved_at=RETRIEVED_AT,
            ),
        ),
        ArtifactRecord(
            path="paper.md",
            role=ROLE_PAPER_OCR,
            bytes=(raw / "paper.md").stat().st_size,
            sha256=PAPER_MD_SHA256,
            source="mineru-ocr",
            processing=ProcessingRecord(
                processor="torchcell.literature.ocr.ocr_pdf",
                tool="mineru",
                version="4.2.3",
                params={
                    "tier": "standard",
                    "method": "auto",
                    "dpi": 200,
                    "note": "copied from the literature mirror's paper.md "
                    "(paper_ocr_provenance.json records MinerU 4.2.3, tier standard)",
                },
                input_sha256=[PDF_SHA256],
            ),
        ),
        si_record,
    ]

    manifest = Manifest(
        citation_key=CITATION_KEY,
        doi=DOI,
        title=TITLE,
        library_id=existing.library_id,
        zotero_item_key=existing.zotero_item_key,
        collections=existing.collections,
        files=files,
        si_data_sources=existing.si_data_sources,
        si_expected=existing.si_expected,
        provenance_complete=False,
        created_at=datetime.now(UTC).isoformat(),
    )
    (raw / "manifest.json").write_text(manifest.model_dump_json(indent=2))
    print(
        f"deposited paper.pdf + paper.md into {raw}; manifest lists {len(files)} files"
    )


if __name__ == "__main__":
    main()
