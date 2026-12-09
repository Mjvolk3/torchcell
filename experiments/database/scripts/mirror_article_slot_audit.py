# experiments/database/scripts/mirror_article_slot_audit.py
# [[experiments.database.scripts.mirror_article_slot_audit]]
# https://github.com/Mjvolk3/torchcell/tree/main/experiments/database/scripts/mirror_article_slot_audit.py

"""Read-only audit of the literature mirror for a supplement sitting in the article slot.

Three signals per citation key under ``$DATA_ROOT/torchcell-library/``:

- ``supplement_heading``: one of the first non-blank lines of ``paper.md`` is a
  supplement heading ("Supplementary Material(s)", "Supporting Online Material",
  "Supplementary Information", "Supporting Information").
- ``full_text_in_si``: the manifest records a file under ``si/`` whose source is a
  Zotero attachment titled "Full Text PDF" (titles read from the group library).
- ``paper_pdf_is_si_named``: the Zotero attachment recorded as the source of
  ``paper.pdf`` is a supplement under ``zotero._is_si_attachment``.

Nothing in the mirror or in Zotero is written. Usage, from the repository root:

    python experiments/database/scripts/mirror_article_slot_audit.py

Writes ``experiments/database/results/mirror_article_slot_audit.json`` and ``.csv``.
"""

import csv
import os
import re
from pathlib import Path
from typing import Any, Final

from dotenv import load_dotenv
from pydantic import BaseModel

from torchcell.literature.manifest import MANIFEST_FILENAME, Manifest
from torchcell.literature.zotero import (
    ZoteroConfig,
    ZoteroLibrary,
    _is_full_text,
    _is_si_attachment,
    with_zotero_retry,
)

RESULTS: Final = Path(__file__).resolve().parents[1] / "results"
HEAD_LINES: Final = 5
SUPPLEMENT_HEADING: Final = re.compile(
    r"^#*\s*(supplementary\s+materials?|supporting\s+online\s+material"
    r"|supplementary\s+information|supporting\s+information)\b",
    re.IGNORECASE,
)
ATTACHMENT_SOURCE: Final = re.compile(r"zotero:attachment:([A-Z0-9]{8})")


class Attachment(BaseModel):
    """One Zotero PDF attachment a flagged key's manifest names as a source."""

    path: str
    attachment_key: str
    title: str | None
    filename: str | None
    is_full_text: bool | None
    is_si: bool | None


class KeyFinding(BaseModel):
    """One flagged citation key and the signals that flagged it."""

    citation_key: str
    supplement_heading: bool
    heading_line: str | None
    full_text_in_si: bool
    paper_pdf_is_si_named: bool
    attachments: list[Attachment]


class Audit(BaseModel):
    """The whole audit: what was scanned and every flagged key."""

    library_root: str
    zotero_library_id: str
    n_keys: int
    n_with_paper_md: int
    n_with_manifest: int
    n_zotero_pdf_attachments: int
    n_flagged: int
    findings: list[KeyFinding]


def heading_line(paper_md: Path) -> str | None:
    """The first of the opening non-blank lines that is a supplement heading."""
    seen = 0
    with paper_md.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            if SUPPLEMENT_HEADING.match(line.strip()):
                return line.strip()
            seen += 1
            if seen == HEAD_LINES:
                return None
    return None


def zotero_pdf_attachments(lib: ZoteroLibrary) -> dict[str, dict[str, Any]]:
    """Every PDF attachment of the library by attachment key, one paginated read."""
    items: list[dict[str, Any]] = with_zotero_retry(
        lambda: lib.zot.everything(lib.zot.items(itemType="attachment"))
    )
    return {
        item["key"]: item
        for item in items
        if item["data"].get("contentType") == "application/pdf"
    }


def audit_key(
    key_dir: Path, manifest: Manifest | None, pdfs: dict[str, dict[str, Any]]
) -> KeyFinding | None:
    """The finding for one key directory, or None when no signal fires."""
    paper_md = key_dir / "paper.md"
    line = heading_line(paper_md) if paper_md.is_file() else None
    attachments: list[Attachment] = []
    for record in manifest.files if manifest is not None else []:
        match = ATTACHMENT_SOURCE.fullmatch(record.source or "")
        if match is None:
            continue
        item = pdfs.get(match.group(1))
        attachments.append(
            Attachment(
                path=record.path,
                attachment_key=match.group(1),
                title=item["data"].get("title") if item else None,
                filename=item["data"].get("filename") if item else None,
                is_full_text=_is_full_text(item) if item else None,
                is_si=_is_si_attachment(item) if item else None,
            )
        )
    full_text_in_si = any(a.path.startswith("si/") and a.is_full_text for a in attachments)
    paper_is_si = any(
        a.path == "paper.pdf" and a.is_si and not a.is_full_text for a in attachments
    )
    if line is None and not full_text_in_si and not paper_is_si:
        return None
    return KeyFinding(
        citation_key=key_dir.name,
        supplement_heading=line is not None,
        heading_line=line,
        full_text_in_si=full_text_in_si,
        paper_pdf_is_si_named=paper_is_si,
        attachments=attachments,
    )


def main() -> None:
    load_dotenv()
    root = Path(os.environ["DATA_ROOT"]) / "torchcell-library"
    lib = ZoteroLibrary(ZoteroConfig.from_env())
    pdfs = zotero_pdf_attachments(lib)
    key_dirs = sorted(
        p for p in root.iterdir() if p.is_dir() and not p.name.startswith("_")
    )
    findings: list[KeyFinding] = []
    n_paper_md = n_manifest = 0
    for key_dir in key_dirs:
        n_paper_md += (key_dir / "paper.md").is_file()
        manifest_path = key_dir / MANIFEST_FILENAME
        manifest: Manifest | None = None
        if manifest_path.is_file():
            manifest = Manifest.model_validate_json(manifest_path.read_text())
            n_manifest += 1
        finding = audit_key(key_dir, manifest, pdfs)
        if finding is not None:
            findings.append(finding)
    audit = Audit(
        library_root=str(root),
        zotero_library_id=lib.config.library_id,
        n_keys=len(key_dirs),
        n_with_paper_md=n_paper_md,
        n_with_manifest=n_manifest,
        n_zotero_pdf_attachments=len(pdfs),
        n_flagged=len(findings),
        findings=findings,
    )
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "mirror_article_slot_audit.json").write_text(
        audit.model_dump_json(indent=2) + "\n"
    )
    with (RESULTS / "mirror_article_slot_audit.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "citation_key",
                "supplement_heading",
                "full_text_in_si",
                "paper_pdf_is_si_named",
                "heading_line",
                "paper_pdf_attachment_title",
                "full_text_path",
            ]
        )
        for f in findings:
            paper = next((a for a in f.attachments if a.path == "paper.pdf"), None)
            full = next((a for a in f.attachments if a.is_full_text), None)
            writer.writerow(
                [
                    f.citation_key,
                    f.supplement_heading,
                    f.full_text_in_si,
                    f.paper_pdf_is_si_named,
                    f.heading_line or "",
                    (paper.title if paper else "") or "",
                    full.path if full else "",
                ]
            )
    print(
        f"{audit.n_keys} keys, {audit.n_with_paper_md} with paper.md, "
        f"{audit.n_with_manifest} manifests read, {audit.n_flagged} flagged"
    )
    for f in findings:
        print(
            f.citation_key,
            f"heading={f.supplement_heading}",
            f"full_text_in_si={f.full_text_in_si}",
            f"paper_si_named={f.paper_pdf_is_si_named}",
        )


if __name__ == "__main__":
    main()
