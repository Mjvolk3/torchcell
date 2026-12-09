# experiments/database/scripts/lee2014_article_slot_repair.py
# [[experiments.database.scripts.lee2014_article_slot_repair]]
# https://github.com/Mjvolk3/torchcell/tree/main/experiments/database/scripts/lee2014_article_slot_repair.py

"""Put the Lee 2014 article in the article slot of its mirror key, by moving files.

Before: ``paper.pdf`` of ``leeMappingCellularResponse2014`` was the corrected
Supplementary Materials PDF (Zotero attachment BHWSNAU4, ``lee.sm.v2.pdf``) and
``si/si2.pdf`` was the article (8RWWPSFH, "Full Text PDF"). This script swaps the two
PDFs and everything MinerU wrote for each (markdown, layout JSON, OCR provenance,
figures), in the primary tree and in every ``ocr/<variant>/`` tree. ``si/si1.*`` and
the deposited ``si/si3.xlsx`` to ``si/si13.xlsx`` do not move.

No byte of a PDF, markdown, layout file or figure changes: each file is renamed, and
its sha256 after the move is checked against the manifest record it had before. The
figures move so that the references inside each markdown keep resolving without an
edit: the article's ``images/si2/<file>`` now sits at the key root, the corrected
supplement's flat ``images/<file>`` now sits under ``si/``.

Three small files are rewritten because they state the layout: ``manifest.json``
(records re-keyed with ``manifest.file_record``), each variant's
``versioned_ocr.json`` (entries re-pointed) and the root ``SHA256SUMS``. The previous
bytes of each go through ``trash`` first.

Usage, from the repository root (dry run unless ``--apply``):

    python experiments/database/scripts/lee2014_article_slot_repair.py [--apply]

Writes ``experiments/database/results/lee2014_article_slot_repair.json``.
"""

import argparse
import os
import subprocess
from pathlib import Path
from typing import Final

from dotenv import load_dotenv
from pydantic import BaseModel

from torchcell.literature._run_mineru import IMAGE_REF
from torchcell.literature.manifest import (
    MANIFEST_FILENAME,
    OCR_VERSIONS_DIR,
    VERSIONED_OCR_LEDGER,
    ArtifactRecord,
    Manifest,
    file_record,
    sha256_file,
    write_manifest,
)
from torchcell.literature.ocr_backfill import VersionedOcrLedger

KEY: Final = "leeMappingCellularResponse2014"
RESULTS: Final = Path(__file__).resolve().parents[1] / "results"
STAGING: Final = "__article_slot_repair_staging__"
ROOT_CHECKSUMS: Final = "SHA256SUMS"

# sha256 of the three PDFs, measured 2026-12-09 before the move.
ARTICLE_SHA: Final = "01e3cc7bfb440a27c03ce8388c9ec2c9524ac4c649f49d025859a35e7efeb91e"
CORRECTED_SM_SHA: Final = (
    "d0c1a4f7b2c594f3e931fd357e06bce583842bdd4db60822992dca31a73366ca"
)
FIRST_SM_SHA: Final = "3ebc5cd1c4c165ad17476c7ef8b7de2b621b1c734192ad9f46bc03069c90aca9"

# One file name of the article slot <-> its name in the si2 slot, in one OCR tree.
_PAIRS: Final = (
    ("paper.pdf", "si/si2.pdf"),
    ("paper.md", "si/si2.md"),
    ("paper_content_list.json", "si/si2_content_list.json"),
    ("paper_middle.json", "si/si2_middle.json"),
    ("paper_ocr_provenance.json", "si/si2_ocr_provenance.json"),
)
_SWAP: Final = {a: b for a, b in _PAIRS} | {b: a for a, b in _PAIRS}
_STALE_NOTE: Final = "paper.pdf of this key is the corrected Supplementary Materials"
NEW_NOTE: Final = (
    "paper.pdf is the article (Zotero attachment 8RWWPSFH, 'Full Text PDF', 5 pages); "
    "si/si1.pdf is the first Supplementary Materials PDF (lee.sm.pdf, 73 pages) and "
    "si/si2.pdf is the corrected one (lee.sm.v2.pdf, 87 pages). Until 2026-12-09 the "
    "corrected supplement sat at paper.pdf and the article at si/si2.pdf; the two were "
    "swapped with their OCR by "
    "experiments/database/scripts/lee2014_article_slot_repair.py, every byte unchanged"
)


class Move(BaseModel):
    """One file that changed its path; its bytes did not change."""

    before: str
    after: str
    bytes: int
    sha256: str


class Repair(BaseModel):
    """What the repair did, for the record in ``experiments/database/results``."""

    citation_key: str
    applied: bool
    n_moved: int
    n_figures_moved: int
    moves: list[Move]
    rewritten: list[str]
    trashed: list[str]
    unmoved_checked: dict[str, str]


def moved_inner(inner: str) -> str:
    """Where a path inside one OCR tree (primary or a variant) goes."""
    if inner in _SWAP:
        return _SWAP[inner]
    parts = inner.split("/")
    if parts[0] == "images" and len(parts) == 2:
        return f"si/images/{parts[1]}"
    if parts[:3] == ["si", "images", "si2"] and len(parts) == 4:
        return f"images/si2/{parts[3]}"
    return inner


def moved(rel: str) -> str:
    """Where a key-relative path goes: the same rule inside each ``ocr/<variant>/``."""
    parts = rel.split("/", 2)
    if len(parts) == 3 and parts[0] == OCR_VERSIONS_DIR:
        return f"{parts[0]}/{parts[1]}/{moved_inner(parts[2])}"
    return moved_inner(rel)


def figure_refs(md: Path) -> list[str]:
    """Every ``images/<name>`` a markdown file references."""
    text = md.read_text(encoding="utf-8")
    return [f"images/{m.group('name')}" for m in IMAGE_REF.finditer(text)]


def check_before(key_dir: Path, manifest: Manifest) -> None:
    """Refuse unless the key is in the measured wrong layout and the manifest is true."""
    pins = {
        "paper.pdf": CORRECTED_SM_SHA,
        "si/si1.pdf": FIRST_SM_SHA,
        "si/si2.pdf": ARTICLE_SHA,
    }
    for rel, sha in pins.items():
        got = sha256_file(key_dir / rel)
        if got != sha:
            raise SystemExit(f"{rel}: sha256 {got}, expected {sha}; not the old layout")
    for record in manifest.files:
        if sha256_file(key_dir / record.path) != record.sha256:
            raise SystemExit(f"{record.path}: bytes differ from the manifest record")
    targets = {moved(r.path) for r in manifest.files}
    if len(targets) != len(manifest.files):
        raise SystemExit("two records map to one path")


def check_figures(key_dir: Path) -> None:
    """Every figure reference of every markdown in the key resolves beside it."""
    mds = [key_dir / "paper.md", *sorted((key_dir / "si").glob("si*.md"))]
    for variant in sorted((key_dir / OCR_VERSIONS_DIR).iterdir()):
        mds += [variant / "paper.md", *sorted((variant / "si").glob("si*.md"))]
    for md in mds:
        missing = [r for r in figure_refs(md) if not (md.parent / r).is_file()]
        if missing:
            raise SystemExit(f"{md}: {len(missing)} figure reference(s) unresolved")


def trash(path: Path) -> None:
    """Move ``path`` into the graveyard; its previous bytes stay restorable."""
    subprocess.run(["trash", str(path)], check=True)


def apply_moves(key_dir: Path, moves: list[Move]) -> None:
    """Rename every moved file through a staging directory, so a swap cannot collide."""
    staging = key_dir / STAGING
    staging.mkdir()
    for i, move in enumerate(moves):
        (key_dir / move.before).rename(staging / str(i))
    for i, move in enumerate(moves):
        dest = key_dir / move.after
        dest.parent.mkdir(parents=True, exist_ok=True)
        (staging / str(i)).rename(dest)
    staging.rmdir()
    for emptied in [key_dir / "si/images/si2"] + [
        v / "si/images/si2" for v in sorted((key_dir / OCR_VERSIONS_DIR).iterdir())
    ]:
        if emptied.is_dir() and not any(emptied.iterdir()):
            emptied.rmdir()


def rewrite_ledgers(key_dir: Path) -> list[str]:
    """Re-point each variant ledger's ``pdf`` and ``markdown`` at the moved files."""
    rewritten: list[str] = []
    for path in sorted((key_dir / OCR_VERSIONS_DIR).glob(f"*/{VERSIONED_OCR_LEDGER}")):
        ledger = VersionedOcrLedger.model_validate_json(path.read_text())
        for entry in ledger.entries:
            entry.pdf = moved(entry.pdf)
            entry.markdown = moved(entry.markdown)
            if sha256_file(key_dir / entry.pdf) != entry.pdf_sha256:
                raise SystemExit(f"{path}: {entry.pdf} is not the PDF the entry pins")
            if sha256_file(key_dir / entry.markdown) != entry.markdown_sha256:
                raise SystemExit(f"{path}: {entry.markdown} is not the pinned markdown")
        trash(path)
        path.write_text(ledger.model_dump_json(indent=2))
        rewritten.append(str(path.relative_to(key_dir)))
    return rewritten


def rekeyed_manifest(key_dir: Path, old: Manifest) -> Manifest:
    """The old manifest with every record at its new path, rebuilt by ``file_record``."""
    ledgers = {
        str(p.relative_to(key_dir))
        for p in (key_dir / OCR_VERSIONS_DIR).glob(f"*/{VERSIONED_OCR_LEDGER}")
    }
    records: list[ArtifactRecord] = []
    for record in old.files:
        rel = moved(record.path)
        new = file_record(
            key_dir,
            key_dir / rel,
            source=None if record.source == "mineru-ocr" else record.source,
            zotero_md5=record.zotero_md5,
        )
        new.retrieval = record.retrieval
        if rel not in ledgers and new.sha256 != record.sha256:
            raise SystemExit(f"{record.path} -> {rel}: sha256 changed in the move")
        if new.processing != record.processing or new.source != record.source:
            raise SystemExit(f"{record.path} -> {rel}: source or processing changed")
        records.append(new)
    records.sort(key=lambda r: r.path)
    notes = [NEW_NOTE if n.startswith(_STALE_NOTE) else n for n in old.si_expected]
    if NEW_NOTE not in notes:
        raise SystemExit("the manifest's note on the swapped slots was not found")
    return old.model_copy(update={"files": records, "si_expected": notes})


def write_root_checksums(key_dir: Path) -> None:
    """``SHA256SUMS`` at the key root: the three PDFs and their primary markdown."""
    path = key_dir / ROOT_CHECKSUMS
    names = ["paper.md", "paper.pdf", "si/si1.md", "si/si1.pdf", "si/si2.md"]
    names.append("si/si2.pdf")
    trash(path)
    path.write_text("".join(f"{sha256_file(key_dir / n)}  {n}\n" for n in names))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apply", action="store_true", help="move the files")
    args = parser.parse_args()
    load_dotenv()
    key_dir = Path(os.environ["DATA_ROOT"]) / "torchcell-library" / KEY
    manifest_path = key_dir / MANIFEST_FILENAME
    old = Manifest.model_validate_json(manifest_path.read_text())
    check_before(key_dir, old)
    check_figures(key_dir)
    moves = [
        Move(before=r.path, after=moved(r.path), bytes=r.bytes, sha256=r.sha256)
        for r in old.files
        if moved(r.path) != r.path
    ]
    unmoved = {
        r.path: r.sha256
        for r in old.files
        if r.path.startswith(("si/si1.", "si/si")) and r.path.endswith((".xlsx", "1.pdf"))
    }
    rewritten: list[str] = []
    trashed: list[str] = []
    if args.apply:
        apply_moves(key_dir, moves)
        rewritten = rewrite_ledgers(key_dir)
        new = rekeyed_manifest(key_dir, old)
        trash(manifest_path)
        write_manifest(key_dir, new)
        write_root_checksums(key_dir)
        rewritten += [MANIFEST_FILENAME, ROOT_CHECKSUMS]
        trashed = list(rewritten)
        check_figures(key_dir)
        if sha256_file(key_dir / "paper.pdf") != ARTICLE_SHA:
            raise SystemExit("paper.pdf is not the article after the move")
        for rel, sha in unmoved.items():
            if sha256_file(key_dir / rel) != sha:
                raise SystemExit(f"{rel}: an unmoved file changed")
    is_figure = [m for m in moves if "/images/" in f"/{m.before}"]
    repair = Repair(
        citation_key=KEY,
        applied=args.apply,
        n_moved=len(moves),
        n_figures_moved=len(is_figure),
        moves=[m for m in moves if m not in is_figure],
        rewritten=rewritten,
        trashed=trashed,
        unmoved_checked=unmoved,
    )
    if args.apply:
        RESULTS.mkdir(parents=True, exist_ok=True)
        (RESULTS / "lee2014_article_slot_repair.json").write_text(
            repair.model_dump_json(indent=2) + "\n"
        )
    print(f"applied={args.apply} moved={len(moves)} figures={len(is_figure)}")
    for move in repair.moves:
        print(f"  {move.before} -> {move.after}  {move.sha256[:12]}")


if __name__ == "__main__":
    main()
