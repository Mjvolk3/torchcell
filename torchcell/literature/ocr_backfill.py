# torchcell/literature/ocr_backfill.py
# [[torchcell.literature.ocr_backfill]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/literature/ocr_backfill.py
# Test file: tests/torchcell/literature/test_ocr_backfill.py

"""Version-tracked, non-destructive MinerU re-OCR of every mirror PDF.

Dataset loaders pin verbatim quotes by the sha256 of a key's ``paper.md``, and the
tc-lit manifest pins every file, so a re-OCR that replaced ``paper.md`` would break
served loaders. The backfill therefore writes the new OCR side by side, under a
directory named for the MinerU version and tier that made it::

    <key>/ocr/mineru-4.2.3-standard/paper.md            (+ _content_list, _middle,
    <key>/ocr/mineru-4.2.3-standard/images/...             _ocr_provenance.json)
    <key>/ocr/mineru-4.2.3-standard/si/si1.md
    <key>/ocr/mineru-4.2.3-standard/si/images/si1/...
    <key>/ocr/mineru-4.2.3-standard/versioned_ocr.json  (VersionedOcrLedger)

``paper.md``, ``si/*.md``, their provenance records and every existing manifest entry
keep their bytes. The PDFs are the ones :func:`ocr_batch.artifact_pdfs` names
(``paper.pdf`` and ``si/si*.pdf``), the set ``ocr.ocr_artifact`` OCRs.

The ledger holds one :class:`VersionedOcrEntry` per OCR'd PDF: the MinerU version,
tier, the full processing record (arguments, models, command) and the sha256 of the
input PDF and of the output markdown. A PDF is done when its entry's PDF sha256
matches the PDF on disk and its markdown still has the recorded sha256, which makes a
run resumable: rerunning skips what is done and redoes what is not.

After each batch the key's ``manifest.json`` gets the variant's files appended
(:func:`register_variant`), with the roles :func:`manifest.build_manifest` gives them
(``ocr_versioned`` for the markdown; every role under ``ocr/`` starts with ``ocr_``,
so tc-data never serves them). A manifest is rewritten only when it round-trips
through :class:`~torchcell.literature.manifest.Manifest` byte for byte, so the
existing entries cannot change; a key without a manifest, or whose manifest does not
round-trip, keeps its manifest untouched and is reported.

:func:`census` attributes every OCR artifact, old and new, to a MinerU version. An
existing markdown is attributed by its ``<stem>_ocr_provenance.json`` when present,
else by the ``_version_name`` and ``_backend`` MinerU itself wrote into the
``<stem>_middle.json`` of the same run (arguments unknown), else it is
``unrecorded``; a version is never inferred. :func:`compare_markdown` measures the
character-level similarity of an old and a new markdown.

OCR runs on the one GPU ``--gpu`` names (``CUDA_VISIBLE_DEVICES``) and offline: the
runner switches telemetry off and refuses every non-loopback connection.
"""

import argparse
import difflib
import logging
import os
import re
from collections import Counter
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import get_args

from pydantic import BaseModel, ConfigDict, Field

from torchcell.literature.backfill import is_citation_key_dir
from torchcell.literature.extract import pdf_page_count
from torchcell.literature.manifest import (
    MANIFEST_FILENAME,
    OCR_VERSIONS_DIR,
    VERSIONED_OCR_LEDGER,
    Manifest,
    ProcessingRecord,
    file_record,
    sha256_file,
    write_manifest,
)
from torchcell.literature.ocr import (
    DEFAULT_TIER,
    Method,
    OcrBatchResult,
    OcrFailedError,
    PdfNotFoundError,
    Tier,
    installed_mineru_version,
    natural_key,
    ocr_pdfs_into,
    ocr_provenance_path,
)
from torchcell.literature.ocr_batch import artifact_pdfs

log = logging.getLogger(__name__)

#: Seconds per PDF page on the standard tier, measured 2026-11-30 on GilaHyper by
#: ``experiments/database/scripts/mineru4_vs_276_comparison.py``: 4 papers, 110 pages
#: (pdfinfo), 118.2 s wall time for the batch including one model load
#: (``$DATA_ROOT/tmp/scratch/mineru4-compare/standard/batch.json``). An estimate from
#: n = 4; the per-paper rate ranged 0.47 to 2.5 s per page.
MEASURED_SECONDS_PER_PAGE = 118.2 / 110

#: Scratch directories the runner leaves after a failed PDF; never registered.
_SCRATCH_PREFIX = ".mineru_scratch_"


class MineruVersionMismatchError(RuntimeError):
    """The runner reported a MinerU version other than the variant directory's."""


class VersionedOcrEntry(BaseModel):
    """One PDF OCR'd into a versioned directory, and what made it."""

    model_config = ConfigDict(extra="forbid")

    pdf: str = Field(description="The input PDF, relative to the key directory.")
    pdf_sha256: str
    markdown: str = Field(description="The output markdown, relative to the key.")
    markdown_sha256: str
    mineru_version: str
    tier: str
    processing: ProcessingRecord = Field(
        description="The full record ocr_pdfs_into wrote: arguments, models, command."
    )
    ocr_at: str = Field(description="ISO-8601 UTC time the entry was recorded.")


class VersionedOcrLedger(BaseModel):
    """``ocr/<variant>/versioned_ocr.json``: every PDF of a key in one variant."""

    model_config = ConfigDict(extra="forbid")

    citation_key: str
    variant: str
    entries: list[VersionedOcrEntry]


class Registration(StrEnum):
    """What :func:`register_variant` did with a key's manifest."""

    registered = "registered"
    no_manifest = "no_manifest"
    manifest_not_round_trip = "manifest_not_round_trip"


class PlannedPdf(BaseModel):
    """One PDF the backfill covers, and whether its variant artifact is done."""

    model_config = ConfigDict(extra="forbid")

    citation_key: str
    pdf: str = Field(description="Relative to the key directory.")
    done: bool


class BackfillPlan(BaseModel):
    """What a backfill run would do (``--dry-run``)."""

    model_config = ConfigDict(extra="forbid")

    root: str
    variant: str
    n_keys: int
    pdfs: list[PlannedPdf]
    manifests: dict[str, int] = Field(
        description="'registrable' or why not -> number of keys with PDFs to OCR."
    )

    def todo(self) -> list[PlannedPdf]:
        """The PDFs without a done variant artifact, in plan order."""
        return [p for p in self.pdfs if not p.done]


class BackfillFailure(BaseModel):
    """One PDF the runner reported as failed."""

    model_config = ConfigDict(extra="forbid")

    pdf: str
    error: str


class BackfillRun(BaseModel):
    """Outcome of :func:`run_backfill`."""

    model_config = ConfigDict(extra="forbid")

    variant: str
    ocrd: list[str] = Field(description="Absolute paths of the markdown written.")
    failed: list[BackfillFailure]
    registration: dict[str, Registration] = Field(
        description="Key -> what happened to its manifest."
    )


class Attribution(StrEnum):
    """Where an OCR artifact's MinerU version comes from."""

    provenance_record = "provenance_record"
    mineru_middle_json = "mineru_middle_json"
    backfill_ledger = "backfill_ledger"
    unrecorded = "unrecorded"
    no_ocr = "no_ocr"


class OcrArtifactRow(BaseModel):
    """One OCR artifact of one PDF (or the absence of one), with its attribution."""

    model_config = ConfigDict(extra="forbid")

    citation_key: str
    pdf: str
    location: str = Field(description="'primary' (beside the PDF) or a variant name.")
    markdown: str | None
    attribution: Attribution
    mineru_version: str | None
    mode: str | None = Field(description="2.x backend or 4.x tier, as recorded.")
    args_recorded: bool
    input_matches_pdf: bool | None = Field(
        description="Recorded input sha256 equals the PDF on disk; None if not recorded."
    )


class MarkdownComparison(BaseModel):
    """Character-level similarity of a primary markdown and its versioned re-OCR."""

    model_config = ConfigDict(extra="forbid")

    citation_key: str
    pdf: str
    variant: str
    old_markdown: str
    new_markdown: str
    old_sha256: str
    new_sha256: str
    old_chars: int = Field(description="Non-whitespace characters of the old one.")
    new_chars: int = Field(description="Non-whitespace characters of the new one.")
    matched_chars: int = Field(description="Old characters matched in order in new.")
    similarity: float = Field(description="2 * matched / (old_chars + new_chars).")
    old_lines: int = Field(description="Non-blank lines of the old markdown.")
    old_lines_kept: int = Field(
        description="Of those, lines that occur verbatim as a line of the new one."
    )


# ------------------------------------------------------------------ layout


def variant_name(mineru_version: str, tier: str) -> str:
    """``mineru-4.2.3-standard``: the directory a version and tier write into."""
    return f"mineru-{mineru_version}-{tier}"


def variant_dir(key_dir: Path, variant: str) -> Path:
    """``<key>/ocr/<variant>``."""
    return key_dir / OCR_VERSIONS_DIR / variant


def variant_out_dir(key_dir: Path, variant: str, pdf: Path) -> Path:
    """Where ``pdf``'s versioned outputs go: the variant dir, plus ``si/`` for SI."""
    return variant_dir(key_dir, variant) / pdf.parent.relative_to(key_dir)


def ledger_path(key_dir: Path, variant: str) -> Path:
    """``<key>/ocr/<variant>/versioned_ocr.json``."""
    return variant_dir(key_dir, variant) / VERSIONED_OCR_LEDGER


def read_ledger(key_dir: Path, variant: str) -> VersionedOcrLedger:
    """The key's ledger for ``variant``; an empty one when none is written yet."""
    path = ledger_path(key_dir, variant)
    if not path.is_file():
        return VersionedOcrLedger(
            citation_key=key_dir.name, variant=variant, entries=[]
        )
    return VersionedOcrLedger.model_validate_json(path.read_text())


def _key_dirs(root: Path, keys: Sequence[str] | None) -> list[Path]:
    """Citation-key directories of ``root`` in name order, or the named ones."""
    if keys:
        missing = [key for key in keys if not (root / key).is_dir()]
        if missing:
            raise FileNotFoundError(f"no key directory under {root}: {missing}")
        return [root / key for key in keys]
    return sorted(p for p in root.iterdir() if is_citation_key_dir(p))


def _rel(key_dir: Path, path: Path) -> str:
    return str(path.relative_to(key_dir))


def is_done(key_dir: Path, ledger: VersionedOcrLedger, pdf: Path) -> bool:
    """Whether ``pdf`` has a ledger entry for its current bytes and intact markdown."""
    entry = next((e for e in ledger.entries if e.pdf == _rel(key_dir, pdf)), None)
    if entry is None:
        return False
    markdown = key_dir / entry.markdown
    return (
        markdown.is_file()
        and sha256_file(pdf) == entry.pdf_sha256
        and sha256_file(markdown) == entry.markdown_sha256
    )


def manifest_status(key_dir: Path) -> Registration:
    """Whether :func:`register_variant` may rewrite this key's manifest."""
    path = key_dir / MANIFEST_FILENAME
    if not path.is_file():
        return Registration.no_manifest
    text = path.read_text()
    if Manifest.model_validate_json(text).model_dump_json(indent=2) != text:
        return Registration.manifest_not_round_trip
    return Registration.registered


def plan_backfill(
    root: Path, variant: str, keys: Sequence[str] | None = None
) -> BackfillPlan:
    """Every ``paper.pdf`` / ``si/si*.pdf`` under ``root`` and whether it is done."""
    pdfs: list[PlannedPdf] = []
    manifests: Counter[str] = Counter()
    key_dirs = _key_dirs(root, keys)
    for key_dir in key_dirs:
        ledger = read_ledger(key_dir, variant)
        planned = [
            PlannedPdf(
                citation_key=key_dir.name,
                pdf=_rel(key_dir, pdf),
                done=is_done(key_dir, ledger, pdf),
            )
            for pdf in artifact_pdfs(key_dir)
        ]
        if any(not p.done for p in planned):
            status = manifest_status(key_dir)
            registrable = status is Registration.registered
            manifests["registrable" if registrable else status.value] += 1
        pdfs += planned
    return BackfillPlan(
        root=str(root),
        variant=variant,
        n_keys=len(key_dirs),
        pdfs=pdfs,
        manifests=dict(sorted(manifests.items())),
    )


# ------------------------------------------------------------------ recording


def register_variant(key_dir: Path, variant: str) -> Registration:
    """Append the variant's files to ``manifest.json``; leave every other entry as is.

    Records under ``ocr/<variant>/`` already in the manifest are replaced by a fresh
    scan of that tree (:func:`manifest.file_record`, the record a full rebuild
    writes); runner scratch directories are skipped. The manifest is written only
    when it round-trips byte for byte, so its other entries keep their bytes.
    """
    status = manifest_status(key_dir)
    if status is not Registration.registered:
        log.info("%s: manifest not rewritten (%s)", key_dir.name, status.value)
        return status
    manifest = Manifest.model_validate_json((key_dir / MANIFEST_FILENAME).read_text())
    prefix = f"{OCR_VERSIONS_DIR}/{variant}/"
    kept = [r for r in manifest.files if not r.path.startswith(prefix)]
    scanned = [
        file_record(key_dir, path)
        for path in sorted(variant_dir(key_dir, variant).rglob("*"))
        if path.is_file()
        and not any(part.startswith(_SCRATCH_PREFIX) for part in path.parts)
    ]
    manifest.files = kept + scanned
    write_manifest(key_dir, manifest)
    return status


def _record_batch(
    root: Path,
    variant: str,
    mineru_version: str,
    jobs: list[tuple[Path, Path]],
    result: OcrBatchResult,
    now: str,
) -> list[BackfillFailure]:
    """Write each ok PDF's ledger entry; return the failures."""
    failed = [BackfillFailure(pdf=str(f.pdf), error=f.error) for f in result.failed]
    failed_pdfs = {f.pdf for f in result.failed}
    for (pdf, out_dir), report in zip(jobs, result.reports, strict=True):
        if pdf in failed_pdfs:
            continue
        if report.versions["mineru"] != mineru_version:
            raise MineruVersionMismatchError(
                f"{pdf}: runner reported mineru {report.versions['mineru']}, "
                f"variant {variant} expects {mineru_version}"
            )
        key_dir = root / pdf.relative_to(root).parts[0]
        markdown = out_dir / f"{pdf.stem}.md"
        processing = ProcessingRecord.model_validate_json(
            ocr_provenance_path(markdown).read_text()
        )
        entry = VersionedOcrEntry(
            pdf=_rel(key_dir, pdf),
            pdf_sha256=processing.input_sha256[0],
            markdown=_rel(key_dir, markdown),
            markdown_sha256=sha256_file(markdown),
            mineru_version=report.versions["mineru"],
            tier=report.tier,
            processing=processing,
            ocr_at=now,
        )
        ledger = read_ledger(key_dir, variant)
        entries = [e for e in ledger.entries if e.pdf != entry.pdf] + [entry]
        ledger.entries = sorted(entries, key=lambda e: natural_key(Path(e.pdf)))
        ledger_path(key_dir, variant).write_text(ledger.model_dump_json(indent=2))
    return failed


def _now() -> str:
    return datetime.now(UTC).isoformat()


def run_backfill(
    root: Path,
    *,
    tier: Tier = DEFAULT_TIER,
    keys: Sequence[str] | None = None,
    keys_per_batch: int = 25,
    timeout_per_pdf: int = 3600,
    now: Callable[[], str] = _now,
) -> BackfillRun:
    """OCR every PDF not yet done into ``ocr/<variant>/``, ``keys_per_batch`` keys per
    MinerU process (one model load each), recording after every batch.

    The device is ``cuda``; the caller picks the card with ``CUDA_VISIBLE_DEVICES``.
    A runner crash (:class:`~torchcell.literature.ocr.RunnerReportError`) stops the
    run; batches recorded before it stay done.
    """
    mineru_version = installed_mineru_version()
    variant = variant_name(mineru_version, tier)
    plan = plan_backfill(root, variant, keys)
    by_key: dict[str, list[Path]] = {}
    for planned in plan.todo():
        by_key.setdefault(planned.citation_key, []).append(
            root / planned.citation_key / planned.pdf
        )
    todo_keys = list(by_key)
    ocrd: list[str] = []
    failed: list[BackfillFailure] = []
    registration: dict[str, Registration] = {}
    for start in range(0, len(todo_keys), keys_per_batch):
        batch_keys = todo_keys[start : start + keys_per_batch]
        jobs = [
            (pdf, variant_out_dir(root / key, variant, pdf))
            for key in batch_keys
            for pdf in by_key[key]
        ]
        log.info(
            "backfill %s: keys %d-%d of %d (%d PDFs)",
            variant,
            start + 1,
            start + len(batch_keys),
            len(todo_keys),
            len(jobs),
        )
        result = ocr_pdfs_into(
            jobs, tier=tier, device_mode="cuda", timeout_per_pdf=timeout_per_pdf
        )
        failed += _record_batch(root, variant, mineru_version, jobs, result, now())
        ocrd += [str(p) for p in result.markdown]
        for key in batch_keys:
            registration[key] = register_variant(root / key, variant)
    return BackfillRun(
        variant=variant, ocrd=ocrd, failed=failed, registration=registration
    )


# ------------------------------------------------------------------ one-PDF re-OCR


class VariantExistsError(FileExistsError):
    """The variant directory already holds a markdown for this PDF."""


def reocr_variant_name(mineru_version: str, tier: str, method: Method, dpi: int) -> str:
    """``mineru-4.2.3-standard-ocr-dpi300``: a variant that also names mode and DPI.

    The backfill's ``mineru-<version>-<tier>`` ran ``auto`` at MinerU's default DPI. A
    targeted re-OCR changes the mode or the DPI, so both are in its name, and the DPI
    is always explicit (the runner forces it), so the name cannot misstate it.
    """
    return f"{variant_name(mineru_version, tier)}-{method}-dpi{dpi}"


def reocr_pdf(
    root: Path,
    citation_key: str,
    pdf_rel: str,
    *,
    method: Method,
    dpi: int,
    tier: Tier = DEFAULT_TIER,
    timeout_per_pdf: int = 3600,
    now: Callable[[], str] = _now,
) -> VersionedOcrEntry:
    """OCR one PDF of a key into ``ocr/<reocr_variant_name>/`` and record it.

    The markdown beside the PDF (``paper.md``, ``si/si1.md``) and any markdown already
    in the variant directory are never written: a variant markdown that exists raises
    :class:`VariantExistsError` before MinerU starts, since a loader may already pin
    its sha256. The ledger entry and the manifest registration are those of the
    backfill (:func:`register_variant`). A failed PDF raises
    :class:`~torchcell.literature.ocr.OcrFailedError` with the runner's error.
    """
    key_dir = root / citation_key
    pdf = key_dir / pdf_rel
    if Path(pdf_rel).is_absolute() or ".." in Path(pdf_rel).parts:
        raise ValueError(f"{pdf_rel} is not a path inside {key_dir}")
    if not pdf.is_file():
        raise PdfNotFoundError(f"PDF not found: {pdf}")
    if dpi <= 0:
        raise ValueError(f"dpi must be positive so the variant names it, got {dpi}")
    mineru_version = installed_mineru_version()
    variant = reocr_variant_name(mineru_version, tier, method, dpi)
    out_dir = variant_out_dir(key_dir, variant, pdf)
    markdown = out_dir / f"{pdf.stem}.md"
    if markdown.exists():
        raise VariantExistsError(f"{markdown} exists; a variant is written once")
    jobs = [(pdf, out_dir)]
    result = ocr_pdfs_into(
        jobs,
        tier=tier,
        method=method,
        device_mode="cuda",
        dpi=dpi,
        timeout_per_pdf=timeout_per_pdf,
    )
    if result.failed:
        raise OcrFailedError(f"MinerU failed on {pdf}:\n{result.failed[0].error}")
    _record_batch(root, variant, mineru_version, jobs, result, now())
    register_variant(key_dir, variant)
    ledger = read_ledger(key_dir, variant)
    return next(e for e in ledger.entries if e.pdf == _rel(key_dir, pdf))


# ------------------------------------------------------------------ census


def _primary_row(key_dir: Path, pdf: Path) -> OcrArtifactRow:
    """The attribution of the markdown beside ``pdf`` (``paper.md``, ``si/si1.md``)."""
    rel_pdf = _rel(key_dir, pdf)
    markdown = pdf.with_suffix(".md")
    if not markdown.is_file():
        return OcrArtifactRow(
            citation_key=key_dir.name,
            pdf=rel_pdf,
            location="primary",
            markdown=None,
            attribution=Attribution.no_ocr,
            mineru_version=None,
            mode=None,
            args_recorded=False,
            input_matches_pdf=None,
        )
    rel_md = _rel(key_dir, markdown)
    provenance = ocr_provenance_path(markdown)
    if provenance.is_file():
        record = ProcessingRecord.model_validate_json(provenance.read_text())
        # 2.x records name a backend, 4.x records a tier.
        mode_key = "tier" if "tier" in record.params else "backend"
        return OcrArtifactRow(
            citation_key=key_dir.name,
            pdf=rel_pdf,
            location="primary",
            markdown=rel_md,
            attribution=Attribution.provenance_record,
            mineru_version=record.version,
            mode=str(record.params[mode_key]),
            args_recorded=True,
            input_matches_pdf=record.input_sha256 == [sha256_file(pdf)],
        )
    middle = pdf.with_name(f"{pdf.stem}_middle.json")
    if middle.is_file():
        stamp = _middle_stamp(middle)
        if stamp is not None:
            return OcrArtifactRow(
                citation_key=key_dir.name,
                pdf=rel_pdf,
                location="primary",
                markdown=rel_md,
                attribution=Attribution.mineru_middle_json,
                mineru_version=stamp[0],
                mode=stamp[1],
                args_recorded=False,
                input_matches_pdf=None,
            )
    return OcrArtifactRow(
        citation_key=key_dir.name,
        pdf=rel_pdf,
        location="primary",
        markdown=rel_md,
        attribution=Attribution.unrecorded,
        mineru_version=None,
        mode=None,
        args_recorded=False,
        input_matches_pdf=None,
    )


class _MiddleStamp(BaseModel):
    """The two fields MinerU 2.x writes at the top level of its middle JSON."""

    version_name: str | None = Field(default=None, alias="_version_name")
    backend: str | None = Field(default=None, alias="_backend")


def _middle_stamp(middle: Path) -> tuple[str, str | None] | None:
    """``(_version_name, _backend)`` from a MinerU middle JSON, or None if unstamped."""
    stamp = _MiddleStamp.model_validate_json(middle.read_bytes())
    if stamp.version_name is None:
        return None
    return stamp.version_name, stamp.backend


def _variant_rows(key_dir: Path, pdf: Path) -> list[OcrArtifactRow]:
    """One row per variant ledger of the key that holds an entry for ``pdf``."""
    rows: list[OcrArtifactRow] = []
    versions_dir = key_dir / OCR_VERSIONS_DIR
    if not versions_dir.is_dir():
        return rows
    rel_pdf = _rel(key_dir, pdf)
    for ledger_file in sorted(versions_dir.glob(f"*/{VERSIONED_OCR_LEDGER}")):
        ledger = VersionedOcrLedger.model_validate_json(ledger_file.read_text())
        for entry in ledger.entries:
            if entry.pdf != rel_pdf:
                continue
            rows.append(
                OcrArtifactRow(
                    citation_key=key_dir.name,
                    pdf=rel_pdf,
                    location=ledger.variant,
                    markdown=entry.markdown,
                    attribution=Attribution.backfill_ledger,
                    mineru_version=entry.mineru_version,
                    mode=entry.tier,
                    args_recorded=True,
                    input_matches_pdf=entry.pdf_sha256 == sha256_file(pdf),
                )
            )
    return rows


def census(root: Path, keys: Sequence[str] | None = None) -> list[OcrArtifactRow]:
    """Every OCR artifact of every ``paper.pdf`` / ``si/si*.pdf``, primary and versioned."""
    return [
        row
        for key_dir in _key_dirs(root, keys)
        for pdf in artifact_pdfs(key_dir)
        for row in [_primary_row(key_dir, pdf), *_variant_rows(key_dir, pdf)]
    ]


def census_summary(rows: Sequence[OcrArtifactRow]) -> list[tuple[str, int]]:
    """Counts of ``kind location attribution version mode`` over the rows, sorted."""
    counts: Counter[str] = Counter(
        " ".join(
            [
                "paper" if row.pdf == "paper.pdf" else "si",
                row.location,
                row.attribution.value,
                row.mineru_version or "-",
                row.mode or "-",
            ]
        )
        for row in rows
    )
    return sorted(counts.items())


# ------------------------------------------------------------------ comparison


#: A word run or one other non-space character: the unit the comparison aligns.
_TOKEN = re.compile(r"\w+|[^\w\s]")


def tokens(text: str) -> list[str]:
    """``text`` as word runs and single punctuation characters; whitespace dropped."""
    return _TOKEN.findall(text)


def matched_characters(old: list[str], new: list[str]) -> int:
    """Characters of the ``old`` tokens that ``difflib`` matches, in order, in ``new``.

    Aligning tokens rather than characters keeps a 170 kB paper to seconds (a flat
    character alignment took 62 s on a 58 kB one); on that paper the two agree to
    0.003 (token-aligned 0.9166, flat 0.9194). ``autojunk`` is off, so no common
    token is discarded.
    """
    matcher = difflib.SequenceMatcher(None, old, new, autojunk=False)
    return sum(
        len(token)
        for block in matcher.get_matching_blocks()
        for token in old[block.a : block.a + block.size]
    )


def compare_markdown(
    citation_key: str, variant: str, pdf: str, old_path: Path, new_path: Path
) -> MarkdownComparison:
    """Character-level similarity of two markdowns: difflib's ratio, in characters.

    Whitespace is not counted (a re-OCR rewraps lines); the characters are aligned
    token by token (:func:`matched_characters`). Also counts the old non-blank lines
    that survive verbatim as a line of the new one, the unit a pinned quote spans.
    """
    old = old_path.read_text(encoding="utf-8")
    new = new_path.read_text(encoding="utf-8")
    old_tokens, new_tokens = tokens(old), tokens(new)
    matched = matched_characters(old_tokens, new_tokens)
    old_lines = [line for line in old.splitlines() if line.strip()]
    new_lines = set(new.splitlines())
    old_chars = sum(map(len, old_tokens))
    new_chars = sum(map(len, new_tokens))
    total = old_chars + new_chars
    return MarkdownComparison(
        citation_key=citation_key,
        pdf=pdf,
        variant=variant,
        old_markdown=str(old_path),
        new_markdown=str(new_path),
        old_sha256=sha256_file(old_path),
        new_sha256=sha256_file(new_path),
        old_chars=old_chars,
        new_chars=new_chars,
        matched_chars=matched,
        similarity=2 * matched / total if total else 1.0,
        old_lines=len(old_lines),
        old_lines_kept=sum(line in new_lines for line in old_lines),
    )


def compare_key(key_dir: Path) -> list[MarkdownComparison]:
    """Every PDF of the key with both a primary markdown and a versioned one."""
    comparisons: list[MarkdownComparison] = []
    for ledger_file in sorted(
        (key_dir / OCR_VERSIONS_DIR).glob(f"*/{VERSIONED_OCR_LEDGER}")
    ):
        ledger = VersionedOcrLedger.model_validate_json(ledger_file.read_text())
        for entry in ledger.entries:
            old = (key_dir / entry.pdf).with_suffix(".md")
            if not old.is_file():
                continue
            comparisons.append(
                compare_markdown(
                    key_dir.name,
                    ledger.variant,
                    entry.pdf,
                    old,
                    key_dir / entry.markdown,
                )
            )
    return comparisons


# ------------------------------------------------------------------ command line


def _print_plan(plan: BackfillPlan) -> None:
    todo = plan.todo()
    paper = [p for p in plan.pdfs if p.pdf == "paper.pdf"]
    pages = sum(pdf_page_count(Path(plan.root) / p.citation_key / p.pdf) for p in todo)
    print(f"variant: {plan.variant}")
    print(f"keys: {plan.n_keys}")
    print(
        f"PDFs: {len(plan.pdfs)} ({len(paper)} paper.pdf, "
        f"{len(plan.pdfs) - len(paper)} si/si*.pdf)"
    )
    print(f"already have a {plan.variant} artifact: {len(plan.pdfs) - len(todo)}")
    print(
        f"to OCR: {len(todo)} PDFs, {pages} pages, in "
        f"{len({p.citation_key for p in todo})} keys"
    )
    print(f"manifests of keys to OCR: {plan.manifests}")
    hours = pages * MEASURED_SECONDS_PER_PAGE / 3600
    print(
        f"GPU time estimate: {hours:.1f} h at {MEASURED_SECONDS_PER_PAGE:.2f} s/page "
        "(standard tier, measured on 4 papers; an estimate, not a measurement)"
    )


def _print_census(rows: Sequence[OcrArtifactRow]) -> None:
    for row in rows:
        print(
            "\t".join(
                [
                    row.citation_key,
                    row.pdf,
                    row.location,
                    row.mineru_version or "-",
                    row.mode or "-",
                    row.attribution.value,
                    "args" if row.args_recorded else "no-args",
                    {None: "-", True: "pdf-match", False: "PDF-CHANGED"}[
                        row.input_matches_pdf
                    ],
                ]
            )
        )
    print("\nsummary (kind location attribution version mode: count)")
    for label, count in census_summary(rows):
        print(f"  {label}: {count}")


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--dry-run", action="store_true", help="count what a backfill would OCR"
    )
    mode.add_argument("--gpu", type=int, help="run the backfill on this one GPU")
    mode.add_argument(
        "--versions", action="store_true", help="print the per-key version table"
    )
    mode.add_argument(
        "--compare", metavar="KEY", help="old vs versioned markdown similarity"
    )
    p.add_argument("keys", nargs="*", help="limit to these citation keys")
    p.add_argument(
        "--root",
        type=Path,
        default=None,
        help="mirror root (default $DATA_ROOT/torchcell-library)",
    )
    p.add_argument("--tier", default=DEFAULT_TIER, choices=get_args(Tier))
    p.add_argument("--keys-per-batch", type=int, default=25)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    """Command line; the caller loads ``.env`` (``DATA_ROOT``) first."""
    args = _parser().parse_args(argv)
    root = args.root or Path(os.environ["DATA_ROOT"]) / "torchcell-library"
    if args.versions:
        _print_census(census(root, args.keys))
        return 0
    if args.compare:
        for c in compare_key(root / args.compare):
            print(
                f"{c.citation_key}\t{c.pdf}\t{c.variant}\tsimilarity {c.similarity:.4f}"
                f"\tchars {c.old_chars} -> {c.new_chars}"
                f"\tlines kept {c.old_lines_kept}/{c.old_lines}"
            )
        return 0
    if args.dry_run:
        variant = variant_name(installed_mineru_version(), args.tier)
        _print_plan(plan_backfill(root, variant, args.keys))
        return 0
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    run = run_backfill(
        root, tier=args.tier, keys=args.keys, keys_per_batch=args.keys_per_batch
    )
    for failure in run.failed:
        print(f"FAILED {failure.pdf}\n{failure.error[-2000:]}")
    unregistered = Counter(
        status.value
        for status in run.registration.values()
        if status is not Registration.registered
    )
    print(
        f"{run.variant}: {len(run.ocrd)} OCR'd, {len(run.failed)} failed; "
        f"manifests not rewritten: {dict(unregistered)}"
    )
    return 1 if run.failed else 0
