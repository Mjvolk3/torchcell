# torchcell/literature/zotero_dedupe.py
# [[torchcell.literature.zotero_dedupe]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/literature/zotero_dedupe.py
# Test file: tests/torchcell/literature/test_zotero_dedupe.py

r"""Delete one Zotero item, and only when it is a proven duplicate of a surviving one.

Zotero is curated by hand and an agent may not delete from it. This module is the one
exception the owner granted (2026-12-08): **disambiguation work**, where two items in
the GROUP library hold the same paper and one has to go so the pipeline has a single
citation key. Nothing else here deletes: there is no "delete this item" entry point,
only "delete this item BECAUSE that one survives and holds the same paper."

The exception is narrow by construction, not by intention. :func:`plan_deletion`
refuses unless every one of these holds, and each refusal names the fact that failed:

- both keys resolve in the TorchCell group library (``GROUP_LIBRARY_ID``), never a
  personal library;
- the two keys differ;
- both items carry a DOI and the two DOIs are equal, compared case-insensitively with
  a ``https://doi.org/`` prefix stripped (a DOI is the paper's identity here, not the
  title, because two papers can share a title and a reprint cannot share a DOI);
- the surviving item has at least one PDF attachment, so deleting the other cannot
  leave the paper without its bytes;
- the item to delete is not the only one in a ``database/<Organism>`` collection while
  the survivor sits nowhere, which would quietly empty a curated collection.

Deleting a parent item deletes its attachments with it, which is the intent: the
duplicate's PDF is a second copy of bytes the survivor already holds.

A deletion is itself provenance. :func:`record_deletion` writes a JSON record under
``<data_root>/torchcell-library/_deletions/`` naming what was removed, what survived,
the DOI, the attachment filenames and their Zotero md5s, who asked and why, so the
library's history can be read back from our own files rather than from Zotero's trash.
"""

from __future__ import annotations

import json
import os
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from torchcell.literature.zotero import ZoteroLibrary, with_zotero_retry

#: The TorchCell group library. A personal library is never touched by this module.
GROUP_LIBRARY_ID = "6582362"

_DOI_PREFIX = re.compile(r"^(?:https?://)?(?:dx\.)?doi\.org/", re.IGNORECASE)


class RefusedError(RuntimeError):
    """The deletion is not a proven duplicate, so nothing was deleted."""


def normalize_doi(raw: str | None) -> str:
    """A DOI compared without its resolver prefix or case.

    Zotero stores a DOI both bare and as a resolver URL depending on who filed the
    item, and the two spellings denote the same paper.
    """
    if not raw:
        return ""
    return _DOI_PREFIX.sub("", raw.strip()).casefold()


class ItemFacts(BaseModel):
    """What the guardrail needs to know about one item, read from Zotero."""

    key: str
    doi: str = Field(description="normalized DOI, empty when the item states none")
    title: str
    collections: list[str] = Field(default_factory=list)
    pdf_names: list[str] = Field(default_factory=list)
    pdf_md5s: list[str] = Field(default_factory=list)

    @property
    def has_pdf(self) -> bool:
        """True when the item carries at least one PDF attachment."""
        return bool(self.pdf_names)


class DeletionPlan(BaseModel):
    """One proven-duplicate deletion, before it is carried out."""

    delete: ItemFacts
    keep: ItemFacts
    doi: str
    reason: str


def read_item(lib: ZoteroLibrary, key: str) -> ItemFacts:
    """Read one item's identity, collections and PDF attachments."""
    item: dict[str, Any] = with_zotero_retry(lambda: lib.zot.item(key))
    data = item["data"]
    pdfs = lib.pdf_attachments(key)
    return ItemFacts(
        key=key,
        doi=normalize_doi(data.get("DOI")),
        title=str(data.get("title", "")),
        collections=list(data.get("collections", [])),
        pdf_names=[p["data"].get("filename", "") for p in pdfs],
        pdf_md5s=[p["data"].get("md5") or "" for p in pdfs],
    )


def plan_deletion(lib: ZoteroLibrary, delete_key: str, keep_key: str) -> DeletionPlan:
    """Prove that ``delete_key`` duplicates ``keep_key``, or refuse.

    Every refusal names the fact that failed, because the point of this function is
    that a deletion cannot be argued for in prose, only by facts read from Zotero.
    """
    if lib.config.library_type != "group" or lib.config.library_id != GROUP_LIBRARY_ID:
        raise RefusedError(
            f"library is {lib.config.library_type} {lib.config.library_id}, not group "
            f"{GROUP_LIBRARY_ID}: this module never deletes from a personal library"
        )
    if delete_key == keep_key:
        raise RefusedError(f"{delete_key} is the item to keep; nothing to delete")

    victim = read_item(lib, delete_key)
    keeper = read_item(lib, keep_key)

    if not victim.doi or not keeper.doi:
        missing = delete_key if not victim.doi else keep_key
        raise RefusedError(
            f"{missing} states no DOI, so the two items are not provably the same "
            "paper; a title match is not proof"
        )
    if victim.doi != keeper.doi:
        raise RefusedError(
            f"different papers: {delete_key} is {victim.doi!r} and {keep_key} is "
            f"{keeper.doi!r}"
        )
    if not keeper.has_pdf:
        raise RefusedError(
            f"{keep_key} has no PDF attachment, so deleting {delete_key} would leave "
            "the paper without its bytes"
        )
    if victim.collections and not keeper.collections:
        raise RefusedError(
            f"{delete_key} is in {len(victim.collections)} collection(s) and "
            f"{keep_key} is in none, so the deletion would empty a curated collection; "
            "file the survivor first"
        )
    return DeletionPlan(
        delete=victim,
        keep=keeper,
        doi=keeper.doi,
        reason=(
            f"duplicate of {keep_key} by DOI {keeper.doi}; the survivor holds "
            f"{len(keeper.pdf_names)} PDF attachment(s)"
        ),
    )


def deletion_record_path(
    plan: DeletionPlan, data_root: str | Path | None = None
) -> Path:
    """Where this deletion's record is written."""
    root = Path(data_root or os.environ["DATA_ROOT"])
    stamp = datetime.now(UTC).strftime("%Y-%m-%dT%H%M%SZ")
    return root / "torchcell-library" / "_deletions" / f"{stamp}_{plan.delete.key}.json"


def record_deletion(
    plan: DeletionPlan, requested_by: str, data_root: str | Path | None = None
) -> Path:
    """Write the deletion's provenance record and return its path.

    Written BEFORE the delete call, so a deletion that half-succeeds still leaves a
    record of what was attempted.
    """
    path = deletion_record_path(plan, data_root)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "deleted_at": datetime.now(UTC).isoformat(),
                "library": f"group {GROUP_LIBRARY_ID}",
                "requested_by": requested_by,
                "reason": plan.reason,
                "doi": plan.doi,
                "deleted": plan.delete.model_dump(),
                "kept": plan.keep.model_dump(),
            },
            indent=2,
        )
        + "\n"
    )
    return path


def delete_duplicate(
    lib: ZoteroLibrary,
    plan: DeletionPlan,
    requested_by: str,
    data_root: str | Path | None = None,
) -> Path:
    """Record, then delete the duplicate item. Returns the record's path."""
    path = record_deletion(plan, requested_by, data_root)
    item: dict[str, Any] = with_zotero_retry(lambda: lib.zot.item(plan.delete.key))
    with_zotero_retry(lambda: lib.zot.delete_item(item))
    return path
