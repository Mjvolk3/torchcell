# tests/torchcell/literature/test_zotero_dedupe.py
# [[tests.torchcell.literature.test_zotero_dedupe]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/literature/test_zotero_dedupe.py
"""The duplicate-deletion guardrail: every refusal, and the one case that proceeds.

A deletion from Zotero is the exception, so these tests pin the refusals rather than
the happy path: a personal library, the same key twice, a missing DOI on either side,
two different DOIs, a survivor with no PDF, and a survivor filed in no collection while
the victim is. The library is a fake, because the point is the proof, not the network.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from torchcell.literature.zotero_dedupe import (
    GROUP_LIBRARY_ID,
    RefusedError,
    delete_duplicate,
    normalize_doi,
    plan_deletion,
    read_item,
)


class FakeConfig:
    """The two fields the guardrail reads off a Zotero config."""

    def __init__(
        self, library_type: str = "group", library_id: str = GROUP_LIBRARY_ID
    ) -> None:
        """Hold the library's type and id."""
        self.library_type = library_type
        self.library_id = library_id


class FakeZot:
    """A pyzotero stand-in over an in-memory item table."""

    def __init__(self, items: dict[str, dict[str, Any]]) -> None:
        """Start over an item table, recording the keys that get deleted."""
        self.items = items
        self.deleted: list[str] = []

    def item(self, key: str) -> dict[str, Any]:
        """One item by key."""
        return self.items[key]

    def children(self, key: str) -> list[dict[str, Any]]:
        """An item's child attachments."""
        children: list[dict[str, Any]] = self.items[key].get("children", [])
        return children

    def everything(self, result: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """The fake is unpaginated, so this is the identity."""
        return result

    def delete_item(self, item: dict[str, Any]) -> None:
        """Record the deletion instead of making one."""
        self.deleted.append(item["data"]["key"])


class FakeLibrary:
    """Only what :mod:`zotero_dedupe` touches: a config, a client, pdf_attachments."""

    def __init__(self, items: dict[str, dict[str, Any]], **cfg: str) -> None:
        """Build a library over an item table, with an optional non-group config."""
        self.config = FakeConfig(**cfg)
        self.zot = FakeZot(items)

    def pdf_attachments(self, key: str) -> list[dict[str, Any]]:
        """The item's PDF children, in the order they were given."""
        return [
            c
            for c in self.zot.items[key].get("children", [])
            if c["data"].get("contentType") == "application/pdf"
        ]


def _pdf(filename: str, md5: str = "abc") -> dict[str, Any]:
    return {
        "data": {"contentType": "application/pdf", "filename": filename, "md5": md5}
    }


def _item(
    key: str,
    doi: str | None = "10.1016/j.mec.2023.e00225",
    collections: list[str] | None = None,
    pdfs: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    return {
        "data": {
            "key": key,
            "DOI": doi,
            "title": "Engineering of increased L-Threonine production",
            "collections": collections if collections is not None else ["ECOLI"],
        },
        "children": pdfs if pdfs is not None else [_pdf(f"{key}.pdf")],
    }


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("10.1016/J.MEC.2023.E00225", "10.1016/j.mec.2023.e00225"),
        ("https://doi.org/10.1016/j.mec.2023.e00225", "10.1016/j.mec.2023.e00225"),
        ("http://dx.doi.org/10.1016/j.mec.2023.e00225", "10.1016/j.mec.2023.e00225"),
        ("  10.1016/j.mec.2023.e00225  ", "10.1016/j.mec.2023.e00225"),
        (None, ""),
        ("", ""),
    ],
)
def test_normalize_doi_strips_the_resolver_and_the_case(
    raw: str | None, expected: str
) -> None:
    """The same DOI filed two ways is one DOI, so the two spellings compare equal."""
    assert normalize_doi(raw) == expected


def test_read_item_reports_the_doi_collections_and_pdfs() -> None:
    """The facts the proof rests on come off Zotero, not off an argument."""
    lib = FakeLibrary(
        {"A": _item("A", pdfs=[_pdf("a.pdf", "md5a"), _pdf("si.pdf", "md5s")])}
    )
    facts = read_item(lib, "A")  # type: ignore[arg-type]
    assert facts.doi == "10.1016/j.mec.2023.e00225"
    assert facts.pdf_names == ["a.pdf", "si.pdf"]
    assert facts.pdf_md5s == ["md5a", "md5s"]
    assert facts.collections == ["ECOLI"]
    assert facts.has_pdf is True


def test_a_proven_duplicate_plans_and_names_its_reason() -> None:
    """Same DOI, survivor holds a PDF: the plan states why it is allowed."""
    lib = FakeLibrary({"DEL": _item("DEL"), "KEEP": _item("KEEP")})
    plan = plan_deletion(lib, "DEL", "KEEP")  # type: ignore[arg-type]
    assert (plan.delete.key, plan.keep.key) == ("DEL", "KEEP")
    assert plan.doi == "10.1016/j.mec.2023.e00225"
    assert "duplicate of KEEP by DOI 10.1016/j.mec.2023.e00225" in plan.reason
    assert "1 PDF attachment(s)" in plan.reason


def test_a_personal_library_is_refused() -> None:
    """The exception covers the group library only."""
    lib = FakeLibrary(
        {"DEL": _item("DEL"), "KEEP": _item("KEEP")},
        library_type="user",
        library_id="12345",
    )
    with pytest.raises(RefusedError, match="never deletes from a personal library"):
        plan_deletion(lib, "DEL", "KEEP")  # type: ignore[arg-type]


def test_the_same_key_twice_is_refused() -> None:
    """Deleting the item that is also the survivor would delete the paper."""
    lib = FakeLibrary({"A": _item("A")})
    with pytest.raises(RefusedError, match="is the item to keep"):
        plan_deletion(lib, "A", "A")  # type: ignore[arg-type]


@pytest.mark.parametrize("missing", ["DEL", "KEEP"])
def test_a_missing_doi_on_either_side_is_refused(missing: str) -> None:
    """A title match is not proof; without a DOI there is no identity to compare."""
    items = {"DEL": _item("DEL"), "KEEP": _item("KEEP")}
    items[missing] = _item(missing, doi=None)
    lib = FakeLibrary(items)
    with pytest.raises(RefusedError, match=f"{missing} states no DOI"):
        plan_deletion(lib, "DEL", "KEEP")  # type: ignore[arg-type]


def test_two_different_dois_are_refused() -> None:
    """Two papers, not two copies of one."""
    lib = FakeLibrary(
        {"DEL": _item("DEL", doi="10.1/a"), "KEEP": _item("KEEP", doi="10.1/b")}
    )
    with pytest.raises(RefusedError, match="different papers"):
        plan_deletion(lib, "DEL", "KEEP")  # type: ignore[arg-type]


def test_a_survivor_without_a_pdf_is_refused() -> None:
    """Deleting the only copy of the bytes is the failure this rule exists to stop."""
    lib = FakeLibrary({"DEL": _item("DEL"), "KEEP": _item("KEEP", pdfs=[])})
    with pytest.raises(RefusedError, match="would leave the paper without its bytes"):
        plan_deletion(lib, "DEL", "KEEP")  # type: ignore[arg-type]


def test_a_survivor_in_no_collection_is_refused() -> None:
    """A deletion must not quietly empty a curated database/<Organism> collection."""
    lib = FakeLibrary({"DEL": _item("DEL"), "KEEP": _item("KEEP", collections=[])})
    with pytest.raises(RefusedError, match="would empty a curated collection"):
        plan_deletion(lib, "DEL", "KEEP")  # type: ignore[arg-type]


def test_delete_duplicate_records_before_it_deletes(tmp_path: Path) -> None:
    """The record names both items, so the library's history reads back from our files."""
    lib = FakeLibrary({"DEL": _item("DEL"), "KEEP": _item("KEEP")})
    plan = plan_deletion(lib, "DEL", "KEEP")  # type: ignore[arg-type]
    path = delete_duplicate(lib, plan, "owner, 2026-12-08", data_root=tmp_path)  # type: ignore[arg-type]

    assert lib.zot.deleted == ["DEL"]
    record = json.loads(path.read_text())
    assert record["deleted"]["key"] == "DEL"
    assert record["kept"]["key"] == "KEEP"
    assert record["doi"] == "10.1016/j.mec.2023.e00225"
    assert record["requested_by"] == "owner, 2026-12-08"
    assert record["library"] == f"group {GROUP_LIBRARY_ID}"
    assert path.parent == tmp_path / "torchcell-library" / "_deletions"


def test_a_refused_plan_deletes_nothing(tmp_path: Path) -> None:
    """A refusal leaves Zotero untouched and writes no record."""
    lib = FakeLibrary(
        {"DEL": _item("DEL", doi="10.1/a"), "KEEP": _item("KEEP", doi="10.1/b")}
    )
    with pytest.raises(RefusedError):
        plan_deletion(lib, "DEL", "KEEP")  # type: ignore[arg-type]
    assert lib.zot.deleted == []
    assert not (tmp_path / "torchcell-library" / "_deletions").exists()
