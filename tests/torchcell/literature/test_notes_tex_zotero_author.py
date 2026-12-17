# tests/torchcell/literature/test_notes_tex_zotero_author.py
# [[tests.torchcell.literature.test_notes_tex_zotero_author]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/literature/test_notes_tex_zotero_author.py
"""The author a published document carries in Zotero (``volk-ai`` until final).

``notes-tex/common/zotero_publish.py`` is a script, imported from its directory. Only
its pure helpers are exercised: no Zotero client is built and nothing is written.
"""

from __future__ import annotations

import importlib
import sys
from collections.abc import Iterator
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

COMMON = Path(__file__).resolve().parents[3] / "notes-tex" / "common"
AI = [{"creatorType": "author", "name": "volk-ai"}]
HUMAN = [{"creatorType": "author", "firstName": "Michael", "lastName": "Volk"}]


@pytest.fixture
def publish(monkeypatch: pytest.MonkeyPatch) -> Iterator[ModuleType]:
    monkeypatch.syspath_prepend(str(COMMON))
    yield importlib.import_module("zotero_publish")
    sys.modules.pop("zotero_publish", None)


def _built(publish: ModuleType, doc_dir: str) -> Any:
    return publish.BuiltDoc(
        doc_dir=doc_dir,
        pdf_stem="doc",
        pdf_path="/nonexistent/doc.pdf",
        title="A title",
        subtitle=None,
        authors=[("Michael", "Volk")],
        sha256="0" * 64,
        n_bytes=1,
        git_commit="abc123",
        git_branch="main",
        built_at="2026-12-08-00-00-00",
    )


def test_notes_tex_document_is_volk_ai_until_final(publish: ModuleType) -> None:
    built = _built(publish, "notes-tex/database/laser-publications")
    assert built.creators(final=False) == AI
    assert built.creators(final=True) == HUMAN


def test_legacy_note_key_is_volk_ai(publish: ModuleType) -> None:
    built = _built(
        publish, "notes/experiments.026-metabolism-flux.external-pka-route.md"
    )
    assert built.creators(final=False) == AI


def test_manuscript_keeps_the_authors_its_pdf_prints(publish: ModuleType) -> None:
    built = _built(publish, "paper/nature-biotech")
    assert built.creators(final=False) == HUMAN


def test_final_marker_round_trips_through_extra(publish: ModuleType) -> None:
    built = _built(publish, "notes-tex/database/laser-publications")
    draft, final = built.extra_field(), built.extra_field(final=True)
    assert draft.splitlines() == [
        "Doc Key: notes-tex/database/laser-publications",
        "Git Commit: abc123",
        "Git Branch: main",
    ]
    assert final.splitlines() == [*draft.splitlines(), "Authorship: final"]
    assert not publish.is_final(draft)
    assert publish.is_final(final)
