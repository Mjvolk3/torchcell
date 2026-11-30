# tests/torchcell/literature/test_ocr_batch.py
# [[tests.torchcell.literature.test_ocr_batch]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/literature/test_ocr_batch.py
"""Batch OCR command line: which PDFs it collects and what it hands ``ocr_pdfs``.

Fixture: a mirror in ``tmp_path`` with three keys and a service directory;
``ocr_batch.ocr_pdfs`` and ``ocr_batch.fetch_models`` are replaced by recorders, so no
MinerU process starts.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

import torchcell.literature.ocr_batch as batch
from torchcell.literature.ocr import OcrBatchResult, OcrFailure


def _touch(path: Path, text: str = "x") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return path


@pytest.fixture
def mirror(tmp_path: Path) -> Path:
    """``a`` OCR'd paper + un-OCR'd si2 and si10; ``b`` un-OCR'd paper; ``c`` all done;
    ``_mineru_home`` (a service directory) holds a stray paper.pdf.
    """
    root = tmp_path / "torchcell-library"
    _touch(root / "a" / "paper.pdf")
    _touch(root / "a" / "paper.md")
    _touch(root / "a" / "si" / "si10.pdf")
    _touch(root / "a" / "si" / "si2.pdf")
    _touch(root / "a" / "si" / "table.pdf")
    _touch(root / "b" / "paper.pdf")
    _touch(root / "c" / "paper.pdf")
    _touch(root / "c" / "paper.md")
    _touch(root / "_mineru_home" / "paper.pdf")
    return root


class _Recorder:
    def __init__(self, failed: tuple[str, ...] = ()) -> None:
        self.failed = failed
        self.calls: list[tuple[list[Path], dict[str, Any]]] = []
        self.fetched: list[str] = []

    def ocr_pdfs(self, pdfs: list[Path], **kwargs: Any) -> OcrBatchResult:
        self.calls.append((list(pdfs), kwargs))
        return OcrBatchResult(
            markdown=[p.with_suffix(".md") for p in pdfs if p.name not in self.failed],
            failed=[
                OcrFailure(pdf=p, error="boom") for p in pdfs if p.name in self.failed
            ],
        )

    def fetch_models(self, tier: str) -> None:
        self.fetched.append(tier)


def _install(monkeypatch: pytest.MonkeyPatch, rec: _Recorder) -> _Recorder:
    monkeypatch.setattr(batch, "ocr_pdfs", rec.ocr_pdfs)
    monkeypatch.setattr(batch, "fetch_models", rec.fetch_models)
    return rec


def test_missing_pdfs_skip_ocrd_pdfs_and_service_directories(mirror: Path) -> None:
    """Key order, then paper before SI in natural order; ``table.pdf`` is not an SI
    PDF and ``_mineru_home`` is not a key.
    """
    assert batch.missing_pdfs(mirror) == [
        mirror / "a" / "si" / "si2.pdf",
        mirror / "a" / "si" / "si10.pdf",
        mirror / "b" / "paper.pdf",
    ]


def test_collect_expands_directories_and_dedupes(mirror: Path, tmp_path: Path) -> None:
    """A directory gives its paper and SI PDFs whether OCR'd or not, a PDF path is kept
    as given, and ``--missing`` adds the rest without repeating a PDF.
    """
    loose = _touch(tmp_path / "loose.pdf")
    assert batch.collect_pdfs([mirror / "a", loose], mirror) == [
        mirror / "a" / "paper.pdf",
        mirror / "a" / "si" / "si2.pdf",
        mirror / "a" / "si" / "si10.pdf",
        loose,
        mirror / "b" / "paper.pdf",
    ]


def test_a_directory_with_no_pdf_is_refused(tmp_path: Path) -> None:
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(batch.NoPdfInDirectoryError) as refused:
        batch.collect_pdfs([empty], None)
    assert str(refused.value) == f"no paper.pdf or si/si*.pdf in directory {empty}"


def test_main_missing_runs_one_batch_from_data_root(
    monkeypatch: pytest.MonkeyPatch,
    mirror: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """``--missing`` reads ``$DATA_ROOT/torchcell-library``; the three PDFs go to one
    ``ocr_pdfs`` call with the default tier; exit 0 and the summary lines.
    """
    rec = _install(monkeypatch, _Recorder())
    monkeypatch.setenv("DATA_ROOT", str(tmp_path))
    assert batch.main(["--missing"]) == 0
    expected = [
        mirror / "a" / "si" / "si2.pdf",
        mirror / "a" / "si" / "si10.pdf",
        mirror / "b" / "paper.pdf",
    ]
    assert rec.calls == [
        (
            expected,
            {"tier": "advanced", "method": "auto", "device_mode": None, "dpi": None},
        )
    ]
    assert capsys.readouterr().out.splitlines() == [
        *map(str, expected),
        "3 PDF(s)",
        "3 OCR'd, 0 failed",
    ]


def test_main_reports_failures_and_exits_1(
    monkeypatch: pytest.MonkeyPatch, mirror: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    rec = _install(monkeypatch, _Recorder(failed=("si2.pdf",)))
    code = batch.main(
        ["--missing", "--root", str(mirror), "--tier", "standard", "--dpi", "300"]
    )
    assert code == 1
    assert rec.calls[0][1] == {
        "tier": "standard",
        "method": "auto",
        "device_mode": None,
        "dpi": 300,
    }
    out = capsys.readouterr().out.splitlines()
    assert out[-3:] == [
        f"FAILED {mirror / 'a' / 'si' / 'si2.pdf'}",
        "boom",
        "2 OCR'd, 1 failed",
    ]


def test_main_dry_run_lists_and_does_not_ocr(
    monkeypatch: pytest.MonkeyPatch, mirror: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    rec = _install(monkeypatch, _Recorder())
    assert batch.main(["--missing", "--root", str(mirror), "--dry-run"]) == 0
    assert rec.calls == []
    assert capsys.readouterr().out.splitlines()[-1] == "3 PDF(s)"


def test_main_fetch_models_fetches_and_exits(monkeypatch: pytest.MonkeyPatch) -> None:
    rec = _install(monkeypatch, _Recorder())
    assert batch.main(["--fetch-models", "--tier", "standard"]) == 0
    assert (rec.fetched, rec.calls) == (["standard"], [])


def test_main_without_pdfs_or_missing_is_a_usage_error(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    rec = _install(monkeypatch, _Recorder())
    with pytest.raises(SystemExit) as exited:
        batch.main([])
    assert exited.value.code == 2
    assert "give PDFs or directories, or --missing" in capsys.readouterr().err
    assert rec.calls == []
