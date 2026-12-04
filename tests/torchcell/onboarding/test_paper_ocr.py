# tests/torchcell/onboarding/test_paper_ocr.py
# [[tests.torchcell.onboarding.test_paper_ocr]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/onboarding/test_paper_ocr.py
"""GPU selection, the mirror-or-capture decision, and batch OCR outcomes."""

import os
from pathlib import Path
from typing import Any

import pytest

from torchcell.onboarding.config import OcrConfig
from torchcell.onboarding.paper_ocr import (
    ensure_mirrored,
    free_gpus,
    ocr_pdfs,
    pick_gpu,
)
from torchcell.onboarding.state import Candidate

TABLE = "0, 38241\n1, 40951\n2, 18\n3, 900\n"
CANDIDATE = Candidate(
    slug="albert2018", row_name="Albert 2018", doi="10.7554/eLife.35471"
)


@pytest.fixture(autouse=True)
def data_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DATA_ROOT", str(tmp_path))
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)


def test_free_gpus_are_those_at_or_under_the_memory_threshold() -> None:
    assert free_gpus(TABLE, 1000) == [2, 3]
    assert free_gpus(TABLE, 18) == [2]
    assert free_gpus(TABLE, 10) == []


def test_pick_gpu_respects_the_allowed_list() -> None:
    assert pick_gpu(OcrConfig(), lambda: TABLE) == 2
    assert pick_gpu(OcrConfig(gpus=[3]), lambda: TABLE) == 3
    assert pick_gpu(OcrConfig(gpus=[0, 1]), lambda: TABLE) is None


def test_a_mirrored_paper_is_left_alone() -> None:
    def never(*args: Any, **kwargs: Any) -> Path:
        raise AssertionError("capture must not run")

    out = ensure_mirrored(
        CANDIDATE, OcrConfig(), mirrored=lambda: {"10.7554/elife.35471"}, capture=never
    )
    assert out == "already mirrored"


def test_capture_runs_on_the_free_gpu_and_restores_the_environment() -> None:
    seen: dict[str, Any] = {}

    def capture(lib: object, doi: str, *, do_ocr: bool) -> Path:
        seen.update(
            doi=doi, do_ocr=do_ocr, gpu=os.environ["CUDA_VISIBLE_DEVICES"], lib=lib
        )
        return Path("/mirror/albertKey2018")

    out = ensure_mirrored(
        CANDIDATE,
        OcrConfig(),
        mirrored=set,
        library=lambda: "LIB",  # type: ignore[arg-type,return-value]
        capture=capture,
        query=lambda: TABLE,
    )
    assert out == "captured albertKey2018 on GPU 2"
    assert seen == {
        "doi": "10.7554/eLife.35471",
        "do_ocr": True,
        "gpu": "2",
        "lib": "LIB",
    }
    assert "CUDA_VISIBLE_DEVICES" not in os.environ


def test_no_free_gpu_or_disabled_ocr_waits_without_capturing() -> None:
    def never(*args: Any, **kwargs: Any) -> Path:
        raise AssertionError("capture must not run")

    busy = ensure_mirrored(
        CANDIDATE, OcrConfig(), mirrored=set, capture=never, query=lambda: "0, 40000\n"
    )
    assert busy == "not mirrored; no GPU under 1000 MiB used"
    off = ensure_mirrored(
        CANDIDATE, OcrConfig(enabled=False), mirrored=set, capture=never
    )
    assert off == "not mirrored; OCR is disabled in the config"


def test_a_capture_error_is_reported_not_raised() -> None:
    def broken(lib: object, doi: str, *, do_ocr: bool) -> Path:
        raise RuntimeError("MinerU failed (exit 1) on paper.pdf")

    out = ensure_mirrored(
        CANDIDATE,
        OcrConfig(),
        mirrored=set,
        library=lambda: "LIB",  # type: ignore[arg-type,return-value]
        capture=broken,
        query=lambda: TABLE,
    )
    assert (
        out
        == "capture failed on GPU 2: RuntimeError: MinerU failed (exit 1) on paper.pdf"
    )


def test_batch_ocr_skips_done_pdfs_and_reports_each_outcome(tmp_path: Path) -> None:
    done, todo, bad = (tmp_path / n for n in ("done.pdf", "todo.pdf", "bad.pdf"))
    for pdf in (done, todo, bad):
        pdf.write_bytes(b"%PDF")
    done.with_suffix(".md").write_text("text")

    def run(pdf: Path) -> Path:
        if pdf.name == "bad.pdf":
            raise RuntimeError("exit 1")
        return pdf.with_suffix(".md")

    outcomes = ocr_pdfs([done, todo, bad], OcrConfig(), run=run, query=lambda: TABLE)
    assert outcomes == [
        (done, "skipped: markdown exists"),
        (todo, "ok on GPU 2: todo.md"),
        (bad, "failed: RuntimeError: exit 1"),
    ]
    forced = ocr_pdfs([done], OcrConfig(), force=True, run=run, query=lambda: TABLE)
    assert forced == [(done, "ok on GPU 2: done.md")]
    busy = ocr_pdfs([todo], OcrConfig(), run=run, query=lambda: "0, 40000\n")
    assert busy == [(todo, "skipped: no free GPU")]
