# tests/torchcell/onboarding/test_paper_ocr.py
# [[tests.torchcell.onboarding.test_paper_ocr]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/onboarding/test_paper_ocr.py
"""The mirror-or-capture decision under slurm, and batch OCR outcomes."""

import subprocess
from pathlib import Path

import pytest

from torchcell.onboarding.config import OcrConfig
from torchcell.onboarding.paper_ocr import (
    GPU_WAIT_PREFIX,
    ensure_mirrored,
    mineru_env,
    ocr_pdfs,
    slurm_capture,
)
from torchcell.onboarding.state import Candidate

CANDIDATE = Candidate(
    slug="albert2018", row_name="Albert 2018", doi="10.7554/eLife.35471"
)


@pytest.fixture(autouse=True)
def data_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DATA_ROOT", str(tmp_path))
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)


def step(code: int, out: str = "", err: str = "") -> subprocess.CompletedProcess[str]:
    return subprocess.CompletedProcess(["srun"], code, stdout=out, stderr=err)


def never(doi: str, config: OcrConfig) -> subprocess.CompletedProcess[str]:
    raise AssertionError("capture must not run")


def test_a_mirrored_paper_is_left_alone() -> None:
    out = ensure_mirrored(
        CANDIDATE, OcrConfig(), mirrored=lambda: {"10.7554/elife.35471"}, capture=never
    )
    assert out == "already mirrored"


def test_disabled_ocr_waits_without_capturing() -> None:
    off = ensure_mirrored(
        CANDIDATE, OcrConfig(enabled=False), mirrored=set, capture=never
    )
    assert off == "not mirrored; OCR is disabled in the config"


def test_capture_is_one_slurm_step_given_the_doi_as_written() -> None:
    seen: list[str] = []

    def capture(doi: str, config: OcrConfig) -> subprocess.CompletedProcess[str]:
        seen.append(doi)
        return step(0, out="log line\n/mirror/albertKey2018\n")

    out = ensure_mirrored(CANDIDATE, OcrConfig(), mirrored=set, capture=capture)
    assert seen == ["10.7554/eLife.35471"]
    assert out == "captured under slurm: /mirror/albertKey2018"


BUSY = "srun: error: Unable to allocate resources: Requested nodes are busy"


def test_a_gpu_not_granted_in_time_is_a_wait_not_a_failed_capture() -> None:
    """The 2026-12-07 refusal: no card within the wait, so the step never ran."""
    busy = ensure_mirrored(
        CANDIDATE,
        OcrConfig(gpu_wait_minutes=45),
        mirrored=set,
        capture=lambda doi, config: step(
            1, err=f"srun: job 8412 queued and waiting for resources\n{BUSY}"
        ),
    )
    assert busy == (
        f"{GPU_WAIT_PREFIX}none granted within 45 min; tried again next cycle: "
        f"srun: job 8412 queued and waiting for resources\n{BUSY}"
    )
    for refusal in (
        "srun: error: Unable to allocate resources: Job can not start immediately",
        "srun: error: Immediate execution impossible, insufficient priority",
    ):

        def refused(
            doi: str, config: OcrConfig, err: str = refusal
        ) -> subprocess.CompletedProcess[str]:
            return step(1, err=err)

        said = ensure_mirrored(CANDIDATE, OcrConfig(), mirrored=set, capture=refused)
        assert said.startswith(GPU_WAIT_PREFIX)


def test_a_capture_that_ran_and_failed_is_reported_not_raised() -> None:
    failed = ensure_mirrored(
        CANDIDATE,
        OcrConfig(),
        mirrored=set,
        capture=lambda doi, config: step(
            1, err="Traceback ...\nValueError: no PDF attached to 10.7554/eLife.35471"
        ),
    )
    assert failed == (
        "not mirrored; slurm capture exited 1: "
        "Traceback ...\nValueError: no PDF attached to 10.7554/eLife.35471"
    )
    assert not failed.startswith(GPU_WAIT_PREFIX)


def test_the_step_queues_for_a_gpu_for_the_configured_wait(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: list[list[str]] = []

    def run(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        seen.append(cmd)
        return step(0, out="/mirror/key\n")

    monkeypatch.setattr(subprocess, "run", run)
    assert slurm_capture("10.1/x", OcrConfig()).stdout == "/mirror/key\n"
    assert slurm_capture("10.1/x", OcrConfig(gpu_wait_minutes=30)).returncode == 0
    assert [c[:2] for c in seen] == [
        ["srun", "--immediate=7200"],
        ["srun", "--immediate=1800"],
    ]
    assert "--gres=gpu:1" in seen[0] and seen[0][-1] == "10.1/x"


def test_the_step_environment_leaves_the_gpu_choice_to_slurm(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "3")
    env = mineru_env(OcrConfig(mineru_python="/envs/mineru/bin/python"))
    assert "CUDA_VISIBLE_DEVICES" not in env
    assert env["TORCHCELL_MINERU_PYTHON"] == "/envs/mineru/bin/python"


def test_batch_ocr_refuses_to_run_outside_slurm(tmp_path: Path) -> None:
    with pytest.raises(SystemExit, match="srun --gres=gpu:1"):
        ocr_pdfs([tmp_path / "a.pdf"], OcrConfig(), run=lambda pdf: pdf)


def test_batch_ocr_skips_done_pdfs_and_reports_each_outcome(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SLURM_JOB_ID", "1")
    done, todo, bad = (tmp_path / n for n in ("done.pdf", "todo.pdf", "bad.pdf"))
    for pdf in (done, todo, bad):
        pdf.write_bytes(b"%PDF")
    done.with_suffix(".md").write_text("text")

    def run(pdf: Path) -> Path:
        if pdf.name == "bad.pdf":
            raise RuntimeError("exit 1")
        return pdf.with_suffix(".md")

    outcomes = ocr_pdfs([done, todo, bad], OcrConfig(), run=run)
    assert outcomes == [
        (done, "skipped: markdown exists; re-OCR with `reocr`"),
        (todo, "ok: todo.md"),
        (bad, "failed: RuntimeError: exit 1"),
    ]
    assert done.with_suffix(".md").read_text() == "text"


def test_batch_ocr_has_no_way_to_rewrite_existing_markdown(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``force`` is gone: a pinned ``<stem>.md`` cannot be rewritten in place."""
    monkeypatch.setenv("SLURM_JOB_ID", "1")
    pdf = tmp_path / "paper.pdf"
    pdf.write_bytes(b"%PDF")
    pdf.with_suffix(".md").write_text("pinned")
    called: list[Path] = []

    def run(path: Path) -> Path:
        called.append(path)
        return path

    with pytest.raises(TypeError, match="force"):
        ocr_pdfs([pdf], OcrConfig(), force=True, run=run)  # type: ignore[call-arg]
    assert ocr_pdfs([pdf], OcrConfig(), run=run) == [
        (pdf, "skipped: markdown exists; re-OCR with `reocr`")
    ]
    assert called == []
    assert pdf.with_suffix(".md").read_text() == "pinned"
