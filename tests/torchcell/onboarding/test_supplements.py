# tests/torchcell/onboarding/test_supplements.py
# [[tests.torchcell.onboarding.test_supplements]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/onboarding/test_supplements.py
"""The mirror stage's supplement step, with a fake capture and fake slurm.

The capture is a stand-in for ``capture_key`` returning a scripted
``KeySiResult``; ``sbatch`` and ``squeue`` are a recorded fake command. Mirror keys
are real directories under ``tmp_path`` with a real ``manifest.json``, so the
PDF-without-text logic runs on the same files the stage reads. Every slurm call
goes through ``supplements.run_command``, which an autouse fixture replaces with a
command that answers nothing; a test that expects slurm calls installs its own.
Nothing reaches the network, slurm or a GPU.
"""

import hashlib
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import httpx
import pytest

from torchcell.literature.capture_si import KeyRequest, KeySiResult, SiFile, SiOutcome
from torchcell.literature.manifest import (
    ArtifactRecord,
    Manifest,
    _role_for,
    write_manifest,
)
from torchcell.onboarding import supplements
from torchcell.onboarding.config import OcrConfig
from torchcell.onboarding.stages import check_mirror
from torchcell.onboarding.state import Candidate, CandidateRun, SupplementRecord
from torchcell.onboarding.supplements import (
    MAX_OCR_JOBS,
    check_supplements,
    ensure_supplements,
    job_active,
    key_dir_for_doi,
    submit_ocr,
    unocred_pdfs,
)

DOI = "10.1016/j.molcel.2013.09.010"
KEY = "sunGlobalAnalysisEukaryotic2013"


@pytest.fixture(autouse=True)
def data_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DATA_ROOT", str(tmp_path))


@pytest.fixture(autouse=True)
def no_slurm(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(supplements, "run_command", FakeCommand({}))


def slurm(
    monkeypatch: pytest.MonkeyPatch, answers: dict[str, list[tuple[int, str, str]]]
) -> "FakeCommand":
    command = FakeCommand(answers)
    monkeypatch.setattr(supplements, "run_command", command)
    return command


def root(tmp_path: Path) -> Path:
    return tmp_path / "torchcell-library"


def make_run() -> CandidateRun:
    candidate = Candidate(slug="sun2013", row_name="Sun 2013 (cDTA)", doi=DOI)
    return CandidateRun(candidate=candidate, worktree="/wt")


def mirror_key(tmp_path: Path, files: dict[str, bytes], paper_md: bool = True) -> Path:
    """A mirrored key holding ``files``, each recorded in its manifest."""
    key_dir = root(tmp_path) / KEY
    (key_dir / "si").mkdir(parents=True)
    if paper_md:
        (key_dir / "paper.md").write_text("# paper\n")
    records = []
    for rel, data in files.items():
        (key_dir / rel).write_bytes(data)
        records.append(
            ArtifactRecord(
                path=rel,
                role=_role_for(rel),
                bytes=len(data),
                sha256=hashlib.sha256(data).hexdigest(),
            )
        )
    write_manifest(key_dir, Manifest(citation_key=KEY, doi=DOI.upper(), files=records))
    return key_dir


class FakeCommand:
    """Stands in for ``run_command``: scripted answers per program, every call kept."""

    def __init__(self, answers: dict[str, list[tuple[int, str, str]]]) -> None:
        """Queue ``(returncode, stdout, stderr)`` answers for each program."""
        self.answers = answers
        self.calls: list[tuple[list[str], dict[str, str]]] = []

    def __call__(
        self, cmd: list[str], env: dict[str, str]
    ) -> subprocess.CompletedProcess[str]:
        """Record the call and return the program's next answer."""
        self.calls.append((cmd, env))
        code, out, err = self.answers[cmd[0]].pop(0)
        return subprocess.CompletedProcess(cmd, code, out, err)

    def programs(self) -> list[str]:
        """The program of each call, in call order."""
        return [cmd[0] for cmd, _ in self.calls]


class FakeCapture:
    """Stands in for ``capture_key``: returns queued results, records requests."""

    def __init__(self, results: list[KeySiResult]) -> None:
        """Queue the results to return, in call order."""
        self.results = results
        self.requests: list[tuple[KeyRequest, bool]] = []

    def __call__(
        self, client: httpx.Client, root: Path, request: KeyRequest, *, do_ocr: bool
    ) -> KeySiResult:
        """Record the request and return the next queued result."""
        self.requests.append((request, do_ocr))
        return self.results[len(self.requests) - 1]


def offline_client() -> httpx.Client:
    def refuse(request: httpx.Request) -> httpx.Response:
        raise AssertionError(f"unexpected request {request.url}")

    return httpx.Client(transport=httpx.MockTransport(refuse))


def result(outcome: SiOutcome, **fields: Any) -> KeySiResult:
    return KeySiResult(citation_key=KEY, doi=DOI, outcome=outcome, **fields)


def ensure(
    run: CandidateRun, tmp_path: Path, capture: FakeCapture, **kwargs: Any
) -> str:
    return ensure_supplements(
        run,
        OcrConfig(),
        root=root(tmp_path),
        capture=capture,
        client=offline_client,
        **kwargs,
    )


def test_key_dir_for_doi_matches_case_insensitively(tmp_path: Path) -> None:
    assert key_dir_for_doi(root(tmp_path), DOI) is None
    key_dir = mirror_key(tmp_path, {})
    assert key_dir_for_doi(root(tmp_path), DOI) == key_dir


def test_unocred_pdfs_splits_pdfs_whose_markdown_would_be_overwritten(
    tmp_path: Path,
) -> None:
    key_dir = mirror_key(
        tmp_path,
        {
            "si/si1.pdf": b"%PDF one",
            "si/si1.md": b"# si1\n",
            "si/si2.pdf": b"%PDF two",
            "si/si3.xlsx": b"PK",
            "si/si4.pdf": b"%PDF four",
        },
    )
    (key_dir / "si" / "si4.md").write_text("# unrecorded\n")
    assert unocred_pdfs(key_dir) == (["si/si2.pdf"], ["si/si4.pdf"])


def test_job_active_reads_squeue_and_raises_on_an_unexpected_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    command = slurm(
        monkeypatch,
        {
            "squeue": [
                (0, "8401\n", ""),
                (0, "", ""),
                (1, "", "slurm_load_jobs error: Invalid job id specified"),
                (1, "", "slurm_load_jobs error: Unable to contact slurm controller"),
            ]
        },
    )
    assert job_active(8401) is True
    assert job_active(8401) is False
    assert job_active(8401) is False
    with pytest.raises(RuntimeError, match="Unable to contact slurm controller"):
        job_active(8401)
    assert command.calls[0][0] == ["squeue", "--noheader", "--format=%i", "--jobs=8401"]


def test_submit_ocr_asks_slurm_for_one_gpu_and_runs_ocr_recorded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2")
    command = slurm(monkeypatch, {"sbatch": [(0, "8401;gilahyper\n", "")]})
    config = OcrConfig(mineru_python="/envs/torchcell-mineru/bin/python")
    job, log = submit_ocr(make_run(), KEY, config)
    assert job == 8401
    assert log == str(tmp_path / "torchcell-onboarding" / "sun2013" / "si_ocr_8401.log")
    cmd, env = command.calls[0]
    repo = supplements.REPO
    assert cmd == [
        "sbatch",
        "--parsable",
        "--job-name=si-ocr-sun2013",
        "--gres=gpu:1",
        "--cpus-per-task=8",
        "--mem=48G",
        f"--chdir={repo}",
        f"--output={tmp_path / 'torchcell-onboarding' / 'sun2013' / 'si_ocr_%j.log'}",
        f"--wrap={sys.executable} {repo / 'scripts' / 'lit_capture_si.py'} {KEY} "
        "--ocr-recorded",
    ]
    assert "CUDA_VISIBLE_DEVICES" not in env
    assert env["PYTHONPATH"] == str(repo)
    assert env["TORCHCELL_MINERU_PYTHON"] == "/envs/torchcell-mineru/bin/python"
    assert env["DATA_ROOT"] == os.environ["DATA_ROOT"]


def test_submit_ocr_returns_the_sbatch_error(monkeypatch: pytest.MonkeyPatch) -> None:
    slurm(monkeypatch, {"sbatch": [(1, "", "sbatch: error: invalid gres\n")]})
    assert submit_ocr(make_run(), KEY, OcrConfig()) == (
        None,
        "sbatch failed: sbatch: error: invalid gres",
    )


def test_nothing_happens_before_the_paper_has_its_ocr_text(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mirror_key(tmp_path, {}, paper_md=False)
    capture, command = FakeCapture([]), slurm(monkeypatch, {})
    run = make_run()
    assert ensure(run, tmp_path, capture) == ""
    assert capture.requests == [] and command.calls == [] and run.supplements is None


def test_a_manual_supplement_is_recorded_once_and_passes_with_its_url(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    key_dir = mirror_key(tmp_path, {})
    url = "https://www.science.org/doi/suppl/10.1126/science.aaf2786"
    capture = FakeCapture(
        [
            result(
                SiOutcome.MANUAL,
                route="aaas",
                manual_url=url,
                detail="HTTP 403 from " + url,
            )
        ]
    )
    command = slurm(monkeypatch, {})
    run = make_run()
    assert ensure(run, tmp_path, capture) == "supplements manual"
    assert capture.requests == [
        (KeyRequest(citation_key=KEY, doi=DOI), False)
    ]  # network only; OCR is slurm's
    assert ensure(run, tmp_path, capture) == ""
    assert len(capture.requests) == 1 and command.calls == []
    assert run.supplements is not None and run.supplements.needs_manual()
    check = check_mirror(run)
    assert (check.ok, check.waiting) == (True, False)
    assert check.message == (
        f"mirrored as {KEY}; supplements: NOT fetched by script: a person downloads "
        f"it from {url} into `{key_dir}/si/` (needs-manual-download)."
    )


def test_a_failed_capture_stops_the_stage_and_is_captured_again(tmp_path: Path) -> None:
    mirror_key(tmp_path, {})
    error = "BlockedError: HTTP 429 from https://pmc.ncbi.nlm.nih.gov/tools/idconv"
    capture = FakeCapture(
        [result(SiOutcome.FAILED, error=error), result(SiOutcome.NONE_LISTED)]
    )
    run = make_run()
    ensure(run, tmp_path, capture)
    failed = check_mirror(run)
    assert (failed.ok, failed.waiting) == (False, False)
    assert failed.message == (
        f"mirrored as {KEY}; supplement capture failed: {error}; captured again "
        "next cycle"
    )
    assert ensure(run, tmp_path, capture) == "supplements none_listed"
    assert check_mirror(run).ok is True


def test_force_captures_again_and_keeps_the_ocr_jobs(tmp_path: Path) -> None:
    mirror_key(tmp_path, {})
    capture = FakeCapture([result(SiOutcome.PRESENT)])
    run = make_run()
    run.supplements = SupplementRecord(
        outcome=SiOutcome.MANUAL,
        mirror_dir="d",
        captured_at="t",
        ocr_jobs=[8401],
        ocr_logs=["l"],
    )
    assert ensure(run, tmp_path, capture, force=True) == ("supplements present")
    assert run.supplements.outcome is SiOutcome.PRESENT
    assert (run.supplements.ocr_jobs, run.supplements.ocr_logs) == ([8401], ["l"])
    assert not run.supplements.needs_manual()


def test_a_pdf_without_text_gets_one_job_and_the_stage_waits_on_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    key_dir = mirror_key(tmp_path, {"si/si2.pdf": b"%PDF two"})
    capture = FakeCapture(
        [
            result(
                SiOutcome.CAPTURED,
                route="elsevier",
                files=[
                    SiFile(
                        path="si/si2.pdf",
                        original_filename="mmc2.pdf",
                        source_url="u",
                        retriever="r",
                    )
                ],
            )
        ]
    )
    command = slurm(
        monkeypatch,
        {
            "sbatch": [(0, "8401\n", "")],
            "squeue": [(0, "8401\n", ""), (0, "8401\n", "")],
        },
    )
    run = make_run()
    said = ensure(run, tmp_path, capture)
    assert said == "supplements captured; OCR of si/si2.pdf submitted as slurm job 8401"
    log = tmp_path / "torchcell-onboarding" / "sun2013" / "si_ocr_8401.log"
    assert run.supplements is not None
    assert (run.supplements.ocr_jobs, run.supplements.ocr_logs) == ([8401], [str(log)])
    # the next cycle sees the job queued: no second submission, the stage waits
    assert ensure(run, tmp_path, capture) == ""
    waiting = check_mirror(run)
    assert (waiting.ok, waiting.waiting) == (False, True)
    assert waiting.message == (
        f"mirrored as {KEY}; OCR of si/si2.pdf running in slurm job 8401 ({log})"
    )
    assert command.programs() == ["sbatch", "squeue", "squeue"]
    # the job wrote and recorded the markdown: the stage passes
    (key_dir / "si" / "si2.md").write_text("# si2\n")
    manifest = Manifest.model_validate_json((key_dir / "manifest.json").read_text())
    manifest.files.append(
        ArtifactRecord(path="si/si2.md", role="si_ocr", bytes=6, sha256="0" * 64)
    )
    write_manifest(key_dir, manifest)
    done = check_mirror(run)
    assert done.ok is True
    assert done.message == (
        f"mirrored as {KEY}; supplements: captured into `{key_dir}/si/`: si/si2.pdf."
    )


def test_a_job_that_ended_without_text_is_resubmitted_up_to_the_cap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mirror_key(tmp_path, {"si/si2.pdf": b"%PDF two"})
    gone = (1, "", "slurm_load_jobs error: Invalid job id specified")
    slurm(
        monkeypatch,
        {
            "sbatch": [(0, "8401\n", ""), (0, "8402\n", "")],
            "squeue": [gone, gone, gone, gone],
        },
    )
    run = make_run()
    capture = FakeCapture([result(SiOutcome.PRESENT)])
    ensure(run, tmp_path, capture)
    said = ensure(run, tmp_path, capture)
    assert said == "OCR of si/si2.pdf submitted as slurm job 8402"
    assert ensure(run, tmp_path, capture) == ""
    assert run.supplements is not None
    assert len(run.supplements.ocr_jobs) == MAX_OCR_JOBS == 2
    stopped = check_mirror(run)
    assert (stopped.ok, stopped.waiting) == (False, False)
    assert stopped.message.startswith(
        f"mirrored as {KEY}; slurm OCR jobs [8401, 8402] ended and si/si2.pdf "
        "still has no text; logs: "
    )


def test_markdown_ocr_would_overwrite_blocks_without_a_job(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    key_dir = mirror_key(tmp_path, {"si/si2.pdf": b"%PDF two"})
    (key_dir / "si" / "si2.md").write_text("# pinned by a loader\n")
    command = slurm(monkeypatch, {})
    run = make_run()
    ensure(run, tmp_path, FakeCapture([result(SiOutcome.PRESENT)]))
    assert command.calls == []
    check = check_mirror(run)
    assert (check.ok, check.waiting) == (False, False)
    assert check.message == (
        f"mirrored as {KEY}; si/si2.md exist in {key_dir} but the manifest does not "
        "record them; OCR would overwrite them, so a person records or moves them first"
    )
    assert (key_dir / "si" / "si2.md").read_text() == "# pinned by a loader\n"


def test_a_refused_submission_stops_the_stage_with_the_sbatch_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    key_dir = mirror_key(tmp_path, {"si/si2.pdf": b"%PDF two"})
    slurm(monkeypatch, {"sbatch": [(1, "", "sbatch: error: QOSMaxJobsPerUser")]})
    run = make_run()
    ensure(run, tmp_path, FakeCapture([result(SiOutcome.PRESENT)]))
    check = check_supplements(run, key_dir)
    assert check == supplements.SupplementCheck(
        ok=False, message="sbatch failed: sbatch: error: QOSMaxJobsPerUser"
    )
