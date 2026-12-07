# tests/torchcell/onboarding/test_reocr.py
# [[tests.torchcell.onboarding.test_reocr]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/onboarding/test_reocr.py
"""The pipeline's re-OCR request: submission, tracking, hold and prompt note.

Every ``sbatch`` and ``squeue`` call goes through ``supplements.run_command``, which an
autouse fixture replaces with a scripted fake; the MinerU version is passed in. A
finished job is played by writing its variant ledger by hand, so nothing reaches
slurm, a GPU or MinerU.
"""

import hashlib
import subprocess
import sys
from pathlib import Path

import pytest

from torchcell.literature.manifest import ProcessingRecord
from torchcell.literature.ocr_backfill import (
    VersionedOcrEntry,
    VersionedOcrLedger,
    ledger_path,
)
from torchcell.onboarding import reocr, supplements
from torchcell.onboarding.config import OcrConfig
from torchcell.onboarding.state import (
    Candidate,
    CandidateRun,
    ReocrRecord,
    ReocrRequest,
    StageName,
    StageOutcome,
    StatusTag,
)

KEY = "boerGrowthlimitingIntracellularMetabolites2010"
VARIANT = "mineru-4.2.3-standard-ocr-dpi300"
REQUEST = ReocrRequest(
    file="paper.pdf", page=2, lost_value="DBY11167 (MATa leu2 delta 1)"
)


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


@pytest.fixture(autouse=True)
def data_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DATA_ROOT", str(tmp_path))


@pytest.fixture(autouse=True)
def no_slurm(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(supplements, "run_command", FakeCommand({}))


def slurm(
    monkeypatch: pytest.MonkeyPatch, answers: dict[str, list[tuple[int, str, str]]]
) -> FakeCommand:
    command = FakeCommand(answers)
    monkeypatch.setattr(supplements, "run_command", command)
    return command


def version(config: OcrConfig) -> str:
    return "4.2.3"


def key_dir(tmp_path: Path) -> Path:
    folder = tmp_path / "torchcell-library" / KEY
    (folder / "si").mkdir(parents=True, exist_ok=True)
    (folder / "paper.pdf").write_bytes(b"%PDF boer")
    (folder / "paper.md").write_text("leu2\x081\n")
    (folder / "si" / "si1.pdf").write_bytes(b"%PDF si1")
    return folder


def make_run() -> CandidateRun:
    candidate = Candidate(slug="boer2010", row_name="Boer 2010", doi="10.1/b")
    return CandidateRun(candidate=candidate, worktree="/wt", citation_key=KEY)


def record(**fields: object) -> ReocrRecord:
    base: dict[str, object] = {
        "request": REQUEST,
        "stage": StageName.review,
        "method": "ocr",
        "dpi": 300,
        "tier": "standard",
        "variant": VARIANT,
        "job": 8700,
        "log": "/log/reocr_8700.log",
        "submitted_at": "t",
    }
    return ReocrRecord.model_validate({**base, **fields})


def write_ledger(folder: Path, pdf: str, text: bytes) -> str:
    """Play a finished job: the variant markdown and its ledger entry."""
    markdown = f"ocr/{VARIANT}/{pdf.removesuffix('.pdf')}.md"
    (folder / markdown).parent.mkdir(parents=True, exist_ok=True)
    (folder / markdown).write_bytes(text)
    sha = hashlib.sha256(text).hexdigest()
    entry = VersionedOcrEntry(
        pdf=pdf,
        pdf_sha256="p" * 64,
        markdown=markdown,
        markdown_sha256=sha,
        mineru_version="4.2.3",
        tier="standard",
        processing=ProcessingRecord(
            processor="p", tool="mineru", version="4.2.3", params={}, input_sha256=[]
        ),
        ocr_at="t",
    )
    ledger = VersionedOcrLedger(citation_key=KEY, variant=VARIANT, entries=[entry])
    ledger_path(folder, VARIANT).write_text(ledger.model_dump_json(indent=2))
    return sha


def blocked(tags: list[StatusTag], requests: list[ReocrRequest]) -> StageOutcome:
    return StageOutcome(
        status="blocked",
        summary="lost",
        blockers=["the OCR lost the allele"],
        blocker_tags=tags,
        reocr_requests=requests,
    )


# ------------------------------------------------------------------ submit


def test_submit_asks_slurm_for_one_gpu_and_names_mode_and_dpi_in_the_variant(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = key_dir(tmp_path)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "3")
    command = slurm(monkeypatch, {"sbatch": [(0, "8700;gilahyper\n", "")]})
    config = OcrConfig(mineru_python="/envs/torchcell-mineru/bin/python")

    rec = reocr.submit_reocr(
        make_run(), REQUEST, StageName.review, config, version=version
    )

    logs = tmp_path / "torchcell-onboarding" / "boer2010"
    assert (rec.job, rec.log, rec.error) == (8700, str(logs / "reocr_8700.log"), None)
    assert (rec.method, rec.dpi, rec.tier, rec.variant) == (
        "ocr",
        300,
        "standard",
        VARIANT,
    )
    assert rec.expected_markdown() == f"ocr/{VARIANT}/paper.md"
    assert rec.markdown is None and rec.stage is StageName.review
    cmd, env = command.calls[0]
    assert cmd == [
        "sbatch",
        "--parsable",
        "--job-name=reocr-boer2010",
        "--gres=gpu:1",
        "--cpus-per-task=8",
        "--mem=48G",
        "--time=02:00:00",
        f"--chdir={reocr.REPO}",
        f"--output={logs / 'reocr_%j.log'}",
        f"--wrap={sys.executable} -m torchcell.onboarding.reocr {KEY} paper.pdf "
        "--method ocr --dpi 300 --tier standard",
    ]
    assert "CUDA_VISIBLE_DEVICES" not in env
    assert env["PYTHONPATH"] == str(reocr.REPO)
    assert env["TORCHCELL_MINERU_PYTHON"] == "/envs/torchcell-mineru/bin/python"
    assert (folder / "paper.md").read_bytes() == b"leu2\x081\n"


def test_submit_refuses_a_missing_pdf_and_an_existing_variant_text(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = key_dir(tmp_path)
    command = slurm(monkeypatch, {})
    for bad in ("si/si2.pdf", "paper.md"):
        with pytest.raises(ValueError, match="is not a PDF in"):
            reocr.submit_reocr(
                make_run(),
                REQUEST.model_copy(update={"file": bad}),
                StageName.review,
                OcrConfig(),
                version=version,
            )
    write_ledger(folder, "paper.pdf", b"leu2 $\\Delta$ 1\n")
    with pytest.raises(ValueError, match="is already written"):
        reocr.submit_reocr(
            make_run(), REQUEST, StageName.review, OcrConfig(), version=version
        )
    assert command.calls == []


def test_a_refused_sbatch_is_the_record_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    key_dir(tmp_path)
    slurm(monkeypatch, {"sbatch": [(1, "", "sbatch: error: QOSMaxJobsPerUser\n")]})
    rec = reocr.submit_reocr(
        make_run(), REQUEST, StageName.review, OcrConfig(), version=version
    )
    assert (rec.job, rec.error, rec.surfaced) == (
        None,
        "sbatch failed: sbatch: error: QOSMaxJobsPerUser",
        True,
    )


def test_a_candidate_without_a_citation_key_cannot_be_re_ocrd() -> None:
    run = make_run().model_copy(update={"citation_key": None})
    with pytest.raises(ValueError, match="boer2010 has no citation key yet"):
        reocr.key_dir(run)


# ------------------------------------------------------------------ refresh + hold


def test_refresh_fills_in_the_text_waits_on_a_queued_job_and_fails_an_ended_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = key_dir(tmp_path)
    sha = write_ledger(folder, "paper.pdf", b"leu2 $\\Delta$ 1\n")
    si = REQUEST.model_copy(update={"file": "si/si1.pdf"})
    run = make_run()
    run.reocr = [
        record(),
        record(request=si, job=8701, log="/log/reocr_8701.log"),
        record(request=si, job=8702, log="/log/reocr_8702.log"),
        record(error="sbatch failed: x", job=None),
    ]
    command = slurm(
        monkeypatch, {"squeue": [(0, "8701\n", ""), (0, "", ""), (0, "8701\n", "")]}
    )

    ended = reocr.refresh(run)

    done, queued, gone, refused = run.reocr
    assert ended == [done, gone]
    assert (done.markdown, done.markdown_sha256, done.error) == (
        f"ocr/{VARIANT}/paper.md",
        sha,
        None,
    )
    assert (queued.markdown, queued.error) == (None, None)
    assert gone.error == (
        f"slurm job 8702 ended without writing ocr/{VARIANT}/si/si1.md; "
        "log /log/reocr_8702.log"
    )
    assert refused.error == "sbatch failed: x"
    assert reocr.refresh(run) == []  # only the queued job is still open
    assert [c[0][-1] for c in command.calls] == [
        "--jobs=8701",
        "--jobs=8702",
        "--jobs=8701",
    ]
    assert (folder / "paper.md").read_bytes() == b"leu2\x081\n"


def test_hold_waits_on_a_running_job_then_blocks_once_on_a_job_without_text(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    key_dir(tmp_path)
    run = make_run()
    run.reocr = [record()]
    slurm(monkeypatch, {"squeue": [(0, "8700\n", ""), (0, "8700\n", ""), (0, "", "")]})

    waiting = reocr.hold(run, StageName.review)
    assert waiting is not None
    assert (waiting.ok, waiting.waiting, waiting.blockers) == (False, True, [])
    assert waiting.message == (
        "re-OCR of paper.pdf running in slurm job 8700 (/log/reocr_8700.log)"
    )
    assert reocr.hold(run, StageName.loader) is None  # another stage does not wait

    stopped = reocr.hold(run, StageName.review)
    assert stopped is not None
    assert (stopped.ok, stopped.waiting, stopped.tags) == (
        False,
        False,
        [StatusTag.needs_reocr],
    )
    assert stopped.blockers == [
        f"re-OCR of paper.pdf: slurm job 8700 ended without writing "
        f"ocr/{VARIANT}/paper.md; log /log/reocr_8700.log"
    ]
    assert reocr.hold(run, StageName.review) is None  # a failure blocks once


def test_hold_lets_the_session_start_once_the_text_is_written(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    write_ledger(key_dir(tmp_path), "paper.pdf", b"leu2 $\\Delta$ 1\n")
    run = make_run()
    run.reocr = [record()]
    command = slurm(monkeypatch, {})
    assert reocr.hold(run, StageName.review) is None
    assert run.reocr[0].markdown == f"ocr/{VARIANT}/paper.md"
    assert command.calls == []


# ------------------------------------------------------------------ prompt note


def test_the_prompt_note_names_the_new_file_its_sha256_and_how_to_cite_it(
    tmp_path: Path,
) -> None:
    folder = key_dir(tmp_path)
    run = make_run()
    assert reocr.prompt_note(run) == ""
    run.reocr = [
        record(markdown=f"ocr/{VARIANT}/paper.md", markdown_sha256="ab" * 32),
        record(job=8701),
    ]
    note = reocr.prompt_note(run)
    assert note.startswith("\n\n## Re-OCR'd text\n")
    assert "Provenance(source_uri=<path relative to the key folder>" in note
    assert note.endswith(
        f"- `{folder}/ocr/{VARIANT}/paper.md` (source_uri `ocr/{VARIANT}/paper.md`, "
        f"sha256 `{'ab' * 32}`; MinerU variant `{VARIANT}`, parse mode ocr, DPI 300; "
        f"ledger `{folder}/ocr/{VARIANT}/versioned_ocr.json`): paper.pdf page 2, "
        "requested for: DBY11167 (MATa leu2 delta 1)\n"
    )
    assert note.count("\n- ") == 1  # the open record is not listed


# ------------------------------------------------------------------ request


def test_a_needs_reocr_only_outcome_submits_each_request_and_reopens(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    key_dir(tmp_path)
    slurm(monkeypatch, {"sbatch": [(0, "8700\n", ""), (0, "8701\n", "")]})
    si = ReocrRequest(file="si/si1.pdf", page=5, lost_value="50 mg/l L-arginine HCl")
    run = make_run()
    outcome = blocked([StatusTag.needs_reocr], [REQUEST, si])

    reopen, said = reocr.request_reocr(
        run, StageName.review, outcome, OcrConfig(), version=version
    )

    assert reopen is True
    assert said == (
        f"re-OCR of paper.pdf into ocr/{VARIANT} submitted as slurm job 8700; "
        f"re-OCR of si/si1.pdf into ocr/{VARIANT} submitted as slurm job 8701"
    )
    assert [(r.request, r.job, r.stage) for r in run.reocr] == [
        (REQUEST, 8700, StageName.review),
        (si, 8701, StageName.review),
    ]


def test_another_blocker_keeps_the_stage_blocked_but_the_text_is_still_made(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    key_dir(tmp_path)
    slurm(monkeypatch, {"sbatch": [(0, "8700\n", "")]})
    run = make_run()
    outcome = blocked([StatusTag.needs_reocr, StatusTag.needs_schema_change], [REQUEST])
    reopen, _ = reocr.request_reocr(
        run, StageName.review, outcome, OcrConfig(), version=version
    )
    assert reopen is False
    assert [r.job for r in run.reocr] == [8700]


def test_a_file_already_re_ocrd_in_the_default_mode_is_not_submitted_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    key_dir(tmp_path)
    command = slurm(monkeypatch, {})
    run = make_run()
    run.reocr = [record(markdown=f"ocr/{VARIANT}/paper.md", markdown_sha256="ab")]
    reopen, said = reocr.request_reocr(
        run,
        StageName.review,
        blocked([StatusTag.needs_reocr], [REQUEST]),
        OcrConfig(),
        version=version,
    )
    assert reopen is False
    assert said == (
        f"paper.pdf already has a re-OCR into ocr/{VARIANT} (slurm job 8700); a "
        "second run in the same mode would lose the same value, so another mode is "
        "the owner's call"
    )
    assert command.calls == [] and len(run.reocr) == 1


def test_a_needs_reocr_outcome_without_requests_or_with_a_refused_job_stays_blocked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    key_dir(tmp_path)
    run = make_run()
    assert reocr.request_reocr(
        run, StageName.review, blocked([StatusTag.needs_reocr], []), OcrConfig()
    ) == (False, "needs-reocr without a reocr_requests entry; nothing submitted")
    slurm(monkeypatch, {"sbatch": [(1, "", "sbatch: error: invalid gres")]})
    reopen, said = reocr.request_reocr(
        run,
        StageName.review,
        blocked([StatusTag.needs_reocr], [REQUEST]),
        OcrConfig(),
        version=version,
    )
    assert (reopen, said) == (
        False,
        "re-OCR of paper.pdf: sbatch failed: sbatch: error: invalid gres",
    )


# ------------------------------------------------------------------ job entry


def test_the_job_entry_runs_only_under_slurm_and_re_ocrs_into_the_variant(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    folder = key_dir(tmp_path)
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    with pytest.raises(SystemExit, match="only inside a slurm job"):
        reocr.main([KEY, "paper.pdf"])
    calls: list[tuple[Path, str, str, dict[str, object]]] = []

    def fake(root: Path, key: str, pdf: str, **kwargs: object) -> VersionedOcrEntry:
        calls.append((root, key, pdf, kwargs))
        write_ledger(folder, pdf, b"text\n")
        ledger = ledger_path(folder, VARIANT).read_text()
        return VersionedOcrLedger.model_validate_json(ledger).entries[0]

    monkeypatch.setenv("SLURM_JOB_ID", "8700")
    monkeypatch.setattr(reocr, "reocr_pdf", fake)
    assert reocr.main([KEY, "si/si1.pdf", "--dpi", "400"]) == 0
    assert calls == [
        (
            tmp_path / "torchcell-library",
            KEY,
            "si/si1.pdf",
            {"method": "ocr", "dpi": 400, "tier": "standard"},
        )
    ]
    assert f'"markdown": "ocr/{VARIANT}/si/si1.md"' in capsys.readouterr().out
