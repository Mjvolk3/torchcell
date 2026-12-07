# tests/torchcell/onboarding/test_onboarding_cli.py
# [[tests.torchcell.onboarding.test_onboarding_cli]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/onboarding/test_onboarding_cli.py
"""The command line's own helpers: batch files, status lines, reopening a stage."""

import json
from pathlib import Path

import pytest

from torchcell.onboarding import reocr
from torchcell.onboarding.__main__ import read_batch, reocr_command, reopen, status_line
from torchcell.onboarding.config import OcrConfig, PipelineConfig
from torchcell.onboarding.state import (
    Candidate,
    CandidateRun,
    ReocrRecord,
    ReocrRequest,
    StageName,
    StageStatus,
    load_run,
    now,
    save_run,
)


@pytest.fixture(autouse=True)
def data_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DATA_ROOT", str(tmp_path))


def blocked_run() -> CandidateRun:
    run = CandidateRun(
        candidate=Candidate(slug="boer2010", row_name="Boer 2010", doi="10.1/x"),
        worktree="/wt",
    )
    run.stages[StageName.mirror].status = StageStatus.passed
    loader = run.stages[StageName.loader]
    loader.status = StageStatus.blocked
    loader.attempts = 2
    loader.session_id = "abc"
    loader.transcripts = ["loader_1.jsonl", "loader_2.jsonl"]
    loader.cost_usd = 3.5
    return run


def test_read_batch_derives_a_slug_only_when_the_row_gives_none(tmp_path: Path) -> None:
    path = tmp_path / "batch.json"
    path.write_text(
        json.dumps(
            [
                {"row_name": "Albert 2018 (eQTL in 1,012 segregants)", "doi": "10.1/a"},
                {"row_name": "de Boer 2020 (GPRA)", "doi": "10.1/b", "slug": "deboer"},
            ]
        )
    )
    assert [(c.slug, c.doi) for c in read_batch(path)] == [
        ("albert2018", "10.1/a"),
        ("deboer", "10.1/b"),
    ]


def test_status_line_gives_slug_cost_and_every_stage_in_order() -> None:
    line = status_line(blocked_run())
    assert line.startswith(
        "boer2010               $   3.50  mirror=passed gate=pending"
    )
    assert "loader=blocked" in line
    assert line.split()[3:] == [
        f"{n}={blocked_run().stages[n].status}" for n in StageName
    ]


def test_reopen_resets_the_session_and_keeps_the_earlier_transcripts() -> None:
    run = blocked_run()
    reopen(run, StageName.loader)
    saved = load_run("boer2010").stages[StageName.loader]
    assert (saved.status, saved.attempts, saved.session_id) == (
        StageStatus.pending,
        0,
        None,
    )
    assert saved.transcripts == ["loader_1.jsonl", "loader_2.jsonl"]
    assert saved.cost_usd == 3.5
    assert load_run("boer2010").stages[StageName.mirror].status is StageStatus.passed


def test_reopen_records_when_so_the_gate_check_can_ask_for_a_new_verdict() -> None:
    run = blocked_run()
    assert run.stages[StageName.loader].reopened_at is None
    before = now()
    reopen(run, StageName.loader)
    stamp = load_run("boer2010").stages[StageName.loader].reopened_at
    assert stamp is not None and before <= stamp <= now()


def test_reocr_command_submits_records_and_reopens_the_next_stage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = blocked_run()
    run.citation_key = "boerKey2010"
    for name in (StageName.gate, StageName.raw):
        run.stages[name].status = StageStatus.passed
    save_run(run)
    submitted: list[tuple[ReocrRequest, StageName, str, int]] = []

    def fake_submit(
        run: CandidateRun,
        request: ReocrRequest,
        stage: StageName,
        config: OcrConfig,
        *,
        method: str,
        dpi: int,
    ) -> ReocrRecord:
        submitted.append((request, stage, method, dpi))
        return ReocrRecord(
            request=request,
            stage=stage,
            method=method,
            dpi=dpi,
            tier="standard",
            variant=f"mineru-4.2.3-standard-{method}-dpi{dpi}",
            job=8700,
            log="/log/reocr_8700.log",
            submitted_at="t",
        )

    monkeypatch.setattr(reocr, "submit_reocr", fake_submit)
    request = ReocrRequest(file="paper.pdf", page=2, lost_value="leu2 delta 1")
    said = reocr_command("boer2010", request, PipelineConfig(), None, "ocr", 400)
    assert said == (
        "re-OCR of paper.pdf into ocr/mineru-4.2.3-standard-ocr-dpi400 submitted as "
        "slurm job 8700 (/log/reocr_8700.log); loader pending until it ends"
    )
    assert submitted == [(request, StageName.loader, "ocr", 400)]
    saved = load_run("boer2010")
    assert [r.job for r in saved.reocr] == [8700]
    loader = saved.stages[StageName.loader]
    assert (loader.status, loader.session_id, loader.attempts) == (
        StageStatus.pending,
        None,
        0,
    )


def test_reocr_command_leaves_the_stage_blocked_when_sbatch_refuses(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    save_run(blocked_run())

    def refused(
        run: CandidateRun,
        request: ReocrRequest,
        stage: StageName,
        *a: object,
        **k: object,
    ) -> ReocrRecord:
        return ReocrRecord(
            request=request,
            stage=stage,
            method="ocr",
            dpi=300,
            tier="standard",
            variant="v",
            submitted_at="t",
            error="sbatch failed: invalid gres",
            surfaced=True,
        )

    monkeypatch.setattr(reocr, "submit_reocr", refused)
    request = ReocrRequest(file="paper.pdf", page=2, lost_value="x")
    said = reocr_command(
        "boer2010", request, PipelineConfig(), StageName.loader, "ocr", 300
    )
    assert said == "not submitted: sbatch failed: invalid gres"
    saved = load_run("boer2010")
    assert saved.stages[StageName.loader].status is StageStatus.blocked
    assert saved.reocr[0].error == "sbatch failed: invalid gres"
