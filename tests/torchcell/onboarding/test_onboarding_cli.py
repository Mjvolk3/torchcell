# tests/torchcell/onboarding/test_onboarding_cli.py
# [[tests.torchcell.onboarding.test_onboarding_cli]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/onboarding/test_onboarding_cli.py
"""The command line's own helpers: batch files, status lines, reopening a stage."""

import json
from pathlib import Path

import pytest

from torchcell.onboarding.__main__ import read_batch, reopen, status_line
from torchcell.onboarding.state import (
    Candidate,
    CandidateRun,
    StageName,
    StageStatus,
    load_run,
    now,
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
