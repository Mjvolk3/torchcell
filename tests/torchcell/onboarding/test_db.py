# tests/torchcell/onboarding/test_db.py
# [[tests.torchcell.onboarding.test_db]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/onboarding/test_db.py
"""The run database is rebuilt from the state, ledger and trajectory files."""

import json
import sqlite3
from pathlib import Path
from typing import Any

import pytest

from torchcell.onboarding.db import message_parts, stream_events, sync
from torchcell.onboarding.run_ledger import append_event, new_event
from torchcell.onboarding.state import (
    Candidate,
    CandidateRun,
    StageName,
    StageOutcome,
    StageStatus,
    StatusTag,
    run_dir,
    save_run,
)

STREAM: list[dict[str, Any]] = [
    {"type": "system", "subtype": "init", "session_id": "s1"},
    {
        "type": "assistant",
        "session_id": "s1",
        "message": {
            "role": "assistant",
            "content": [
                {"type": "text", "text": "Counting rows."},
                {"type": "tool_use", "name": "Bash", "input": {"command": "wc -l f"}},
            ],
        },
    },
    {"type": "result", "subtype": "success", "session_id": "s1", "result": "done"},
]


@pytest.fixture(autouse=True)
def data_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DATA_ROOT", str(tmp_path))


def test_message_parts_pull_out_role_tools_and_text() -> None:
    assert message_parts(STREAM[1]) == (
        "assistant",
        "Bash",
        'Counting rows.\n{"command": "wc -l f"}',
    )
    assert message_parts(STREAM[2]) == ("", "", "done")
    assert message_parts(STREAM[0]) == ("", "", "")


def test_sync_loads_every_file_and_can_be_repeated(tmp_path: Path) -> None:
    run = CandidateRun(
        candidate=Candidate(slug="guo2018", row_name="Guo 2018 (tiling)", doi="d"),
        worktree="/w",
        citation_key="guoKey2018",
    )
    transcript = run_dir("guo2018") / "gate-1.jsonl"
    transcript.parent.mkdir(parents=True)
    transcript.write_text("\n".join(json.dumps(e) for e in STREAM) + "\n")
    transcript.with_suffix(".prompt.md").write_text("the gate prompt")
    run.stages[StageName.mirror].status = StageStatus.passed
    gate = run.stages[StageName.gate]
    gate.status = StageStatus.blocked
    gate.session_id = "s1"
    gate.cost_usd = 1.5
    gate.transcripts = [str(transcript)]
    gate.outcome = StageOutcome(
        status="blocked",
        summary="no SI",
        blockers=["behind a login"],
        blocker_tags=[StatusTag.needs_manual_download],
        records_released=3549,
    )
    save_run(run)
    paper = tmp_path / "torchcell-library" / "guoKey2018"
    paper.mkdir(parents=True)
    (paper / "paper_ocr_provenance.json").write_text(
        json.dumps(
            {"tool": "mineru", "version": "4.2.3", "params": {"tier": "standard"}}
        )
    )
    append_event(
        new_event("r1", "guo2018", "gate", "session").model_copy(
            update={"model": "claude-sonnet-5-5", "account": "MJVOLK", "cost_usd": 1.5}
        )
    )
    out = tmp_path / "runs.sqlite"
    expected = {
        "candidates": 1,
        "stages": 11,
        "events": 1,
        "trajectory": 3,
        "prompts": 1,
        "papers": 1,
    }
    assert sync(out) == expected
    assert sync(out) == expected
    db = sqlite3.connect(out)
    assert db.execute(
        "SELECT next_stage, records_released, cost_usd FROM candidates"
    ).fetchall() == [("gate", 3549, 1.5)]
    assert db.execute(
        "SELECT blocker_tags, blockers FROM stages WHERE stage = 'gate'"
    ).fetchall() == [('["needs-manual-download"]', '["behind a login"]')]
    assert db.execute(
        "SELECT seq, type, tool, session_id FROM trajectory ORDER BY seq"
    ).fetchall() == [
        (0, "system", "", "s1"),
        (1, "assistant", "Bash", "s1"),
        (2, "result", "", "s1"),
    ]
    assert db.execute("SELECT model, account, cost_usd FROM events").fetchall() == [
        ("claude-sonnet-5-5", "MJVOLK", 1.5)
    ]
    assert db.execute("SELECT * FROM papers").fetchall() == [
        ("guoKey2018", "mineru", "4.2.3", '{"tier": "standard"}')
    ]
    assert db.execute("SELECT prompt FROM prompts").fetchall() == [("the gate prompt",)]


def test_an_old_single_document_transcript_still_loads(tmp_path: Path) -> None:
    old = tmp_path / "gate-1.json"
    old.write_text(json.dumps(STREAM[2], indent=2))
    assert [e for e, _ in stream_events(old)] == [STREAM[2]]
    stream = tmp_path / "gate-2.jsonl"
    stream.write_text(json.dumps({"type": "x", "text": "a\u2028b"}, ensure_ascii=False))
    assert [e["text"] for e, _ in stream_events(stream)] == ["a\u2028b"]
