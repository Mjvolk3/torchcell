# tests/torchcell/onboarding/test_run_ledger.py
# [[tests.torchcell.onboarding.test_run_ledger]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/onboarding/test_run_ledger.py
"""The event ledger: append and read back, prompt hashing, the report's numbers."""

from pathlib import Path

import pytest

from torchcell.onboarding.run_ledger import (
    append_event,
    cost_rows,
    cost_summary,
    new_event,
    read_events,
    report,
    sha256_text,
    write_costs,
)


def test_sha256_text_is_the_hex_digest_of_the_utf8_bytes() -> None:
    assert sha256_text("abc") == (
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    )


def test_events_append_and_read_back_in_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DATA_ROOT", str(tmp_path))
    assert read_events() == []
    first = new_event("r1", "albert2018", "gate", "session").model_copy(
        update={"cost_usd": 1.5, "pipeline_commit": "abc", "prompt_sha256": "p"}
    )
    second = new_event("r1", "albert2018", "gate", "check").model_copy(
        update={"status": "failed", "message": "line one\nno verdict"}
    )
    append_event(first)
    append_event(second)
    assert read_events() == [first, second]
    assert (tmp_path / "torchcell-onboarding" / "events.jsonl").read_text().count(
        "\n"
    ) == 2


def test_report_totals_sessions_and_computes_the_cache_read_share() -> None:
    def session(stage: str, cost: float, read: int, write: int) -> object:
        return new_event("r", "s", stage, "session").model_copy(
            update={
                "turns": 10,
                "cost_usd": cost,
                "cache_read_tokens": read,
                "cache_write_tokens": write,
                "input_tokens": 0,
            }
        )

    events = [
        session("gate", 1.0, 300, 100),
        session("gate", 2.0, 300, 100),
        new_event("r", "s", "gate", "rate_limited"),
        new_event("r", "s", "gate", "check").model_copy(
            update={"status": "failed", "message": "x\nno verdict"}
        ),
        new_event("r", "s", "gate", "stage_end").model_copy(
            update={"status": "passed"}
        ),
    ]
    lines = report(events).splitlines()  # type: ignore[arg-type]
    assert lines[1].split() == ["gate", "2", "20", "3.00", "0.75", "1"]
    assert "gate passed: 1" in lines
    assert "1x gate: no verdict" in lines


def test_cost_rows_and_summary_split_finished_from_stopped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from torchcell.onboarding.state import (
        Candidate,
        CandidateRun,
        StageName,
        StageStatus,
    )

    monkeypatch.setenv("DATA_ROOT", str(tmp_path))

    def run(slug: str, loader_cost: float, finished: bool) -> CandidateRun:
        r = CandidateRun(
            candidate=Candidate(slug=slug, row_name=slug, doi="d"), worktree="/w"
        )
        r.stages[StageName.gate].cost_usd = 0.5
        r.stages[StageName.gate].status = StageStatus.passed
        r.stages[StageName.host].status = StageStatus.passed
        r.stages[StageName.mirror].status = StageStatus.passed
        if finished:
            r.stages[StageName.loader].cost_usd = loader_cost
            for record in r.stages.values():
                record.status = StageStatus.passed
        else:
            r.stages[StageName.raw].status = StageStatus.blocked
        return r

    events = [
        new_event("r", "a", "loader", "session").model_copy(
            update={"model": "m1", "api_calls": 7, "pipeline_commit": "abcdef0123"}
        ),
        new_event("r", "b", "loader", "session").model_copy(update={"model": "m2"}),
    ]
    rows = cost_rows(
        [run("a", 9.5, True), run("b", 19.5, True), run("c", 0, False)], events
    )
    assert [r["outcome"] for r in rows] == ["finished", "finished", "raw:blocked"]
    assert rows[0]["total_usd"] == "10.00" and rows[0]["loader_usd"] == "9.50"
    assert rows[0]["api_calls"] == "7" and rows[0]["pipeline_commits"] == "abcdef01"
    assert cost_summary(rows).splitlines() == [
        "finished: n=2 mean=$15.00 median=$15.00 min=$10.00 max=$20.00 total=$30.00",
        "stopped: n=1 mean=$0.50 median=$0.50 min=$0.50 max=$0.50 total=$0.50",
        "  finished, loader on m1: n=1 mean=$10.00",
        "  finished, loader on m2: n=1 mean=$20.00",
    ]
    path = write_costs(rows)
    assert path == tmp_path / "torchcell-onboarding" / "costs.csv"
    assert (
        path.read_text().splitlines()[0].startswith("slug,outcome,total_usd,sessions")
    )
