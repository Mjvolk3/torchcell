# tests/torchcell/onboarding/test_orchestrator.py
# [[tests.torchcell.onboarding.test_orchestrator]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/onboarding/test_orchestrator.py
"""The stage loop, driven by a fake runner and fake checks."""

from pathlib import Path
from typing import Any

import pytest

from torchcell.onboarding import orchestrator
from torchcell.onboarding.claude import ClaudeResult
from torchcell.onboarding.stages import CheckResult, Stage
from torchcell.onboarding.state import (
    Candidate,
    CandidateRun,
    StageName,
    StageStatus,
    load_run,
)


def make_run() -> CandidateRun:
    candidate = Candidate(slug="albert2018", row_name="Albert 2018 (eQTL)", doi="d")
    return CandidateRun(candidate=candidate, worktree="/wt", citation_key="k")


def result(structured: dict[str, Any] | None, session: str = "s1") -> ClaudeResult:
    return ClaudeResult(
        returncode=0,
        subtype="success" if structured else "error_max_turns",
        is_error=structured is None,
        session_id=session,
        num_turns=3,
        cost_usd=1.0,
        result_text="",
        structured=structured,
    )


class FakeRunner:
    """Stands in for ``run_claude``: returns queued results and records its calls."""

    def __init__(self, results: list[ClaudeResult]) -> None:
        """Queue the results to return, in call order."""
        self.results = results
        self.calls: list[dict[str, Any]] = []

    def __call__(self, prompt: str, **kwargs: Any) -> ClaudeResult:
        """Record the call and return the next queued result."""
        self.calls.append({"prompt": prompt, **kwargs})
        return self.results[len(self.calls) - 1]


def stages(checks: dict[StageName, list[bool]]) -> tuple[Stage, ...]:
    def make(name: StageName) -> Stage:
        answers = iter(checks[name])
        return Stage(
            name=name,
            kind="code" if name is StageName.mirror else "model",
            max_turns=5,
            check=lambda run: CheckResult(ok=next(answers), message=f"{name} check"),
        )

    return tuple(make(n) for n in checks)


@pytest.fixture(autouse=True)
def data_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DATA_ROOT", str(tmp_path))


DONE = {"status": "done", "summary": "ok", "dataset_classes": ["C"]}


def test_a_failed_check_is_sent_back_into_the_same_session(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        orchestrator,
        "STAGES",
        stages({StageName.mirror: [True], StageName.gate: [False, True]}),
    )
    runner = FakeRunner([result(DONE), result(DONE)])
    run = orchestrator.advance(make_run(), credential="api_key", runner=runner)
    gate = run.stages[StageName.gate]
    assert run.stages[StageName.mirror].status is StageStatus.passed
    assert gate.status is StageStatus.passed
    assert gate.attempts == 2 and gate.turns == 6 and gate.cost_usd == 2.0
    assert runner.calls[0]["resume"] is None
    assert runner.calls[1]["resume"] == "s1"
    assert "gate check" in runner.calls[1]["prompt"]
    assert load_run("albert2018").stages[StageName.gate].status is StageStatus.passed


def test_a_blocked_outcome_stops_the_candidate_without_running_the_check(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        orchestrator,
        "STAGES",
        stages({StageName.mirror: [True], StageName.gate: [], StageName.raw: [True]}),
    )
    blocked = {"status": "blocked", "summary": "s", "blockers": ["paywalled SI"]}
    runner = FakeRunner([result(blocked)])
    run = orchestrator.advance(make_run(), credential="api_key", runner=runner)
    assert run.stages[StageName.gate].status is StageStatus.blocked
    assert run.stages[StageName.raw].status is StageStatus.pending
    assert len(runner.calls) == 1


def test_a_failing_code_stage_blocks_before_any_session(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        orchestrator,
        "STAGES",
        stages({StageName.mirror: [False], StageName.gate: [True]}),
    )
    runner = FakeRunner([])
    run = orchestrator.advance(make_run(), credential="api_key", runner=runner)
    assert run.stages[StageName.mirror].status is StageStatus.blocked
    assert run.stages[StageName.mirror].check_message == "mirror check"
    assert runner.calls == []


def test_attempts_are_capped_and_a_session_without_output_counts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        orchestrator,
        "STAGES",
        stages({StageName.mirror: [True], StageName.gate: [False, False]}),
    )
    runner = FakeRunner([result(None), result(DONE), result(DONE)])
    run = orchestrator.advance(make_run(), credential="api_key", runner=runner)
    gate = run.stages[StageName.gate]
    assert gate.status is StageStatus.failed
    assert gate.attempts == orchestrator.MAX_ATTEMPTS == 3
    assert len(runner.calls) == 3


def test_until_stops_after_the_named_stage_and_a_rerun_skips_passed_stages(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        orchestrator,
        "STAGES",
        stages(
            {StageName.mirror: [True], StageName.gate: [True], StageName.raw: [True]}
        ),
    )
    runner = FakeRunner([result(DONE), result(DONE, session="s2")])
    run = orchestrator.advance(
        make_run(), credential="api_key", until=StageName.gate, runner=runner
    )
    assert run.next_stage() is StageName.raw and len(runner.calls) == 1
    run = orchestrator.advance(run, credential="api_key", runner=runner)
    assert run.stages[StageName.raw].status is StageStatus.passed
    assert run.stages[StageName.raw].session_id == "s2"
    assert len(runner.calls) == 2
