# tests/torchcell/onboarding/test_orchestrator.py
# [[tests.torchcell.onboarding.test_orchestrator]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/onboarding/test_orchestrator.py
"""The stage loop, driven by a fake runner and fake checks."""

import os
import subprocess
import time
from pathlib import Path
from typing import Any

import pytest

from torchcell.literature.manifest import ProcessingRecord
from torchcell.literature.ocr_backfill import VersionedOcrEntry, VersionedOcrLedger
from torchcell.onboarding import orchestrator, stages, supplements
from torchcell.onboarding.accounts import AccountBudget, AccountPool
from torchcell.onboarding.claude import ClaudeResult
from torchcell.onboarding.config import PipelineConfig
from torchcell.onboarding.paper_ocr import GPU_WAIT_PREFIX
from torchcell.onboarding.reocr import request_reocr
from torchcell.onboarding.run_ledger import read_events
from torchcell.onboarding.schema_digest import OpenRecord, OpenSymbol
from torchcell.onboarding.stages import CheckResult, Stage
from torchcell.onboarding.state import (
    Candidate,
    CandidateRun,
    ReocrRecord,
    ReocrRequest,
    StageName,
    StageOutcome,
    StageStatus,
    StatusTag,
    load_run,
    save_run,
)

DONE = {"status": "done", "summary": "ok", "dataset_classes": ["C"]}


def make_run() -> CandidateRun:
    candidate = Candidate(slug="albert2018", row_name="Albert 2018 (eQTL)", doi="d")
    return CandidateRun(
        candidate=candidate, worktree=os.environ["DATA_ROOT"], citation_key="k"
    )


def result(
    structured: dict[str, Any] | None, session: str = "s1", **kw: Any
) -> ClaudeResult:
    return ClaudeResult(
        returncode=0,
        subtype="success" if structured else "error_max_turns",
        is_error=structured is None,
        session_id=session,
        num_turns=3,
        cost_usd=1.0,
        result_text=kw.pop("result_text", ""),
        structured=structured,
        cache_read_tokens=90,
        cache_write_tokens=10,
        **kw,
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


def fake_stages(checks: dict[StageName, list[bool]]) -> tuple[Stage, ...]:
    def make(name: StageName) -> Stage:
        answers = iter(checks[name])
        return Stage(
            name=name,
            kind="code" if name is StageName.mirror else "model",
            max_turns=5,
            check=lambda run: CheckResult(ok=next(answers), message=f"{name} check"),
        )

    return tuple(make(n) for n in checks)


def context(
    runner: FakeRunner,
    sleeps: list[float] | None = None,
    reocr: orchestrator.ReocrStep = request_reocr,
) -> orchestrator.Context:
    config = PipelineConfig.model_validate({"limits": {"launch_interval_s": 0}})
    return orchestrator.Context(
        config,
        runner=runner,
        sleep=(sleeps if sleeps is not None else []).append,
        pipeline=("abc123def", True),
        ensure_mirrored=lambda candidate, ocr: "already mirrored",
        supplements=lambda run, ocr: "",
        free_gb=lambda: 100.0,
        root_free_gb=lambda: 100.0,
        worktree_free_gb=lambda: 100.0,
        schema_records=lambda: [],
        evidence=lambda run: "evidence sweep: 0 leads",
        reocr=reocr,
    )


@pytest.fixture(autouse=True)
def data_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DATA_ROOT", str(tmp_path))


def test_a_failed_check_is_sent_back_into_the_same_session(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        stages,
        "STAGES",
        fake_stages({StageName.mirror: [True], StageName.gate: [False, True]}),
    )
    runner = FakeRunner([result(DONE), result(DONE)])
    run = orchestrator.advance(make_run(), context(runner))
    gate = run.stages[StageName.gate]
    assert run.stages[StageName.mirror].status is StageStatus.passed
    assert gate.status is StageStatus.passed
    assert gate.attempts == 2 and gate.turns == 6 and gate.cost_usd == 2.0
    assert runner.calls[0]["resume"] is None
    assert runner.calls[1]["resume"] == "s1"
    assert "gate check" in runner.calls[1]["prompt"]
    assert runner.calls[0]["model"] == "claude-sonnet-5-5"
    assert runner.calls[0]["system_prompt"] == stages.system_prompt()
    assert runner.calls[0]["lean"] is False
    assert load_run("albert2018").stages[StageName.gate].status is StageStatus.passed


def test_a_lean_stage_runs_bare_with_the_project_brief(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        stages,
        "STAGES",
        fake_stages({StageName.mirror: [True], StageName.loader: [True]}),
    )
    runner = FakeRunner([result(DONE)])
    orchestrator.advance(make_run(), context(runner))
    assert runner.calls[0]["lean"] is True
    assert runner.calls[0]["system_prompt"] == stages.system_prompt(lean=True)
    assert runner.calls[0]["model"] == "claude-fable-5-2"


def test_every_step_reaches_the_ledger_with_the_pipeline_commit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        stages,
        "STAGES",
        fake_stages({StageName.mirror: [True], StageName.gate: [True]}),
    )
    orchestrator.advance(make_run(), context(FakeRunner([result(DONE)])))
    events = read_events()
    assert [(e.stage, e.kind, e.status) for e in events] == [
        ("mirror", "check", "prepare"),
        ("mirror", "check", "passed"),
        ("mirror", "stage_end", "passed"),
        ("gate", "check", "prepare"),
        ("gate", "session", "success"),
        ("gate", "check", "passed"),
        ("gate", "stage_end", "passed"),
    ]
    assert events[3].message == "evidence sweep: 0 leads"
    assert {e.pipeline_commit for e in events} == {"abc123def"}
    assert all(e.pipeline_dirty for e in events)
    assert len({e.run_id for e in events}) == 1
    session = events[4]
    assert (session.cache_read_tokens, session.cache_write_tokens) == (90, 10)
    assert len(session.prompt_sha256) == 64 and session.model == "claude-sonnet-5-5"
    assert session.transcript.endswith("albert2018/gate-1.jsonl")


def test_a_blocked_outcome_stops_the_candidate_without_running_the_check(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        stages,
        "STAGES",
        fake_stages(
            {StageName.mirror: [True], StageName.gate: [], StageName.raw: [True]}
        ),
    )
    blocked = {"status": "blocked", "summary": "s", "blockers": ["paywalled SI"]}
    runner = FakeRunner([result(blocked)])
    run = orchestrator.advance(make_run(), context(runner))
    assert run.stages[StageName.gate].status is StageStatus.blocked
    assert run.stages[StageName.gate].check_message == "paywalled SI"
    assert run.stages[StageName.raw].status is StageStatus.pending
    assert len(runner.calls) == 1
    assert orchestrator.resumable(run) is False


def test_a_failing_code_stage_blocks_before_any_session_and_stays_resumable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        stages,
        "STAGES",
        fake_stages({StageName.mirror: [False], StageName.gate: [True]}),
    )
    runner = FakeRunner([])
    run = orchestrator.advance(make_run(), context(runner))
    assert run.stages[StageName.mirror].status is StageStatus.blocked
    assert (
        run.stages[StageName.mirror].check_message == "mirror check (already mirrored)"
    )
    assert runner.calls == []
    assert orchestrator.resumable(run) is True


def test_attempts_are_capped_and_a_session_without_output_counts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        stages,
        "STAGES",
        fake_stages({StageName.mirror: [True], StageName.gate: [False, False]}),
    )
    runner = FakeRunner([result(None), result(DONE), result(DONE)])
    run = orchestrator.advance(make_run(), context(runner))
    gate = run.stages[StageName.gate]
    assert gate.status is StageStatus.failed
    assert gate.attempts == 3 and len(runner.calls) == 3
    assert orchestrator.resumable(run) is False


def test_a_rate_limited_session_waits_with_backoff_and_is_not_an_attempt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        stages,
        "STAGES",
        fake_stages({StageName.mirror: [True], StageName.gate: [True]}),
    )
    limited = result(None, api_error_status=429)
    runner = FakeRunner([limited, limited, result(DONE)])
    sleeps: list[float] = []
    run = orchestrator.advance(make_run(), context(runner, sleeps))
    gate = run.stages[StageName.gate]
    assert gate.status is StageStatus.passed
    assert gate.attempts == 1 and gate.rate_limit_waits == 2
    assert sleeps == [120.0, 240.0]
    assert runner.calls[1]["resume"] == "s1"
    assert [e.kind for e in read_events() if e.stage == "gate"].count(
        "rate_limited"
    ) == 2


def test_until_stops_after_the_named_stage_and_a_rerun_skips_passed_stages(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        stages,
        "STAGES",
        fake_stages(
            {StageName.mirror: [True], StageName.gate: [True], StageName.raw: [True]}
        ),
    )
    runner = FakeRunner([result(DONE), result(DONE, session="s2")])
    ctx = context(runner)
    start = make_run()
    start.stages[StageName.host].status = StageStatus.passed
    run = orchestrator.advance(start, ctx, until=StageName.gate)
    assert run.next_stage() is StageName.raw and len(runner.calls) == 1
    assert orchestrator.resumable(run) is True
    run = orchestrator.advance(run, ctx)
    assert run.stages[StageName.raw].status is StageStatus.passed
    assert run.stages[StageName.raw].session_id == "s2"
    assert len(runner.calls) == 2


def test_launch_gate_sleeps_only_for_the_remaining_interval() -> None:
    sleeps: list[float] = []
    gate = orchestrator.LaunchGate(1000.0, sleeps.append)
    gate.wait()
    gate.wait()
    assert len(sleeps) == 1 and 999.0 < sleeps[0] <= 1000.0


def test_run_batch_starts_a_candidate_once_it_becomes_resumable_and_then_returns(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mirrored = {"now": False}
    monkeypatch.setattr(
        stages,
        "STAGES",
        (
            Stage(
                name=StageName.mirror,
                kind="code",
                max_turns=0,
                check=lambda run: CheckResult(ok=mirrored["now"], message="m"),
            ),
            Stage(
                name=StageName.gate,
                kind="model",
                max_turns=5,
                check=lambda run: CheckResult(ok=True, message="g"),
            ),
        ),
    )
    from torchcell.onboarding.state import save_run

    start = make_run()
    for name in StageName:
        if name not in (StageName.mirror, StageName.gate):
            start.stages[name].status = StageStatus.passed
    save_run(start)
    runner = FakeRunner([result(DONE)])
    ticks = iter(range(0, 100000, 700))
    polls: list[float] = []

    def sleep(seconds: float) -> None:
        polls.append(seconds)
        if len(polls) == 3:
            mirrored["now"] = True
        time.sleep(0.05)

    config = PipelineConfig.model_validate({"limits": {"launch_interval_s": 0}})
    ctx = orchestrator.Context(
        config,
        runner=runner,
        sleep=sleep,
        pipeline=("abc", False),
        ensure_mirrored=lambda candidate, ocr: "waiting",
        supplements=lambda run, ocr: "",
        free_gb=lambda: 100.0,
        root_free_gb=lambda: 100.0,
        worktree_free_gb=lambda: 100.0,
        schema_records=lambda: [],
        evidence=lambda run: "evidence sweep: 0 leads",
    )
    reported: list[str] = []
    orchestrator.run_batch(
        ["albert2018"],
        ctx,
        hours=100.0,
        report=lambda run: reported.append(str(run.stages[StageName.gate].status)),
        clock=lambda: float(next(ticks)),
    )
    final = load_run("albert2018")
    assert final.stages[StageName.gate].status is StageStatus.passed
    assert final.stages[StageName.mirror].attempts == 0 and len(runner.calls) == 1
    assert reported[-1] == "passed" and reported.count("pending") >= 2


def test_a_candidate_locked_by_another_holder_is_skipped() -> None:
    import fcntl

    from torchcell.onboarding.state import run_dir, save_run

    save_run(make_run())
    with (run_dir("albert2018") / "run.lock").open("w") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        assert (
            orchestrator.advance_locked("albert2018", context(FakeRunner([]))) is None
        )


def test_a_check_first_stage_that_already_holds_spends_no_session(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def ci(answers: list[bool]) -> tuple[Stage, ...]:
        it = iter(answers)
        return (
            Stage(
                name=StageName.ci,
                kind="model",
                max_turns=5,
                check=lambda run: CheckResult(
                    ok=next(it), message="pytest-coverage (FAILURE)"
                ),
                check_first=True,
            ),
        )

    monkeypatch.setattr(stages, "STAGES", ci([True]))
    runner = FakeRunner([])
    run = orchestrator.advance(make_run(), context(runner))
    assert run.stages[StageName.ci].status is StageStatus.passed and runner.calls == []

    monkeypatch.setattr(stages, "STAGES", ci([False, True]))
    runner = FakeRunner([result(DONE)])
    run = orchestrator.advance(make_run(), context(runner))
    assert run.stages[StageName.ci].status is StageStatus.passed
    assert len(runner.calls) == 1
    assert runner.calls[0]["prompt"].endswith("pytest-coverage (FAILURE)")
    assert runner.calls[0]["lean"] is True


def rotation(runner: FakeRunner, used: dict[str, float]) -> orchestrator.Context:
    """A context rotating over accounts A (cap 0.95) and B (cap 0.5)."""
    sleeps: list[float] = []
    budgets = [AccountBudget(name="A"), AccountBudget(name="B", max_utilization=0.5)]
    config = PipelineConfig.model_validate(
        {
            "credential": "subscription",
            "accounts": [b.model_dump() for b in budgets],
            "limits": {"launch_interval_s": 0},
        }
    )
    window = {"resetsAt": 4e9, "status": "allowed"}
    return orchestrator.Context(
        config,
        runner=runner,
        sleep=sleeps.append,
        pipeline=("abc123def", True),
        ensure_mirrored=lambda candidate, ocr: "already mirrored",
        supplements=lambda run, ocr: "",
        free_gb=lambda: 100.0,
        root_free_gb=lambda: 100.0,
        worktree_free_gb=lambda: 100.0,
        schema_records=lambda: [],
        evidence=lambda run: "evidence sweep: 0 leads",
        accounts=AccountPool(
            budgets,
            lambda name: {
                "unifiedWindows": {"seven_day": {"utilization": used[name], **window}}
            },
        ),
    )


def test_sessions_move_to_the_next_account_when_one_reaches_its_cap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        stages,
        "STAGES",
        fake_stages(
            {StageName.mirror: [True], StageName.gate: [True], StageName.raw: [True]}
        ),
    )
    full = {
        "unifiedWindows": {
            "seven_day": {"utilization": 0.96, "resetsAt": 4e9, "status": "allowed"}
        }
    }
    runner = FakeRunner([result(DONE, rate_limit_info=full), result(DONE)])
    run = orchestrator.advance(make_run(), rotation(runner, {"A": 0.9, "B": 0.1}))
    assert [c["account"] for c in runner.calls] == ["A", "B"]
    assert [c["lean"] for c in runner.calls] == [False, False]
    assert run.stages[StageName.raw].status is StageStatus.passed


def test_no_session_starts_when_every_account_is_at_its_cap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        stages, "STAGES", fake_stages({StageName.mirror: [True], StageName.gate: []})
    )
    runner = FakeRunner([])
    run = orchestrator.advance(make_run(), rotation(runner, {"A": 0.95, "B": 0.5}))
    gate = run.stages[StageName.gate]
    assert runner.calls == []
    assert gate.status is StageStatus.pending and gate.attempts == 0
    assert gate.check_message == "every subscription account is at its usage cap"


def test_no_session_starts_when_the_data_disk_is_nearly_full(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        stages, "STAGES", fake_stages({StageName.mirror: [True], StageName.gate: []})
    )
    runner = FakeRunner([])
    ctx = context(runner)
    ctx.free_gb = lambda: 9.4
    run = orchestrator.advance(make_run(), ctx)
    gate = run.stages[StageName.gate]
    assert runner.calls == [] and gate.status is StageStatus.pending
    assert gate.check_message == (
        "only 9 GB free under $DATA_ROOT, below the 15 GB floor"
    )


def test_no_session_starts_when_the_root_disk_is_nearly_full(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        stages, "STAGES", fake_stages({StageName.mirror: [True], StageName.gate: []})
    )
    runner = FakeRunner([])
    ctx = context(runner)
    ctx.root_free_gb = lambda: 0.02
    run = orchestrator.advance(make_run(), ctx)
    gate = run.stages[StageName.gate]
    assert runner.calls == [] and gate.status is StageStatus.pending
    assert gate.check_message == (
        "only 0.0 GB free on the root disk, below the 5 GB floor; slurm cannot "
        "write a job script to a full root"
    )
    assert orchestrator.resumable(run) is True


def test_no_session_starts_when_the_worktree_disk_is_nearly_full(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        stages, "STAGES", fake_stages({StageName.mirror: [True], StageName.gate: []})
    )
    runner = FakeRunner([])
    ctx = context(runner)
    ctx.worktree_free_gb = lambda: 9.46
    run = orchestrator.advance(make_run(), ctx)
    gate = run.stages[StageName.gate]
    assert runner.calls == [] and gate.status is StageStatus.pending
    assert gate.check_message == (
        "only 9.5 GB free on the filesystem holding the candidate worktrees, below "
        "the 10 GB floor (min_worktree_free_gb)"
    )
    assert orchestrator.resumable(run) is True
    assert [e.message for e in read_events() if e.kind == "no_account"] == [
        gate.check_message
    ]


def test_no_worktree_is_created_below_the_worktree_floor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    created: list[Path] = []

    def create(candidate: Candidate, repo: Path) -> Path:
        created.append(repo)
        return repo / candidate.branch

    monkeypatch.setattr(orchestrator, "create_worktree", create)
    repo = tmp_path / "torchcell"
    asked: list[Path] = []

    def free(path: Path) -> float:
        asked.append(path)
        return 4.0

    candidate = make_run().candidate
    with pytest.raises(
        orchestrator.WorktreeSpaceError,
        match=r"only 4\.0 GB free on the filesystem holding the candidate worktrees, "
        r"below the 10 GB floor",
    ):
        orchestrator.init_run(candidate, repo, min_free_gb=10.0, free_gb=free)
    assert asked == [tmp_path / "torchcell.worktrees"] and created == []
    assert not (tmp_path / "torchcell-onboarding").exists()
    run = orchestrator.init_run(
        candidate, repo, min_free_gb=10.0, free_gb=lambda path: 50.0
    )
    assert created == [repo] and run.worktree == str(repo / candidate.branch)
    assert load_run("albert2018").worktree == run.worktree


def test_a_session_holds_its_account_in_flight_until_it_ends(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        stages,
        "STAGES",
        fake_stages({StageName.mirror: [True], StageName.gate: [True]}),
    )
    during: list[dict[str, int]] = []

    class Watching(FakeRunner):
        def __call__(self, prompt: str, **kwargs: Any) -> ClaudeResult:
            assert ctx.accounts is not None
            during.append(dict(ctx.accounts.in_flight))
            return super().__call__(prompt, **kwargs)

    ctx = rotation(Watching([result(DONE)]), {"A": 0.1, "B": 0.1})
    orchestrator.advance(make_run(), ctx)
    assert ctx.accounts is not None
    assert during == [{"A": 1, "B": 0}]
    assert ctx.accounts.in_flight == {"A": 0, "B": 0}

    class Crashing(FakeRunner):
        def __call__(self, prompt: str, **kwargs: Any) -> ClaudeResult:
            raise OSError("claude binary vanished")

    monkeypatch.setattr(
        stages, "STAGES", fake_stages({StageName.mirror: [True], StageName.gate: []})
    )
    ctx = rotation(Crashing([]), {"A": 0.1, "B": 0.1})
    with pytest.raises(OSError, match="claude binary vanished"):
        orchestrator.advance(make_run(), ctx)
    assert ctx.accounts is not None and ctx.accounts.in_flight == {"A": 0, "B": 0}


def test_a_check_that_raises_fails_the_stage_and_not_the_batch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def explode(run: CandidateRun) -> CheckResult:
        raise ValueError("rule written as report, registry says gate")

    monkeypatch.setattr(
        stages,
        "STAGES",
        (
            fake_stages({StageName.mirror: [True]})[0],
            Stage(name=StageName.gate, kind="model", max_turns=5, check=explode),
        ),
    )
    runner = FakeRunner([result(DONE), result(DONE), result(DONE)])
    run = orchestrator.advance(make_run(), context(runner))
    gate = run.stages[StageName.gate]
    assert gate.status is StageStatus.failed and gate.attempts == 3
    assert gate.check_message == (
        "the check raised ValueError: rule written as report, registry says gate"
    )


def waiting_check(waiting: bool) -> Stage:
    return Stage(
        name=StageName.mirror,
        kind="code",
        max_turns=0,
        check=lambda run: CheckResult(
            ok=False, waiting=waiting, message="OCR running in slurm job 7"
        ),
    )


def test_a_code_check_that_waits_leaves_the_stage_pending_not_blocked(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(stages, "STAGES", (waiting_check(True),))
    ctx = context(FakeRunner([]))
    ctx.supplements = lambda run, ocr: "OCR submitted as slurm job 7"
    run = orchestrator.advance(make_run(), ctx)
    mirror = run.stages[StageName.mirror]
    assert mirror.status is StageStatus.pending
    assert mirror.check_message == (
        "OCR running in slurm job 7 (already mirrored; OCR submitted as slurm job 7)"
    )
    assert orchestrator.resumable(run) is True
    monkeypatch.setattr(stages, "STAGES", (waiting_check(False),))
    assert orchestrator.advance(run, ctx).stages[StageName.mirror].status is (
        StageStatus.blocked
    )


def test_a_paper_waiting_for_a_gpu_leaves_the_mirror_pending_not_blocked(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Only a capture that ran and failed blocks the mirror; a busy GPU waits."""
    monkeypatch.setattr(stages, "STAGES", (waiting_check(False),))
    ctx = context(FakeRunner([]))
    ctx.ensure_mirrored = lambda candidate, ocr: (
        f"{GPU_WAIT_PREFIX}none granted within 120 min; tried again next cycle: busy"
    )
    run = orchestrator.advance(make_run(), ctx)
    mirror = run.stages[StageName.mirror]
    assert mirror.status is StageStatus.pending
    assert mirror.check_message == (
        f"OCR running in slurm job 7 ({GPU_WAIT_PREFIX}none granted within 120 min; "
        "tried again next cycle: busy)"
    )
    assert orchestrator.resumable(run) is True
    ctx.ensure_mirrored = lambda candidate, ocr: (
        "not mirrored; slurm capture exited 1: ValueError: no PDF"
    )
    assert orchestrator.advance(run, ctx).stages[StageName.mirror].status is (
        StageStatus.blocked
    )


def test_the_mirror_prepare_runs_the_paper_then_the_supplements(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(stages, "STAGES", fake_stages({StageName.mirror: [True]})[:1])
    order: list[str] = []

    def paper(candidate: Candidate, ocr: Any) -> str:
        order.append("paper")
        return "paper"

    def supplements(run: CandidateRun, ocr: Any) -> str:
        order.append(run.candidate.slug)
        return ""

    ctx = context(FakeRunner([]))
    ctx.ensure_mirrored = paper
    ctx.supplements = supplements
    run = orchestrator.advance(make_run(), ctx)
    assert order == ["paper", "albert2018"]
    assert run.stages[StageName.mirror].check_message == "mirror check (paper)"


def test_a_prepare_step_that_raises_is_reported_and_the_check_still_runs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(stages, "STAGES", fake_stages({StageName.mirror: [False]})[:1])

    def squeue_down(run: CandidateRun, ocr: Any) -> str:
        raise RuntimeError("squeue failed for job 7: slurmctld unreachable")

    ctx = context(FakeRunner([]))
    ctx.supplements = squeue_down
    run = orchestrator.advance(make_run(), ctx)
    mirror = run.stages[StageName.mirror]
    assert mirror.status is StageStatus.blocked
    assert mirror.check_message == (
        "mirror check (already mirrored; prepare step raised RuntimeError: "
        "squeue failed for job 7: slurmctld unreachable)"
    )


def test_recapture_supplements_forces_a_capture_and_saves_the_run() -> None:
    from torchcell.onboarding.state import save_run

    save_run(make_run())
    calls: list[dict[str, Any]] = []

    def capture(run: CandidateRun, ocr: Any, **kwargs: Any) -> str:
        calls.append(kwargs)
        run.citation_key = "recaptured"
        return "supplements present"

    ctx = context(FakeRunner([]))
    said = orchestrator.recapture_supplements("albert2018", ctx, capture=capture)
    assert said == "supplements present"
    assert calls[0]["force"] is True
    assert calls[0]["root"] == Path(os.environ["DATA_ROOT"]) / "torchcell-library"
    assert load_run("albert2018").citation_key == "recaptured"


def test_a_store_estimated_above_the_threshold_blocks_the_build_unstarted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    build = Stage(
        name=StageName.build,
        kind="model",
        max_turns=5,
        check=lambda run: CheckResult(ok=True, message="built"),
        precondition=stages.store_size_decision,
    )
    monkeypatch.setattr(
        stages, "STAGES", (fake_stages({StageName.mirror: [True]})[0], build)
    )
    run = make_run()
    for name in (
        StageName.gate,
        StageName.host,
        StageName.raw,
        StageName.loader,
        StageName.schema,
        StageName.register,
    ):
        run.stages[name].status = StageStatus.passed
    run.stages[StageName.loader].outcome = StageOutcome(
        status="done",
        summary="s",
        dataset_classes=["PtpaGlu", "Native"],
        store_size_gb={"PtpaGlu": 692.0, "Native": 1.6},
    )
    runner = FakeRunner([])
    run = orchestrator.advance(run, context(runner))
    record = run.stages[StageName.build]
    assert runner.calls == [] and record.status is StageStatus.blocked
    assert record.outcome is not None
    assert record.outcome.blocker_tags == [StatusTag.needs_owner_decision]
    assert record.check_message == (
        "PtpaGlu: estimated dev store 692 GB, above the 100 GB threshold "
        "(max_store_gb); whether, where and how to build it is an owner decision"
    )
    assert record.outcome.summary == (
        "store size estimates: PtpaGlu 692 GB, Native 1.6 GB"
    )
    assert orchestrator.resumable(run) is False


def test_an_audit_turns_a_done_session_into_a_blocked_stage_listing_every_blocker(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def audit(run: CandidateRun, config: PipelineConfig) -> CheckResult:
        return CheckResult(
            ok=False,
            message="verdict refused",
            blockers=["G2 fail: no host", "G3 unmeasured: nothing inventoried"],
            tags=[StatusTag.needs_owner_decision, StatusTag.needs_upstream_data],
        )

    gate = Stage(
        name=StageName.gate,
        kind="model",
        max_turns=5,
        check=lambda run: CheckResult(ok=True, message="validated"),
        audit=audit,
    )
    monkeypatch.setattr(
        stages, "STAGES", (fake_stages({StageName.mirror: [True]})[0], gate)
    )
    said = {**DONE, "blockers": ["the SI is behind a login"]}
    run = orchestrator.advance(make_run(), context(FakeRunner([result(said)])))
    record = run.stages[StageName.gate]
    assert record.status is StageStatus.blocked and record.outcome is not None
    assert record.outcome.blockers == [
        "G2 fail: no host",
        "G3 unmeasured: nothing inventoried",
        "the SI is behind a login",
    ]
    assert record.check_message == "; ".join(record.outcome.blockers)
    assert [(e.kind, e.status) for e in read_events() if e.stage == "gate"] == [
        ("check", "prepare"),
        ("session", "success"),
        ("check", "audit"),
        ("stage_end", "blocked"),
    ]


def test_an_audit_that_raises_adds_nothing_and_the_check_decides(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def audit(run: CandidateRun, config: PipelineConfig) -> CheckResult:
        raise ValueError("verdict is not JSON")

    gate = Stage(
        name=StageName.gate,
        kind="model",
        max_turns=5,
        check=lambda run: CheckResult(ok=True, message="validated"),
        audit=audit,
    )
    monkeypatch.setattr(
        stages, "STAGES", (fake_stages({StageName.mirror: [True]})[0], gate)
    )
    run = orchestrator.advance(make_run(), context(FakeRunner([result(DONE)])))
    assert run.stages[StageName.gate].status is StageStatus.passed
    audit_event = next(e for e in read_events() if e.status == "audit")
    assert audit_event.message == "the audit raised ValueError: verdict is not JSON"


def test_a_blocked_gate_without_a_current_verdict_is_sent_back_to_write_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Strope 2015 returned blocked with no verdict; a check_blocked stage runs its
    check on a blocked outcome and sends a failure back into the session. Once the
    check holds, the stage still ends blocked on the session's blockers.
    """
    answers = iter(
        [
            CheckResult(ok=False, message="no verdict at k.json; run the gate"),
            CheckResult(ok=True, message="validated"),
        ]
    )
    gate = Stage(
        name=StageName.gate,
        kind="model",
        max_turns=5,
        check=lambda run: next(answers),
        check_blocked=True,
    )
    monkeypatch.setattr(
        stages, "STAGES", (fake_stages({StageName.mirror: [True]})[0], gate)
    )
    blocked = {"status": "blocked", "summary": "s", "blockers": ["15 hosts unplaced"]}
    runner = FakeRunner([result(blocked), result(blocked)])
    run = orchestrator.advance(make_run(), context(runner))
    record = run.stages[StageName.gate]
    assert record.status is StageStatus.blocked and record.attempts == 2
    assert record.check_message == "15 hosts unplaced"
    assert "no verdict at k.json; run the gate" in runner.calls[1]["prompt"]
    assert runner.calls[1]["resume"] == "s1"
    assert [(e.kind, e.status) for e in read_events() if e.stage == "gate"] == [
        ("check", "prepare"),
        ("session", "success"),
        ("check", "failed"),
        ("session", "success"),
        ("check", "passed"),
        ("stage_end", "blocked"),
    ]


def test_the_loader_prompt_carries_the_digest_without_the_own_branch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        stages,
        "STAGES",
        fake_stages({StageName.mirror: [True], StageName.loader: [True]}),
    )
    records = [
        OpenRecord(
            pr=pr,
            branch=branch,
            slug="s",
            symbols=[
                OpenSymbol(
                    symbol="ReleasedKind",
                    status="modified",
                    kinds=["enum_member_added"],
                    reasons=[f"added member/const '{member}'"],
                )
            ],
        )
        for pr, branch, member in [
            (1309, "feat/scerevisiae-crook2016", "rnai_knockdown"),
            (1500, "feat/scerevisiae-albert2018", "own_member"),
        ]
    ]
    runner = FakeRunner([result(DONE)])
    ctx = context(runner)
    ctx.open_schema = records
    run = orchestrator.advance(make_run(), ctx)
    assert run.stages[StageName.loader].status is StageStatus.passed
    prompt = runner.calls[0]["prompt"]
    assert "   - ReleasedKind +rnai_knockdown (enum_member_added): #1309\n" in prompt
    assert "own_member" not in prompt


NODATA = {
    "status": "blocked",
    "summary": "nothing per record",
    "blocker_tags": ["no-per-record-data"],
}


def lead_audit_stage() -> Stage:
    """The real gate audit over a verdict-less run, with an always-passing check."""
    return Stage(
        name=StageName.gate,
        kind="model",
        max_turns=5,
        check=lambda run: CheckResult(ok=True, message="validated"),
        audit=stages.audit_gate_leads,
    )


def save_sweep(leads: list[tuple[str, str]]) -> None:
    """An evidence.json for albert2018 holding the given (id, name) leads."""
    from torchcell.onboarding.evidence import (
        AggregatorCheck,
        EvidenceSweep,
        Lead,
        RowCheck,
        evidence_path,
    )

    sweep = EvidenceSweep(
        slug="albert2018",
        row_name="Albert 2018 (eQTL)",
        doi="d",
        citation_key="k",
        swept_at="2026-12-07T00:00:00+00:00",
        mirror_fingerprint="0" * 64,
        files=[],
        accessions=[],
        urls=[],
        aggregator=AggregatorCheck(pmid=None, pmid_source="x", yp_pin="a" * 40),
        row_check=RowCheck(
            row_author="albert", row_year="2018", key_author="albert",
            key_year="2018", title=None, matches=True,
        ),
        leads=[Lead(id=i, kind="table", name=n, detail="d") for i, n in leads],
        budget_s=150.0,
        network_s=0.0,
        wall_s=0.0,
    )  # fmt: skip
    path = evidence_path("albert2018")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(sweep.model_dump_json())


def test_a_no_data_block_that_skips_a_lead_goes_back_to_the_session_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        stages,
        "STAGES",
        (fake_stages({StageName.mirror: [True]})[0], lead_audit_stage()),
    )
    save_sweep([("EV1", "si/si3.xlsx"), ("EV2", "GSE1")])
    first = {**NODATA, "blockers": ["EV2 is raw reads only"]}
    second = {**NODATA, "blockers": ["EV1 is a plasmid design table", "EV2 raw reads"]}
    runner = FakeRunner([result(first), result(second)])
    run = orchestrator.advance(make_run(), context(runner))
    record = run.stages[StageName.gate]
    assert record.status is StageStatus.blocked and record.outcome is not None
    assert record.outcome.blockers == second["blockers"]
    assert record.outcome.blocker_tags == [StatusTag.no_per_record_data]
    assert len(runner.calls) == 2 and runner.calls[1]["resume"] == "s1"
    asked = runner.calls[1]["prompt"]
    assert "- EV1 [table] `si/si3.xlsx`: d" in asked and "EV2 [" not in asked


def test_leads_still_open_after_one_answer_become_blockers_for_the_owner(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        stages,
        "STAGES",
        (fake_stages({StageName.mirror: [True]})[0], lead_audit_stage()),
    )
    save_sweep([("EV1", "si/si3.xlsx")])
    silent = {**NODATA, "blockers": ["no per-record values anywhere"]}
    runner = FakeRunner([result(silent), result(silent)])
    run = orchestrator.advance(make_run(), context(runner))
    record = run.stages[StageName.gate]
    assert len(runner.calls) == 2 and record.status is StageStatus.blocked
    assert record.outcome is not None
    assert record.outcome.blockers == [
        "evidence lead EV1 not ruled out by the gate session: table `si/si3.xlsx` (d)",
        "no per-record values anywhere",
    ]
    assert record.outcome.blocker_tags == [
        StatusTag.needs_owner_decision,
        StatusTag.no_per_record_data,
    ]


def test_without_a_sweep_a_no_data_block_stands(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        stages,
        "STAGES",
        (fake_stages({StageName.mirror: [True]})[0], lead_audit_stage()),
    )
    runner = FakeRunner([result({**NODATA, "blockers": ["nothing"]})])
    run = orchestrator.advance(make_run(), context(runner))
    assert len(runner.calls) == 1
    assert run.stages[StageName.gate].status is StageStatus.blocked


REOCR_REQUEST = ReocrRequest(file="paper.pdf", page=2, lost_value="leu2 delta 1")

REOCR_BLOCKED = {
    "status": "blocked",
    "summary": "the OCR lost the allele",
    "blockers": ["paper.md lost the delta of leu2 delta 1"],
    "blocker_tags": ["needs-reocr"],
    "reocr_requests": [REOCR_REQUEST.model_dump()],
}


def reocr_record(**fields: Any) -> ReocrRecord:
    base: dict[str, Any] = {
        "request": REOCR_REQUEST,
        "stage": StageName.gate,
        "method": "ocr",
        "dpi": 300,
        "tier": "standard",
        "variant": "mineru-4.2.3-standard-ocr-dpi300",
        "job": 8700,
        "log": "/log/reocr_8700.log",
        "submitted_at": "t",
    }
    return ReocrRecord.model_validate({**base, **fields})


def test_a_needs_reocr_block_submits_the_request_and_reopens_the_stage(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The pipeline, not the session, submits; the stage ends pending with a fresh
    session, and the blocked outcome stays until a new session replaces it.
    """
    monkeypatch.setattr(
        stages, "STAGES", fake_stages({StageName.mirror: [True], StageName.gate: []})
    )
    asked: list[tuple[StageName, StageOutcome]] = []

    def fake_reocr(
        run: CandidateRun, stage: StageName, outcome: StageOutcome, ocr: Any
    ) -> tuple[bool, str]:
        asked.append((stage, outcome))
        run.reocr.append(reocr_record())
        return True, "re-OCR of paper.pdf submitted as slurm job 8700"

    runner = FakeRunner([result(REOCR_BLOCKED)])
    run = orchestrator.advance(make_run(), context(runner, reocr=fake_reocr))

    gate = run.stages[StageName.gate]
    assert [(s, o.reocr_requests) for s, o in asked] == [
        (StageName.gate, [REOCR_REQUEST])
    ]
    assert (gate.status, gate.session_id, gate.attempts) == (
        StageStatus.pending,
        None,
        0,
    )
    assert gate.check_message == (
        "paper.md lost the delta of leu2 delta 1 "
        "(re-OCR: re-OCR of paper.pdf submitted as slurm job 8700)"
    )
    assert gate.outcome is not None and gate.outcome.status == "blocked"
    assert load_run("albert2018").reocr[0].job == 8700
    reocr_checks = [e.message for e in read_events() if e.status == "reocr"]
    assert reocr_checks == ["re-OCR of paper.pdf submitted as slurm job 8700"]


def test_a_reocr_request_that_raises_leaves_the_stage_blocked_with_why(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        stages, "STAGES", fake_stages({StageName.mirror: [True], StageName.gate: []})
    )

    def raising(*args: Any) -> tuple[bool, str]:
        raise RuntimeError("Unable to contact slurm controller")

    runner = FakeRunner([result(REOCR_BLOCKED)])
    run = orchestrator.advance(make_run(), context(runner, reocr=raising))
    gate = run.stages[StageName.gate]
    assert gate.status is StageStatus.blocked
    assert gate.check_message.endswith(
        "(re-OCR: re-OCR request raised RuntimeError: Unable to contact slurm "
        "controller)"
    )


def test_a_stage_waits_on_its_reocr_job_then_starts_fresh_with_the_new_text(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        stages,
        "STAGES",
        fake_stages({StageName.mirror: [True], StageName.gate: [True]}),
    )
    answers = iter([True, False])
    monkeypatch.setattr(
        supplements,
        "run_command",
        lambda cmd, env: subprocess.CompletedProcess(
            cmd, 0, "8700\n" if next(answers) else "", ""
        ),
    )
    run = make_run()
    run.reocr = [reocr_record()]
    runner = FakeRunner([result(DONE)])

    orchestrator.advance(run, context(runner))
    gate = run.stages[StageName.gate]
    assert gate.status is StageStatus.pending
    assert gate.check_message == (
        "re-OCR of paper.pdf running in slurm job 8700 (/log/reocr_8700.log)"
    )
    assert runner.calls == []

    # The job wrote its text: the ledger entry is what the hold reads.
    key = Path(os.environ["DATA_ROOT"]) / "torchcell-library" / "k"
    markdown = key / "ocr" / "mineru-4.2.3-standard-ocr-dpi300" / "paper.md"
    markdown.parent.mkdir(parents=True)
    markdown.write_text("leu2 $\\Delta$ 1\n")
    ledger = VersionedOcrLedger(
        citation_key="k",
        variant="mineru-4.2.3-standard-ocr-dpi300",
        entries=[
            VersionedOcrEntry(
                pdf="paper.pdf",
                pdf_sha256="p",
                markdown="ocr/mineru-4.2.3-standard-ocr-dpi300/paper.md",
                markdown_sha256="m" * 64,
                mineru_version="4.2.3",
                tier="standard",
                processing=ProcessingRecord(
                    processor="p", tool="mineru", version="4.2.3", params={}
                ),
                ocr_at="t",
            )
        ],
    )
    (markdown.parent / "versioned_ocr.json").write_text(ledger.model_dump_json())
    orchestrator.advance(run, context(runner))

    assert run.stages[StageName.gate].status is StageStatus.passed
    assert runner.calls[0]["resume"] is None
    prompt = runner.calls[0]["prompt"]
    assert "## Re-OCR'd text" in prompt
    assert (
        f"`{markdown}` (source_uri `ocr/mineru-4.2.3-standard-ocr-dpi300/paper.md`, "
        f"sha256 `{'m' * 64}`" in prompt
    )


def test_a_reocr_job_that_wrote_nothing_blocks_its_stage_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        stages,
        "STAGES",
        fake_stages({StageName.mirror: [True], StageName.gate: [True]}),
    )
    monkeypatch.setattr(
        supplements,
        "run_command",
        lambda cmd, env: subprocess.CompletedProcess(cmd, 0, "", ""),
    )
    run = make_run()
    run.reocr = [reocr_record()]
    runner = FakeRunner([result(DONE)])

    orchestrator.advance(run, context(runner))
    gate = run.stages[StageName.gate]
    assert gate.status is StageStatus.blocked
    assert gate.outcome is not None
    assert gate.outcome.blocker_tags == [StatusTag.needs_reocr]
    assert gate.check_message == (
        "re-OCR of paper.pdf: slurm job 8700 ended without writing "
        "ocr/mineru-4.2.3-standard-ocr-dpi300/paper.md; log /log/reocr_8700.log"
    )
    assert runner.calls == []

    orchestrator.advance(run, context(runner))  # the owner's retry runs the stage
    assert run.stages[StageName.gate].status is StageStatus.passed
    assert len(runner.calls) == 1


# -- Owner rulings and operator instructions ------------------------------------


RULING = "Store the 12 control wells as their own records.\nUse the existing leaf."


def ruled_run() -> CandidateRun:
    """Every stage passed, with outcomes, then an owner ruling sent to the loader."""
    run = make_run()
    for name in StageName:
        record = run.stages[name]
        record.status = StageStatus.passed
        record.session_id = f"old-{name}"
        record.attempts = 1
        record.cost_usd = 2.0
        record.started_at = "2026-12-01T00:00:00+00:00"
        record.transcripts = [f"{name}-1.jsonl"]
        record.outcome = StageOutcome(
            status="done", summary="old", dataset_classes=[f"Old{name}Dataset"]
        )
    run.stages[StageName.schema].send_backs = 1
    return run


def test_an_owner_ruling_reopens_its_stage_and_resets_every_later_one() -> None:
    run = ruled_run()
    reset = orchestrator.reopen_with_instruction(
        run, StageName.loader, RULING, source="owner"
    )
    assert reset == [
        StageName.schema,
        StageName.register,
        StageName.build,
        StageName.review,
        StageName.pr,
        StageName.ci,
    ]
    loader = run.stages[StageName.loader]
    assert (loader.status, loader.attempts, loader.session_id) == (
        StageStatus.pending,
        0,
        None,
    )
    assert loader.instruction == f"{orchestrator.OWNER_RULING}\n\n{RULING}"
    assert (
        loader.check_message == f"reopened by an owner ruling at {loader.reopened_at}"
    )
    assert loader.outcome is not None and loader.reopened_at is not None
    for name in reset:
        record = run.stages[name]
        assert (record.status, record.session_id, record.outcome) == (
            StageStatus.pending,
            None,
            None,
        )
        assert record.send_backs == 0 and record.instruction == ""
        assert record.cost_usd == 2.0 and record.transcripts == [f"{name}-1.jsonl"]
        assert record.started_at == "2026-12-01T00:00:00+00:00"
    for name in (StageName.mirror, StageName.gate, StageName.raw):
        assert run.stages[name].status is StageStatus.passed
        assert run.stages[name].session_id == f"old-{name}"
    # The stale outcomes are gone, so the loader's new classes are the ones named.
    assert run.dataset_classes() == ["OldloaderDataset"]
    assert run.next_stage() is StageName.loader


def test_a_ruling_needs_a_model_stage_and_some_text() -> None:
    with pytest.raises(ValueError, match="mirror is a code stage"):
        orchestrator.reopen_with_instruction(
            ruled_run(), StageName.mirror, RULING, source="owner"
        )
    with pytest.raises(ValueError, match="the instruction is empty"):
        orchestrator.reopen_with_instruction(
            ruled_run(), StageName.loader, "  \n", source="operator"
        )


def test_an_operator_instruction_is_never_headed_as_an_owner_ruling(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    names = [StageName.mirror, StageName.gate, StageName.loader, StageName.review]
    monkeypatch.setattr(stages, "STAGES", fake_stages({n: [True] for n in names}))
    run = ruled_run()
    reset = orchestrator.reopen_with_instruction(
        run, StageName.loader, RULING, source="operator"
    )
    assert reset[0] is StageName.schema and len(reset) == 6
    loader = run.stages[StageName.loader]
    assert loader.instruction == f"{orchestrator.OPERATOR_INSTRUCTION}\n\n{RULING}"
    assert loader.check_message == (
        "reopened by an operator instruction (not an owner ruling) at "
        f"{loader.reopened_at}"
    )
    runner = FakeRunner([result(DONE, session="s-loader"), result(DONE, session="s2")])
    orchestrator.advance(run, context(runner))
    prompt = runner.calls[0]["prompt"]
    assert prompt.endswith(f"\n\n{orchestrator.OPERATOR_INSTRUCTION}\n\n{RULING}")
    assert orchestrator.OPERATOR_INSTRUCTION.startswith(
        "OPERATOR INSTRUCTION (not an owner ruling)."
    )
    assert orchestrator.OWNER_RULING not in prompt
    assert "A later stage sent this stage back" not in prompt


def test_the_ruled_stage_runs_fresh_with_the_ruling_and_the_rest_follow(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    names = [StageName.mirror, StageName.gate, StageName.loader, StageName.review]
    monkeypatch.setattr(stages, "STAGES", fake_stages({n: [True] for n in names}))
    run = ruled_run()
    orchestrator.reopen_with_instruction(run, StageName.loader, RULING, source="owner")
    runner = FakeRunner([result(DONE, session="s-loader"), result(DONE, session="s2")])
    run = orchestrator.advance(run, context(runner))
    assert len(runner.calls) == 2
    loader_prompt = runner.calls[0]["prompt"]
    assert runner.calls[0]["resume"] is None
    assert loader_prompt.endswith(f"\n\n{orchestrator.OWNER_RULING}\n\n{RULING}")
    assert "A later stage sent this stage back" not in loader_prompt
    assert orchestrator.OWNER_RULING not in runner.calls[1]["prompt"]
    loader = load_run("albert2018").stages[StageName.loader]
    assert loader.status is StageStatus.passed and loader.instruction == ""
    assert run.stages[StageName.review].status is StageStatus.passed


def test_a_ruled_stage_that_does_not_pass_keeps_its_ruling(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    checks = {StageName.mirror: [True], StageName.loader: [False, False, False]}
    monkeypatch.setattr(stages, "STAGES", fake_stages(checks))
    run = ruled_run()
    orchestrator.reopen_with_instruction(run, StageName.loader, RULING, source="owner")
    runner = FakeRunner([result(DONE)] * 3)
    run = orchestrator.advance(run, context(runner))
    loader = run.stages[StageName.loader]
    assert loader.status is StageStatus.failed
    assert loader.instruction.endswith(RULING)
    assert orchestrator.instruction_note("fix X").startswith(
        "\n\nA later stage sent this stage back."
    )


def test_a_precondition_can_send_the_candidate_back_to_an_earlier_stage(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The pr stage finds schema additions with no grounding: the schema stage is
    reopened and run, then pr runs; a precondition that keeps failing blocks once
    the send-back bound is spent.
    """
    grounded: list[bool] = []

    def pre(run: CandidateRun, config: PipelineConfig) -> CheckResult:
        if grounded:
            return CheckResult(ok=True, message="grounded")
        return CheckResult(
            ok=False,
            message="LATE: no grounding entry",
            send_back=StageName.schema,
            blockers=["schema additions have no current grounding decision"],
            tags=[StatusTag.needs_schema_change],
        )

    def schema_check(run: CandidateRun) -> CheckResult:
        grounded.append(True)
        return CheckResult(ok=True, message="grounded now")

    schema = Stage(name=StageName.schema, kind="code", max_turns=0, check=schema_check)
    pr = Stage(
        name=StageName.pr,
        kind="model",
        max_turns=5,
        check=lambda run: CheckResult(ok=True, message="PR #1"),
        precondition=pre,
    )
    monkeypatch.setattr(stages, "STAGES", (schema, pr))
    run = make_run()
    for name in StageName:
        if name not in (StageName.pr, StageName.ci):
            run.stages[name].status = StageStatus.passed
    runner = FakeRunner([result(DONE)])
    run = orchestrator.advance(run, context(runner), until=StageName.pr)
    assert grounded == [True]
    assert run.stages[StageName.schema].status is StageStatus.passed
    assert run.stages[StageName.pr].status is StageStatus.passed
    assert run.stages[StageName.pr].send_backs == 1
    assert len(runner.calls) == 1


# --------------------------------------------------------------------------- #
# The host stage: after a blocked gate, and on its own
# --------------------------------------------------------------------------- #
BLOCKED = {"status": "blocked", "summary": "s", "blockers": ["G5: no class"]}


def gate_host_raw(monkeypatch: pytest.MonkeyPatch, *, follow: bool) -> None:
    monkeypatch.setattr(
        stages,
        "STAGES",
        fake_stages(
            {
                StageName.mirror: [True],
                StageName.gate: [True],
                StageName.host: [True, True],
                StageName.raw: [True],
            }
        ),
    )
    monkeypatch.setattr(stages, "host_can_follow_blocked_gate", lambda run: follow)
    # The prompt's own fields are read off a committed verdict (test_stages).
    monkeypatch.setattr(
        stages,
        "host_fields",
        lambda run: {"host_g2": "G2", "host_names": "- `X`", "host_references": "-"},
    )


def test_the_host_stage_runs_once_after_a_gate_blocked_on_something_else(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The candidate stops at the gate; its host question is answered in the pass."""
    gate_host_raw(monkeypatch, follow=True)
    runner = FakeRunner([result(BLOCKED), result(DONE, session="h1")])
    run = orchestrator.advance(make_run(), context(runner))
    assert run.stages[StageName.gate].status is StageStatus.blocked
    assert run.stages[StageName.host].status is StageStatus.passed
    assert run.stages[StageName.host].session_id == "h1"
    assert run.stages[StageName.raw].status is StageStatus.pending
    assert run.next_stage() is StageName.gate and len(runner.calls) == 2
    assert "# Stage: host" in runner.calls[1]["prompt"]
    ends = [(e.stage, e.status) for e in read_events() if e.kind == "stage_end"]
    assert ends == [("mirror", "passed"), ("gate", "blocked"), ("host", "passed")]


def test_the_host_stage_does_not_follow_a_blocked_gate_it_cannot_act_on(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gate_host_raw(monkeypatch, follow=False)
    runner = FakeRunner([result(BLOCKED)])
    run = orchestrator.advance(make_run(), context(runner))
    assert run.stages[StageName.host].status is StageStatus.pending
    assert len(runner.calls) == 1


def test_until_gate_stops_before_the_host_stage_follows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gate_host_raw(monkeypatch, follow=True)
    runner = FakeRunner([result(BLOCKED)])
    run = orchestrator.advance(make_run(), context(runner), until=StageName.gate)
    assert run.stages[StageName.host].status is StageStatus.pending
    assert len(runner.calls) == 1


def test_a_gate_that_passes_is_followed_by_the_host_stage_in_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gate_host_raw(monkeypatch, follow=True)
    runner = FakeRunner(
        [result(DONE), result(DONE, session="h1"), result(DONE, session="r1")]
    )
    run = orchestrator.advance(make_run(), context(runner))
    assert [run.stages[n].session_id for n in (StageName.host, StageName.raw)] == [
        "h1",
        "r1",
    ]
    assert run.stages[StageName.raw].status is StageStatus.passed
    assert [c["max_turns"] for c in runner.calls] == [80, 60, 80]
    assert [c["model"] for c in runner.calls] == ["claude-sonnet-5-5"] * 3


def test_the_host_command_reopens_a_blocked_host_stage_and_runs_it_alone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gate_host_raw(monkeypatch, follow=False)
    start = make_run()
    start.stages[StageName.mirror].status = StageStatus.passed
    start.stages[StageName.gate].status = StageStatus.blocked
    blocked = start.stages[StageName.host]
    blocked.status = StageStatus.blocked
    blocked.attempts = 3
    blocked.session_id = "old"
    save_run(start)
    runner = FakeRunner([result(DONE, session="h2")])
    run = orchestrator.resolve_host_locked("albert2018", context(runner))
    assert run is not None
    record = run.stages[StageName.host]
    assert (record.status, record.session_id, record.attempts) == (
        StageStatus.passed,
        "h2",
        1,
    )
    assert record.reopened_at is not None and runner.calls[0]["resume"] is None
    assert run.stages[StageName.gate].status is StageStatus.blocked
    again = orchestrator.resolve_host_locked("albert2018", context(FakeRunner([])))
    assert again is not None
    assert again.stages[StageName.host].session_id == "h2"
