# torchcell/onboarding/orchestrator.py
# [[torchcell.onboarding.orchestrator]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/onboarding/orchestrator.py
# Test file: tests/torchcell/onboarding/test_orchestrator.py
"""Drive one candidate through the stages, saving state after every step.

The loop is deterministic. For each stage that has not passed: a ``code`` stage
runs its check; a ``model`` stage runs a headless Claude session and then its
check. A check that fails sends its message back into the same session, up to
``MAX_ATTEMPTS`` sessions per stage. A stage the model reports as blocked, or one
that runs out of attempts, stops the candidate there; rerunning resumes at that
stage with the stored session.
"""

import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import Any

from torchcell.onboarding.claude import ClaudeResult, Credential, run_claude
from torchcell.onboarding.stages import STAGES, Stage
from torchcell.onboarding.state import (
    Candidate,
    CandidateRun,
    StageName,
    StageOutcome,
    StageStatus,
    now,
    run_dir,
    save_run,
)

MAX_ATTEMPTS = 3
Runner = Callable[..., ClaudeResult]


def main_repo(cwd: Path) -> Path:
    """The primary checkout, from any worktree of it."""
    common = subprocess.run(
        ["git", "rev-parse", "--path-format=absolute", "--git-common-dir"],
        cwd=cwd,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    return Path(common).parent


def create_worktree(candidate: Candidate, repo: Path) -> Path:
    """A fresh worktree on the candidate's branch, cut from ``origin/main``."""
    path = Path(f"{repo}.worktrees") / candidate.branch
    subprocess.run(["git", "fetch", "--quiet", "origin", "main"], cwd=repo, check=True)
    subprocess.run(
        ["git", "worktree", "add", str(path), "-b", candidate.branch, "origin/main"],
        cwd=repo,
        check=True,
    )
    subprocess.run(["bash", "scripts/setup-worktree.sh"], cwd=path, check=True)
    return path


def init_run(candidate: Candidate, repo: Path) -> CandidateRun:
    """Create the candidate's worktree and its first state record."""
    run = CandidateRun(
        candidate=candidate, worktree=str(create_worktree(candidate, repo))
    )
    save_run(run)
    return run


def retry_prompt(message: str) -> str:
    """The follow-up prompt that carries a failed check back into the session."""
    return (
        "The pipeline's check for this stage did not pass. Its output:\n\n"
        f"{message}\n\n"
        "Fix what the check reports, commit, and return the stage result again."
    )


def run_stage(
    run: CandidateRun,
    stage: Stage,
    *,
    credential: Credential,
    model: str | None,
    runner: Runner,
) -> StageStatus:
    """Run one stage to passed, blocked or failed, saving state as it goes."""
    record = run.stages[stage.name]
    record.status = StageStatus.running
    record.started_at = record.started_at or now()
    save_run(run)

    if stage.kind == "code":
        result = stage.check(run)
        record.check_message = result.message
        record.status = StageStatus.passed if result.ok else StageStatus.blocked
        record.ended_at = now()
        save_run(run)
        return record.status

    schema: dict[str, Any] = StageOutcome.model_json_schema()
    prompt = (
        retry_prompt(record.check_message) if record.session_id else stage.prompt(run)
    )
    while record.attempts < MAX_ATTEMPTS:
        record.attempts += 1
        transcript = (
            run_dir(run.candidate.slug) / f"{stage.name}-{record.attempts}.json"
        )
        record.transcripts.append(str(transcript))
        claude = runner(
            prompt,
            cwd=Path(run.worktree),
            schema=schema,
            max_turns=stage.max_turns,
            transcript=transcript,
            credential=credential,
            model=model,
            resume=record.session_id,
        )
        record.session_id = claude.session_id or record.session_id
        record.turns += claude.num_turns
        record.cost_usd += claude.cost_usd
        if claude.structured is None:
            record.check_message = (
                f"session ended without a result ({claude.subtype}): "
                f"{claude.result_text[:400]}"
            )
            record.status = StageStatus.failed
            save_run(run)
            prompt = "The session ended before returning the stage result. Continue."
            continue
        record.outcome = StageOutcome.model_validate(claude.structured)
        if record.outcome.status == "blocked":
            record.status = StageStatus.blocked
            break
        result = stage.check(run)
        record.check_message = result.message
        if result.ok:
            record.status = StageStatus.passed
            break
        record.status = StageStatus.failed
        save_run(run)
        prompt = retry_prompt(result.message)
    record.ended_at = now()
    save_run(run)
    return record.status


def advance(
    run: CandidateRun,
    *,
    credential: Credential,
    until: StageName | None = None,
    model: str | None = None,
    runner: Runner = run_claude,
) -> CandidateRun:
    """Run stages in order until one does not pass, or ``until`` has passed."""
    for stage in STAGES:
        if run.stages[stage.name].status is StageStatus.passed:
            continue
        status = run_stage(
            run, stage, credential=credential, model=model, runner=runner
        )
        if status is not StageStatus.passed or stage.name == until:
            break
    return run
