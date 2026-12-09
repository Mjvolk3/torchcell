# torchcell/onboarding/orchestrator.py
# [[torchcell.onboarding.orchestrator]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/onboarding/orchestrator.py
# Test file: tests/torchcell/onboarding/test_orchestrator.py
"""Drive one candidate through the stages, saving state and logging every step.

The loop is deterministic (one stage, the schema grounding review, can send a
candidate back to its loader session a bounded number of times; one stage, host
resolution, also runs after a gate that ended blocked). For each stage that has not passed: a ``code`` stage
runs its prepare steps and its check, and ends passed, blocked, or pending when
the check waits on work under way (a slurm OCR job, or a GPU the paper capture
is queued for); a ``model`` stage runs a headless Claude session and then its
check. A check that fails sends its message back into the same session, up to
``limits.max_attempts`` sessions per stage. A session that ends on a rate limit
is relaunched after a growing wait and does not count as an attempt. A stage the
model reports as blocked, or one that runs out of attempts, stops the candidate
there. Every session, check and stage end is written to the ledger with the
pipeline's commit and the prompt's sha256.
"""

import fcntl
import functools
import os
import shutil
import subprocess
import textwrap
import threading
import time
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any

from torchcell.onboarding import schema_grounding as grounding
from torchcell.onboarding import stages as stage_defs
from torchcell.onboarding.accounts import AccountPool
from torchcell.onboarding.claude import ClaudeResult, poll_account, run_claude
from torchcell.onboarding.config import OcrConfig, PipelineConfig
from torchcell.onboarding.evidence import ensure_evidence
from torchcell.onboarding.paper_ocr import GPU_WAIT_PREFIX
from torchcell.onboarding.paper_ocr import ensure_mirrored as ensure_mirrored_default
from torchcell.onboarding.reocr import hold as reocr_hold
from torchcell.onboarding.reocr import prompt_note as reocr_note
from torchcell.onboarding.reocr import request_reocr
from torchcell.onboarding.run_ledger import (
    append_event,
    git_head,
    new_event,
    sha256_text,
)
from torchcell.onboarding.schema_digest import (
    OpenRecord,
    OpenSchema,
    digest,
    open_schema_records,
    open_schema_texts,
)
from torchcell.onboarding.stages import Stage
from torchcell.onboarding.state import (
    Candidate,
    CandidateRun,
    InstructionSource,
    StageName,
    StageOutcome,
    StageStatus,
    StatusTag,
    load_run,
    now,
    run_dir,
    save_run,
    state_root,
)
from torchcell.onboarding.supplements import ensure_supplements

Runner = Callable[..., ClaudeResult]
ReocrStep = Callable[
    [CandidateRun, StageName, StageOutcome, OcrConfig], tuple[bool, str]
]
PIPELINE_CHECKOUT = Path(__file__).resolve().parents[2]


class LaunchGate:
    """Spaces session launches across the batch's workers by a minimum interval."""

    def __init__(self, interval_s: float, sleep: Callable[[float], None] = time.sleep):
        """Hold the interval and the sleep function (replaceable in tests)."""
        self.interval_s = interval_s
        self.sleep = sleep
        self._lock = threading.Lock()
        self._last = 0.0

    def wait(self) -> None:
        """Block until the interval since the previous launch has passed."""
        with self._lock:
            delay = self._last + self.interval_s - time.monotonic()
            if delay > 0:
                self.sleep(delay)
            self._last = time.monotonic()


class Context:
    """What one pipeline invocation shares across its candidates."""

    def __init__(
        self,
        config: PipelineConfig,
        *,
        runner: Runner = run_claude,
        sleep: Callable[[float], None] = time.sleep,
        pipeline: tuple[str, bool] | None = None,
        ensure_mirrored: Callable[..., str] | None = None,
        supplements: Callable[[CandidateRun, OcrConfig], str] | None = None,
        accounts: AccountPool | None = None,
        free_gb: Callable[[], float] | None = None,
        root_free_gb: Callable[[], float] | None = None,
        worktree_free_gb: Callable[[], float] | None = None,
        schema_records: Callable[[], list[OpenRecord]] = open_schema_records,
        evidence: Callable[[CandidateRun], str] | None = None,
        reocr: ReocrStep = request_reocr,
        schema_texts: Callable[[], list[OpenSchema]] = open_schema_texts,
    ):
        """Stamp the invocation with a run id and the pipeline's git state.

        The open pull requests' schema-change records are read once here, like the
        prompts, so every loader session of the batch sees the same digest.
        """
        stage_defs.pin_prompts()
        self.open_schema = schema_records()
        self.config = config
        self.runner = runner
        self.sleep = sleep
        self.ensure_mirrored = ensure_mirrored or (
            lambda candidate, ocr: ensure_mirrored_default(
                candidate, ocr, mirrored=stage_defs.mirrored_dois
            )
        )
        self.supplements = supplements or (
            lambda run, ocr: ensure_supplements(run, ocr, root=stage_defs.mirror_root())
        )
        self.accounts = accounts or (
            AccountPool(config.accounts, poll_account) if config.accounts else None
        )
        self.free_gb = free_gb or (
            lambda: shutil.disk_usage(os.environ["DATA_ROOT"]).free / 1e9
        )
        self.root_free_gb = root_free_gb or (lambda: free_gb_at(Path("/")))
        self.worktree_free_gb = worktree_free_gb or (
            lambda: free_gb_at(worktrees_root(main_repo(PIPELINE_CHECKOUT)))
        )
        self.evidence = evidence or (
            lambda run: ensure_evidence(
                run,
                library_root=stage_defs.mirror_root(),
                raw_root=stage_defs.raw_root(),
            )
        )
        self.reocr = reocr
        self._schema_texts = schema_texts
        self._open_schemas: list[OpenSchema] | None = None
        self._schema_lock = threading.Lock()
        self.gate = LaunchGate(config.limits.launch_interval_s, sleep)
        self.commit, self.dirty = pipeline or git_head(PIPELINE_CHECKOUT)
        self.run_id = f"{now()}-{self.commit[:8]}"

    def open_schemas(self) -> list[OpenSchema]:
        """``schema.py`` of the open dataset pull requests, read once when first needed.

        Most candidates never touch the schema, so the texts are not fetched with the
        digest at start; the first schema stage that needs them reads them for the
        batch.
        """
        with self._schema_lock:
            if self._open_schemas is None:
                self._open_schemas = self._schema_texts()
            return self._open_schemas

    def grounding(self, run: CandidateRun) -> str:
        """The schema stage's prepare step: compute and save the comparison."""
        return stage_defs.ensure_comparison(run, self.open_schemas())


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


def worktrees_root(repo: Path) -> Path:
    """The directory candidate worktrees are created in, beside the primary checkout."""
    return Path(f"{repo}.worktrees")


def free_gb_at(path: Path) -> float:
    """Free space, in GB, on the filesystem holding ``path``."""
    return shutil.disk_usage(path).free / 1e9


def worktree_space_message(free_gb: float, floor_gb: float) -> str:
    """Why nothing may write a worktree: the worktree filesystem is below its floor."""
    return (
        f"only {free_gb:.1f} GB free on the filesystem holding the candidate "
        f"worktrees, below the {floor_gb:.0f} GB floor (min_worktree_free_gb)"
    )


class WorktreeSpaceError(RuntimeError):
    """The worktree filesystem is below ``min_worktree_free_gb``; nothing was created."""


def create_worktree(candidate: Candidate, repo: Path) -> Path:
    """A fresh worktree on the candidate's branch, cut from ``origin/main``."""
    path = worktrees_root(repo) / candidate.branch
    subprocess.run(["git", "fetch", "--quiet", "origin", "main"], cwd=repo, check=True)
    subprocess.run(
        ["git", "worktree", "add", str(path), "-b", candidate.branch, "origin/main"],
        cwd=repo,
        check=True,
    )
    subprocess.run(["bash", "scripts/setup-worktree.sh"], cwd=path, check=True)
    # scripts/wt_cleanup.py removes a clean worktree whose commits are all on
    # origin/main, which a fresh candidate worktree is. One empty commit marks the
    # branch as in flight until the first stage commits real work.
    subprocess.run(
        [
            "git", "commit", "--allow-empty", "--no-verify", "-m",
            f"chore(onboarding): start {candidate.slug}",
        ],
        cwd=path,
        check=True,
    )  # fmt: skip
    return path


def init_run(
    candidate: Candidate,
    repo: Path,
    *,
    min_free_gb: float,
    free_gb: Callable[[Path], float] = free_gb_at,
) -> CandidateRun:
    """Create the candidate's worktree and its first state record.

    Refused with :class:`WorktreeSpaceError` before anything is created when the
    filesystem that will hold the worktree has less than ``min_free_gb`` free.
    """
    root = worktrees_root(repo)
    root.mkdir(parents=True, exist_ok=True)
    free = free_gb(root)
    if free < min_free_gb:
        raise WorktreeSpaceError(worktree_space_message(free, min_free_gb))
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


def worktree_head(run: CandidateRun) -> str:
    """The candidate branch's commit, or empty when the worktree is not a checkout."""
    proc = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=run.worktree, capture_output=True, text=True
    )
    return proc.stdout.strip() if proc.returncode == 0 else ""


def resumable(run: CandidateRun) -> bool:
    """Whether another pass can move this candidate without a person.

    A code stage is always worth rechecking (a paper may have reached the mirror
    since). A model stage is resumed when it never finished; one that ended
    blocked or failed waits for someone to read why.
    """
    name = run.next_stage()
    if name is None:
        return False
    stage = next(s for s in stage_defs.STAGES if s.name == name)
    if stage.kind == "code":
        return True
    return run.stages[name].status in (StageStatus.pending, StageStatus.running)


def run_stage(run: CandidateRun, stage: Stage, ctx: Context) -> StageStatus:
    """Run one stage to passed, blocked or failed, saving state as it goes."""
    slug, limits = run.candidate.slug, ctx.config.limits
    record = run.stages[stage.name]
    record.status = StageStatus.running
    record.started_at = record.started_at or now()
    save_run(run)

    def log(kind: Any, **fields: Any) -> None:
        event = new_event(ctx.run_id, slug, stage.name, kind)
        append_event(
            event.model_copy(
                update={
                    "pipeline_commit": ctx.commit,
                    "pipeline_dirty": ctx.dirty,
                    "worktree_head": worktree_head(run),
                    **fields,
                }
            )
        )

    def finish(status: StageStatus) -> StageStatus:
        record.status = status
        if status is StageStatus.passed:
            record.instruction = ""
        record.ended_at = now()
        save_run(run)
        log(
            "stage_end",
            status=status,
            attempt=record.attempts,
            message=record.check_message,
        )
        return status

    if stage.kind == "code":
        prepared = ""
        gpu_wait = False
        if stage.name is StageName.mirror:
            steps = [
                prepare(ctx.ensure_mirrored, run.candidate, ctx.config.ocr),
                prepare(ctx.supplements, run, ctx.config.ocr),
            ]
            # No GPU granted in time: the capture never ran, so the paper waits.
            gpu_wait = steps[0].startswith(GPU_WAIT_PREFIX)
            prepared = "; ".join(step for step in steps if step)
            log("check", status="prepare", message=prepared)
        result = checked(stage, run)
        record.check_message = (
            f"{result.message} ({prepared})" if prepared else result.message
        )
        log("check", status="passed" if result.ok else "failed", message=result.message)
        if result.ok:
            return finish(StageStatus.passed)
        waiting = result.waiting or gpu_wait
        return finish(StageStatus.pending if waiting else StageStatus.blocked)

    if run.reocr:
        # A re-OCR this stage asked for: wait on its job, or stop if it wrote nothing.
        held = audited(functools.partial(reocr_gate, stage=stage.name), run, ctx.config)
        if not held.ok:
            log("check", status="reocr", message=held.message)
            record.check_message = "; ".join(held.blockers) or held.message
            if not held.blockers:
                return finish(StageStatus.pending)
            record.outcome = StageOutcome(
                status="blocked",
                summary=held.message,
                blockers=held.blockers,
                blocker_tags=held.tags,
            )
            return finish(StageStatus.blocked)
    if stage.precondition is not None:
        # A decision code can make before any session (a store too large to build).
        pre = audited(stage.precondition, run, ctx.config)
        log("check", status="precondition", message=pre.message)
        if pre.send_back is not None and record.send_backs < limits.max_send_backs:
            # The precondition names an earlier stage whose work is missing (schema
            # additions with no grounding): reopen it, and the loop in advance()
            # runs it before coming back here.
            record.send_backs += 1
            target = run.stages[pre.send_back]
            target.status = StageStatus.pending
            target.attempts = 0
            target.session_id = None
            record.check_message = f"sent back to {pre.send_back}: {pre.message}"
            return finish(StageStatus.pending)
        if pre.blockers:
            record.outcome = StageOutcome(
                status="blocked",
                summary=pre.message,
                blockers=pre.blockers,
                blocker_tags=pre.tags,
            )
            record.check_message = "; ".join(pre.blockers)
            return finish(StageStatus.blocked)
    if stage.check_first and not record.session_id:
        # The stage may already hold (CI is green): then no session is spent.
        first = checked(stage, run)
        record.check_message = first.message
        log("check", status="passed" if first.ok else "failed", message=first.message)
        if first.ok:
            return finish(StageStatus.passed)
    if stage.name is StageName.gate and not record.session_id:
        # The sweep the gate prompt carries; redone when the mirror changed.
        log("check", status="prepare", message=prepare(ctx.evidence, run))
    if stage.name is StageName.schema:
        # The tables the session reads and its decisions are held to, for this commit.
        said = prepare(ctx.grounding, run)
        log("check", status="prepare", message=said)
        if said.startswith(PREPARE_RAISED):
            record.check_message = said
            return finish(StageStatus.failed)
    schema: dict[str, Any] = StageOutcome.model_json_schema()
    model = ctx.config.model_for(stage.name)
    lean = ctx.config.lean(stage.name)
    system = stage_defs.system_prompt(lean=lean)
    prompt = (
        retry_prompt(record.check_message)
        if record.session_id
        else stage.prompt(
            run,
            ctx.config,
            open_schema=digest(ctx.open_schema, exclude_branch=run.candidate.branch),
            grounding=stage_defs.grounding_text(stage.name, run),
        )
        + reocr_note(run)
        + instruction_note(record.instruction)
    )
    if stage.check_first and not record.session_id:
        prompt += "\n\nThe check's output:\n\n" + record.check_message
    wait_s = limits.rate_limit_backoff_s
    waits_this_call = 0
    asked = False
    while record.attempts < limits.max_attempts:
        free_gb = ctx.free_gb()
        if free_gb < ctx.config.min_free_gb:
            record.check_message = (
                f"only {free_gb:.0f} GB free under $DATA_ROOT, below the "
                f"{ctx.config.min_free_gb:.0f} GB floor"
            )
            log("no_account", message=record.check_message)
            return finish(StageStatus.pending)
        root_gb = ctx.root_free_gb()
        if root_gb < ctx.config.min_root_free_gb:
            record.check_message = (
                f"only {root_gb:.1f} GB free on the root disk, below the "
                f"{ctx.config.min_root_free_gb:.0f} GB floor; slurm cannot write a "
                "job script to a full root"
            )
            log("no_account", message=record.check_message)
            return finish(StageStatus.pending)
        tree_gb = ctx.worktree_free_gb()
        if tree_gb < ctx.config.min_worktree_free_gb:
            record.check_message = worktree_space_message(
                tree_gb, ctx.config.min_worktree_free_gb
            )
            log("no_account", message=record.check_message)
            return finish(StageStatus.pending)
        account = ctx.accounts.pick() if ctx.accounts else ctx.config.account
        if ctx.accounts and account is None:
            # Not a failure of the stage: it stays pending and is picked up
            # again once an account's window resets.
            record.check_message = "every subscription account is at its usage cap"
            log("no_account", message=record.check_message)
            return finish(StageStatus.pending)
        try:
            record.attempts += 1
            transcript = run_dir(slug) / f"{stage.name}-{record.attempts}.jsonl"
            if waits_this_call:
                transcript = transcript.with_suffix(f".retry{waits_this_call}.jsonl")
            record.transcripts.append(str(transcript))
            save_run(run)
            ctx.gate.wait()
            claude = ctx.runner(
                prompt,
                cwd=Path(run.worktree),
                schema=schema,
                system_prompt=system,
                max_turns=ctx.config.max_turns[stage.name],
                transcript=transcript,
                credential=ctx.config.credential,
                account=account,
                model=model,
                resume=record.session_id,
                lean=lean,
            )
        finally:
            # The pick counted the session in flight on its account; it has ended.
            if ctx.accounts and account:
                ctx.accounts.release(account)
        record.session_id = claude.session_id or record.session_id
        record.turns += claude.num_turns
        record.cost_usd += claude.cost_usd
        used = (
            ctx.accounts.observe(account, claude.rate_limit_info).utilization
            if ctx.accounts and account and claude.rate_limit_info
            else None
        )
        log(
            "session",
            status=claude.subtype,
            attempt=record.attempts,
            model=model,
            session_id=record.session_id or "",
            turns=claude.num_turns,
            api_calls=claude.api_calls,
            lean=lean,
            account=account or "",
            account_used=used,
            cost_usd=claude.cost_usd,
            input_tokens=claude.input_tokens,
            output_tokens=claude.output_tokens,
            cache_read_tokens=claude.cache_read_tokens,
            cache_write_tokens=claude.cache_write_tokens,
            web_searches=claude.web_searches,
            duration_s=claude.duration_s,
            prompt_sha256=sha256_text(system + prompt),
            transcript=str(transcript),
        )
        if claude.rate_limited and waits_this_call < limits.rate_limit_retries:
            waits_this_call += 1
            record.rate_limit_waits += 1
            record.attempts -= 1
            log(
                "rate_limited",
                message=f"waiting {wait_s:.0f}s",
                attempt=waits_this_call,
            )
            save_run(run)
            ctx.sleep(wait_s)
            wait_s *= limits.backoff_factor
            prompt = "The session was cut off by a rate limit. Continue the stage."
            continue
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
        if stage.audit is not None:
            found = audited(stage.audit, run, ctx.config)
            log("check", status="audit", attempt=record.attempts, message=found.message)
            if (
                found.ask_session
                and not asked
                and record.attempts < limits.max_attempts
            ):
                # Once per call: the session answers the audit before its outcome
                # stands; a second outcome that draws it takes the blockers.
                asked = True
                record.status = StageStatus.failed
                save_run(run)
                prompt = retry_prompt(found.message)
                continue
            if found.send_back is not None:
                status = send_back(run, stage.name, found, limits.max_send_backs)
                save_run(run)
                return finish(status)
            if found.blockers:
                record.outcome = record.outcome.with_blockers(
                    found.blockers, found.tags
                )
        blocked = record.outcome.status == "blocked"
        if blocked and not stage.check_blocked:
            record.check_message = "; ".join(record.outcome.blockers)
            if StatusTag.needs_reocr in record.outcome.blocker_tags:
                reopen, said = reocr_requested(run, stage.name, ctx)
                log("check", status="reocr", attempt=record.attempts, message=said)
                record.check_message += f" (re-OCR: {said})"
                if reopen:
                    # A fresh session starts once the text exists (reocr.hold).
                    record.session_id = None
                    record.attempts = 0
                    return finish(StageStatus.pending)
            return finish(StageStatus.blocked)
        result = checked(stage, run)
        if blocked and result.ok:
            # The check holds (the gate wrote a current verdict); the stage still
            # ends blocked on the session's and the audit's blockers.
            log(
                "check",
                status="passed",
                attempt=record.attempts,
                message=result.message,
            )
            record.check_message = "; ".join(record.outcome.blockers)
            return finish(StageStatus.blocked)
        record.check_message = result.message
        log(
            "check",
            status="passed" if result.ok else "failed",
            attempt=record.attempts,
            message=result.message,
        )
        if result.ok:
            return finish(StageStatus.passed)
        record.status = StageStatus.failed
        save_run(run)
        prompt = retry_prompt(result.message)
    return finish(StageStatus.failed)


PREPARE_RAISED = "prepare step raised "


#: The head of an owner ruling's instruction (:func:`reopen_with_instruction`), which
#: tells the session the text is the owner's decision, not a later stage's.
OWNER_RULING = (
    "OWNER RULING. The dataset's owner has ruled on this branch, and this stage was "
    "reopened to carry the ruling out. It is a decision, not a suggestion: apply it "
    "as stated, rework what the branch already holds to match it, and commit. Where "
    "an earlier choice on this branch conflicts with it, the ruling wins. If it "
    "cannot be carried out, return `blocked` and say exactly why. The ruling:"
)
#: The head of an operator's instruction: the person or agent driving the pipeline
#: reopened the stage, and the text carries none of an owner ruling's authority.
OPERATOR_INSTRUCTION = (
    "OPERATOR INSTRUCTION (not an owner ruling). The operator driving the pipeline "
    "reopened this stage with the instruction below. Carry it out as part of the "
    "stage, rework what the branch already holds where it asks, and commit. It is "
    "not the dataset owner's decision: where it conflicts with the database "
    "constitution, the stage's own rules or an owner ruling on this branch, those "
    "win; then return `blocked` and say exactly what conflicts. The instruction:"
)
#: Each source's head, and how the log and the issue name the instruction.
INSTRUCTION_HEADS: dict[InstructionSource, str] = {
    "owner": OWNER_RULING,
    "operator": OPERATOR_INSTRUCTION,
}
INSTRUCTION_NAMES: dict[InstructionSource, str] = {
    "owner": "an owner ruling",
    "operator": "an operator instruction (not an owner ruling)",
}


def instruction_note(instruction: str) -> str:
    """What a fresh prompt says when a later stage, the owner or the operator sent
    this stage back.
    """
    if not instruction:
        return ""
    if instruction.startswith(tuple(INSTRUCTION_HEADS.values())):
        return "\n\n" + instruction
    return (
        "\n\nA later stage sent this stage back. Carry out its instruction as part "
        "of the stage:\n\n" + instruction
    )


def reopen_with_instruction(
    run: CandidateRun, stage: StageName, text: str, *, source: InstructionSource
) -> list[StageName]:
    """Reopen ``stage`` to carry out an instruction; reset every stage after it.

    The stage gets a fresh session whose prompt carries the instruction, headed by
    the source's head (:data:`OWNER_RULING` for the owner, :data:`OPERATOR_INSTRUCTION`
    for the operator); it replaces any instruction the stage held and is cleared
    when the stage passes (``run_stage``'s ``finish``). Each later stage starts again
    as if it had never run: pending, no session, no attempts, no outcome (a stale
    outcome would name the classes the instruction may change), no send-backs. Their
    cost, turns, transcripts and start times stay, so the run's history and spend are
    kept. Returns the stages that were reset.
    """
    if next(s for s in stage_defs.STAGES if s.name is stage).kind != "model":
        raise ValueError(f"{stage} is a code stage: an instruction needs a model stage")
    if not text.strip():
        raise ValueError("the instruction is empty")
    stamp = now()
    record = run.stages[stage]
    record.status = StageStatus.pending
    record.attempts = 0
    record.session_id = None
    record.reopened_at = stamp
    record.instruction = f"{INSTRUCTION_HEADS[source]}\n\n{text.strip()}"
    record.check_message = f"reopened by {INSTRUCTION_NAMES[source]} at {stamp}"
    later = list(StageName)[list(StageName).index(stage) + 1 :]
    for name in later:
        reset = run.stages[name]
        reset.status = StageStatus.pending
        reset.attempts = 0
        reset.session_id = None
        reset.outcome = None
        reset.check_message = ""
        reset.instruction = ""
        reset.send_backs = 0
        reset.reopened_at = stamp
    return later


def send_back(
    run: CandidateRun,
    stage: StageName,
    found: stage_defs.CheckResult,
    max_send_backs: int,
) -> StageStatus:
    """Reopen the earlier stage an audit names, with the audit's message to act on.

    The earlier stage keeps its session, so it resumes with the message as its retry
    prompt (the same path a failed check takes) and a fresh set of attempts; the
    sending stage starts a fresh session when the candidate returns to it. Bounded:
    after ``max_send_backs`` the sending stage blocks on the audit's blockers.
    """
    record = run.stages[stage]
    if found.send_back is None or record.outcome is None:
        raise ValueError("send_back needs an audit that names a stage and an outcome")
    if record.send_backs >= max_send_backs:
        record.outcome = record.outcome.with_blockers(found.blockers, found.tags)
        record.check_message = "; ".join(found.blockers)
        return StageStatus.blocked
    record.send_backs += 1
    record.session_id = None
    record.attempts = 0
    record.check_message = f"sent back to {found.send_back}: {found.message}"
    target = run.stages[found.send_back]
    target.status = StageStatus.pending
    target.attempts = 0
    target.instruction = found.message
    target.check_message = found.message
    return StageStatus.pending


def prepare(step: Callable[..., str], *args: Any) -> str:
    """Run a code stage's prepare step; one that raises is reported, not raised.

    A prepare step talks to publishers, Zotero and slurm. Like :func:`checked`,
    this keeps one candidate's error from ending the batch; the check that follows
    reports the stage as not done.
    """
    try:
        return step(*args)
    except Exception as error:  # noqa: BLE001
        return f"{PREPARE_RAISED}{type(error).__name__}: {error}"[:600]


def reocr_gate(
    run: CandidateRun, config: PipelineConfig, *, stage: StageName
) -> stage_defs.CheckResult:
    """:func:`torchcell.onboarding.reocr.hold` as an audit: ok when nothing holds."""
    return reocr_hold(run, stage) or stage_defs.CheckResult(ok=True, message="")


def reocr_requested(
    run: CandidateRun, stage: StageName, ctx: Context
) -> tuple[bool, str]:
    """Submit the re-OCRs a blocked outcome asks for; one that raises is reported.

    Like :func:`prepare`, it talks to slurm, so its error leaves the stage blocked
    with the reason instead of ending the batch.
    """
    outcome = run.stages[stage].outcome
    if outcome is None:
        return False, "no outcome to read the requests from"
    try:
        return ctx.reocr(run, stage, outcome, ctx.config.ocr)
    except Exception as error:  # noqa: BLE001
        return False, f"re-OCR request raised {type(error).__name__}: {error}"[:600]


def checked(stage: Stage, run: CandidateRun) -> stage_defs.CheckResult:
    """Run the stage's check; a check that raises is a failed check.

    A check reads files a model session wrote, so it can meet anything. Without
    this, one malformed report raised out of the worker thread and ended the
    whole batch's reporting (batch 03, 2026-12-02).
    """
    try:
        return stage.check(run)
    except Exception as error:  # noqa: BLE001
        return stage_defs.CheckResult(
            ok=False, message=f"the check raised {type(error).__name__}: {error}"[:1500]
        )


def audited(
    audit: stage_defs.Audit, run: CandidateRun, config: PipelineConfig
) -> stage_defs.CheckResult:
    """Run a precondition or an audit; one that raises adds no blocker.

    Like :func:`checked`, it reads files a session wrote. A raised error is logged
    as the message and leaves the outcome to the stage's own check, which then
    reports the same file.
    """
    try:
        return audit(run, config)
    except Exception as error:  # noqa: BLE001
        return stage_defs.CheckResult(
            ok=False, message=f"the audit raised {type(error).__name__}: {error}"[:1500]
        )


def advance(
    run: CandidateRun, ctx: Context, *, until: StageName | None = None
) -> CandidateRun:
    """Run stages in order until one does not pass, or ``until`` has passed.

    A stage that sent an earlier stage back (:func:`send_back`) leaves that stage not
    passed; the pass over the stages then starts again from it. The number of such
    restarts is bounded by ``limits.max_send_backs`` per sending stage.

    One stage runs out of order: when the gate ends blocked on several things and
    its verdict's host gate is one the host stage can act on
    (:func:`torchcell.onboarding.stages.host_can_follow_blocked_gate`), the host
    stage runs once in the same pass. The candidate still stops at the gate; the
    owner is then handed the blockers that are left, with the host question answered.
    """
    again = True
    while again:
        again = False
        earlier: list[StageName] = []
        for stage in stage_defs.STAGES:
            if run.stages[stage.name].status is StageStatus.passed:
                earlier.append(stage.name)
                continue
            status = run_stage(run, stage, ctx)
            if (
                stage.name is StageName.gate
                and status is StageStatus.blocked
                and until is not StageName.gate
                and stage_defs.host_can_follow_blocked_gate(run)
            ):
                run_stage(run, stage_defs.stage_named(StageName.host), ctx)
            again = any(
                run.stages[name].status is not StageStatus.passed for name in earlier
            )
            if again or status is not StageStatus.passed or stage.name == until:
                break
            earlier.append(stage.name)
    return run


def advance_locked(
    slug: str, ctx: Context, *, until: StageName | None = None
) -> CandidateRun | None:
    """Advance one candidate unless another process holds it.

    A per-candidate file lock makes it safe to run several pipeline processes
    over overlapping batches: the second one skips a candidate that is in
    flight elsewhere and returns None.
    """
    lock = run_dir(slug) / "run.lock"
    with lock.open("w") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return None
        return advance(load_run(slug), ctx, until=until)


def resolve_host_locked(slug: str, ctx: Context) -> CandidateRun | None:
    """Run the host stage alone for one candidate, wherever the candidate stands.

    For a candidate whose gate ended blocked before the host stage existed, or whose
    host stage a person wants run again (a source was added to the mirror, a genome
    was deposited): a host stage that ended blocked or failed is reopened with a
    fresh session. Holds the same lock as :func:`advance_locked`; returns None when
    another process holds the candidate.
    """
    lock = run_dir(slug) / "run.lock"
    with lock.open("w") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return None
        run = load_run(slug)
        record = run.stages[StageName.host]
        if record.status in (StageStatus.blocked, StageStatus.failed):
            record.status = StageStatus.pending
            record.attempts = 0
            record.session_id = None
            record.reopened_at = now()
        if record.status is not StageStatus.passed:
            run_stage(run, stage_defs.stage_named(StageName.host), ctx)
        return run


def ground_worktree(
    worktree: Path,
    config: PipelineConfig,
    *,
    compare_only: bool,
    open_prs: bool = True,
    runner: Runner = run_claude,
    schema_texts: Callable[[], list[OpenSchema]] = open_schema_texts,
    schema_records: Callable[[], list[OpenRecord]] = open_schema_records,
    accounts: AccountPool | None = None,
    comparison_json: Path | None = None,
) -> tuple[str, int]:
    """Ground one branch's schema additions outside a batch; ``(text, exit status)``.

    The same comparison and, unless ``compare_only``, the same review session on the
    pinned model as the schema stage, for a branch with no state record (an open
    pull request that predates the stage). The grounding record is written into the
    worktree and left uncommitted for the person who ran this. Status 1 means the
    session returned no result or the record does not hold.
    """
    branch = grounding.git(worktree, "rev-parse", "--abbrev-ref", "HEAD").strip()
    texts = [o for o in (schema_texts() if open_prs else []) if o.branch != branch]
    comparison = grounding.compare_worktree(
        worktree, {f"#{o.pr}": o.text for o in texts}
    )
    tables = grounding.render_tables(comparison)
    if comparison_json is not None:
        comparison_json.parent.mkdir(parents=True, exist_ok=True)
        comparison_json.write_text(comparison.model_dump_json(indent=2) + "\n")
    if compare_only or not comparison.symbols:
        return tables, 0
    relpath = grounding.existing_grounding(worktree) or grounding.grounding_relpath(
        branch, grounding.added_record_names(worktree)
    )
    path = worktree / relpath
    lean = config.lean(StageName.schema)
    system = stage_defs.system_prompt(lean=lean)
    prompt = (
        f"# Branch\n\nBranch `{branch}`; worktree (your working directory): "
        f"`{worktree}`.\n\n"
        + stage_defs.pinned(stage_defs.PROMPTS / "schema.md").format(
            worktree=worktree,
            open_schema_changes=textwrap.indent(
                digest(schema_records() if open_prs else [], exclude_branch=branch)
                or "none",
                "   ",
            ),
        )
        + stage_defs.grounding_material(comparison, grounding.schema_diff(worktree))
    )
    pool = accounts or (
        AccountPool(config.accounts, poll_account) if config.accounts else None
    )
    account = pool.pick() if pool else config.account
    if pool and account is None:
        return tables + "\nevery subscription account is at its usage cap\n", 1
    commit, dirty = git_head(PIPELINE_CHECKOUT)
    transcript = state_root() / "schema-grounding" / path.stem / f"{now()}.jsonl"
    model = config.model_for(StageName.schema)
    try:
        claude = runner(
            prompt,
            cwd=worktree,
            schema=StageOutcome.model_json_schema(),
            system_prompt=system,
            max_turns=config.max_turns[StageName.schema],
            transcript=transcript,
            credential=config.credential,
            account=account,
            model=model,
            resume=None,
            lean=lean,
        )
    finally:
        if pool and account:
            pool.release(account)
    used = (
        pool.observe(account, claude.rate_limit_info).utilization
        if pool and account and claude.rate_limit_info
        else None
    )
    append_event(
        new_event(
            f"{now()}-{commit[:8]}", path.stem, StageName.schema, "session"
        ).model_copy(
            update={
                "status": claude.subtype,
                "model": model,
                "session_id": claude.session_id or "",
                "turns": claude.num_turns,
                "api_calls": claude.api_calls,
                "lean": lean,
                "account": account or "",
                "account_used": used,
                "cost_usd": claude.cost_usd,
                "input_tokens": claude.input_tokens,
                "output_tokens": claude.output_tokens,
                "cache_read_tokens": claude.cache_read_tokens,
                "cache_write_tokens": claude.cache_write_tokens,
                "duration_s": claude.duration_s,
                "pipeline_commit": commit,
                "pipeline_dirty": dirty,
                "prompt_sha256": sha256_text(system + prompt),
                "transcript": str(transcript),
            }
        )
    )
    if claude.structured is None:
        return (
            tables + f"\nthe session ended without a result ({claude.subtype}): "
            f"{claude.result_text[:400]}\n",
            1,
        )
    outcome = StageOutcome.model_validate(claude.structured)
    record = grounding.build_record(
        comparison,
        outcome.schema_decisions,
        previous=grounding.load_record(path) if path.exists() else None,
        schema_change_records=grounding.added_record_names(worktree),
        review_model=model,
        session_id=claude.session_id or "",
        written_at=now(),
    )
    grounding.write_record(record, path)
    main = grounding.parse_schema(
        grounding.git(worktree, "show", f"origin/main:{grounding.SCHEMA_RELPATH}")
    )
    known = grounding.known_names(main) | {
        n.neighbor for s in record.symbols for n in s.neighbors
    }
    problems = grounding.decision_problems(
        record, [s.added for s in comparison.symbols], known
    )
    text = tables + "\n" + grounding.render_summary(record, relpath)
    text += f"\nwrote {path} (not committed)\n"
    text += "".join(f"problem: {p}\n" for p in problems)
    return text, 1 if problems else 0


def recapture_supplements(
    slug: str, ctx: Context, *, capture: Callable[..., str] = ensure_supplements
) -> str | None:
    """Capture one candidate's supplements again, outside a batch.

    For after a person deposits a supplement by hand: the new record (``present``)
    clears the issue's ``needs-manual-download`` tag at the next sync. Holds the
    same lock as :func:`advance_locked`; returns None when another process holds
    the candidate.
    """
    lock = run_dir(slug) / "run.lock"
    with lock.open("w") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return None
        run = load_run(slug)
        said = capture(run, ctx.config.ocr, root=stage_defs.mirror_root(), force=True)
        save_run(run)
        return said or "paper not mirrored with its OCR text yet"


def run_batch(
    slugs: list[str],
    ctx: Context,
    *,
    until: StageName | None = None,
    hours: float = 12.0,
    poll_s: float = 60.0,
    recheck_s: float = 600.0,
    report: Callable[[CandidateRun], None] = lambda run: None,
    clock: Callable[[], float] = time.monotonic,
) -> None:
    """Keep every worker busy until the batch is finished or ``hours`` pass.

    Every ``poll_s`` seconds each candidate that is not in flight and is
    resumable is submitted to the pool, so a candidate whose paper arrives in
    the mirror starts while others are still running. A candidate is not
    resubmitted within ``recheck_s`` of its last return, which bounds how often
    a still-unmirrored paper is rechecked. Returns when nothing is in flight
    and nothing is resumable, or at the deadline once in-flight work ends.
    """
    deadline = clock() + hours * 3600
    in_flight: dict[str, Future[CandidateRun | None]] = {}
    returned_at: dict[str, float] = {}
    with ThreadPoolExecutor(max_workers=ctx.config.limits.concurrency) as pool:
        while True:
            for slug, future in list(in_flight.items()):
                if future.done():
                    del in_flight[slug]
                    returned_at[slug] = clock()
                    run = future.result()
                    if run is not None:
                        report(run)
            open_slugs = [
                s for s in slugs if s not in in_flight and resumable(load_run(s))
            ]
            if clock() < deadline:
                for slug in open_slugs:
                    if clock() - returned_at.get(slug, -recheck_s) >= recheck_s:
                        in_flight[slug] = pool.submit(
                            advance_locked, slug, ctx, until=until
                        )
            if not in_flight and (not open_slugs or clock() >= deadline):
                return
            ctx.sleep(poll_s)
