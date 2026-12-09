# torchcell/onboarding/issues.py
# [[torchcell.onboarding.issues]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/onboarding/issues.py
# Test file: tests/torchcell/onboarding/test_issues.py
"""One GitHub tracking issue per dataset, labeled with where it stands.

Each candidate gets an issue titled ``Onboarding: <row name>``. Its labels say
what the dataset needs next (``onboarding:needs-manual-download``,
``onboarding:needs-genome``, ``onboarding:ci-failing``, ...), so the issue list
can be sorted into work queues, and a comment is added each time the status
changes. The status is derived from the run's state record; a comment is posted
only when it differs from the last one posted. A supplement the mirror stage left
for a manual download adds ``needs-manual-download`` whatever stage the run is at,
since the gate goes on without it.
"""

import json
import subprocess
from collections.abc import Callable

from pydantic import BaseModel

from torchcell.onboarding.run_ledger import sha256_text
from torchcell.onboarding.state import (
    CandidateRun,
    InstructionSource,
    StageName,
    StageStatus,
    StatusTag,
    save_run,
)

LABEL = "onboarding"
LABEL_COLOR = "5319e7"
Gh = Callable[[list[str]], str]


class Status(BaseModel):
    """Where one dataset stands: its tags and the comment that explains them."""

    tags: list[StatusTag]
    body: str

    def signature(self) -> str:
        """Changes exactly when a new comment is warranted."""
        return sha256_text(self.body)[:16]


def gh(args: list[str]) -> str:
    """Run ``gh`` and return its stdout; a failing call raises."""
    return subprocess.run(
        ["gh", *args], capture_output=True, text=True, check=True
    ).stdout


def label(tag: StatusTag) -> str:
    """The issue label of a status tag."""
    return f"{LABEL}:{tag.value}"


def status_of(run: CandidateRun, ci_states: list[str] | None = None) -> Status:
    """Derive the status from the state record.

    A blocked stage lists every blocker of its outcome, one line each: for the gate
    stage that is every outstanding gate of the verdict ahead of the session's own
    lines (``stages.audit_gate``), so one comment names all the owner must clear.
    ``ci_states`` are the pull request's check states, needed only once every
    stage before ``ci`` has passed. A gate that is blocked on several things still
    has its host stage run (``orchestrator.advance``); the comment then ends with
    what that stage left open, since the gate's own G2 line predates it.
    """
    stage = run.next_stage()
    record = run.stages[stage] if stage else None
    released, stored = run.record_counts()
    tags: list[StatusTag]
    if record is not None and record.status is StageStatus.blocked:
        outcome = record.outcome
        tags = list(dict.fromkeys(outcome.blocker_tags if outcome else [])) or [
            StatusTag.needs_owner_decision
        ]
    elif record is not None and record.status is StageStatus.failed:
        tags = [StatusTag.failed]
    elif stage is None or stage is StageName.ci:
        states = [s.upper() for s in (ci_states or [])]
        if any(s in ("FAILURE", "ERROR", "CANCELLED", "TIMED_OUT") for s in states):
            tags = [StatusTag.ci_failing]
        elif states and all(s in ("SUCCESS", "SKIPPED", "NEUTRAL") for s in states):
            tags = [StatusTag.ready_for_review]
        else:
            tags = [StatusTag.in_progress]
    else:
        tags = [StatusTag.in_progress]
    if released is not None and stored is not None and stored < released:
        tags.append(StatusTag.records_held_out)
    manual_si = run.supplements is not None and run.supplements.needs_manual()
    if manual_si and StatusTag.needs_manual_download not in tags:
        tags.append(StatusTag.needs_manual_download)
    lines = [
        f"**Status:** {', '.join(t.value for t in tags)}",
        f"**Stage:** {stage or 'all stages passed'}"
        + (f" ({record.status})" if record else ""),
    ]
    pr = run.stages[StageName.pr].check_message
    if pr.startswith("PR #"):
        lines.append(f"**Pull request:** {pr.removeprefix('PR ')}")
    if released is not None or stored is not None:
        lines.append(f"**Records:** released {released}, stored {stored}")
    if run.dataset_classes():
        lines.append(f"**Dataset classes:** {', '.join(run.dataset_classes())}")
    lines.append(f"**Pipeline cost so far:** ${run.total_cost_usd():.2f}")
    if manual_si:
        lines.append(f"**Supplementary files:** {run.supplements_note()}")
    if record is not None and record.outcome is not None:
        if record.outcome.blockers:
            lines.append("")
            lines.append("**What it needs:**")
            lines += [f"- {b}" for b in record.outcome.blockers]
        lines += ["", record.outcome.summary]
    elif record is not None and record.check_message:
        lines += ["", "```", record.check_message[-1500:], "```"]
    host = run.stages[StageName.host]
    if stage is StageName.gate and host.outcome is not None:
        # The host stage ran after a blocked gate: what it settled and what it left.
        lines += ["", f"**Host resolution ({host.status}):**"]
        lines += [f"- {b}" for b in host.outcome.blockers] or [
            "- every host the gate named now resolves"
        ]
    return Status(tags=tags, body="\n".join(lines))


def ensure_labels(run_gh: Gh = gh) -> None:
    """Create the tracking label and one label per status tag (idempotent)."""
    for name in [LABEL, *(label(t) for t in StatusTag)]:
        run_gh(["label", "create", name, "--force", "--color", LABEL_COLOR])


def title(run: CandidateRun) -> str:
    """The tracking issue's title."""
    return f"Onboarding: {run.candidate.row_name}"


def find_issue(run: CandidateRun, run_gh: Gh = gh) -> int | None:
    """The existing tracking issue for this dataset, by exact title."""
    found = json.loads(
        run_gh(
            [
                "issue", "list", "--label", LABEL, "--state", "all", "--limit", "500",
                "--json", "number,title",
            ]
        )
    )  # fmt: skip
    return next((i["number"] for i in found if i["title"] == title(run)), None)


def sync_issue(run: CandidateRun, status: Status, run_gh: Gh = gh) -> str:
    """Create or update the dataset's issue; return what was done.

    The issue is created on first sight. Labels are replaced and a comment is
    added only when the status differs from the one last posted.
    """
    if run.issue_status == status.signature():
        return "unchanged"
    wanted = [LABEL, *(label(t) for t in status.tags)]
    if run.issue is None:
        run.issue = find_issue(run, run_gh)
    if run.issue is None:
        url = run_gh(
            [
                "issue", "create", "--title", title(run),
                "--body",
                f"Tracks the automated onboarding of **{run.candidate.row_name}** "
                f"(doi:{run.candidate.doi}, branch `{run.candidate.branch}`). "
                "Status comments are posted by `python -m torchcell.onboarding "
                "issues`.",
                "--label", ",".join(wanted),
            ]
        )  # fmt: skip
        run.issue = int(url.strip().rsplit("/", 1)[1])
        action = "created"
    else:
        stale = [label(t) for t in StatusTag if t not in status.tags]
        run_gh(
            [
                "issue", "edit", str(run.issue),
                "--add-label", ",".join(wanted),
                "--remove-label", ",".join(stale),
            ]
        )  # fmt: skip
        action = "updated"
    run_gh(["issue", "comment", str(run.issue), "--body", status.body])
    run.issue_status = status.signature()
    save_run(run)
    return f"{action} #{run.issue}"


#: The comment header for each instruction source; an operator's instruction is
#: never presented as the owner's ruling.
INSTRUCTION_HEADERS: dict[InstructionSource, str] = {
    "owner": "**Owner ruling**",
    "operator": "**Operator instruction (not an owner ruling)**",
}


def post_instruction(
    run: CandidateRun,
    stage: StageName,
    text: str,
    reset: list[StageName],
    source: InstructionSource,
    run_gh: Gh = gh,
) -> str:
    """Comment a reopening instruction on the dataset's tracking issue.

    The comment is headed by who gave it (:data:`INSTRUCTION_HEADERS`), quotes the
    text verbatim and names the stage it reopened and the stages it reset, so the
    issue keeps the audit trail beside the status comments. The issue's status
    signature is left alone: the next ``issues`` sync posts the status the reopened
    stage now has. Returns what was done.
    """
    if run.issue is None:
        run.issue = find_issue(run, run_gh)
    if run.issue is None:
        return "no tracking issue yet"
    quoted = "\n".join(f"> {line}" if line else ">" for line in text.splitlines())
    what = "ruling" if source == "owner" else "instruction"
    body = (
        f"{INSTRUCTION_HEADERS[source]} for stage `{stage}`:\n\n{quoted}\n\n"
        f"The `{stage}` stage is reopened with this {what} as its instruction"
        + (
            f"; {', '.join(f'`{n}`' for n in reset)} are reset to pending, so the "
            "branch is reworked and its pull request updated."
            if reset
            else "."
        )
    )
    run_gh(["issue", "comment", str(run.issue), "--body", body])
    save_run(run)
    return f"commented on #{run.issue}"
