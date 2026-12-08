# torchcell/onboarding/run_ledger.py
# [[torchcell.onboarding.run_ledger]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/onboarding/run_ledger.py
# Test file: tests/torchcell/onboarding/test_run_ledger.py
"""Append-only event ledger of the onboarding pipeline.

Every session, check and stage transition writes one JSON line to
``$DATA_ROOT/torchcell-onboarding/events.jsonl``, stamped with the pipeline's git
commit and the sha256 of the prompt that ran. The ledger is what a run is
monitored and compared by: cost and cache use per stage, where candidates stop,
which check messages recur.
"""

import csv
import hashlib
import statistics
import subprocess
import threading
from collections import Counter
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from torchcell.onboarding.state import (
    CandidateRun,
    InstructionSource,
    StageName,
    now,
    state_root,
)

LEDGER_FILENAME = "events.jsonl"
_LOCK = threading.Lock()

#: ``instruction`` is a stage reopened with an instruction, its source in
#: ``instruction_source``. ``ruling`` is the same event as written before the source
#: was recorded (2026-12-07): every such line was headed as an owner ruling, whoever
#: gave it, so its source is unknown.
EventKind = Literal[
    "session",
    "check",
    "stage_end",
    "rate_limited",
    "no_account",
    "ruling",
    "instruction",
]


class Event(BaseModel):
    """One line of the ledger."""

    time: str
    run_id: str
    slug: str
    stage: str
    kind: EventKind
    status: str = ""
    attempt: int = 0
    model: str = ""
    session_id: str = ""
    turns: int = 0
    api_calls: int = 0
    lean: bool = False
    account: str = ""
    account_used: float | None = None
    cost_usd: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    web_searches: int = 0
    duration_s: float = 0.0
    message: str = ""
    pipeline_commit: str = ""
    pipeline_dirty: bool = False
    prompt_sha256: str = ""
    worktree_head: str = ""
    transcript: str = ""
    instruction_source: InstructionSource | None = None


def sha256_text(text: str) -> str:
    """Hex sha256 of a prompt, so a ledger line names the exact text that ran."""
    return hashlib.sha256(text.encode()).hexdigest()


def git_head(cwd: Path) -> tuple[str, bool]:
    """The checkout's commit and whether its tracked files differ from it."""
    head = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=cwd,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    dirty = subprocess.run(
        ["git", "status", "--porcelain", "--untracked-files=no"],
        cwd=cwd,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    return head, bool(dirty)


def ledger_path() -> Path:
    """The ledger file under the pipeline's state root."""
    return state_root() / LEDGER_FILENAME


def append_event(event: Event) -> None:
    """Append one event; safe across the batch's worker threads."""
    path = ledger_path()
    with _LOCK:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a") as f:
            f.write(event.model_dump_json() + "\n")


def read_events() -> list[Event]:
    """Every event in the ledger, oldest first."""
    path = ledger_path()
    if not path.exists():
        return []
    return [Event.model_validate_json(line) for line in path.read_text().splitlines()]


def new_event(run_id: str, slug: str, stage: str, kind: EventKind) -> Event:
    """An event stamped with the current time."""
    return Event(time=now(), run_id=run_id, slug=slug, stage=stage, kind=kind)


def report(events: list[Event]) -> str:
    """Per-stage totals and the most frequent failed-check messages."""
    sessions = [e for e in events if e.kind == "session"]
    lines = ["stage      sessions  turns   cost_usd  cache_read_share  rate_limited"]
    for stage in dict.fromkeys(e.stage for e in events):
        own = [e for e in sessions if e.stage == stage]
        read = sum(e.cache_read_tokens for e in own)
        total = read + sum(e.cache_write_tokens + e.input_tokens for e in own)
        limited = sum(
            1 for e in events if e.stage == stage and e.kind == "rate_limited"
        )
        lines.append(
            f"{stage:<10} {len(own):>8}  {sum(e.turns for e in own):>5}  "
            f"{sum(e.cost_usd for e in own):>9.2f}  "
            f"{(read / total if total else 0.0):>16.2f}  {limited:>12}"
        )
    ends = Counter((e.stage, e.status) for e in events if e.kind == "stage_end")
    lines.append("")
    lines += [f"{stage} {status}: {n}" for (stage, status), n in sorted(ends.items())]
    failed = Counter(
        (e.stage, e.message.splitlines()[-1] if e.message else "")
        for e in events
        if e.kind == "check" and e.status == "failed"
    )
    lines.append("")
    lines += [
        f"{n}x {stage}: {msg[:110]}" for (stage, msg), n in failed.most_common(10)
    ]
    return "\n".join(lines)


COSTS_FILENAME = "costs.csv"


def cost_rows(runs: list[CandidateRun], events: list[Event]) -> list[dict[str, str]]:
    """One row per candidate: where it ended, what each stage cost, on which models.

    ``outcome`` is ``finished`` when every stage passed, else the stage it stopped
    at and that stage's status. The models and the pipeline commit come from the
    candidate's session events.
    """
    rows = []
    for run in runs:
        slug = run.candidate.slug
        own = [e for e in events if e.slug == slug and e.kind == "session"]
        stop = run.next_stage()
        row = {
            "slug": slug,
            "outcome": "finished"
            if stop is None
            else f"{stop}:{run.stages[stop].status}",
            "total_usd": f"{run.total_cost_usd():.2f}",
            "sessions": str(len(own)),
            "api_calls": str(sum(e.api_calls for e in own)),
            "loader_model": next((e.model for e in own if e.stage == "loader"), ""),
            "pipeline_commits": " ".join(sorted({e.pipeline_commit[:8] for e in own})),
        }
        row.update({f"{n}_usd": f"{run.stages[n].cost_usd:.2f}" for n in StageName})
        rows.append(row)
    return rows


def write_costs(rows: list[dict[str, str]]) -> Path:
    """Write the per-candidate cost table beside the ledger; return its path."""
    path = state_root() / COSTS_FILENAME
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return path


def cost_summary(rows: list[dict[str, str]]) -> str:
    """Mean, median and range of cost per finished dataset, and per stopped one."""
    lines = []
    groups = {
        "finished": [r for r in rows if r["outcome"] == "finished"],
        "stopped": [
            r for r in rows if r["outcome"] != "finished" and float(r["total_usd"])
        ],
    }
    for name, group in groups.items():
        costs = [float(r["total_usd"]) for r in group]
        if not costs:
            continue
        lines.append(
            f"{name}: n={len(costs)} mean=${statistics.mean(costs):.2f} "
            f"median=${statistics.median(costs):.2f} "
            f"min=${min(costs):.2f} max=${max(costs):.2f} total=${sum(costs):.2f}"
        )
    for model in sorted({r["loader_model"] for r in groups["finished"]} - {""}):
        costs = [
            float(r["total_usd"])
            for r in groups["finished"]
            if r["loader_model"] == model
        ]
        lines.append(
            f"  finished, loader on {model}: n={len(costs)} mean=${statistics.mean(costs):.2f}"
        )
    return "\n".join(lines)
