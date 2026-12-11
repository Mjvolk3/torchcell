# torchcell/onboarding/stages.py
# [[torchcell.onboarding.stages]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/onboarding/stages.py
# Test file: tests/torchcell/onboarding/test_stages.py
"""The stages a candidate passes through, and the check that closes each one.

A stage is either ``code`` (the check alone decides) or ``model`` (a headless
Claude session does the work, then the check decides). The check is always code:
a stage passes because a file exists, a validator exits 0 or a test passes, never
because the model said it finished. Prompts live in ``prompts/<stage>.md`` and are
the place to improve a stage.
"""

import functools
import json
import os
import re
import subprocess
import sys
import textwrap
import time
from collections.abc import Callable
from datetime import date, datetime
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from torchcell.candidates import gates
from torchcell.candidates.verdict import BlockedKind, CandidateVerdict, GateResult
from torchcell.literature.capture import capture_by_doi
from torchcell.literature.zotero import ZoteroLibrary
from torchcell.onboarding import host
from torchcell.onboarding.config import PipelineConfig
from torchcell.onboarding.evidence import (
    lead_blockers,
    load_evidence,
    render,
    unanswered_leads,
    unanswered_message,
)
from torchcell.onboarding.registrar import discover, register, registry_files
from torchcell.onboarding.schema_digest import OpenSchema
from torchcell.onboarding.schema_grounding import (
    GROUNDING_RELPATH,
    SCHEMA_RELPATH,
    Comparison,
    added_record_names,
    added_symbols,
    build_record,
    compare_worktree,
    decision_problems,
    existing_grounding,
    git,
    grounding_relpath,
    known_names,
    load_record,
    loader_instruction,
    owner_questions,
    parse_schema,
    render_summary,
    render_tables,
    replacements,
    schema_diff,
    write_record,
)
from torchcell.onboarding.state import (
    Candidate,
    CandidateRun,
    StageName,
    StageStatus,
    StatusTag,
    now,
    run_dir,
)
from torchcell.onboarding.supplements import check_supplements, key_dir_for_doi
from torchcell.sequence.genome.lookup import ORGANISMS

PROMPTS = Path(__file__).parent / "prompts"
REPO = Path(__file__).parents[2]
PR_TEMPLATE = PROMPTS / "pr_template.md"
SKILL = REPO / ".claude/skills/add-dataset/SKILL.md"


@functools.cache
def pinned(path: Path) -> str:
    """A prompt file's text as it stood when this process first read it."""
    return path.read_text()


def pin_prompts() -> int:
    """Read every prompt file now, so a later edit on disk cannot reach this run.

    A batch runs for hours from a checkout that changes whenever a branch lands.
    A prompt read after such a change can name a field the running code does not
    supply (the batch of 2026-12-04 ended on ``KeyError: 'scratch_dir'``), so a
    batch pins the prompts beside the code it loaded.
    """
    paths = [*sorted(PROMPTS.glob("*.md")), SKILL]
    for path in paths:
        pinned(path)
    return len(paths)


LIBRARY_DIRNAME = "torchcell-library"
RAW_DIRNAME = "torchcell-raw"


class CheckResult(BaseModel):
    """Whether a stage's postcondition holds, with the evidence or the reason.

    ``waiting`` marks a code stage that has not failed but waits on work already
    under way (a slurm OCR job): the stage stays pending, not blocked.

    ``blockers`` and ``tags`` are set only by a stage's ``precondition`` or ``audit``:
    each blocker is one thing the owner must clear, and a result that carries any
    blocks the stage instead of sending the message back into a session.

    ``ask_session`` is set only by an audit: the message goes back into the session
    once before its outcome stands; if the session's next outcome still draws it,
    the blockers are merged as usual.

    ``send_back`` is set only by an audit: the named earlier stage is reopened with
    the message as its instruction, a bounded number of times
    (``limits.max_send_backs``); past the bound the blockers block the stage.
    """

    ok: bool
    message: str
    waiting: bool = False
    blockers: list[str] = Field(default_factory=list)
    tags: list[StatusTag] = Field(default_factory=list)
    ask_session: bool = False
    send_back: StageName | None = None


Check = Callable[[CandidateRun], CheckResult]
Audit = Callable[[CandidateRun, PipelineConfig], CheckResult]


class Stage(BaseModel):
    """One stage: its kind, its turn limit and the check that closes it."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    name: StageName
    kind: Literal["code", "model"]
    max_turns: int
    check: Check
    check_first: bool = False
    check_blocked: bool = Field(
        default=False,
        description="Run the check on a blocked outcome too; a failing check sends "
        "its message back into the session instead of ending the stage blocked.",
    )
    precondition: Audit | None = Field(
        default=None,
        description="Runs before any session; its blockers block the stage unstarted.",
    )
    audit: Audit | None = Field(
        default=None,
        description="Runs on the session's outcome, done or blocked; its blockers are "
        "merged into that outcome and block the stage.",
    )

    def prompt(
        self,
        run: CandidateRun,
        config: PipelineConfig,
        *,
        open_schema: str = "",
        grounding: str = "",
    ) -> str:
        """The candidate header, then this stage's instructions, both filled in.

        ``open_schema`` is the digest of schema symbols other open dataset pull
        requests add (:func:`torchcell.onboarding.schema_digest.digest`), which the
        loader and schema prompts list. ``grounding`` is what code computed about the
        branch's schema additions (:func:`grounding_text`); it ends the prompt.
        """
        c = run.candidate
        sizes = run.store_size_gb()
        fields = {
            "row_name": c.row_name,
            "doi": c.doi,
            "organism": c.organism,
            "slug": c.slug,
            "branch": c.branch,
            "worktree": run.worktree,
            "citation_key": run.citation_key or "",
            "mirror_dir": str(mirror_root() / (run.citation_key or "")),
            "raw_dir": str(raw_root() / (run.citation_key or "")),
            "dataset_classes": ", ".join(run.dataset_classes()),
            "supplements": run.supplements_note(),
            "pipeline_checkout": str(REPO),
            "max_store_gb": f"{config.max_store_gb:g}",
            "store_size_gb": ", ".join(
                f"{cls} {sizes[cls]:g} GB" if cls in sizes else f"{cls} not estimated"
                for cls in run.dataset_classes()
            )
            or "no class named yet",
            "register_step": register_step(run),
            "scratch_dir": str(scratch_dir(c.slug)),
            "open_schema_changes": textwrap.indent(open_schema or "none", "   "),
            **organism_fields(c.organism),
            **(host_fields(run) if self.name is StageName.host else {}),
        }
        text = pinned(PROMPTS / "candidate.md") + "\n"
        text += pinned(PROMPTS / f"{self.name}.md")
        text = text.format(**fields)
        if self.name is StageName.pr:
            text += pinned(PR_TEMPLATE)
        text += grounding
        if self.name is StageName.gate:
            text += render(load_evidence(c.slug))
        return text


class OrganismText(BaseModel):
    """What the stage prompts say differently for yeast and for bacteria."""

    candidate_table: Literal["yeast", "bacteria"] = Field(
        description="The ``--table`` the candidate gate reads the row from."
    )
    host_rules: str = Field(description="The gate prompt's file of host rules.")
    aggregators: str = Field(
        description="Where the evidence sweep looked, as the gate prompt names it."
    )
    raw_example: str = Field(description="A loader whose raw manifest records to copy.")
    raw_pins: str = Field(description="Where the loader stage pins the raw files.")
    register_entries: str = Field(
        description="The register stage's per-dataset entries beyond verification."
    )


ORGANISM_TEXT: dict[str, OrganismText] = {
    "scerevisiae": OrganismText(
        candidate_table="yeast",
        host_rules="gate_hosts_scerevisiae.md",
        aggregators="mirror, the deposits and YeastPhenome",
        raw_example="torchcell/datasets/scerevisiae/hu2007.py",
        raw_pins=", and add the raw pins to the\n   shared raw-pin test.",
        register_entries="Add the raw pins to `_pins_from_constants` in "
        "`tests/torchcell/datasets/scerevisiae/test_raw_pins.py` the same way.",
    ),
    **{
        organism: OrganismText(
            candidate_table="bacteria",
            host_rules="gate_hosts_bacteria.md",
            aggregators="mirror and the deposits (YeastPhenome and SPELL hold "
            "S. cerevisiae screens only, so no aggregator was looked up)",
            raw_example=example,
            raw_pins=". Assert each raw file's pinned sha256 in the loader's\n"
            "   own tests: bacteria have no shared raw-pin test.",
            register_entries="Add one `_case(...)` entry per class to `BACTERIAL` in "
            "`tests/torchcell/adapters/_bacterial_adapter_cases.py` (anywhere in "
            "the list; the registrar moves it), with the phenotype label its "
            "records carry and the shape flags measured on the records, following "
            "an entry of the same family. Add a label constant above the list only "
            "for a phenotype class no entry uses yet.",
        )
        for organism, example in (
            ("ecoli", "torchcell/datasets/ecoli/guzman2018.py"),
            ("pputida", "torchcell/datasets/pputida/royet2025.py"),
        )
    },
}


def organism_fields(organism: str) -> dict[str, str]:
    """The prompt fields that differ by organism, filled in."""
    text = ORGANISM_TEXT[organism]
    return {
        **text.model_dump(exclude={"host_rules"}),
        "host_rules": pinned(PROMPTS / text.host_rules).rstrip("\n"),
    }


def register_command(run: CandidateRun) -> str:
    """The shell command that writes a candidate's shared registry files.

    It runs from the pipeline checkout, which holds the registrar; the registrar
    reads the candidate's files as text and never imports them.
    """
    flags = "".join(f" --dataset-class {c}" for c in run.dataset_classes())
    return (
        f"PYTHONPATH={REPO} {sys.executable} -m torchcell.onboarding register "
        f"--slug {run.candidate.slug} --worktree {run.worktree} "
        f"--organism {run.candidate.organism}{flags}"
    )


def register_step(run: CandidateRun) -> str:
    """The register prompt's step for the shared registry files."""
    files = ", ".join(f"`{f}`" for f in registry_files(run.candidate.organism))
    return (
        f"Run the registrar, which writes the shared registry files ({files}: the "
        "exports, the adapter map, the pins and counts of the shared tests) and "
        "moves the entries you wrote in step 2 to their canonical place:\n\n"
        f"   ```\n   {register_command(run)}\n   ```\n\n"
        "   Never edit those files by hand; rerun the command whenever you change an "
        "entry you wrote in step 2."
    )


def system_prompt(*, lean: bool = False) -> str:
    """The rules and the lessons, identical for every candidate and every stage.

    Nothing candidate-specific may enter this text: it is the part of every
    session's prompt that is shared, which is what lets it be served from cache.
    A lean session does not load CLAUDE.md, so it also gets the short project
    brief that stands in for it.
    """
    parts = ["rules.md", "lessons.md"] + (["project.md"] if lean else [])
    text = "\n".join(pinned(PROMPTS / name) for name in parts)
    return text + "\n" + skill_text()


def skill_text() -> str:
    """The body of the project's ``add-dataset`` skill, without its frontmatter.

    The skill is where dataset know-how is kept for interactive work; reading it
    here means the pipeline follows the same text, and an edit to the skill
    reaches the next run.
    """
    body = pinned(SKILL)
    return body.split("---", 2)[2].lstrip()


def mirror_root() -> Path:
    """The literature mirror under ``$DATA_ROOT``."""
    return Path(os.environ["DATA_ROOT"]) / LIBRARY_DIRNAME


def raw_root() -> Path:
    """The raw-data mirror under ``$DATA_ROOT``."""
    return Path(os.environ["DATA_ROOT"]) / RAW_DIRNAME


def in_worktree(run: CandidateRun, cmd: list[str]) -> subprocess.CompletedProcess[str]:
    """Run a command in the candidate's worktree with that checkout importable."""
    env = dict(os.environ)
    env["PYTHONPATH"] = run.worktree
    return subprocess.run(
        cmd, cwd=run.worktree, env=env, capture_output=True, text=True
    )


def scratch_dir(slug: str) -> Path:
    """One candidate's scratch directory, on the data disk.

    Trial builds and downloads go here, never under ``/tmp``: that is the 70 GB
    root disk, and filling it stops slurm for every user of the machine (the rerun
    of 2026-12-04 lost four builds that way).
    """
    return Path(os.environ["DATA_ROOT"]) / "tmp" / "torchcell-onboarding" / slug


SCHEMA_RECORDS = "database/schema_changes/*.json"
_PR_UNSET = re.compile(r'"pr":\s*null')
DRAFT_BODY = (
    "Draft opened by the onboarding pipeline so that the branch's schema-change "
    "record can name its pull request; the pr stage writes the body."
)


def unnamed_schema_records(run: CandidateRun) -> list[Path]:
    """Schema-change records the branch adds that do not name a pull request yet."""
    added = in_worktree(
        run,
        [
            "git", "diff", "--name-only", "--diff-filter=A", "origin/main...HEAD",
            "--", SCHEMA_RECORDS,
        ],
    ).stdout.split()  # fmt: skip
    paths = [Path(run.worktree) / name for name in added]
    return [p for p in paths if _PR_UNSET.search(p.read_text())]


def pull_request_number(run: CandidateRun, *, draft_title: str) -> int:
    """The branch's open pull request, opened as a draft when there is none."""
    branch = run.candidate.branch
    found = json.loads(
        in_worktree(
            run,
            ["gh", "pr", "list", "--head", branch, "--state", "open", "--json", "number"],
        ).stdout
        or "[]"
    )  # fmt: skip
    if found:
        return int(found[0]["number"])
    pushed = in_worktree(run, ["git", "push", "--set-upstream", "origin", branch])
    if pushed.returncode != 0:
        raise RuntimeError(f"git push failed: {tail(pushed.stderr, 5)}")
    created = in_worktree(
        run,
        [
            "gh", "pr", "create", "--draft", "--base", "main", "--head", branch,
            "--title", draft_title, "--body", DRAFT_BODY,
        ],
    )  # fmt: skip
    if created.returncode != 0:
        raise RuntimeError(f"gh pr create failed: {tail(created.stderr, 5)}")
    return int(created.stdout.strip().rsplit("/", 1)[-1])


def name_schema_record_pr(run: CandidateRun) -> str:
    """Give every new schema-change record its pull request number; say what was done.

    The record test fails a record whose ``pr`` is unset, and it runs with the
    registry tests, long before the pr stage. So a branch that ships a record gets
    its pull request here, as a draft, and the pr stage fills in the body.
    """
    records = unnamed_schema_records(run)
    if not records:
        return ""
    number = pull_request_number(
        run, draft_title=f"feat({run.candidate.slug}): {run.candidate.row_name}"
    )
    for path in records:
        path.write_text(_PR_UNSET.sub(f'"pr": {number}', path.read_text()))
    names = [str(p.relative_to(run.worktree)) for p in records]
    committed = in_worktree(
        run,
        [
            "git", "commit", "-m",
            f"chore(schema): schema-change record names pull request #{number}",
            "--", *names,
        ],
    )  # fmt: skip
    if committed.returncode != 0:
        raise RuntimeError(
            f"commit failed: {tail(committed.stdout + committed.stderr)}"
        )
    return f"schema-change record names draft PR #{number}"


def tail(text: str, lines: int = 25) -> str:
    """The last lines of a command's output, for a check message."""
    return "\n".join(text.strip().splitlines()[-lines:])


#: How a check runs pytest. The warnings summary is off: ``PydanticDeprecatedSince20``
#: lines filled the last 25 lines of every register failure and pushed the failing
#: test's name out of the message. ``-rfE`` prints one summary line per failure and
#: error, which :func:`pytest_message` puts first.
PYTEST = ("-m", "pytest", "-x", "-q", "--disable-warnings", "-rfE")


def pytest_message(output: str, lines: int = 25) -> str:
    """A pytest run's ``FAILED`` and ``ERROR`` lines first, then its last lines."""
    rows = output.strip().splitlines()
    failed = [r for r in rows if r.startswith(("FAILED ", "ERROR "))]
    rest = [r for r in rows if r not in failed]
    return "\n".join([*failed, *rest[-lines:]])


def check_mirror(run: CandidateRun) -> CheckResult:
    """The paper and its supplements are in the mirror with their OCR text.

    Records the citation key. The supplement half is
    :func:`~torchcell.onboarding.supplements.check_supplements`: a supplement left
    for a manual download passes, with the note the prompts and the issue carry.
    """
    doi = run.candidate.doi.lower()
    key_dir = key_dir_for_doi(mirror_root(), doi)
    if key_dir is None:
        return CheckResult(
            ok=False,
            message=f"doi {doi} is not in the mirror; capture it with "
            "scripts/lit_sync.py --no-personal --collection database",
        )
    run.citation_key = key_dir.name
    if not (key_dir / "paper.md").exists():
        return CheckResult(
            ok=False, message=f"{run.citation_key} is mirrored without paper.md (OCR)"
        )
    si = check_supplements(run, key_dir)
    return CheckResult(
        ok=si.ok,
        waiting=si.waiting,
        message=f"mirrored as {run.citation_key}; {si.message}",
    )


def mirrored_dois() -> set[str]:
    """Lower-cased DOIs of every mirror key that has its OCR text."""
    found = set()
    for manifest in mirror_root().glob("*/manifest.json"):
        doi = str(json.loads(manifest.read_text()).get("doi") or "").lower()
        if doi and (manifest.parent / "paper.md").exists():
            found.add(doi)
    return found


def capture_missing(
    candidates: list[Candidate], lib: ZoteroLibrary
) -> list[tuple[str, str]]:
    """Capture and OCR each candidate's paper that the mirror lacks.

    The nightly sync takes a fixed number of papers per collection in no useful
    order, so a batch captures its own. Returns ``(slug, outcome)`` per candidate
    it tried; a paper that fails (no PDF attached, OCR error) is reported with
    the error and the rest continue, because one unreadable PDF must not hold
    back the batch.
    """
    have = mirrored_dois()
    outcomes = []
    for c in candidates:
        if c.doi.lower() in have:
            continue
        try:
            path = capture_by_doi(lib, c.doi, do_ocr=True)
            outcomes.append((c.slug, f"captured {path.name}"))
        except Exception as error:  # noqa: BLE001
            outcomes.append((c.slug, f"failed: {type(error).__name__}: {error}"))
        print(f"{outcomes[-1][0]}: {outcomes[-1][1]}", flush=True)
    return outcomes


#: The code and the prompt that decide a verdict. A verdict made by a tree without the
#: latest change to them on ``origin/main`` was made by a gate that no longer runs:
#: 18 of 27 host-gate verdicts predated a host fix, and two reopened sessions
#: returned their old verdict without running the gate (investigation 2026-12-07).
GATE_CODE = ("torchcell/candidates", "torchcell/onboarding/prompts/gate.md")
RERUN_GATE = (
    "run `python -m torchcell.candidates gate ... --write` again (every flag the "
    "gates need) and commit the verdict. A gate session writes its verdict this way "
    "whether it returns done or blocked, and never returns an earlier verdict."
)


def latest_gate_change(run: CandidateRun) -> str:
    """The newest commit on ``origin/main`` that touched :data:`GATE_CODE`."""
    proc = in_worktree(
        run, ["git", "log", "-1", "--format=%H", "origin/main", "--", *GATE_CODE]
    )
    if proc.returncode != 0 or not proc.stdout.strip():
        raise RuntimeError(f"git log origin/main failed: {tail(proc.stderr, 5)}")
    return proc.stdout.strip()


def contains(run: CandidateRun, ancestor: str, commit: str) -> bool:
    """Whether ``commit`` has ``ancestor`` in its history (or is it)."""
    proc = in_worktree(run, ["git", "merge-base", "--is-ancestor", ancestor, commit])
    if proc.returncode not in (0, 1):
        raise RuntimeError(
            f"git merge-base {ancestor[:9]} {commit[:9]}: {tail(proc.stderr, 5)}"
        )
    return proc.returncode == 0


def stale_verdict(run: CandidateRun, verdict: CandidateVerdict) -> str:
    """Why the committed verdict is not the current gate's output; empty when it is.

    The freshness rule: the verdict's ``torchcell_commit`` (the tree the gates read)
    must contain the latest commit on ``origin/main`` that changed the gate code or
    the gate prompt, and so must the worktree. Ancestry of the worktree's HEAD is
    not asked: a rebase rewrites the commit a verdict names without changing the
    code that made it. ``decided_at`` is a date, too coarse to order a verdict and
    a fix made the same day (Sadhu 2016: verdict at 14:52, host fix at 17:11).
    A stage reopened by a person also needs a verdict file written after the
    reopening, since what changed may be outside the code (a deposited file).
    """
    latest = latest_gate_change(run)
    if not contains(run, latest, "HEAD"):
        return (
            f"the worktree lacks {latest[:9]}, the latest change to the gate on "
            "origin/main: rebase the branch onto origin/main, then " + RERUN_GATE
        )
    if not contains(run, latest, verdict.torchcell_commit):
        return (
            f"the verdict was made at {verdict.torchcell_commit[:9]} "
            f"({verdict.decided_at}), before {latest[:9]} changed the gate: "
            + RERUN_GATE
        )
    reopened = run.stages[StageName.gate].reopened_at
    written = verdict_path(run).stat().st_mtime
    if reopened and written < datetime.fromisoformat(reopened).timestamp():
        return (
            f"the gate stage was reopened at {reopened} and the verdict file was not "
            "written since: " + RERUN_GATE
        )
    return ""


def check_gate(run: CandidateRun) -> CheckResult:
    """A verdict for the citation key is committed, validates and is current.

    Runs on a ``blocked`` outcome as well as on ``done`` (``check_blocked``), so a
    gate session cannot return without a verdict the current gate wrote.
    """
    verdict = verdict_path(run)
    if not verdict.exists():
        return CheckResult(ok=False, message=f"no verdict at {verdict}; " + RERUN_GATE)
    proc = in_worktree(
        run, [sys.executable, "-m", "torchcell.candidates", "validate", str(verdict)]
    )
    if proc.returncode != 0:
        return CheckResult(ok=False, message=tail(proc.stdout + proc.stderr))
    stale = stale_verdict(
        run, CandidateVerdict.model_validate_json(verdict.read_text())
    )
    if stale:
        return CheckResult(ok=False, message=stale)
    return CheckResult(ok=True, message=tail(proc.stdout) or "validated")


#: The tag a blocked gate carries, by why it is blocked.
BLOCKED_KIND_TAG: dict[BlockedKind, StatusTag] = {
    "wall": StatusTag.needs_manual_download,
    "provision": StatusTag.needs_genome,
    "ingest": StatusTag.needs_genome,
    "annotation": StatusTag.needs_annotation,
    "unfiled_gap": StatusTag.needs_schema_change,
    "deposit": StatusTag.needs_owner_decision,
}


def gate_tag(gate: GateResult) -> StatusTag:
    """The issue tag for one outstanding gate (fail, blocked or unmeasured).

    A duplicate-content G4 is ``duplicate-content``; a blocked gate is tagged by its
    kind; a G3 with nothing inventoried waits on a deposit not yet mirrored. Every
    other refusal (no host named, a transcription, drift) and every other unmeasured
    gate is the owner's call.
    """
    if gate.blocked_kind is not None:
        return BLOCKED_KIND_TAG[gate.blocked_kind]
    if gate.gate == "G4" and gate.outcome == "fail":
        return StatusTag.duplicate_content
    if gate.gate == "G3" and gate.outcome == "unmeasured":
        return StatusTag.needs_upstream_data
    return StatusTag.needs_owner_decision


def verdict_path(run: CandidateRun) -> Path:
    """Where the gate stage commits the candidate's verdict."""
    return Path(run.worktree) / "database" / "candidates" / f"{run.citation_key}.json"


def audit_gate(run: CandidateRun, config: PipelineConfig) -> CheckResult:
    """One blocker line per outstanding gate of the committed verdict.

    The session's own blockers are prose and may stop at the first gate; these lines
    come from the verdict itself, so the tracking issue lists every gate the owner
    must clear, whatever the session reported. A verdict that is not admissible
    blocks the stage even when the session returned ``done``. Without a verdict there
    is nothing to add: ``check_gate`` refuses a ``done`` that wrote none.

    Two cases are not a block. A verdict whose G2 is open only because a named host
    has no assembly set: the host stage, which comes next, resolves the name or looks
    the genome up, and blocks there with what is left. And a verdict whose G3 is
    unmeasured. The inventory reads the mirror, and a release that lives in a public deposit
    (GEO, PRIDE, a repository) reaches the mirror in the raw stage, which comes
    next and re-runs the gate. Blocking here would stop the very stage that makes
    G3 measurable (Jakobson 2025 and Deutschbauer 2005, campaign of 2026-12-06).
    """
    path = verdict_path(run)
    if not path.exists():
        return CheckResult(ok=True, message=f"no verdict at {path}")
    verdict = CandidateVerdict.model_validate_json(path.read_text())
    outstanding = verdict.outstanding
    later = {"G3": "G3 waits on the raw stage", "G2": "G2 goes to the host stage"}
    waits = [
        g
        for g in outstanding
        if (g.gate == "G3" and g.outcome == "unmeasured")
        or (g.gate == "G2" and host.deferrable(verdict))
    ]
    if outstanding and len(waits) == len(outstanding):
        return CheckResult(
            ok=True,
            message=f"verdict {verdict.outcome}: "
            + "; ".join(f"{later[g.gate]} ({g.reason})" for g in waits),
        )
    lines = []
    for g in outstanding:
        kind = f":{g.blocked_kind}" if g.blocked_kind else ""
        lines.append(f"{g.gate} {g.outcome}{kind}: {g.reason}")
    return CheckResult(
        ok=not outstanding,
        message=f"verdict {verdict.outcome}" + "".join(f"\n{line}" for line in lines),
        blockers=lines,
        tags=list(dict.fromkeys(gate_tag(g) for g in outstanding)),
    )


# --------------------------------------------------------------------------- #
# The host stage: a strain name the host gate cannot place is resolved, and a
# reference with no genome in the tier is looked up by name, before anything blocks
# --------------------------------------------------------------------------- #
HOST_RECORD_FILENAME = "host_resolution.json"
HOST_TABLE_RELPATH = "torchcell/candidates/host_table.py"


def host_record_path(slug: str) -> Path:
    """Where a candidate's host stage record is copied (runtime state, for reports)."""
    return run_dir(slug) / HOST_RECORD_FILENAME


def host_fields(run: CandidateRun) -> dict[str, str]:
    """What the host prompt says about this candidate: the open names and the table."""
    worktree = Path(run.worktree)
    verdict = host.read_verdict(worktree, str(run.citation_key))
    label = ORGANISMS[run.candidate.organism].label
    open_hosts = host.unresolved_hosts(verdict)
    names = "\n".join(f"- `{h.name}`" for h in open_hosts) or (
        "- (the gate was given no host it could not place: find the host strains "
        "the paper names, as the gate's host rules define a host)"
    )
    lines = []
    for token in host.worktree_tokens(worktree):
        if token.organism != label:
            continue
        if token.reference is not None:
            lines.append(f"- `{token.name}`: already resolved to `{token.reference}`")
        elif token.assembly_set is None:
            public = "" if token.public_assembly else ", no public genome exists"
            lines.append(f"- `{token.name}`: no assembly set in the tier{public}")
        elif token.assembly_set in gates.DERIVED_ANNOTATION_ASSEMBLY_SETS:
            lines.append(
                f"- `{token.name}`: assembly set `{token.assembly_set}` (its gene "
                "annotation is derived, lifted from S288C, not released)"
            )
        else:
            lines.append(f"- `{token.name}`: assembly set `{token.assembly_set}`")
    return {
        "host_g2": host.g2_line(verdict),
        "host_names": names,
        "host_references": "\n".join(lines),
    }


def host_gate_tag(verdict: CandidateVerdict) -> StatusTag:
    """The tag of a G2 the host stage hands to the owner as it stands."""
    return gate_tag(verdict.gate("G2"))


def host_precondition(run: CandidateRun, config: PipelineConfig) -> CheckResult:
    """What code settles before any session: the re-evaluation, and what no reading moves.

    The stage needs the gate's verdict and a branch that holds the host table. An
    open G2 is then re-evaluated by code against the branch's current host table
    (``candidates rehost``), because a name the table has learned since the verdict
    was written resolves with no session at all; a verdict the re-evaluation changes
    is committed. A G2 that is still open with no name left to establish
    (:func:`torchcell.onboarding.host.needs_session`) blocks here with its line, so
    no session is spent on a four-parent mosaic or a set no genome class reads.
    """
    path = verdict_path(run)
    if run.citation_key is None:
        return CheckResult(
            ok=False,
            message="no citation key",
            blockers=[
                "the candidate has no citation key, so no verdict can be read: the "
                "mirror stage sets the key and the gate stage writes the verdict"
            ],
            tags=[StatusTag.needs_owner_decision],
        )
    if not path.exists():
        c = run.candidate
        command = host.gate_command(
            ORGANISM_TEXT[c.organism].candidate_table, c.row_name, run.citation_key
        )
        return CheckResult(
            ok=False,
            message=f"no verdict at {path}",
            blockers=[
                f"no committed verdict at {host.VERDICTS_RELPATH}/"
                f"{run.citation_key}.json on {c.branch}: the host stage reads G2 "
                "from the verdict and has no other input. The gate stage writes "
                f"it; by hand, in the worktree {run.worktree}: `{command}`, then "
                "commit that file"
            ],
            tags=[StatusTag.needs_owner_decision],
        )
    worktree, key = Path(run.worktree), run.citation_key
    if not (worktree / HOST_TABLE_RELPATH).exists():
        return CheckResult(
            ok=False,
            message="the branch predates the host stage",
            blockers=[
                f"the branch has no {HOST_TABLE_RELPATH}: it was cut before the host "
                "stage; rebase it onto origin/main and retry"
            ],
            tags=[StatusTag.needs_owner_decision],
        )
    verdict = host.read_verdict(worktree, key)
    if verdict.gate("G2").outcome not in host.OUTSTANDING:
        # A passing G2 is never re-evaluated: there is nothing for the stage to do.
        return CheckResult(ok=True, message=host.g2_line(verdict))
    after = host.rehost(worktree, key)
    # A no-op when the re-evaluation left the verdict file as it was.
    host.commit(
        worktree,
        [f"{host.VERDICTS_RELPATH}/{key}.json"],
        "chore(hosts): G2 re-evaluated against the current host table",
    )
    line = host.g2_line(after)
    if after.gate("G2").outcome not in ("fail", "blocked") or host.needs_session(after):
        return CheckResult(ok=True, message=f"re-evaluated: {line}")
    return CheckResult(
        ok=False,
        message=f"re-evaluated: {line}",
        blockers=[line],
        tags=[host_gate_tag(after)],
    )


def check_host(run: CandidateRun) -> CheckResult:
    """The committed verdict's host gate (G2) is not outstanding."""
    verdict = host.read_verdict(Path(run.worktree), str(run.citation_key))
    return CheckResult(
        ok=verdict.gate("G2").outcome not in ("fail", "blocked"),
        message=host.g2_line(verdict),
    )


def host_summary(record: host.HostStageRecord) -> str:
    """One line per host of a stage record: the name, what it resolved to, the genome."""
    lines = [f"before: {record.g2_before}", f"after:  {record.g2_after}"]
    for h in record.hosts:
        line = f"{h.written_name}: {h.outcome}"
        if h.reference is not None:
            edits = f" plus {', '.join(h.edits)}" if h.edits else ""
            line += f" ({h.reference}{edits}; set {h.assembly_set or 'none'})"
        if h.placed_by is not None:
            line += f"; placed by the host table ({h.placed_by})"
        if h.species is not None:
            line += f"; species {h.species}"
        if not h.name_verified:
            line += "; not given to the gate (no verified quote writes the name)"
        if h.genome is not None:
            line += f"; genome {h.genome.outcome}"
        lines.append(line)
        lines += [f"  problem: {p}" for p in h.problems]
    return "\n".join(lines)


def audit_host(run: CandidateRun, config: PipelineConfig) -> CheckResult:
    """Carry out the session's strain resolutions in code, then say what is left.

    :func:`torchcell.onboarding.host.resolve` verifies each resolution against the
    mirror, looks up and deposits the genomes the verified ones need, writes the rows
    and re-evaluates G2. Whatever is still open is one blocker each for the owner. A
    resolution code could not verify (a quote that is not in its file, a reference no
    quote names) goes back to the session once, with the problems, before it stands
    as ``undetermined``.
    """
    stage = run.stages[StageName.host]
    if stage.outcome is None:
        return CheckResult(ok=True, message="no outcome to read resolutions from")
    slug = run.candidate.slug
    record = host.resolve(
        run,
        stage.outcome.host_resolutions,
        organism=ORGANISMS[run.candidate.organism],
        library_root=mirror_root(),
        data_root=os.environ["DATA_ROOT"],
        staging_root=scratch_dir(slug) / "genomes",
        today=date.today().isoformat(),
        session_id=stage.session_id or "",
        model=config.model_for(StageName.host),
    )
    path = host_record_path(slug)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(record.model_dump_json(indent=2) + "\n")
    after = host.read_verdict(Path(run.worktree), str(run.citation_key))
    left = host.blockers(record, after)
    return CheckResult(
        ok=not left,
        message=host_summary(record),
        blockers=[line for line, _ in left],
        tags=list(dict.fromkeys(tag for _, tag in left)),
        ask_session=any(h.problems for h in record.hosts),
    )


def host_outcomes(slugs: list[str]) -> str:
    """Counts over every saved host stage record: strain outcomes, genome outcomes.

    The ``report`` command's host section. A candidate whose host stage never ran a
    session (G2 passed, or the table already resolved it) has no record and is not
    counted.
    """
    strains: dict[str, int] = {}
    genomes: dict[str, int] = {}
    records = 0
    for slug in slugs:
        path = host_record_path(slug)
        if not path.exists():
            continue
        records += 1
        for h in host.HostStageRecord.model_validate_json(path.read_text()).hosts:
            strains[h.outcome] = strains.get(h.outcome, 0) + 1
            if h.genome is not None:
                genomes[h.genome.outcome] = genomes.get(h.genome.outcome, 0) + 1
    lines = [f"host resolution: {records} candidates with a record"]
    lines += [f"  strain {name}: {n}" for name, n in sorted(strains.items())]
    lines += [f"  genome {name}: {n}" for name, n in sorted(genomes.items())]
    return "\n".join(lines)


def host_can_follow_blocked_gate(run: CandidateRun) -> bool:
    """Whether the host stage should run although the gate stage ended blocked.

    A gate blocked on several things at once still has its host question answered in
    the same pass, so the owner is handed what is truly left: the stage runs when it
    has not run yet and the committed verdict's G2 is one it can act on.
    """
    if run.stages[StageName.host].status is not StageStatus.pending:
        return False
    path = verdict_path(run)
    if run.citation_key is None or not path.exists():
        return False
    return host.actionable(CandidateVerdict.model_validate_json(path.read_text()))


def audit_gate_leads(run: CandidateRun, config: PipelineConfig) -> CheckResult:
    """:func:`audit_gate`, then the evidence-sweep leads a no-data block leaves open.

    A ``blocked`` outcome tagged ``no-per-record-data`` must name every lead of the
    candidate's sweep (:mod:`torchcell.onboarding.evidence`) in its blockers. One
    that does not is sent back to the session with the open leads; if the session
    answers again without naming them, they join the blockers for the owner. With
    no sweep recorded there is nothing to hold the outcome to.
    """
    found = audit_gate(run, config)
    sweep = load_evidence(run.candidate.slug)
    outcome = run.stages[StageName.gate].outcome
    if sweep is None or outcome is None:
        return found
    open_leads = unanswered_leads(sweep, outcome)
    if not open_leads:
        return found
    return CheckResult(
        ok=False,
        message=unanswered_message(open_leads),
        blockers=found.blockers + lead_blockers(open_leads),
        tags=list(dict.fromkeys([*found.tags, StatusTag.needs_owner_decision])),
        ask_session=True,
    )


def store_size_decision(run: CandidateRun, config: PipelineConfig) -> CheckResult:
    """Block every class whose estimated store exceeds ``config.max_store_gb``.

    Run before the build session starts (on the estimates earlier stages gave) and
    again on the build session's outcome (on any estimate it added), so a store too
    large for the disk is an owner decision with its size, not a crash mid-build.
    A class without an estimate is not blocked here; ``check_build`` requires one.
    """
    sizes = run.store_size_gb()
    over = {cls: gb for cls, gb in sizes.items() if gb > config.max_store_gb}
    blockers = [
        f"{cls}: estimated dev store {gb:g} GB, above the {config.max_store_gb:g} GB "
        "threshold (max_store_gb); whether, where and how to build it is an owner "
        "decision"
        for cls, gb in over.items()
    ]
    stated = ", ".join(f"{cls} {gb:g} GB" for cls, gb in sizes.items())
    return CheckResult(
        ok=not over,
        message=f"store size estimates: {stated or 'none yet'}",
        blockers=blockers,
        tags=[StatusTag.needs_owner_decision] if over else [],
    )


def unestimated(run: CandidateRun) -> list[str]:
    """Named dataset classes that have no store size estimate."""
    sizes = run.store_size_gb()
    return [cls for cls in run.dataset_classes() if cls not in sizes]


def check_raw(run: CandidateRun) -> CheckResult:
    """The raw mirror holds a manifest for the citation key."""
    manifest = raw_root() / str(run.citation_key) / "manifest.json"
    return CheckResult(
        ok=manifest.exists(),
        message=f"{manifest} {'exists' if manifest.exists() else 'is missing'}",
    )


def added_files(run: CandidateRun) -> list[str]:
    """Files the branch adds relative to ``origin/main``."""
    proc = in_worktree(
        run, ["git", "diff", "--name-only", "--diff-filter=A", "origin/main...HEAD"]
    )
    return proc.stdout.split()


def check_loader(run: CandidateRun) -> CheckResult:
    """A loader and its tests are committed, the classes are named, the tests pass,
    and so do the registry tests a loader can already break (:func:`loader_gates`).
    """
    organism = run.candidate.organism
    added = added_files(run)
    loaders = [f for f in added if f.startswith(f"torchcell/datasets/{organism}/")]
    tests = [f for f in added if f.startswith("tests/") and "/test_" in f]
    if not loaders or not tests:
        return CheckResult(
            ok=False,
            message=f"committed loaders: {loaders}; committed tests: {tests}; both needed",
        )
    if not run.dataset_classes():
        return CheckResult(ok=False, message="the stage named no dataset class")
    proc = in_worktree(run, [sys.executable, *PYTEST, *tests])
    if proc.returncode != 0:
        return CheckResult(ok=False, message=pytest_message(proc.stdout + proc.stderr))
    return loader_gates(run, loaders)


def check_loader_estimated(run: CandidateRun) -> CheckResult:
    """``check_loader``, and every named class carries a store size estimate."""
    missing = unestimated(run)
    if missing:
        return CheckResult(
            ok=False,
            message="no store size estimate (store_size_gb) for: " + ", ".join(missing),
        )
    return check_loader(run)


# Registry-wide tests a new dataset most often breaks. CI runs the whole suite
# (about 30 minutes); these are the ones that failed on the first pipeline batch
# and take seconds, so they run before a pull request is opened.
REGISTRY_TESTS = (
    "tests/torchcell/datasets/test_dataset_organism.py",
    "tests/torchcell/datamodels/test_schema_change_records.py",
    "tests/torchcell/datasets/test_candidate_verdicts.py",
)
#: The registry tests a loader can fail before it is registered. They failed at the
#: register stage 12 times (the organism test 8, the record test 4) and cost 13 retry
#: sessions ($82.8, investigation 2026-12-07), though the loader stage made the error.
#: The organism test is the one over the registry: the loader modules are imported
#: first, since the package export that would import them is the register stage's.
LOADER_REGISTRY_TESTS = (
    "tests/torchcell/datasets/test_dataset_organism.py"
    "::test_every_registered_experiment_dataset_declares_one",
    "tests/torchcell/datamodels/test_schema_change_records.py",
)
IMPORT_THEN_PYTEST = (
    "import importlib, sys, pytest; "
    "[importlib.import_module(m) for m in sys.argv[1].split(',') if m]; "
    "sys.exit(pytest.main(sys.argv[2:]))"
)


def loader_gates(run: CandidateRun, loaders: list[str]) -> CheckResult:
    """:data:`LOADER_REGISTRY_TESTS` with the branch's loader modules imported.

    A new schema-change record first gets its pull request number
    (:func:`name_schema_record_pr`), which the record test requires.
    """
    named = name_schema_record_pr(run)
    modules = [
        f.removesuffix(".py").replace("/", ".")
        for f in loaders
        if f.endswith(".py") and not f.endswith("__init__.py")
    ]
    proc = in_worktree(
        run,
        [
            sys.executable, "-c", IMPORT_THEN_PYTEST, ",".join(modules),
            *PYTEST[2:], *LOADER_REGISTRY_TESTS,
        ],
    )  # fmt: skip
    if proc.returncode != 0:
        return CheckResult(
            ok=False,
            message="registry tests fail:\n"
            + pytest_message(proc.stdout + proc.stderr),
        )
    return CheckResult(
        ok=True,
        message="; ".join(m for m in ("loader and registry tests pass", named) if m),
    )


CI_POLL_S = 60.0
CI_TIMEOUT_S = 5400.0
CI_LOG_PATTERN = r"FAILED |ERROR |error:|Coverage|coverage is below|##\[error\]|drift"


def changed_python(run: CandidateRun) -> list[str]:
    """Python files under ``torchcell/`` and ``tests/`` the branch adds or changes.

    The same file set CI's mypy job checks (``.github/workflows/mypy.yaml``).
    """
    proc = in_worktree(
        run,
        [
            "git", "diff", "--name-only", "--diff-filter=d", "origin/main...HEAD", "--",
            "torchcell/**/*.py", "tests/**/*.py", ":(exclude)torchcell/experiments/**",
        ],
    )  # fmt: skip
    return proc.stdout.split()


def repo_gates(run: CandidateRun) -> CheckResult:
    """The CI gates that can be run locally in seconds: registry tests and mypy."""
    tests = in_worktree(run, [sys.executable, *PYTEST, *REGISTRY_TESTS])
    if tests.returncode != 0:
        return CheckResult(
            ok=False,
            message="registry tests fail:\n"
            + pytest_message(tests.stdout + tests.stderr),
        )
    files = changed_python(run)
    mypy = in_worktree(
        run,
        [
            sys.executable, "-m", "mypy", *files,
            "--config-file=pyproject.toml", "--follow-imports=silent",
        ],
    )  # fmt: skip
    if files and mypy.returncode != 0:
        return CheckResult(
            ok=False,
            message="mypy (CI's diff-scoped command) fails:\n" + tail(mypy.stdout),
        )
    return CheckResult(ok=True, message="registry tests and mypy pass")


def ci_checks(run: CandidateRun) -> list[dict[str, str]]:
    """The pull request's checks as ``name``, ``state`` and ``link`` records."""
    proc = in_worktree(
        run, ["gh", "pr", "checks", run.candidate.branch, "--json", "name,state,link"]
    )
    checks: list[dict[str, str]] = json.loads(proc.stdout or "[]")
    return checks


def failed_log_lines(run: CandidateRun, link: str, limit: int = 30) -> str:
    """The lines of a failed check's log that say what failed."""
    run_id = link.split("/runs/")[1].split("/")[0]
    log = in_worktree(run, ["gh", "run", "view", run_id, "--log-failed"]).stdout
    hits = [
        line.split("\t")[-1][29:]
        for line in log.splitlines()
        if re.search(CI_LOG_PATTERN, line)
    ]
    return "\n".join(hits[-limit:])


def check_ci(
    run: CandidateRun,
    *,
    sleep: Callable[[float], None] = time.sleep,
    timeout_s: float = CI_TIMEOUT_S,
) -> CheckResult:
    """Every check on the pull request has finished and none failed.

    Polls while checks are pending, up to ``timeout_s``. A failure message names
    each failed check and quotes the log lines that say why, which is what the
    stage's session is asked to fix.
    """
    waited = 0.0
    while True:
        checks = ci_checks(run)
        pending = [
            c for c in checks if c["state"] in ("PENDING", "QUEUED", "IN_PROGRESS")
        ]
        if checks and not pending:
            break
        if waited >= timeout_s:
            return CheckResult(
                ok=False, message=f"CI still pending after {waited:.0f} s"
            )
        sleep(CI_POLL_S)
        waited += CI_POLL_S
    failed = [c for c in checks if c["state"] not in ("SUCCESS", "SKIPPED", "NEUTRAL")]
    if not failed:
        return CheckResult(ok=True, message=f"{len(checks)} checks pass")
    parts = [
        f"{c['name']} ({c['state']}):\n{failed_log_lines(run, c['link'])}"
        for c in failed
    ]
    return CheckResult(ok=False, message="\n\n".join(parts))


def registry_drift(run: CandidateRun) -> list[str]:
    """Registry files that differ from the registrar's output for this candidate."""
    root = Path(run.worktree)
    registration = discover(
        root, run.candidate.slug, run.candidate.organism, run.dataset_classes()
    )
    return register(root, registration, write=False)


def check_register(run: CandidateRun) -> CheckResult:
    """An adapter and its test are committed, the registry files are the registrar's
    output, and every test the branch adds passes.
    """
    added = added_files(run)
    adapters = [f for f in added if f.startswith("torchcell/adapters/")]
    tests = [f for f in added if f.startswith("tests/") and "/test_" in f]
    if not adapters:
        return CheckResult(ok=False, message="no adapter is committed")
    drift = registry_drift(run)
    if drift:
        return CheckResult(
            ok=False,
            message="these registry files are not the registrar's output: "
            + ", ".join(drift)
            + f"; run `{register_command(run)}`, then test and commit",
        )
    name_schema_record_pr(run)
    gates = repo_gates(run)
    if not gates.ok:
        return gates
    proc = in_worktree(run, [sys.executable, *PYTEST, *tests])
    return CheckResult(
        ok=proc.returncode == 0, message=pytest_message(proc.stdout + proc.stderr)
    )


REPORT_VERDICT = (
    "import sys; from pathlib import Path; "
    "from torchcell.verification.report import VerificationReport as R; "
    "r = R.model_validate_json(Path(sys.argv[1]).read_text()); "
    "print(r.dataset_name, 'PASS' if r.passed else 'FAIL')"
)


def check_build(run: CandidateRun) -> CheckResult:
    """Every class has a size estimate; every report the stage names exists and passes.

    The report is read with the candidate branch's own code: a branch can add
    or reclassify a verification rule, and the pipeline checkout's registry
    would then refuse a report that branch wrote correctly.
    """
    missing = unestimated(run)
    if missing:
        return CheckResult(
            ok=False,
            message="no store size estimate (store_size_gb) for: " + ", ".join(missing),
        )
    outcome = run.stages[StageName.build].outcome
    reports = [
        Path(a)
        for a in (outcome.artifacts if outcome else [])
        if a.endswith("verification_report.json")
    ]
    if not reports:
        return CheckResult(ok=False, message="the stage named no verification report")
    lines = []
    for path in reports:
        if not path.exists():
            return CheckResult(ok=False, message=f"{path} is missing")
        proc = in_worktree(run, [sys.executable, "-c", REPORT_VERDICT, str(path)])
        if proc.returncode != 0:
            return CheckResult(
                ok=False, message=f"{path} does not validate:\n{tail(proc.stderr, 8)}"
            )
        lines.append(proc.stdout.strip().replace(" ", ": ", 1))
        if lines[-1].endswith("FAIL"):
            return CheckResult(ok=False, message="\n".join(lines))
    return CheckResult(ok=True, message="\n".join(lines))


# --------------------------------------------------------------------------- #
# The schema stage: every schema addition is grounded against the whole schema
# --------------------------------------------------------------------------- #
COMPARISON_FILENAME = "schema_comparison.json"


def comparison_path(slug: str) -> Path:
    """Where a candidate's code-computed schema comparison is saved (runtime state)."""
    return run_dir(slug) / COMPARISON_FILENAME


def load_comparison(slug: str) -> Comparison:
    """The comparison :func:`ensure_comparison` saved for this candidate."""
    return Comparison.model_validate_json(comparison_path(slug).read_text())


def ensure_comparison(run: CandidateRun, open_schemas: list[OpenSchema]) -> str:
    """Compute and save the neighbor and difference tables; say what was found.

    Runs before every session of the schema stage, so the tables a session reads and
    the tables its decisions are held to are those of the commit it reviews.
    """
    comparison = compare_worktree(
        Path(run.worktree),
        {f"#{o.pr}": o.text for o in open_schemas if o.branch != run.candidate.branch},
    )
    path = comparison_path(run.candidate.slug)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(comparison.model_dump_json(indent=2) + "\n")
    return (
        f"schema comparison: {len(comparison.symbols)} added symbols against main "
        f"{comparison.main_commit[:9]} and {len(comparison.open_prs)} open pull "
        f"requests ({path})"
    )


def grounding_material(comparison: Comparison, diff: str) -> str:
    """The part of the schema stage's prompt that code computes."""
    return (
        "\n## The comparison computed by code\n\n"
        + render_tables(comparison)
        + "\n## The branch's diff of `torchcell/datamodels/schema.py`\n\n```diff\n"
        + diff
        + "```\n"
    )


def grounding_text(name: StageName, run: CandidateRun) -> str:
    """What the stage's prompt carries about the branch's schema additions.

    The schema stage gets the saved comparison and the diff; the pr stage gets the
    grounding record's summary to paste; every other stage gets nothing.
    """
    if name is StageName.schema:
        return grounding_material(
            load_comparison(run.candidate.slug), schema_diff(Path(run.worktree))
        )
    if name is StageName.pr:
        return pr_grounding_note(run)
    return ""


def committed_grounding(run: CandidateRun) -> str | None:
    """The grounding record the branch has committed, relative to the worktree."""
    listed = in_worktree(
        run,
        [
            "git", "diff", "--name-only", "--diff-filter=AM", "origin/main...HEAD",
            "--", GROUNDING_RELPATH,
        ],
    ).stdout.split()  # fmt: skip
    names = [n for n in listed if n.startswith(GROUNDING_RELPATH + "/")]
    return names[0] if names else None


def grounding_file(run: CandidateRun) -> str:
    """The branch's grounding record path, relative to the worktree."""
    root = Path(run.worktree)
    return existing_grounding(root) or grounding_relpath(
        run.candidate.branch, added_record_names(root)
    )


def check_schema(run: CandidateRun) -> CheckResult:
    """Every schema symbol the branch adds has a committed, valid grounding decision.

    Passes without a session when the branch does not touch ``schema.py``, when its
    change adds no symbol, or when the committed grounding record already covers what
    it adds. Local: it reads git and the committed record, never the network.
    """
    root = Path(run.worktree)
    base = git(root, "merge-base", "origin/main", "HEAD").strip()
    changed = git(root, "diff", "--name-only", f"{base}..HEAD", "--", SCHEMA_RELPATH)
    relpath = existing_grounding(root)
    if not changed.strip() and relpath is None:
        return CheckResult(ok=True, message="schema.py untouched; nothing to ground")
    added = added_symbols(
        parse_schema(git(root, "show", f"{base}:{SCHEMA_RELPATH}")),
        parse_schema(git(root, "show", f"HEAD:{SCHEMA_RELPATH}")),
    )
    if not added and relpath is None:
        return CheckResult(
            ok=True, message="schema.py changed but adds no symbol; nothing to ground"
        )
    names = ", ".join(a.symbol for a in added)
    if relpath is None:
        return CheckResult(
            ok=False,
            message=f"{len(added)} added schema symbols have no grounding decision: "
            f"{names}",
        )
    record = load_record(root / relpath)
    main = parse_schema(git(root, "show", f"origin/main:{SCHEMA_RELPATH}"))
    known = known_names(main) | {
        n.neighbor for s in record.symbols for n in s.neighbors
    }
    problems = decision_problems(record, added, known)
    if problems:
        return CheckResult(
            ok=False,
            message=f"schema grounding {relpath} does not hold:\n"
            + "\n".join(f"- {p}" for p in problems),
        )
    still = {a.symbol for a in added}
    gone = [s.symbol for s in record.symbols if s.present and s.symbol not in still]
    if gone:
        # A replacement the loader carried out: the record says so from here on.
        symbols = [
            s.model_copy(update={"present": s.symbol in still}) for s in record.symbols
        ]
        write_record(record.model_copy(update={"symbols": symbols}), root / relpath)
        commit_grounding(
            run, relpath, f"grounding record marks {len(gone)} replaced additions"
        )
    return CheckResult(
        ok=True,
        message=f"schema grounding {relpath}: {len(added)} added symbols grounded"
        + (f" ({names})" if names else "")
        + (f"; no longer on the branch: {', '.join(gone)}" if gone else ""),
    )


def commit_grounding(run: CandidateRun, relpath: str, subject: str) -> None:
    """Commit the grounding record on the candidate's branch; a failure raises."""
    in_worktree(run, ["git", "add", "--", relpath])
    committed = in_worktree(
        run, ["git", "commit", "-m", f"chore(schema): {subject}", "--", relpath]
    )
    if committed.returncode != 0:
        raise RuntimeError(
            f"commit of {relpath} failed: {tail(committed.stdout + committed.stderr)}"
        )


def audit_schema(run: CandidateRun, config: PipelineConfig) -> CheckResult:
    """Write the grounding record from the session's decisions, then route them.

    Code writes and commits the record (``database/schema_grounding/``) from the saved
    comparison and the outcome's ``schema_decisions``. A ``needs_owner`` decision
    blocks the stage with its question; a ``reuse_existing`` or ``expand_existing``
    sends the candidate back to its loader session with the decision as the
    instruction. Everything else is left to :func:`check_schema`.
    """
    stage = run.stages[StageName.schema]
    if stage.outcome is None:
        return CheckResult(ok=True, message="no outcome to read decisions from")
    root = Path(run.worktree)
    relpath = grounding_file(run)
    path = root / relpath
    record = build_record(
        load_comparison(run.candidate.slug),
        stage.outcome.schema_decisions,
        previous=load_record(path) if path.exists() else None,
        schema_change_records=added_record_names(root),
        review_model=config.model_for(StageName.schema),
        session_id=stage.session_id or "",
        written_at=now(),
    )
    write_record(record, path)
    commit_grounding(
        run, relpath, f"grounding record for {len(record.symbols)} schema additions"
    )
    questions = owner_questions(record)
    if questions:
        return CheckResult(
            ok=False,
            message=f"schema grounding {relpath}: {len(questions)} owner question(s)",
            blockers=questions,
            tags=[StatusTag.needs_schema_change],
        )
    replaced = replacements(record)
    if replaced:
        return CheckResult(
            ok=False,
            message=loader_instruction(record, relpath),
            blockers=[
                f"{s.symbol}: the grounding review decided "
                f"{s.decision.decision if s.decision else ''} "
                f"({s.decision.target if s.decision else ''}) and the loader did not "
                "carry it out"
                for s in replaced
            ],
            tags=[StatusTag.needs_schema_change],
            send_back=StageName.loader,
        )
    return CheckResult(ok=True, message=f"grounding record {relpath} written")


def grounding_current(run: CandidateRun, config: PipelineConfig) -> CheckResult:
    """Send the candidate back to the schema stage when its additions are ungrounded.

    A later stage (register, review) can still edit ``schema.py`` after the schema
    stage passed, and a candidate that passed register before the stage existed
    never ran it at all (Duveau 2021 opened its pull request that way, 2026-12-07).
    No pull request is written for schema additions without a grounding decision:
    the schema stage is reopened, and past the send-back bound the blocker stands.
    """
    found = check_schema(run)
    if found.ok:
        return found
    return CheckResult(
        ok=False,
        message=found.message,
        send_back=StageName.schema,
        blockers=[
            "the branch's schema additions have no current grounding decision: "
            f"{found.message.splitlines()[0]}"
        ],
        tags=[StatusTag.needs_schema_change],
    )


def pr_grounding_note(run: CandidateRun) -> str:
    """What the pr prompt says about the grounding record, with its summary."""
    root = Path(run.worktree)
    relpath = committed_grounding(run)
    if relpath is None:
        return (
            "\n\nSchema grounding: the branch carries no grounding record (it adds no "
            'schema symbol), so "Ontology and schema changes" has no grounding '
            "table.\n"
        )
    return (
        "\n\nSchema grounding: paste the following, unedited, at the end of "
        '"Ontology and schema changes".\n\n'
        + render_summary(load_record(root / relpath), relpath)
    )


def pr_headings() -> list[str]:
    """The section headings every dataset pull request body must carry."""
    return [line for line in pinned(PR_TEMPLATE).splitlines() if line.startswith("## ")]


def check_pr(run: CandidateRun) -> CheckResult:
    """The branch is pushed, clean, and its open pull request follows the template.

    Pushed means the pull request's head is the worktree's ``HEAD``: a branch reworked
    after its pull request was opened (an owner ruling, an operator instruction, a
    send-back) must reach it, or CI and the reviewer read the old commits.
    """
    dirty = in_worktree(run, ["git", "status", "--short"]).stdout.strip()
    if dirty:
        return CheckResult(ok=False, message=f"uncommitted changes:\n{tail(dirty, 10)}")
    proc = in_worktree(
        run,
        [
            "gh", "pr", "list", "--head", run.candidate.branch, "--state", "open",
            "--json", "number,body,isDraft,headRefOid",
        ],
    )  # fmt: skip
    found: list[dict[str, object]] = json.loads(proc.stdout or "[]")
    if not found:
        return CheckResult(ok=False, message="no open pull request")
    head = in_worktree(run, ["git", "rev-parse", "HEAD"]).stdout.strip()
    if found[0]["headRefOid"] != head:
        return CheckResult(
            ok=False,
            message=f"PR #{found[0]['number']} is at {str(found[0]['headRefOid'])[:9]} "
            f"but the branch is at {head[:9]}: push it (`git push`; "
            "`git push --force-with-lease` only if the branch was rebased)",
        )
    if found[0]["isDraft"]:
        return CheckResult(
            ok=False,
            message=f"PR #{found[0]['number']} is still a draft: write its body with "
            "`gh pr edit --body-file`, then `gh pr ready`",
        )
    body = str(found[0]["body"])
    missing = [h for h in pr_headings() if h not in body.splitlines()]
    if missing:
        return CheckResult(
            ok=False,
            message=f"PR #{found[0]['number']} body lacks the template sections: "
            + "; ".join(missing),
        )
    grounding = committed_grounding(run)
    if grounding is not None and grounding not in body:
        return CheckResult(
            ok=False,
            message=f"PR #{found[0]['number']} body lacks the schema grounding "
            f'summary ({grounding}) under "Ontology and schema changes"',
        )
    return CheckResult(ok=True, message=f"PR #{found[0]['number']}")


STAGES: tuple[Stage, ...] = (
    Stage(name=StageName.mirror, kind="code", max_turns=0, check=check_mirror),
    Stage(
        name=StageName.gate,
        kind="model",
        max_turns=80,
        check=check_gate,
        check_blocked=True,
        audit=audit_gate_leads,
    ),
    Stage(
        name=StageName.host,
        kind="model",
        max_turns=60,
        check=check_host,
        check_first=True,
        precondition=host_precondition,
        audit=audit_host,
    ),
    Stage(name=StageName.raw, kind="model", max_turns=80, check=check_raw),
    Stage(
        name=StageName.loader, kind="model", max_turns=300, check=check_loader_estimated
    ),
    Stage(
        name=StageName.schema,
        kind="model",
        max_turns=80,
        check=check_schema,
        check_first=True,
        audit=audit_schema,
    ),
    Stage(name=StageName.register, kind="model", max_turns=200, check=check_register),
    Stage(
        name=StageName.build,
        kind="model",
        max_turns=120,
        check=check_build,
        precondition=store_size_decision,
        audit=store_size_decision,
    ),
    Stage(name=StageName.review, kind="model", max_turns=120, check=check_loader),
    Stage(
        name=StageName.pr,
        kind="model",
        max_turns=60,
        check=check_pr,
        precondition=grounding_current,
    ),
    Stage(
        name=StageName.ci, kind="model", max_turns=150, check=check_ci, check_first=True
    ),
)


def stage_named(name: StageName) -> Stage:
    """The stage of that name."""
    return next(s for s in STAGES if s.name is name)
