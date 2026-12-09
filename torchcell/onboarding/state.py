# torchcell/onboarding/state.py
# [[torchcell.onboarding.state]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/onboarding/state.py
# Test file: tests/torchcell/onboarding/test_state.py
"""Per-candidate state of the dataset onboarding pipeline.

One ``CandidateRun`` per dataset records which stage it reached, what each stage
cost, the Claude session that ran it (so a failed stage resumes with its context)
and why a stage stopped. The record is runtime state, not provenance, so it lives
under ``$DATA_ROOT/torchcell-onboarding/<slug>/`` beside the stage transcripts and
is never committed.
"""

import os
import re
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, model_validator

from torchcell.literature.capture_si import SiOutcome

STATE_DIRNAME = "torchcell-onboarding"
STATE_FILENAME = "state.json"


class StageName(StrEnum):
    """Stages in the order a candidate passes through them."""

    mirror = "mirror"
    gate = "gate"
    host = "host"
    raw = "raw"
    loader = "loader"
    schema = "schema"
    register = "register"
    build = "build"
    review = "review"
    pr = "pr"
    ci = "ci"


class StageStatus(StrEnum):
    """Where one stage of one candidate stands."""

    pending = "pending"
    running = "running"
    passed = "passed"
    blocked = "blocked"
    failed = "failed"


class StatusTag(StrEnum):
    """Why a dataset is where it is; each is a label on its tracking issue."""

    needs_manual_download = "needs-manual-download"
    needs_genome = "needs-genome"
    needs_annotation = "needs-annotation"
    needs_schema_change = "needs-schema-change"
    needs_upstream_data = "needs-upstream-data"
    needs_owner_decision = "needs-owner-decision"
    needs_reocr = "needs-reocr"
    duplicate_content = "duplicate-content"
    no_per_record_data = "no-per-record-data"
    records_held_out = "records-held-out"
    ci_failing = "ci-failing"
    ready_for_review = "ready-for-review"
    in_progress = "in-progress"
    failed = "failed"


class ReocrRequest(BaseModel):
    """A value the PDF prints that its OCR text lost: what a stage asks to re-OCR."""

    file: str = Field(
        description="The PDF, relative to the mirror key folder: paper.pdf or "
        "si/si<N>.pdf."
    )
    page: int = Field(ge=1, description="The 1-based PDF page that prints the value.")
    lost_value: str = Field(
        description="What the page prints and the OCR text lost, as read on the page."
    )


#: Who gave the instruction a stage was reopened with (``retry --stage --source``):
#: ``owner`` is the dataset owner's ruling; ``operator`` is the person or agent
#: driving the pipeline, whose instruction is not an owner ruling.
InstructionSource = Literal["owner", "operator"]

SchemaDecisionKind = Literal[
    "reuse_existing", "expand_existing", "new_justified", "needs_owner"
]


class SymbolDecision(BaseModel):
    """The schema grounding review's decision on one schema symbol a branch adds.

    Returned by the ``schema`` stage's session, one per added symbol, and written by
    code into the branch's grounding record
    (:mod:`torchcell.onboarding.schema_grounding`), whose check holds it to the
    difference tables. Nothing is validated here, so a malformed decision reaches that
    check and its message instead of failing the session's result.
    """

    symbol: str = Field(
        description="The added symbol exactly as the tables name it: a class, "
        "vocabulary or constant name, or Owner.name for a field or a member."
    )
    decision: SchemaDecisionKind = Field(
        description="reuse_existing: the addition duplicates an existing class, field "
        "or member. expand_existing: an additive change to an existing class replaces "
        "it. new_justified: a physical-measurement or semantic difference makes a "
        "separate symbol necessary. needs_owner: a non-additive change or a real "
        "judgment call."
    )
    target: str | None = Field(
        default=None,
        description="For reuse_existing and expand_existing: the existing symbol, "
        "named as the schema names it (Owner.name for a field or a member).",
    )
    change: str | None = Field(
        default=None,
        description="For expand_existing: the exact additive change to the target "
        "that replaces the new symbol (field name, annotation, default).",
    )
    justification: str = Field(
        default="",
        description="new_justified: the difference, in one or two sentences. "
        "needs_owner: the question, in one sentence. Otherwise why the target fits.",
    )
    difference_rows: list[str] = Field(
        default_factory=list,
        description="For new_justified: the ids of the difference-table rows the "
        "justification rests on, copied exactly.",
    )
    also_read: list[str] = Field(
        default_factory=list,
        description="Schema symbols read in full beyond the listed neighbors.",
    )


HostOutcomeKind = Literal[
    "resolved_to_existing_set", "resolved_needs_genome", "undetermined"
]


class HostQuote(BaseModel):
    """One verbatim quote the host stage's session rests a strain resolution on."""

    citation_key: str = Field(
        description="The mirror key folder that holds the file: this paper's key, or "
        "the key of a cited paper that is in the mirror."
    )
    file: str = Field(
        description="The text file, relative to that key folder: paper.md, si/si1.md."
    )
    quote: str = Field(
        description="Copied character for character from the file, one passage."
    )
    location: str = Field(
        default="",
        description="Where the passage sits: the section, table or line number.",
    )


class StrainResolution(BaseModel):
    """The host stage session's finding for one strain name the gate could not place.

    Returned one per name and held by code to the mirror
    (:mod:`torchcell.onboarding.host`): a quote that is not in its file, or a
    reference no quote names, makes the resolution ``undetermined`` whatever the
    session called it. Nothing is validated here, so a malformed entry reaches that
    check and its message instead of failing the session's result.
    """

    written_name: str = Field(
        description="The strain name exactly as the paper writes it: the name "
        "alone (FY4), never a phrase about the strains (FY derivative strains) and "
        "never a placeholder. A paper that names no strain gets no entry."
    )
    outcome: HostOutcomeKind = Field(
        description="resolved_to_existing_set: a quoted source places the strain on "
        "a reference the host table lists with an assembly set. "
        "resolved_needs_genome: the reference is known from a quoted source (or the "
        "strain is its own reference: a natural isolate, a named parent) and the "
        "table lists no assembly set for it. undetermined: no source read states "
        "the background; elimination or a genotype is not a statement."
    )
    reference: str | None = Field(
        default=None,
        description="The reference strain, named as the host table names it when it "
        "is listed there; None when undetermined.",
    )
    species: str = Field(
        default="",
        description="The species the source states for this strain, as a full "
        "binomial (Saccharomyces paradoxus), when it is not the candidate's "
        "organism; empty otherwise. A quote that names the strain must state it.",
    )
    same_strain: bool = Field(
        default=False,
        description="True when the written name is the reference strain itself "
        "under another name (a catalog number, a synonym); False when it is the "
        "reference plus edits.",
    )
    edits: list[str] = Field(
        default_factory=list,
        description="Each edit on the reference the source states, copied verbatim "
        "from a quote (an allele, a marker, an integrated cassette).",
    )
    quotes: list[HostQuote] = Field(
        default_factory=list,
        description="The quotes that state it: together they must contain the "
        "written name and the reference's name.",
    )
    settling_source: str = Field(
        default="",
        description="undetermined: the source that would settle it (the cited "
        "strain paper, a catalog page, the authors), named exactly.",
    )
    reasoning: str = Field(
        default="", description="One or two sentences linking the quotes to the result."
    )


class StageOutcome(BaseModel):
    """What a model stage returns as its structured output."""

    status: Literal["done", "blocked"] = Field(
        description="done when the stage's work is complete; blocked when it cannot "
        "proceed without something outside the session (a paywalled file, an owner "
        "decision, a schema question)."
    )
    summary: str = Field(description="Two to five sentences: what was done or found.")
    artifacts: list[str] = Field(
        default_factory=list,
        description="Paths written or commands whose output is the stage's evidence.",
    )
    blockers: list[str] = Field(
        default_factory=list,
        description="One entry per thing that blocks the stage; empty when done.",
    )
    dataset_classes: list[str] = Field(
        default_factory=list,
        description="Registered dataset class names this candidate adds, once known.",
    )
    blocker_tags: list[StatusTag] = Field(
        default_factory=list,
        description="When blocked, every tag that applies: needs-manual-download (a "
        "file only a browser can fetch), needs-genome (no assembly for the host), "
        "needs-annotation (the host has sequence but no GFF: backlog), "
        "needs-schema-change, needs-upstream-data (values live in another paper or "
        "deposit not yet mirrored), needs-owner-decision, needs-reocr (the PDF prints "
        "a needed value its OCR text lost; list each in reocr_requests), "
        "duplicate-content, no-per-record-data. Empty when done.",
    )
    reocr_requests: list[ReocrRequest] = Field(
        default_factory=list,
        description="With needs-reocr: one entry per value the OCR text lost, naming "
        "the PDF, the page and the value. The pipeline re-OCRs that PDF into a new "
        "versioned text and reopens the stage. Empty otherwise.",
    )
    records_released: int | None = Field(
        default=None,
        description="Per-record measurements the release holds, counted from the "
        "files, once counted.",
    )
    records_stored: int | None = Field(
        default=None,
        description="Records the loader stores, once a loader or a store exists.",
    )
    store_size_gb: dict[str, float] = Field(
        default_factory=dict,
        description="Estimated dev store size in GB per dataset class, stated before "
        "any build: bytes per record measured on a small store times the class's "
        "record count. Empty until estimated.",
    )
    schema_considered: list[str] = Field(
        default_factory=list,
        description="Loader stage, when the branch changes schema.py: one entry per "
        "class, field, enum member or constant added, naming the existing schema "
        "symbols considered for it and why each did not fit. Empty otherwise.",
    )
    schema_decisions: list[SymbolDecision] = Field(
        default_factory=list,
        description="Schema stage only: one decision per added schema symbol.",
    )
    host_resolutions: list[StrainResolution] = Field(
        default_factory=list,
        description="Host stage only: one resolution per strain name the host gate "
        "(G2) could not place.",
    )

    def with_blockers(
        self, blockers: list[str], tags: list[StatusTag]
    ) -> "StageOutcome":
        """This outcome, blocked, with the pipeline's own blockers listed first.

        A code check can find blockers the session did not report (every outstanding
        gate of a verdict, a store too large to build). They are put ahead of the
        session's own lines, a session line that repeats one verbatim is dropped,
        and the tags are the union in first-seen order.
        """
        return self.model_copy(
            update={
                "status": "blocked",
                "blockers": blockers + [b for b in self.blockers if b not in blockers],
                "blocker_tags": list(dict.fromkeys([*tags, *self.blocker_tags])),
            }
        )


class StageRecord(BaseModel):
    """What happened in one stage: status, sessions, cost, outcome, check message."""

    status: StageStatus = StageStatus.pending
    attempts: int = 0
    session_id: str | None = None
    started_at: str | None = None
    ended_at: str | None = None
    turns: int = 0
    cost_usd: float = 0.0
    outcome: StageOutcome | None = None
    check_message: str = ""
    transcripts: list[str] = Field(default_factory=list)
    rate_limit_waits: int = 0
    reopened_at: str | None = Field(
        default=None,
        description="When a person last reopened the stage (``retry``); a check can "
        "require that the stage's output was rewritten after it.",
    )
    send_backs: int = Field(
        default=0,
        description="Times this stage sent an earlier stage back with an instruction.",
    )
    instruction: str = Field(
        default="",
        description="A later stage's instruction this stage must carry out; it joins "
        "the stage's next prompt and is cleared when the stage passes.",
    )


#: Capture outcomes that leave a file only a person can download.
MANUAL_SI_OUTCOMES = frozenset({SiOutcome.MANUAL, SiOutcome.PARTIAL})


class SupplementRecord(BaseModel):
    """What the mirror stage found for the paper's supplementary files.

    Written by :func:`torchcell.onboarding.supplements.ensure_supplements` from one
    :func:`torchcell.literature.capture_si.capture_key` pass, plus the slurm jobs
    submitted to OCR the key's SI PDFs.
    """

    outcome: SiOutcome
    mirror_dir: str = Field(description="The key's mirror folder.")
    captured_at: str
    route: str | None = None
    files: list[str] = Field(
        default_factory=list, description="Key-relative paths captured in this pass."
    )
    unretrieved: list[str] = Field(
        default_factory=list, description="Files the route lists and could not fetch."
    )
    manual_url: str | None = Field(
        default=None, description="The page a person opens to download the files."
    )
    detail: str | None = None
    error: str | None = None
    ocr_jobs: list[int] = Field(
        default_factory=list, description="Slurm jobs submitted to OCR the SI PDFs."
    )
    ocr_logs: list[str] = Field(
        default_factory=list, description="Log file of each job in ``ocr_jobs``."
    )
    ocr_error: str | None = Field(
        default=None, description="Why the last OCR submission failed, if it did."
    )

    def needs_manual(self) -> bool:
        """Whether a supplement is left for a person to download."""
        return self.outcome in MANUAL_SI_OUTCOMES

    def note(self) -> str:
        """One paragraph for the stage prompts and the tracking issue."""
        where = f"`{self.mirror_dir}/si/`"
        if self.outcome is SiOutcome.NONE_LISTED:
            return f"the publisher lists no supplementary file ({self.detail})."
        if self.outcome is SiOutcome.PRESENT:
            return f"already in {where}."
        captured = (
            f"captured into {where}: {', '.join(self.files)}. " if self.files else ""
        )
        if self.needs_manual():
            missing = f" ({'; '.join(self.unretrieved)})" if self.unretrieved else ""
            return (
                f"{captured}NOT fetched by script{missing}: a person downloads it "
                f"from {self.manual_url} into {where} (needs-manual-download)."
            )
        if self.outcome is SiOutcome.CAPTURED:
            return captured.strip()
        return f"capture ended {self.outcome}: {self.error or self.detail}."


class ReocrRecord(BaseModel):
    """One re-OCR of one mirror PDF into a versioned text, run as a slurm GPU job.

    Written by :func:`torchcell.onboarding.reocr.submit_reocr`. The markdown fields
    stay empty until the job's ledger entry is on disk
    (:func:`torchcell.onboarding.reocr.refresh`); ``error`` says why there is none.
    """

    request: ReocrRequest
    stage: StageName = Field(description="The stage that waits on this text.")
    method: str = Field(description="MinerU parse mode: auto, txt or ocr.")
    dpi: int
    tier: str
    variant: str = Field(description="The directory under <key>/ocr/ it writes.")
    job: int | None = None
    log: str = ""
    submitted_at: str
    markdown: str | None = Field(
        default=None, description="The versioned markdown, relative to the mirror key."
    )
    markdown_sha256: str | None = None
    error: str | None = None
    surfaced: bool = Field(
        default=False,
        description="The error has blocked its stage once; a retry does not repeat it.",
    )

    def expected_markdown(self) -> str:
        """``ocr/<variant>/<file with .md>``, relative to the mirror key."""
        return f"ocr/{self.variant}/{self.request.file.removesuffix('.pdf')}.md"


class Candidate(BaseModel):
    """One row of a batch file: the dataset and its primary paper."""

    slug: str = Field(pattern=r"^[a-z][a-z0-9]*$")
    row_name: str
    doi: str
    organism: Literal["scerevisiae", "ecoli", "pputida"] = "scerevisiae"

    @property
    def branch(self) -> str:
        """The candidate's branch name, ``feat/<organism>-<slug>``."""
        return f"feat/{self.organism}-{self.slug}"


class CandidateRun(BaseModel):
    """One candidate's progress through every stage."""

    candidate: Candidate
    worktree: str
    citation_key: str | None = None
    issue: int | None = None
    issue_status: str = ""
    supplements: SupplementRecord | None = None
    reocr: list[ReocrRecord] = Field(default_factory=list)
    stages: dict[StageName, StageRecord] = Field(
        default_factory=lambda: {s: StageRecord() for s in StageName}
    )

    @model_validator(mode="after")
    def fill_missing_stages(self) -> "CandidateRun":
        """A record written before a stage existed gains that stage.

        The new stage is pending, unless a later stage already passed: the work
        it would do was then done under the older, coarser stage, and rerunning
        it would redo a finished candidate.
        """
        names = list(StageName)
        filled: dict[StageName, StageRecord] = {}
        for i, name in enumerate(names):
            if name in self.stages:
                filled[name] = self.stages[name]
                continue
            later_passed = any(
                n in self.stages and self.stages[n].status is StageStatus.passed
                for n in names[i + 1 :]
            )
            filled[name] = StageRecord(
                status=StageStatus.passed if later_passed else StageStatus.pending
            )
        self.stages = filled
        return self

    def next_stage(self) -> StageName | None:
        """The first stage that has not passed, or None when all have."""
        for name in StageName:
            if self.stages[name].status is not StageStatus.passed:
                return name
        return None

    def supplements_note(self) -> str:
        """What the stage prompts say about the supplementary files."""
        if self.supplements is None:
            return "not captured yet."
        return self.supplements.note()

    def dataset_classes(self) -> list[str]:
        """Class names reported by the latest stage that named any."""
        for name in reversed(list(StageName)):
            outcome = self.stages[name].outcome
            if outcome and outcome.dataset_classes:
                return outcome.dataset_classes
        return []

    def record_counts(self) -> tuple[int | None, int | None]:
        """Released and stored record counts from the latest stage that gave each."""
        released = stored = None
        for name in StageName:
            outcome = self.stages[name].outcome
            if outcome and outcome.records_released is not None:
                released = outcome.records_released
            if outcome and outcome.records_stored is not None:
                stored = outcome.records_stored
        return released, stored

    def store_size_gb(self) -> dict[str, float]:
        """Estimated store size per dataset class; a later stage's estimate wins."""
        sizes: dict[str, float] = {}
        for name in StageName:
            outcome = self.stages[name].outcome
            if outcome:
                sizes.update(outcome.store_size_gb)
        return sizes

    def total_cost_usd(self) -> float:
        """Estimated spend across all stages, as the sessions reported it."""
        return sum(r.cost_usd for r in self.stages.values())


def now() -> str:
    """Current UTC time, ISO 8601 to the second."""
    return datetime.now(UTC).isoformat(timespec="seconds")


def slugify(row_name: str) -> str:
    """``Albert 2018 (eQTL in 1,012 segregants)`` becomes ``albert2018``."""
    head = row_name.split("(")[0]
    return re.sub(r"[^a-z0-9]", "", head.lower())


def state_root() -> Path:
    """Directory holding every candidate's state, under ``$DATA_ROOT``."""
    return Path(os.environ["DATA_ROOT"]) / STATE_DIRNAME


def run_dir(slug: str) -> Path:
    """One candidate's state directory."""
    return state_root() / slug


def save_run(run: CandidateRun) -> Path:
    """Write the state record; return its path."""
    path = run_dir(run.candidate.slug) / STATE_FILENAME
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(run.model_dump_json(indent=2) + "\n")
    return path


def load_run(slug: str) -> CandidateRun:
    """Read one candidate's state record."""
    return CandidateRun.model_validate_json(
        (run_dir(slug) / STATE_FILENAME).read_text()
    )


def all_runs() -> list[CandidateRun]:
    """Every state record on disk, in slug order."""
    return [
        CandidateRun.model_validate_json(p.read_text())
        for p in sorted(state_root().glob(f"*/{STATE_FILENAME}"))
    ]
