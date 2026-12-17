# experiments/database/scripts/onboarding_manual_todos.py
# [[experiments.database.scripts.onboarding_manual_todos]]
# https://github.com/Mjvolk3/torchcell/tree/main/experiments/database/scripts/onboarding_manual_todos
r"""The manual to-do list of dataset onboarding, checked against the pipeline state.

The onboarding pipeline records WHY a dataset stopped as free text, which cannot be
parsed into an action reliably. The curated file
``experiments/database/results/onboarding_manual_todos.json`` is therefore the source
of truth for WHAT a person must do: one entry per (dataset, action), with ``kind`` one
of ``download``, ``file_paper``, ``strain_ruling``, ``genome``, ``decision``,
``nothing_to_do`` or ``in_progress``. Strain rulings, genome sources and decisions that
cover several datasets are ``groups``; an entry of those kinds names its group.

This script reads, read-only:

- every run under ``$DATA_ROOT/torchcell-onboarding/*/state.json``
  (``torchcell.onboarding.state.all_runs``; ``DATA_ROOT`` from the repo ``.env``),
- the bacterial candidate rows not yet served
  (``$DATA_ROOT/torchcell-onboarding/<bacteria_unserved_file>``),
- the running campaign's dataset list (``$DATA_ROOT/torchcell-onboarding/<campaign_file>``),
- the open pull requests (``gh pr list --state open``),

cross-checks the curated file against them, and FAILS with every problem listed (and
writes nothing) when:

- a dataset whose next stage is blocked or failed, a dataset of the campaign, or a
  bacterial candidate row has no entry;
- an entry names a dataset that is in neither the state nor the bacterial table, or its
  doi, organism, row name, issue or citation key disagrees with the state;
- an entry is stale: a manual action that holds up onboarding on a dataset that now has a
  green pull request or has passed every stage, a ``file_paper`` whose paper the bacterial
  table now holds with a PDF, a bacterial decision whose quoted reason no longer matches
  the table, or an ``in_progress`` entry on a campaign dataset that the campaign left
  blocked;
- a ``download`` lacks a URL or a target folder, a ``file_paper`` lacks a URL, a grouped
  kind lacks its group, or ``nothing_to_do`` shares a dataset with another kind.

Otherwise it writes the LaTeX tables under
``notes-tex/database/onboarding-manual-todos/tables/`` and prints the counts.

Updating after a campaign (the edit-and-rerun loop)
---------------------------------------------------
1. Run the script. Every finding names the dataset and what is wrong, for example
   ``stale: valenti2025 has a green PR #1526 but is still listed as decision``.
2. Edit ``experiments/database/results/onboarding_manual_todos.json``:

   - a dataset the campaign finished: delete its ``in_progress`` entry, and if it ended
     blocked on something a person must do, add an entry of the right kind (copy a
     neighbour of that kind; a strain ruling, genome or decision names a ``group`` from
     the ``groups`` list, or a new group added there);
   - a manual action that was done (file deposited, ruling made, PR green): delete the
     entry, and the group if no entry names it any more;
   - a new campaign: set ``campaign_file`` to its JSON under ``torchcell-onboarding/``;
   - ``as_of`` is the date printed in the document.

3. Rerun the script until it exits 0, then build and check the document:

   .. code-block:: bash

      DATA_ROOT=/scratch/projects/torchcell-scratch \
      PYTHONPATH=$PWD ~/miniconda3/envs/torchcell/bin/python \
          experiments/database/scripts/onboarding_manual_todos.py
      make -C notes-tex/database/onboarding-manual-todos
      make -C notes-tex/database/onboarding-manual-todos check
      make -C notes-tex/database/onboarding-manual-todos publish   # owner only

Run from the repo root.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from collections import defaultdict
from collections.abc import Callable
from enum import StrEnum
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from pydantic import BaseModel, Field, model_validator

from torchcell.onboarding.state import CandidateRun, StageStatus, all_runs

REPO = Path(__file__).resolve().parents[3]
CURATED = REPO / "experiments/database/results/onboarding_manual_todos.json"
DOC_DIR = REPO / "notes-tex/database/onboarding-manual-todos"
TABLES = DOC_DIR / "tables"
THIS = "experiments/database/scripts/onboarding_manual_todos.py"
GITHUB = "https://github.com/Mjvolk3/torchcell"

Organism = Literal["scerevisiae", "ecoli", "pputida"]
ORGANISMS: tuple[Organism, ...] = ("scerevisiae", "ecoli", "pputida")
ORGANISM_TEX = {
    "scerevisiae": r"\org{S.~cerevisiae}",
    "ecoli": r"\org{E.~coli}",
    "pputida": r"\org{P.~putida}",
}
ZOTERO_COLLECTION = {
    "scerevisiae": "database/Saccharomyces-cerevisiae",
    "ecoli": "database/Escherichia-coli",
    "pputida": "database/Pseudomonas-putida",
}


class Kind(StrEnum):
    """What a person does about one dataset."""

    download = "download"
    file_paper = "file_paper"
    strain_ruling = "strain_ruling"
    genome = "genome"
    decision = "decision"
    nothing_to_do = "nothing_to_do"
    in_progress = "in_progress"


MANUAL = (
    Kind.download,
    Kind.file_paper,
    Kind.strain_ruling,
    Kind.genome,
    Kind.decision,
)
GROUPED = (Kind.strain_ruling, Kind.genome, Kind.decision)
SECTION_LABEL = {
    Kind.download: "sec:download",
    Kind.file_paper: "sec:zotero",
    Kind.strain_ruling: "sec:strain",
    Kind.genome: "sec:genome",
    Kind.decision: "sec:decision",
}
SECTION_NAME = {
    Kind.download: "download",
    Kind.file_paper: "Zotero",
    Kind.strain_ruling: "strain ruling",
    Kind.genome: "genome",
    Kind.decision: "decision",
}


class Link(BaseModel):
    """A labeled link printed beside a group."""

    label: str
    url: str


class Option(BaseModel):
    """One answer a decision can take, and what choosing it does."""

    choice: str = Field(description="The option itself, in a few words.")
    consequence: str = Field(
        description="What choosing it does to the stored data, the schema or the build."
    )


Bucket = Literal[
    "author_contact", "raw_reads", "assembly", "storage", "ontology", "aggregation"
]
BUCKET_TITLE: dict[str, str] = {
    "author_contact": "Needs a message to the authors",
    "ontology": "Needs a schema change, made in one reviewed batch",
    "assembly": "Needs a genome assembled from public reads",
    "raw_reads": "Values exist only as raw reads or spectra",
    "storage": "Needs storage outside the scratch volume",
    "aggregation": "An aggregate, collected one source study at a time",
}


class Resolution(BaseModel):
    """How an item stopped being a manual action, and on whose word."""

    status: Literal["done", "decided", "next_build"]
    decision: str = Field(
        description="What was decided or done, in one or two sentences."
    )
    basis: Literal["owner", "judgment", "source"] = Field(
        description="owner: the owner's comment of the date given. judgment: decided "
        "by the agent where the owner left the item open. source: a paper or file settles it."
    )
    date: str = Field(pattern=r"^\d{4}-\d{2}-\d{2}$")
    next_step: str | None = Field(
        default=None,
        description="What the pipeline does now, or what the item waits for.",
    )
    bucket: Bucket | None = Field(
        default=None, description="On next_build: which pile the item joins."
    )

    @model_validator(mode="after")
    def _bucket_matches_status(self) -> Resolution:
        if (self.status == "next_build") != (self.bucket is not None):
            raise ValueError(
                "a bucket belongs to a next_build resolution, and only to one"
            )
        return self


class OwnerAction(BaseModel):
    """One thing only the owner can do that is not tied to a single dataset entry."""

    title: str
    do: str = Field(description="The action, as an instruction.")
    where: str | None = Field(default=None, description="A URL, a path or a command.")
    why: str = Field(description="What it unblocks, with the measured number.")


class Group(BaseModel):
    """One strain ruling, genome source or decision that several entries share."""

    id: str = Field(pattern=r"^[a-z0-9-]+$")
    kind: Literal[Kind.strain_ruling, Kind.genome, Kind.decision]
    title: str
    ruling: str = Field(description="The exact ruling, deposit or question needed.")
    evidence: str | None = Field(default=None, description="Public evidence found.")
    links: list[Link] = Field(default_factory=list)
    link_word: str = Field(default="Link", description="What a link of this group is.")
    note: str | None = None
    options: list[Option] = Field(
        default_factory=list,
        description="The answers on offer, lettered A, B, ... in the table. Two or "
        "more, or none: a single option is not a decision.",
    )
    example: str | None = Field(
        default=None,
        description="One concrete instance the ruling decides, quoted from a released "
        "file or a mirrored paper, with what each option does to it. Never invented.",
    )
    scope: Literal["entries", "all_green_dataset_prs"] = Field(
        default="entries",
        description="all_green_dataset_prs: the datasets are every green dataset PR.",
    )
    blocks: Literal["onboarding", "landing"] = Field(
        default="onboarding",
        description="landing: holds up a pull request that is otherwise ready.",
    )
    resolution: Resolution | None = Field(
        default=None, description="Set once the item is no longer a manual action."
    )
    ask: str | None = Field(
        default=None,
        description="On an open item: the one thing the owner does, as an instruction.",
    )

    @model_validator(mode="after")
    def _options_are_a_choice(self) -> Group:
        """A decision offers two or more answers, or none; one answer is not a choice."""
        if len(self.options) == 1:
            raise ValueError(f"{self.id}: one option is not a decision")
        if self.options and self.kind is not Kind.decision:
            raise ValueError(
                f"{self.id}: options belong to a decision, not {self.kind}"
            )
        return self


class Entry(BaseModel):
    """One manual action (or the absence of one) for one dataset."""

    slug: str = Field(pattern=r"^[a-z][a-z0-9]*$")
    organism: Organism
    row_name: str
    doi: str
    citation_key: str | None
    issue: int | None
    kind: Kind
    group: str | None
    what: str
    url: str | None
    target_dir: str | None
    strain: str | None
    evidence: str | None
    note: str | None
    action: Literal["download", "request", "decide"] | None = Field(
        default=None,
        description="On a download entry: fetch in a browser, ask the authors, or rule.",
    )
    files: list[str] = Field(
        default_factory=list,
        description="On a download entry: one item per file or table to obtain.",
    )
    contact: str | None = Field(
        default=None, description="Whom to ask, on a request or as the second route."
    )
    resolution: Resolution | None = Field(
        default=None,
        description="On a download entry: set once the files are deposited, replaced "
        "by another source, or the entry is moved to the next build.",
    )
    carried: bool = Field(
        default=False,
        description="True on a nothing_to_do entry the pipeline now carries by itself: "
        "listed by name with the in-progress datasets, with `what` naming its next stage.",
    )

    @model_validator(mode="after")
    def required_fields(self) -> Entry:
        """Each kind carries what its table prints."""
        if self.kind is Kind.download and (self.url is None or self.target_dir is None):
            raise ValueError(f"{self.slug}: a download needs url and target_dir")
        if self.kind is Kind.download and (self.action is None or not self.files):
            raise ValueError(f"{self.slug}: a download needs action and files")
        if self.kind is Kind.file_paper and self.url is None:
            raise ValueError(f"{self.slug}: a file_paper entry needs url")
        if self.carried and self.kind is not Kind.nothing_to_do:
            raise ValueError(f"{self.slug}: only a nothing_to_do entry can be carried")
        if (self.kind in GROUPED) != (self.group is not None):
            raise ValueError(
                f"{self.slug}: {self.kind} and group={self.group!r} disagree"
            )
        return self


class Curated(BaseModel):
    """The curated file."""

    as_of: str = Field(pattern=r"^\d{4}-\d{2}-\d{2}$")
    campaign_file: str
    bacteria_unserved_file: str
    groups: list[Group]
    entries: list[Entry]
    owner_actions: list[OwnerAction] = Field(default_factory=list)

    @model_validator(mode="after")
    def groups_resolve(self) -> Curated:
        """Every group id is unique and every grouped entry names a group of its kind."""
        ids = [g.id for g in self.groups]
        if len(ids) != len(set(ids)):
            raise ValueError("duplicate group id")
        by_id = {g.id: g for g in self.groups}
        for e in self.entries:
            if e.group is None:
                continue
            if e.group not in by_id:
                raise ValueError(f"{e.slug}: unknown group {e.group}")
            if by_id[e.group].kind is not e.kind:
                raise ValueError(f"{e.slug}: group {e.group} is not a {e.kind}")
        return self


class BacteriaRow(BaseModel):
    """A row of the bacterial unserved table."""

    rank: int
    row_name: str
    doi: str
    slug: str
    organism: Organism
    status: str
    held: str
    reason: str


class CampaignRow(BaseModel):
    """A dataset of the running campaign."""

    row_name: str
    doi: str
    slug: str
    organism: Organism


class PullRequest(BaseModel):
    """An open pull request as ``gh pr list`` reports it."""

    number: int
    headRefName: str
    isDraft: bool
    statusCheckRollup: list[dict[str, object]]

    def green(self) -> bool:
        """At least one check ran and every check succeeded (or was skipped)."""
        if not self.statusCheckRollup:
            return False
        ok = {"SUCCESS", "NEUTRAL", "SKIPPED"}
        for c in self.statusCheckRollup:
            state = c.get("conclusion") or c.get("state")
            if state not in ok:
                return False
        return True


# ------------------------------------------------------------------ inputs


def load_inputs() -> tuple[
    Curated, list[CandidateRun], list[BacteriaRow], list[CampaignRow], list[PullRequest]
]:
    """Read the curated file, the state, the bacterial table, the campaign and the PRs."""
    load_dotenv(REPO / ".env")
    root = Path(os.environ["DATA_ROOT"]) / "torchcell-onboarding"
    curated = Curated.model_validate_json(CURATED.read_text())
    runs = all_runs()
    bacteria = [
        BacteriaRow.model_validate(r)
        for r in json.loads((root / curated.bacteria_unserved_file).read_text())
    ]
    campaign = [
        CampaignRow.model_validate(r)
        for r in json.loads((root / curated.campaign_file).read_text())
    ]
    out = subprocess.run(
        [
            "gh",
            "pr",
            "list",
            "--state",
            "open",
            "--limit",
            "400",
            "--json",
            "number,headRefName,isDraft,statusCheckRollup",
        ],
        cwd=REPO,
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    prs = [PullRequest.model_validate(p) for p in json.loads(out)]
    return curated, runs, bacteria, campaign, prs


def is_blocked(run: CandidateRun) -> bool:
    """The next stage to run has stopped blocked or failed."""
    nxt = run.next_stage()
    if nxt is None:
        return False
    return run.stages[nxt].status in (StageStatus.blocked, StageStatus.failed)


def blocks_onboarding(e: Entry, groups: dict[str, Group]) -> bool:
    """A manual action that holds up the dataset itself, not only its landing."""
    if e.kind not in MANUAL:
        return False
    if e.resolution is not None:
        return False
    if e.group is not None and (
        groups[e.group].blocks == "landing" or groups[e.group].resolution is not None
    ):
        return False
    return True


# ------------------------------------------------------------------ cross-check


def cross_check(
    curated: Curated,
    runs: list[CandidateRun],
    bacteria: list[BacteriaRow],
    campaign: list[CampaignRow],
    prs: list[PullRequest],
) -> list[str]:
    """Every problem that makes the curated file disagree with the pipeline."""
    problems: list[str] = []
    by_slug = {r.candidate.slug: r for r in runs}
    bact_by_doi = {b.doi.lower(): b for b in bacteria}
    groups = {g.id: g for g in curated.groups}
    campaign_slugs = {c.slug for c in campaign}
    pr_by_branch = {p.headRefName: p for p in prs}

    entries_by_slug: dict[str, list[Entry]] = defaultdict(list)
    for e in curated.entries:
        entries_by_slug[e.slug].append(e)

    # Every entry names a dataset that exists, consistently.
    for e in curated.entries:
        run = by_slug.get(e.slug)
        brow = bact_by_doi.get(e.doi.lower())
        if run is not None:
            c = run.candidate
            if c.organism != e.organism or c.doi.lower() != e.doi.lower():
                problems.append(
                    f"mismatch: {e.slug} organism/doi differ from state ({c.organism}, {c.doi})"
                )
            if c.row_name != e.row_name:
                problems.append(
                    f"mismatch: {e.slug} row_name differs from state ({c.row_name!r})"
                )
            if run.issue != e.issue or run.citation_key != e.citation_key:
                problems.append(
                    f"mismatch: {e.slug} issue/citation_key differ from state "
                    f"({run.issue}, {run.citation_key})"
                )
        elif brow is not None:
            if brow.organism != e.organism or brow.row_name != e.row_name:
                problems.append(
                    f"mismatch: {e.slug} organism/row_name differ from the bacterial table"
                )
        else:
            problems.append(
                f"unknown: {e.slug} ({e.doi}) is in neither the state nor the bacterial table"
            )

    # Coverage.
    for run in runs:
        slug = run.candidate.slug
        if is_blocked(run) and not entries_by_slug.get(slug):
            nxt = run.next_stage()
            problems.append(f"uncovered: {slug} is blocked at {nxt} and has no entry")
    # A dataset that passed every stage has a pull request and no manual action; the
    # landing decision lists it from the pull requests, so it needs no entry.
    finished_slugs = {r.candidate.slug for r in runs if r.next_stage() is None}
    finished_dois = {r.candidate.doi.lower() for r in runs if r.next_stage() is None}
    for crow in campaign:
        if crow.slug not in finished_slugs and not entries_by_slug.get(crow.slug):
            problems.append(f"uncovered: campaign dataset {crow.slug} has no entry")
    dois_with_entries = {e.doi.lower() for e in curated.entries}
    for b in bacteria:
        if b.doi.lower() not in dois_with_entries | finished_dois:
            problems.append(
                f"uncovered: bacterial row {b.row_name!r} ({b.doi}) has no entry"
            )

    # Staleness and kind rules, per dataset.
    for slug, es in entries_by_slug.items():
        kinds = {e.kind for e in es}
        if Kind.nothing_to_do in kinds and len(kinds) > 1:
            problems.append(
                f"conflict: {slug} is nothing_to_do and also {sorted(k.value for k in kinds)}"
            )
        run = by_slug.get(slug)
        if run is not None:
            pr = pr_by_branch.get(run.candidate.branch)
            for e in es:
                if not blocks_onboarding(e, groups):
                    continue
                if pr is not None and pr.green():
                    problems.append(
                        f"stale: {slug} has a green PR #{pr.number} but is still listed as {e.kind.value}"
                    )
                elif run.next_stage() is None:
                    problems.append(
                        f"stale: {slug} passed every stage but is still listed as {e.kind.value}"
                    )
            if Kind.in_progress in kinds and is_blocked(run):
                if slug in campaign_slugs:
                    problems.append(
                        f"stale: {slug} is in_progress but the campaign left it blocked at {run.next_stage()}"
                    )
                elif not all(e.note for e in es if e.kind is Kind.in_progress):
                    problems.append(
                        f"in_progress: {slug} is blocked and not in the campaign; its note must name the route"
                    )
        elif Kind.in_progress in kinds:
            problems.append(f"in_progress: {slug} has no pipeline state")
        for e in es:
            brow = bact_by_doi.get(e.doi.lower())
            if (
                e.kind is Kind.file_paper
                and brow is not None
                and brow.held == "database, with PDF"
            ):
                problems.append(
                    f"stale: {slug} is now filed in Zotero with a PDF ({brow.held})"
                )
            if (
                e.kind is Kind.decision
                and brow is not None
                and brow.status != "candidate"
                and e.evidence != brow.reason
            ):
                problems.append(
                    f"stale: {slug} quotes a reason the bacterial table no longer gives ({brow.reason!r})"
                )

    # Links must survive \url in a table cell.
    for e in curated.entries:
        for u in (e.url,):
            if u is not None and not URL_OK.fullmatch(u):
                problems.append(
                    f"url: {e.slug} has a URL with a character LaTeX cannot carry: {u}"
                )
    for g in curated.groups:
        for link in g.links:
            if not URL_OK.fullmatch(link.url):
                problems.append(f"url: group {g.id} link {link.url}")
        n = sum(1 for e in curated.entries if e.group == g.id)
        if g.scope == "entries" and n == 0:
            problems.append(f"group: {g.id} has no entry")
        if g.scope == "all_green_dataset_prs" and n != 0:
            problems.append(
                f"group: {g.id} takes its datasets from the PRs and must have no entry"
            )
    return problems


# ------------------------------------------------------------------ LaTeX

URL_OK = re.compile(r"https?://[A-Za-z0-9._~:/?=+\-!*'()@,;]+")
# A URL, or a mirror path that starts with a citation key, inside free text.
LINK_IN_TEXT = re.compile(
    r"(?P<url>https?://[^\s\"]*[^\s\".,;)])"
    r"|(?P<path>\b[a-z][A-Za-z-]*\d{4}[a-z]?/[A-Za-z0-9_./-]*[A-Za-z0-9_](?::\d+)?)"
)
MATH = {
    "Δ": r"\ensuremath{\Delta}",
    "∆": r"\ensuremath{\Delta}",
    "α": r"\ensuremath{\alpha}",
    "×": r"\ensuremath{\times}",
    "±": r"\ensuremath{\pm}",
    "≥": r"\ensuremath{\geq}",
    "μ": r"\ensuremath{\mu}",
    "–": "--",
    "’": "'",
}
ESCAPE = {
    "\\": r"\textbackslash{}",
    "&": r"\&",
    "%": r"\%",
    "$": r"\$",
    "#": r"\#",
    "_": r"\_",
    "{": r"\{",
    "}": r"\}",
    "~": r"\textasciitilde{}",
    "^": r"\textasciicircum{}",
    "<": r"\textless{}",
    ">": r"\textgreater{}",
    '"': "''",
}


def _escape_plain(s: str) -> str:
    out = []
    for ch in s:
        if ch in ESCAPE:
            out.append(ESCAPE[ch])
        elif ch in MATH:
            out.append(MATH[ch])
        elif ord(ch) < 128:
            out.append(ch)
        else:
            raise ValueError(f"no LaTeX mapping for {ch!r} in {s!r}")
    return "".join(out)


def tex(s: str) -> str:
    r"""Escape free text; URLs become clickable \url links, mirror paths breakable \file."""
    parts: list[str] = []
    pos = 0
    for m in LINK_IN_TEXT.finditer(s):
        parts.append(_escape_plain(s[pos : m.start()]))
        url, path = m.group("url"), m.group("path")
        if url is not None:
            if not URL_OK.fullmatch(url):
                raise ValueError(f"URL LaTeX cannot carry: {url}")
            parts.append(r"\url{" + url + "}")
        else:
            parts.append(r"\file{" + path + "}")
        pos = m.end()
    parts.append(_escape_plain(s[pos:]))
    return _quotes("".join(parts))


def _quotes(s: str) -> str:
    """Straight double quotes were escaped to '' ; open the ones that start a quote."""
    return re.sub(r"(^|[\s(\[:;,])''", r"\1``", s)


def full_stop(t: str) -> str:
    """End a rendered phrase with a period unless it already ends a sentence or quote."""
    return t if t.endswith((".", "?", "!", "''", ")")) else t + "."


def issue_link(n: int | None) -> str:
    """The tracking issue as a clickable link, or "no issue"."""
    if n is None:
        return "no issue"
    return rf"\href{{{GITHUB}/issues/{n}}}{{issue~\#{n}}}"


def dataset_cell(e: Entry) -> str:
    """Name, organism and issue of a dataset."""
    return (
        rf"\textbf{{{tex(e.row_name)}}}\newline {ORGANISM_TEX[e.organism]}"
        rf" \textperiodcentered{{}} {issue_link(e.issue)}"
    )


def also_cell(e: Entry, entries_by_slug: dict[str, list[Entry]]) -> str:
    """Where else the same dataset appears."""
    other = sorted(
        {
            x.kind
            for x in entries_by_slug[e.slug]
            if x.kind is not e.kind and x.kind in MANUAL
        },
        key=lambda k: list(Kind).index(k),
    )
    if not other:
        return ""
    refs = ", ".join(
        rf"{SECTION_NAME[k]} (Sec.~\ref{{{SECTION_LABEL[k]}}})" for k in other
    )
    return rf"\newline\emph{{Also: {refs}.}}"


HEADER = f"%% GENERATED FILE -- do not hand-edit.\n%% SOURCE: {THIS}\n"


def row_shade(number: int, highlighted: bool) -> str:
    """Even rows are shaded so the eye can hold a row; a highlight keeps its hue.

    The same two-tier scheme the LASER and SPELL publication documents use: yellow
    (the repo palette's yellow fill) marks a row that matters more than its
    neighbours, one step darker on every second row, and an ordinary row alternates
    against a gray band.
    """
    if highlighted:
        return r"\rowcolor{omthl}" if number % 2 else r"\rowcolor{omthlalt}"
    return "" if number % 2 else r"\rowcolor{omtband}"


def longtable(
    label: str,
    caption: str,
    colspec: str,
    head: list[str],
    rows: list[str],
    highlight: frozenset[int] = frozenset(),
) -> str:
    """A footnotesize longtable with its numbered caption above it, rows banded.

    ``highlight`` holds the 1-based positions of the rows to shade yellow instead of
    the gray band.
    """
    h = " & ".join(rf"\textbf{{{x}}}" for x in head) + r" \\"
    n = len(head)
    body = "\n\\addlinespace[4pt]\n".join(
        row_shade(i, i in highlight) + row for i, row in enumerate(rows, 1)
    )
    return (
        HEADER
        + "\\begingroup\n\\footnotesize\n\\setlength{\\tabcolsep}{4pt}\n"
        + "\\renewcommand{\\arraystretch}{1.12}\n"
        + f"\\begin{{longtable}}{{{colspec}}}\n"
        + f"\\caption[]{{{caption}}}\n\\label{{{label}}}\\\\\n"
        + f"\\toprule\n{h}\n\\midrule\n\\endfirsthead\n"
        + f"\\multicolumn{{{n}}}{{@{{}}l}}{{\\footnotesize\\emph{{Table~\\ref{{{label}}}, continued}}}}\\\\\n"
        + f"\\toprule\n{h}\n\\midrule\n\\endhead\n\\bottomrule\n\\endfoot\n"
        + body
        + "\n\\end{longtable}\n\\endgroup\n"
    )


def sort_key(e: Entry) -> tuple[int, str]:
    """Yeast first, then E. coli, then P. putida; by row name within an organism."""
    return (ORGANISMS.index(e.organism), e.row_name.lower())


def write_tables(
    curated: Curated,
    runs: list[CandidateRun],
    bacteria: list[BacteriaRow],
    campaign: list[CampaignRow],
    prs: list[PullRequest],
) -> dict[str, dict[str, int]]:
    """Write every table and return the counts by row and organism."""
    TABLES.mkdir(parents=True, exist_ok=True)
    groups = {g.id: g for g in curated.groups}
    entries_by_slug: dict[str, list[Entry]] = defaultdict(list)
    for e in curated.entries:
        entries_by_slug[e.slug].append(e)
    by_kind: dict[Kind, list[Entry]] = defaultdict(list)
    for e in curated.entries:
        by_kind[e.kind].append(e)
    pr_by_branch = {p.headRefName: p for p in prs}
    campaign_slugs = {c.slug for c in campaign}

    # ---------------- the three tables: open, decided, next build
    def short(e: Entry) -> str:
        return tex(e.row_name.split(" (")[0])

    def names(es: list[Entry]) -> str:
        seen: list[str] = []
        for e in sorted(es, key=sort_key):
            label = rf"{short(e)} ({issue_link(e.issue)})" if e.issue else short(e)
            if label not in seen:
                seen.append(label)
        return ", ".join(seen)

    def group_members(g: Group) -> list[Entry]:
        return [e for e in curated.entries if e.group == g.id]

    def numbered(items: list[str]) -> str:
        return r"\newline ".join(
            rf"\textbf{{{i}.}} {x}" for i, x in enumerate(items, 1)
        )

    open_rows: list[str] = []
    for a in curated.owner_actions:
        where = ""
        if a.where:
            where = rf"\path{{{a.where}}}" if a.where.startswith("/") else tex(a.where)
        open_rows.append(
            rf"\textbf{{{tex(a.title)}}}\newline {tex(a.do)} & {where} & {tex(a.why)} \\"
        )
    for e in sorted(by_kind[Kind.download], key=sort_key):
        if e.resolution is not None:
            continue
        assert e.url is not None
        verb = {"download": "Download", "request": "Ask for", "decide": "Decide"}[
            e.action or "download"
        ]
        open_rows.append(
            rf"\textbf{{{short(e)}: {verb.lower()}}}\newline "
            rf"{numbered([tex(f) for f in e.files])} & \url{{{e.url}}} & "
            rf"{tex(e.note or '')} \\"
        )
    for e in sorted(by_kind[Kind.file_paper], key=sort_key):
        assert e.url is not None
        open_rows.append(
            rf"\textbf{{{short(e)}: file the paper}}\newline Download the article PDF "
            rf"and add it to \texttt{{{ZOTERO_COLLECTION[e.organism]}}} in the group "
            rf"library. & \url{{{e.url}}} & {tex(e.what)} \\"
        )
    for g in curated.groups:
        if g.resolution is not None:
            continue
        left = rf"\textbf{{{tex(g.title)}}}\newline {tex(g.ask or g.ruling)}"
        for letter, opt in zip("ABCD", g.options, strict=False):
            left += (
                rf"\newline\textbf{{{letter}.}} \emph{{{tex(opt.choice)}}} "
                rf"-- {tex(opt.consequence)}"
            )
        where = r"\newline ".join(
            rf"\href{{{lk.url}}}{{{tex(lk.label)}}}" for lk in g.links
        )
        why = names(group_members(g))
        if g.example:
            why += rf"\newline {tex(g.example)}"
        open_rows.append(rf"{left} & {where} & {why} \\")
    (TABLES / "t2-open.tex").write_text(
        HEADER
        + "\\noindent Nothing is asked of a person as of "
        + curated.as_of
        + ".\n"
        if not open_rows
        else longtable(
            "tab:open",
            r"\textbf{What is left for a person.} One row per action. The middle column "
            r"is the page, path or command the action uses; the right column names what "
            r"the action unblocks.",
            r"@{}L{78mm} L{44mm} L{54mm}@{}",
            ["Action", "Where", "What it unblocks"],
            open_rows,
        )
    )

    basis_word = {"owner": "owner", "judgment": "judgment", "source": "source"}
    decided_rows: list[str] = []
    judged: set[int] = set()

    def decided_row(title: str, members: str, r: Resolution) -> None:
        left = rf"\textbf{{{tex(title)}}}"
        if members:
            left += rf"\newline {members}"
        nxt = tex(r.next_step) if r.next_step else ""
        decided_rows.append(
            rf"{left} & {tex(r.decision)} & {basis_word[r.basis]} & {nxt} \\"
        )
        if r.basis == "judgment":
            judged.add(len(decided_rows))

    for g in curated.groups:
        if g.resolution is not None and g.resolution.status != "next_build":
            decided_row(g.title, names(group_members(g)), g.resolution)
    for e in sorted(curated.entries, key=sort_key):
        if e.resolution is not None and e.resolution.status != "next_build":
            decided_row(e.row_name.split(" (")[0], issue_link(e.issue), e.resolution)
    (TABLES / "t3-decided.tex").write_text(
        longtable(
            "tab:decided",
            r"\textbf{Settled on " + curated.as_of + r".} One row per item that was a "
            r"manual action. \emph{Basis} is \emph{owner} for a comment the owner left on "
            r"the build of 2026-12-16, \emph{source} where a paper or a file settles it, "
            r"and \emph{judgment} for a call made where the owner left the item open; "
            r"judgment rows are shaded yellow and are the ones to overrule.",
            r"@{}L{40mm} L{74mm} L{14mm} L{44mm}@{}",
            ["Item and datasets", "Decision", "Basis", "What happens now"],
            decided_rows,
            frozenset(judged),
        )
    )

    by_bucket: dict[str, list[str]] = defaultdict(list)
    for g in curated.groups:
        r = g.resolution
        if r is not None and r.status == "next_build":
            assert r.bucket is not None
            line = rf"\textbf{{{tex(g.title)}}} ({names(group_members(g))}): {tex(r.decision)}"
            if r.next_step:
                line += " " + tex(r.next_step)
            by_bucket[r.bucket].append(line)
    for e in sorted(curated.entries, key=sort_key):
        r = e.resolution
        if r is not None and r.status == "next_build":
            assert r.bucket is not None
            line = rf"\textbf{{{short(e)}}} ({issue_link(e.issue)}): {tex(r.decision)}"
            if r.next_step:
                line += " " + tex(r.next_step)
            by_bucket[r.bucket].append(line)
    next_rows = [
        rf"\textbf{{{BUCKET_TITLE[b]}}} & "
        + r"\par\smallskip ".join(by_bucket[b])
        + r" \\"
        for b in BUCKET_TITLE
        if by_bucket[b]
    ]
    (TABLES / "t4-next-build.tex").write_text(
        longtable(
            "tab:next",
            r"\textbf{Set aside for the next build.} Nothing here is asked of anyone "
            r"now. Each pile is worked as one batch once it is large enough or once the "
            r"work it names is built.",
            r"@{}L{36mm} L{140mm}@{}",
            ["Pile", "Items, each with what it waits for"],
            next_rows,
        )
    )

    # ---------------- nothing to do
    rows = []
    for e in sorted(by_kind[Kind.nothing_to_do], key=sort_key):
        if e.carried:
            continue
        note = rf"\newline {tex(e.note)}" if e.note else ""
        rows.append(f"{dataset_cell(e)} & {tex(e.what)}{note} \\\\")
    (TABLES / "t7-nothing.tex").write_text(
        longtable(
            "tab:nothing",
            r"\textbf{Datasets with nothing a person can do.} The source releases no "
            r"per-record values, the source is gone, or the values are already served.",
            r"@{}L{48mm} L{128mm}@{}",
            ["Dataset", "Reason"],
            rows,
        )
    )

    # ---------------- in progress (names only)
    names = []
    moving = by_kind[Kind.in_progress] + [
        e for e in by_kind[Kind.nothing_to_do] if e.carried
    ]
    for e in sorted(moving, key=sort_key):
        manual = any(x.kind in MANUAL for x in entries_by_slug[e.slug])
        mark = r"$^{*}$" if manual else ""
        where = "" if e.slug in campaign_slugs else r"$^{\dagger}$"
        names.append(f"{tex(e.row_name)}{mark}{where} ({ORGANISM_TEX[e.organism]})")
    (TABLES / "t8-in-progress.tex").write_text(
        HEADER
        + "\\begin{itemize}[leftmargin=1.2em,itemsep=0pt,topsep=2pt]\n"
        + "".join(f"\\item {n}\n" for n in names)
        + "\\end{itemize}\n"
    )

    # ---------------- counts
    counts: dict[str, dict[str, int]] = {}

    def put(name: str, slugs_by_org: dict[str, set[str]]) -> None:
        counts[name] = {o: len(slugs_by_org.get(o, set())) for o in ORGANISMS}

    started: dict[str, set[str]] = defaultdict(set)
    open_pr: dict[str, set[str]] = defaultdict(set)
    green_pr: dict[str, set[str]] = defaultdict(set)
    for r in runs:
        started[r.candidate.organism].add(r.candidate.slug)
        pr = pr_by_branch.get(r.candidate.branch)
        if pr is not None:
            open_pr[r.candidate.organism].add(r.candidate.slug)
            if pr.green():
                green_pr[r.candidate.organism].add(r.candidate.slug)
    state_dois = {r.candidate.doi.lower() for r in runs}
    not_started: dict[str, set[str]] = defaultdict(set)
    for b in bacteria:
        if b.doi.lower() not in state_dois:
            not_started[b.organism].add(b.doi.lower())
    put("Started (a pipeline state exists)", started)
    put("Bacterial table rows not yet started", not_started)
    put("With an open pull request", open_pr)
    put("with green CI", green_pr)

    def datasets(pred: Callable[[Entry], bool]) -> dict[str, set[str]]:
        out: dict[str, set[str]] = defaultdict(set)
        for e in curated.entries:
            if pred(e):
                out[e.organism].add(e.slug)
        return out

    def of_kind(kind: Kind) -> Callable[[Entry], bool]:
        return lambda e: e.kind is kind

    manual_any = datasets(lambda e: blocks_onboarding(e, groups))
    put("Held up by a manual action (any kind)", manual_any)
    for k, name in [
        (Kind.download, "download in a browser"),
        (Kind.file_paper, "file a paper in Zotero"),
        (Kind.strain_ruling, "strain ruling"),
        (Kind.genome, "genome to deposit"),
    ]:
        put(name, datasets(of_kind(k)))
    put(
        "decision",
        datasets(lambda e: e.kind is Kind.decision and blocks_onboarding(e, groups)),
    )
    put(
        "Decision before landing only",
        datasets(
            lambda e: (
                e.kind is Kind.decision
                and not blocks_onboarding(e, groups)
                and not any(
                    blocks_onboarding(x, groups) for x in entries_by_slug[e.slug]
                )
            )
        ),
    )
    put(
        "Nothing a person can do",
        datasets(lambda e: e.kind is Kind.nothing_to_do and not e.carried),
    )
    put(
        "In progress, no action needed",
        datasets(
            lambda e: (
                (e.kind is Kind.in_progress or e.carried)
                and not any(x.kind in MANUAL for x in entries_by_slug[e.slug])
            )
        ),
    )

    indent = {
        "with green CI",
        "download in a browser",
        "file a paper in Zotero",
        "strain ruling",
        "genome to deposit",
        "decision",
    }
    trows = []
    for name, by_org in counts.items():
        label = (r"\quad " + name) if name in indent else name
        vals = [by_org[o] for o in ORGANISMS]
        trows.append(
            f"{label} & " + " & ".join(str(v) for v in vals) + f" & {sum(vals)} \\\\"
        )
    table = (
        HEADER
        + "\\begin{table}[H]\n\\centering\n\\footnotesize\n\\setlength{\\tabcolsep}{4pt}\n"
        + "\\caption{\\textbf{Datasets by state and by kind of manual action.} A dataset "
        + "with actions of two kinds counts once in each kind and once in \\emph{any kind}. "
        + "\\emph{Decision before landing only} counts datasets whose only open item is a "
        + "decision that holds up their pull request (Sec.~\\ref{sec:decision}). The landing "
        + f"question D1 is not counted per dataset. State, pull requests and tables as of {curated.as_of}.}}\n"
        + "\\label{tab:counts}\n"
        + "\\begin{tabular}{@{}l r r r r@{}}\n\\toprule\n"
        + r"\textbf{Datasets} & \org{S.~cerevisiae} & \org{E.~coli} & \org{P.~putida} & \textbf{Total} \\"
        + "\n\\midrule\n"
        + "\n".join(trows)
        + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n"
    )
    (TABLES / "t1-counts.tex").write_text(table)

    macros = {
        "omtAsOf": curated.as_of,
        "omtNStarted": sum(counts["Started (a pipeline state exists)"].values()),
        "omtNManual": sum(counts["Held up by a manual action (any kind)"].values()),
        "omtNDownload": len({e.slug for e in by_kind[Kind.download]}),
        "omtNOpen": len(open_rows),
        "omtNDecided": len(decided_rows),
        "omtNJudged": len(judged),
        "omtNNextBuild": sum(len(v) for v in by_bucket.values()),
        "omtNZotero": len({e.slug for e in by_kind[Kind.file_paper]}),
        "omtNStrainGroups": sum(
            1 for g in curated.groups if g.kind is Kind.strain_ruling
        ),
        "omtNGenomeGroups": sum(1 for g in curated.groups if g.kind is Kind.genome),
        "omtNDecisions": sum(1 for g in curated.groups if g.kind is Kind.decision),
        "omtNNothing": len(
            {e.slug for e in by_kind[Kind.nothing_to_do] if not e.carried}
        ),
        "omtNInProgress": len({e.slug for e in moving}),
        "omtCampaign": tex(curated.campaign_file),
    }
    (TABLES / "counts.tex").write_text(
        HEADER + "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in macros.items())
    )
    return counts


def main() -> int:
    """Cross-check, then write the tables and print the counts."""
    curated, runs, bacteria, campaign, prs = load_inputs()
    problems = cross_check(curated, runs, bacteria, campaign, prs)
    if problems:
        print(f"{len(problems)} problem(s); nothing written:", file=sys.stderr)
        for p in problems:
            print(f"  {p}", file=sys.stderr)
        return 1
    counts = write_tables(curated, runs, bacteria, campaign, prs)
    print(f"{'':44s} {'scer':>5s} {'ecoli':>5s} {'pput':>5s} {'total':>5s}")
    for name, by_org in counts.items():
        vals = [by_org[o] for o in ORGANISMS]
        print(f"{name:44s} " + " ".join(f"{v:5d}" for v in vals) + f" {sum(vals):5d}")
    print(
        f"entries {len(curated.entries)}, groups {len(curated.groups)}; tables in {TABLES}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
