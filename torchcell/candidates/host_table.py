# torchcell/candidates/host_table.py
# [[torchcell.candidates.host_table]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/candidates/host_table.py
# Test file: tests/torchcell/candidates/test_host_table.py
"""Strain names a pipeline stage resolved, as committed data rows.

A host token written in ``torchcell/candidates/gates.py`` is a decision a person made
in Python. A name the onboarding pipeline's host stage resolves is instead one JSON
file, ``database/host_tokens/<organism>/<name>.json`` (a :class:`HostRow`), so that the
stage adds it through a reviewable commit on the dataset's own branch and two datasets
that resolve two names never touch the same file. ``gates.merge_host_rows`` turns the
rows into host tokens beside the hand-written ones and refuses a name that would map
to two references.

A row says one thing: the name a paper writes is a reference strain, either that
strain itself under another name (``same_strain``) or that strain plus the edits the
source states (a strain is its reference plus edits, owner 2026-12-08). It never
carries an assembly set: the set is the reference's, read from the reference's token
when the table is merged, so a reference that gains a genome later gives it to every
name placed on it.

Every row carries its evidence: at least one verbatim quote, pinned to a mirror file
by sha256 (``SourcedValue``), the citation key of the paper that writes the name, the
date, and what resolved it. :meth:`HostRow.alias` is the same fact in the shape the
strain-identity work consumes (name, citation key, reference, edits).
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Final

from pydantic import BaseModel, ConfigDict, Field, model_validator

from torchcell.sequence.genome.lookup import OrganismLabel, strain_key
from torchcell.verification.sourced import SourcedValue

REPO: Final = Path(__file__).resolve().parents[2]
HOST_TOKENS_DIR: Final = REPO / "database" / "host_tokens"

#: The directory each organism's rows are committed under.
ORGANISM_DIRS: Final[dict[str, str]] = {
    "E. coli": "ecoli",
    "P. putida": "pputida",
    "S. cerevisiae": "scerevisiae",
}


class _Frozen(BaseModel):
    """Frozen, closed records: a resolved name is evidence, never edited in place."""

    model_config = ConfigDict(frozen=True, extra="forbid")


def name_pattern(name: str) -> str:
    """The regex a resolved name is matched by: the whole name, on word boundaries.

    Written by code from the name, never by a model, so a row cannot match more than
    the name its evidence is about. ``FY4`` matches in ``the FY4 parent`` and not in
    ``FY46``; a name a person wants matched more loosely is a hand-written token.
    """
    return rf"(?<!\w){re.escape(name)}(?!\w)"


#: A part of a name that is a plain word: lowercase letters only, hyphenated or not
#: (``strains``, ``wild-type``). ``yph-499`` and ``sigma1278b`` are not plain words.
_PROSE_WORD: Final = re.compile(r"[a-z]{2,}(?:-[a-z]+)*")
_NAME_PARTS: Final = re.compile(r"[\s()\[\],;]+")


def strain_name_problem(name: str) -> str | None:
    """Why ``name`` is not a strain name, or None when it has a name's shape.

    A strain name is a code a source writes (``FY4``, ``ATCC 201388``, ``RM11-1a``,
    ``EthanolRed``). A phrase about strains (``FY derivative strains``) and a
    placeholder (``(no strain named in Ho 2018)``) are not names, and a model's
    wording is untrusted input, so the rule is on shape: split at whitespace and
    brackets, no part of a name is a lowercase word. A real
    name that breaks the rule (``BL21 star``) is a hand-written token, never a row.
    """
    if not name.strip():
        return "the name is empty"
    prose = [part for part in _NAME_PARTS.split(name) if _PROSE_WORD.fullmatch(part)]
    if not prose:
        return None
    return (
        f"{name!r} is a phrase, not a strain name (it holds the plain word"
        f"{'s' if len(prose) > 1 else ''} {', '.join(prose)}): a host is the name "
        "itself, as the source writes it"
    )


class StrainAlias(_Frozen):
    """A written strain name beside the reference it was placed on.

    The record the strain-identity work reads: two names whose reference and edits
    are equal are candidates for one strain, and the proof of equivalence is made
    there, by construction, not here.
    """

    name: str = Field(description="The strain name exactly as the source writes it.")
    citation_key: str = Field(description="The paper that writes the name.")
    reference: str = Field(description="The reference strain's name.")
    edits: tuple[str, ...] = Field(
        description="The edits on the reference, each as the source states it; empty "
        "when the name is the reference strain itself or the source states none."
    )


class HostRow(_Frozen):
    """One resolved strain name: the reference it is, and the quotes that say so."""

    name: str = Field(min_length=1, description="The name as the source writes it.")
    organism: OrganismLabel
    reference: str = Field(
        min_length=1,
        description="The reference strain: the name of a host token, or of a strain "
        "with no token yet (the name then resolves to no assembly set).",
    )
    same_strain: bool = Field(
        description="True when the name IS the reference strain under another name "
        "(a catalog number, a synonym); False when it is that reference plus edits."
    )
    edits: tuple[str, ...] = Field(
        default=(),
        description="The edits the source states, verbatim (a genotype string split "
        "at its alleles); typed by the loader, not here.",
    )
    evidence: tuple[SourcedValue, ...] = Field(
        min_length=1,
        description="Verbatim quotes, each pinned to a mirror file by sha256, that "
        "together name the written strain and its reference.",
    )
    citation_key: str = Field(
        min_length=1, description="The paper that writes the name."
    )
    resolved_on: str = Field(pattern=r"^\d{4}-\d{2}-\d{2}$")
    resolved_by: str = Field(
        min_length=1,
        description="What resolved it: the pipeline stage and its session, or a person.",
    )

    @model_validator(mode="after")
    def _one_fact(self) -> HostRow:
        not_a_name = strain_name_problem(self.name)
        if not_a_name is not None:
            raise ValueError(not_a_name)
        if not any(
            re.search(name_pattern(self.name), " ".join(e.quote.split()), re.IGNORECASE)
            for e in self.evidence
        ):
            raise ValueError(
                f"no quote of the row's evidence contains the name {self.name!r}"
            )
        if strain_key(self.name) == strain_key(self.reference):
            raise ValueError(
                f"{self.name!r} is its own reference: a reference strain is a host "
                "token or a genome source row, not a resolved name"
            )
        if self.same_strain and self.edits:
            raise ValueError(
                f"{self.name!r}: the reference strain itself carries no edits"
            )
        return self

    def alias(self) -> StrainAlias:
        """The row as the strain-identity work reads it."""
        return StrainAlias(
            name=self.name,
            citation_key=self.citation_key,
            reference=self.reference,
            edits=self.edits,
        )


def row_filename(name: str) -> str:
    """The file a name's row is committed as: the name with path characters replaced."""
    return re.sub(r"[^\w.\-]+", "-", name).strip("-") + ".json"


def row_path(row: HostRow, directory: Path = HOST_TOKENS_DIR) -> Path:
    """Where one row is committed: ``<organism>/<name>.json``."""
    return directory / ORGANISM_DIRS[row.organism] / row_filename(row.name)


def load_rows(directory: Path = HOST_TOKENS_DIR) -> tuple[HostRow, ...]:
    """Every committed row, in path order; a row filed under another name raises."""
    rows = []
    for path in sorted(directory.glob("*/*.json")):
        row = HostRow.model_validate_json(path.read_text())
        if row_path(row, directory) != path:
            raise ValueError(
                f"{path} holds the row of {row.name!r} ({row.organism}), which is "
                f"filed as {row_path(row, directory)}"
            )
        rows.append(row)
    return tuple(rows)


def write_row(row: HostRow, directory: Path = HOST_TOKENS_DIR) -> Path:
    """Write a new row; a name that already has a row is refused."""
    path = row_path(row, directory)
    if path.exists():
        raise FileExistsError(
            f"{path} exists; a resolved name's row is never rewritten"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(row.model_dump_json(indent=2) + "\n")
    return path
