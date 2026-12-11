# torchcell/onboarding/host.py
# [[torchcell.onboarding.host]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/onboarding/host.py
# Test file: tests/torchcell/onboarding/test_host.py
"""Host resolution: what the pipeline does when the host gate (G2) does not pass.

Two sub-steps, each deterministic code with a typed result; the stage that drives
them is ``host`` in :mod:`torchcell.onboarding.stages`.

**STRAIN** (:func:`decide`). The stage's session reads the paper and returns one
``StrainResolution`` per strain name the gate could not place: the reference strain,
the edits, and the quotes that say so. Code then holds every claim to the mirror. A
quote must be in the file it names (whitespace aside), and the verified quotes must
between them contain the written name and the reference's name; each edit must sit in
a quote. A claim that fails any of these is ``undetermined``, with the reason, whatever
the session called it. A background nobody states is never inferred: a reference that
no quote names was reached by elimination, and that is ``undetermined`` too.

**GENOME** (:func:`genome_step`). For a reference with no assembly set in the tier,
the strain's public genome is looked up by name
(:mod:`torchcell.sequence.genome.lookup`). One annotated assembly is the genome: when
the tier already holds it the set is verified and used, otherwise it is fetched,
hash-pinned, deposited and read back (:mod:`torchcell.sequence.genome.provision`) and
its source row is written. A FASTA-only strain whose sequence the tier already holds
with a DERIVED annotation (the S288C models lifted onto it, labeled as derived;
decided 2026-12-10 on the owner's delegation) adopts that set the same way, as
``in_tier_derived``. FASTA only with no such set, several such sets, no assembly, and
several annotated assemblies are recorded and stop, each named for the owner.

:func:`resolve` runs both for one candidate and writes what they found into the
candidate's worktree, as one commit on its branch: a ``HostRow`` per resolved name
(``database/host_tokens``), a ``GenomeSourceRow`` per deposited or adopted set
(``database/genome_sources``), the verdict with G2 re-evaluated by code
(``python -m torchcell.candidates rehost``), and the stage's own record
(``database/host_resolutions/<citation_key>.json``, a :class:`HostStageRecord`). The
record lists every written name beside its reference and edits
(:meth:`HostStageRecord.aliases`), the shape the strain-identity work consumes.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Final, Literal

from pydantic import BaseModel, ConfigDict, Field

from torchcell.candidates import gates
from torchcell.candidates.host_table import (
    HostRow,
    StrainAlias,
    load_rows,
    name_pattern,
    row_path,
    strain_name_problem,
)
from torchcell.candidates.verdict import CandidateVerdict, G2Host
from torchcell.literature.manifest import sha256_file
from torchcell.onboarding.state import (
    CandidateRun,
    HostOutcomeKind,
    HostQuote,
    StatusTag,
    StrainResolution,
)
from torchcell.sequence.genome import lookup as genome_lookup
from torchcell.sequence.genome import provision
from torchcell.sequence.genome.lookup import (
    GenomeLookup,
    Organism,
    OrganismLabel,
    strain_key,
)
from torchcell.sequence.genome.provision import GenomeSourceRow, Readback
from torchcell.sequence.genome.registry import load_genome_manifest, verify_assembly_set
from torchcell.verification.report import Provenance
from torchcell.verification.sourced import SourcedValue

HOST_TOKENS_RELPATH: Final = "database/host_tokens"
SOURCES_RELPATH: Final = "database/genome_sources"
RESOLUTIONS_RELPATH: Final = "database/host_resolutions"
VERDICTS_RELPATH: Final = "database/candidates"
#: A quote shorter than this could be the strain name alone, found anywhere.
MIN_QUOTE_CHARS: Final = 20
#: G2 outcomes the stage can act on whatever the hosts are: a named host with no set,
#: or no host named at all (the session then states the hosts). Any other outstanding
#: outcome is acted on only for the hosts that still have no set
#: (:func:`unresolved_hosts`); a genome class, an annotation or a ruling is supplied
#: by no lookup.
ACTIONABLE_G2: Final = frozenset({"absent_provisionable", "absent_unnamed"})
OUTSTANDING: Final = frozenset({"fail", "blocked"})

GenomeOutcome = Literal[
    "in_tier",
    "in_tier_derived",
    "deposited",
    "several_annotated",
    "several_derived",
    "fasta_only",
    "none",
    "other_species",
]
BINOMIAL: Final = re.compile(r"[A-Z][a-z]+ [a-z]+")


class NoVerdict(FileNotFoundError):
    """The candidate's branch holds no committed verdict, so the stage has no input."""


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class GenomeResolution(_Frozen):
    """What the genome sub-step found and did for one reference strain."""

    reference: str
    outcome: GenomeOutcome
    assembly_set: str | None = Field(
        description="The set the reference now has in the tier; None when it stopped."
    )
    lookup: GenomeLookup
    readback: Readback | None = None
    source_row: str | None = Field(
        default=None, description="The source row written, relative to the worktree."
    )
    sequence_sets: tuple[str, ...] = Field(
        default=(),
        description="fasta_only, in_tier_derived and several_derived: sets the tier "
        "already holds for these assemblies' sequence. An annotation inside such a "
        "set is derived (lifted from another strain), not released by the source; "
        "one set with a derived annotation is adopted (in_tier_derived), and the G2 "
        "record of a host on it says the annotation is derived.",
    )

    @property
    def blocker(self) -> tuple[str, StatusTag] | None:
        """The line and tag this outcome leaves for the owner; None when a set exists."""
        found = self.lookup.summary
        if self.outcome == "other_species":
            return (
                f"host {self.reference}: the source states {self.lookup.organism}, "
                f"which is not the candidate's organism; looked up under that "
                f"species ({found}); nothing was deposited, because the host table "
                "places a strain of another species nowhere (the owner's decision)",
                StatusTag.needs_owner_decision,
            )
        if self.outcome == "fasta_only":
            held = (
                f"; the tier holds the sequence as {', '.join(self.sequence_sets)}, "
                "where any annotation is derived and not the source's"
                if self.sequence_sets
                else ""
            )
            return (
                f"host {self.reference}: FASTA only, no public gene annotation "
                f"({found}); the annotation has to be developed before a loader{held}",
                StatusTag.needs_annotation,
            )
        if self.outcome == "none":
            return (
                f"host {self.reference}: no public assembly carries this strain name "
                f"({len(self.lookup.queries)} queries; other strains returned: "
                f"{', '.join(self.lookup.other_strains) or 'none'})",
                StatusTag.needs_genome,
            )
        if self.outcome == "several_derived":
            return (
                f"host {self.reference}: FASTA only ({found}); the tier holds a "
                f"derived annotation on {len(self.sequence_sets)} of these assemblies "
                f"({', '.join(self.sequence_sets)}), and which one is the strain's "
                "reference is the owner's decision",
                StatusTag.needs_owner_decision,
            )
        if self.outcome == "several_annotated":
            return (
                f"host {self.reference}: several annotated assemblies ({found}); "
                "which one is the strain's reference is the owner's decision",
                StatusTag.needs_owner_decision,
            )
        return None


class HostResolution(_Frozen):
    """One strain name after both sub-steps: the reference, the evidence, the genome."""

    written_name: str
    citation_key: str = Field(description="The paper that writes the name.")
    outcome: HostOutcomeKind
    reference: str | None
    same_strain: bool
    edits: tuple[str, ...]
    evidence: tuple[SourcedValue, ...]
    assembly_set: str | None = Field(
        default=None, description="The reference's set in the tier, once it has one."
    )
    genome: GenomeResolution | None = None
    settling_source: str = ""
    problems: tuple[str, ...] = Field(
        default=(),
        description="Why code made a claimed resolution undetermined, one per defect.",
    )
    token_row: str | None = Field(
        default=None, description="The HostRow written, relative to the worktree."
    )
    name_verified: bool = Field(
        default=False,
        description="The written name has a strain name's shape and a verified "
        "quote writes it as a whole name. Only such a name is given to the gate: "
        "what a session returns is untrusted until the mirror shows it.",
    )
    placed_by: str | None = Field(
        default=None,
        description="Where the host table already places the name (the token's "
        "origin). The reference and the set are then the table's, the session's "
        "claim is not used, and no row is written.",
    )
    species: str | None = Field(
        default=None,
        description="The binomial a verified quote states for the strain when it "
        "is not the candidate's organism; the genome is looked up under it.",
    )

    def alias(self) -> StrainAlias | None:
        """The name beside its reference and edits; None while undetermined."""
        if self.reference is None:
            return None
        return StrainAlias(
            name=self.written_name,
            citation_key=self.citation_key,
            reference=self.reference,
            edits=self.edits,
        )


class HostStageRecord(_Frozen):
    """The host stage's output for one candidate, committed on its branch."""

    citation_key: str
    row_name: str
    organism: str
    resolved_on: str
    session_id: str
    model: str
    g2_before: str
    g2_after: str
    hosts: tuple[HostResolution, ...]

    def aliases(self) -> tuple[StrainAlias, ...]:
        """Every written name that has a reference, for the strain-identity work."""
        return tuple(a for a in (h.alias() for h in self.hosts) if a is not None)


def record_relpath(citation_key: str) -> str:
    """The stage record's path, relative to the worktree."""
    return f"{RESOLUTIONS_RELPATH}/{citation_key}.json"


def verdict_file(worktree: Path, citation_key: str) -> Path:
    """The candidate's committed verdict."""
    return worktree / VERDICTS_RELPATH / f"{citation_key}.json"


def gate_command(table: str, row_name: str, citation_key: str) -> str:
    """The command that writes a candidate's verdict, run in its worktree."""
    return (
        f'python -m torchcell.candidates gate --table {table} --row "{row_name}" '
        f"--citation-key {citation_key} --write"
    )


def read_verdict(worktree: Path, citation_key: str) -> CandidateVerdict:
    """The verdict as the worktree holds it; :class:`NoVerdict` when it holds none."""
    path = verdict_file(worktree, citation_key)
    if not path.is_file():
        raise NoVerdict(
            f"no committed verdict at {VERDICTS_RELPATH}/{citation_key}.json in "
            f"{worktree}: the host stage reads G2 from it and has no other input. "
            "`python -m torchcell.candidates gate --table <yeast|bacteria> --row "
            f'"<row name>" --citation-key {citation_key} --write` writes it'
        )
    return CandidateVerdict.model_validate_json(path.read_text())


def g2_line(verdict: CandidateVerdict) -> str:
    """G2 in one line: outcome, blocked kind, reason."""
    gate = verdict.gate("G2")
    kind = f":{gate.blocked_kind}" if gate.blocked_kind else ""
    return f"G2 {gate.outcome}{kind}: {gate.reason}"


def actionable(verdict: CandidateVerdict) -> bool:
    """Whether G2 is outstanding in a way the stage can act on.

    Decided per host, not by the worst host: one strain with no public genome (YS2
    in Liti 2009) makes G2 a refusal, and every other isolate that has no set yet is
    still a name to establish and a genome to look up.
    """
    if verdict.g2 is None or verdict.gate("G2").outcome not in OUTSTANDING:
        return False
    return verdict.g2.outcome in ACTIONABLE_G2 or bool(unresolved_hosts(verdict))


def deferrable(verdict: CandidateVerdict) -> bool:
    """Whether a gate stage may pass with G2 open and leave it to the host stage.

    Only a named host with no assembly set: that is the one G2 outcome that is not a
    refusal and that resolving a name or depositing a genome clears.
    """
    return verdict.g2 is not None and verdict.g2.outcome == "absent_provisionable"


def needs_session(verdict: CandidateVerdict) -> bool:
    """Whether a reading session could move G2: there is a name left to establish.

    A host with no assembly set is one, whatever else the verdict holds (a host with
    no public genome beside it does not stop the others); so is a verdict that names
    no host at all (the session then states the hosts). A G2 that is open with every
    named host resolved or refused (a mosaic of four parents, a set no genome class
    reads, only hosts with no public genome) is not: reading the paper again changes
    nothing, and the line goes to the owner as it stands.
    """
    if not actionable(verdict) or verdict.g2 is None:
        return False
    return bool(unresolved_hosts(verdict)) or not verdict.g2.hosts


def unresolved_hosts(verdict: CandidateVerdict) -> tuple[G2Host, ...]:
    """The hosts of the verdict's G2 that have no resolvable assembly set."""
    if verdict.g2 is None:
        return ()
    return tuple(h for h in verdict.g2.hosts if h.public and not h.resolvable)


def worktree_tokens(worktree: Path) -> tuple[gates.HostToken, ...]:
    """The host table as the candidate's branch holds it: its own data rows merged."""
    return gates.merge_host_rows(
        gates.HAND_HOSTS,
        load_rows(worktree / HOST_TOKENS_RELPATH),
        provision.load_source_rows(worktree / SOURCES_RELPATH),
        rows_dir=worktree / HOST_TOKENS_RELPATH,
        sources_dir=worktree / SOURCES_RELPATH,
    )


def reference_token(
    name: str, organism: str, tokens: tuple[gates.HostToken, ...]
) -> gates.HostToken | None:
    """The own-reference token a reference name denotes, by name then by pattern."""
    own = [t for t in tokens if t.organism == organism and t.reference is None]
    exact = next((t for t in own if strain_key(t.name) == strain_key(name)), None)
    if exact is not None:
        return exact
    return next((t for t in own if re.search(t.pattern, name, re.IGNORECASE)), None)


def locate(quote: str, text: str) -> str | None:
    """The passage of ``text`` that is ``quote`` up to whitespace, exactly as written.

    The session copies a passage and may reflow it; what is stored is the file's own
    slice, so the stored quote is a substring of the pinned bytes.
    """
    words = quote.split()
    if not words:
        return None
    found = re.search(r"\s+".join(re.escape(word) for word in words), text)
    return found.group(0) if found else None


def verified_quote(
    quote: HostQuote, value: str, library_root: Path
) -> tuple[SourcedValue | None, str]:
    """The quote pinned to its mirror file, or why it cannot be."""
    where = f"{quote.citation_key}/{quote.file}"
    key_dir = (library_root / quote.citation_key).resolve()
    path = (key_dir / quote.file).resolve()
    if not path.is_relative_to(key_dir) or not path.is_file():
        return None, f"{where} is not a file of the mirror"
    if len(" ".join(quote.quote.split())) < MIN_QUOTE_CHARS:
        return None, f"a quote of {where} is under {MIN_QUOTE_CHARS} characters"
    passage = locate(quote.quote, path.read_text(encoding="utf-8", errors="replace"))
    if passage is None:
        return None, f"a quote is not in {where}: {quote.quote[:80]!r}"
    return (
        SourcedValue(
            value=value,
            provenance=Provenance(
                source_uri=quote.file,
                citation_key=quote.citation_key,
                sha256=sha256_file(path),
                page=quote.location or None,
            ),
            quote=passage,
        ),
        "",
    )


def _says(needle: str, quotes: tuple[SourcedValue, ...]) -> bool:
    """Whether a quote holds ``needle`` verbatim, ignoring case and line breaks."""
    folded = " ".join(needle.split()).casefold()
    return any(folded in " ".join(q.quote.split()).casefold() for q in quotes)


def _names(strain: str, quotes: tuple[SourcedValue, ...]) -> bool:
    """Whether a quote names the strain as a whole name: ``W303a`` does not name ``W303``."""
    pattern = name_pattern(" ".join(strain.split()))
    return any(
        re.search(pattern, " ".join(q.quote.split()), re.IGNORECASE) for q in quotes
    )


def placing_token(
    name: str, organism: str, tokens: tuple[gates.HostToken, ...]
) -> gates.HostToken | None:
    """The token that already places ``name``, whole, on a reference with a set.

    The same reading the gate makes of a stated name (``gates.named_token``), held to
    the whole name: ``FY4`` is placed by the ``S288C`` token, ``BY4741 derivative
    strains`` is not placed by it, because what the token matched is not the name.
    """
    for token in tokens:
        if token.organism != organism or token.assembly_set is None:
            continue
        if token.name == name or gates.written_name(token, name) == name:
            return token
    return None


def stated_species(
    resolution: StrainResolution,
    name: str,
    organism: str,
    quotes: tuple[SourcedValue, ...],
) -> tuple[str | None, str]:
    """The other species a quote states for the strain, or why the claim fails.

    ``(None, "")`` when the session states none or states the candidate's own. A
    claimed species stands only as a full binomial that a verified quote naming the
    strain also writes, in full or with the genus abbreviated (``S. paradoxus``).
    """
    own = next(
        o.binomial for o in genome_lookup.ORGANISMS.values() if o.label == organism
    )
    species = " ".join(resolution.species.split())
    if not species or species == own:
        return None, ""
    if BINOMIAL.fullmatch(species) is None:
        return None, f"the species {species!r} is not a full binomial"
    genus, epithet = species.split()
    written = rf"(?<!\w)(?:{genus}|{genus[0]}\.)\s*{epithet}(?!\w)"
    naming = [q for q in quotes if _names(name, (q,))]
    if not any(re.search(written, " ".join(q.quote.split())) for q in naming):
        return None, (
            f"no verified quote that names {name!r} states the species {species!r}"
        )
    return species, ""


def decide(
    resolution: StrainResolution,
    *,
    citation_key: str,
    organism: str,
    tokens: tuple[gates.HostToken, ...],
    library_root: Path,
    gate_names: frozenset[str] = frozenset(),
) -> HostResolution:
    """Hold one session resolution to the mirror and the host table.

    What a session returns is untrusted input. The written name is checked first: it
    must have a strain name's shape (``strain_name_problem``) and a verified quote
    must write it as a whole name, or it is not a host and is never given to the
    gate. ``gate_names`` are the names the verdict's G2 already holds (strain keys):
    the gate asked about those itself, so a session that found nothing on one leaves
    it undetermined without a defect.

    A name the host table already places is resolved by the table, whatever the
    session claimed, because that is how the gate reads it. Any other name gets the
    resolution code stands behind: the session's own when every check holds (with
    the reference named as the table names it and the outcome set by whether that
    reference has an assembly set), else ``undetermined`` with one problem per
    defect.
    """
    name = resolution.written_name.strip()
    problems: list[str] = []
    evidence: list[SourcedValue] = []
    for quote in resolution.quotes:
        value, problem = verified_quote(
            quote, resolution.reference or name, library_root
        )
        if value is None:
            problems.append(problem)
        else:
            evidence.append(value)
    quotes = tuple(evidence)
    not_a_name = strain_name_problem(name)
    quoted = not_a_name is None and _names(name, quotes)
    asked = strain_key(name) in gate_names

    def undetermined(*more: str) -> HostResolution:
        return HostResolution(
            written_name=name,
            citation_key=citation_key,
            outcome="undetermined",
            reference=None,
            same_strain=False,
            edits=(),
            evidence=quotes,
            settling_source=resolution.settling_source,
            problems=(*problems, *more),
            name_verified=quoted,
        )

    if not_a_name is not None:
        return undetermined(not_a_name)
    unquoted = f"no verified quote contains the written name {name!r}"
    placed = placing_token(name, organism, tokens)
    if placed is not None:
        if not quoted and not asked:
            return undetermined(unquoted)
        same = gates.is_reference_name(placed, name)
        return HostResolution(
            written_name=name,
            citation_key=citation_key,
            outcome="resolved_to_existing_set",
            reference=gates.reference_of(placed),
            same_strain=same,
            edits=()
            if same
            else tuple(e for e in resolution.edits if _says(e, quotes)),
            evidence=quotes,
            assembly_set=placed.assembly_set,
            name_verified=quoted,
            placed_by=placed.origin or gates.HAND_ORIGIN,
        )
    if resolution.outcome == "undetermined" or not resolution.reference:
        if not quoted and not asked:
            return undetermined(unquoted)
        return undetermined()
    token = reference_token(resolution.reference, organism, tokens)
    reference = token.name if token is not None else resolution.reference.strip()
    held = gates.OWNER_HELD_HOSTS.get((organism, reference))
    if held is not None:
        return undetermined(f"{reference} is held for the owner: {held}")
    if not quotes:
        return undetermined("no quote of the resolution is in the mirror")
    if not quoted:
        problems.append(unquoted)
    names_reference = _names(resolution.reference, quotes) or (
        token is not None
        and any(re.search(token.pattern, q.quote, re.IGNORECASE) for q in quotes)
    )
    own_reference = strain_key(name) == strain_key(reference)
    if not own_reference and not names_reference:
        problems.append(
            f"no verified quote names the reference {reference!r}: a background "
            "reached by elimination is undetermined"
        )
    if not own_reference and strain_name_problem(reference) is not None:
        problems.append(str(strain_name_problem(reference)))
    for edit in resolution.edits:
        if not _says(edit, quotes):
            problems.append(f"the edit {edit!r} is in no verified quote")
    if own_reference and resolution.edits:
        problems.append(f"{name!r} is its own reference and cannot carry edits")
    rivals = [
        t
        for t in tokens
        if t.organism == organism
        and re.search(t.pattern, name, re.IGNORECASE)
        and gates.reference_of(t) != reference
    ]
    if rivals and not own_reference:
        problems.append(
            f"{name!r} already maps to {gates.reference_of(rivals[0])!r} "
            f"({rivals[0].origin or gates.HAND_ORIGIN}); one name never maps to two "
            "references"
        )
    species, no_species = stated_species(resolution, name, organism, quotes)
    if no_species:
        problems.append(no_species)
    if problems:
        return undetermined()
    assembly_set = token.assembly_set if token is not None else None
    return HostResolution(
        written_name=name,
        citation_key=citation_key,
        outcome="resolved_to_existing_set" if assembly_set else "resolved_needs_genome",
        reference=reference,
        same_strain=True if own_reference else resolution.same_strain,
        edits=() if own_reference else tuple(resolution.edits),
        evidence=quotes,
        assembly_set=assembly_set,
        name_verified=True,
        species=species,
    )


def genome_step(
    reference: str,
    organism: Organism,
    *,
    citation_key: str,
    staging_root: Path,
    data_root: str,
    sources_dir: Path,
    today: str,
    get: provision.Get = provision.direct_get,
    sites: tuple[genome_lookup.KnownSite, ...] | None = None,
    species: str | None = None,
) -> GenomeResolution:
    """Look a reference strain's genome up by name and bring it into the tier.

    Exactly one annotated public assembly is deposited (or, when the tier already
    holds it, verified and adopted) and its source row written to ``sources_dir``,
    which is what points the strain's host token at the set; every other outcome is
    returned as it was found, with nothing fetched.

    ``species`` is the binomial a verified quote states for the strain when it is
    not ``organism``. The lookup then runs under that species, and whatever it finds
    is returned as ``other_species`` with nothing deposited: the host table and the
    tier's set ids are per candidate-table organism, and where a strain of another
    species belongs is the owner's decision.
    """
    known = genome_lookup.load_sites() if sites is None else sites
    found = genome_lookup.lookup(
        reference,
        organism,
        looked_up_on=today,
        get=get,
        sites=known,
        species=species,
        spellings=genome_lookup.held_spellings(reference, organism, data_root),
    )
    if species is not None and species != organism.binomial:
        return GenomeResolution(
            reference=reference,
            outcome="other_species",
            assembly_set=None,
            lookup=found,
        )
    if found.chosen is None:
        if found.outcome == "annotated":
            raise ValueError(f"{reference}: an annotated lookup chose no candidate")
        held_sequence: dict[str, genome_lookup.AssemblyCandidate] = {}
        for candidate in found.candidates:
            if found.outcome != "fasta_only" or candidate.origin != "ncbi":
                continue
            held_set = provision.deposited_set(
                source_url=candidate.url, strain=candidate.strain, data_root=data_root
            )
            if held_set is not None:
                held_sequence[held_set] = candidate
        derived = [
            s for s in held_sequence if s in gates.DERIVED_ANNOTATION_ASSEMBLY_SETS
        ]
        if len(derived) == 1:
            return _adopt_derived(
                reference,
                organism,
                found,
                derived[0],
                held_sequence[derived[0]],
                citation_key=citation_key,
                data_root=data_root,
                sources_dir=sources_dir,
                today=today,
                sites=known,
            )
        return GenomeResolution(
            reference=reference,
            outcome="several_derived" if derived else found.outcome,
            assembly_set=None,
            lookup=found,
            sequence_sets=tuple(held_sequence),
        )
    by = (
        f"Found by name ({reference!r}, {organism.binomial}) on {today}: "
        f"{len(found.queries)} queries, the first {found.queries[0]}"
    )
    held = provision.deposited_set(
        source_url=genome_lookup.source_url(found.chosen, known),
        strain=found.chosen.strain,
        data_root=data_root,
    )
    source: provision.NcbiAssemblySource | provision.AuthorSiteSource
    if held is not None:
        # Deposited earlier from the same source: verified, never fetched again.
        verify_assembly_set(held, data_root)
        source = genome_lookup.adopted_source(
            load_genome_manifest(held, data_root), found.chosen, organism, known
        )
        back = provision.readback(held, data_root)
        outcome: GenomeOutcome = "in_tier"
        by += "; the tier already held the set and every member matched its sha256"
    else:
        source = genome_lookup.source_for(
            found.chosen,
            organism,
            found_by=by,
            staging_root=staging_root,
            get=get,
            sites=known,
        )
        back = provision.provision(source, staging_root, data_root, get)
        outcome = "deposited"
    row_file = provision.source_row_path(source.assembly_set, sources_dir)
    if not row_file.exists():
        provision.write_source_row(
            GenomeSourceRow(
                source=source,
                readback=back,
                found_by=by,
                deposited_on=today,
                citation_key=citation_key,
            ),
            sources_dir,
        )
    return GenomeResolution(
        reference=reference,
        outcome=outcome,
        assembly_set=source.assembly_set,
        lookup=found,
        readback=back,
        source_row=str(row_file),
    )


def _adopt_derived(
    reference: str,
    organism: Organism,
    found: GenomeLookup,
    held: str,
    candidate: genome_lookup.AssemblyCandidate,
    *,
    citation_key: str,
    data_root: str,
    sources_dir: Path,
    today: str,
    sites: tuple[genome_lookup.KnownSite, ...],
) -> GenomeResolution:
    """Adopt the one set the tier holds for a FASTA-only strain with a derived annotation.

    The set is verified sha256 by sha256 and its manifest must say its annotation is
    derived (:func:`torchcell.candidates.gates.derived_annotation_of` raises
    otherwise); its source row is written as for any adopted set. The read-back
    counts the released annotation only, so it reads as not annotated: the derived
    one is what G2 reports for a host on the set.
    """
    verify_assembly_set(held, data_root)
    manifest = load_genome_manifest(held, data_root)
    gates.derived_annotation_of(manifest)
    source = genome_lookup.adopted_source(manifest, candidate, organism, sites)
    by = (
        f"Found by name ({reference!r}, {organism.binomial}) on {today}: "
        f"{len(found.queries)} queries, the first {found.queries[0]}; FASTA only, "
        "and the tier already held the set with a DERIVED annotation (S288C models "
        "lifted by Liftoff), every member matching its sha256"
    )
    row_file = provision.source_row_path(source.assembly_set, sources_dir)
    back = provision.readback(held, data_root)
    if not row_file.exists():
        provision.write_source_row(
            GenomeSourceRow(
                source=source,
                readback=back,
                found_by=by,
                deposited_on=today,
                citation_key=citation_key,
            ),
            sources_dir,
        )
    return GenomeResolution(
        reference=reference,
        outcome="in_tier_derived",
        assembly_set=held,
        lookup=found,
        readback=back,
        source_row=str(row_file),
        sequence_sets=(held,),
    )


def host_row(
    resolution: HostResolution, organism: OrganismLabel, *, by: str, on: str
) -> HostRow:
    """The committed row of one resolved name that is not its own reference."""
    if resolution.reference is None:
        raise ValueError(f"{resolution.written_name}: an undetermined name has no row")
    return HostRow(
        name=resolution.written_name,
        organism=organism,
        reference=resolution.reference,
        same_strain=resolution.same_strain,
        edits=resolution.edits,
        evidence=resolution.evidence,
        citation_key=resolution.citation_key,
        resolved_on=on,
        resolved_by=by,
    )


def ensure_row(row: HostRow, directory: Path) -> Path:
    """Write the row unless the same resolution is already there; a different one raises."""
    path = row_path(row, directory)
    if path.exists():
        existing = HostRow.model_validate_json(path.read_text())
        if (existing.reference, existing.same_strain, existing.edits) != (
            row.reference,
            row.same_strain,
            row.edits,
        ):
            raise gates.HostCollision(
                f"{row.name!r} has a row at {path} that says {existing.reference!r} "
                f"with edits {existing.edits}; this resolution says {row.reference!r} "
                f"with edits {row.edits}"
            )
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(row.model_dump_json(indent=2) + "\n")
    return path


def in_worktree(worktree: Path, cmd: list[str]) -> subprocess.CompletedProcess[str]:
    """Run a command in the candidate's worktree with that checkout importable."""
    env = dict(os.environ)
    env["PYTHONPATH"] = str(worktree)
    return subprocess.run(cmd, cwd=worktree, env=env, capture_output=True, text=True)


def rehost(
    worktree: Path, citation_key: str, hosts: tuple[str, ...] = ()
) -> CandidateVerdict:
    """Re-evaluate G2 in the worktree, with its own code and its own host rows.

    The verdict file is rewritten only when G2 changed: a re-evaluation that finds
    what the stored verdict says leaves the file, its date and its commit alone.
    """
    path = verdict_file(worktree, citation_key)
    before_text = path.read_text()
    before = CandidateVerdict.model_validate_json(before_text)
    flags = [flag for host in hosts for flag in ("--host", host)]
    proc = in_worktree(
        worktree,
        [
            sys.executable, "-m", "torchcell.candidates", "rehost",
            "--citation-key", citation_key, "--write", *flags,
        ],
    )  # fmt: skip
    if proc.returncode != 0:
        raise RuntimeError(
            "python -m torchcell.candidates rehost failed in the worktree (a branch "
            "cut before the host stage has no such command: rebase it onto "
            "origin/main):\n" + "\n".join(proc.stderr.strip().splitlines()[-8:])
        )
    after = CandidateVerdict.model_validate_json(path.read_text())
    if after.gate("G2") == before.gate("G2") and after.g2 == before.g2:
        path.write_text(before_text)
        return before
    return after


def commit(worktree: Path, paths: list[str], subject: str) -> None:
    """Commit the named paths on the candidate's branch; a failure raises."""
    in_worktree(worktree, ["git", "add", "--", *paths])
    staged = in_worktree(
        worktree, ["git", "diff", "--cached", "--name-only", "--", *paths]
    )
    if not staged.stdout.strip():
        return
    done = in_worktree(worktree, ["git", "commit", "-m", subject, "--", *paths])
    if done.returncode != 0:
        raise RuntimeError(
            "commit failed: "
            + "\n".join((done.stdout + done.stderr).strip().splitlines()[-12:])
        )


def resolve(
    run: CandidateRun,
    resolutions: list[StrainResolution],
    *,
    organism: Organism,
    library_root: Path,
    data_root: str,
    staging_root: Path,
    today: str,
    session_id: str,
    model: str,
    get: provision.Get = provision.direct_get,
    sites: tuple[genome_lookup.KnownSite, ...] | None = None,
) -> HostStageRecord:
    """Both sub-steps for one candidate, written and committed in its worktree.

    Order matters for what a failure leaves behind: every claim is verified first
    (nothing written), then each reference that needs a genome is looked up and, when
    annotated, deposited (the tier and a source row), then the resolved names are
    written, G2 is re-evaluated by the worktree's own gate, and everything is one
    commit. Safe to run again on the same resolutions: an existing identical row is
    kept, a set already in the tier is adopted, and an unchanged verdict is not
    rewritten.
    """
    worktree = Path(run.worktree)
    key = str(run.citation_key)
    before = read_verdict(worktree, key)
    tokens = worktree_tokens(worktree)
    gate_names = frozenset(
        strain_key(n)
        for h in (before.g2.hosts if before.g2 is not None else ())
        for n in (h.name, h.written_as)
        if n
    )
    decided = [
        decide(
            r,
            citation_key=key,
            organism=organism.label,
            tokens=tokens,
            library_root=library_root,
            gate_names=gate_names,
        )
        for r in resolutions
    ]
    genomes: dict[str, GenomeResolution] = {}
    for decision in decided:
        reference = decision.reference
        if decision.outcome != "resolved_needs_genome" or reference is None:
            continue
        if reference not in genomes:
            genomes[reference] = genome_step(
                reference,
                organism,
                citation_key=key,
                staging_root=staging_root,
                data_root=data_root,
                sources_dir=worktree / SOURCES_RELPATH,
                today=today,
                get=get,
                sites=sites,
                species=decision.species,
            )
    by = f"onboarding host stage, session {session_id or 'unknown'} ({model})"
    hosts: list[HostResolution] = []
    written: list[str] = []
    for decision in decided:
        genome = genomes.get(decision.reference or "")
        if genome is not None and decision.outcome == "resolved_needs_genome":
            if genome.source_row is not None:
                written.append(str(Path(genome.source_row).relative_to(worktree)))
                genome = genome.model_copy(update={"source_row": written[-1]})
            decision = decision.model_copy(
                update={"genome": genome, "assembly_set": genome.assembly_set}
            )
        if (
            decision.reference is not None
            and decision.placed_by is None
            and strain_key(decision.written_name) != strain_key(decision.reference)
        ):
            path = ensure_row(
                host_row(decision, organism.label, by=by, on=today),
                worktree / HOST_TOKENS_RELPATH,
            )
            written.append(str(path.relative_to(worktree)))
            decision = decision.model_copy(update={"token_row": written[-1]})
        hosts.append(decision)
    # Only a name the mirror shows is given to the gate. The names the verdict
    # already holds are restated by the re-evaluation itself.
    after = rehost(
        worktree, key, tuple(h.written_name for h in hosts if h.name_verified)
    )
    record = HostStageRecord(
        citation_key=key,
        row_name=run.candidate.row_name,
        organism=organism.label,
        resolved_on=today,
        session_id=session_id,
        model=model,
        g2_before=g2_line(before),
        g2_after=g2_line(after),
        hosts=tuple(hosts),
    )
    relpath = record_relpath(key)
    (worktree / relpath).parent.mkdir(parents=True, exist_ok=True)
    (worktree / relpath).write_text(record.model_dump_json(indent=2) + "\n")
    commit(
        worktree,
        [*dict.fromkeys(written), relpath, f"{VERDICTS_RELPATH}/{key}.json"],
        f"feat(hosts): host resolution for {run.candidate.row_name}",
    )
    return record


def blockers(
    record: HostStageRecord, after: CandidateVerdict
) -> list[tuple[str, StatusTag]]:
    """What the stage leaves for the owner, one line and one tag each.

    Nothing when G2 is not outstanding: the gate was given every name the mirror
    shows and resolved each, so the stage ends where the gate does. Otherwise every
    undetermined name with what would settle it, every genome lookup that stopped,
    and, last, the G2 line itself (a set no genome class reads, a host the session
    returned nothing for).
    """
    if after.gate("G2").outcome not in OUTSTANDING:
        return []
    lines: list[tuple[str, StatusTag]] = []
    seen: set[str] = set()
    for host in record.hosts:
        if host.outcome == "undetermined":
            why = "; ".join(host.problems) or "no source read states its background"
            settle = host.settling_source or "not named by the session"
            lines.append(
                (
                    f"host {host.written_name}: undetermined ({why}); what would "
                    f"settle it: {settle}",
                    StatusTag.needs_owner_decision,
                )
            )
        blocker = host.genome.blocker if host.genome is not None else None
        if blocker is not None and blocker[0] not in seen:
            seen.add(blocker[0])
            lines.append(blocker)
    gate = after.gate("G2")
    tag = {
        "provision": StatusTag.needs_genome,
        "ingest": StatusTag.needs_genome,
        "annotation": StatusTag.needs_annotation,
    }.get(str(gate.blocked_kind), StatusTag.needs_owner_decision)
    lines.append((g2_line(after), tag))
    return lines
