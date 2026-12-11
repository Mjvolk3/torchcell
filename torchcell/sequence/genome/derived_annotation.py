# torchcell/sequence/genome/derived_annotation.py
# [[torchcell.sequence.genome.derived_annotation]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/sequence/genome/derived_annotation.py
# Test file: tests/torchcell/sequence/genome/test_derived_annotation.py

"""Derived annotation: gene models lifted from a reference onto a FASTA-only assembly.

A derived annotation is NOT a released annotation. No author and no database placed
these gene models on the target assembly; a liftover tool aligned the reference's genes
to it. Everything here exists to keep that distinction impossible to lose:

- :class:`DerivedAnnotationRecord` is the record a genome manifest carries for a derived
  GFF: the method, the tool and aligner versions, the exact arguments, the source
  annotation and its sha256, the target sequence and its sha256, the output and its
  sha256, and the per-genome liftover statistics measured on that output.
- :func:`write_derived_gff` writes the GFF with a ``#!derived-annotation`` header block
  and a fixed source column, so the file says what it is without its manifest.
- :func:`liftover_stats` and :func:`coordinate_agreement` are the measurements: what
  lifted, what did not, whether each lifted open reading frame is intact on the target,
  how close its protein is to the reference's, and (where the target has its own
  annotation) whether the lifted coordinates agree with it.

The module runs the tool by absolute path (:func:`run_liftoff`); the tool lives in its
own conda environment and is never imported.
"""

from __future__ import annotations

import gzip
import os
import re
import statistics
import subprocess
from collections.abc import Callable, Iterable, Iterator
from pathlib import Path
from typing import IO, Any, Final, Literal
from urllib.parse import unquote

from Bio import SeqIO
from Bio.Align import PairwiseAligner, substitution_matrices
from Bio.Data import CodonTable
from Bio.Seq import Seq
from pydantic import BaseModel, ConfigDict, Field

#: Source column of every feature row in a derived GFF.
DERIVED_GFF_SOURCE: Final = "Liftoff_derived"
#: First pragma of the header block; a reader tests for this line.
DERIVED_GFF_PRAGMA: Final = "#!derived-annotation true"
#: The warning the header and the manifest record both carry.
DERIVED_WARNING: Final = (
    "NOT A RELEASED ANNOTATION. No author or database released gene models for this "
    "assembly; these were placed by aligning a reference annotation to it."
)

#: The Python hash seed every Liftoff run is given. MEASURED (slurm jobs 8925 and 8926,
#: 2026-12-08, SK1): with the seed left random, six lifts gave three different outputs,
#: differing only in WHICH identical paralog's name lands on which locus; with the seed
#: fixed at 0, six lifts (three at one thread, three at sixteen) were byte-identical.
LIFTOFF_HASH_SEED: Final = 0

#: The gene-level feature types of the SGD GFF that are lifted, each with its children.
#: ``transposable_element_gene`` is deliberately absent: 89 of the 91 in R64-4-1 are
#: children of an ``LTR_retrotransposon``, a Ty insertion whose position is specific to
#: S288C, so a lifted Ty gene would assert an insertion the target may not carry.
SGD_GENE_LEVEL_TYPES: Final[tuple[str, ...]] = (
    "gene",
    "pseudogene",
    "blocked_reading_frame",
    "tRNA_gene",
    "ncRNA_gene",
    "snoRNA_gene",
    "snRNA_gene",
    "rRNA_gene",
    "telomerase_RNA_gene",
)
#: The SGD GFF's name for the mitochondrial chromosome.
SGD_MITO_SEQID: Final = "chrmt"
#: NCBI translation tables: standard nuclear, and yeast mitochondrial.
NUCLEAR_TABLE: Final = 1
MITO_TABLE: Final = 3

_S288C_ORF = re.compile(r"^(Y[A-P][LR]\d{3}[WC](-[A-Z])?|Q\d{4})$")
_NCBI_S288C_NOTE = re.compile(r"corresponds to s288c (\S+)")


class GeneModel(BaseModel):
    """One gene-level GFF feature with the coding segments below it."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    gene_id: str
    feature_type: str
    seqid: str
    start: int = Field(description="1-based, inclusive.")
    end: int = Field(description="1-based, inclusive.")
    strand: Literal["+", "-", "."]
    cds: tuple[tuple[int, int], ...] = Field(
        description="Unique CDS segments below the feature, ascending by start."
    )
    attributes: dict[str, str]
    cds_notes: tuple[str, ...] = Field(
        default=(), description="Distinct Note attributes of the CDS rows."
    )
    orf_classification: str | None = Field(
        default=None,
        description="SGD's orf_classification on the CDS rows (Verified, "
        "Uncharacterized, Dubious); None when the rows carry none.",
    )


class OrfStatus(BaseModel):
    """The four checks an open reading frame must pass to be called intact."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    length_multiple_of_3: bool
    start_codon: bool
    stop_codon: bool
    no_internal_stop: bool

    @property
    def intact(self) -> bool:
        """All four checks pass."""
        return (
            self.length_multiple_of_3
            and self.start_codon
            and self.stop_codon
            and self.no_internal_stop
        )


class OrfStats(BaseModel):
    """Open-reading-frame statistics for one stratum of the reference's ORFs.

    The denominator of the intact-ORF and protein-identity statistics is the reference
    ORFs that are themselves intact under the same four checks on the reference
    sequence, so a programmed frameshift or a blocked frame in the reference is never
    counted as a liftover failure.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    reference_orfs: int = Field(description='Reference "gene" features with a CDS.')
    reference_intact: int = Field(description="Of those, intact on the reference.")
    lifted: int = Field(description="Reference-intact ORFs present in the lifted GFF.")
    unplaced: int = Field(description="Reference-intact ORFs absent from it.")
    intact: int = Field(description="Lifted reference-intact ORFs intact on target.")
    not_multiple_of_3: int
    bad_start: int
    bad_stop: int
    internal_stop: int
    protein_identical: int = Field(description="Protein equal to the reference's.")
    protein_identity_ge_99: int
    protein_identity_ge_95: int
    protein_identity_median: float | None
    protein_identity_mean: float | None
    protein_identity_min: float | None


class LiftoverStats(BaseModel):
    """What one liftover produced, counted from its output GFF and the target FASTA."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    target_sequences: int
    target_base_pairs: int
    reference_features: dict[str, int] = Field(description="By gene-level type.")
    lifted_features: dict[str, int]
    unplaced_features: dict[str, int]
    partial_mapping: int = Field(description="Lifted rows Liftoff flags partial.")
    low_identity: int = Field(description="Lifted rows Liftoff flags low identity.")
    orfs: dict[str, OrfStats] = Field(
        description="By stratum: nuclear_verified, nuclear_uncharacterized, "
        "nuclear_dubious (SGD's orf_classification), nuclear_all, and mitochondrial "
        "(translation table 3)."
    )


class CoordinateAgreement(BaseModel):
    """Lifted gene models against the target's own annotation, by S288C name.

    ``both`` is the genes that the lifted GFF and the native annotation each hold
    exactly once under the same S288C systematic name. The five classes partition it.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    native_named: int = Field(description="Native genes with one unique S288C name.")
    native_ambiguous_names: int = Field(
        description="S288C names the native annotation gives to more than one gene."
    )
    both: int
    both_lifted_intact: int = Field(
        description="Of both, those whose lifted ORF is intact on the target."
    )
    exact_cds_lifted_intact: int = Field(
        description="Of both_lifted_intact, those with exactly the native CDS."
    )
    exact_cds: int = Field(description="Same sequence, strand and every CDS segment.")
    same_span: int = Field(description="Same first and last coding base, not exact.")
    same_stop: int = Field(description="Same stop end, different start end.")
    overlap_other: int = Field(description="Overlapping, neither end shared.")
    different_locus: int = Field(description="Other sequence, strand, or no overlap.")
    native_only: int = Field(description="Named native genes absent from the lift.")
    lifted_only: dict[str, int] = Field(
        description="Lifted ORFs the native annotation does not name, by SGD's "
        "orf_classification."
    )


class DerivedAnnotationRecord(BaseModel):
    """How one derived GFF in a genome set was made; carried by the set's manifest."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    kind: Literal["derived_annotation"] = "derived_annotation"
    released_by_source: Literal[False] = Field(
        default=False,
        description="Always False: the assembly's source released no annotation.",
    )
    warning: str = DERIVED_WARNING
    method: Literal["liftover"] = "liftover"
    tool: str = Field(description='"Liftoff".')
    tool_version: str
    aligner: str = Field(description='"minimap2".')
    aligner_version: str
    arguments: list[str] = Field(
        description="The tool's argument vector, with file names and no directories."
    )
    environment: dict[str, str] = Field(
        description="Environment variables set for the tool; the hash seed makes "
        "the output reproducible."
    )
    feature_types: list[str] = Field(description="Gene-level types that were lifted.")
    source_assembly_set: str
    source_annotation: str = Field(description="Member name in the source set.")
    source_annotation_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    source_sequence: str = Field(description="Where the reference sequence came from.")
    target_sequence: str = Field(description="Member name of the target FASTA.")
    target_sequence_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    output: str = Field(description="Member name of the derived GFF.")
    output_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    unplaced_output: str = Field(description="Member listing the unplaced features.")
    unplaced_output_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    slurm_job_id: str
    created_at: str
    stats: LiftoverStats
    validation: str = Field(
        description="Where the method's measured error rate is recorded."
    )


# --------------------------------------------------------------------------- #
# Reading GFF3 and FASTA
# --------------------------------------------------------------------------- #
def open_text(path: Path) -> IO[str]:
    """Open a plain or gzipped text file for reading."""
    if path.suffix == ".gz":
        return gzip.open(path, "rt")
    return path.open("rt")


def parse_attributes(column: str) -> dict[str, str]:
    """Column 9 of a GFF3 row as a dict, percent-decoded."""
    out: dict[str, str] = {}
    for part in column.strip().split(";"):
        if not part:
            continue
        key, _, value = part.partition("=")
        out[key] = unquote(value)
    return out


def gff_rows(handle: Iterable[str]) -> Iterator[list[str]]:
    """Nine-column feature rows of a GFF3, stopping at an embedded ``##FASTA``."""
    for line in handle:
        if line.startswith("##FASTA"):
            return
        if line.startswith("#") or not line.strip():
            continue
        fields = line.rstrip("\n").split("\t")
        if len(fields) != 9:
            raise ValueError(f"GFF row with {len(fields)} columns: {line[:80]!r}")
        yield fields


def read_gene_models(
    path: Path, gene_types: Iterable[str] = SGD_GENE_LEVEL_TYPES
) -> dict[str, GeneModel]:
    """Every gene-level feature of a GFF3, keyed by its ID, with its CDS segments.

    A gene-level feature is a row of one of ``gene_types`` with no ``Parent``: SGD
    writes each blocked reading frame as a parent row and a child row of the same
    type, and only the parent is a gene. A CDS row is assigned to each gene-level
    feature reachable through its ``Parent`` chain (a CDS shared by two transcripts of
    one gene counts once). A gene-level ID that appears on two rows raises.
    """
    wanted = set(gene_types)
    parents: dict[str, set[str]] = {}
    genes: dict[str, list[str]] = {}
    gene_attributes: dict[str, dict[str, str]] = {}
    cds_rows: list[tuple[list[str], int, int, str, str]] = []
    with open_text(path) as handle:
        for fields in gff_rows(handle):
            attributes = parse_attributes(fields[8])
            feature_id = attributes.get("ID")
            parent_ids = [p for p in attributes.get("Parent", "").split(",") if p]
            if fields[2] in wanted and not parent_ids:
                if feature_id is None:
                    raise ValueError(f"{path}: a {fields[2]} row has no ID")
                if feature_id in genes:
                    raise ValueError(f"{path}: gene-level ID {feature_id} is repeated")
                genes[feature_id] = fields
                gene_attributes[feature_id] = attributes
            elif feature_id is not None and parent_ids:
                parents.setdefault(feature_id, set()).update(parent_ids)
            if fields[2] == "CDS":
                cds_rows.append(
                    (
                        parent_ids,
                        int(fields[3]),
                        int(fields[4]),
                        attributes.get("Note", ""),
                        attributes.get("orf_classification", ""),
                    )
                )
    segments: dict[str, set[tuple[int, int]]] = {gene_id: set() for gene_id in genes}
    notes: dict[str, set[str]] = {gene_id: set() for gene_id in genes}
    classes: dict[str, set[str]] = {gene_id: set() for gene_id in genes}
    for parent_ids, start, end, note, classification in cds_rows:
        frontier = list(parent_ids)
        seen: set[str] = set()
        while frontier:
            current = frontier.pop()
            if current in seen:
                continue
            seen.add(current)
            if current in genes:
                segments[current].add((start, end))
                if note:
                    notes[current].add(note)
                if classification:
                    classes[current].add(classification)
                continue
            frontier.extend(parents.get(current, ()))
    out: dict[str, GeneModel] = {}
    for gene_id, fields in genes.items():
        strand = fields[6]
        if strand not in ("+", "-", "."):
            raise ValueError(f"{path}: {gene_id} has strand {strand!r}")
        if len(classes[gene_id]) > 1:
            raise ValueError(f"{path}: {gene_id} has {sorted(classes[gene_id])}")
        out[gene_id] = GeneModel(
            gene_id=gene_id,
            feature_type=fields[2],
            seqid=fields[0],
            start=int(fields[3]),
            end=int(fields[4]),
            strand=strand,  # type: ignore[arg-type]
            cds=tuple(sorted(segments[gene_id])),
            attributes=gene_attributes[gene_id],
            cds_notes=tuple(sorted(notes[gene_id])),
            orf_classification=next(iter(classes[gene_id]), None),
        )
    return out


def read_sequences(path: Path) -> dict[str, str]:
    """A FASTA as ``{first header token: upper-case sequence}``; a repeat raises."""
    out: dict[str, str] = {}
    with open_text(path) as handle:
        for record in SeqIO.parse(handle, "fasta"):  # type: ignore[no-untyped-call]  # Bio is untyped
            if record.id in out:
                raise ValueError(f"{path}: sequence {record.id} is repeated")
            out[record.id] = str(record.seq).upper()
    return out


def split_gff_with_fasta(gff: Path, out_gff: Path, out_fasta: Path) -> None:
    """Split a GFF3 that embeds its sequence after ``##FASTA`` into its two halves."""
    with gff.open("rt") as handle, out_gff.open("wt") as features:
        target: IO[str] = features
        fasta: IO[str] | None = None
        for line in handle:
            if line.startswith("##FASTA"):
                fasta = out_fasta.open("wt")
                target = fasta
                continue
            target.write(line)
        if fasta is None:
            raise ValueError(f"{gff} has no ##FASTA section")
        fasta.close()


# --------------------------------------------------------------------------- #
# Open reading frames and proteins
# --------------------------------------------------------------------------- #
def cds_sequence(model: GeneModel, sequences: dict[str, str]) -> str:
    """The coding sequence of a gene model, 5' to 3', read from ``sequences``."""
    sequence = sequences[model.seqid]
    joined = "".join(sequence[start - 1 : end] for start, end in model.cds)
    if model.strand == "-":
        return str(Seq(joined).reverse_complement())  # type: ignore[no-untyped-call]  # Bio is untyped
    return joined


def _codon_table(table: int) -> CodonTable.CodonTable:
    codon_table: CodonTable.CodonTable = CodonTable.unambiguous_dna_by_id[table]
    return codon_table


def orf_status(cds: str, table: int = NUCLEAR_TABLE) -> OrfStatus:
    """Check a coding sequence: length, start codon, stop codon, internal stops.

    The nuclear start codon is ATG only; the mitochondrial table's own start codons
    are accepted for ``table == 3``.
    """
    codon_table = _codon_table(table)
    stops = set(codon_table.stop_codons)
    starts = {"ATG"} if table == NUCLEAR_TABLE else set(codon_table.start_codons)
    codons = [cds[i : i + 3] for i in range(0, len(cds) - len(cds) % 3, 3)]
    return OrfStatus(
        length_multiple_of_3=len(cds) > 0 and len(cds) % 3 == 0,
        start_codon=bool(codons) and codons[0] in starts,
        stop_codon=len(codons) > 1 and codons[-1] in stops,
        no_internal_stop=bool(codons) and not any(c in stops for c in codons[:-1]),
    )


def translate(cds: str, table: int = NUCLEAR_TABLE) -> str:
    """Translate the whole codons of ``cds``; one trailing stop is dropped.

    A codon with an IUPAC ambiguity code that could be leucine or isoleucine
    translates to ``J``, which BLOSUM62 does not hold; it is written ``X`` (unknown),
    the residue every other unresolved codon already translates to.
    """
    whole = cds[: len(cds) - len(cds) % 3]
    translated = Seq(whole).translate(table=table)  # type: ignore[no-untyped-call]  # Bio is untyped
    protein = str(translated).replace("J", "X")
    return protein[:-1] if protein.endswith("*") else protein


def _aligner() -> PairwiseAligner:
    aligner = PairwiseAligner()  # type: ignore[no-untyped-call]  # Bio is untyped
    aligner.mode = "global"
    matrix = substitution_matrices.load("BLOSUM62")  # type: ignore[no-untyped-call]  # Bio is untyped
    aligner.substitution_matrix = matrix
    aligner.open_gap_score = -10.0
    aligner.extend_gap_score = -0.5
    return aligner


_ALIGNER: Final = _aligner()
_BLOSUM_ALPHABET: Final = set(_ALIGNER.substitution_matrix.alphabet)


def protein_identity(reference: str, target: str) -> float:
    """Identical columns over all columns of a global BLOSUM62 alignment.

    Gap open -10, gap extend -0.5. Two equal proteins are 1.0 without aligning; an
    empty protein against a non-empty one is 0.0. A residue BLOSUM62 does not hold
    (an ambiguous codon translates to ``X``, which it does hold) raises.
    """
    if reference == target:
        return 1.0
    if not reference or not target:
        return 0.0
    unknown = (set(reference) | set(target)) - _BLOSUM_ALPHABET
    if unknown:
        raise ValueError(f"residues outside BLOSUM62: {sorted(unknown)}")
    alignment = _ALIGNER.align(reference, target)[0]  # type: ignore[no-untyped-call]  # Bio is untyped
    counts = alignment.counts()
    columns = counts.identities + counts.mismatches + counts.gaps
    return float(counts.identities) / float(columns)


def _orf_stats(
    reference: list[GeneModel],
    reference_sequences: dict[str, str],
    lifted: dict[str, GeneModel],
    target_sequences: dict[str, str],
    table: int,
) -> OrfStats:
    intact_reference = [
        model
        for model in reference
        if orf_status(cds_sequence(model, reference_sequences), table).intact
    ]
    n_lifted = 0
    n_intact = 0
    failures = {"len": 0, "start": 0, "stop": 0, "internal": 0}
    identities: list[float] = []
    for model in intact_reference:
        placed = lifted.get(model.gene_id)
        if placed is None:
            continue
        n_lifted += 1
        target_cds = cds_sequence(placed, target_sequences)
        status = orf_status(target_cds, table)
        n_intact += status.intact
        failures["len"] += not status.length_multiple_of_3
        failures["start"] += not status.start_codon
        failures["stop"] += not status.stop_codon
        failures["internal"] += not status.no_internal_stop
        identities.append(
            protein_identity(
                translate(cds_sequence(model, reference_sequences), table),
                translate(target_cds, table),
            )
        )
    return OrfStats(
        reference_orfs=len(reference),
        reference_intact=len(intact_reference),
        lifted=n_lifted,
        unplaced=len(intact_reference) - n_lifted,
        intact=n_intact,
        not_multiple_of_3=failures["len"],
        bad_start=failures["start"],
        bad_stop=failures["stop"],
        internal_stop=failures["internal"],
        protein_identical=sum(1 for value in identities if value == 1.0),
        protein_identity_ge_99=sum(1 for value in identities if value >= 0.99),
        protein_identity_ge_95=sum(1 for value in identities if value >= 0.95),
        protein_identity_median=statistics.median(identities) if identities else None,
        protein_identity_mean=statistics.fmean(identities) if identities else None,
        protein_identity_min=min(identities) if identities else None,
    )


def _count_by_type(models: Iterable[GeneModel]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for model in models:
        counts[model.feature_type] = counts.get(model.feature_type, 0) + 1
    return dict(sorted(counts.items()))


def liftover_stats(
    reference: dict[str, GeneModel],
    reference_sequences: dict[str, str],
    lifted: dict[str, GeneModel],
    target_sequences: dict[str, str],
    mito_seqid: str = SGD_MITO_SEQID,
) -> LiftoverStats:
    """Count one liftover: features placed and unplaced, intact ORFs, protein identity.

    ``reference`` and ``lifted`` are keyed by the same gene IDs (Liftoff keeps the
    reference ID); a lifted ID the reference does not hold raises. The ORF statistics
    are over the reference's ``gene`` features with a CDS, split by whether the
    reference places the gene on ``mito_seqid``.
    """
    strangers = sorted(set(lifted) - set(reference))
    if strangers:
        raise ValueError(f"lifted IDs absent from the reference: {strangers[:5]}")
    orfs = [m for m in reference.values() if m.feature_type == "gene" and m.cds]
    nuclear = [m for m in orfs if m.seqid != mito_seqid]
    strata: dict[str, tuple[list[GeneModel], int]] = {
        f"nuclear_{name.lower()}": (
            [m for m in nuclear if m.orf_classification == name],
            NUCLEAR_TABLE,
        )
        for name in ("Verified", "Uncharacterized", "Dubious")
    }
    strata["nuclear_all"] = (nuclear, NUCLEAR_TABLE)
    strata["mitochondrial"] = ([m for m in orfs if m.seqid == mito_seqid], MITO_TABLE)
    return LiftoverStats(
        target_sequences=len(target_sequences),
        target_base_pairs=sum(len(s) for s in target_sequences.values()),
        reference_features=_count_by_type(reference.values()),
        lifted_features=_count_by_type(lifted.values()),
        unplaced_features=_count_by_type(
            model for gene_id, model in reference.items() if gene_id not in lifted
        ),
        partial_mapping=sum(
            1 for m in lifted.values() if m.attributes.get("partial_mapping") == "True"
        ),
        low_identity=sum(
            1 for m in lifted.values() if m.attributes.get("low_identity") == "True"
        ),
        orfs={
            name: _orf_stats(
                models, reference_sequences, lifted, target_sequences, table
            )
            for name, (models, table) in strata.items()
        },
    )


def intact_orf_ids(
    lifted: dict[str, GeneModel],
    target_sequences: dict[str, str],
    mito_gene_ids: set[str],
) -> set[str]:
    """IDs of the lifted ``gene`` features whose ORF is intact on the target.

    ``mito_gene_ids`` are the genes the reference places on its mitochondrial
    chromosome, which are checked under translation table 3.
    """
    return {
        gene_id
        for gene_id, model in lifted.items()
        if model.feature_type == "gene"
        and model.cds
        and orf_status(
            cds_sequence(model, target_sequences),
            MITO_TABLE if gene_id in mito_gene_ids else NUCLEAR_TABLE,
        ).intact
    }


# --------------------------------------------------------------------------- #
# Agreement with a target's own annotation
# --------------------------------------------------------------------------- #
def yue2017_s288c_name(model: GeneModel) -> str | None:
    """The S288C systematic name a Yue 2017 gene carries in ``Name``, if exactly one."""
    name = model.attributes.get("Name", "")
    return name if _S288C_ORF.match(name) else None


def ncbi_s288c_name(model: GeneModel) -> str | None:
    """The S288C name a Duke 100-genomes CDS note states, if exactly one."""
    names = {
        match.group(1)
        for note in model.cds_notes
        for match in _NCBI_S288C_NOTE.finditer(note)
    }
    if len(names) != 1:
        return None
    (name,) = names
    return name if _S288C_ORF.match(name) else None


def native_by_s288c_name(
    native: dict[str, GeneModel], name_of: Callable[[GeneModel], str | None]
) -> tuple[dict[str, GeneModel], int]:
    """Native coding genes keyed by S288C name, and how many names were ambiguous.

    A name the native annotation gives to more than one gene is dropped from the map
    and counted, since it cannot be matched to one lifted gene.
    """
    grouped: dict[str, list[GeneModel]] = {}
    for model in native.values():
        if not model.cds:
            continue
        name = name_of(model)
        if name is not None:
            grouped.setdefault(name, []).append(model)
    unique = {name: models[0] for name, models in grouped.items() if len(models) == 1}
    return unique, len(grouped) - len(unique)


def _count_lifted_only(
    lifted_orfs: dict[str, GeneModel], native_named: dict[str, GeneModel]
) -> dict[str, int]:
    counts: dict[str, int] = {}
    for name, model in lifted_orfs.items():
        if name not in native_named:
            key = model.orf_classification or "unclassified"
            counts[key] = counts.get(key, 0) + 1
    return dict(sorted(counts.items()))


def _stop_end(model: GeneModel) -> int:
    return model.cds[-1][1] if model.strand == "+" else model.cds[0][0]


def coordinate_agreement(
    lifted: dict[str, GeneModel],
    native_named: dict[str, GeneModel],
    native_ambiguous_names: int,
    intact_ids: set[str],
    seqid_alias: dict[str, str] | None = None,
) -> CoordinateAgreement:
    """Classify every gene both annotations hold by how its coordinates agree.

    ``seqid_alias`` maps a native sequence name to the lifted GFF's name for the same
    sequence, for a target whose annotation and FASTA name sequences differently.
    ``intact_ids`` is :func:`intact_orf_ids` of the lifted models.
    """
    alias = seqid_alias or {}
    lifted_orfs = {
        gene_id: model
        for gene_id, model in lifted.items()
        if model.feature_type == "gene" and model.cds
    }
    classes = {
        "exact_cds": 0,
        "same_span": 0,
        "same_stop": 0,
        "overlap_other": 0,
        "different_locus": 0,
    }
    both = 0
    both_intact = 0
    exact_intact = 0
    for name, native in native_named.items():
        placed = lifted_orfs.get(name)
        if placed is None:
            continue
        both += 1
        both_intact += name in intact_ids
        native_seqid = alias.get(native.seqid, native.seqid)
        span_l = (placed.cds[0][0], placed.cds[-1][1])
        span_n = (native.cds[0][0], native.cds[-1][1])
        overlapping = span_l[0] <= span_n[1] and span_n[0] <= span_l[1]
        if (
            placed.seqid != native_seqid
            or placed.strand != native.strand
            or not overlapping
        ):
            classes["different_locus"] += 1
        elif placed.cds == native.cds:
            classes["exact_cds"] += 1
            exact_intact += name in intact_ids
        elif span_l == span_n:
            classes["same_span"] += 1
        elif _stop_end(placed) == _stop_end(native):
            classes["same_stop"] += 1
        else:
            classes["overlap_other"] += 1
    return CoordinateAgreement(
        native_named=len(native_named),
        native_ambiguous_names=native_ambiguous_names,
        both=both,
        both_lifted_intact=both_intact,
        exact_cds_lifted_intact=exact_intact,
        native_only=len(native_named) - both,
        lifted_only=_count_lifted_only(lifted_orfs, native_named),
        **classes,
    )


# --------------------------------------------------------------------------- #
# Running the tool and labeling its output
# --------------------------------------------------------------------------- #
def tool_version(binary: Path, flag: str = "--version") -> str:
    """The version string a tool prints (stdout, else stderr), stripped."""
    result = subprocess.run(
        [str(binary), flag], capture_output=True, text=True, check=True
    )
    return (result.stdout.strip() or result.stderr.strip()).splitlines()[0]


def liftoff_arguments(
    *,
    reference_gff: str,
    reference_fasta: str,
    target_fasta: str,
    types_file: str,
    output: str,
    unplaced: str,
    intermediate_dir: str,
    threads: int,
    polish: bool,
) -> list[str]:
    """Liftoff's argument vector (without the binary or the minimap2 path).

    Every alignment parameter is Liftoff's default (coverage 0.5, sequence identity
    0.5, no flank, no extra copies); ``-f`` restricts the lift to the gene-level types
    in ``types_file``. ``polish`` adds ``-polish``, which realigns a gene whose lifted
    reading frame is broken and writes ``<output>_polished``.
    """
    arguments = [
        "-g",
        reference_gff,
        "-o",
        output,
        "-u",
        unplaced,
        "-dir",
        intermediate_dir,
        "-f",
        types_file,
        "-p",
        str(threads),
    ]
    if polish:
        arguments.append("-polish")
    return [*arguments, target_fasta, reference_fasta]


def run_liftoff(
    liftoff: Path,
    minimap2: Path,
    arguments: list[str],
    cwd: Path,
    hash_seed: int = LIFTOFF_HASH_SEED,
) -> dict[str, str]:
    """Run Liftoff in ``cwd`` under a fixed hash seed; return the variables it set.

    A non-zero exit raises. ``PYTHONHASHSEED`` is fixed because Liftoff's choice among
    identical paralogs follows Python's string hashing (see
    :data:`LIFTOFF_HASH_SEED`).
    """
    environment = {"PYTHONHASHSEED": str(hash_seed)}
    subprocess.run(
        [str(liftoff), "-m", str(minimap2), *arguments],
        cwd=cwd,
        check=True,
        env={**os.environ, **environment},
    )
    return environment


class LiftResult(BaseModel):
    """One Liftoff run: what was run, with which versions, and where its files are."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    tool_version: str
    aligner_version: str
    arguments: list[str]
    environment: dict[str, str]
    reference_gff: Path
    reference_fasta: Path
    target_fasta: Path
    output: Path
    unplaced: Path


def lift_sgd_annotation(
    *,
    sgd_gff: Path,
    target_fastas: list[Path],
    work: Path,
    liftoff: Path,
    minimap2: Path,
    threads: int,
    polish: bool = False,
    hash_seed: int = LIFTOFF_HASH_SEED,
    feature_types: tuple[str, ...] = SGD_GENE_LEVEL_TYPES,
) -> LiftResult:
    """Lift the SGD GFF's gene-level features onto a target, in a new directory.

    ``work`` must not exist: every run gets its own directory, because Liftoff writes
    a feature database beside the GFF and indexes beside the FASTA. The SGD GFF is
    split into its features and its embedded sequence, so the reference coordinates
    and the reference bases come from one file. ``target_fastas`` (plain or gzipped)
    are concatenated in order into one target.
    """
    work.mkdir(parents=True, exist_ok=False)
    reference_gff = work / "reference.gff"
    reference_fasta = work / "reference.fa"
    split_gff_with_fasta(sgd_gff, reference_gff, reference_fasta)
    target_fasta = work / "target.fa"
    with target_fasta.open("wt") as out:
        for path in target_fastas:
            with open_text(path) as handle:
                for line in handle:
                    out.write(line)
    types_file = work / "feature_types.txt"
    types_file.write_text("".join(f"{name}\n" for name in feature_types))
    arguments = liftoff_arguments(
        reference_gff=reference_gff.name,
        reference_fasta=reference_fasta.name,
        target_fasta=target_fasta.name,
        types_file=types_file.name,
        output="lifted.gff",
        unplaced="unplaced_features.txt",
        intermediate_dir="intermediate_files",
        threads=threads,
        polish=polish,
    )
    environment = run_liftoff(liftoff, minimap2, arguments, work, hash_seed)
    output = work / ("lifted.gff_polished" if polish else "lifted.gff")
    unplaced = set((work / "unplaced_features.txt").read_text().split())
    missing = set(read_gene_models(reference_gff, feature_types)) - set(
        read_gene_models(output, feature_types)
    )
    if unplaced != missing:
        raise RuntimeError(
            f"{work}: Liftoff lists {len(unplaced)} unplaced features and its GFF "
            f"lacks {len(missing)} of the reference's"
        )
    return LiftResult(
        tool_version=tool_version(liftoff),
        aligner_version=tool_version(minimap2),
        arguments=arguments,
        environment=environment,
        reference_gff=reference_gff,
        reference_fasta=reference_fasta,
        target_fasta=target_fasta,
        output=output,
        unplaced=work / "unplaced_features.txt",
    )


def write_derived_gff(liftoff_gff: Path, out: Path, header: dict[str, str]) -> int:
    """Write Liftoff's output as a labeled, gzipped derived GFF; return its row count.

    The file opens with ``##gff-version 3``, the :data:`DERIVED_GFF_PRAGMA` line, the
    warning, and one ``#!derived-annotation-<key> <value>`` line per ``header`` item.
    Liftoff's own comment lines (which hold absolute paths) are dropped, and every
    feature row's source column becomes :data:`DERIVED_GFF_SOURCE`. The gzip header
    carries no name and no time, so the same rows always give the same bytes.
    """
    lines = [
        "##gff-version 3",
        DERIVED_GFF_PRAGMA,
        f"#!derived-annotation-warning {DERIVED_WARNING}",
        *(f"#!derived-annotation-{key} {value}" for key, value in header.items()),
    ]
    rows = 0
    with liftoff_gff.open("rt") as handle:
        for fields in gff_rows(handle):
            fields[1] = DERIVED_GFF_SOURCE
            lines.append("\t".join(fields))
            rows += 1
    if rows == 0:
        raise ValueError(f"{liftoff_gff} holds no feature rows")
    with (
        out.open("wb") as raw,
        gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as zipped,
    ):
        zipped.write(("\n".join(lines) + "\n").encode())
    return rows


def is_derived_gff(path: Path) -> bool:
    """Whether a GFF's second line is the derived-annotation pragma."""
    with open_text(path) as handle:
        handle.readline()
        return handle.readline().rstrip("\n") == DERIVED_GFF_PRAGMA


# --------------------------------------------------------------------------- #
# The method's measured error, and what a derived set's own numbers say
# --------------------------------------------------------------------------- #
class MethodValidation(BaseModel):
    """The method measured on assemblies that carry their own annotation.

    Read from the validation study (:func:`method_validation`): Liftoff lifted the
    S288C annotation onto genomes whose authors released gene models, and the lifted
    models were compared with the released ones. The S288C self-lift control is not
    a target.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    slurm_job_id: str
    arm: str = Field(description="The arm whose arguments the deposits used.")
    targets: tuple[str, ...]
    exact_cds_fraction_min: float = Field(
        description="Lowest fraction, over the genes both annotations name, whose "
        "lifted CDS is exactly the native CDS."
    )
    exact_cds_fraction_max: float
    mitochondrial_reference: int = Field(description="Mitochondrial ORFs of S288C.")
    mitochondrial_lifted_min: int
    mitochondrial_lifted_max: int
    mitochondrial_intact_min: int
    mitochondrial_intact_max: int
    record: str = Field(description="The tracked file the numbers are read from.")


#: The tracked validation study, relative to the repository root.
VALIDATION_RECORD: Final = (
    "experiments/database/results/derived_annotation_validation.json"
)


def method_validation(study: dict[str, Any], arm: str = "default") -> MethodValidation:
    """The validation study (the parsed :data:`VALIDATION_RECORD`) for one arm."""
    entries = [
        entry
        for entry in study["entries"]
        if entry["arm"] == arm and entry["naming"] != "reference"
    ]
    exact = [e["agreement"]["exact_cds"] / e["agreement"]["both"] for e in entries]
    mito = [e["stats"]["orfs"]["mitochondrial"] for e in entries]
    (reference,) = {m["reference_intact"] for m in mito}
    return MethodValidation(
        slurm_job_id=str(study["slurm_job_id"]),
        arm=arm,
        targets=tuple(e["label"] for e in entries),
        exact_cds_fraction_min=min(exact),
        exact_cds_fraction_max=max(exact),
        mitochondrial_reference=reference,
        mitochondrial_lifted_min=min(m["lifted"] for m in mito),
        mitochondrial_lifted_max=max(m["lifted"] for m in mito),
        mitochondrial_intact_min=min(m["intact"] for m in mito),
        mitochondrial_intact_max=max(m["intact"] for m in mito),
        record=VALIDATION_RECORD,
    )


#: MEASURED (slurm job 8927, 2026-12-09, the default arm every deposit used): the
#: lifted CDS equals the native CDS for 5,110 of 5,369 genes on Yue 2017 SK1 up to
#: 5,417 of 5,454 on Duke YJM981, and only 13 to 15 of the 26 to 28 mitochondrial ORFs
#: that lifted are intact. ``test_derived_annotation.py`` re-reads
#: :data:`VALIDATION_RECORD` and requires this literal to equal it.
LIFTOFF_VALIDATION: Final = MethodValidation(
    slurm_job_id="8927",
    arm="default",
    targets=(
        "SK1 (Yue 2017)",
        "Y12 (Yue 2017)",
        "DBVPG6765 (Yue 2017)",
        "YJM981 (NCBI, Duke)",
    ),
    exact_cds_fraction_min=5110 / 5369,
    exact_cds_fraction_max=5417 / 5454,
    mitochondrial_reference=28,
    mitochondrial_lifted_min=26,
    mitochondrial_lifted_max=28,
    mitochondrial_intact_min=13,
    mitochondrial_intact_max=15,
    record=VALIDATION_RECORD,
)


def mitochondrial_caveats(
    record: DerivedAnnotationRecord, validation: MethodValidation = LIFTOFF_VALIDATION
) -> tuple[str, str]:
    """What a derived set says about its mitochondrial gene models, never omitted.

    The method's own measurement first (the lifted mitochondrial models are not
    usable as they stand), then this assembly's count, which can look better or
    worse: an intact ORF on a target is a well-formed reading frame, not a confirmed
    gene model, and an assembly that holds no mitochondrial sequence places none.
    """
    mito = record.stats.orfs["mitochondrial"]
    method = (
        "mitochondrial gene models are not usable as they stand: on "
        f"{len(validation.targets)} assemblies with their own annotation (job "
        f"{validation.slurm_job_id}) only {validation.mitochondrial_intact_min} to "
        f"{validation.mitochondrial_intact_max} of the "
        f"{validation.mitochondrial_lifted_min} to "
        f"{validation.mitochondrial_lifted_max} mitochondrial ORFs that lifted were "
        "intact"
    )
    if mito.lifted == 0:
        here = (
            f"no mitochondrial ORF was placed on this assembly (0 of "
            f"{mito.reference_intact})"
        )
    else:
        here = (
            f"{mito.intact} of the {mito.lifted} mitochondrial ORFs placed on this "
            f"assembly (of {mito.reference_intact}) are intact reading frames, which "
            "is not a check of the gene models"
        )
    return method, here
