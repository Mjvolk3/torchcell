# torchcell/sequence/genome/scerevisiae/gff3_fasta
# [[torchcell.sequence.genome.scerevisiae.gff3_fasta]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/sequence/genome/scerevisiae/gff3_fasta
# Test file: tests/torchcell/sequence/genome/scerevisiae/test_gff3_fasta.py

r"""A yeast genome read GFF3 + FASTA from a deposited assembly set.

The repository stance is GenBank first, then GFF3 + FASTA.
:mod:`torchcell.sequence.genome.scerevisiae.ncbi` is the first route; this module is the
second, for a set that has no GenBank flat file or whose flat file cannot be read as
loci. One general class, :class:`Gff3FastaGenome`, is bound to a
:class:`Gff3FastaAssembly` (the set, its members, its sequence table and how its
proteins are keyed) by :func:`gff3_fasta_classes`, so a newly deposited GFF3 + FASTA
set is a spec and one assignment.

Three product keyings cover the deposited sets (:data:`ProductKeying`):

``pipe_header_gene_id``
    Yue et al. 2017. The release ships a protein FASTA and a CDS FASTA whose record ids
    are ``<gene id>|<transcript id>|<name>``; each record is re-keyed by its gene id.

``gff_cds_protein_id``
    An NCBI GFF3. The protein FASTA is keyed by protein accession and the set has no
    CDS FASTA: a gene's protein is the record its CDS rows name in ``protein_id``, and
    its CDS is those rows spliced from the sequence FASTA in transcript order.

``gff_cds_spliced``
    A set whose only gene models are a DERIVED GFF (S288C models lifted onto the
    assembly; :mod:`torchcell.sequence.genome.scerevisiae.derived`). The set holds no
    protein FASTA and no CDS FASTA: a gene's CDS is its CDS rows spliced from the
    sequence FASTA, and no protein is read (:func:`spliced_cds_from_gff`).

Why Y55 is read here and not GenBank first. ``read_genbank`` refuses the Y55 flat file
("locus tag PACBIOSEQ_LOCUS2 is repeated"): the submitter numbered the mitochondrion's
loci from ``PACBIOSEQ_LOCUS2`` again, so 46 locus tags each name two genes (measured:
6,376 gene rows, 6,330 distinct ``locus_tag`` values). That is a property of the source
and the file is not patched. NCBI's own GFF3 of the same record gives every gene row a
unique ``ID`` (``gene-PACBIOSEQ_LOCUS2`` on chromosome I, ``gene-PACBIOSEQ_LOCUS2-2`` on
the mitochondrion), so the gene id of this class is that released ``ID`` without its
``gene-`` prefix, and the released ``locus_tag`` stays on each gene as
:attr:`Gff3FastaGene.locus_tag`, repeated where the source repeats it.

The identifiers are the assembly's OWN, as in ``ncbi.py``: a Yue 2017 nuclear gene is
``<strain>_<chr>G<number>``, a Yue 2017 mitochondrial gene is its symbol (``COX1``), a
Y55 gene is its NCBI row id. The S288C name the Yue annotation matched a gene to is the
GFF ``Name`` (``YAL068C/YJL223C`` where it matched two) and is exposed as ``name``; it
is a label, and nothing here maps one namespace to another.

Yue 2017 ships the nuclear and the mitochondrial genome as separate files, each with
its own GFF3, CDS and protein file. ``data.db`` is built from one sha256-pinned GFF, so
each strain is two specs of the same class: ``<Strain>Yue2017Genome`` (chrI to chrXVI)
and ``<Strain>Yue2017MitoGenome`` (chrMT).

GO is EMPTY for every set read here, a stated absence
(:attr:`Gff3FastaGenome.go_source`): no GO release is keyed to these identifiers.
"""

from __future__ import annotations

import re
from types import MappingProxyType
from typing import Any, ClassVar, Final, Literal, cast

from attrs import define, field
from Bio.Seq import Seq
from Bio.SeqRecord import SeqRecord
from pydantic import BaseModel, ConfigDict, Field, model_validator
from sortedcontainers import SortedSet

from torchcell.sequence.genome.bacterial import (
    GO_BASIC_OBO,
    GenomeAnnotationMismatchError,
    read_fasta,
)
from torchcell.sequence.genome.base import (
    AnnotatedGene,
    AnnotatedGenome,
    GenomeReleaseFiles,
)
from torchcell.sequence.genome.pkudriavzevii.sd108 import GoAbsence
from torchcell.sequence.genome.registry import (
    GO_RELEASE_20260805,
    SCEREVISIAE_DBVPG6765_YUE2017,
    SCEREVISIAE_SK1_YUE2017,
    SCEREVISIAE_Y12_YUE2017,
    SCEREVISIAE_Y55,
    resolve,
)

#: The mitochondrion's chromosome key, the SGD convention this repo already uses.
MITOCHONDRION: Final = 0

ProductKeying = Literal["pipe_header_gene_id", "gff_cds_protein_id", "gff_cds_spliced"]


class Gff3FastaAssembly(BaseModel):
    """One GFF3 + FASTA release as a genome class reads it from its assembly set."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    organism: str
    strain: str
    assembly_set: str
    genome_version: str
    annotation_name: str = Field(description="How a resolution note names the GFF3.")
    annotation_release: str
    dna_fasta_member: str
    gff_member: str
    protein_fasta_member: str | None = Field(
        description="None when the set holds no protein FASTA (gff_cds_spliced only)."
    )
    cds_fasta_member: str | None = Field(
        description="None when the set ships no CDS FASTA (CDS spliced from the GFF3)."
    )
    product_keying: ProductKeying
    feature_id_prefix: str = Field(
        description='What the GFF3 writes before a gene id in a gene row\'s ID: "" or '
        '"gene-".'
    )
    locus_feature_types: frozenset[str] = Field(
        description="The gene-like row types of the GFF3."
    )
    sequences: dict[str, int] = Field(
        description="FASTA / GFF3 seqid to chromosome key, every sequence of the FASTA."
    )
    gene_id_pattern: str = Field(description="Every gene id fully matches it.")
    default_genome_root: str
    notes: str

    @model_validator(mode="after")
    def _cds_fasta_matches_keying(self) -> Gff3FastaAssembly:
        """A pipe-keyed release ships its CDS FASTA; an NCBI GFF3 set ships none; a
        derived set holds neither a CDS nor a protein FASTA.
        """
        ships_cds = self.cds_fasta_member is not None
        if ships_cds != (self.product_keying == "pipe_header_gene_id"):
            raise ValueError(
                f"{self.assembly_set}: product_keying {self.product_keying!r} with "
                f"cds_fasta_member {self.cds_fasta_member!r}"
            )
        holds_protein = self.protein_fasta_member is not None
        if holds_protein == (self.product_keying == "gff_cds_spliced"):
            raise ValueError(
                f"{self.assembly_set}: product_keying {self.product_keying!r} with "
                f"protein_fasta_member {self.protein_fasta_member!r}"
            )
        if "gene" not in self.locus_feature_types:
            raise ValueError(f"{self.assembly_set}: 'gene' is not a locus feature type")
        return self


def rekey_pipe_headers(
    records: dict[str, SeqRecord], genes: set[str], member: str
) -> dict[str, SeqRecord]:
    """``<gene id>|<transcript id>|<name>`` records re-keyed by gene id.

    A record whose gene id is not a gene row of the GFF3, and a gene id two records
    share, are refused by name. A gene without a record is allowed (a release can
    annotate a gene it ships no product for) and is simply absent from the result. The
    returned record takes the gene id as its id and keeps the released header as its
    description.
    """
    out: dict[str, SeqRecord] = {}
    unmapped: list[str] = []
    repeated: list[str] = []
    for record_id, record in records.items():
        gene_id = record_id.split("|")[0]
        if gene_id not in genes:
            unmapped.append(record_id)
        elif gene_id in out:
            repeated.append(gene_id)
        else:
            out[gene_id] = SeqRecord(
                record.seq, id=gene_id, name=gene_id, description=record_id
            )
    if unmapped or repeated:
        raise GenomeAnnotationMismatchError(
            f"{member}: {len(unmapped)} record(s) name no gene row "
            f"({sorted(unmapped)[:10]}) and {len(repeated)} gene id(s) have more than "
            f"one record ({sorted(repeated)[:10]})"
        )
    return out


def products_from_gff(
    db: Any,
    fasta_dna: dict[str, SeqRecord],
    proteins: dict[str, SeqRecord],
    prefix: str,
    member: str,
) -> tuple[dict[str, SeqRecord], dict[str, SeqRecord]]:
    """Each coding gene's protein and CDS from an NCBI GFF3: ``(proteins, cds)`` by gene id.

    A CDS row is assigned to the gene row at the top of its ``Parent`` chain. The gene's
    protein is the FASTA record its CDS rows name in ``protein_id``; its CDS is those
    rows cut from the sequence FASTA and joined in transcript order (ascending start on
    ``+``, descending on ``-``, each segment reverse-complemented). Refused by name: a
    CDS row with no gene above it, a gene whose CDS rows name more than one protein or
    lie on more than one strand, and a ``protein_id`` the FASTA does not hold.
    """
    parent: dict[str, str] = {}
    genes: set[str] = set()
    cds_rows: list[Any] = []
    for feature in db.all_features():
        if feature.featuretype == "gene":
            genes.add(feature.id)
        elif "Parent" in feature.attributes:
            parent[feature.id] = feature.attributes["Parent"][0]
        if feature.featuretype == "CDS":
            cds_rows.append(feature)

    by_gene: dict[str, list[Any]] = {}
    orphans: list[str] = []
    for row in cds_rows:
        top = row.attributes["Parent"][0]
        while top not in genes and top in parent:
            top = parent[top]
        if top not in genes:
            orphans.append(row.id)
            continue
        by_gene.setdefault(top, []).append(row)
    if orphans:
        raise GenomeAnnotationMismatchError(
            f"{member}: {len(orphans)} CDS row(s) have no gene row above them: "
            f"{sorted(set(orphans))[:10]}"
        )

    out_protein: dict[str, SeqRecord] = {}
    out_cds: dict[str, SeqRecord] = {}
    missing: list[str] = []
    for feature_id, rows in by_gene.items():
        gene_id = feature_id.removeprefix(prefix)
        protein_ids = {pid for row in rows for pid in row.attributes["protein_id"]}
        strands = {row.strand for row in rows}
        if len(protein_ids) != 1 or len(strands) != 1 or strands - {"+", "-"}:
            raise GenomeAnnotationMismatchError(
                f"{member}: the CDS rows of {gene_id} name proteins "
                f"{sorted(protein_ids)} on strands {sorted(strands)}; one protein on "
                "one strand is what a gene's CDS is spliced from"
            )
        (protein_id,) = protein_ids
        (strand,) = strands
        record = proteins.get(protein_id)
        if record is None:
            missing.append(protein_id)
            continue
        sequence = fasta_dna[rows[0].seqid].seq
        assert sequence is not None
        ordered = sorted(rows, key=lambda r: r.start, reverse=strand == "-")
        spliced = Seq("")
        for row in ordered:
            segment = sequence[row.start - 1 : row.end]
            spliced += segment if strand == "+" else segment.reverse_complement()  # type: ignore[no-untyped-call]  # Bio.Seq is untyped
        out_cds[gene_id] = SeqRecord(
            spliced, id=gene_id, name=gene_id, description=protein_id
        )
        out_protein[gene_id] = SeqRecord(
            record.seq, id=gene_id, name=gene_id, description=record.description
        )
    if missing:
        raise GenomeAnnotationMismatchError(
            f"the protein FASTA lacks {len(missing)} protein ids {member} names: "
            f"{sorted(missing)[:10]}"
        )
    return out_protein, out_cds


def spliced_cds_from_gff(
    db: Any, fasta_dna: dict[str, SeqRecord], prefix: str, member: str
) -> dict[str, SeqRecord]:
    """Each gene row's CDS spliced from the sequence FASTA, by gene id.

    A CDS row belongs to the feature at the top of its ``Parent`` chain. A CDS row may
    name several parents (SGD lists every transcript a CDS serves) and a parent the
    file does not hold (a transcript that was not lifted); the parents it does hold
    must all lead to one feature. A CDS whose feature is not a gene row (a pseudogene
    or a blocked reading frame) is that locus's and not a gene's, and is not read.
    The segments are joined in transcript order (ascending start on ``+``,
    descending on ``-``, each reverse-complemented). Refused by name: a CDS row none
    of whose parents is held, one whose parents lead to two features, and a gene
    whose CDS rows lie on two sequences or two strands.
    """
    ids: set[str] = set()
    parents: dict[str, list[str]] = {}
    genes: set[str] = set()
    cds_rows: list[Any] = []
    for feature in db.all_features():
        ids.add(feature.id)
        if feature.featuretype == "gene":
            genes.add(feature.id)
        if "Parent" in feature.attributes:
            parents[feature.id] = list(feature.attributes["Parent"])
        if feature.featuretype == "CDS":
            cds_rows.append(feature)

    def tops(feature_id: str) -> set[str]:
        """The parentless features a row's held parents lead to."""
        if feature_id not in parents:
            return {feature_id}
        return {t for p in parents[feature_id] if p in ids for t in tops(p)}

    by_gene: dict[str, list[Any]] = {}
    refused: list[str] = []
    for row in cds_rows:
        owners = tops(row.id)
        if len(owners) != 1:
            refused.append(f"{row.id} -> {sorted(owners)}")
            continue
        (owner,) = owners
        if owner in genes:
            by_gene.setdefault(owner, []).append(row)
    if refused:
        raise GenomeAnnotationMismatchError(
            f"{member}: {len(refused)} CDS row(s) lead to no held feature or to more "
            f"than one: {refused[:10]}"
        )

    out: dict[str, SeqRecord] = {}
    for feature_id, rows in by_gene.items():
        gene_id = feature_id.removeprefix(prefix)
        placements = {(row.seqid, row.strand) for row in rows}
        if len(placements) != 1 or {p[1] for p in placements} - {"+", "-"}:
            raise GenomeAnnotationMismatchError(
                f"{member}: the CDS rows of {gene_id} lie on {sorted(placements)}; "
                "one sequence and one strand is what a gene's CDS is spliced from"
            )
        ((seqid, strand),) = placements
        sequence = fasta_dna[seqid].seq
        assert sequence is not None
        spliced = Seq("")
        for row in sorted(rows, key=lambda r: r.start, reverse=strand == "-"):
            segment = sequence[row.start - 1 : row.end]
            spliced += segment if strand == "+" else segment.reverse_complement()  # type: ignore[no-untyped-call]  # Bio.Seq is untyped
        out[gene_id] = SeqRecord(spliced, id=gene_id, name=gene_id, description="")
    return out


@define(repr=False)
class Gff3FastaGene(AnnotatedGene):
    """A gene of a :class:`Gff3FastaGenome`: the gene row's coordinates and attributes.

    ``start``/``end``/``seq`` are the gene row's span. ``name`` is the GFF ``Name``
    (for Yue 2017, the S288C name the annotation matched; a label, not an identifier),
    ``locus_tag`` and ``biotype`` are the NCBI attributes where the GFF3 carries them
    and None where it does not, and ``go`` is None on every gene.
    """

    #: GFF seqid to the chromosome key, the assembly's sequence table.
    REPLICONS: ClassVar[Any]

    @classmethod
    def seqid_to_chromosome(cls, seqid: str) -> int:
        """The chromosome key of a sequence in :attr:`REPLICONS`; any other is refused."""
        if seqid not in cls.REPLICONS:
            raise ValueError(
                f"{cls.__name__}: seqid {seqid!r} is not one of the sequences "
                f"{sorted(cls.REPLICONS)}"
            )
        return int(cls.REPLICONS[seqid])

    def annotate(self, gene_feature: Any) -> None:
        """GFF ``Name`` and ``Note``, the NCBI ``locus_tag`` and ``gene_biotype``, no GO."""
        attributes = gene_feature.attributes
        self.name = attributes.get("Name", None)
        self.note = attributes.get("Note", None)
        self.alias = None
        self.go = None
        self.locus_tag = attributes.get("locus_tag", [None])[0]
        self.biotype = attributes.get("gene_biotype", [None])[0]


@define(eq=False)
class Gff3FastaGenome[GeneT: Gff3FastaGene](AnnotatedGenome[GeneT]):
    """A yeast genome read GFF3 + FASTA from one deposited assembly set.

    A subclass binds :attr:`ASSEMBLY` and the base class variables and declares its
    gene class (:func:`gff3_fasta_classes` writes one). The ``data.db`` cache contract
    is the base class's. ``go_annotations`` is empty by construction
    (:attr:`go_source`).
    """

    #: The release this class reads.
    ASSEMBLY: ClassVar[Gff3FastaAssembly]
    #: Why a set read by this class carries no GO.
    GO_ABSENCE: ClassVar[str] = (
        "no GO release is keyed to this assembly's gene ids; S288C's GO is not "
        "borrowed through a name match, because that would attribute one strain's "
        "evidence to another strain's loci"
    )

    @classmethod
    def release_files(cls) -> GenomeReleaseFiles:
        """The sequence FASTA, the GFF3, the protein FASTA and the CDS FASTA if shipped."""
        return GenomeReleaseFiles(
            dna_fasta=cls.ASSEMBLY.dna_fasta_member,
            gff=cls.ASSEMBLY.gff_member,
            protein_fasta=cls.ASSEMBLY.protein_fasta_member,
            cds_fasta=cls.ASSEMBLY.cds_fasta_member,
        )

    @classmethod
    def fasta_chromosome(cls, record: Any) -> int:
        """The record's seqid, through the assembly's sequence table."""
        return cls.gene_class().seqid_to_chromosome(record.id)

    def _prepare_go_obo(self) -> str:
        """``go-basic.obo`` of the pinned GO release; never a download."""
        return resolve(GO_RELEASE_20260805, GO_BASIC_OBO)

    def _read_sequences(self) -> None:
        """The sequence FASTA, then the proteins and CDS keyed by gene id.

        Refuses a FASTA whose sequences are not the assembly's table and a gene id
        outside the assembly's pattern, which is what keeps a wrong deposit from being
        read as this strain; the product readers add their own refusals.
        """
        assembly = self.ASSEMBLY
        self.fasta_dna = read_fasta(self._dna_fasta_path)
        if set(self.fasta_dna) != set(assembly.sequences):
            raise GenomeAnnotationMismatchError(
                f"{assembly.dna_fasta_member} holds {sorted(self.fasta_dna)}, not the "
                f"assembly's {sorted(assembly.sequences)}"
            )
        pattern = re.compile(assembly.gene_id_pattern)
        outside = sorted(g for g in self.gene_set if not pattern.fullmatch(g))
        if outside:
            raise GenomeAnnotationMismatchError(
                f"{assembly.gff_member}: {len(outside)} gene ids do not match "
                f"{assembly.gene_id_pattern}: {outside[:10]}"
            )
        if assembly.product_keying == "gff_cds_spliced":
            self.fasta_protein = {}
            self.fasta_cds = spliced_cds_from_gff(
                self.db, self.fasta_dna, assembly.feature_id_prefix, assembly.gff_member
            )
            return
        proteins = read_fasta(self._protein_fasta_path)
        if assembly.product_keying == "pipe_header_gene_id":
            assert self._cds_fasta_path is not None
            genes = set(self.gene_set)
            self.fasta_protein = rekey_pipe_headers(
                proteins, genes, str(assembly.protein_fasta_member)
            )
            self.fasta_cds = rekey_pipe_headers(
                read_fasta(self._cds_fasta_path), genes, str(assembly.cds_fasta_member)
            )
        else:
            self.fasta_protein, self.fasta_cds = products_from_gff(
                self.db,
                self.fasta_dna,
                proteins,
                assembly.feature_id_prefix,
                assembly.gff_member,
            )

    @property
    def go_annotations(self) -> dict[str, SortedSet[str]]:
        """Empty: this assembly's genes are reached by no GO release (:attr:`go_source`)."""
        return {}

    @property
    def go_source(self) -> GoAbsence:
        """The stated absence of GO: the set, the member inspected, the reason."""
        return GoAbsence(
            assembly_set=self.ASSEMBLY_SET,
            members_inspected=(self.ASSEMBLY.gff_member,),
            reason=self.GO_ABSENCE,
        )

    def __getitem__(self, item: str) -> GeneT | None:
        """The gene with this id of the assembly's own namespace, or None when absent."""
        if item not in self.gene_set:
            return None
        return self.gene_class()(
            id=item,
            db=self.db,
            fasta_dna=self.fasta_dna,
            fasta_protein=self.fasta_protein,
            fasta_cds=self.fasta_cds,
            chr_to_nc=self.chr_to_nc,
            chromosome_lengths=self.chr_to_len,
        )


def gff3_fasta_classes(
    assembly: Gff3FastaAssembly,
    stem: str,
    *,
    gene_base: type[Gff3FastaGene] = Gff3FastaGene,
    genome_base: type[Gff3FastaGenome[Any]] = Gff3FastaGenome,
    module: str = __name__,
) -> tuple[type[Gff3FastaGene], type[Gff3FastaGenome[Gff3FastaGene]]]:
    """The gene and genome class that read ``assembly``: ``<stem>Gene``, ``<stem>Genome``.

    The gene class carries the assembly's sequence table and row-id prefix; the genome
    class its set, version, annotation names, locus row types and default cache root.
    ``gene_base`` and ``genome_base`` are subclasses of the general classes with what a
    family of sets adds (the derived sets' are in
    :mod:`torchcell.sequence.genome.scerevisiae.derived`), and ``module`` is the
    module the classes are assigned in. Assign both results to module-level names of
    ``module`` equal to their class names, which is what lets pickle find them.
    """
    gene_cls = define(repr=False)(
        type(
            f"{stem}Gene",
            (gene_base,),
            {
                "__module__": module,
                "__doc__": f"A {assembly.strain} gene, keyed by its own gene id.",
                "REPLICONS": MappingProxyType(dict(assembly.sequences)),
                "FEATURE_ID_PREFIX": assembly.feature_id_prefix,
            },
        )
    )

    def gene_class(cls: type[Any]) -> type[Gff3FastaGene]:
        """The gene class bound to this assembly's sequence table."""
        return cast("type[Gff3FastaGene]", gene_cls)

    genome_cls = define(eq=False)(
        type(
            f"{stem}Genome",
            (genome_base,),
            {
                "__module__": module,
                "__doc__": (
                    f"The {assembly.strain} genome ({assembly.annotation_release}), "
                    "read GFF3 + FASTA from its deposited set."
                ),
                "__annotations__": {"genome_root": str, "overwrite": bool},
                "ASSEMBLY": assembly,
                "ASSEMBLY_SET": assembly.assembly_set,
                "GENOME_VERSION": assembly.genome_version,
                "LOCUS_FEATURE_TYPES": assembly.locus_feature_types,
                "ANNOTATION_NAME": assembly.annotation_name,
                "ANNOTATION_RELEASE": assembly.annotation_release,
                "genome_root": field(
                    init=True, repr=False, default=assembly.default_genome_root
                ),
                "overwrite": field(init=True, repr=True, default=False),
                "gene_class": classmethod(gene_class),
            },
        )
    )
    return (
        cast("type[Gff3FastaGene]", gene_cls),
        cast("type[Gff3FastaGenome[Gff3FastaGene]]", genome_cls),
    )


# --------------------------------------------------------------------------- #
# Y55 (GCA_903819135.2, Y55_Assembly_v2), deposited 2026-12-08 by
# ``scripts/provision_yeast_genomes.py``. The sequence table is the literal of the
# deposited assembly report (``test_gff3_fasta.py`` re-reads it).
# --------------------------------------------------------------------------- #
Y55_ASSEMBLY = Gff3FastaAssembly(
    organism="Saccharomyces cerevisiae",
    strain="Y55",
    assembly_set=SCEREVISIAE_Y55,
    genome_version="Y55_Assembly_v2",
    annotation_name="GenBank GFF3",
    annotation_release="GCA_903819135.2",
    dna_fasta_member="GCA_903819135.2_Y55_Assembly_v2_genomic.fna.gz",
    gff_member="GCA_903819135.2_Y55_Assembly_v2_genomic.gff.gz",
    protein_fasta_member="GCA_903819135.2_Y55_Assembly_v2_protein.faa.gz",
    cds_fasta_member=None,
    product_keying="gff_cds_protein_id",
    feature_id_prefix="gene-",
    # Every locus of this GFF3 (protein-coding, RNA and the 246 "other" loci) is a
    # gene row; it has no pseudogene row.
    locus_feature_types=frozenset({"gene"}),
    sequences={
        **{f"LR8135{33 + n}.2": n for n in range(1, 17)},
        "LR813550.2": MITOCHONDRION,
    },
    # MEASURED on the deposited GFF3: 6,376 gene row ids, 6,330 of them the bare locus
    # tag and 46 with NCBI's ``-2`` suffix (the second gene of a repeated locus tag).
    gene_id_pattern=r"PACBIOSEQ_LOCUS\d+(?:-2)?",
    default_genome_root="data/ncbi/y55",
    notes=(
        "Complete genome (Boise State University, 2020). Read GFF3 + FASTA because "
        "read_genbank refuses the flat file: 46 locus tags are repeated (the "
        "mitochondrion's loci are numbered from PACBIOSEQ_LOCUS2 again). The gene id is "
        "NCBI's GFF3 row id without 'gene-', unique per gene; the released locus_tag "
        "stays on the gene. The set carries no GO file."
    ),
)

Y55Gene, Y55Genome = gff3_fasta_classes(Y55_ASSEMBLY, "Y55")


# --------------------------------------------------------------------------- #
# Yue et al. 2017 PacBio assemblies (DBVPG6765, Y12, SK1), deposited 2026-12-08 from
# the paper's data page. Nuclear and mitochondrial genome are separate releases of
# files, so each strain is two specs.
# --------------------------------------------------------------------------- #
_ROMAN: Final = (
    "I II III IV V VI VII VIII IX X XI XII XIII XIV XV XVI".split()  # chrI .. chrXVI
)
#: The nuclear sequences of a Yue 2017 assembly, ``chrI`` to ``chrXVI``.
YUE2017_NUCLEAR_SEQUENCES: Final = MappingProxyType(
    {f"chr{numeral}": n for n, numeral in enumerate(_ROMAN, start=1)}
)
#: Its one mitochondrial sequence.
YUE2017_MITO_SEQUENCES: Final = MappingProxyType({"chrMT": MITOCHONDRION})
#: The Yue 2017 release as recorded in every set's manifest.
YUE2017_RELEASE: Final = "2018-08-22 (yjx1217/Yeast_PacBio_2016 fabfe0f6)"
#: Mitochondrial gene ids are gene symbols. MEASURED on the three deposited GFF3s:
#: the same eight in each (ATP6, ATP8, COB, COX1, COX2, COX3, OLI1, VAR1).
YUE2017_MITO_GENE_ID_PATTERN: Final = r"ATP6|ATP8|COB|COX1|COX2|COX3|OLI1|VAR1"


def yue2017_nuclear_assembly(strain: str, assembly_set: str) -> Gff3FastaAssembly:
    """The nuclear release of one Yue 2017 strain: chrI to chrXVI.

    Gene rows are the protein-coding genes (``<strain>_<2-digit chr>G<5 digits>``) and,
    in DBVPG6765 and SK1, one pseudogene each (the same id with a ``ps`` suffix, GFF
    ``Name`` ``<S288C name>_pseudogene``), which the release ships no CDS or protein for;
    tRNA genes are their own ``tRNA`` rows with no gene row above them, so they are
    loci for name resolution and are not in ``gene_set``. Transposons, X and Y' elements
    and centromeres are features of the GFF3 and not loci.
    """
    return Gff3FastaAssembly(
        organism="Saccharomyces cerevisiae",
        strain=strain,
        assembly_set=assembly_set,
        genome_version="yue2017",
        annotation_name="Yue 2017 GFF3",
        annotation_release=YUE2017_RELEASE,
        dna_fasta_member=f"{strain}.genome.fa.gz",
        gff_member=f"{strain}.all_feature.gff.gz",
        protein_fasta_member=f"{strain}.pep.fa.gz",
        cds_fasta_member=f"{strain}.cds.fa.gz",
        product_keying="pipe_header_gene_id",
        feature_id_prefix="",
        locus_feature_types=frozenset({"gene", "tRNA"}),
        sequences=dict(YUE2017_NUCLEAR_SEQUENCES),
        # MEASURED on the three deposited GFF3s: every gene row id has this form; the
        # ``ps`` suffix marks the one annotated pseudogene of DBVPG6765 and of SK1.
        gene_id_pattern=rf"{re.escape(strain)}_\d{{2}}G\d{{5}}(?:ps)?",
        default_genome_root=f"data/yue2017/{strain.lower()}/nuclear",
        notes=(
            "Yue et al. 2017 (Nat. Genet. 49:913) PacBio assembly with the authors' "
            "annotation, nuclear genome. Gene ids are the assembly's own namespace; "
            "the S288C name a gene was matched to is the GFF Name. No NCBI accession "
            "and no GO file."
        ),
    )


def yue2017_mito_assembly(strain: str, assembly_set: str) -> Gff3FastaAssembly:
    """The mitochondrial release of one Yue 2017 strain: chrMT.

    Gene rows are the eight protein-coding genes, keyed by gene symbol; the tRNA genes
    and the ``rnl``, ``rns`` and ``rnpB`` RNA genes are rows of their own type.
    """
    return Gff3FastaAssembly(
        organism="Saccharomyces cerevisiae",
        strain=f"{strain} mitochondrion",
        assembly_set=assembly_set,
        genome_version="yue2017",
        annotation_name="Yue 2017 mitochondrial GFF3",
        annotation_release=YUE2017_RELEASE,
        dna_fasta_member=f"{strain}.mt.genome.fa.gz",
        gff_member=f"{strain}.mt.all_feature.gff.gz",
        protein_fasta_member=f"{strain}.mt.pep.fa.gz",
        cds_fasta_member=f"{strain}.mt.cds.fa.gz",
        product_keying="pipe_header_gene_id",
        feature_id_prefix="",
        locus_feature_types=frozenset({"gene", "tRNA", "rnl", "rns", "rnpB"}),
        sequences=dict(YUE2017_MITO_SEQUENCES),
        gene_id_pattern=YUE2017_MITO_GENE_ID_PATTERN,
        default_genome_root=f"data/yue2017/{strain.lower()}/mito",
        notes=(
            "Yue et al. 2017 (Nat. Genet. 49:913) PacBio assembly with the authors' "
            "annotation, mitochondrial genome. Gene ids are gene symbols. No NCBI "
            "accession and no GO file."
        ),
    )


DBVPG6765_YUE2017_ASSEMBLY = yue2017_nuclear_assembly(
    "DBVPG6765", SCEREVISIAE_DBVPG6765_YUE2017
)
DBVPG6765_YUE2017_MITO_ASSEMBLY = yue2017_mito_assembly(
    "DBVPG6765", SCEREVISIAE_DBVPG6765_YUE2017
)
Y12_YUE2017_ASSEMBLY = yue2017_nuclear_assembly("Y12", SCEREVISIAE_Y12_YUE2017)
Y12_YUE2017_MITO_ASSEMBLY = yue2017_mito_assembly("Y12", SCEREVISIAE_Y12_YUE2017)
#: SK1 is also a Peter 2018 isolate name; which one a row's "SK1" means is an open
#: owner decision, so this class reads the Yue 2017 set and no host token points at it.
SK1_YUE2017_ASSEMBLY = yue2017_nuclear_assembly("SK1", SCEREVISIAE_SK1_YUE2017)
SK1_YUE2017_MITO_ASSEMBLY = yue2017_mito_assembly("SK1", SCEREVISIAE_SK1_YUE2017)

Dbvpg6765Yue2017Gene, Dbvpg6765Yue2017Genome = gff3_fasta_classes(
    DBVPG6765_YUE2017_ASSEMBLY, "Dbvpg6765Yue2017"
)
Dbvpg6765Yue2017MitoGene, Dbvpg6765Yue2017MitoGenome = gff3_fasta_classes(
    DBVPG6765_YUE2017_MITO_ASSEMBLY, "Dbvpg6765Yue2017Mito"
)
Y12Yue2017Gene, Y12Yue2017Genome = gff3_fasta_classes(
    Y12_YUE2017_ASSEMBLY, "Y12Yue2017"
)
Y12Yue2017MitoGene, Y12Yue2017MitoGenome = gff3_fasta_classes(
    Y12_YUE2017_MITO_ASSEMBLY, "Y12Yue2017Mito"
)
Sk1Yue2017Gene, Sk1Yue2017Genome = gff3_fasta_classes(
    SK1_YUE2017_ASSEMBLY, "Sk1Yue2017"
)
Sk1Yue2017MitoGene, Sk1Yue2017MitoGenome = gff3_fasta_classes(
    SK1_YUE2017_MITO_ASSEMBLY, "Sk1Yue2017Mito"
)

#: Every deposited set this module reads, by assembly-set id: the classes that
#: together read the set (a Yue 2017 set is its nuclear and its mitochondrial class).
GFF3_FASTA_GENOMES: Final = MappingProxyType(
    {
        SCEREVISIAE_Y55: (Y55Genome,),
        SCEREVISIAE_DBVPG6765_YUE2017: (
            Dbvpg6765Yue2017Genome,
            Dbvpg6765Yue2017MitoGenome,
        ),
        SCEREVISIAE_Y12_YUE2017: (Y12Yue2017Genome, Y12Yue2017MitoGenome),
        SCEREVISIAE_SK1_YUE2017: (Sk1Yue2017Genome, Sk1Yue2017MitoGenome),
    }
)
