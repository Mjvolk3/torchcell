# torchcell/sequence/genome/scerevisiae/derived
# [[torchcell.sequence.genome.scerevisiae.derived]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/sequence/genome/scerevisiae/derived
# Test file: tests/torchcell/sequence/genome/scerevisiae/test_derived.py

r"""A yeast genome whose only gene models are a DERIVED annotation.

Fourteen FASTA-only NCBI assemblies are deposited with the SGD S288C R64-4-1 gene models
lifted onto them by Liftoff (``scripts/provision_yeast_derived_annotation.py``,
:mod:`torchcell.sequence.genome.derived_annotation`; registry ids
``SCEREVISIAE_DERIVED_ANNOTATION_SETS``). This module reads them with the GFF3 + FASTA
reader of :mod:`torchcell.sequence.genome.scerevisiae.gff3_fasta`: the sequence is the
set's NCBI FASTA, the gene models are the derived GFF (product keying
``gff_cds_spliced``), and :func:`derived_annotation_classes` binds one general class,
:class:`DerivedAnnotationGenome`, to each set.

Derived is stated on the object, so nothing downstream can take the models for a
released annotation. Every class name ends in ``DerivedGenome``,
:attr:`DerivedAnnotationGenome.ANNOTATION_ORIGIN` is ``"derived"``, ``ANNOTATION_NAME``
says ``DERIVED``, and each instance carries the set's :class:`DerivedAnnotationRecord`
(tool, versions, hash seed, measured counts and its warning) as
:attr:`DerivedAnnotationGenome.derived_annotation`. Construction refuses a set whose
manifest does not say its only annotation is derived, whose record is not the one for
this GFF and FASTA, or whose GFF does not open with the derived-annotation pragma.

The gene ids are the S288C systematic names Liftoff carried over (``YAL068C``,
``Q0045``): Liftoff ran without ``-copies``, so a reference gene is placed at most once
and no id is suffixed. The ``gene`` rows are the protein-coding ORFs, as in SGD; the
RNA genes, pseudogenes and blocked reading frames are loci for name resolution, not
members of ``gene_set``. A gene's CDS is its lifted CDS rows spliced from the target
FASTA. No protein is read (``fasta_protein`` is empty): the set holds no protein FASTA,
and a translation of a lifted model is not a released protein, since the record
measures lifted models with internal stops and frame shifts. ``alias`` is the S288C
``Alias`` the lifted row carries (standard names, labels of the reference gene).

GO is EMPTY, a stated absence (:attr:`DerivedAnnotationGenome.GO_ABSENCE`): the lifted
rows still carry S288C's ``Ontology_term`` values, which are S288C's evidence and are
not read.

Sequence keys follow the NCBI yeast classes (:mod:`.ncbi`): an assembled molecule takes
its chromosome key (1 to 16, the mitochondrion 0, the 2-micron plasmid 17), and every
scaffold, unlocalized or unplaced, takes ``SCAFFOLD_KEY_OFFSET`` plus its WGS ordinal,
as YJM789's do. A scaffold the report assigns to the mitochondrion (YPH499 ASM76637v2,
FL100, YS9) therefore has a scaffold key, not 0, and
:attr:`DerivedAnnotationGenome.assigned_molecules` gives the molecule the report places
each sequence on (None for an unplaced scaffold). The mitochondrial caveat of
:func:`torchcell.sequence.genome.derived_annotation.mitochondrial_caveats` applies to
every set: the lifted mitochondrial models are not usable as they stand.
"""

from __future__ import annotations

from pathlib import Path
from types import MappingProxyType
from typing import Any, ClassVar, Final, Literal

from attrs import define, field

from torchcell.sequence.genome.bacterial import GenomeAnnotationMismatchError
from torchcell.sequence.genome.derived_annotation import (
    DerivedAnnotationRecord,
    is_derived_gff,
)
from torchcell.sequence.genome.registry import (
    ROLE_DERIVED_ANNOTATION,
    SCEREVISIAE_W303_ASM216351V1,
    SCEREVISIAE_YPH499_SCYPH499,
    SGD_S288C_R64,
    load_genome_manifest,
    resolve,
)
from torchcell.sequence.genome.scerevisiae.gff3_fasta import (
    Gff3FastaAssembly,
    Gff3FastaGene,
    Gff3FastaGenome,
    gff3_fasta_classes,
)
from torchcell.sequence.genome.scerevisiae.ncbi import (
    MITOCHONDRION,
    PLASMID_2MICRON,
    SCAFFOLD_KEY_OFFSET,
    read_sequence_report,
    scaffold_keys,
)

#: The tool and version every deposited derivation was made with; a set's record that
#: names another is refused at construction.
LIFTOFF: Final = ("Liftoff", "v1.6.3")
#: The gene-level SGD types that were lifted (the record's ``feature_types``). The
#: locus types of every derived class; SGD's ``transposable_element_gene`` was not lifted.
DERIVED_LOCUS_FEATURE_TYPES: Final = frozenset(
    {
        "gene",
        "pseudogene",
        "blocked_reading_frame",
        "tRNA_gene",
        "ncRNA_gene",
        "snoRNA_gene",
        "snRNA_gene",
        "rRNA_gene",
        "telomerase_RNA_gene",
    }
)
#: Every ``gene`` row id of the fourteen derived GFFs, MEASURED 2026-12-11: an S288C
#: nuclear ORF name or a mitochondrial ``Q`` name.
S288C_ORF_ID_PATTERN: Final = r"Y[A-P][LR]\d{3}[WC](?:-[A-Z])?|Q\d{4}"


@define(repr=False)
class DerivedAnnotationGene(Gff3FastaGene):
    """A gene of a derived set: an S288C gene model placed on another assembly.

    ``name`` is the lifted ``Name`` (the systematic name), ``alias`` the lifted
    ``Alias`` (S288C's standard names), ``orf_classification`` SGD's class of the
    REFERENCE gene, and ``lift_coverage`` and ``lift_identity`` Liftoff's measures of
    this placement (``coverage``, ``sequence_ID``). ``go`` is None.
    """

    #: Every gene of a derived set says so.
    ANNOTATION_ORIGIN: ClassVar[Literal["derived"]] = "derived"

    def annotate(self, gene_feature: Any) -> None:
        """The general attributes, then the lifted alias and Liftoff's measures."""
        super().annotate(gene_feature)
        attributes = gene_feature.attributes
        self.alias = attributes.get("Alias", None)
        self.orf_classification = attributes.get("orf_classification", [None])[0]
        self.lift_coverage = float(attributes["coverage"][0])
        self.lift_identity = float(attributes["sequence_ID"][0])


@define(eq=False)
class DerivedAnnotationGenome[GeneT: DerivedAnnotationGene](Gff3FastaGenome[GeneT]):
    """A yeast genome read from a set whose only gene models are derived.

    The GFF3 + FASTA reader with what makes derived visible: :attr:`ANNOTATION_ORIGIN`,
    the set's :attr:`derived_annotation` record, and the refusals of
    :meth:`_read_sequences`. A subclass is bound by :func:`derived_annotation_classes`.
    """

    ANNOTATION_ORIGIN: ClassVar[Literal["derived"]] = "derived"
    GO_ABSENCE: ClassVar[str] = (
        "the gene models are DERIVED (S288C models lifted onto this assembly); the "
        "lifted rows carry S288C's Ontology_term values, which are S288C's evidence "
        "and not this assembly's, so they are not read"
    )

    derived_annotation: DerivedAnnotationRecord = field(
        init=False, default=None, repr=False
    )

    @property
    def assigned_molecules(self) -> dict[str, int | None]:
        """Each sequence to the molecule its assembly report places it on.

        A chromosome or the mitochondrion (0) for an assembled molecule and for an
        unlocalized scaffold, None for an unplaced scaffold; read from the set's
        sha256-pinned report (:func:`.ncbi.read_sequence_report`).
        """
        report = resolve(self.ASSEMBLY_SET, report_member(self.ASSEMBLY))
        return {
            seqid: molecule
            for seqid, (_, molecule) in read_sequence_report(report).items()
        }

    def _read_sequences(self) -> None:
        """Refuse a set that is not derived as declared, then read it GFF3 + FASTA.

        The manifest's only annotation must be derived, its one derivation record
        must be Liftoff's of the SGD set onto this FASTA with this GFF as output and
        this class's locus types, and the GFF must open with the derived pragma.
        """
        assembly = self.ASSEMBLY
        manifest = load_genome_manifest(self.ASSEMBLY_SET)
        roles = {record.path: record.role for record in manifest.files}
        if (
            manifest.annotation_origin != "derived"
            or len(manifest.derived_annotations) != 1
            or roles.get(assembly.gff_member) != ROLE_DERIVED_ANNOTATION
        ):
            raise GenomeAnnotationMismatchError(
                f"{self.ASSEMBLY_SET}: read as derived, but its manifest's annotation "
                f"is {manifest.annotation_origin!r} with "
                f"{len(manifest.derived_annotations)} derivation record(s) and "
                f"{assembly.gff_member} has the role {roles.get(assembly.gff_member)!r}"
            )
        record = manifest.derived_annotations[0]
        found = (
            record.output,
            record.target_sequence,
            record.source_assembly_set,
            (record.tool, record.tool_version),
            frozenset(record.feature_types),
        )
        wanted = (
            assembly.gff_member,
            assembly.dna_fasta_member,
            SGD_S288C_R64,
            LIFTOFF,
            DERIVED_LOCUS_FEATURE_TYPES,
        )
        if found != wanted:
            raise GenomeAnnotationMismatchError(
                f"{self.ASSEMBLY_SET}: the derivation record says {found}, not {wanted}"
            )
        if not is_derived_gff(Path(self._gff_path)):
            raise GenomeAnnotationMismatchError(
                f"{assembly.gff_member} does not open with the derived-annotation pragma"
            )
        self.derived_annotation = record
        super()._read_sequences()


def report_member(assembly: Gff3FastaAssembly) -> str:
    """The set's NCBI assembly report, named from its genome FASTA."""
    return assembly.dna_fasta_member.removesuffix("_genomic.fna.gz") + (
        "_assembly_report.txt"
    )


def derived_assembly(
    strain: str,
    assembly_set: str,
    accession: str,
    assembly_name: str,
    sequences: dict[str, int],
    notes: str,
) -> Gff3FastaAssembly:
    """One derived set as the GFF3 + FASTA reader reads it.

    ``sequences`` is the set's sequence table under the keys of
    :func:`.ncbi.read_sequence_report`, written out so a reader of this module sees it
    (``test_derived.py`` re-reads each from the deposited report).
    """
    stem = f"{accession}_{assembly_name}"
    return Gff3FastaAssembly(
        organism="Saccharomyces cerevisiae",
        strain=strain,
        assembly_set=assembly_set,
        genome_version=assembly_name,
        annotation_name=(
            f"DERIVED annotation (Liftoff {LIFTOFF[1]} of {SGD_S288C_R64}, not released)"
        ),
        annotation_release=f"DERIVED from {SGD_S288C_R64} onto {accession}",
        dna_fasta_member=f"{stem}_genomic.fna.gz",
        gff_member=f"{stem}_genomic.DERIVED_liftoff_from_{SGD_S288C_R64}.gff3.gz",
        protein_fasta_member=None,
        cds_fasta_member=None,
        product_keying="gff_cds_spliced",
        feature_id_prefix="",
        locus_feature_types=DERIVED_LOCUS_FEATURE_TYPES,
        sequences=sequences,
        gene_id_pattern=S288C_ORF_ID_PATTERN,
        default_genome_root=f"data/derived_annotation/{assembly_set}",
        notes=(
            f"NCBI GenBank assembly {accession} ({assembly_name}), released without "
            "annotation. The gene models are DERIVED: the SGD S288C R64-4-1 models "
            f"lifted by Liftoff {LIFTOFF[1]}. {notes}"
        ),
    )


def derived_annotation_classes(
    assembly: Gff3FastaAssembly, stem: str
) -> tuple[type[DerivedAnnotationGene], type[DerivedAnnotationGenome[Any]]]:
    """The gene and genome class that read one derived set: ``<stem>DerivedGene`` and
    ``<stem>DerivedGenome``, bound by :func:`.gff3_fasta.gff3_fasta_classes`.
    """
    gene_cls, genome_cls = gff3_fasta_classes(
        assembly,
        f"{stem}Derived",
        gene_base=DerivedAnnotationGene,
        genome_base=DerivedAnnotationGenome,  # type: ignore[type-abstract]  # the factory binds gene_class
        module=__name__,
    )
    return gene_cls, genome_cls  # type: ignore[return-value]  # bound to the derived bases


def _chromosomes(accessions: list[str]) -> dict[str, int]:
    """Sixteen chromosome accessions in chromosome order, keyed 1 to 16."""
    if len(accessions) != 16:
        raise ValueError(f"{len(accessions)} chromosome accessions, not 16")
    return {accession: n for n, accession in enumerate(accessions, start=1)}


def _run(prefix: str, first: int, count: int) -> list[str]:
    """``count`` consecutive GenBank accessions ``<prefix><6 digits>.1`` from ``first``."""
    return [f"{prefix}{n:06d}.1" for n in range(first, first + count)]


# --------------------------------------------------------------------------- #
# The fourteen deposited sets (scripts/provision_yeast_derived_annotation.py, Liftoff
# job 8928). Each table is the literal of the set's deposited assembly report:
# chromosome-level sets name their molecules, scaffold sets are WGS ordinals.
# --------------------------------------------------------------------------- #
W303_ASM216351V1_ASSEMBLY = derived_assembly(
    "W303",
    SCEREVISIAE_W303_ASM216351V1,
    "GCA_002163515.1",
    "ASM216351v1",
    {
        **_chromosomes(_run("CM", 7964, 16)),
        "CM007980.1": PLASMID_2MICRON,
        "CM007981.1": MITOCHONDRION,
        # Three scaffolds the report assigns to chromosome XII, not placed on it.
        **{f"LYZE01{n:06d}.1": SCAFFOLD_KEY_OFFSET + n for n in (19, 20, 21)},
    },
    "Princeton University, 2017, chromosome level; the W303 host token's set.",
)
W303_ASM29281V1_ASSEMBLY = derived_assembly(
    "W303",
    "scerevisiae_W303_ASM29281v1",
    "GCA_000292815.1",
    "ASM29281v1",
    {
        **_chromosomes(_run("CM", 1806, 16)),
        "CM001822.1": PLASMID_2MICRON,
        "CM001823.1": MITOCHONDRION,
    },
    "MPI Molecular Genetics, 2013, chromosome level.",
)
YPH499_SCYPH499_ASSEMBLY = derived_assembly(
    "YPH499",
    SCEREVISIAE_YPH499_SCYPH499,
    "GCA_026000965.1",
    "ScYPH499_1.0",
    {**_chromosomes(_run("AP", 26832, 16)), "AP026848.1": MITOCHONDRION},
    "Ohta Lab, The University of Tokyo, 2022, chromosome level; the YPH499 host "
    "token's set.",
)
YPH499_ASM76637V2_ASSEMBLY = derived_assembly(
    "YPH499",
    "scerevisiae_YPH499_ASM76637v2",
    "GCA_000766375.2",
    "ASM76637v2",
    scaffold_keys("JRIO01", 344),
    "Stanford University, 2014, 344 scaffolds, 64 of them assigned to the "
    "mitochondrion.",
)
YPS606_ASSEMBLY = derived_assembly(
    "YPS606",
    "scerevisiae_YPS606_ASM2269569v1",
    "GCA_022695695.1",
    "ASM2269569v1",
    # Chromosome IX is CP093641.1, between IV and V in accession order.
    _chromosomes(
        [*_run("CP", 93637, 4), *_run("CP", 93642, 4), "CP093641.1"]
        + _run("CP", 93646, 7)
    ),
    "UC Irvine, 2022, chromosome level, no mitochondrial sequence.",
)
BC187_ASSEMBLY = derived_assembly(
    "BC187",
    "scerevisiae_BC187_ASM2572722v1",
    "GCA_025727225.1",
    "ASM2572722v1",
    _chromosomes(
        [*_run("CP", 93733, 4), *_run("CP", 93738, 4), "CP093737.1"]
        + _run("CP", 93742, 7)
    ),
    "UC Irvine, 2022, chromosome level, no mitochondrial sequence.",
)
DBVPG1373_ASSEMBLY = derived_assembly(
    "DBVPG1373",
    "scerevisiae_DBVPG1373_ASM1939465v1",
    "GCA_019394655.1",
    "ASM1939465v1",
    scaffold_keys("PCES01", 285),
    "The University of Hong Kong, 2021, 285 unplaced contigs.",
)
ETHANOL_RED_ASSEMBLY = derived_assembly(
    "Ethanol Red",
    "scerevisiae_EthanolRed_ASM2925590v1",
    "GCA_029255905.1",
    "ASM2925590v1",
    scaffold_keys("SKCC01", 157),
    "Padova University, 2023, 157 unplaced scaffolds.",
)
FL100_ASSEMBLY = derived_assembly(
    "FL100",
    "scerevisiae_FL100_ASM76651v2",
    "GCA_000766515.2",
    "ASM76651v2",
    scaffold_keys("JRIT01", 402),
    "Stanford University, 2014, 402 scaffolds, 71 of them assigned to the "
    "mitochondrion.",
)
L1374_ASSEMBLY = derived_assembly(
    "L1374",
    "scerevisiae_L1374_ASM2572718v1",
    "GCA_025727185.1",
    "ASM2572718v1",
    _chromosomes(
        [*_run("CP", 93701, 4), *_run("CP", 93706, 4), "CP093705.1"]
        + _run("CP", 93710, 7)
    ),
    "UC Irvine, 2022, chromosome level, no mitochondrial sequence; NCBI writes the "
    "strain L_1374.",
)
NCYC110_ASSEMBLY = derived_assembly(
    "NCYC110",
    "scerevisiae_NCYC110_ASM1939426v1",
    "GCA_019394265.1",
    "ASM1939426v1",
    scaffold_keys("PCEH01", 299),
    "The University of Hong Kong, 2021, 299 unplaced contigs.",
)
NCYC361_ASSEMBLY = derived_assembly(
    "NCYC361",
    "scerevisiae_NCYC361_NCYC361",
    "GCA_947344455.1",
    "NCYC361",
    scaffold_keys("CAMZUX010", 17),
    "Quadram Institute Bioscience, 2022, 17 unplaced scaffolds.",
)
UWOPS05_217_3_ASSEMBLY = derived_assembly(
    "UWOPS05-217.3",
    "scerevisiae_UWOPS05-217.3_ASM1939394v1",
    "GCA_019393945.1",
    "ASM1939394v1",
    scaffold_keys("PCDZ01", 283),
    "The University of Hong Kong, 2021, 283 unplaced contigs.",
)
YS9_ASSEMBLY = derived_assembly(
    "YS9",
    "scerevisiae_YS9_ASM76616v2",
    "GCA_000766165.2",
    "ASM76616v2",
    scaffold_keys("JRIB01", 851),
    "Stanford University, 2014, 851 scaffolds, 27 of them assigned to the "
    "mitochondrion.",
)

W303Asm216351v1DerivedGene, W303Asm216351v1DerivedGenome = derived_annotation_classes(
    W303_ASM216351V1_ASSEMBLY, "W303Asm216351v1"
)
W303Asm29281v1DerivedGene, W303Asm29281v1DerivedGenome = derived_annotation_classes(
    W303_ASM29281V1_ASSEMBLY, "W303Asm29281v1"
)
Yph499ScYph499DerivedGene, Yph499ScYph499DerivedGenome = derived_annotation_classes(
    YPH499_SCYPH499_ASSEMBLY, "Yph499ScYph499"
)
Yph499Asm76637v2DerivedGene, Yph499Asm76637v2DerivedGenome = derived_annotation_classes(
    YPH499_ASM76637V2_ASSEMBLY, "Yph499Asm76637v2"
)
Yps606DerivedGene, Yps606DerivedGenome = derived_annotation_classes(
    YPS606_ASSEMBLY, "Yps606"
)
Bc187DerivedGene, Bc187DerivedGenome = derived_annotation_classes(
    BC187_ASSEMBLY, "Bc187"
)
Dbvpg1373DerivedGene, Dbvpg1373DerivedGenome = derived_annotation_classes(
    DBVPG1373_ASSEMBLY, "Dbvpg1373"
)
EthanolRedDerivedGene, EthanolRedDerivedGenome = derived_annotation_classes(
    ETHANOL_RED_ASSEMBLY, "EthanolRed"
)
Fl100DerivedGene, Fl100DerivedGenome = derived_annotation_classes(
    FL100_ASSEMBLY, "Fl100"
)
L1374DerivedGene, L1374DerivedGenome = derived_annotation_classes(
    L1374_ASSEMBLY, "L1374"
)
Ncyc110DerivedGene, Ncyc110DerivedGenome = derived_annotation_classes(
    NCYC110_ASSEMBLY, "Ncyc110"
)
Ncyc361DerivedGene, Ncyc361DerivedGenome = derived_annotation_classes(
    NCYC361_ASSEMBLY, "Ncyc361"
)
Uwops052173DerivedGene, Uwops052173DerivedGenome = derived_annotation_classes(
    UWOPS05_217_3_ASSEMBLY, "Uwops052173"
)
Ys9DerivedGene, Ys9DerivedGenome = derived_annotation_classes(YS9_ASSEMBLY, "Ys9")

#: Every derived set this module reads, by assembly-set id, in the registry's order.
DERIVED_ANNOTATION_GENOMES: Final = MappingProxyType(
    {
        cls.ASSEMBLY_SET: cls
        for cls in (
            W303Asm216351v1DerivedGenome,
            W303Asm29281v1DerivedGenome,
            Yph499ScYph499DerivedGenome,
            Yph499Asm76637v2DerivedGenome,
            Yps606DerivedGenome,
            Bc187DerivedGenome,
            Dbvpg1373DerivedGenome,
            EthanolRedDerivedGenome,
            Fl100DerivedGenome,
            L1374DerivedGenome,
            Ncyc110DerivedGenome,
            Ncyc361DerivedGenome,
            Uwops052173DerivedGenome,
            Ys9DerivedGenome,
        )
    }
)
