# torchcell/sequence/genome/scerevisiae/ncbi.py
# [[torchcell.sequence.genome.scerevisiae.ncbi]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/sequence/genome/scerevisiae/ncbi.py
# Test file: tests/torchcell/sequence/genome/scerevisiae/test_ncbi.py

"""A yeast genome read GenBank-first from an NCBI assembly set (#990).

``SCerevisiaeGenome`` reads the SGD release: SGD's own GFF, its chromosome naming, its
systematic names, and GO from the GFF's ``Ontology_term``. A strain SGD does not cover
has none of those. What it does have is an NCBI assembly, and this module reads one:
the GenBank flat file first (the loci and their CDS), with the GFF for coordinates, the
replicon FASTA for sequence, and the assembly report as the replicon table.

The identifiers are the assembly's OWN. CEN.PK113-7D's locus tags are the ``SCEN_*``
namespace, which is a different identifier space from S288C's systematic names, and
this class never maps between them: a genotype written against this assembly is keyed by
its tags, and a crosswalk to S288C, if one is ever wanted, is a derived artifact
computed where it is used, never a silent substitution at read time.

``go_annotations`` is EMPTY for such a set, and that is a stated absence rather than a
gap this class fills: no GO release is keyed to ``SCEN_*`` tags, and borrowing S288C's
GO through a name match would attribute S288C's evidence to another strain's loci.
``go_source`` records which set and member the absence was decided from.

Why this is not a ``BacterialGenome``: that class is correct for one replicon
(``fasta_chromosome`` and ``_read_sequences`` refuse a flat file with any other) and its
GO route requires a GAF or GOA file. A yeast assembly has 17 replicons and no GAF, so it
is read here, beside it, reusing its file readers rather than widening its invariants.
"""

from __future__ import annotations

import os.path as osp
import re
from types import MappingProxyType
from typing import Any, ClassVar, Final, cast

from attrs import define, field
from pydantic import BaseModel, ConfigDict, Field
from sortedcontainers import SortedSet

from torchcell.sequence.genome.bacterial import (
    GO_BASIC_OBO,
    GenBankAnnotation,
    GenBankLocus,
    GenomeAnnotationMismatchError,
    read_fasta,
    read_genbank,
    read_protein_fasta,
)
from torchcell.sequence.genome.base import (
    AnnotatedGene,
    AnnotatedGenome,
    GenomeReleaseFiles,
)
from torchcell.sequence.genome.registry import (
    GO_RELEASE_20260805,
    SCEREVISIAE_CENPK113_7D,
    SCEREVISIAE_RM11_1A,
    SCEREVISIAE_YJM320,
    SCEREVISIAE_YJM326,
    SCEREVISIAE_YJM428,
    SCEREVISIAE_YJM470,
    SCEREVISIAE_YJM789,
    SCEREVISIAE_YJM981,
    SCEREVISIAE_YJM1133,
    resolve,
)

#: The mitochondrion's chromosome key, the SGD convention this repo already uses.
MITOCHONDRION = 0
#: The 2-micron plasmid's key: not a chromosome, and outside the 1-16 + 0 range, so a
#: query over the nuclear chromosomes never picks it up by accident.
PLASMID_2MICRON = 17

_ROMAN = MappingProxyType(
    {
        "I": 1,
        "II": 2,
        "III": 3,
        "IV": 4,
        "V": 5,
        "VI": 6,
        "VII": 7,
        "VIII": 8,
        "IX": 9,
        "X": 10,
        "XI": 11,
        "XII": 12,
        "XIII": 13,
        "XIV": 14,
        "XV": 15,
        "XVI": 16,
    }
)


class NcbiYeastAssembly(BaseModel):
    """One NCBI yeast assembly as a genome class reads it from its assembly set."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    organism: str
    strain: str
    assembly_set: str
    genbank_assembly: str = Field(description='e.g. "GCA_002571405.2_ASM257140v2".')
    locus_tag_pattern: str = Field(
        description="Every GenBank locus tag of the assembly fully matches it."
    )
    replicons: dict[str, int] = Field(
        description="GenBank accession to chromosome key, the assembly report's table."
    )
    default_genome_root: str = Field(
        description="The default data.db cache root, relative like data/sgd/genome."
    )
    notes: str

    @property
    def accession(self) -> str:
        """The GenBank assembly accession, the ``GCA_`` head of ``genbank_assembly``."""
        return "_".join(self.genbank_assembly.split("_")[:2])

    @property
    def assembly_name(self) -> str:
        """NCBI's assembly name, what follows the accession in ``genbank_assembly``."""
        return self.genbank_assembly.removeprefix(self.accession + "_")

    @property
    def genbank_member(self) -> str:
        """The GenBank flat file, the primary ingest."""
        return f"{self.genbank_assembly}_genomic.gbff.gz"

    @property
    def gff_member(self) -> str:
        """The GenBank GFF3 that ``data.db`` is built from."""
        return f"{self.genbank_assembly}_genomic.gff.gz"

    @property
    def dna_fasta_member(self) -> str:
        """The replicon sequences."""
        return f"{self.genbank_assembly}_genomic.fna.gz"

    @property
    def protein_fasta_member(self) -> str:
        """The proteins, keyed by protein accession."""
        return f"{self.genbank_assembly}_protein.faa.gz"

    @property
    def assembly_report_member(self) -> str:
        """The assembly report, whose table is the source of :attr:`replicons`."""
        return f"{self.genbank_assembly}_assembly_report.txt"


#: Scaffold keys start past this offset, so the key of an unplaced scaffold is never
#: read as a chromosome number (1-16), the mitochondrion (0) or the 2-micron plasmid (17).
SCAFFOLD_KEY_OFFSET: Final = 1000

#: The "Assigned-Molecule" names NCBI assembly reports of S. cerevisiae use, to the
#: chromosome key. Each spelling was read off a deposited report: Roman numerals
#: (CEN.PK113-7D, the Duke YJM strains), arabic numbers (Y55, YJM789), ``MT`` and ``MIT``
#: for the mitochondrion (Y55 writes ``MIT``), ``p2uM`` and ``2 micron`` for the plasmid
#: (the Duke strains write ``2 micron``; the two W303 assemblies of the derived sets
#: write ``p2-micron``, GCA_002163515.1, and ``2-micron``, GCA_000292815.1).
_MOLECULE_KEYS: Final = MappingProxyType(
    {
        **_ROMAN,
        **{str(n): n for n in range(1, 17)},
        "MT": MITOCHONDRION,
        "MIT": MITOCHONDRION,
        "p2uM": PLASMID_2MICRON,
        "2 micron": PLASMID_2MICRON,
        "p2-micron": PLASMID_2MICRON,
        "2-micron": PLASMID_2MICRON,
    }
)
_ASSEMBLED_MOLECULE: Final = "assembled-molecule"
_UNLOCALIZED_SCAFFOLD: Final = "unlocalized-scaffold"
_UNPLACED_SCAFFOLD: Final = "unplaced-scaffold"
#: How the Broad names an unplaced scaffold in an assembly report's Sequence-Name column.
_BROAD_SCAFFOLD_NAME: Final = re.compile(r"scaffold_(\d+)")
#: A WGS scaffold accession: the project prefix, the 6-digit ordinal, the version.
_WGS_ACCESSION: Final = re.compile(r"(?P<prefix>[A-Z]+\d+?)(?P<ordinal>\d{6})\.\d+")


def _report_rows(path: str) -> list[list[str]]:
    """The table rows of an NCBI assembly report (comment and blank lines dropped)."""
    with open(path) as handle:
        rows = [
            line.rstrip("\n").split("\t")
            for line in handle
            if line.strip() and not line.startswith("#")
        ]
    if not rows:
        raise ValueError(f"{osp.basename(path)} lists no replicon")
    return rows


def read_assembly_report(path: str) -> dict[str, int]:
    """The replicon table of an NCBI assembly report: GenBank accession to chromosome key.

    For an assembly whose every sequence is an assembled molecule. A chromosome takes
    its own number, the mitochondrion 0 and the 2-micron plasmid 17
    (:data:`_MOLECULE_KEYS`). A molecule name outside those is refused rather than given
    a key, because a wrong key silently moves a gene to another chromosome, and so is a
    row that is not an assembled molecule (a scaffold-level report is read by
    :func:`read_scaffold_report`).
    """
    out: dict[str, int] = {}
    for fields in _report_rows(path):
        role, molecule, accession = fields[1], fields[2], fields[4]
        if role != _ASSEMBLED_MOLECULE:
            raise ValueError(
                f"{osp.basename(path)}: {accession} is a {role}, not an assembled "
                "molecule"
            )
        if molecule not in _MOLECULE_KEYS:
            raise ValueError(
                f"{osp.basename(path)}: molecule {molecule!r} has no chromosome key"
            )
        out[accession] = _MOLECULE_KEYS[molecule]
    return out


def read_scaffold_report(path: str) -> dict[str, int]:
    """A scaffold-level NCBI assembly report: scaffold accession to the chromosome the
    report assigns it to.

    Every row must be an unlocalized scaffold: the chromosome is known and the position
    on it is not, so the value is where the scaffold belongs and NOT a sequence key (two
    scaffolds of one chromosome share it). A genome class keys such a set by scaffold
    (:func:`scaffold_keys`) and this table is how a scaffold is placed on a chromosome.
    """
    out: dict[str, int] = {}
    for fields in _report_rows(path):
        role, molecule, accession = fields[1], fields[2], fields[4]
        if role != _UNLOCALIZED_SCAFFOLD:
            raise ValueError(
                f"{osp.basename(path)}: {accession} is a {role}, not an unlocalized "
                "scaffold"
            )
        if molecule not in _MOLECULE_KEYS:
            raise ValueError(
                f"{osp.basename(path)}: molecule {molecule!r} has no chromosome key"
            )
        out[accession] = _MOLECULE_KEYS[molecule]
    return out


def read_unplaced_report(path: str) -> dict[str, int]:
    """An unplaced-scaffold NCBI assembly report: scaffold accession to its sequence key.

    Every row must be an unplaced scaffold named ``scaffold_<n>`` (the Broad's naming,
    RM11-1a): no chromosome is known for it, so the key is :data:`SCAFFOLD_KEY_OFFSET`
    plus the report's own ordinal ``n``. The accessions of such a set need not run in a
    WGS series (RM11-1a's scaffold_10 is DS981519.1 among CH408043.1 to CH408058.1), so
    :func:`scaffold_keys` cannot build its table and the report is the source.
    """
    out: dict[str, int] = {}
    for fields in _report_rows(path):
        name, role, accession = fields[0], fields[1], fields[4]
        if role != _UNPLACED_SCAFFOLD:
            raise ValueError(
                f"{osp.basename(path)}: {accession} is a {role}, not an unplaced "
                "scaffold"
            )
        found = _BROAD_SCAFFOLD_NAME.fullmatch(name)
        if found is None:
            raise ValueError(
                f"{osp.basename(path)}: sequence name {name!r} is not scaffold_<n>"
            )
        out[accession] = SCAFFOLD_KEY_OFFSET + int(found.group(1))
    return out


def read_sequence_report(path: str) -> dict[str, tuple[int, int | None]]:
    """Every sequence of an NCBI assembly report: ``(sequence key, assigned molecule)``.

    For a report that mixes assembled molecules and scaffolds, which the readers
    above each refuse. The keys follow both of them: an assembled molecule takes its
    molecule key (1 to 16, the mitochondrion 0, the 2-micron plasmid 17), and a
    scaffold, unlocalized or unplaced, takes :data:`SCAFFOLD_KEY_OFFSET` plus its WGS
    ordinal (:func:`scaffold_keys`), never a chromosome number. The assigned molecule
    is where the report places the sequence: its own key for an assembled molecule,
    the chromosome (or the mitochondrion, 0) for an unlocalized scaffold, and None for
    an unplaced one. A molecule name outside :data:`_MOLECULE_KEYS`, a scaffold whose
    accession is not a WGS accession, another role, and two sequences on one key are
    refused.
    """
    out: dict[str, tuple[int, int | None]] = {}
    for fields in _report_rows(path):
        role, molecule, accession = fields[1], fields[2], fields[4]
        if role not in (_ASSEMBLED_MOLECULE, _UNLOCALIZED_SCAFFOLD, _UNPLACED_SCAFFOLD):
            raise ValueError(f"{osp.basename(path)}: {accession} is a {role}")
        if role != _UNPLACED_SCAFFOLD and molecule not in _MOLECULE_KEYS:
            raise ValueError(
                f"{osp.basename(path)}: molecule {molecule!r} has no chromosome key"
            )
        if role == _ASSEMBLED_MOLECULE:
            out[accession] = (_MOLECULE_KEYS[molecule], _MOLECULE_KEYS[molecule])
            continue
        wgs = _WGS_ACCESSION.fullmatch(accession)
        if wgs is None:
            raise ValueError(
                f"{osp.basename(path)}: scaffold {accession} is not a WGS accession"
            )
        placed = None if role == _UNPLACED_SCAFFOLD else _MOLECULE_KEYS[molecule]
        out[accession] = (SCAFFOLD_KEY_OFFSET + int(wgs["ordinal"]), placed)
    keys = [key for key, _ in out.values()]
    if len(set(keys)) != len(keys):
        raise ValueError(f"{osp.basename(path)}: two sequences share a key")
    return out


def scaffold_keys(wgs_prefix: str, count: int) -> dict[str, int]:
    """The sequence keys of a WGS scaffold set: ``<prefix><6-digit ordinal>.1`` to
    :data:`SCAFFOLD_KEY_OFFSET` plus the ordinal, for ordinals 1 to ``count``.

    A scaffold's key is its ordinal in the WGS project, never a chromosome number.
    """
    return {
        f"{wgs_prefix}{n:06d}.1": SCAFFOLD_KEY_OFFSET + n for n in range(1, count + 1)
    }


#: CEN.PK113-7D (GCA_002571405.2, ASM257140v2), deposited by
#: ``scripts/provision_yeast_genomes.py``. The replicon table is the literal of the
#: deposited assembly report, which ``test_ncbi.py`` re-reads and compares.
CENPK113_7D_ASSEMBLY = NcbiYeastAssembly(
    organism="Saccharomyces cerevisiae",
    strain="CEN.PK113-7D",
    assembly_set=SCEREVISIAE_CENPK113_7D,
    genbank_assembly="GCA_002571405.2_ASM257140v2",
    # MEASURED on the deposited flat file: 6,171 distinct tags, 5,886 of the form
    # SCEN_<replicon letter><5 digits> and 285 tRNA tags of the form
    # SCEN_<letter>trna<n>[<amino-acid letter>] (4 of them with no trailing letter).
    locus_tag_pattern=r"SCEN_[A-Z](?:\d{5}|trna\d+[A-Z]?)",
    replicons={
        "CP046081.1": 1,
        "CP046082.1": 2,
        "CP046083.1": 3,
        "CP046084.1": 4,
        "CP046085.1": 5,
        "CP046086.1": 6,
        "CP046087.1": 7,
        "CP046088.1": 8,
        "CP046089.1": 9,
        "CP046090.1": 10,
        "CP046091.1": 11,
        "CP046092.1": 12,
        "CP046093.1": 13,
        "CP046094.1": 14,
        "CP046095.1": 15,
        "CP046096.1": 16,
        "CP046097.1": PLASMID_2MICRON,
        "CP046098.1": MITOCHONDRION,
    },
    default_genome_root="data/ncbi/cenpk113_7d",
    notes=(
        "The CEN.PK reference the CEN.PK-derived engineering strains are written "
        "against (#990). Locus tags are SCEN_*, never S288C systematic names, and the "
        "set carries no GO file."
    ),
)


@define(repr=False)
class NcbiYeastGene(AnnotatedGene):
    """A gene of an :class:`NcbiYeastGenome`: coordinates from ``data.db``, names and
    product from its :class:`GenBankLocus`, and no GO.

    The same shape as the bacterial gene, minus GO: the assembly's loci are reached by
    no GO release, so ``go`` is ``None`` on every gene and the absence is recorded on
    the genome rather than implied per gene.
    """

    #: NCBI writes a gene's GFF ``ID`` as ``gene-<locus_tag>``.
    FEATURE_ID_PREFIX: ClassVar[str] = "gene-"
    #: GFF seqid (the GenBank replicon accession) to the chromosome key.
    REPLICONS: ClassVar[Any]

    locus: GenBankLocus = field(kw_only=True, repr=False)

    @classmethod
    def seqid_to_chromosome(cls, seqid: str) -> int:
        """The chromosome key of a replicon in :attr:`REPLICONS`; any other is refused."""
        if seqid not in cls.REPLICONS:
            raise ValueError(
                f"{cls.__name__}: seqid {seqid!r} is not one of the replicons "
                f"{sorted(cls.REPLICONS)}"
            )
        return int(cls.REPLICONS[seqid])

    def annotate(self, gene_feature: Any) -> None:
        """GFF ``Name`` and ``Note``, then names, product and xrefs from the flat file."""
        self.name = gene_feature.attributes.get("Name", None)
        self.note = gene_feature.attributes.get("Note", None)
        self.alias = list(self.locus.synonyms) or None
        self.go = None
        self.symbol = self.locus.symbol
        self.synonyms = list(self.locus.synonyms)
        self.old_locus_tags = list(self.locus.old_locus_tags)
        self.product = self.locus.product
        self.protein_id = self.locus.protein_id
        self.db_xrefs = list(self.locus.db_xrefs)
        self.pseudo = self.locus.pseudo


@define(eq=False)
class NcbiYeastGenome[GeneT: NcbiYeastGene](AnnotatedGenome[GeneT]):
    """A yeast genome read GenBank-first from one NCBI assembly set.

    A subclass binds :attr:`ASSEMBLY` and the base class variables and declares its
    gene class, whose ``REPLICONS`` is the assembly's replicon table. The ``data.db``
    cache contract is the base class's.

    ``genbank`` is the parsed flat file and ``go_annotations`` is empty by construction
    (:attr:`GO_ABSENCE` says why). ``fasta_cds`` holds each coding locus's CDS from the
    flat file, so the set needs no CDS FASTA member.
    """

    #: The assembly this class reads.
    ASSEMBLY: ClassVar[NcbiYeastAssembly]
    #: The gene-like locus types of an NCBI GenBank GFF3.
    LOCUS_FEATURE_TYPES: ClassVar[frozenset[str]] = frozenset({"gene", "pseudogene"})
    #: Why a set read by this class carries no GO.
    GO_ABSENCE: ClassVar[str] = (
        "no GO release is keyed to this assembly's locus tags; S288C's GO is not "
        "borrowed through a name match, because that would attribute one strain's "
        "evidence to another strain's loci"
    )

    genbank: GenBankAnnotation = field(init=False, default=None, repr=False)
    _genbank_path: str = field(init=False, default=None, repr=False)

    @classmethod
    def release_files(cls) -> GenomeReleaseFiles:
        """The GenBank GFF, the replicon FASTA and the protein FASTA; no CDS FASTA."""
        return GenomeReleaseFiles(
            dna_fasta=cls.ASSEMBLY.dna_fasta_member,
            gff=cls.ASSEMBLY.gff_member,
            protein_fasta=cls.ASSEMBLY.protein_fasta_member,
            cds_fasta=None,
        )

    @classmethod
    def fasta_chromosome(cls, record: Any) -> int:
        """The record's replicon accession, through the assembly's replicon table."""
        return cls.gene_class().seqid_to_chromosome(record.id)

    def _prepare_go_obo(self) -> str:
        """``go-basic.obo`` of the pinned GO release; never a download."""
        return resolve(GO_RELEASE_20260805, GO_BASIC_OBO)

    def _read_sequences(self) -> None:
        """The flat file (loci and CDS), the replicon FASTA and the protein FASTA.

        Refuses a flat file whose replicons are not the assembly's table or whose locus
        tags leave the assembly's pattern, which is what keeps a wrong deposit from
        being read as this strain.
        """
        member = self.ASSEMBLY.genbank_member
        self._genbank_path = resolve(self.ASSEMBLY_SET, member)
        self.genbank, self.fasta_cds = read_genbank(self._genbank_path, member)
        accessions = sorted(r.accession for r in self.genbank.replicons)
        expected = sorted(self.ASSEMBLY.replicons)
        if accessions != expected:
            raise GenomeAnnotationMismatchError(
                f"{member} holds replicons {accessions}, not the assembly's {expected}"
            )
        pattern = re.compile(self.ASSEMBLY.locus_tag_pattern)
        outside = [t for t in self.genbank.loci if not pattern.fullmatch(t)]
        if outside:
            raise GenomeAnnotationMismatchError(
                f"{member}: {len(outside)} locus tags do not match "
                f"{self.ASSEMBLY.locus_tag_pattern}: {outside[:10]}"
            )
        self.fasta_dna = read_fasta(self._dna_fasta_path)
        self.fasta_protein = read_protein_fasta(self._protein_fasta_path, self.genbank)

    @property
    def go_annotations(self) -> dict[str, SortedSet[str]]:
        """Empty: this assembly's loci are reached by no GO release (:attr:`GO_ABSENCE`)."""
        return {}

    def __getitem__(self, item: str) -> GeneT | None:
        """The gene (or pseudogene) with this locus tag, or None when it is absent.

        The gene carries its :class:`GenBankLocus`, which is where its names, product
        and xrefs come from; a joined pseudogene is refused by name, since one
        start/end interval cannot represent it.
        """
        locus = self.genbank.loci.get(item)
        if locus is None or not (locus.pseudo or item in self.gene_set):
            return None
        if locus.segments > 1:
            raise ValueError(
                f"{item} is a joined {'pseudogene' if locus.pseudo else 'locus'} "
                f"({locus.segments} segments in {self.ASSEMBLY.genbank_member}); a "
                "gene with one start/end interval cannot represent it"
            )
        return self.gene_class()(
            id=item,
            db=self.db,
            fasta_dna=self.fasta_dna,
            fasta_protein=self.fasta_protein,
            fasta_cds=self.fasta_cds,
            chr_to_nc=self.chr_to_nc,
            chromosome_lengths=self.chr_to_len,
            locus=locus,
        )


@define(repr=False)
class CenPk1137DGene(NcbiYeastGene):
    """A CEN.PK113-7D gene, keyed by its own ``SCEN_*`` locus tag."""

    REPLICONS: ClassVar[Any] = MappingProxyType(dict(CENPK113_7D_ASSEMBLY.replicons))


@define(eq=False)
class CenPk1137DGenome(NcbiYeastGenome[CenPk1137DGene]):
    """The CEN.PK113-7D genome (GCA_002571405.2), read from its deposited NCBI set."""

    ASSEMBLY: ClassVar[NcbiYeastAssembly] = CENPK113_7D_ASSEMBLY
    ASSEMBLY_SET: ClassVar[str] = SCEREVISIAE_CENPK113_7D
    GENOME_VERSION: ClassVar[str] = "ASM257140v2"
    ANNOTATION_NAME: ClassVar[str] = "GenBank"
    ANNOTATION_RELEASE: ClassVar[str] = "GCA_002571405.2"

    genome_root: str = field(
        init=True, repr=False, default=CENPK113_7D_ASSEMBLY.default_genome_root
    )
    overwrite: bool = field(init=True, repr=True, default=False)

    @classmethod
    def gene_class(cls) -> type[CenPk1137DGene]:
        """CEN.PK113-7D genes are :class:`CenPk1137DGene`."""
        return CenPk1137DGene


# --------------------------------------------------------------------------- #
# One general class per deposited NCBI set: ``ncbi_yeast_classes`` binds
# ``NcbiYeastGenome`` to an ``NcbiYeastAssembly``, so a newly deposited GenBank assembly
# is a spec and one assignment, never a copied class body.
# --------------------------------------------------------------------------- #
def ncbi_yeast_classes(
    assembly: NcbiYeastAssembly, stem: str
) -> tuple[type[NcbiYeastGene], type[NcbiYeastGenome[NcbiYeastGene]]]:
    """The gene and genome class that read ``assembly``: ``<stem>Gene``, ``<stem>Genome``.

    The classes are what a hand-written subclass of :class:`NcbiYeastGenome` would be
    (:class:`CenPk1137DGenome` is one): the gene class carries the assembly's replicon
    table, the genome class its set, its accession as the annotation release, NCBI's
    assembly name as the genome version, and ``assembly.default_genome_root`` as the
    default cache root. Assign both results to module-level names equal to their class
    names, which is what lets pickle find them.
    """
    gene_cls = define(repr=False)(
        type(
            f"{stem}Gene",
            (NcbiYeastGene,),
            {
                "__module__": __name__,
                "__doc__": f"A {assembly.strain} gene, keyed by its own locus tag.",
                "REPLICONS": MappingProxyType(dict(assembly.replicons)),
            },
        )
    )

    def gene_class(cls: type[Any]) -> type[NcbiYeastGene]:
        """The gene class bound to this assembly's replicon table."""
        return cast("type[NcbiYeastGene]", gene_cls)

    genome_cls = define(eq=False)(
        type(
            f"{stem}Genome",
            (NcbiYeastGenome,),
            {
                "__module__": __name__,
                "__doc__": (
                    f"The {assembly.strain} genome ({assembly.accession}), read "
                    "GenBank first from its deposited NCBI set."
                ),
                "__annotations__": {"genome_root": str, "overwrite": bool},
                "ASSEMBLY": assembly,
                "ASSEMBLY_SET": assembly.assembly_set,
                "GENOME_VERSION": assembly.assembly_name,
                "ANNOTATION_NAME": "GenBank",
                "ANNOTATION_RELEASE": assembly.accession,
                "genome_root": field(
                    init=True, repr=False, default=assembly.default_genome_root
                ),
                "overwrite": field(init=True, repr=True, default=False),
                "gene_class": classmethod(gene_class),
            },
        )
    )
    return (
        cast("type[NcbiYeastGene]", gene_cls),
        cast("type[NcbiYeastGenome[NcbiYeastGene]]", genome_cls),
    )


# --------------------------------------------------------------------------- #
# The Duke 100-genomes strains (Strope et al. 2015) and YJM789, deposited 2026-12-08 by
# ``scripts/provision_yeast_genomes.py``. Every replicon table is the literal of the
# set's deposited assembly report and every locus-tag pattern was measured on its GFF;
# ``test_ncbi_deposits.py`` re-reads both from the tier.
# --------------------------------------------------------------------------- #
_DUKE_NOTES: Final = (
    "A Duke University 100-genomes strain (Strope et al. 2015), chromosome-level "
    "GenBank assembly. Locus tags are the strain's own H<nnn>_<strain><replicon "
    "letter><5 digits> namespace, never S288C systematic names, and the set carries "
    "no GO file."
)

YJM320_ASSEMBLY = NcbiYeastAssembly(
    organism="Saccharomyces cerevisiae",
    strain="YJM320",
    assembly_set=SCEREVISIAE_YJM320,
    genbank_assembly="GCA_000975885.2_Sc_YJM320_v1",
    locus_tag_pattern=r"H754_YJM320[A-R]\d{5}",
    replicons={
        "CP004417.2": 1,
        "CP004621.2": 2,
        "CP006338.2": 3,
        "CP004667.2": 4,
        "CP004761.2": 5,
        "CP004897.2": 6,
        "CP005201.2": 7,
        "CP006126.1": 8,
        "CP004989.2": 9,
        "CP005121.2": 10,
        "CP005298.2": 11,
        "CP006442.1": 12,
        "CP005399.2": 13,
        "CP005501.2": 14,
        "CP005595.2": 15,
        "CP006218.2": 16,
        "CP004507.1": PLASMID_2MICRON,
        "CP006481.1": MITOCHONDRION,
    },
    default_genome_root="data/ncbi/yjm320",
    notes=_DUKE_NOTES,
)

YJM326_ASSEMBLY = NcbiYeastAssembly(
    organism="Saccharomyces cerevisiae",
    strain="YJM326",
    assembly_set=SCEREVISIAE_YJM326,
    genbank_assembly="GCA_000975915.3_Sc_YJM326_v1",
    locus_tag_pattern=r"H755_YJM326[A-R]\d{5}",
    replicons={
        "CP004418.2": 1,
        "CP004622.2": 2,
        "CP006339.2": 3,
        "CP004668.2": 4,
        "CP004762.2": 5,
        "CP004898.2": 6,
        "CP005202.2": 7,
        "CP006127.2": 8,
        "CP004990.2": 9,
        "CP005122.2": 10,
        "CP005299.2": 11,
        "CP006443.1": 12,
        "CP005400.2": 13,
        "CP005502.2": 14,
        "CP005596.2": 15,
        "CP006219.2": 16,
        "CP004508.1": PLASMID_2MICRON,
        "CP006482.2": MITOCHONDRION,
    },
    default_genome_root="data/ncbi/yjm326",
    notes=_DUKE_NOTES,
)

YJM428_ASSEMBLY = NcbiYeastAssembly(
    organism="Saccharomyces cerevisiae",
    strain="YJM428",
    assembly_set=SCEREVISIAE_YJM428,
    genbank_assembly="GCA_000975945.2_Sc_YJM428_v1",
    locus_tag_pattern=r"H756_YJM428[A-R]\d{5}",
    replicons={
        "CP004419.2": 1,
        "CP004623.2": 2,
        "CP006340.2": 3,
        "CP004669.1": 4,
        "CP004763.2": 5,
        "CP004899.2": 6,
        "CP005203.2": 7,
        "CP006128.2": 8,
        "CP004991.2": 9,
        "CP005123.2": 10,
        "CP005300.2": 11,
        "CP006444.1": 12,
        "CP005401.2": 13,
        "CP005503.2": 14,
        "CP005597.2": 15,
        "CP006220.2": 16,
        "CP004509.1": PLASMID_2MICRON,
        "CP006483.1": MITOCHONDRION,
    },
    default_genome_root="data/ncbi/yjm428",
    notes=_DUKE_NOTES,
)

YJM470_ASSEMBLY = NcbiYeastAssembly(
    organism="Saccharomyces cerevisiae",
    strain="YJM470",
    assembly_set=SCEREVISIAE_YJM470,
    genbank_assembly="GCA_000976095.2_Sc_YJM470_v1",
    locus_tag_pattern=r"H761_YJM470[A-R]\d{5}",
    replicons={
        "CP004424.2": 1,
        "CP004628.2": 2,
        "CP006345.2": 3,
        "CP004674.2": 4,
        "CP004768.2": 5,
        "CP004904.2": 6,
        "CP005208.2": 7,
        "CP006133.1": 8,
        "CP004996.2": 9,
        "CP005128.2": 10,
        "CP005305.2": 11,
        "CP006449.1": 12,
        "CP005406.1": 13,
        "CP005508.2": 14,
        "CP005602.2": 15,
        "CP006225.2": 16,
        "CP006488.1": MITOCHONDRION,
    },
    default_genome_root="data/ncbi/yjm470",
    notes=_DUKE_NOTES,
)

YJM981_ASSEMBLY = NcbiYeastAssembly(
    organism="Saccharomyces cerevisiae",
    strain="YJM981",
    assembly_set=SCEREVISIAE_YJM981,
    genbank_assembly="GCA_000976515.2_Sc_YJM981_v1",
    locus_tag_pattern=r"H775_YJM981[A-R]\d{5}",
    replicons={
        "CP004438.2": 1,
        "CP004597.2": 2,
        "CP006359.2": 3,
        "CP004688.2": 4,
        "CP004782.2": 5,
        "CP004918.2": 6,
        "CP005222.2": 7,
        "CP006147.2": 8,
        "CP005010.2": 9,
        "CP005105.2": 10,
        "CP005319.2": 11,
        "CP006463.1": 12,
        "CP005420.2": 13,
        "CP005522.2": 14,
        "CP005616.2": 15,
        "CP006239.2": 16,
        "CP004524.1": PLASMID_2MICRON,
        "CP006502.1": MITOCHONDRION,
    },
    default_genome_root="data/ncbi/yjm981",
    notes=_DUKE_NOTES,
)

YJM1133_ASSEMBLY = NcbiYeastAssembly(
    organism="Saccharomyces cerevisiae",
    strain="YJM1133",
    assembly_set=SCEREVISIAE_YJM1133,
    genbank_assembly="GCA_000976695.3_Sc_YJM1133_v1",
    locus_tag_pattern=r"H781_YJM1133[A-R]\d{5}",
    replicons={
        "CP004446.2": 1,
        "CP004605.2": 2,
        "CP006275.2": 3,
        "CP004696.1": 4,
        "CP004790.2": 5,
        "CP004926.2": 6,
        "CP005230.2": 7,
        "CP006063.1": 8,
        "CP005018.2": 9,
        "CP005113.2": 10,
        "CP005327.2": 11,
        "CP006379.1": 12,
        "CP005428.2": 13,
        "CP005530.2": 14,
        "CP005624.2": 15,
        "CP006155.2": 16,
        "CP004532.1": PLASMID_2MICRON,
        "CP006510.1": MITOCHONDRION,
    },
    default_genome_root="data/ncbi/yjm1133",
    notes=_DUKE_NOTES,
)

#: The WGS project of the YJM789 assembly and its scaffold count, read off the
#: deposited assembly report (258 rows, AAFW02000001.1 to AAFW02000258.1).
YJM789_WGS_PREFIX: Final = "AAFW02"
YJM789_SCAFFOLDS: Final = 258

YJM789_ASSEMBLY = NcbiYeastAssembly(
    organism="Saccharomyces cerevisiae",
    strain="YJM789",
    assembly_set=SCEREVISIAE_YJM789,
    genbank_assembly="GCA_000181435.1_ASM18143v1",
    # MEASURED on the deposited GFF: 5,903 loci, every tag SCY_<4 digits>.
    locus_tag_pattern=r"SCY_\d{4}",
    replicons=scaffold_keys(YJM789_WGS_PREFIX, YJM789_SCAFFOLDS),
    default_genome_root="data/ncbi/yjm789",
    notes=(
        "Scaffold level (Stanford University, 2007, WGS project AAFW02): 258 "
        "unlocalized scaffolds, each assigned to a chromosome by the assembly report "
        "and none placed on it. A sequence key is therefore a scaffold key "
        "(SCAFFOLD_KEY_OFFSET plus the WGS ordinal), never a chromosome number; "
        "read_scaffold_report gives the chromosome a scaffold belongs to. Locus tags "
        "are SCY_*, never S288C systematic names, and the set carries no GO file."
    ),
)

#: RM11-1a, the Broad assembly GCA_000149365.1 (ASM14936v1), deposited 2026-12-10. The
#: replicon table is the literal of the deposited assembly report (17 unplaced scaffolds,
#: read by :func:`read_unplaced_report`), which ``test_ncbi_deposits.py`` re-reads.
RM11_1A_ASSEMBLY = NcbiYeastAssembly(
    organism="Saccharomyces cerevisiae",
    strain="RM11-1a",
    assembly_set=SCEREVISIAE_RM11_1A,
    genbank_assembly="GCA_000149365.1_ASM14936v1",
    # MEASURED on the deposited flat file: 5,960 loci, every tag SCRG_<5 digits>.
    locus_tag_pattern=r"SCRG_\d{5}",
    replicons={
        "CH408043.1": SCAFFOLD_KEY_OFFSET + 1,
        "CH408044.1": SCAFFOLD_KEY_OFFSET + 2,
        "CH408045.1": SCAFFOLD_KEY_OFFSET + 3,
        "CH408046.1": SCAFFOLD_KEY_OFFSET + 4,
        "CH408047.1": SCAFFOLD_KEY_OFFSET + 5,
        "CH408048.1": SCAFFOLD_KEY_OFFSET + 6,
        "CH408049.1": SCAFFOLD_KEY_OFFSET + 7,
        "CH408050.1": SCAFFOLD_KEY_OFFSET + 8,
        "CH408051.1": SCAFFOLD_KEY_OFFSET + 9,
        "DS981519.1": SCAFFOLD_KEY_OFFSET + 10,
        "CH408052.1": SCAFFOLD_KEY_OFFSET + 11,
        "CH408053.1": SCAFFOLD_KEY_OFFSET + 12,
        "CH408054.1": SCAFFOLD_KEY_OFFSET + 13,
        "CH408055.1": SCAFFOLD_KEY_OFFSET + 14,
        "CH408056.1": SCAFFOLD_KEY_OFFSET + 15,
        "CH408057.1": SCAFFOLD_KEY_OFFSET + 16,
        "CH408058.1": SCAFFOLD_KEY_OFFSET + 17,
    },
    default_genome_root="data/ncbi/rm11-1a",
    notes=(
        "Scaffold level (Broad Institute, 2008, BioProject PRJNA13674): 17 unplaced "
        "scaffolds, none assigned to a chromosome by the assembly report, so a "
        "sequence key is a scaffold key (SCAFFOLD_KEY_OFFSET plus the report's "
        "scaffold_<n> ordinal), never a chromosome number. The Broad annotation "
        "(released by NCBI 2016-07-26) keys loci SCRG_*, never S288C systematic "
        "names, and the set carries no GO file. RM11-1a is also the Peter 2018 "
        "isolate AAA; this set is the strain's own de novo assembly."
    ),
)

YJM320Gene, YJM320Genome = ncbi_yeast_classes(YJM320_ASSEMBLY, "YJM320")
YJM326Gene, YJM326Genome = ncbi_yeast_classes(YJM326_ASSEMBLY, "YJM326")
YJM428Gene, YJM428Genome = ncbi_yeast_classes(YJM428_ASSEMBLY, "YJM428")
YJM470Gene, YJM470Genome = ncbi_yeast_classes(YJM470_ASSEMBLY, "YJM470")
YJM981Gene, YJM981Genome = ncbi_yeast_classes(YJM981_ASSEMBLY, "YJM981")
YJM1133Gene, YJM1133Genome = ncbi_yeast_classes(YJM1133_ASSEMBLY, "YJM1133")
YJM789Gene, YJM789Genome = ncbi_yeast_classes(YJM789_ASSEMBLY, "YJM789")
RM11_1aGene, RM11_1aGenome = ncbi_yeast_classes(RM11_1A_ASSEMBLY, "RM11_1a")

#: Every deposited NCBI yeast set this module reads, by assembly-set id.
NCBI_YEAST_GENOMES: Final = MappingProxyType(
    {
        cls.ASSEMBLY_SET: cls
        for cls in (
            CenPk1137DGenome,
            YJM320Genome,
            YJM326Genome,
            YJM428Genome,
            YJM470Genome,
            YJM981Genome,
            YJM1133Genome,
            YJM789Genome,
            RM11_1aGenome,
        )
    }
)
