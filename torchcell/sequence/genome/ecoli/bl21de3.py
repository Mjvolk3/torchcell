# torchcell/sequence/genome/ecoli/bl21de3
# [[torchcell.sequence.genome.ecoli.bl21de3]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/sequence/genome/ecoli/bl21de3
# Test file: tests/torchcell/sequence/genome/ecoli/test_bl21de3.py

r"""E. coli B BL21(DE3), read GenBank first from the genomes tier.

BL21(DE3) is the protein-expression host and an E. coli **B** strain carrying the DE3
prophage (the GenBank flat file annotates a T7 RNA polymerase CDS), so it is a host of
its own beside REL606 (:mod:`torchcell.sequence.genome.ecoli.rel606`) and the K-12
strains: an ``ECD_`` locus tag is not an ``ECB_`` tag, a b-number or a ``BW25113_``
number.

GCA_000022665.2 (ASM2266v1, the KRIBB assembly of Jeong et al. 2009), one circular
replicon CP001509.3 (RefSeq NC_012971.2, 4,558,953 bp). Locus tags are ``ECD_\d{5}`` for
the numbered loci, ``ECD_t\d{5}`` for tRNAs, ``ECD_r\d{5}`` for rRNAs and ``ECD_n\d{5}``
for the other non-coding RNAs (:data:`BL21_DE3_LOCUS_TAG_PATTERN`). RefSeq retags to
``ECD_RS...`` and keeps the GenBank tag as ``old_locus_tag``.

A BL21-family name a paper writes (``BL21``, ``BL21 Star (DE3)``, ``BL21(DE3)pLysS``) is
this reference plus the edits the loader states (``torchcell.candidates.gates``); this
class reads the reference and knows nothing of the derivatives.

GO: as for REL606, the GO Consortium release has no E. coli B GAF, so the GO source is
the RefSeq GFF's inline ``Ontology_term`` rows mapped to the GenBank tags through
``old_locus_tag``. NCBI's ``_gene_ontology.gaf.gz`` is a member of the set but is keyed
on ``WP_`` proteins and names no locus tag.
"""

from types import MappingProxyType
from typing import ClassVar

from attrs import define, field

from torchcell.sequence.genome.bacterial import (
    BacterialAssembly,
    BacterialGene,
    BacterialGenome,
    GoSourceSpec,
)
from torchcell.sequence.genome.registry import ECOLI_B_BL21_DE3

#: BL21(DE3) GenBank locus tags (CP001509.3): numbered, tRNA (``t``), rRNA (``r``) and
#: other non-coding RNA (``n``) loci. MEASURED on the deposited GFF: 4,266 numbered, 85
#: ``t``, 22 ``r`` and 66 ``n`` tags.
BL21_DE3_LOCUS_TAG_PATTERN = r"ECD_[nrt]?\d{5}"

BL21_DE3_ASSEMBLY = BacterialAssembly(
    organism="Escherichia coli",
    strain="B BL21(DE3)",
    assembly_set=ECOLI_B_BL21_DE3,
    genbank_assembly="GCA_000022665.2_ASM2266v1",
    refseq_assembly="GCF_000022665.1_ASM2266v1",
    replicon="CP001509.3",
    locus_tag_pattern=BL21_DE3_LOCUS_TAG_PATTERN,
    go_source=GoSourceSpec(
        route="refseq_gff_ontology_term",
        assembly_set=ECOLI_B_BL21_DE3,
        member="GCF_000022665.1_ASM2266v1_genomic.gff.gz",
        identifier_pattern=None,
    ),
    default_genome_root="data/ecoli/bl21de3/genome",
)


@define(repr=False)
class EcoliBBL21DE3Gene(BacterialGene):
    """A BL21(DE3) gene: the one chromosome is chromosome 1."""

    REPLICONS: ClassVar[MappingProxyType[str, int]] = MappingProxyType(
        {BL21_DE3_ASSEMBLY.replicon: 1}
    )


@define(eq=False)
class EcoliBBL21DE3Genome(BacterialGenome[EcoliBBL21DE3Gene]):
    """E. coli B BL21(DE3) (GCA_000022665.2): ``ECD_`` tags, GO from the RefSeq GFF.

    The ``data.db`` cache, GenBank ingest, GO route and name resolution (locus tag,
    ``old_locus_tag``, RefSeq locus tag, gene symbol, ``gene_synonym``, retired) are
    :class:`~torchcell.sequence.genome.bacterial.BacterialGenome`'s.
    """

    ASSEMBLY: ClassVar[BacterialAssembly] = BL21_DE3_ASSEMBLY
    ASSEMBLY_SET: ClassVar[str] = ECOLI_B_BL21_DE3
    GENOME_VERSION: ClassVar[str] = "ASM2266v1"
    ANNOTATION_NAME: ClassVar[str] = "GenBank GCA_000022665.2"
    ANNOTATION_RELEASE: ClassVar[str] = "GCA_000022665.2_ASM2266v1"

    genome_root: str = field(
        init=True, repr=False, default=BL21_DE3_ASSEMBLY.default_genome_root
    )
    overwrite: bool = field(init=True, repr=True, default=False)

    @classmethod
    def gene_class(cls) -> type[EcoliBBL21DE3Gene]:
        """BL21(DE3) genes are :class:`EcoliBBL21DE3Gene`."""
        return EcoliBBL21DE3Gene

    @property
    def strain(self) -> str:
        """The strain this genome reads, ``"B BL21(DE3)"``."""
        return self.ASSEMBLY.strain
