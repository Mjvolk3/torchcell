# torchcell/sequence/genome/ecoli/dh10b
# [[torchcell.sequence.genome.ecoli.dh10b]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/sequence/genome/ecoli/dh10b
# Test file: tests/torchcell/sequence/genome/ecoli/test_dh10b.py

r"""E. coli K-12 DH10B, read GenBank first from the genomes tier.

DH10B is the cloning host of Grant et al. 1990, sequenced by Durfee et al. 2008 (J.
Bacteriol. 190:2597-2606, PMID 18245285). It is a K-12 strain (the GenBank source
feature reads ``/strain="K-12"`` ``/sub_strain="DH10B"``) and a host of its own beside
MG1655, BW25113 and W3110: an ``ECDH10B_`` locus tag is not a b-number, a ``BW25113_``
number or a ``Y75_RS`` tag.

GCA_000019425.1 (ASM1942v1, University of Wisconsin-Madison), one circular replicon
CP000948.1 (RefSeq NC_010473.1, 4,686,137 bp). Every GenBank locus tag is
``ECDH10B_\d{4}`` (:data:`DH10B_LOCUS_TAG_PATTERN`). RefSeq retags to ``ECDH10B_RS...``
and keeps the GenBank tag as ``old_locus_tag``.

A name a paper writes for this strain (``DH10β``, ``DH10-beta``) is matched by the
``DH10B`` host token in ``torchcell.candidates.gates``; this class reads the reference
and knows nothing of derivatives.

GO: the GO Consortium's ``ECOLI-uniprot.gaf.gz`` is keyed to MG1655 b-numbers, and
mapping it here would attribute MG1655's annotation to another strain's loci, so the GO
source is the RefSeq GFF's inline ``Ontology_term`` rows mapped to the GenBank tags
through ``old_locus_tag`` (the BL21(DE3) and REL606 route). NCBI's
``_gene_ontology.gaf.gz`` is a member of the set but is keyed on ``WP_`` proteins.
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
from torchcell.sequence.genome.registry import ECOLI_K12_DH10B

#: DH10B GenBank locus tags (CP000948.1). MEASURED on the deposited GFF: 4,357 distinct
#: tags, every one ``ECDH10B_`` and four digits, RNA loci included.
DH10B_LOCUS_TAG_PATTERN = r"ECDH10B_\d{4}"

DH10B_ASSEMBLY = BacterialAssembly(
    organism="Escherichia coli",
    strain="K-12 DH10B",
    assembly_set=ECOLI_K12_DH10B,
    genbank_assembly="GCA_000019425.1_ASM1942v1",
    refseq_assembly="GCF_000019425.1_ASM1942v1",
    replicon="CP000948.1",
    locus_tag_pattern=DH10B_LOCUS_TAG_PATTERN,
    go_source=GoSourceSpec(
        route="refseq_gff_ontology_term",
        assembly_set=ECOLI_K12_DH10B,
        member="GCF_000019425.1_ASM1942v1_genomic.gff.gz",
        identifier_pattern=None,
    ),
    default_genome_root="data/ecoli/dh10b/genome",
)


@define(repr=False)
class EcoliK12DH10BGene(BacterialGene):
    """A DH10B gene: the one chromosome is chromosome 1."""

    REPLICONS: ClassVar[MappingProxyType[str, int]] = MappingProxyType(
        {DH10B_ASSEMBLY.replicon: 1}
    )


@define(eq=False)
class EcoliK12DH10BGenome(BacterialGenome[EcoliK12DH10BGene]):
    """E. coli K-12 DH10B (GCA_000019425.1): ``ECDH10B_`` tags, GO from the RefSeq GFF.

    The ``data.db`` cache, GenBank ingest, GO route and name resolution (locus tag,
    ``old_locus_tag``, RefSeq locus tag, gene symbol, ``gene_synonym``, retired) are
    :class:`~torchcell.sequence.genome.bacterial.BacterialGenome`'s.
    """

    ASSEMBLY: ClassVar[BacterialAssembly] = DH10B_ASSEMBLY
    ASSEMBLY_SET: ClassVar[str] = ECOLI_K12_DH10B
    GENOME_VERSION: ClassVar[str] = "ASM1942v1"
    ANNOTATION_NAME: ClassVar[str] = "GenBank GCA_000019425.1"
    ANNOTATION_RELEASE: ClassVar[str] = "GCA_000019425.1_ASM1942v1"

    genome_root: str = field(
        init=True, repr=False, default=DH10B_ASSEMBLY.default_genome_root
    )
    overwrite: bool = field(init=True, repr=True, default=False)

    @classmethod
    def gene_class(cls) -> type[EcoliK12DH10BGene]:
        """DH10B genes are :class:`EcoliK12DH10BGene`."""
        return EcoliK12DH10BGene

    @property
    def strain(self) -> str:
        """The strain this genome reads, ``"K-12 DH10B"``."""
        return self.ASSEMBLY.strain
