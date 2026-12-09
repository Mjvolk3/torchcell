# tests/torchcell/sequence/genome/ecoli/test_bl21de3.py
# [[tests.torchcell.sequence.genome.ecoli.test_bl21de3]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/sequence/genome/ecoli/test_bl21de3.py
"""E. coli B BL21(DE3) (GCA_000022665.2).

The hermetic tests pin what the class reads: the set, the members, the one replicon, the
``ECD_`` tag namespace and the GO route. The tier tests (``@pytest.mark.data``, skipped
when the BL21(DE3) set is absent from ``$DATA_ROOT/torchcell-genomes``) build the genome
from the deposited set into a temporary cache root and pin the counts measured on
2026-12-08.
"""

from __future__ import annotations

import os
import os.path as osp
import re
from collections.abc import Iterator

import pytest

from torchcell.sequence.genome.base import GeneNameStatus
from torchcell.sequence.genome.ecoli.bl21de3 import (
    BL21_DE3_ASSEMBLY,
    BL21_DE3_LOCUS_TAG_PATTERN,
    EcoliBBL21DE3Gene,
    EcoliBBL21DE3Genome,
)
from torchcell.sequence.genome.ecoli.rel606 import REL606_LOCUS_TAG_PATTERN
from torchcell.sequence.genome.registry import ECOLI_B_BL21_DE3, GO_RELEASE_20260805

# --------------------------------------------------------------------------------------
# Hermetic


@pytest.mark.parametrize(
    "tag", ["ECD_00001", "ECD_04279", "ECD_t00001", "ECD_r00001", "ECD_n00001"]
)
def test_the_tag_pattern_admits_numbered_trna_rrna_and_ncrna_loci(tag: str) -> None:
    """The four forms measured on the deposited GFF."""
    assert re.fullmatch(BL21_DE3_LOCUS_TAG_PATTERN, tag)


@pytest.mark.parametrize(
    "tag", ["ECD_RS00005", "ECB_00001", "b0001", "BW25113_0001", "ECD_0001", "thrA"]
)
def test_the_tag_pattern_refuses_refseq_tags_and_other_strains(tag: str) -> None:
    """A RefSeq retag, a REL606 tag, a K-12 tag and a symbol are not ``ECD_`` tags."""
    assert not re.fullmatch(BL21_DE3_LOCUS_TAG_PATTERN, tag)
    assert not re.fullmatch(REL606_LOCUS_TAG_PATTERN, "ECD_00001")


def test_the_class_declares_its_set_members_replicon_and_go_route() -> None:
    """GenBank first from the Jeong 2009 set; GO from the RefSeq GFF's inline terms."""
    assert EcoliBBL21DE3Genome.ASSEMBLY_SET == ECOLI_B_BL21_DE3
    assert ECOLI_B_BL21_DE3 == "ecoli_B_BL21-DE3_ASM2266v1"
    assert EcoliBBL21DE3Genome.GENOME_VERSION == "ASM2266v1"
    assert EcoliBBL21DE3Genome.ANNOTATION_RELEASE == "GCA_000022665.2_ASM2266v1"
    assembly = BL21_DE3_ASSEMBLY
    assert assembly.strain == "B BL21(DE3)"
    assert assembly.genbank_member == "GCA_000022665.2_ASM2266v1_genomic.gbff.gz"
    assert EcoliBBL21DE3Genome.release_files().model_dump() == {
        "dna_fasta": "GCA_000022665.2_ASM2266v1_genomic.fna.gz",
        "gff": "GCA_000022665.2_ASM2266v1_genomic.gff.gz",
        "protein_fasta": "GCA_000022665.2_ASM2266v1_protein.faa.gz",
        "cds_fasta": None,
    }
    assert assembly.go_source.model_dump() == {
        "route": "refseq_gff_ontology_term",
        "assembly_set": ECOLI_B_BL21_DE3,
        "member": "GCF_000022665.1_ASM2266v1_genomic.gff.gz",
        "identifier_pattern": None,
    }
    assert dict(EcoliBBL21DE3Gene.REPLICONS) == {"CP001509.3": 1}
    with pytest.raises(ValueError):
        EcoliBBL21DE3Gene.seqid_to_chromosome("CP000819.1")
    defaults = {
        a.name: a.default for a in EcoliBBL21DE3Genome.__attrs_attrs__ if a.init
    }
    assert defaults == {"genome_root": "data/ecoli/bl21de3/genome", "overwrite": False}


# --------------------------------------------------------------------------------------
# The deposited tier (data-gated)

DATA_ROOT = os.environ.get("DATA_ROOT", "")
TIER_PRESENT = all(
    osp.isfile(osp.join(DATA_ROOT, "torchcell-genomes", s, "manifest.json"))
    for s in (ECOLI_B_BL21_DE3, GO_RELEASE_20260805)
)


@pytest.fixture(scope="module")
def tier_bl21de3(
    tmp_path_factory: pytest.TempPathFactory,
) -> Iterator[EcoliBBL21DE3Genome]:
    """BL21(DE3) from the tier into a temporary cache root."""
    yield EcoliBBL21DE3Genome(
        genome_root=str(tmp_path_factory.mktemp("bl21de3")), overwrite=True
    )


class TestTierBL21DE3:
    """GCA_000022665.2 as deposited."""

    pytestmark = [
        pytest.mark.data,
        pytest.mark.skipif(
            not TIER_PRESENT,
            reason="requires the BL21(DE3) assembly set under "
            "$DATA_ROOT/torchcell-genomes",
        ),
    ]

    def test_gene_features_from_the_genbank_route(
        self, tier_bl21de3: EcoliBBL21DE3Genome
    ) -> None:
        """MEASURED 2026-12-08: 4,439 loci (4,266 numbered, 85 tRNA, 22 rRNA, 66 other
        ncRNA): 4,369 genes and 70 pseudogenes, none joined, on the one 4,558,953 bp
        replicon; 4,196 CDS with their proteins.
        """
        loci = tier_bl21de3.genbank.loci
        assert len(loci) == 4439
        assert len(tier_bl21de3.gene_set) == 4369
        assert len(tier_bl21de3.genbank.pseudogene_tags) == 70
        assert [sum(t[4] == k for t in loci) for k in "trn"] == [85, 22, 66]
        assert sum(locus.segments > 1 for locus in loci.values()) == 0
        assert tier_bl21de3.chr_to_len == {1: 4_558_953}
        assert (len(tier_bl21de3.fasta_cds), len(tier_bl21de3.fasta_protein)) == (
            4196,
            4196,
        )
        pattern = re.compile(BL21_DE3_LOCUS_TAG_PATTERN)
        assert all(pattern.fullmatch(tag) for tag in loci)

    def test_the_de3_prophage_carries_the_t7_rna_polymerase(
        self, tier_bl21de3: EcoliBBL21DE3Genome
    ) -> None:
        """What makes this the DE3 lysogen and not plain B: one T7 RNA polymerase CDS."""
        t7 = [
            locus
            for locus in tier_bl21de3.genbank.loci.values()
            if locus.product == "T7 DNA-directed RNA polymerase"
        ]
        assert len(t7) == 1
        gene = tier_bl21de3[t7[0].locus_tag]
        assert gene is not None and gene.protein is not None

    def test_go_coverage_of_the_refseq_inline_route(
        self, tier_bl21de3: EcoliBBL21DE3Genome
    ) -> None:
        """2,302 ``Ontology_term`` rows, 41 on RefSeq-only genes; 2,226 GenBank loci
        reached, 2,204 of them genes, with 1,635 terms.
        """
        source = tier_bl21de3.go_source
        assert source.route == "refseq_gff_ontology_term"
        assert (source.rows, source.rows_without_identifier) == (2302, 41)
        assert (source.identifiers, source.identifiers_not_in_annotation) == (2226, ())
        assert (source.genes_annotated, source.pseudogenes_annotated) == (2204, 22)
        assert source.terms == 1635

    def test_a_gene_and_its_symbol_resolve_in_this_strains_namespace(
        self, tier_bl21de3: EcoliBBL21DE3Genome
    ) -> None:
        """``ECD_00001`` is thrL at 190-255; ``thrA`` resolves to ``ECD_00002`` and a
        K-12 b-number does not resolve to anything.
        """
        gene = tier_bl21de3["ECD_00001"]
        assert gene is not None
        assert (gene.chromosome, gene.start, gene.end, gene.symbol) == (
            1,
            190,
            255,
            "thrL",
        )
        resolved = tier_bl21de3.resolve_gene_name("thrA")
        assert (resolved.status, resolved.systematic_name) == (
            GeneNameStatus.RENAMED,
            "ECD_00002",
        )
        assert tier_bl21de3["b0002"] is None
