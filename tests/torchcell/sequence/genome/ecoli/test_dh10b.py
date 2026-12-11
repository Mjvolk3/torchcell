# tests/torchcell/sequence/genome/ecoli/test_dh10b.py
# [[tests.torchcell.sequence.genome.ecoli.test_dh10b]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/sequence/genome/ecoli/test_dh10b.py
"""E. coli K-12 DH10B (GCA_000019425.1).

The hermetic tests pin what the class reads: the set, the members, the one replicon, the
``ECDH10B_`` tag namespace and the GO route. The tier tests (``@pytest.mark.data``,
skipped when the DH10B set is absent from ``$DATA_ROOT/torchcell-genomes``) build the
genome from the deposited set into a temporary cache root and pin the counts measured on
2026-12-10.
"""

from __future__ import annotations

import os
import os.path as osp
import re
from collections.abc import Iterator

import pytest

from torchcell.sequence.genome.base import GeneNameStatus
from torchcell.sequence.genome.ecoli.dh10b import (
    DH10B_ASSEMBLY,
    DH10B_LOCUS_TAG_PATTERN,
    EcoliK12DH10BGene,
    EcoliK12DH10BGenome,
)
from torchcell.sequence.genome.registry import ECOLI_K12_DH10B, GO_RELEASE_20260805

# --------------------------------------------------------------------------------------
# Hermetic


@pytest.mark.parametrize("tag", ["ECDH10B_0001", "ECDH10B_4357"])
def test_the_tag_pattern_admits_the_genbank_tags(tag: str) -> None:
    """The one form measured on the deposited GFF."""
    assert re.fullmatch(DH10B_LOCUS_TAG_PATTERN, tag)


@pytest.mark.parametrize(
    "tag", ["ECDH10B_RS00005", "ECDH10B_p1", "b0001", "BW25113_0001", "ECD_00001"]
)
def test_the_tag_pattern_refuses_refseq_tags_and_other_strains(tag: str) -> None:
    """A RefSeq retag, a plasmid-style tag, another strain's tag are not DH10B tags."""
    assert not re.fullmatch(DH10B_LOCUS_TAG_PATTERN, tag)


def test_the_class_declares_its_set_members_replicon_and_go_route() -> None:
    """GenBank first from the Durfee 2008 set; GO from the RefSeq GFF's inline terms."""
    assert EcoliK12DH10BGenome.ASSEMBLY_SET == ECOLI_K12_DH10B
    assert ECOLI_K12_DH10B == "ecoli_K12_DH10B_ASM1942v1"
    assert EcoliK12DH10BGenome.GENOME_VERSION == "ASM1942v1"
    assert EcoliK12DH10BGenome.ANNOTATION_RELEASE == "GCA_000019425.1_ASM1942v1"
    assert DH10B_ASSEMBLY.strain == "K-12 DH10B"
    assert EcoliK12DH10BGenome.release_files().model_dump() == {
        "dna_fasta": "GCA_000019425.1_ASM1942v1_genomic.fna.gz",
        "gff": "GCA_000019425.1_ASM1942v1_genomic.gff.gz",
        "protein_fasta": "GCA_000019425.1_ASM1942v1_protein.faa.gz",
        "cds_fasta": None,
    }
    assert DH10B_ASSEMBLY.go_source.model_dump() == {
        "route": "refseq_gff_ontology_term",
        "assembly_set": ECOLI_K12_DH10B,
        "member": "GCF_000019425.1_ASM1942v1_genomic.gff.gz",
        "identifier_pattern": None,
    }
    assert dict(EcoliK12DH10BGene.REPLICONS) == {"CP000948.1": 1}
    with pytest.raises(ValueError):
        EcoliK12DH10BGene.seqid_to_chromosome("U00096.3")
    defaults = {
        a.name: a.default for a in EcoliK12DH10BGenome.__attrs_attrs__ if a.init
    }
    assert defaults == {"genome_root": "data/ecoli/dh10b/genome", "overwrite": False}


# --------------------------------------------------------------------------------------
# The deposited tier (data-gated)

DATA_ROOT = os.environ.get("DATA_ROOT", "")
TIER_PRESENT = all(
    osp.isfile(osp.join(DATA_ROOT, "torchcell-genomes", s, "manifest.json"))
    for s in (ECOLI_K12_DH10B, GO_RELEASE_20260805)
)


@pytest.fixture(scope="module")
def tier_dh10b(
    tmp_path_factory: pytest.TempPathFactory,
) -> Iterator[EcoliK12DH10BGenome]:
    """DH10B from the tier into a temporary cache root."""
    yield EcoliK12DH10BGenome(
        genome_root=str(tmp_path_factory.mktemp("dh10b")), overwrite=True
    )


class TestTierDH10B:
    """GCA_000019425.1 as deposited."""

    pytestmark = [
        pytest.mark.data,
        pytest.mark.skipif(
            not TIER_PRESENT,
            reason="requires the DH10B assembly set under $DATA_ROOT/torchcell-genomes",
        ),
    ]

    def test_gene_features_from_the_genbank_route(
        self, tier_dh10b: EcoliK12DH10BGenome
    ) -> None:
        """MEASURED 2026-12-10: 4,357 loci, 4,283 genes and 74 pseudogenes, none joined,
        on the one 4,686,137 bp replicon; 4,126 CDS with their proteins.
        """
        loci = tier_dh10b.genbank.loci
        assert len(loci) == 4357
        assert len(tier_dh10b.gene_set) == 4283
        assert len(tier_dh10b.genbank.pseudogene_tags) == 74
        assert sum(locus.segments > 1 for locus in loci.values()) == 0
        assert tier_dh10b.chr_to_len == {1: 4_686_137}
        assert (len(tier_dh10b.fasta_cds), len(tier_dh10b.fasta_protein)) == (
            4126,
            4126,
        )
        pattern = re.compile(DH10B_LOCUS_TAG_PATTERN)
        assert all(pattern.fullmatch(tag) for tag in loci)

    def test_go_coverage_of_the_refseq_inline_route(
        self, tier_dh10b: EcoliK12DH10BGenome
    ) -> None:
        """2,330 ``Ontology_term`` rows, 101 on RefSeq-only genes; 2,212 identifiers,
        two of them (``ECDH10B_p1``, ``ECDH10B_p2``) old_locus_tags the GenBank
        annotation does not carry; 2,176 genes and 34 pseudogenes reached, 1,596 terms.
        """
        source = tier_dh10b.go_source
        assert source.route == "refseq_gff_ontology_term"
        assert (source.rows, source.rows_without_identifier) == (2330, 101)
        assert source.identifiers == 2212
        assert source.identifiers_not_in_annotation == ("ECDH10B_p1", "ECDH10B_p2")
        assert (source.genes_annotated, source.pseudogenes_annotated) == (2176, 34)
        assert source.terms == 1596

    def test_a_gene_and_its_symbol_resolve_in_this_strains_namespace(
        self, tier_dh10b: EcoliK12DH10BGenome
    ) -> None:
        """``ECDH10B_0001`` is thrL at 190-255; ``thrA`` resolves to ``ECDH10B_0002`` and
        an MG1655 b-number does not resolve to anything.
        """
        gene = tier_dh10b["ECDH10B_0001"]
        assert gene is not None
        assert (gene.chromosome, gene.start, gene.end, gene.symbol) == (
            1,
            190,
            255,
            "thrL",
        )
        resolved = tier_dh10b.resolve_gene_name("thrA")
        assert (resolved.status, resolved.systematic_name) == (
            GeneNameStatus.RENAMED,
            "ECDH10B_0002",
        )
        assert tier_dh10b["b0002"] is None
