# tests/torchcell/sequence/genome/scerevisiae/test_gff3_fasta.py
# [[tests.torchcell.sequence.genome.scerevisiae.test_gff3_fasta]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/sequence/genome/scerevisiae/test_gff3_fasta.py
"""The GFF3 + FASTA yeast genome reader: Y55 and the Yue 2017 assemblies.

The hermetic tests build a two-sequence fixture set in a temporary genomes tier (a
manifest with real sha256 values, read through the unmodified ``resolve``) and cover
both product keyings, the refusals, and the specs of the deposited sets. The tier tests
(``@pytest.mark.data``, skipped when a set is absent from
``$DATA_ROOT/torchcell-genomes``) build every deposited genome into a temporary cache
root and pin the counts measured on 2026-12-08.
"""

from __future__ import annotations

import gzip
import hashlib
import os
import os.path as osp
import pickle
import re
from collections import Counter
from pathlib import Path

import pytest
from Bio.Seq import Seq
from Bio.SeqRecord import SeqRecord
from pydantic import ValidationError

from torchcell.literature.manifest import ArtifactRecord
from torchcell.sequence.genome.bacterial import GenomeAnnotationMismatchError
from torchcell.sequence.genome.registry import (
    GO_RELEASE_20260805,
    SCEREVISIAE_DBVPG6765_YUE2017,
    SCEREVISIAE_SK1_YUE2017,
    SCEREVISIAE_Y12_YUE2017,
    SCEREVISIAE_Y55,
    GenomeManifest,
    deposit_assembly_set,
    resolve,
)
from torchcell.sequence.genome.scerevisiae.gff3_fasta import (
    DBVPG6765_YUE2017_ASSEMBLY,
    GFF3_FASTA_GENOMES,
    MITOCHONDRION,
    SK1_YUE2017_ASSEMBLY,
    Y12_YUE2017_MITO_ASSEMBLY,
    Y55_ASSEMBLY,
    YUE2017_MITO_GENE_ID_PATTERN,
    YUE2017_NUCLEAR_SEQUENCES,
    Dbvpg6765Yue2017Genome,
    Dbvpg6765Yue2017MitoGenome,
    Gff3FastaAssembly,
    Gff3FastaGenome,
    Sk1Yue2017Genome,
    Sk1Yue2017MitoGenome,
    Y12Yue2017Genome,
    Y12Yue2017MitoGenome,
    Y55Genome,
    gff3_fasta_classes,
    rekey_pipe_headers,
)
from torchcell.sequence.genome.scerevisiae.ncbi import read_assembly_report

# --------------------------------------------------------------------------------------
# Hermetic: a fixture set in a temporary tier

FIXTURE_SET = "scerevisiae_FIXTURE_gff3_fasta"
#: chrA: a ``+`` gene with two CDS segments (ATGAAA + TTTTAA, intron CCCC) and a ``-``
#: gene (its coding strand is ATGGGGTAA).
CHR_A = "GG" + "ATGAAA" + "CCCC" + "TTTTAA" + "GG" + "TTACCCCAT" + "GG"
CHR_B = "ACGTACGTAC"
PIPE_GFF = "\n".join(
    [
        "##gff-version 3",
        "chrA\tfx\tgene\t3\t18\t.\t+\t.\tID=FX_01G00010;Name=YAL001C/YAL002W",
        "chrA\tfx\tmRNA\t3\t18\t.\t+\t.\tID=FX_01T00010.1;Parent=FX_01G00010",
        "chrA\tfx\tCDS\t3\t8\t.\t+\t.\tID=FX_01T00010.1.CDS.1;Parent=FX_01T00010.1",
        "chrA\tfx\tCDS\t13\t18\t.\t+\t.\tID=FX_01T00010.1.CDS.2;Parent=FX_01T00010.1",
        "chrA\tfx\tgene\t21\t29\t.\t-\t.\tID=FX_01G00020ps;Name=YAL003W_pseudogene",
        "chrA\tfx\ttRNA\t30\t31\t.\t+\t.\tID=tRNA-X:chrA:30-31:+;Name=tRNA-X",
        "chrB\tfx\tX_element\t1\t4\t.\t+\t.\tID=X_element:chrB:1-4:+",
        "",
    ]
)
NCBI_GFF = "\n".join(
    [
        "##gff-version 3",
        "chrA\tEMBL\tregion\t1\t31\t.\t+\t.\tID=chrA:1..31;Name=1",
        "chrA\tEMBL\tgene\t3\t18\t.\t+\t.\tID=gene-FX_LOCUS2;Name=FX_LOCUS2;"
        "gene_biotype=protein_coding;locus_tag=FX_LOCUS2",
        "chrA\tEMBL\tmRNA\t3\t18\t.\t+\t.\tID=rna-FX_LOCUS2;Parent=gene-FX_LOCUS2",
        "chrA\tEMBL\tCDS\t3\t8\t.\t+\t0\tID=cds-P1.1;Parent=rna-FX_LOCUS2;protein_id=P1.1",
        "chrA\tEMBL\tCDS\t13\t18\t.\t+\t0\tID=cds-P1.1;Parent=rna-FX_LOCUS2;protein_id=P1.1",
        # the source repeats the locus tag; NCBI's row id stays unique
        "chrA\tEMBL\tgene\t21\t29\t.\t-\t.\tID=gene-FX_LOCUS2-2;Name=FX_LOCUS2;"
        "gene_biotype=protein_coding;locus_tag=FX_LOCUS2",
        "chrA\tEMBL\tmRNA\t21\t29\t.\t-\t.\tID=rna-FX_LOCUS2-2;Parent=gene-FX_LOCUS2-2",
        "chrA\tEMBL\tCDS\t21\t29\t.\t-\t0\tID=cds-P2.1;Parent=rna-FX_LOCUS2-2;protein_id=P2.1",
        "chrB\tEMBL\tgene\t1\t4\t.\t+\t.\tID=gene-FX_LOCUS3;Name=FX_LOCUS3;"
        "gene_biotype=tRNA;locus_tag=FX_LOCUS3",
        "",
    ]
)
FILES = {
    "fx.genome.fa.gz": f">chrA\n{CHR_A}\n>chrB\n{CHR_B}\n",
    "fx.pipe.gff.gz": PIPE_GFF,
    "fx.pep.fa.gz": ">FX_01G00010|FX_01T00010.1|YAL001C/YAL002W\nMKF\n",
    "fx.cds.fa.gz": ">FX_01G00010|FX_01T00010.1|YAL001C/YAL002W\nATGAAATTTTAA\n",
    "fx.ncbi.gff.gz": NCBI_GFF,
    "fx.protein.faa.gz": ">P1.1 first [fixture]\nMKF\n>P2.1 second [fixture]\nMG\n",
}


def _deposit(data_root: Path, assembly_set: str, files: dict[str, bytes]) -> None:
    directory = data_root / "torchcell-genomes" / assembly_set
    directory.mkdir(parents=True)
    records = []
    for name, data in files.items():
        (directory / name).write_bytes(data)
        records.append(
            ArtifactRecord(
                path=name,
                role="sequence",
                bytes=len(data),
                sha256=hashlib.sha256(data).hexdigest(),
            )
        )
    deposit_assembly_set(
        GenomeManifest(
            assembly_set=assembly_set,
            organism="fixture",
            strain_or_population="fixture",
            source="fixture",
            release="1",
            files=records,
            provenance_complete=True,
            created_at="2026-12-08",
        ),
        data_root=str(data_root),
    )


@pytest.fixture
def fixture_tier(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A temporary genomes tier holding the fixture set and a stub GO release."""
    data_root = tmp_path / "data_root"
    _deposit(
        data_root,
        FIXTURE_SET,
        {name: gzip.compress(text.encode()) for name, text in FILES.items()},
    )
    _deposit(data_root, GO_RELEASE_20260805, {"go-basic.obo": b"format-version: 1.2\n"})
    monkeypatch.setenv("DATA_ROOT", str(data_root))
    return tmp_path


def _spec(keying: str, **overrides: object) -> Gff3FastaAssembly:
    pipe = keying == "pipe_header_gene_id"
    fields: dict[str, object] = {
        "organism": "Saccharomyces cerevisiae",
        "strain": "FIXTURE",
        "assembly_set": FIXTURE_SET,
        "genome_version": "fx1",
        "annotation_name": "fixture GFF3",
        "annotation_release": "fx1",
        "dna_fasta_member": "fx.genome.fa.gz",
        "gff_member": "fx.pipe.gff.gz" if pipe else "fx.ncbi.gff.gz",
        "protein_fasta_member": "fx.pep.fa.gz" if pipe else "fx.protein.faa.gz",
        "cds_fasta_member": "fx.cds.fa.gz" if pipe else None,
        "product_keying": keying,
        "feature_id_prefix": "" if pipe else "gene-",
        "locus_feature_types": frozenset({"gene", "tRNA"} if pipe else {"gene"}),
        "sequences": {"chrA": 1, "chrB": 2},
        "gene_id_pattern": r"FX_\d{2}G\d{5}(?:ps)?" if pipe else r"FX_LOCUS\d+(?:-2)?",
        "default_genome_root": "data/fixture",
        "notes": "fixture",
    }
    fields.update(overrides)
    return Gff3FastaAssembly.model_validate(fields)


def _build(
    spec: Gff3FastaAssembly, root: Path, stem: str = "Fixture"
) -> Gff3FastaGenome:  # type: ignore[type-arg]  # the fixture genome's gene class is built at run time
    root.mkdir()
    _, genome_cls = gff3_fasta_classes(spec, stem)
    return genome_cls(genome_root=str(root))


def test_a_pipe_keyed_release_reads_genes_products_and_released_names(
    fixture_tier: Path,
) -> None:
    """Gene rows are the gene set, products are re-keyed by gene id, the pseudogene has
    none, the matched S288C name stays a label, and a tRNA row is a locus, not a gene.
    """
    genome = _build(_spec("pipe_header_gene_id"), fixture_tier / "cache")
    assert sorted(genome.gene_set) == ["FX_01G00010", "FX_01G00020ps"]
    assert genome.chr_to_len == {1: len(CHR_A), 2: len(CHR_B)}
    assert set(genome.fasta_protein) == set(genome.fasta_cds) == {"FX_01G00010"}
    assert genome.fasta_cds["FX_01G00010"].description == (
        "FX_01G00010|FX_01T00010.1|YAL001C/YAL002W"
    )
    gene = genome["FX_01G00010"]
    assert gene is not None
    assert (gene.chromosome, gene.start, gene.end, gene.strand) == (1, 3, 18, "+")
    assert gene.seq == "ATGAAACCCCTTTTAA"
    assert gene.name == ["YAL001C/YAL002W"]
    assert (gene.locus_tag, gene.biotype, gene.go) == (None, None, None)
    assert str(gene.protein.seq) == "MKF"
    pseudo = genome["FX_01G00020ps"]
    assert pseudo is not None
    assert (pseudo.seq, pseudo.protein, pseudo.cds) == ("ATGGGGTAA", None, None)
    assert genome["YAL001C"] is None
    assert genome["tRNA-X:chrA:30-31:+"] is None
    assert genome.go_annotations == {}
    assert genome.go_source.model_dump() == {
        "assembly_set": FIXTURE_SET,
        "members_inspected": ("fx.pipe.gff.gz",),
        "reason": Gff3FastaGenome.GO_ABSENCE,
    }


def test_an_ncbi_gff3_keeps_a_repeated_locus_tag_and_splices_each_cds(
    fixture_tier: Path,
) -> None:
    """Two genes share a released locus tag; each is keyed by its unique row id, keeps
    the tag as released, and gets the protein its CDS rows name and the spliced CDS.
    """
    genome = _build(_spec("gff_cds_protein_id"), fixture_tier / "cache")
    assert sorted(genome.gene_set) == ["FX_LOCUS2", "FX_LOCUS2-2", "FX_LOCUS3"]
    first, second, rna = (genome[g] for g in sorted(genome.gene_set))
    assert first is not None and second is not None and rna is not None
    assert (first.locus_tag, second.locus_tag) == ("FX_LOCUS2", "FX_LOCUS2")
    assert (first.strand, second.strand) == ("+", "-")
    assert str(genome.fasta_cds["FX_LOCUS2"].seq) == "ATGAAATTTTAA"
    assert str(genome.fasta_cds["FX_LOCUS2-2"].seq) == "ATGGGGTAA"
    assert genome.fasta_cds["FX_LOCUS2-2"].description == "P2.1"
    assert str(first.protein.seq) == "MKF" and str(second.protein.seq) == "MG"
    assert str(first.cds.seq.translate()) == "MKF*"
    assert (rna.chromosome, rna.biotype, rna.protein, rna.cds) == (
        2,
        "tRNA",
        None,
        None,
    )
    assert set(genome.fasta_protein) == {"FX_LOCUS2", "FX_LOCUS2-2"}


def test_a_fasta_that_is_not_the_assemblys_sequences_is_refused(
    fixture_tier: Path,
) -> None:
    """A sequence the table does not list means the deposit is not this assembly."""
    spec = _spec("pipe_header_gene_id", sequences={"chrA": 1})
    with pytest.raises(GenomeAnnotationMismatchError, match="not the assembly's"):
        _build(spec, fixture_tier / "cache")


def test_a_gene_id_outside_the_pattern_is_refused(fixture_tier: Path) -> None:
    """The pattern is what keeps another namespace from being read as this strain."""
    spec = _spec("pipe_header_gene_id", gene_id_pattern=r"FX_\d{2}G\d{5}")
    with pytest.raises(GenomeAnnotationMismatchError, match="FX_01G00020ps"):
        _build(spec, fixture_tier / "cache")


def test_a_protein_id_the_fasta_lacks_is_refused(fixture_tier: Path) -> None:
    """A CDS row naming a protein the FASTA does not hold is a mismatched deposit."""
    spec = _spec("gff_cds_protein_id", protein_fasta_member="fx.pep.fa.gz")
    with pytest.raises(GenomeAnnotationMismatchError, match=r"lacks 2 protein ids"):
        _build(spec, fixture_tier / "cache")


def test_rekey_pipe_headers_refuses_an_unknown_gene_and_a_repeated_one() -> None:
    """A record naming no gene row, and two records of one gene, are refused by name."""
    record = SeqRecord(Seq("ATG"), id="x")
    out = rekey_pipe_headers({"G1|T1|N": record}, {"G1", "G2"}, "m.fa")
    assert list(out) == ["G1"] and out["G1"].description == "G1|T1|N"
    with pytest.raises(GenomeAnnotationMismatchError, match="1 record"):
        rekey_pipe_headers({"G9|T1|N": record}, {"G1"}, "m.fa")
    with pytest.raises(GenomeAnnotationMismatchError, match="more than one record"):
        rekey_pipe_headers({"G1|T1|N": record, "G1|T2|N": record}, {"G1"}, "m.fa")


def test_the_spec_refuses_a_keying_that_disagrees_with_its_cds_member() -> None:
    """A pipe-keyed release ships its CDS FASTA; an NCBI GFF3 set ships none."""
    with pytest.raises(ValidationError, match="product_keying"):
        _spec("pipe_header_gene_id", cds_fasta_member=None)
    with pytest.raises(ValidationError, match="product_keying"):
        _spec("gff_cds_protein_id", cds_fasta_member="fx.cds.fa.gz")
    with pytest.raises(ValidationError, match="'gene' is not a locus feature type"):
        _spec("pipe_header_gene_id", locus_feature_types=frozenset({"tRNA"}))


def test_the_deposited_specs_name_their_sets_members_and_tables() -> None:
    """What each class reads from which set, and how its sequences are keyed."""
    assert Y55_ASSEMBLY.assembly_set == SCEREVISIAE_Y55
    assert Y55_ASSEMBLY.sequences == {
        **{f"LR8135{n}.2": n - 33 for n in range(34, 50)},
        "LR813550.2": MITOCHONDRION,
    }
    assert (Y55_ASSEMBLY.cds_fasta_member, Y55_ASSEMBLY.feature_id_prefix) == (
        None,
        "gene-",
    )
    assert re.fullmatch(Y55_ASSEMBLY.gene_id_pattern, "PACBIOSEQ_LOCUS2-2")
    assert not re.fullmatch(Y55_ASSEMBLY.gene_id_pattern, "gene-PACBIOSEQ_LOCUS2")
    assert dict(YUE2017_NUCLEAR_SEQUENCES) == {
        "chrI": 1,
        "chrII": 2,
        "chrIII": 3,
        "chrIV": 4,
        "chrV": 5,
        "chrVI": 6,
        "chrVII": 7,
        "chrVIII": 8,
        "chrIX": 9,
        "chrX": 10,
        "chrXI": 11,
        "chrXII": 12,
        "chrXIII": 13,
        "chrXIV": 14,
        "chrXV": 15,
        "chrXVI": 16,
    }
    nuclear = DBVPG6765_YUE2017_ASSEMBLY
    assert nuclear.assembly_set == SCEREVISIAE_DBVPG6765_YUE2017
    assert Dbvpg6765Yue2017Genome.release_files().model_dump() == {
        "dna_fasta": "DBVPG6765.genome.fa.gz",
        "gff": "DBVPG6765.all_feature.gff.gz",
        "protein_fasta": "DBVPG6765.pep.fa.gz",
        "cds_fasta": "DBVPG6765.cds.fa.gz",
    }
    assert re.fullmatch(nuclear.gene_id_pattern, "DBVPG6765_02G03840ps")
    assert not re.fullmatch(nuclear.gene_id_pattern, "SK1_01G00010")
    assert re.fullmatch(SK1_YUE2017_ASSEMBLY.gene_id_pattern, "SK1_01G00010")
    mito = Y12_YUE2017_MITO_ASSEMBLY
    assert mito.assembly_set == SCEREVISIAE_Y12_YUE2017
    assert mito.sequences == {"chrMT": MITOCHONDRION}
    assert Y12Yue2017MitoGenome.release_files().gff == "Y12.mt.all_feature.gff.gz"
    assert Y12Yue2017MitoGenome.LOCUS_FEATURE_TYPES == frozenset(
        {"gene", "tRNA", "rnl", "rns", "rnpB"}
    )
    assert re.fullmatch(YUE2017_MITO_GENE_ID_PATTERN, "COB")
    assert not re.fullmatch(YUE2017_MITO_GENE_ID_PATTERN, "Y12_01G00010")


def test_every_bound_class_is_one_general_class_and_pickles_by_name() -> None:
    """Seven classes over four sets, each a binding of ``Gff3FastaGenome`` that pickle
    finds under its module-level name, with its own default cache root.
    """
    assert set(GFF3_FASTA_GENOMES) == {
        SCEREVISIAE_Y55,
        SCEREVISIAE_DBVPG6765_YUE2017,
        SCEREVISIAE_Y12_YUE2017,
        SCEREVISIAE_SK1_YUE2017,
    }
    classes = [cls for group in GFF3_FASTA_GENOMES.values() for cls in group]
    assert len(classes) == 7
    roots = set()
    for cls in classes:
        assert issubclass(cls, Gff3FastaGenome)
        assert pickle.loads(pickle.dumps(cls)) is cls
        gene_cls = cls.gene_class()
        assert pickle.loads(pickle.dumps(gene_cls)) is gene_cls
        assert dict(gene_cls.REPLICONS) == cls.ASSEMBLY.sequences
        defaults = {a.name: a.default for a in cls.__attrs_attrs__ if a.init}
        assert defaults == {
            "genome_root": cls.ASSEMBLY.default_genome_root,
            "overwrite": False,
        }
        roots.add(cls.ASSEMBLY.default_genome_root)
    assert len(roots) == 7
    assert Y55Genome.__name__ == "Y55Genome"
    assert Sk1Yue2017MitoGenome.gene_class().__name__ == "Sk1Yue2017MitoGene"


# --------------------------------------------------------------------------------------
# The deposited tier (data-gated)

DATA_ROOT = os.environ.get("DATA_ROOT", "")


def _present(*assembly_sets: str) -> bool:
    return all(
        osp.isfile(osp.join(DATA_ROOT, "torchcell-genomes", s, "manifest.json"))
        for s in (*assembly_sets, GO_RELEASE_20260805)
    )


def _tier_marks(assembly_set: str) -> list[pytest.MarkDecorator]:
    return [
        pytest.mark.data,
        pytest.mark.skipif(
            not _present(assembly_set),
            reason=f"requires {assembly_set} under $DATA_ROOT/torchcell-genomes",
        ),
    ]


class TestTierY55:
    """GCA_903819135.2 as deposited, read GFF3 + FASTA."""

    pytestmark = _tier_marks(SCEREVISIAE_Y55)

    def test_the_flat_file_is_refused_and_the_gff3_reads(self, tmp_path: Path) -> None:
        """MEASURED 2026-12-08: ``read_genbank`` refuses the flat file by name; the
        GFF3 route reads 6,376 genes on 17 sequences, 46 locus tags naming two genes
        each (6,330 distinct), 5,758 proteins and as many spliced CDS.
        """
        from torchcell.sequence.genome.bacterial import read_genbank

        member = "GCA_903819135.2_Y55_Assembly_v2_genomic.gbff.gz"
        with pytest.raises(ValueError, match="locus tag PACBIOSEQ_LOCUS2 is repeated"):
            read_genbank(resolve(SCEREVISIAE_Y55, member), member)

        report = resolve(
            SCEREVISIAE_Y55, "GCA_903819135.2_Y55_Assembly_v2_assembly_report.txt"
        )
        assert read_assembly_report(report) == Y55_ASSEMBLY.sequences

        genome = Y55Genome(genome_root=str(tmp_path), overwrite=True)
        assert len(genome.gene_set) == 6376
        assert len(genome.fasta_dna) == 17
        assert sorted(genome.chr_to_len) == list(range(17))
        assert (len(genome.fasta_protein), len(genome.fasta_cds)) == (5758, 5758)
        genes = [genome[g] for g in genome.gene_set]
        assert all(g is not None for g in genes)
        tags = Counter(g.locus_tag for g in genes if g is not None)
        assert (len(tags), sum(n == 2 for n in tags.values())) == (6330, 46)
        assert Counter(g.biotype for g in genes if g is not None) == {
            "protein_coding": 5758,
            "tRNA": 276,
            "other": 246,
            "snRNA": 60,
            "snoRNA": 20,
            "rRNA": 7,
            "ncRNA": 4,
            "RNase_P_RNA": 2,
            "telomerase_RNA": 1,
            "SRP_RNA": 1,
            "RNase_MRP_RNA": 1,
        }
        nuclear, mito = genome["PACBIOSEQ_LOCUS2"], genome["PACBIOSEQ_LOCUS2-2"]
        assert nuclear is not None and mito is not None
        assert (nuclear.chromosome, mito.chromosome) == (1, MITOCHONDRION)
        assert nuclear.locus_tag == mito.locus_tag == "PACBIOSEQ_LOCUS2"
        # 5,748 spliced CDS translate to their released protein; the other 10 are the
        # source's (partial or off-frame models), reported and not repaired.
        nuclear_ids = [
            g.id for g in genes if g is not None and g.id in genome.fasta_cds
        ]
        exact = sum(
            len(genome.fasta_cds[g].seq) % 3 == 0
            and str(
                genome.fasta_cds[g].seq.translate(
                    table=3 if genome[g].chromosome == MITOCHONDRION else 1  # type: ignore[union-attr]  # every id is a gene
                )
            ).rstrip("*")
            == str(genome.fasta_protein[g].seq).rstrip("*")
            for g in nuclear_ids
        )
        assert (exact, len(nuclear_ids) - exact) == (5748, 10)
        assert genome.go_annotations == {}


YUE2017_TIER = [
    # class, set, genes, sequences, products, loci rows by type
    (Dbvpg6765Yue2017Genome, SCEREVISIAE_DBVPG6765_YUE2017, 5539, 16, 5538, 275),
    (Dbvpg6765Yue2017MitoGenome, SCEREVISIAE_DBVPG6765_YUE2017, 8, 1, 8, 28),
    (Y12Yue2017Genome, SCEREVISIAE_Y12_YUE2017, 5547, 16, 5547, 275),
    (Y12Yue2017MitoGenome, SCEREVISIAE_Y12_YUE2017, 8, 1, 8, 25),
    (Sk1Yue2017Genome, SCEREVISIAE_SK1_YUE2017, 5543, 16, 5542, 275),
    (Sk1Yue2017MitoGenome, SCEREVISIAE_SK1_YUE2017, 8, 1, 8, 27),
]


@pytest.mark.data
@pytest.mark.parametrize(
    ("genome_cls", "assembly_set", "genes", "sequences", "products", "trna_rows"),
    YUE2017_TIER,
    ids=[row[0].__name__ for row in YUE2017_TIER],
)
def test_a_yue2017_release_reads_its_measured_counts(
    tmp_path: Path,
    genome_cls: type[Gff3FastaGenome],  # type: ignore[type-arg]  # any bound gene class
    assembly_set: str,
    genes: int,
    sequences: int,
    products: int,
    trna_rows: int,
) -> None:
    """MEASURED 2026-12-08, per release: gene rows, sequences, proteins (= CDS), tRNA
    rows. Nuclear plus mitochondrial genes are the set's GFF gene rows: DBVPG6765
    5,539 + 8 = 5,547, Y12 5,547 + 8 = 5,555, SK1 5,543 + 8 = 5,551. Every shipped CDS
    translates to its shipped protein (mitochondrial code 3 on chrMT).
    """
    if not _present(assembly_set):
        pytest.skip(f"requires {assembly_set} under $DATA_ROOT/torchcell-genomes")
    genome = genome_cls(genome_root=str(tmp_path), overwrite=True)
    assert genome.ASSEMBLY_SET == assembly_set
    assert len(genome.gene_set) == genes
    assert len(genome.fasta_dna) == sequences
    assert (len(genome.fasta_protein), len(genome.fasta_cds)) == (products, products)
    assert sum(1 for _ in genome.db.features_of_type("tRNA")) == trna_rows
    without = sorted(set(genome.gene_set) - set(genome.fasta_cds))
    assert all(g.endswith("ps") for g in without) and len(without) == genes - products
    table = 3 if sequences == 1 else 1
    assert all(
        str(genome.fasta_cds[g].seq.translate(table=table)).rstrip("*")
        == str(genome.fasta_protein[g].seq).rstrip("*")
        for g in genome.fasta_cds
    )
    first = genome[sorted(genome.gene_set)[0]]
    assert first is not None
    assert first.chromosome == (MITOCHONDRION if sequences == 1 else 1)
    assert first.name is not None and first.go is None
    assert genome.go_annotations == {}
