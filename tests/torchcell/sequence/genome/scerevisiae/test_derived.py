# tests/torchcell/sequence/genome/scerevisiae/test_derived.py
# [[tests.torchcell.sequence.genome.scerevisiae.test_derived]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/sequence/genome/scerevisiae/test_derived.py
"""The genome classes that read the fourteen derived-annotation sets.

Hermetic: the mixed assembly-report reader, the ``gff_cds_spliced`` keying on a
fixture set (a CDS listing a transcript the file does not hold, a CDS of a pseudogene,
the refusals), the refusal of a set whose manifest is not derived, and the bound
classes. The tier tests (``@pytest.mark.data``, skipped when a set is absent from
``$DATA_ROOT/torchcell-genomes``) build each of the fourteen deposited sets and pin
its counts to its derivation record, measured 2026-12-11.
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
from typing import Any

import pytest
from pydantic import ValidationError

from torchcell.literature.manifest import ArtifactRecord
from torchcell.sequence.genome.bacterial import GenomeAnnotationMismatchError
from torchcell.sequence.genome.derived_annotation import (
    DerivedAnnotationRecord,
    read_gene_models,
)
from torchcell.sequence.genome.registry import (
    GO_RELEASE_20260805,
    SCEREVISIAE_DERIVED_ANNOTATION_SETS,
    SCEREVISIAE_W303_ASM216351V1,
    SCEREVISIAE_YPH499_SCYPH499,
    SGD_S288C_R64,
    GenomeManifest,
    deposit_assembly_set,
    resolve,
)
from torchcell.sequence.genome.scerevisiae.derived import (
    DERIVED_ANNOTATION_GENOMES,
    DERIVED_LOCUS_FEATURE_TYPES,
    S288C_ORF_ID_PATTERN,
    W303_ASM216351V1_ASSEMBLY,
    DerivedAnnotationGene,
    DerivedAnnotationGenome,
    W303Asm216351v1DerivedGenome,
    derived_annotation_classes,
    report_member,
)
from torchcell.sequence.genome.scerevisiae.gff3_fasta import (
    Gff3FastaAssembly,
    Gff3FastaGenome,
    gff3_fasta_classes,
)
from torchcell.sequence.genome.scerevisiae.ncbi import (
    MITOCHONDRION,
    PLASMID_2MICRON,
    SCAFFOLD_KEY_OFFSET,
    read_sequence_report,
)

ROW = "{name}\t{role}\t{molecule}\tChromosome\t{accession}\tna\tna\tPrimary\t100\tna\n"


def _report(tmp_path: Path, rows: list[tuple[str, str, str]]) -> str:
    path = tmp_path / "report.txt"
    path.write_text(
        "# Assembly level: Scaffold\n"
        + "".join(
            ROW.format(name=a, role=role, molecule=molecule, accession=a)
            for role, molecule, a in rows
        )
    )
    return str(path)


# --------------------------------------------------------------------------------------
# The mixed assembly report


def test_a_mixed_report_keys_molecules_by_name_and_scaffolds_by_wgs_ordinal(
    tmp_path: Path,
) -> None:
    """W303 ASM216351v1's shape: chromosomes, ``p2-micron`` and ``MT`` keep their
    molecule keys (``2-micron`` too, GCA_000292815.1); scaffolds the report assigns to chromosome XII or the mitochondrion,
    and unplaced ones, are keyed past the offset by WGS ordinal, and the assigned
    molecule says where each belongs (None when unplaced).
    """
    path = _report(
        tmp_path,
        [
            ("assembled-molecule", "XII", "CM007975.1"),
            ("assembled-molecule", "p2-micron", "CM007980.1"),
            ("assembled-molecule", "MT", "CM007981.1"),
            ("unlocalized-scaffold", "XII", "LYZE01000019.1"),
            ("unlocalized-scaffold", "MT", "JRIO01000301.1"),
            ("unplaced-scaffold", "na", "CAMZUX010000017.1"),
        ],
    )
    assert read_sequence_report(path) == {
        "CM007975.1": (12, 12),
        "CM007980.1": (PLASMID_2MICRON, PLASMID_2MICRON),
        "CM007981.1": (MITOCHONDRION, MITOCHONDRION),
        "LYZE01000019.1": (SCAFFOLD_KEY_OFFSET + 19, 12),
        "JRIO01000301.1": (SCAFFOLD_KEY_OFFSET + 301, MITOCHONDRION),
        "CAMZUX010000017.1": (SCAFFOLD_KEY_OFFSET + 17, None),
    }
    other_w303 = _report(tmp_path, [("assembled-molecule", "2-micron", "CM001822.1")])
    assert read_sequence_report(other_w303) == {
        "CM001822.1": (PLASMID_2MICRON, PLASMID_2MICRON)
    }


@pytest.mark.parametrize(
    ("rows", "message"),
    [
        ([("alt-scaffold", "I", "X.1")], "is a alt-scaffold"),
        ([("assembled-molecule", "chrQ", "X.1")], "molecule 'chrQ' has no"),
        ([("unplaced-scaffold", "na", "CP000001")], "is not a WGS accession"),
        (
            [
                ("unplaced-scaffold", "na", "AAAA01000001.1"),
                ("unplaced-scaffold", "na", "BBBB01000001.1"),
            ],
            "two sequences share a key",
        ),
    ],
)
def test_the_mixed_report_reader_refuses_what_it_cannot_key(
    tmp_path: Path, rows: list[tuple[str, str, str]], message: str
) -> None:
    """Another role, an unknown molecule, a scaffold with no ordinal, a shared key."""
    with pytest.raises(ValueError, match=message):
        read_sequence_report(_report(tmp_path, rows))


# --------------------------------------------------------------------------------------
# The gff_cds_spliced keying on a fixture set

FIXTURE_SET = "scerevisiae_FIXTURE_derived"
#: chrA: a ``+`` gene with two CDS segments (ATGAAA + TTTTAA, intron CCCC), a ``-``
#: gene (coding strand ATGGGGTAA), and a pseudogene with a CDS of its own.
CHR_A = "GG" + "ATGAAA" + "CCCC" + "TTTTAA" + "GG" + "TTACCCCAT" + "GG" + "ATGTAA"
DERIVED_GFF = "\n".join(
    [
        "##gff-version 3",
        "#!derived-annotation true",
        "chrA\tLiftoff_derived\tgene\t3\t18\t.\t+\t.\tID=YAL001C;Name=YAL001C;"
        "Alias=TFC3,transcription factor TFC3;orf_classification=Verified;"
        "coverage=1.0;sequence_ID=0.98",
        "chrA\tLiftoff_derived\tmRNA\t3\t18\t.\t+\t.\tID=YAL001C_mRNA;Parent=YAL001C",
        # The second transcript the CDS rows name was not lifted.
        "chrA\tLiftoff_derived\tCDS\t3\t8\t.\t+\t0\tID=CDS_1;"
        "Parent=YAL001C_id002,YAL001C_mRNA",
        "chrA\tLiftoff_derived\tCDS\t13\t18\t.\t+\t0\tID=CDS_2;"
        "Parent=YAL001C_mRNA,YAL001C_id002",
        "chrA\tLiftoff_derived\tgene\t21\t29\t.\t-\t.\tID=YAL002W;Name=YAL002W;"
        "coverage=0.9;sequence_ID=0.9",
        "chrA\tLiftoff_derived\tmRNA\t21\t29\t.\t-\t.\tID=YAL002W_mRNA;Parent=YAL002W",
        "chrA\tLiftoff_derived\tCDS\t21\t29\t.\t-\t0\tID=CDS_3;Parent=YAL002W_mRNA",
        "chrA\tLiftoff_derived\tpseudogene\t32\t37\t.\t+\t.\tID=YAL003P;Name=YAL003P",
        "chrA\tLiftoff_derived\tCDS\t32\t37\t.\t+\t0\tID=CDS_4;Parent=YAL003P",
        "",
    ]
)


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
            created_at="2026-12-11",
        ),
        data_root=str(data_root),
    )


def _fixture_spec(gff: str = "fx.derived.gff3.gz") -> Gff3FastaAssembly:
    return Gff3FastaAssembly(
        organism="Saccharomyces cerevisiae",
        strain="FIXTURE",
        assembly_set=FIXTURE_SET,
        genome_version="fx1",
        annotation_name="fixture derived GFF3",
        annotation_release="fx1",
        dna_fasta_member="fx_genomic.fna.gz",
        gff_member=gff,
        protein_fasta_member=None,
        cds_fasta_member=None,
        product_keying="gff_cds_spliced",
        feature_id_prefix="",
        locus_feature_types=DERIVED_LOCUS_FEATURE_TYPES,
        sequences={"chrA": 1},
        gene_id_pattern=S288C_ORF_ID_PATTERN,
        default_genome_root="data/fixture",
        notes="fixture",
    )


@pytest.fixture
def fixture_tier(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A temporary tier: the fixture set (FASTA, derived GFF, a broken GFF) and GO."""
    data_root = tmp_path / "data_root"
    orphan = DERIVED_GFF.replace("Parent=YAL002W_mRNA", "Parent=YAL002W_lost")
    _deposit(
        data_root,
        FIXTURE_SET,
        {
            name: gzip.compress(text.encode())
            for name, text in {
                "fx_genomic.fna.gz": f">chrA\n{CHR_A}\n",
                "fx.derived.gff3.gz": DERIVED_GFF,
                "fx.orphan.gff3.gz": orphan,
            }.items()
        },
    )
    _deposit(data_root, GO_RELEASE_20260805, {"go-basic.obo": b"format-version: 1.2\n"})
    monkeypatch.setenv("DATA_ROOT", str(data_root))
    return tmp_path


def test_a_spliced_keying_reads_each_genes_cds_and_no_protein(
    fixture_tier: Path,
) -> None:
    """Both genes' CDS are spliced from the FASTA; the CDS rows that also name an
    unlifted transcript count once, the pseudogene's CDS is not a gene's, and no
    protein is read.
    """
    (fixture_tier / "cache").mkdir()
    _, genome_cls = gff3_fasta_classes(_fixture_spec(), "SplicedFixture")
    genome = genome_cls(genome_root=str(fixture_tier / "cache"))
    assert sorted(genome.gene_set) == ["YAL001C", "YAL002W"]
    assert {g: str(r.seq) for g, r in genome.fasta_cds.items()} == {
        "YAL001C": "ATGAAATTTTAA",
        "YAL002W": "ATGGGGTAA",
    }
    assert genome.fasta_protein == {}
    gene = genome["YAL001C"]
    assert gene is not None and gene.protein is None


def test_a_cds_whose_parents_lead_nowhere_is_refused(fixture_tier: Path) -> None:
    """A CDS row none of whose parents the file holds is refused by name."""
    (fixture_tier / "cache").mkdir()
    _, genome_cls = gff3_fasta_classes(
        _fixture_spec("fx.orphan.gff3.gz"), "OrphanFixture"
    )
    with pytest.raises(GenomeAnnotationMismatchError, match=r"CDS_3 -> \[\]"):
        genome_cls(genome_root=str(fixture_tier / "cache"))


def test_the_spec_ties_the_spliced_keying_to_the_absence_of_a_protein_fasta() -> None:
    """Only a spliced set holds no protein FASTA, and it holds no CDS FASTA either."""
    spec = _fixture_spec().model_dump()
    with pytest.raises(ValidationError, match="protein_fasta_member"):
        Gff3FastaAssembly.model_validate({**spec, "protein_fasta_member": "p.faa"})
    with pytest.raises(ValidationError, match="protein_fasta_member"):
        Gff3FastaAssembly.model_validate(
            {**spec, "product_keying": "gff_cds_protein_id"}
        )
    with pytest.raises(ValidationError, match="cds_fasta_member"):
        Gff3FastaAssembly.model_validate({**spec, "cds_fasta_member": "c.fa"})


def test_a_derived_class_refuses_a_set_whose_manifest_is_not_derived(
    fixture_tier: Path,
) -> None:
    """The fixture set's manifest holds no derivation record, so it is not read as
    derived, whatever its GFF says.
    """
    (fixture_tier / "cache").mkdir()
    _, genome_cls = derived_annotation_classes(_fixture_spec(), "NotDerivedFixture")
    with pytest.raises(
        GenomeAnnotationMismatchError,
        match=r"read as derived, but its manifest's annotation is 'none' with 0 "
        r"derivation record\(s\)",
    ):
        genome_cls(genome_root=str(fixture_tier / "cache"))


# --------------------------------------------------------------------------------------
# The bound classes


def test_every_derived_set_is_read_by_one_bound_class_in_registry_order() -> None:
    """Fourteen classes, one per registry id, each a binding of the derived general
    class that states derived in its name, its origin and its annotation name, and
    that pickle finds under its module-level name.
    """
    assert tuple(DERIVED_ANNOTATION_GENOMES) == SCEREVISIAE_DERIVED_ANNOTATION_SETS
    roots = set()
    for assembly_set, cls in DERIVED_ANNOTATION_GENOMES.items():
        assert issubclass(cls, DerivedAnnotationGenome)
        assert issubclass(cls, Gff3FastaGenome)
        assert cls.ASSEMBLY_SET == cls.ASSEMBLY.assembly_set == assembly_set
        assert cls.__name__.endswith("DerivedGenome")
        assert cls.ANNOTATION_ORIGIN == "derived"
        assert cls.ANNOTATION_NAME.startswith("DERIVED annotation (Liftoff v1.6.3")
        assert cls.LOCUS_FEATURE_TYPES == DERIVED_LOCUS_FEATURE_TYPES
        gene_cls = cls.gene_class()
        assert issubclass(gene_cls, DerivedAnnotationGene)
        assert gene_cls.ANNOTATION_ORIGIN == "derived"
        assert pickle.loads(pickle.dumps(cls)) is cls
        assert pickle.loads(pickle.dumps(gene_cls)) is gene_cls
        files = cls.release_files()
        assert (files.protein_fasta, files.cds_fasta) == (None, None)
        assert files.gff.endswith(
            "_genomic.DERIVED_liftoff_from_sgd_S288C_R64-4-1_20230830.gff3.gz"
        )
        assert report_member(cls.ASSEMBLY).endswith("_assembly_report.txt")
        roots.add(cls.ASSEMBLY.default_genome_root)
    assert len(roots) == 14
    assert (
        DERIVED_ANNOTATION_GENOMES[SCEREVISIAE_W303_ASM216351V1]
        is W303Asm216351v1DerivedGenome
    )
    assert W303_ASM216351V1_ASSEMBLY.sequences["LYZE01000021.1"] == 1021
    assert DERIVED_ANNOTATION_GENOMES[SCEREVISIAE_YPH499_SCYPH499].__name__ == (
        "Yph499ScYph499DerivedGenome"
    )


def test_the_gene_id_pattern_is_an_s288c_orf_name() -> None:
    """Nuclear ORFs, their ``-A`` suffixes and mitochondrial ``Q`` names; nothing else."""
    for name in ("YAL068C", "YAL068W-A", "Q0045"):
        assert re.fullmatch(S288C_ORF_ID_PATTERN, name)
    for name in ("YAL068C_1", "tL(CAA)A", "YNCA0001W", "gene-YAL068C"):
        assert not re.fullmatch(S288C_ORF_ID_PATTERN, name)


# --------------------------------------------------------------------------------------
# The deposited tier (data-gated)

DATA_ROOT = os.environ.get("DATA_ROOT", "")


def _present(*assembly_sets: str) -> bool:
    return all(
        osp.isfile(osp.join(DATA_ROOT, "torchcell-genomes", s, "manifest.json"))
        for s in (*assembly_sets, GO_RELEASE_20260805)
    )


#: MEASURED 2026-12-11 on each deposited set (job 8928's Liftoff output): gene rows
#: (= the record's lifted ``gene`` count = spliced CDS), sequences, the mitochondrial
#: ``Q`` genes and how many lie on a sequence the report assigns to the mitochondrion.
TIER = [
    ("scerevisiae_W303_ASM216351v1", 6574, 21, 28, 28),
    ("scerevisiae_W303_ASM29281v1", 6528, 18, 28, 28),
    ("scerevisiae_YPH499_ScYPH499_1.0", 6566, 17, 28, 28),
    ("scerevisiae_YPH499_ASM76637v2", 6479, 344, 28, 25),
    ("scerevisiae_YPS606_ASM2269569v1", 6504, 16, 0, 0),
    ("scerevisiae_BC187_ASM2572722v1", 6493, 16, 0, 0),
    ("scerevisiae_DBVPG1373_ASM1939465v1", 6348, 285, 3, 0),
    ("scerevisiae_EthanolRed_ASM2925590v1", 6426, 157, 26, 0),
    ("scerevisiae_FL100_ASM76651v2", 6451, 402, 28, 24),
    ("scerevisiae_L1374_ASM2572718v1", 6527, 16, 0, 0),
    ("scerevisiae_NCYC110_ASM1939426v1", 6354, 299, 11, 0),
    ("scerevisiae_NCYC361_NCYC361", 6377, 17, 8, 0),
    ("scerevisiae_UWOPS05-217.3_ASM1939394v1", 6382, 283, 27, 0),
    ("scerevisiae_YS9_ASM76616v2", 6405, 851, 12, 12),
]


@pytest.fixture(scope="module")
def s288c_gene_ids() -> set[str]:
    """The ``gene`` row ids of the SGD R64-4-1 GFF the derivations lifted from."""
    if not _present(SGD_S288C_R64):
        pytest.skip(f"requires {SGD_S288C_R64} under $DATA_ROOT/torchcell-genomes")
    path = resolve(SGD_S288C_R64, "saccharomyces_cerevisiae_R64-4-1_20230830.gff")
    return {
        gene_id
        for gene_id, model in read_gene_models(Path(path)).items()
        if model.feature_type == "gene"
    }


def test_the_tier_table_is_the_registrys_fourteen_sets() -> None:
    assert tuple(row[0] for row in TIER) == SCEREVISIAE_DERIVED_ANNOTATION_SETS


@pytest.mark.data
@pytest.mark.parametrize(
    ("assembly_set", "genes", "sequences", "mito_genes", "on_mito"),
    TIER,
    ids=[row[0] for row in TIER],
)
def test_a_derived_set_reads_with_the_counts_its_record_states(
    tmp_path: Path,
    s288c_gene_ids: set[str],
    assembly_set: str,
    genes: int,
    sequences: int,
    mito_genes: int,
    on_mito: int,
) -> None:
    """Each set builds from the tier; its genes are the record's lifted ``gene``
    count, every one an S288C gene id with its spliced CDS and no protein; its
    sequence table is the deposited report's; its gene-level loci (rows with no
    parent) are the record's lifted features by type; and the record travels on the
    object. Mitochondrial ``Q`` genes lie on the mitochondrion only where the
    assembly holds one (an unplaced contig otherwise).
    """
    if not _present(assembly_set):
        pytest.skip(f"requires {assembly_set} under $DATA_ROOT/torchcell-genomes")
    genome_cls = DERIVED_ANNOTATION_GENOMES[assembly_set]
    genome: Any = genome_cls(genome_root=str(tmp_path), overwrite=True)
    record = genome.derived_annotation
    assert isinstance(record, DerivedAnnotationRecord)
    assert record.released_by_source is False
    assert record.warning.startswith("NOT A RELEASED ANNOTATION")
    assert len(genome.gene_set) == record.stats.lifted_features["gene"] == genes
    assert set(genome.gene_set) <= s288c_gene_ids
    assert set(genome.fasta_cds) == set(genome.gene_set)
    assert genome.fasta_protein == {}
    assert len(genome.fasta_dna) == record.stats.target_sequences == sequences
    report = resolve(assembly_set, report_member(genome_cls.ASSEMBLY))
    assert {
        seqid: key for seqid, (key, _) in read_sequence_report(report).items()
    } == genome_cls.ASSEMBLY.sequences
    loci = Counter(
        feature.featuretype
        for feature_type in DERIVED_LOCUS_FEATURE_TYPES
        for feature in genome.db.features_of_type(feature_type)
        if "Parent" not in feature.attributes
    )
    assert loci == Counter(record.stats.lifted_features)
    molecules = genome.assigned_molecules
    mito = [g for g in genome.gene_set if g.startswith("Q")]
    assert len(mito) == record.stats.orfs["mitochondrial"].lifted == mito_genes
    assert sum(molecules[genome.db[g].seqid] == MITOCHONDRION for g in mito) == on_mito
    gene = genome[sorted(genome.gene_set)[0]]
    assert gene is not None
    assert gene.ANNOTATION_ORIGIN == "derived"
    assert gene.go is None and gene.protein is None
    assert gene.name == [gene.id]
    assert 0.0 < gene.lift_coverage <= 1.0 and 0.0 < gene.lift_identity <= 1.0
    assert genome.go_annotations == {}
    assert "S288C's evidence" in genome.go_source.reason


@pytest.mark.data
@pytest.mark.skipif(
    not _present(SCEREVISIAE_W303_ASM216351V1),
    reason=f"requires {SCEREVISIAE_W303_ASM216351V1} under $DATA_ROOT/torchcell-genomes",
)
def test_a_w303_gene_resolves_by_its_s288c_name_and_pickles(tmp_path: Path) -> None:
    """PAU8 resolves to YAL068C through the lifted alias; COX1 (Q0045) lies on the
    mitochondrion, key 0, with its exons spliced; the instance pickles with its record.
    """
    genome: Any = W303Asm216351v1DerivedGenome(
        genome_root=str(tmp_path), overwrite=True
    )
    assert genome.resolve_gene_name("PAU8").systematic_name == "YAL068C"
    pau8 = genome["YAL068C"]
    assert (pau8.chromosome, pau8.start, pau8.end, pau8.strand) == (1, 2051, 2413, "-")
    assert pau8.alias == ["PAU8", "seripauperin PAU8"]
    assert pau8.orf_classification == "Verified"
    cox1 = genome["Q0045"]
    assert (cox1.chromosome, len(cox1.cds.seq)) == (MITOCHONDRION, 1605)
    assert sorted(genome.chr_to_len)[-4:] == [PLASMID_2MICRON, 1019, 1020, 1021]
    copy = pickle.loads(pickle.dumps(genome))
    assert type(copy) is W303Asm216351v1DerivedGenome
    assert copy.derived_annotation == genome.derived_annotation
