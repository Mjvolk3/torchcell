# tests/torchcell/sequence/genome/scerevisiae/test_ncbi_deposits.py
# [[tests.torchcell.sequence.genome.scerevisiae.test_ncbi_deposits]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/sequence/genome/scerevisiae/test_ncbi_deposits.py
"""The NCBI yeast sets deposited 2026-12-08, read GenBank first by one general class.

The hermetic tests cover the report spellings the new sets brought (``2 micron``,
arabic chromosome numbers, ``MIT``), the scaffold-level report and its keys, and that
every bound class is ``NcbiYeastGenome`` with the assembly's own table. The tier tests
(``@pytest.mark.data``, skipped when a set is absent from
``$DATA_ROOT/torchcell-genomes``) build each of the seven genomes into a temporary cache
root, compare the replicon literal with the deposited assembly report, and pin the
counts measured on 2026-12-08.
"""

from __future__ import annotations

import os
import os.path as osp
import pickle
import re
from pathlib import Path

import pytest

from torchcell.sequence.genome.registry import (
    GO_RELEASE_20260805,
    SCEREVISIAE_CENPK113_7D,
    resolve,
)
from torchcell.sequence.genome.scerevisiae.ncbi import (
    CENPK113_7D_ASSEMBLY,
    MITOCHONDRION,
    NCBI_YEAST_GENOMES,
    PLASMID_2MICRON,
    RM11_1A_ASSEMBLY,
    SCAFFOLD_KEY_OFFSET,
    YJM789_ASSEMBLY,
    CenPk1137DGenome,
    NcbiYeastAssembly,
    NcbiYeastGenome,
    RM11_1aGenome,
    YJM320Genome,
    YJM326Genome,
    YJM428Genome,
    YJM470Genome,
    YJM789Genome,
    YJM981Genome,
    YJM1133Genome,
    ncbi_yeast_classes,
    read_assembly_report,
    read_scaffold_report,
    read_unplaced_report,
    scaffold_keys,
)

ROW = "{name}\t{role}\t{molecule}\tChromosome\t{accession}\tna\tna\tPrimary\t100\tna\n"


def _report(tmp_path: Path, rows: list[tuple[str, str, str]]) -> str:
    path = tmp_path / "report.txt"
    path.write_text(
        "# Assembly level: Chromosome\n"
        + "".join(
            ROW.format(
                name=accession, role=role, molecule=molecule, accession=accession
            )
            for role, molecule, accession in rows
        )
    )
    return str(path)


def test_the_report_table_reads_every_spelling_a_deposited_report_uses(
    tmp_path: Path,
) -> None:
    """``2 micron`` (the Duke strains), arabic numbers and ``MIT`` (Y55) take the same
    keys as ``p2uM``, the Roman numerals and ``MT``.
    """
    path = _report(
        tmp_path,
        [
            ("assembled-molecule", "IV", "A.1"),
            ("assembled-molecule", "4", "B.1"),
            ("assembled-molecule", "2 micron", "C.1"),
            ("assembled-molecule", "p2uM", "D.1"),
            ("assembled-molecule", "MIT", "E.1"),
            ("assembled-molecule", "MT", "F.1"),
        ],
    )
    assert read_assembly_report(path) == {
        "A.1": 4,
        "B.1": 4,
        "C.1": PLASMID_2MICRON,
        "D.1": PLASMID_2MICRON,
        "E.1": MITOCHONDRION,
        "F.1": MITOCHONDRION,
    }


def test_a_scaffold_row_is_refused_by_the_replicon_reader_and_read_by_its_own(
    tmp_path: Path,
) -> None:
    """A scaffold is not a replicon: its report value is the chromosome it belongs to,
    which two scaffolds can share, so it is never a sequence key.
    """
    path = _report(
        tmp_path,
        [
            ("unlocalized-scaffold", "1", "AAFW02000154.1"),
            ("unlocalized-scaffold", "1", "AAFW02000155.1"),
            ("unlocalized-scaffold", "16", "AAFW02000001.1"),
        ],
    )
    with pytest.raises(ValueError, match="not an assembled molecule"):
        read_assembly_report(path)
    assert read_scaffold_report(path) == {
        "AAFW02000154.1": 1,
        "AAFW02000155.1": 1,
        "AAFW02000001.1": 16,
    }
    mixed = _report(tmp_path, [("assembled-molecule", "I", "CP000001.1")])
    with pytest.raises(ValueError, match="not an unlocalized scaffold"):
        read_scaffold_report(mixed)


def test_an_unplaced_report_keys_each_scaffold_by_its_own_ordinal(
    tmp_path: Path,
) -> None:
    """RM11-1a's report: unplaced ``scaffold_<n>`` rows, keyed past the offset by ``n``
    whatever their accessions; a placed row or another naming is refused.
    """
    path = tmp_path / "unplaced.txt"
    path.write_text(
        "# Assembly level: Scaffold\n"
        "scaffold_1\tunplaced-scaffold\tna\tna\tCH408043.1\t<>\tna\tPrimary\t9\tna\n"
        "scaffold_10\tunplaced-scaffold\tna\tna\tDS981519.1\t<>\tna\tPrimary\t9\tna\n"
    )
    assert read_unplaced_report(str(path)) == {
        "CH408043.1": SCAFFOLD_KEY_OFFSET + 1,
        "DS981519.1": SCAFFOLD_KEY_OFFSET + 10,
    }
    with pytest.raises(ValueError, match="not an unplaced scaffold"):
        read_unplaced_report(
            _report(tmp_path, [("unlocalized-scaffold", "1", "AAFW02000154.1")])
        )
    renamed = tmp_path / "renamed.txt"
    renamed.write_text(
        "contig7\tunplaced-scaffold\tna\tna\tCH408043.1\t<>\tna\tPrimary\t9\tna\n"
    )
    with pytest.raises(ValueError, match="is not scaffold_<n>"):
        read_unplaced_report(str(renamed))


def test_rm11_1a_is_bound_to_its_broad_assembly() -> None:
    """Set, accession, version, 17 scaffold keys past the offset, SCRG_ tags."""
    assembly = RM11_1aGenome.ASSEMBLY
    assert assembly is RM11_1A_ASSEMBLY
    assert issubclass(RM11_1aGenome, NcbiYeastGenome)
    assert RM11_1aGenome.gene_class().__name__ == "RM11_1aGene"
    assert assembly.assembly_set == "scerevisiae_RM11-1a_ASM14936v1"
    assert (RM11_1aGenome.ANNOTATION_RELEASE, RM11_1aGenome.GENOME_VERSION) == (
        "GCA_000149365.1",
        "ASM14936v1",
    )
    assert sorted(assembly.replicons.values()) == [
        SCAFFOLD_KEY_OFFSET + n for n in range(1, 18)
    ]
    assert re.fullmatch(assembly.locus_tag_pattern, "SCRG_00001")
    assert not re.fullmatch(assembly.locus_tag_pattern, "YAL001C")
    assert pickle.loads(pickle.dumps(RM11_1aGenome)) is RM11_1aGenome


def test_scaffold_keys_are_past_every_chromosome_key() -> None:
    """A scaffold's key is its WGS ordinal past the offset, never 0 to 17."""
    assert scaffold_keys("AAFW02", 3) == {
        "AAFW02000001.1": SCAFFOLD_KEY_OFFSET + 1,
        "AAFW02000002.1": SCAFFOLD_KEY_OFFSET + 2,
        "AAFW02000003.1": SCAFFOLD_KEY_OFFSET + 3,
    }
    assert SCAFFOLD_KEY_OFFSET > PLASMID_2MICRON
    keys = YJM789_ASSEMBLY.replicons
    assert len(keys) == 258
    assert (min(keys.values()), max(keys.values())) == (1001, 1258)
    assert keys["AAFW02000258.1"] == 1258


def test_an_assembly_states_its_accession_and_ncbi_assembly_name() -> None:
    """Both come from ``genbank_assembly``; CEN.PK's are the values its class pins."""
    assert (CENPK113_7D_ASSEMBLY.accession, CENPK113_7D_ASSEMBLY.assembly_name) == (
        CenPk1137DGenome.ANNOTATION_RELEASE,
        CenPk1137DGenome.GENOME_VERSION,
    )
    assert (YJM789_ASSEMBLY.accession, YJM789_ASSEMBLY.assembly_name) == (
        "GCA_000181435.1",
        "ASM18143v1",
    )


DEPOSITS = [
    # class, strain, accession, assembly name, replicons, a tag of the strain
    (
        YJM320Genome,
        "YJM320",
        "GCA_000975885.2",
        "Sc_YJM320_v1",
        18,
        "H754_YJM320A00001",
    ),
    (
        YJM326Genome,
        "YJM326",
        "GCA_000975915.3",
        "Sc_YJM326_v1",
        18,
        "H755_YJM326A00001",
    ),
    (
        YJM428Genome,
        "YJM428",
        "GCA_000975945.2",
        "Sc_YJM428_v1",
        18,
        "H756_YJM428A00001",
    ),
    (
        YJM470Genome,
        "YJM470",
        "GCA_000976095.2",
        "Sc_YJM470_v1",
        17,
        "H761_YJM470A00001",
    ),
    (
        YJM981Genome,
        "YJM981",
        "GCA_000976515.2",
        "Sc_YJM981_v1",
        18,
        "H775_YJM981A00001",
    ),
    (
        YJM1133Genome,
        "YJM1133",
        "GCA_000976695.3",
        "Sc_YJM1133_v1",
        18,
        "H781_YJM1133A00001",
    ),
    (YJM789Genome, "YJM789", "GCA_000181435.1", "ASM18143v1", 258, "SCY_0001"),
]


@pytest.mark.parametrize(
    ("genome_cls", "strain", "accession", "name", "replicons", "tag"),
    DEPOSITS,
    ids=[row[1] for row in DEPOSITS],
)
def test_a_bound_class_is_the_general_class_with_the_assemblys_own_table(
    genome_cls: type[NcbiYeastGenome],  # type: ignore[type-arg]  # any bound gene class
    strain: str,
    accession: str,
    name: str,
    replicons: int,
    tag: str,
) -> None:
    """Set, accession, version, members, replicon table, tag namespace, cache root."""
    assembly: NcbiYeastAssembly = genome_cls.ASSEMBLY
    assert issubclass(genome_cls, NcbiYeastGenome)
    assert genome_cls.__name__ == f"{strain}Genome"
    assert genome_cls.gene_class().__name__ == f"{strain}Gene"
    assert assembly.strain == strain
    assert genome_cls.ASSEMBLY_SET == assembly.assembly_set
    assert assembly.assembly_set == f"scerevisiae_{strain}_{name}"
    assert (genome_cls.ANNOTATION_RELEASE, genome_cls.GENOME_VERSION) == (
        accession,
        name,
    )
    files = genome_cls.release_files()
    assert files.model_dump() == {
        "dna_fasta": f"{accession}_{name}_genomic.fna.gz",
        "gff": f"{accession}_{name}_genomic.gff.gz",
        "protein_fasta": f"{accession}_{name}_protein.faa.gz",
        "cds_fasta": None,
    }
    assert len(assembly.replicons) == replicons
    assert len(set(assembly.replicons.values())) == replicons
    assert dict(genome_cls.gene_class().REPLICONS) == assembly.replicons
    assert re.fullmatch(assembly.locus_tag_pattern, tag)
    assert not re.fullmatch(assembly.locus_tag_pattern, "YAL001C")
    assert not re.fullmatch(assembly.locus_tag_pattern, "SCEN_A00120")
    defaults = {a.name: a.default for a in genome_cls.__attrs_attrs__ if a.init}
    assert defaults == {
        "genome_root": f"data/ncbi/{strain.lower()}",
        "overwrite": False,
    }
    assert pickle.loads(pickle.dumps(genome_cls)) is genome_cls
    gene_cls = genome_cls.gene_class()
    assert pickle.loads(pickle.dumps(gene_cls)) is gene_cls


def test_the_chromosome_level_tables_key_sixteen_chromosomes_and_the_organelles() -> (
    None
):
    """Six Duke strains: 16 chromosomes and the mitochondrion, and the 2-micron plasmid
    in every strain but YJM470, whose assembly has none.
    """
    for genome_cls, strain, *_ in DEPOSITS[:6]:
        keys = sorted(genome_cls.ASSEMBLY.replicons.values())
        expected = list(range(17)) + ([] if strain == "YJM470" else [PLASMID_2MICRON])
        assert keys == expected, strain


def test_the_registry_of_bound_classes_is_keyed_by_assembly_set() -> None:
    """CEN.PK113-7D, the seven 2026-12-08 sets and RM11-1a, each under its own id."""
    assert len(NCBI_YEAST_GENOMES) == 9
    assert NCBI_YEAST_GENOMES[RM11_1A_ASSEMBLY.assembly_set] is RM11_1aGenome
    assert NCBI_YEAST_GENOMES[SCEREVISIAE_CENPK113_7D] is CenPk1137DGenome
    assert {cls for cls, *_ in DEPOSITS} < set(NCBI_YEAST_GENOMES.values())
    assert all(cls.ASSEMBLY_SET == key for key, cls in NCBI_YEAST_GENOMES.items())


def test_the_factory_names_both_classes_from_the_stem() -> None:
    """A second binding of one assembly is a new pair of classes, not a shared one."""
    gene_cls, genome_cls = ncbi_yeast_classes(YJM789_ASSEMBLY, "Another")
    assert (gene_cls.__name__, genome_cls.__name__) == ("AnotherGene", "AnotherGenome")
    assert genome_cls.gene_class() is gene_cls
    assert genome_cls is not YJM789Genome
    assert gene_cls.seqid_to_chromosome("AAFW02000007.1") == 1007
    with pytest.raises(ValueError, match="is not one of the replicons"):
        gene_cls.seqid_to_chromosome("CP004417.2")


# --------------------------------------------------------------------------------------
# The deposited tier (data-gated)

DATA_ROOT = os.environ.get("DATA_ROOT", "")

TIER = [
    # class, genes, GenBank loci, pseudogenes, sequences, CDS (= proteins)
    (YJM320Genome, 8006, 8021, 15, 18, 5381),
    (YJM326Genome, 6642, 6656, 14, 18, 5400),
    (YJM428Genome, 6518, 6532, 14, 18, 5399),
    (YJM470Genome, 6910, 6925, 15, 17, 5381),
    (YJM981Genome, 7445, 7457, 12, 18, 5464),
    (YJM1133Genome, 6592, 6604, 12, 18, 5325),
    (YJM789Genome, 5902, 5903, 1, 258, 5902),
    # MEASURED 2026-12-10.
    (RM11_1aGenome, 5960, 5960, 0, 17, 5320),
]


@pytest.mark.data
@pytest.mark.parametrize(
    ("genome_cls", "genes", "loci", "pseudogenes", "sequences", "products"),
    TIER,
    ids=[row[0].ASSEMBLY.strain for row in TIER],
)
def test_a_deposited_set_reads_genbank_first_with_its_measured_counts(
    tmp_path: Path,
    genome_cls: type[NcbiYeastGenome],  # type: ignore[type-arg]  # any bound gene class
    genes: int,
    loci: int,
    pseudogenes: int,
    sequences: int,
    products: int,
) -> None:
    """MEASURED 2026-12-08: the replicon literal is the deposited report's, and the
    genome reads the GFF's gene rows (``gene_set``), the flat file's loci (genes plus
    pseudogenes), every sequence of the FASTA, and one protein per CDS, all in the
    strain's own locus-tag namespace and with no GO.
    """
    assembly: NcbiYeastAssembly = genome_cls.ASSEMBLY
    present = all(
        osp.isfile(osp.join(DATA_ROOT, "torchcell-genomes", s, "manifest.json"))
        for s in (assembly.assembly_set, GO_RELEASE_20260805)
    )
    if not present:
        pytest.skip(
            f"requires {assembly.assembly_set} under $DATA_ROOT/torchcell-genomes"
        )
    report = resolve(assembly.assembly_set, assembly.assembly_report_member)
    if genome_cls is YJM789Genome:
        placed = read_scaffold_report(report)
        assert set(placed) == set(assembly.replicons)
        assert set(placed.values()) == set(range(1, 17))
    elif genome_cls is RM11_1aGenome:
        assert read_unplaced_report(report) == assembly.replicons
    else:
        assert read_assembly_report(report) == assembly.replicons

    genome = genome_cls(genome_root=str(tmp_path), overwrite=True)
    assert len(genome.gene_set) == genes
    assert len(genome.genbank.loci) == loci
    assert len(genome.genbank.pseudogene_tags) == pseudogenes
    assert set(genome.gene_set) == set(genome.genbank.gene_tags)
    assert len(genome.fasta_dna) == sequences
    assert sorted(genome.chr_to_len) == sorted(assembly.replicons.values())
    assert (len(genome.fasta_cds), len(genome.fasta_protein)) == (products, products)
    pattern = re.compile(assembly.locus_tag_pattern)
    assert all(pattern.fullmatch(tag) for tag in genome.genbank.loci)
    assert genome.go_annotations == {}
    first = genome[sorted(genome.gene_set)[0]]
    assert first is not None
    assert first.chromosome == assembly.replicons[first.locus.replicon]
    assert first.go is None
