# tests/torchcell/sequence/genome/test_derived_annotation.py
# [[tests.torchcell.sequence.genome.test_derived_annotation]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/sequence/genome/test_derived_annotation.py
"""``torchcell.sequence.genome.derived_annotation`` on hand-built GFF3 and FASTA.

Hermetic: every sequence and coordinate is written here, and the one test that runs the
lift uses a stub executable in place of Liftoff and minimap2. Expected values are worked
out from the fixture in each docstring.

The fixture reference is one chromosome ``chrA`` of 60 bases holding two genes:

- ``G1`` on the plus strand, CDS 1..12 = ``ATGAAACCCTAA`` (M K P stop), Verified;
- ``G2`` on the minus strand, CDS 21..32 whose reverse complement is ``ATGGGGTTTTGA``
  (M G F stop), Dubious, with its one CDS row shared by two transcripts.
"""

from __future__ import annotations

import gzip
import json
import stat
from pathlib import Path

import pytest

from torchcell.sequence.genome import derived_annotation as d

REPO = Path(__file__).resolve().parents[4]

G1_CDS = "ATGAAACCCTAA"
G2_CDS = "ATGGGGTTTTGA"
G2_PLUS = "TCAAAACCCCAT"  # reverse complement of G2_CDS
REFERENCE = G1_CDS + "CCCCCCCC" + G2_PLUS + "C" * 28

REFERENCE_GFF = """##gff-version 3
chrA\tSGD\tgene\t1\t12\t.\t+\t.\tID=G1;Name=G1;Note=first%20gene
chrA\tSGD\tmRNA\t1\t12\t.\t+\t.\tID=G1_mRNA;Parent=G1
chrA\tSGD\tCDS\t1\t12\t.\t+\t0\tParent=G1_mRNA;Name=G1_CDS;orf_classification=Verified
chrA\tSGD\tgene\t21\t32\t.\t-\t.\tID=G2;Name=G2
chrA\tSGD\tmRNA\t21\t32\t.\t-\t.\tID=G2_id001;Parent=G2
chrA\tSGD\tmRNA\t19\t34\t.\t-\t.\tID=G2_id002;Parent=G2
chrA\tSGD\tCDS\t21\t32\t.\t-\t0\tParent=G2_id001,G2_id002;Name=G2_CDS;orf_classification=Dubious
chrA\tSGD\ttRNA_gene\t40\t45\t.\t+\t.\tID=T1
chrA\tSGD\ttRNA_gene\t40\t45\t.\t+\t.\tID=T1_child;Parent=T1
chrA\tSGD\tARS\t50\t55\t.\t.\t.\tID=ARS1
##FASTA
>chrA
"""


def _write(path: Path, text: str) -> Path:
    path.write_text(text)
    return path


@pytest.fixture
def reference_gff(tmp_path: Path) -> Path:
    """The fixture GFF with its sequence embedded after ``##FASTA``."""
    return _write(tmp_path / "ref.gff", REFERENCE_GFF + REFERENCE + "\n")


def test_parse_attributes_percent_decodes_values() -> None:
    """``Note=first%20gene`` is the string "first gene"; an empty part is skipped."""
    assert d.parse_attributes("ID=G1;Note=first%20gene;") == {
        "ID": "G1",
        "Note": "first gene",
    }


def test_read_gene_models_assigns_each_cds_once_and_stops_at_fasta(
    reference_gff: Path,
) -> None:
    """Three gene-level features; the shared CDS counts once.

    The ARS is not a gene type, and ``T1_child`` has a gene type but a ``Parent``, the
    shape SGD gives the second row of a blocked reading frame, so neither is a gene.
    """
    models = d.read_gene_models(reference_gff)
    assert sorted(models) == ["G1", "G2", "T1"]
    assert models["G1"].cds == ((1, 12),)
    assert models["G1"].orf_classification == "Verified"
    assert models["G1"].attributes["Note"] == "first gene"
    assert models["G2"].cds == ((21, 32),)
    assert models["G2"].strand == "-"
    assert models["G2"].orf_classification == "Dubious"
    assert models["T1"].cds == ()
    assert models["T1"].orf_classification is None


def test_read_gene_models_refuses_a_repeated_gene_id(tmp_path: Path) -> None:
    """Two gene rows with one ID cannot be keyed, so the read stops."""
    row = "chrA\tSGD\tgene\t1\t12\t.\t+\t.\tID=G1\n"
    path = _write(tmp_path / "dup.gff", row + row)
    with pytest.raises(ValueError, match="gene-level ID G1 is repeated"):
        d.read_gene_models(path)


def test_read_gene_models_refuses_a_row_without_nine_columns(tmp_path: Path) -> None:
    """A malformed row is an error, never a skipped line."""
    path = _write(tmp_path / "bad.gff", "chrA\tSGD\tgene\t1\t12\n")
    with pytest.raises(ValueError, match="GFF row with 5 columns"):
        d.read_gene_models(path)


def test_split_gff_with_fasta_and_read_sequences(
    reference_gff: Path, tmp_path: Path
) -> None:
    """The features half keeps every row; the sequence half reads back as chrA."""
    out_gff, out_fasta = tmp_path / "features.gff", tmp_path / "sequence.fa"
    d.split_gff_with_fasta(reference_gff, out_gff, out_fasta)
    assert "##FASTA" not in out_gff.read_text()
    assert len(d.read_gene_models(out_gff)) == 3
    assert d.read_sequences(out_fasta) == {"chrA": REFERENCE}


def test_split_refuses_a_gff_without_a_fasta_section(tmp_path: Path) -> None:
    """A GFF with no embedded sequence cannot supply the reference bases."""
    path = _write(tmp_path / "plain.gff", "##gff-version 3\n")
    with pytest.raises(ValueError, match="has no ##FASTA section"):
        d.split_gff_with_fasta(path, tmp_path / "a", tmp_path / "b")


def test_read_sequences_reads_gzip_and_refuses_a_repeat(tmp_path: Path) -> None:
    """The first header token is the key, lower case is upper-cased, a repeat raises."""
    zipped = tmp_path / "t.fa.gz"
    with gzip.open(zipped, "wt") as handle:
        handle.write(">s1 some description\nacgt\n")
    assert d.read_sequences(zipped) == {"s1": "ACGT"}
    repeat = _write(tmp_path / "r.fa", ">s1\nA\n>s1\nC\n")
    with pytest.raises(ValueError, match="sequence s1 is repeated"):
        d.read_sequences(repeat)


def test_cds_sequence_reverse_complements_the_minus_strand(reference_gff: Path) -> None:
    """G1 reads as written; G2 is the reverse complement of bases 21..32."""
    models = d.read_gene_models(reference_gff)
    sequences = {"chrA": REFERENCE}
    assert d.cds_sequence(models["G1"], sequences) == G1_CDS
    assert d.cds_sequence(models["G2"], sequences) == G2_CDS


@pytest.mark.parametrize(
    ("cds", "expected"),
    [
        ("ATGAAACCCTAA", (True, True, True, True)),
        ("ATGAAACCTAA", (False, True, False, True)),  # 11 bases: last codon is CCT
        ("TTGAAACCCTAA", (True, False, True, True)),  # TTG is not a nuclear start
        ("ATGAAACCCTTT", (True, True, False, True)),
        ("ATGTAACCCTAA", (True, True, True, False)),
        ("", (False, False, False, False)),
        ("ATG", (True, True, False, True)),  # one codon cannot also be the stop
    ],
)
def test_orf_status_reports_each_check(
    cds: str, expected: tuple[bool, bool, bool, bool]
) -> None:
    """Length, ATG start, stop codon, no internal stop; intact is all four."""
    status = d.orf_status(cds)
    assert (
        status.length_multiple_of_3,
        status.start_codon,
        status.stop_codon,
        status.no_internal_stop,
    ) == expected
    assert status.intact is all(expected)


def test_orf_status_uses_the_mitochondrial_table() -> None:
    """Table 3 starts at ATA and reads TGA as tryptophan, not a stop."""
    cds = "ATATGACCCTAA"
    assert d.orf_status(cds, d.MITO_TABLE).intact
    nuclear = d.orf_status(cds, d.NUCLEAR_TABLE)
    assert not nuclear.start_codon
    assert not nuclear.no_internal_stop
    assert d.translate(cds, d.MITO_TABLE) == "MWP"


def test_translate_drops_one_trailing_stop_and_partial_codons() -> None:
    """ATG AAA CCC TAA is MKP; two extra bases are ignored; an inner stop stays."""
    assert d.translate("ATGAAACCCTAA") == "MKP"
    assert d.translate("ATGAAACCCTAAGG") == "MKP"
    assert d.translate("ATGTAACCC") == "M*P"
    # MTT is ATT (Ile) or CTT (Leu): Biopython writes J, which is stored as X.
    assert d.translate("ATGMTTCCC") == "MXP"


def test_protein_identity_counts_identical_columns() -> None:
    """Equal is 1.0; one substitution in ten is 0.9; one deleted residue is 9/10."""
    reference = "MKPLLWAVRT"
    assert d.protein_identity(reference, reference) == 1.0
    assert d.protein_identity(reference, "MKPLLWAVRA") == pytest.approx(0.9)
    assert d.protein_identity(reference, "MKPLLWAVR") == pytest.approx(0.9)
    assert d.protein_identity(reference, "") == 0.0
    with pytest.raises(ValueError, match="residues outside BLOSUM62"):
        d.protein_identity("MK1", "MKP")


def _gene(
    gene_id: str,
    cds: tuple[tuple[int, int], ...],
    *,
    seqid: str = "chrA",
    strand: str = "+",
    feature_type: str = "gene",
    classification: str | None = "Verified",
    attributes: dict[str, str] | None = None,
    notes: tuple[str, ...] = (),
) -> d.GeneModel:
    return d.GeneModel(
        gene_id=gene_id,
        feature_type=feature_type,
        seqid=seqid,
        start=cds[0][0] if cds else 1,
        end=cds[-1][1] if cds else 1,
        strand=strand,  # type: ignore[arg-type]
        cds=cds,
        attributes=attributes or {},
        cds_notes=notes,
        orf_classification=classification,
    )


def test_liftover_stats_counts_placed_broken_and_unplaced(reference_gff: Path) -> None:
    """G1 lifts with one substitution (K to N), G2 is unplaced, T1 lifts.

    Target ``tgtA`` is ``GG`` + ``ATGAACCCCTAA``: G1 sits at 3..14, intact, protein MNP
    against MKP, identity 2/3. So verified is 1 lifted of 1 and intact, dubious is 0
    lifted and 1 unplaced, and the feature counts are 2 lifted and 1 unplaced of 3.
    """
    reference = d.read_gene_models(reference_gff)
    lifted = {
        "G1": _gene(
            "G1", ((3, 14),), seqid="tgtA", attributes={"low_identity": "True"}
        ),
        "T1": _gene(
            "T1", (), seqid="tgtA", feature_type="tRNA_gene", classification=None
        ),
    }
    stats = d.liftover_stats(
        reference, {"chrA": REFERENCE}, lifted, {"tgtA": "GGATGAACCCCTAA"}
    )
    assert stats.target_sequences == 1
    assert stats.target_base_pairs == 14
    assert stats.reference_features == {"gene": 2, "tRNA_gene": 1}
    assert stats.lifted_features == {"gene": 1, "tRNA_gene": 1}
    assert stats.unplaced_features == {"gene": 1}
    assert stats.low_identity == 1
    assert stats.partial_mapping == 0
    verified = stats.orfs["nuclear_verified"]
    assert (verified.reference_orfs, verified.reference_intact) == (1, 1)
    assert (verified.lifted, verified.unplaced, verified.intact) == (1, 0, 1)
    assert verified.protein_identical == 0
    assert verified.protein_identity_median == pytest.approx(2 / 3)
    dubious = stats.orfs["nuclear_dubious"]
    assert (dubious.lifted, dubious.unplaced, dubious.intact) == (0, 1, 0)
    assert dubious.protein_identity_median is None
    assert stats.orfs["nuclear_all"].reference_orfs == 2
    assert stats.orfs["mitochondrial"].reference_orfs == 0


def test_liftover_stats_counts_a_broken_frame(reference_gff: Path) -> None:
    """A lifted G1 one base short fails length and stop, and is not intact."""
    reference = {"G1": d.read_gene_models(reference_gff)["G1"]}
    lifted = {"G1": _gene("G1", ((1, 11),), seqid="tgtA")}
    stats = d.liftover_stats(
        reference, {"chrA": REFERENCE}, lifted, {"tgtA": "ATGAAACCTAA"}
    )
    verified = stats.orfs["nuclear_verified"]
    assert (verified.lifted, verified.intact) == (1, 0)
    assert (verified.not_multiple_of_3, verified.bad_stop) == (1, 1)
    assert (verified.bad_start, verified.internal_stop) == (0, 0)


def test_liftover_stats_refuses_a_lifted_id_the_reference_lacks(
    reference_gff: Path,
) -> None:
    """Liftoff keeps reference IDs, so an unknown lifted ID is a wrong pairing."""
    with pytest.raises(ValueError, match="lifted IDs absent from the reference"):
        d.liftover_stats(
            d.read_gene_models(reference_gff),
            {"chrA": REFERENCE},
            {"G9": _gene("G9", ((1, 12),))},
            {"chrA": REFERENCE},
        )


def test_native_names_and_ambiguity() -> None:
    """Yue names sit in Name; Duke names in the CDS note; a doubled name is dropped."""
    yue = _gene("SK1_01G00010", ((1, 12),), attributes={"Name": "YHR216W"})
    yue_pair = _gene("SK1_01G00020", ((1, 12),), attributes={"Name": "YHR214W/YAR066W"})
    yue_symbol = _gene("SK1_01G00015", ((1, 12),), attributes={"Name": "BIO6"})
    assert d.yue2017_s288c_name(yue) == "YHR216W"
    assert d.yue2017_s288c_name(yue_pair) is None
    assert d.yue2017_s288c_name(yue_symbol) is None
    duke = _gene("gene-H775_1", ((1, 12),), notes=("corresponds to s288c YAL062W",))
    assert d.ncbi_s288c_name(duke) == "YAL062W"
    assert d.ncbi_s288c_name(_gene("gene-H775_2", ((1, 12),))) is None
    twin = _gene("SK1_01G00030", ((20, 31),), attributes={"Name": "YHR216W"})
    named, ambiguous = d.native_by_s288c_name(
        {"a": yue, "b": twin, "c": yue_symbol}, d.yue2017_s288c_name
    )
    assert named == {}
    assert ambiguous == 1


def test_coordinate_agreement_partitions_the_shared_genes() -> None:
    """Five shared genes, one in each class, plus one native-only and one lifted-only.

    Plus-strand genes, so the stop end is the last base. ``YAL001C`` matches exactly;
    ``YAL002W`` has the same first and last base but two native segments; ``YAL003W``
    shares only its stop; ``YAL004W`` overlaps with neither end shared; ``YAL005C`` is
    on another sequence. ``YAL007C`` is native only and ``YAL008W`` lifted only.
    """
    lifted = {
        "YAL001C": _gene("YAL001C", ((1, 12),)),
        "YAL002W": _gene("YAL002W", ((20, 40),)),
        "YAL003W": _gene("YAL003W", ((50, 70),)),
        "YAL004W": _gene("YAL004W", ((80, 100),)),
        "YAL005C": _gene("YAL005C", ((110, 130),)),
        "YAL008W": _gene("YAL008W", ((200, 211),), classification="Dubious"),
        "T1": _gene("T1", (), feature_type="tRNA_gene", classification=None),
    }
    native = {
        "YAL001C": _gene("n1", ((1, 12),), seqid="native_chrA"),
        "YAL002W": _gene("n2", ((20, 25), (30, 40)), seqid="native_chrA"),
        "YAL003W": _gene("n3", ((56, 70),), seqid="native_chrA"),
        "YAL004W": _gene("n4", ((83, 97),), seqid="native_chrA"),
        "YAL005C": _gene("n5", ((110, 130),), seqid="chrB"),
        "YAL007C": _gene("n7", ((300, 311),), seqid="native_chrA"),
    }
    agreement = d.coordinate_agreement(
        lifted, native, 2, {"YAL001C", "YAL003W"}, {"native_chrA": "chrA"}
    )
    assert agreement.native_named == 6
    assert agreement.native_ambiguous_names == 2
    assert agreement.both == 5
    assert agreement.exact_cds == 1
    assert agreement.same_span == 1
    assert agreement.same_stop == 1
    assert agreement.overlap_other == 1
    assert agreement.different_locus == 1
    assert agreement.both_lifted_intact == 2
    assert agreement.exact_cds_lifted_intact == 1
    assert agreement.native_only == 1
    assert agreement.lifted_only == {"Dubious": 1}


def test_intact_orf_ids_checks_mitochondrial_genes_under_table_3() -> None:
    """``ATATGACCCTAA`` is intact only when its gene is named mitochondrial."""
    lifted = {"Q0045": _gene("Q0045", ((1, 12),)), "G1": _gene("G1", ((13, 24),))}
    sequences = {"chrA": "ATATGACCCTAA" + G1_CDS}
    assert d.intact_orf_ids(lifted, sequences, {"Q0045"}) == {"Q0045", "G1"}
    assert d.intact_orf_ids(lifted, sequences, set()) == {"G1"}


def test_the_ty_genes_are_not_lifted() -> None:
    """Ty genes sit in S288C-specific insertions, so their type is not in the lift."""
    assert "transposable_element_gene" not in d.SGD_GENE_LEVEL_TYPES
    assert d.SGD_GENE_LEVEL_TYPES[0] == "gene"
    assert len(d.SGD_GENE_LEVEL_TYPES) == 9


def test_liftoff_arguments_are_the_defaults_plus_the_type_list() -> None:
    """No coverage, identity, flank or copies flag: every one is Liftoff's default."""
    common = {
        "reference_gff": "reference.gff",
        "reference_fasta": "reference.fa",
        "target_fasta": "target.fa",
        "types_file": "feature_types.txt",
        "output": "lifted.gff",
        "unplaced": "unplaced_features.txt",
        "intermediate_dir": "intermediate_files",
        "threads": 4,
    }
    expected = [
        "-g",
        "reference.gff",
        "-o",
        "lifted.gff",
        "-u",
        "unplaced_features.txt",
        "-dir",
        "intermediate_files",
        "-f",
        "feature_types.txt",
        "-p",
        "4",
    ]
    assert d.liftoff_arguments(polish=False, **common) == [  # type: ignore[arg-type]
        *expected,
        "target.fa",
        "reference.fa",
    ]
    assert d.liftoff_arguments(polish=True, **common) == [  # type: ignore[arg-type]
        *expected,
        "-polish",
        "target.fa",
        "reference.fa",
    ]


LIFTOFF_OUTPUT = """##gff-version 3
# Liftoff v1.6.3
# /abs/path/liftoff -g reference.gff target.fa reference.fa
tgtA\tLiftoff\tgene\t3\t14\t.\t+\t.\tID=G1;coverage=1.0
tgtA\tLiftoff\tCDS\t3\t14\t.\t+\t.\tID=CDS_1;Parent=G1
"""


def test_write_derived_gff_labels_the_file_and_is_byte_stable(tmp_path: Path) -> None:
    """Header block first, Liftoff's comments gone, source column rewritten."""
    source = _write(tmp_path / "lifted.gff", LIFTOFF_OUTPUT)
    first, second = tmp_path / "a.gff3.gz", tmp_path / "b.gff3.gz"
    header = {"method": "liftover", "tool": "Liftoff v1.6.3"}
    assert d.write_derived_gff(source, first, header) == 2
    d.write_derived_gff(source, second, header)
    assert first.read_bytes() == second.read_bytes()
    lines = gzip.open(first, "rt").read().splitlines()
    assert lines[:5] == [
        "##gff-version 3",
        "#!derived-annotation true",
        f"#!derived-annotation-warning {d.DERIVED_WARNING}",
        "#!derived-annotation-method liftover",
        "#!derived-annotation-tool Liftoff v1.6.3",
    ]
    assert lines[5].split("\t")[:3] == ["tgtA", "Liftoff_derived", "gene"]
    assert not any("/abs/path" in line for line in lines)
    assert d.is_derived_gff(first)
    assert not d.is_derived_gff(source)
    assert d.read_gene_models(first)["G1"].cds == ((3, 14),)


def test_write_derived_gff_refuses_an_empty_lift(tmp_path: Path) -> None:
    """A Liftoff output with no feature row is a failed lift, not an empty annotation."""
    source = _write(tmp_path / "lifted.gff", "##gff-version 3\n# Liftoff v1.6.3\n")
    with pytest.raises(ValueError, match="holds no feature rows"):
        d.write_derived_gff(source, tmp_path / "out.gff3.gz", {})


def _stub(path: Path, body: str) -> Path:
    path.write_text("#!/bin/bash\n" + body)
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return path


def test_lift_runs_the_tool_in_a_new_directory_and_checks_the_unplaced_list(
    reference_gff: Path, tmp_path: Path
) -> None:
    """A stub Liftoff places G1 and T1 and lists G2; the result names its files.

    The stub prints a version for ``--version`` and otherwise writes ``lifted.gff`` and
    ``unplaced_features.txt`` into the directory it is run in, which is the new work
    directory. A second run into the same directory is refused, and a stub whose
    unplaced list disagrees with its GFF stops the run.
    """
    target = _write(tmp_path / "target.fa", ">tgtA\nGGATGAACCCCTAA\n")
    lifted = (
        "tgtA\\tLiftoff\\tgene\\t3\\t14\\t.\\t+\\t.\\tID=G1\\n"
        "tgtA\\tLiftoff\\ttRNA_gene\\t1\\t2\\t.\\t+\\t.\\tID=T1\\n"
    )
    body = (
        'if [ "$1" = "--version" ]; then echo v9.9.9; exit 0; fi\n'
        f"printf '{lifted}' > lifted.gff\n"
        "echo {unplaced} > unplaced_features.txt\n"
        'echo "$PYTHONHASHSEED" > hash_seed.txt\n'
    )
    liftoff = _stub(tmp_path / "liftoff", body.format(unplaced="G2"))
    minimap2 = _stub(tmp_path / "minimap2", "echo 2.99\n")
    work = tmp_path / "work"
    result = d.lift_sgd_annotation(
        sgd_gff=reference_gff,
        target_fastas=[target],
        work=work,
        liftoff=liftoff,
        minimap2=minimap2,
        threads=2,
    )
    assert (result.tool_version, result.aligner_version) == ("v9.9.9", "2.99")
    assert result.output == work / "lifted.gff"
    assert result.environment == {"PYTHONHASHSEED": "0"}
    assert (work / "hash_seed.txt").read_text().strip() == "0"
    assert result.arguments[-2:] == ["target.fa", "reference.fa"]
    assert (work / "feature_types.txt").read_text().splitlines() == list(
        d.SGD_GENE_LEVEL_TYPES
    )
    assert d.read_sequences(result.target_fasta) == {"tgtA": "GGATGAACCCCTAA"}
    assert d.read_sequences(result.reference_fasta) == {"chrA": REFERENCE}
    with pytest.raises(FileExistsError):
        d.lift_sgd_annotation(
            sgd_gff=reference_gff,
            target_fastas=[target],
            work=work,
            liftoff=liftoff,
            minimap2=minimap2,
            threads=2,
        )
    wrong = _stub(tmp_path / "liftoff_wrong", body.format(unplaced="G1"))
    with pytest.raises(RuntimeError, match="lists 1 unplaced features"):
        d.lift_sgd_annotation(
            sgd_gff=reference_gff,
            target_fastas=[target],
            work=tmp_path / "work2",
            liftoff=wrong,
            minimap2=minimap2,
            threads=2,
        )


def test_the_validation_literal_is_what_the_tracked_study_measured() -> None:
    """LIFTOFF_VALIDATION is re-read from job 8927's tracked results, default arm."""
    study = json.loads((REPO / d.VALIDATION_RECORD).read_text())
    assert d.method_validation(study) == d.LIFTOFF_VALIDATION
    assert d.LIFTOFF_VALIDATION.exact_cds_fraction_min == 5110 / 5369
    assert d.LIFTOFF_VALIDATION.exact_cds_fraction_max == 5417 / 5454
    assert d.method_validation(study, arm="polish").mitochondrial_intact_min == 12


def _record_with_mito(lifted: int, intact: int) -> d.DerivedAnnotationRecord:
    """A derivation record whose only statistic read is the mitochondrial stratum."""
    stratum = d.OrfStats(
        reference_orfs=28,
        reference_intact=28,
        lifted=lifted,
        unplaced=28 - lifted,
        intact=intact,
        not_multiple_of_3=0,
        bad_start=0,
        bad_stop=0,
        internal_stop=0,
        protein_identical=0,
        protein_identity_ge_99=0,
        protein_identity_ge_95=0,
        protein_identity_median=None,
        protein_identity_mean=None,
        protein_identity_min=None,
    )
    stats = d.LiftoverStats(
        target_sequences=1,
        target_base_pairs=1,
        reference_features={},
        lifted_features={},
        unplaced_features={},
        partial_mapping=0,
        low_identity=0,
        orfs={"mitochondrial": stratum},
    )
    sha = "0" * 64
    return d.DerivedAnnotationRecord(
        tool="Liftoff",
        tool_version="v1.6.3",
        aligner="minimap2",
        aligner_version="2.31-r1302",
        arguments=[],
        environment={"PYTHONHASHSEED": "0"},
        feature_types=["gene"],
        source_assembly_set="sgd",
        source_annotation="a.gff",
        source_annotation_sha256=sha,
        source_sequence="a.gff",
        target_sequence="t.fa",
        target_sequence_sha256=sha,
        output="o.gff3.gz",
        output_sha256=sha,
        unplaced_output="u.txt",
        unplaced_output_sha256=sha,
        slurm_job_id="8928",
        created_at="2026-12-09",
        stats=stats,
        validation=d.VALIDATION_RECORD,
    )


def test_the_mitochondrial_caveat_is_always_stated_with_this_assemblys_count() -> None:
    """The method's 13 to 15 first; then 27 of 28 here, or none placed (YPS606)."""
    method, here = d.mitochondrial_caveats(_record_with_mito(28, 27))
    assert method == (
        "mitochondrial gene models are not usable as they stand: on 4 assemblies "
        "with their own annotation (job 8927) only 13 to 15 of the 26 to 28 "
        "mitochondrial ORFs that lifted were intact"
    )
    assert here == (
        "27 of the 28 mitochondrial ORFs placed on this assembly (of 28) are intact "
        "reading frames, which is not a check of the gene models"
    )
    assert d.mitochondrial_caveats(_record_with_mito(0, 0))[1] == (
        "no mitochondrial ORF was placed on this assembly (0 of 28)"
    )
