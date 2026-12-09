# tests/torchcell/datasets/scerevisiae/test_brettner2024
# [[tests.torchcell.datasets.scerevisiae.test_brettner2024]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/datasets/scerevisiae/test_brettner2024
"""Brettner 2024 loader: the readers, the hold-out rules, the build and the ledger.

The fast tests build a miniature release in the real files' formats
(``_brettner2024_release``). The ``data``-marked tests read the raw and library mirrors
and assert the release's exact counts and named barcode combinations.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import os
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
from pydantic import ValidationError

from tests.torchcell.datasets.scerevisiae import _brettner2024_release as rel
from torchcell.datamodels.media import SC
from torchcell.datamodels.schema import (
    EndpointRule,
    PreCultureSource,
    SplitSeqExpressionExperiment,
    SplitSeqExpressionExperimentReference,
)
from torchcell.datasets.scerevisiae import brettner2024 as b
from torchcell.sequence.genome.registry import SGD_S288C_R64
from torchcell.verification.sourced import ProvenanceGapReason


# --------------------------------------------------------------------------- #
# Pins and constants
# --------------------------------------------------------------------------- #
def test_the_release_pins_are_the_four_mirror_files() -> None:
    assert b.CITATION_KEY == "brettnerUltraHighthroughputMassively2024"
    assert list(b.RAW_FILES) == [
        "GSE251966_RAW.tar",
        "Brettner.et.al.2023.Analysis.txt",
        "Round1_barcodes_new5.txt",
        "yea3927-sup-0002-supplementary_table_2.xlsx",
    ]
    assert set(b.RAW_RELPATHS) == set(b.RAW_FILES)
    assert b.RAW_RELPATHS[b.TAR_NAME] == "data/GSE251966_RAW.tar"
    assert b.RAW_RELPATHS[b.SCRIPT_NAME].startswith("data/osf_xh8s3/")
    assert all(len(sha) == 64 for sha in b.RAW_FILES.values())
    assert list(b.LIBRARY_STEMS) == [
        "exp1s1",
        "exp1s2",
        "exp1s3",
        "exp2s1",
        "exp2s2",
        "exp3s1",
        "exp3s2",
    ]
    assert b.GrowthCurveSplitSeqBrettner2024Dataset.organism.value == "scerevisiae"
    assert b.MEASUREMENT_TYPE == "splitseq_umi_count"
    assert {v.provenance.citation_key for v in b.SOURCED.values()} == {b.CITATION_KEY}
    assert {v.provenance.source_uri for v in b.SOURCED.values()} == {
        b.PAPER_MD,
        b.SCRIPT_REL,
        b.TABLE_2_REL,
    }


# --------------------------------------------------------------------------- #
# Round-1 primers
# --------------------------------------------------------------------------- #
def test_read_round1_primers_reads_96_primers_and_their_rt_wells(
    tmp_path: Path,
) -> None:
    primers = b.read_round1_primers(rel.write_table_2(tmp_path / "t2.xlsx"))
    assert len(primers) == 96
    assert [p.well for p in primers] == b.plate_wells()
    assert primers[0] == b.Round1Primer(
        well="A1", primer_type="dt(15)VN", name="Round1_01", barcode=rel.ROUND1[0]
    )
    assert (primers[0].rt_well, primers[47].rt_well) == ("A1", "D12")
    assert primers[48].primer_type == "random hexamer"
    assert (primers[48].well, primers[48].rt_well) == ("E1", "A1")
    assert (primers[95].well, primers[95].rt_well) == ("H12", "D12")
    assert sorted({p.rt_well for p in primers}) == sorted(b.plate_wells()[:48])
    by_barcode = b.round1_by_barcode(primers, list(rel.ROUND1))
    assert by_barcode[rel.ROUND1[50]].well == "E3"


def _edited(index: int, column: int, value: str) -> list[list[str | None]]:
    rows = rel.table_2_rows()
    rows[index][column] = value
    return rows


@pytest.mark.parametrize(
    ("rows", "sheet", "message"),
    [
        (None, "Round 1", "has no sheet 'Round 1 RT Barcodes'"),
        (_edited(0, 0, "Well"), b.ROUND1_SHEET, "round-1 sheet header is"),
        (_edited(98, 0, "another note"), b.ROUND1_SHEET, "not the mix note"),
        (_edited(1, 3, "ACGT"), b.ROUND1_SHEET, "Round1_01: unreadable primer"),
        (_edited(2, 0, "A3"), b.ROUND1_SHEET, "Round1_02: A3 dt"),
        (_edited(50, 1, "dt(15)VN"), b.ROUND1_SHEET, "Round1_50: E2 dt"),
        (
            _edited(1, 3, rel.sequence("E1")),
            b.ROUND1_SHEET,
            "is not the dt\\(15\\)VN primer of position A1",
        ),
        (
            _edited(2, 3, rel.sequence("A1")),
            b.ROUND1_SHEET,
            "two round-1 primers carry the same barcode",
        ),
    ],
)
def test_read_round1_primers_refuses_a_sheet_it_was_not_written_against(
    tmp_path: Path, rows: list[list[str | None]] | None, sheet: str, message: str
) -> None:
    path = rel.write_table_2(tmp_path / "t2.xlsx", rows, sheet)
    with pytest.raises(b.ReleaseShapeError, match=message):
        b.read_round1_primers(path)


def test_the_whitelist_must_be_table_2_in_order(tmp_path: Path) -> None:
    primers = b.read_round1_primers(rel.write_table_2(tmp_path / "t2.xlsx"))
    whitelist = tmp_path / "wl.txt"
    whitelist.write_text("\n".join(rel.ROUND1))
    assert b.read_whitelist(whitelist) == rel.ROUND1
    swapped = [rel.ROUND1[1], rel.ROUND1[0], *rel.ROUND1[2:]]
    with pytest.raises(b.ReleaseShapeError, match="are not the STARsolo round-1"):
        b.round1_by_barcode(primers, swapped)


def test_round1_barcode_is_the_third_part() -> None:
    assert b.round1_barcode("AAACATCG_AAACATCG_AAACGATA") == "AAACGATA"
    with pytest.raises(b.ReleaseShapeError, match="is not three joined barcodes"):
        b.round1_barcode("AAACATCG_AAACGATA")


# --------------------------------------------------------------------------- #
# Samples
# --------------------------------------------------------------------------- #
def test_read_samples_parses_wells_hours_and_celltypes(tmp_path: Path) -> None:
    script = tmp_path / "analysis.txt"
    script.write_text(rel.script_text())
    samples = b.read_samples(script)
    assert list(samples) == ["s1", "s2", "s3", "s4", "s17"]
    assert samples["s1"] == b.Sample(
        name="s1", wells=("A1", "A2"), hours=17.0, celltype="s288c"
    )
    assert (samples["s1"].strain, samples["s2"].strain) == ("S288C", "BY4741")
    assert samples["s4"].wells == ("A6",) and samples["s4"].hours == 23.0
    assert samples["s17"].celltype == "WT" and samples["s17"].strain is None


def _without(prefix: str) -> list[str]:
    return [line for line in rel.sample_lines() if not line.startswith(prefix)]


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("# nothing here\n", "has no #exp3 block"),
        (rel.script_text(_without("s3$hour")), "lacks its wells, hour or celltype"),
        ("#exp3\nx <- 1\n", "lacks its wells, hour or celltype"),
        (
            rel.script_text(
                [line.replace("== 'A5'", "== 'A1'") for line in rel.sample_lines()]
            ),
            "given to two samples",
        ),
        (
            rel.script_text(
                [
                    line.replace("'23 hours'", "'25 hours'")
                    for line in rel.sample_lines()
                ]
            ),
            "blocks state different samples",
        ),
    ],
)
def test_read_samples_refuses_a_block_it_cannot_read(
    tmp_path: Path, text: str, message: str
) -> None:
    script = tmp_path / "analysis.txt"
    script.write_text(text)
    with pytest.raises(b.ReleaseShapeError, match=message):
        b.read_samples(script)


# --------------------------------------------------------------------------- #
# Hold-out rules
# --------------------------------------------------------------------------- #
def test_classify_stores_only_a_described_strain_in_its_own_well() -> None:
    s1 = b.Sample(name="s1", wells=("A1",), hours=17.0, celltype="s288c")
    s17 = b.Sample(name="s17", wells=("C9",), hours=21.0, celltype="WT")
    wells = {"A1": s1, "C9": s17}
    assert b.experiment_of("exp3s2") == "exp3"
    assert b.classify("exp3s1", "A1", wells) == (None, s1)
    assert b.classify("exp3s1", "C9", wells) == ("exp3_strain_not_described", None)
    assert b.classify("exp3s1", "D12", wells) == ("exp3_well_without_sample", None)
    assert b.classify("exp1s2", "A1", wells) == ("exp1_two_species_per_well", None)
    assert b.classify("exp2s1", "B12", wells) == ("exp2_two_species_per_well", None)
    assert b.classify("exp2s1", "C1", wells) == ("exp2_two_strains_per_well", None)


def test_every_hold_out_rule_states_a_reason_and_quoted_evidence() -> None:
    assert list(b.HOLD_OUT_RULES) == list(rel.HELD_OUT)
    for code, rule in b.HOLD_OUT_RULES.items():
        assert rule.code == code and code.startswith(rule.experiment)
        assert "constitution principle 2" in rule.reason
        assert rule.evidence
        for value in rule.evidence:
            assert value.quote
            assert value.provenance.sha256 in {b.PAPER_MD_SHA256, b.SCRIPT_SHA256}


# --------------------------------------------------------------------------- #
# Strains and culture
# --------------------------------------------------------------------------- #
def test_the_two_backgrounds_are_diploid_s288c_and_haploid_by4741() -> None:
    s288c = b.strain_background("S288C")
    assert (s288c.name, s288c.ploidy, s288c.alleles) == ("S288C", "diploid", [])
    assert s288c.mating_type is None
    assert [(g.field, g.reason) for g in s288c.provenance_gaps] == [
        ("mating_type", ProvenanceGapReason.not_reported_by_primary)
    ]
    assert s288c.provenance is not None
    assert s288c.provenance[0].quote == b.STRAINS_QUOTE
    by4741 = b.strain_background("BY4741")
    assert (by4741.name, by4741.ploidy) == ("BY4741", "haploid")
    assert sorted(a.allele_name for a in by4741.alleles) == [
        "his3Δ1",
        "leu2Δ0",
        "met15Δ0",
        "ura3Δ0",
    ]
    assert {g.reason for g in by4741.provenance_gaps} == {
        ProvenanceGapReason.deferred_pending_source_review
    }
    for strain, ploidy in (("S288C", "diploid"), ("BY4741", "haploid")):
        genome = b.reference_genome(strain)
        assert (genome.strain, genome.ploidy) == (strain, ploidy)
        assert genome.assembly_set == SGD_S288C_R64
        assert genome.species == "Saccharomyces cerevisiae"
    with pytest.raises(KeyError, match="is not a stored strain"):
        b.strain_background("SC5314")


def test_the_culture_states_what_the_methods_state_and_gaps_the_rest() -> None:
    environment = b.sample_environment(19.0)
    assert environment.duration_hours == 19.0
    assert environment.temperature is None and environment.aerobicity is None
    assert [(g.field, g.reason) for g in environment.provenance_gaps] == [
        ("temperature", ProvenanceGapReason.not_reported_by_primary),
        ("aerobicity", ProvenanceGapReason.not_reported_by_primary),
    ]
    assert environment.perturbations == []
    medium = environment.media
    assert medium.name == "Synthetic Complete (Sunrise) plus 2% glucose media (SCD)"
    assert medium.components == SC.components
    assert (medium.state, medium.base_medium) == ("liquid", "SC")
    assert medium.provenance[-1].quote == b.MEDIUM_QUOTE
    fmt = environment.culture_format
    assert fmt is not None
    assert (fmt.working_volume_ul, fmt.inoculum_cells) == (50_000.0, 15_000.0)
    assert fmt.endpoint is EndpointRule.fixed_duration
    pre = environment.pre_culture
    assert pre is not None and pre.source is PreCultureSource.overnight_culture
    assert pre.duration_hours == 24.0
    assert pre.temperature is not None and pre.temperature.value == 30.0
    assert b.wild_type_genotype().perturbations == []
    assert b.publication().doi == "10.1002/yea.3927"
    with pytest.raises(ValueError, match="is not a growth-curve sampling time"):
        b.sample_environment(25.0)


# --------------------------------------------------------------------------- #
# The matrices
# --------------------------------------------------------------------------- #
def test_read_library_reads_one_sublibrary_out_of_the_tar(tmp_path: Path) -> None:
    tar = rel.write_tar(tmp_path / "geo.tar")
    library = b.read_library(tar, "exp3s1")
    assert library.name == "exp3s1"
    assert library.features == rel.FEATURES_EXP3
    assert len(library.barcodes) == 7
    assert library.columns.tolist() == [0, 1, 2, 3, 4, 5]
    assert library.starts.tolist() == [0, 3, 6, 7, 9, 10, 11]
    assert library.universe_sha256 == rel.UNIVERSE_SHA256
    assert b.column_total(library, 0) == 3.0
    assert b.column_total(library, 3) == 1.0285714
    mixed = b.read_library(tar, "exp1s3")
    assert mixed.features == rel.FEATURES_MIXED
    assert (len(mixed.barcodes), mixed.columns.tolist()) == (2, [0])


def _matrix(lines: list[str]) -> bytes:
    return gzip.compress("\n".join([*lines, ""]).encode())


_STEM = b.LIBRARY_STEMS["exp3s2"]
_BANNER = b.MATRIX_HEADERS[0]


@pytest.mark.parametrize(
    ("member", "data", "message"),
    [
        (
            _STEM + b.MATRIX_SUFFIX,
            _matrix(["%%MatrixMarket matrix array real general", "%", "5 2 0"]),
            "exp3s2: matrix header is",
        ),
        (
            _STEM + b.MATRIX_SUFFIX,
            _matrix([_BANNER, "%", "4 2 1", "1 1 1"]),
            "matrix is 4 x 2, the lists hold 5 features and 2 barcodes",
        ),
        (
            _STEM + b.FEATURES_SUFFIX,
            gzip.compress(b"A\tA\nA\tA\nB\tB\nC\tC\nD\tD\n"),
            "a feature or a barcode repeats",
        ),
        (
            _STEM + b.MATRIX_SUFFIX,
            _matrix([_BANNER, "%", "5 2 3", "1 1 1", "2 2 1"]),
            "2 entries, the header states 3",
        ),
        (
            _STEM + b.MATRIX_SUFFIX,
            _matrix([_BANNER, "%", "5 2 2", "1 1 1", "1 1 2"]),
            "a \\(feature, barcode\\) entry repeats",
        ),
        (
            _STEM + b.MATRIX_SUFFIX,
            _matrix([_BANNER, "%", "5 2 2", "1 1 1", "2 2 0"]),
            "out of range or not positive",
        ),
        (
            _STEM + b.MATRIX_SUFFIX,
            _matrix([_BANNER, "%", "5 2 1", "6 1 1"]),
            "out of range or not positive",
        ),
    ],
)
def test_read_library_refuses_a_malformed_member(
    tmp_path: Path, member: str, data: bytes, message: str
) -> None:
    tar = rel.write_tar(tmp_path / "geo.tar", {member: data})
    with pytest.raises(b.ReleaseShapeError, match=message):
        b.read_library(tar, "exp3s2")


def test_read_library_takes_the_integer_banner_and_unsorted_entries(
    tmp_path: Path,
) -> None:
    lines = [b.MATRIX_HEADERS[1], "%", "5 2 3", "2 2 0.5", "5 1 2", "2 1 1"]
    tar = rel.write_tar(tmp_path / "geo.tar", {_STEM + b.MATRIX_SUFFIX: _matrix(lines)})
    library = b.read_library(tar, "exp3s2")
    assert library.rows.tolist() == [1, 4, 1]
    assert library.values.tolist() == [1.0, 2.0, 0.5]
    assert library.starts.tolist() == [0, 2, 3]


# --------------------------------------------------------------------------- #
# Phenotypes
# --------------------------------------------------------------------------- #
def test_a_phenotype_is_one_combination_or_a_pool(tmp_path: Path) -> None:
    tar = rel.write_tar(tmp_path / "geo.tar")
    primers = {
        p.well: p
        for p in b.read_round1_primers(rel.write_table_2(tmp_path / "t2.xlsx"))
    }
    first = b.read_library(tar, "exp3s1")
    second = b.read_library(tar, "exp3s2")
    one = b.combination_phenotype(first, 1, primers["E1"])
    assert dict(one.splitseq_umi_count) == {
        "RDN25-1": 0.25,
        "RDN25-2": 0.25,
        "tK(CUU)C": 1.0,
    }
    assert (one.total_umis, one.n_barcodes, one.n_features) == (1.5, 1, 5)
    assert one.barcodes == [rel.combo("E1")]
    assert (one.round1_primer_wells, one.round1_primer_types, one.rt_wells) == (
        ["E1"],
        ["random hexamer"],
        ["A1"],
    )
    assert one.measurement_type == "splitseq_umi_count"
    pool = b.pooled_phenotype(
        [
            (first, [(0, primers["A1"]), (1, primers["E1"])]),
            (second, [(0, primers["E3"])]),
        ]
    )
    assert dict(pool.splitseq_umi_count) == {
        "RDN25-1": 0.75,
        "RDN25-2": 0.75,
        "YAL001C": 2.0,
        "YBR002W": 1.0,
        "tK(CUU)C": 3.0,
    }
    assert (pool.total_umis, pool.n_barcodes) == (7.5, 3)
    assert pool.library_barcode_counts == {"exp3s1": 2, "exp3s2": 1}
    assert [
        getattr(pool, name)
        for name in (
            "barcodes",
            "barcode_libraries",
            "barcode_total_umis",
            "round1_primer_wells",
            "round1_primer_types",
            "rt_wells",
        )
    ] == [None] * 6
    only_first = b.pooled_phenotype(
        [(first, [(2, primers["A3"]), (3, primers["A5"])]), (second, [])]
    )
    assert only_first.library_barcode_counts == {"exp3s1": 2}
    assert (only_first.n_barcodes, only_first.total_umis) == (2, 5.0285714)
    with pytest.raises(b.ReleaseShapeError, match="do not share a feature list"):
        b.pooled_phenotype(
            [(first, [(0, primers["A1"])]), (b.read_library(tar, "exp1s1"), [])]
        )


# --------------------------------------------------------------------------- #
# The build on the miniature
# --------------------------------------------------------------------------- #
@pytest.fixture
def built(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> b.GrowthCurveSplitSeqBrettner2024Dataset:
    root = rel.install(tmp_path, monkeypatch)
    return b.GrowthCurveSplitSeqBrettner2024Dataset(root=str(root))


def test_the_build_stores_one_record_per_stored_combination(
    built: b.GrowthCurveSplitSeqBrettner2024Dataset,
) -> None:
    assert len(built) == 6
    assert built.experiment_class is SplitSeqExpressionExperiment
    assert built.reference_class is SplitSeqExpressionExperimentReference
    assert built.has_gene_perturbations is False
    assert built.raw_file_names == list(b.RAW_FILES)
    records = [built[i] for i in range(6)]
    for record in records:
        SplitSeqExpressionExperiment.model_validate(dict(record["experiment"]))
        SplitSeqExpressionExperimentReference.model_validate(dict(record["reference"]))
    phenotypes = [r["experiment"]["phenotype"] for r in records]
    expected = [rel.LIBRARIES[lib][1][col] for lib, col, *_ in rel.STORED]
    assert [p["barcodes"] for p in phenotypes] == [[barcode] for barcode, _ in expected]
    assert [dict(p["splitseq_umi_count"]) for p in phenotypes] == [
        dict(sorted(counts.items())) for _, counts in expected
    ]
    assert [p["barcode_libraries"] for p in phenotypes] == [
        [lib] for lib, *_ in rel.STORED
    ]
    assert [p["total_umis"] for p in phenotypes] == [3.0, 1.5, 4.0, 1.0285714, 3.0, 3.0]
    assert [p["rt_wells"] for p in phenotypes] == [
        ["A1"],
        ["A1"],
        ["A3"],
        ["A5"],
        ["A3"],
        ["A6"],
    ]
    assert [p["round1_primer_types"][0] for p in phenotypes] == [
        "dt(15)VN",
        "random hexamer",
        "dt(15)VN",
        "dt(15)VN",
        "random hexamer",
        "dt(15)VN",
    ]
    assert {(p["n_features"], p["feature_universe_sha256"]) for p in phenotypes} == {
        (5, rel.UNIVERSE_SHA256)
    }
    assert [r["experiment"]["environment"]["duration_hours"] for r in records] == [
        hours for *_, hours in rel.STORED
    ]
    assert [r["reference"]["genome_reference"]["strain"] for r in records] == [
        strain for _, _, _, strain, _ in rel.STORED
    ]
    assert [r["experiment"]["genotype"]["perturbations"] for r in records] == [[]] * 6
    assert {r["publication"]["doi"] for r in records} == {b.PAPER_DOI}
    assert {r["experiment"]["dataset_name"] for r in records} == {
        "GrowthCurveSplitSeqBrettner2024Dataset"
    }


def test_each_strain_has_one_reference_its_17_h_combinations_pooled(
    built: b.GrowthCurveSplitSeqBrettner2024Dataset,
) -> None:
    index = built.experiment_reference_index
    assert index is not None and len(index) == 2
    references = {
        r["reference"]["genome_reference"]["strain"]: r["reference"]
        for r in (built[i] for i in range(6))
    }
    s288c = references["S288C"]["phenotype_reference"]
    assert s288c["barcodes"] is None and s288c["rt_wells"] is None
    assert s288c["library_barcode_counts"] == {"exp3s1": 2}
    assert dict(s288c["splitseq_umi_count"]) == {
        "RDN25-1": 0.75,
        "RDN25-2": 0.75,
        "YAL001C": 2.0,
        "tK(CUU)C": 1.0,
    }
    assert (s288c["total_umis"], s288c["n_barcodes"]) == (4.5, 2)
    by4741 = references["BY4741"]["phenotype_reference"]
    assert by4741["barcodes"] is None and by4741["barcode_total_umis"] is None
    assert (by4741["total_umis"], by4741["n_barcodes"]) == (7.0, 2)
    assert by4741["library_barcode_counts"] == {"exp3s1": 1, "exp3s2": 1}
    assert dict(by4741["splitseq_umi_count"]) == {"YBR002W": 5.0, "tK(CUU)C": 2.0}
    assert references["S288C"]["genome_reference"]["ploidy"] == "diploid"
    assert references["BY4741"]["genome_reference"]["ploidy"] == "haploid"
    for reference in references.values():
        assert reference["environment_reference"]["duration_hours"] == 17.0


def test_the_build_writes_the_ledger_and_the_per_combination_table(
    built: b.GrowthCurveSplitSeqBrettner2024Dataset,
) -> None:
    ledger = json.loads(
        (Path(built.preprocess_dir) / "release_ledger.json").read_text()
    )
    assert (ledger["n_barcode_columns"], ledger["n_columns_without_counts"]) == (16, 2)
    assert (ledger["n_released"], ledger["n_records"], ledger["n_held_out"]) == (
        14,
        6,
        8,
    )
    assert ledger["held_out"] == rel.HELD_OUT
    assert set(ledger["hold_out_reasons"]) == set(rel.HELD_OUT)
    assert ledger["libraries"]["exp3s1"] == {
        "n_features": 5,
        "n_barcode_columns": 7,
        "n_columns_without_counts": 1,
        "n_columns_with_counts": 6,
        "n_stored": 4,
        "held_out": {"exp3_strain_not_described": 1, "exp3_well_without_sample": 1},
        "n_entries_released": 11,
    }
    assert ledger["libraries"]["exp2s1"]["held_out"] == {
        "exp2_two_species_per_well": 1,
        "exp2_two_strains_per_well": 1,
    }
    assert ledger["records_per_library"] == {"exp3s1": 4, "exp3s2": 2}
    assert ledger["records_per_sample"] == {"s1": 2, "s2": 2, "s3": 1, "s4": 1}
    assert ledger["records_per_strain"] == {"S288C": 3, "BY4741": 3}
    assert ledger["records_per_hours"] == {"17": 4, "19": 1, "23": 1}
    assert ledger["records_per_primer_type"] == {"dt(15)VN": 4, "random hexamer": 2}
    assert (ledger["n_references"], ledger["reference_barcodes"]) == (
        2,
        {"BY4741": 2, "S288C": 2},
    )
    assert ledger["n_entries_stored"] == 12
    assert ledger["umis_stored"] == pytest.approx(15.5285714)
    assert ledger["paper_filtered_cells"] == 43388
    table = pd.read_csv(Path(built.preprocess_dir) / "data.csv", dtype=str)
    assert table["barcode"].tolist() == [
        rel.LIBRARIES[lib][1][col][0] for lib, col, *_ in rel.STORED
    ]
    assert table["sample"].tolist() == [sample for _, _, sample, _, _ in rel.STORED]
    assert table["round1_primer_well"].tolist() == ["A1", "E1", "A3", "A5", "E3", "A6"]
    assert table["n_detected_features"].tolist() == ["3", "3", "1", "2", "2", "1"]


def test_create_experiment_is_not_the_build_path(
    built: b.GrowthCurveSplitSeqBrettner2024Dataset,
) -> None:
    with pytest.raises(NotImplementedError, match="builds its records in process"):
        built.create_experiment()
    frame = pd.DataFrame({"a": [1]})
    assert built.preprocess_raw(frame) is frame


# --------------------------------------------------------------------------- #
# The ledger's own checks
# --------------------------------------------------------------------------- #
def _library_count(**overrides: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "n_features": 5,
        "n_barcode_columns": 4,
        "n_columns_without_counts": 1,
        "n_columns_with_counts": 3,
        "n_stored": 2,
        "held_out": {"exp3_well_without_sample": 1},
        "n_entries_released": 9,
    }
    return {**base, **overrides}


def _ledger(**overrides: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "tar_sha256": "0" * 64,
        "libraries": {"exp3s1": _library_count()},
        "n_barcode_columns": 4,
        "n_columns_without_counts": 1,
        "n_released": 3,
        "n_records": 2,
        "n_held_out": 1,
        "held_out": {"exp3_well_without_sample": 1},
        "hold_out_reasons": {"exp3_well_without_sample": "no sample"},
        "n_references": 1,
        "reference_barcodes": {"S288C": 1},
        "records_per_library": {"exp3s1": 2},
        "records_per_sample": {"s1": 2},
        "records_per_strain": {"S288C": 2},
        "records_per_hours": {"17": 2},
        "records_per_primer_type": {"dt(15)VN": 2},
        "n_entries_stored": 5,
        "umis_stored": 6.5,
        "paper_filtered_cells": 43388,
    }
    return {**base, **overrides}


def test_the_ledger_accepts_an_accounted_release() -> None:
    assert b.ReleaseLedger.model_validate(_ledger()).n_records == 2


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"n_released": 4}, "n_released is not the columns with a count"),
        ({"n_held_out": 2}, "stored plus held out is not every released"),
        (
            {"held_out": {"exp3_well_without_sample": 2}},
            "held_out does not sum to n_held_out",
        ),
        ({"hold_out_reasons": {}}, "a hold-out code has no stated reason"),
        ({"records_per_strain": {"S288C": 1}}, "records_per_strain does not sum"),
        (
            {
                "libraries": {
                    "exp3s1": _library_count(
                        n_stored=1, held_out={"exp3_well_without_sample": 2}
                    )
                }
            },
            "n_records is not the stored columns",
        ),
    ],
)
def test_the_ledger_refuses_an_unaccounted_release(
    overrides: dict[str, Any], message: str
) -> None:
    with pytest.raises(ValidationError, match=message):
        b.ReleaseLedger.model_validate(_ledger(**overrides))


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"n_columns_without_counts": 2}, "are not every column"),
        ({"n_stored": 3}, "stored plus held out is not every column with a count"),
    ],
)
def test_a_library_count_refuses_an_unaccounted_column(
    overrides: dict[str, Any], message: str
) -> None:
    with pytest.raises(ValidationError, match=message):
        b.LibraryCount.model_validate(_library_count(**overrides))


# --------------------------------------------------------------------------- #
# Raw mirror plumbing
# --------------------------------------------------------------------------- #
def _record(path: str, file: Path, **extra: Any) -> dict[str, Any]:
    return {
        "path": path,
        "role": "raw_data",
        "bytes": file.stat().st_size,
        "sha256": hashlib.sha256(file.read_bytes()).hexdigest(),
        **extra,
    }


def _mirrors(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A data root whose raw mirror lacks Table 2 and whose library mirror holds it."""
    monkeypatch.setattr("dotenv.load_dotenv", lambda *args, **kwargs: False)
    data_root = tmp_path / "dr"
    monkeypatch.setenv("DATA_ROOT", str(data_root))
    staging = tmp_path / "staging"
    pins = rel.write_raw(staging)
    for name, sha in pins.items():
        monkeypatch.setitem(b.RAW_FILES, name, sha)
    monkeypatch.setattr(b, "TABLE_2_SHA256", pins[b.TABLE_2_NAME])
    mirror = b.raw_mirror_dir(str(data_root))
    records = []
    for name, relpath in b.RAW_RELPATHS.items():
        if name == b.TABLE_2_NAME:
            continue
        (mirror / relpath).parent.mkdir(parents=True, exist_ok=True)
        (mirror / relpath).write_bytes((staging / name).read_bytes())
        records.append(_record(relpath, mirror / relpath))
    (mirror / "manifest.json").write_text(
        json.dumps({"citation_key": b.CITATION_KEY, "files": records})
    )
    library = b.library_mirror_dir(str(data_root))
    deposited = library / b.TABLE_2_LIBRARY_REL
    deposited.parent.mkdir(parents=True, exist_ok=True)
    deposited.write_bytes((staging / b.TABLE_2_NAME).read_bytes())
    (library / "manifest.json").write_text(
        json.dumps(
            {
                "citation_key": b.CITATION_KEY,
                "files": [
                    _record(
                        b.TABLE_2_LIBRARY_REL,
                        deposited,
                        role="si_data",
                        original_filename=b.TABLE_2_NAME,
                        retrieval={
                            "method": "manual_browser",
                            "source_url": b.TABLE_2_URL,
                            "retriever": "manual",
                            "params": {"retrieved_by": "the owner"},
                            "sha256": pins[b.TABLE_2_NAME],
                            "retrieved_at": "2026-12-08T23:48:08-06:00",
                        },
                    )
                ],
            }
        )
    )
    return data_root


def test_deposit_table_2_copies_the_owners_deposit_with_its_own_record(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data_root = _mirrors(tmp_path, monkeypatch)
    library = b.library_mirror_dir(str(data_root))
    assert library == data_root / "torchcell-library" / b.CITATION_KEY
    library_manifest = (library / "manifest.json").read_bytes()
    dest = b.deposit_table_2(str(data_root))
    assert dest == b.raw_mirror_dir(str(data_root)) / b.TABLE_2_REL
    assert dest.read_bytes() == (library / b.TABLE_2_LIBRARY_REL).read_bytes()
    assert (library / "manifest.json").read_bytes() == library_manifest
    manifest = b.load_manifest(str(data_root))
    assert [r.path for r in manifest.files][:3] == [
        b.TAR_REL,
        b.SCRIPT_REL,
        b.WHITELIST_REL,
    ]
    record = manifest.files[-1]
    assert (record.path, record.sha256) == (b.TABLE_2_REL, b.TABLE_2_SHA256)
    assert record.original_filename == b.TABLE_2_NAME
    assert record.retrieval is not None
    assert record.retrieval.method.value == "manual_browser"
    assert record.retrieval.source_url == b.TABLE_2_URL
    assert record.retrieval.retrieved_at == "2026-12-08T23:48:08-06:00"
    assert record.retrieval.params == {
        "retrieved_by": "the owner",
        "copied_from": f"torchcell-library/{b.CITATION_KEY}/si/si2.xlsx",
        "deposit_record": f"torchcell-library/{b.CITATION_KEY}/si/DEPOSIT.md",
        "checksums": f"torchcell-library/{b.CITATION_KEY}/si/SHA256SUMS.txt",
    }
    assert manifest.si_data_sources == [b.TABLE_2_URL]
    written = (b.raw_mirror_dir(str(data_root)) / "manifest.json").read_bytes()
    assert b.deposit_table_2(str(data_root)) == dest
    assert (b.raw_mirror_dir(str(data_root)) / "manifest.json").read_bytes() == written


def test_deposit_table_2_refuses_a_library_file_without_a_manual_record(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data_root = _mirrors(tmp_path, monkeypatch)
    library = b.library_mirror_dir(str(data_root))
    manifest = json.loads((library / "manifest.json").read_text())
    manifest["files"][0]["retrieval"] = None
    (library / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(b.ReleaseShapeError, match="has no manual_browser record"):
        b.deposit_table_2(str(data_root))


def test_download_links_the_mirror_files_after_the_manifest_agrees(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data_root = _mirrors(tmp_path, monkeypatch)
    b.deposit_table_2(str(data_root))
    mirror = b.raw_mirror_dir(str(data_root))
    manifest = b.load_manifest(str(data_root))
    assert b.manifest_sha256(manifest, b.TAR_REL) == b.RAW_FILES[b.TAR_NAME]
    with pytest.raises(KeyError, match="data/absent.gz is not in the raw-mirror"):
        b.manifest_sha256(manifest, "data/absent.gz")
    dataset = b.GrowthCurveSplitSeqBrettner2024Dataset.__new__(
        b.GrowthCurveSplitSeqBrettner2024Dataset
    )
    dataset.root = str(tmp_path / "build")
    dataset.download()
    linked = sorted(p.name for p in (tmp_path / "build" / "raw").iterdir())
    assert linked == sorted(b.RAW_FILES)
    assert all(
        os.path.realpath(tmp_path / "build" / "raw" / name)
        == str(mirror / b.RAW_RELPATHS[name])
        for name in b.RAW_FILES
    )


# --------------------------------------------------------------------------- #
# The real mirrors (``--data``)
# --------------------------------------------------------------------------- #
def _data_root() -> Path:
    from dotenv import load_dotenv

    load_dotenv()
    return Path(os.environ["DATA_ROOT"])


@pytest.mark.data
def test_every_quote_is_verbatim_in_its_pinned_source() -> None:
    data_root = _data_root()
    paper = b.library_mirror_dir(str(data_root)) / b.PAPER_MD
    assert hashlib.sha256(paper.read_bytes()).hexdigest() == b.PAPER_MD_SHA256
    text = paper.read_text(encoding="utf-8")
    assert [q for q in b.PAPER_QUOTES if q not in text] == []
    script = (b.raw_mirror_dir(str(data_root)) / b.SCRIPT_REL).read_text()
    assert [q for q in b.SCRIPT_QUOTES if q not in script] == []
    sourced = [*b.SOURCED.values()]
    for rule in b.HOLD_OUT_RULES.values():
        sourced.extend(rule.evidence)
    for value in sourced:
        if value.provenance.source_uri == b.PAPER_MD:
            assert value.quote in text
        elif value.provenance.source_uri == b.SCRIPT_REL:
            assert value.quote in script
        else:
            assert value.provenance.source_uri == b.TABLE_2_REL


@pytest.mark.data
def test_the_real_mirror_holds_the_pinned_bytes_and_manifest() -> None:
    data_root = _data_root()
    manifest = b.load_manifest(str(data_root))
    for name, relpath in b.RAW_RELPATHS.items():
        path = b.raw_mirror_dir(str(data_root)) / relpath
        assert hashlib.sha256(path.read_bytes()).hexdigest() == b.RAW_FILES[name]
        assert b.manifest_sha256(manifest, relpath) == b.RAW_FILES[name]
    library = b.library_mirror_dir(str(data_root)) / b.TABLE_2_LIBRARY_REL
    assert hashlib.sha256(library.read_bytes()).hexdigest() == b.TABLE_2_SHA256
    table_2 = next(r for r in manifest.files if r.path == b.TABLE_2_REL)
    assert table_2.retrieval is not None
    assert table_2.retrieval.method.value == "manual_browser"


@pytest.mark.data
def test_the_real_table_2_is_the_starsolo_whitelist_and_names_22_samples() -> None:
    raw = b.raw_mirror_dir(str(_data_root()))
    primers = b.read_round1_primers(raw / b.TABLE_2_REL)
    by_barcode = b.round1_by_barcode(primers, b.read_whitelist(raw / b.WHITELIST_REL))
    assert (by_barcode["ACTCGTAA"].well, by_barcode["ACTCGTAA"].name) == (
        "A1",
        "Round1_01",
    )
    assert by_barcode["AAACGATA"].rt_well == "A2"
    hexamer = by_barcode["CTGCTTTG"]
    assert (hexamer.well, hexamer.primer_type, hexamer.rt_well) == (
        "E1",
        "random hexamer",
        "A1",
    )
    samples = b.read_samples(raw / b.SCRIPT_REL)
    assert list(samples) == [f"s{i}" for i in range(1, 23)]
    assert samples["s1"] == b.Sample(
        name="s1", wells=("A1", "A2"), hours=17.0, celltype="s288c"
    )
    assert samples["s16"] == b.Sample(
        name="s16", wells=("C7", "C8"), hours=23.0, celltype="by4741"
    )
    assert samples["s22"] == b.Sample(
        name="s22", wells=("D7", "D8"), hours=25.0, celltype="M4"
    )
    stored = [s for s in samples.values() if s.strain is not None]
    assert [s.name for s in stored] == [f"s{i}" for i in range(1, 17)]
    assert sorted({s.hours for s in stored}) == list(b.SAMPLING_HOURS)
    assert {s.strain for s in stored} == {"S288C", "BY4741"}
    assert sum(len(s.wells) for s in samples.values()) == 44


#: Counted from the pinned GEO tar: columns with a count, entries, stored columns.
REAL_LIBRARIES: dict[str, tuple[int, int, int, int]] = {
    "exp1s1": (12944, 516772, 3464236, 0),
    "exp1s2": (12944, 650162, 5628557, 0),
    "exp1s3": (12944, 767842, 6585054, 0),
    "exp2s1": (12944, 769600, 7989581, 0),
    "exp2s2": (12944, 790913, 8454107, 0),
    "exp3s1": (6421, 683596, 6031379, 459691),
    "exp3s2": (6421, 749810, 7428387, 503743),
}
REAL_HELD_OUT = {
    "exp1_two_species_per_well": 1934776,
    "exp2_two_species_per_well": 760541,
    "exp2_two_strains_per_well": 799972,
    "exp3_strain_not_described": 360328,
    "exp3_well_without_sample": 109644,
}
EXP3_UNIVERSE = "4dc81a0f2749bb3992c4a563f41246f140b8d15aea625def1527749b885ec73b"


@pytest.mark.data
def test_the_real_release_gives_the_counted_numbers_and_named_combinations() -> None:
    raw = b.raw_mirror_dir(str(_data_root()))
    primer_of = b.round1_by_barcode(
        b.read_round1_primers(raw / b.TABLE_2_REL),
        b.read_whitelist(raw / b.WHITELIST_REL),
    )
    samples = b.read_samples(raw / b.SCRIPT_REL)
    sample_of_well = {w: s for s in samples.values() for w in s.wells}
    held: dict[str, int] = {}
    n_stored = 0
    for name, (n_features, n_columns, n_entries, stored) in REAL_LIBRARIES.items():
        library = b.read_library(raw / b.TAR_REL, name)
        assert (len(library.features), len(library.barcodes)) == (n_features, 884736)
        assert (len(library.columns), len(library.rows)) == (n_columns, n_entries)
        kept = 0
        for column in library.columns:
            primer = primer_of[b.round1_barcode(library.barcodes[int(column)])]
            code, sample = b.classify(name, primer.rt_well, sample_of_well)
            if sample is None:
                held[str(code)] = held.get(str(code), 0) + 1
            else:
                kept += 1
        assert kept == stored
        n_stored += kept
        if name != "exp3s1":
            continue
        assert library.universe_sha256 == EXP3_UNIVERSE
        first = b.combination_phenotype(
            library, 0, primer_of[b.round1_barcode(library.barcodes[0])]
        )
        assert first.barcodes == ["AAACATCG_AAACATCG_AAACGATA"]
        assert dict(first.splitseq_umi_count) == {
            "RDN25-1": 0.25,
            "RDN25-2": 0.25,
            "RDN37-1": 0.25,
            "RDN37-2": 0.25,
        }
        assert (first.total_umis, first.rt_wells, first.round1_primer_types) == (
            1.0,
            ["A2"],
            ["dt(15)VN"],
        )
    assert held == REAL_HELD_OUT
    assert n_stored == 963434
    assert n_stored + sum(held.values()) == 4928695
    assert 7 * 884736 - 4928695 == 1264457
