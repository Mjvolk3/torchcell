# tests/torchcell/datasets/scerevisiae/test_nguyenba2022.py
# [[tests.torchcell.datasets.scerevisiae.test_nguyenba2022]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/datasets/scerevisiae/test_nguyenba2022.py
"""Nguyen Ba 2022 loader built end to end on a synthetic release.

The release, its expected records and why each value is what it is are in
``_nguyenba2022_release.py``.
"""

from __future__ import annotations

import gzip
import json
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from tests.torchcell.datasets.scerevisiae import _nguessan2025_release as panel
from tests.torchcell.datasets.scerevisiae import _nguyenba2022_release as rel
from torchcell.data.experiment_dataset import (
    ManifestPinMismatchError,
    Organism,
    RawSha256MismatchError,
    dataset_organism,
)
from torchcell.datamodels.identity import media_identity
from torchcell.datamodels.media import YPD_LIQUID
from torchcell.datamodels.schema import (
    AssayType,
    MeasurementType,
    SampleUnit,
    SegregantGrowthExperiment,
    SegregantGrowthExperimentReference,
    SmallMoleculePerturbation,
    UncertaintyType,
)
from torchcell.datasets.scerevisiae import nguyenba2022 as m
from torchcell.datasets.scerevisiae.bloom2019 import ParentAssemblyRefs
from torchcell.verification.sourced import ProvenanceGapReason

Dataset = m.SegregantFitnessNguyenBa2022Dataset


@pytest.fixture
def dataset(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Dataset:
    return rel.build(tmp_path, monkeypatch)


def _exp(dataset: Dataset, i: int) -> SegregantGrowthExperiment:
    return SegregantGrowthExperiment.model_validate(dataset[i]["experiment"])


def _ref(dataset: Dataset, i: int) -> SegregantGrowthExperimentReference:
    return SegregantGrowthExperimentReference.model_validate(dataset[i]["reference"])


def _blocks(exp: SegregantGrowthExperiment) -> list[tuple[object, ...]]:
    return [
        (b.chromosome, b.start, b.end, b.parent, b.posterior, b.n_markers)
        for b in exp.genotype.blocks
    ]


def _small_molecules(perturbations: list[Any]) -> list[SmallMoleculePerturbation]:
    assert all(isinstance(p, SmallMoleculePerturbation) for p in perturbations)
    return [p for p in perturbations if isinstance(p, SmallMoleculePerturbation)]


def _write_pheno(path: Path, lines: list[str]) -> Path:
    rel.write_gz(path, "\n".join(lines) + "\n")
    return path


# --------------------------------------------------------------------------- #
# Release constants
# --------------------------------------------------------------------------- #
def test_release_counts_are_the_inventory_counts() -> None:
    assert (m.N_SEGREGANTS, m.N_MARKERS) == (99950, 41594)
    assert m.RELEASED_ROWS == 1_799_100
    assert m.EXPECTED_RECORDS == 1_760_473
    assert m.NAN_ROWS == 38_627
    assert tuple(m.EXPECTED_STORED) == m.CONDITION_NAMES
    assert (m.EXPECTED_STORED["30C"], m.EXPECTED_STORED["4NQO"]) == (98390, 99411)
    assert min(m.EXPECTED_STORED.values()) == m.EXPECTED_STORED["35C"] == 94549


def test_the_26_dryad_files_are_each_pinned() -> None:
    assert list(m.RAW_SHA256) == [
        "README.txt",
        "SNP_list.txt",
        "segregant_info.txt",
        *m.GENO_NAMES,
        *(m.pheno_name(c) for c in m.CONDITION_NAMES),
    ]
    assert len(m.RAW_SHA256) == len(set(m.RAW_SHA256.values())) == 26
    assert m.RAW_SHA256["pheno_data_30C.txt.gz"] == (
        "edf8ff976dc5c0342cc36c83da8c1507adcdf59210b0426c10cb652b047fa3f7"
    )
    assert m.raw_relpath("SNP_list.txt") == "dryad/SNP_list.txt"


# --------------------------------------------------------------------------- #
# Records
# --------------------------------------------------------------------------- #
def test_one_record_per_released_fitness_in_strain_then_table_order(
    dataset: Dataset,
) -> None:
    assert len(dataset) == rel.N_RECORDS == 69
    keys = [
        (
            dataset[i]["experiment"]["genotype"]["segregant_id"],
            dataset[i]["experiment"]["environment"]["media"]["name"],
            dataset[i]["experiment"]["environment"]["temperature"]["value"],
        )
        for i in range(len(dataset))
    ]
    assert [k[0] for k in keys] == ["0"] * 17 + ["1"] * 18 + ["2"] * 17 + ["3"] * 17
    # strain 0 has no 30C fitness: its YPD temperature series skips 30
    assert [k[2] for k in keys[:6]] == [23.0, 25.0, 27.0, 33.0, 35.0, 37.0]
    assert [k[2] for k in keys[17:24]] == [23.0, 25.0, 27.0, 30.0, 33.0, 35.0, 37.0]
    counts = json.loads((Path(dataset.preprocess_dir) / "counts.json").read_text())
    assert counts == {
        "released_rows": 72,
        "stored_records": 69,
        "nan_rows_not_stored": 3,
        "stored_by_condition": rel.EXPECTED_STORED,
    }
    index = (Path(dataset.preprocess_dir) / "data.csv").read_text().splitlines()
    assert index == [
        "segregant_id,n_blocks,n_records",
        "0,4,17",
        "1,3,18",
        "2,2,17",
        "3,2,17",
    ]


def test_a_record_carries_the_released_fitness_and_standard_error(
    dataset: Dataset,
) -> None:
    first = _exp(dataset, 0).phenotype
    assert first.environment_response == rel.fitness(0, "23C") == -0.01
    assert first.environment_response_uncertainty == 0.001
    assert first.environment_response_se == 0.001
    assert first.environment_response_uncertainty_type is UncertaintyType.standard_error
    assert first.measurement_type is MeasurementType.relative_fitness
    assert first.assay_type is AssayType.pooled_competitive_growth_barcode
    assert (first.n_samples, first.sample_unit) == (2, SampleUnit.biological_replicate)
    assert first.units == m.UNITS
    assert first.replicate_id is None
    # strain 1 (records 17..34), condition li is the last of its 18
    last = _exp(dataset, 34)
    assert last.genotype.segregant_id == "1"
    assert last.phenotype.environment_response == -0.18 - 0.001
    assert last.phenotype.environment_response_uncertainty == 0.002
    # strain 3, condition 23C
    assert _exp(dataset, 52).phenotype.environment_response == -0.01 - 0.003


def test_genotype_blocks_are_the_panel_posterior_on_the_grid(dataset: Dataset) -> None:
    assert _blocks(_exp(dataset, 0)) == [
        ("chrI", 100, 100, 2, 1.0, 1),
        ("chrI", 200, 200, 2, 0.95, 1),
        ("chrI", 300, 300, 1, 0.8, 1),
        ("chrIII", 150, 150, 2, 1.0, 1),
    ]
    assert _blocks(_exp(dataset, 17)) == [
        ("chrI", 100, 200, 1, 1.0, 2),
        ("chrI", 300, 300, 1, 0.5, 1),
        ("chrIII", 150, 150, 2, 1.0, 1),
    ]
    assert _blocks(_exp(dataset, 35)) == [
        ("chrI", 100, 300, 1, 1.0, 3),
        ("chrIII", 150, 150, 2, 1.0, 1),
    ]
    assert _blocks(_exp(dataset, 52)) == [
        ("chrI", 100, 300, 2, 1.0, 3),
        ("chrIII", 150, 150, 2, 1.0, 1),
    ]


def test_genotype_parents_and_the_pin_of_the_geno_file_read(dataset: Dataset) -> None:
    genotype = _exp(dataset, 0).genotype
    assert (genotype.cross, genotype.call_method) == ("BBQTL_BYxRM", m.CALL_METHOD)
    assert genotype.marker_matrix_sha256 == m.RAW_SHA256["geno_data_1.txt.gz"]
    assert (
        _exp(dataset, 35).genotype.marker_matrix_sha256
        == (m.RAW_SHA256["geno_data_2.txt.gz"])
    )
    assert (
        _exp(dataset, 52).genotype.marker_matrix_sha256
        == (m.RAW_SHA256["geno_data_3.txt.gz"])
    )
    by, rm = genotype.parent_1, genotype.parent_2
    assert (by.name, by.peter_strain_id, by.assembly_ref.member) == (
        "YAN696",
        None,
        None,
    )
    assert by.assembly_ref.path == "S288C_reference_sequence_R64-4-1_20230830.fsa"
    assert by.engineered_background == m.PARENT_BACKGROUND["YAN696"]
    assert (rm.name, rm.peter_strain_id) == ("YAN695", "AAA")
    assert rm.assembly_ref.member == "GENOMES_ASSEMBLED/AAA_6.re.fa"
    assert rm.engineered_background.startswith("derived from RM11-1a through YAN515")
    assert m.CALL_METHOD.endswith(
        "Block coordinates are the SNP positions as released (SNP_list.txt), on the "
        "reference the Dryad README names: S288C_reference_genome_R64-3-1_20210421"
    )


def test_the_genotype_is_interned_once_per_strain(dataset: Dataset) -> None:
    records = rel.raw_records(dataset.root)
    assert len(records) == 69
    pointers = {
        json.dumps(r["experiment"]["genotype"], sort_keys=True) for r in records
    }
    assert len(pointers) == 4


def test_environment_of_every_condition(dataset: Dataset) -> None:
    conditions = m.build_conditions()
    assert tuple(conditions) == m.CONDITION_NAMES
    assert [conditions[c].temperature_c for c in m.CONDITION_NAMES[:7]] == [
        23.0,
        25.0,
        27.0,
        30.0,
        33.0,
        35.0,
        37.0,
    ]
    assert {conditions[c].temperature_c for c in m.CONDITION_NAMES[7:]} == {30.0}
    doses = {
        name: [
            (p.compound.name, p.concentration.value, str(p.concentration.unit))
            for p in _small_molecules(spec.perturbations)
        ]
        for name, spec in conditions.items()
        if spec.perturbations
    }
    assert doses == {
        "sds": [("sodium dodecyl sulfate", 0.005, "percent_w/v")],
        "cu": [("copper sulfate", 1.0, "mM")],
        "eth": [("ethanol", 5.0, "percent_v/v")],
        "suloc": [("suloctidil", 50.0, "uM")],
        "4NQO": [("4-nitroquinoline 1-oxide", 0.05, "ug/mL")],
        "gu": [("guanidinium chloride", 6.0, "mM")],
        "li": [("lithium acetate", 20.0, "mM")],
    }
    unresolved = {
        name: [g.reason for p in added for g in p.compound.provenance_gaps]
        for name, spec in conditions.items()
        for added in [_small_molecules(spec.perturbations)]
        if added and added[0].compound.inchikey is None
    }
    assert unresolved == {
        name: [ProvenanceGapReason.deferred_pending_source_review]
        for name in ("suloc", "gu", "li")
    }
    media = {name: spec.media for name, spec in conditions.items()}
    assert media_identity(media["30C"]) == media_identity(YPD_LIQUID)
    assert {media[c].name for c in ("sds", "cu", "eth", "suloc", "gu", "li")} == {
        YPD_LIQUID.name
    }
    assert (media["raff"].name, media["raff"].base_medium, media["raff"].state) == (
        "YP + 2% raffinose, liquid",
        "YP",
        "liquid",
    )
    assert [c.compound.name for c in media["mann"].components][-1] == "mannose"
    assert (media["4NQO"].base_medium, media["ynb"].base_medium) == ("SD", "SD")
    assert [c.compound.name for c in media["4NQO"].components] == ["D-glucose"]
    assert [
        (c.compound.name, c.concentration.value if c.concentration else None)
        for c in media["ynb"].components
    ] == [
        ("D-glucose", 2.0),
        ("ammonium sulfate", None),
        ("yeast nitrogen base (w/o amino acids)", None),
    ]
    molasses = media["mol"]
    assert (molasses.name, molasses.is_synthetic, molasses.base_medium) == (
        "molasses, diluted to 20% (w/v) sugars",
        None,
        None,
    )
    assert [(g.field, g.reason) for g in molasses.provenance_gaps] == [
        ("is_synthetic", ProvenanceGapReason.not_reported_by_primary)
    ]

    # as stored: strain 1's sds record is its 8th (index 17 + 7)
    stored = _exp(dataset, 24).environment
    assert stored.temperature is not None
    assert (stored.temperature.value, stored.aerobicity) == (30.0, "aerobic")
    assert (stored.duration_generations, stored.duration_hours) == (49.0, None)
    assert [(g.field, g.reason) for g in stored.provenance_gaps] == [
        ("duration_hours", ProvenanceGapReason.not_reported_by_primary)
    ]
    assert [p.compound.name for p in _small_molecules(stored.perturbations)] == [
        "sodium dodecyl sulfate"
    ]


def test_reference_is_the_assays_reference_lineage_in_the_same_environment(
    dataset: Dataset,
) -> None:
    reference = _ref(dataset, 24)
    assert reference.environment_reference == _exp(dataset, 24).environment
    assert reference.phenotype_reference.environment_response == 0.0
    assert reference.phenotype_reference.units == m.UNITS_REFERENCE
    assert reference.phenotype_reference.measurement_type is (
        MeasurementType.relative_fitness
    )
    assert reference.genome_reference.strain == "S288C"
    assert dataset[0]["publication"]["doi"] == "10.7554/eLife.73983"


def test_gene_set_is_the_genes_the_markers_span(dataset: Dataset) -> None:
    assert sorted(dataset.gene_set) == ["YAL001C", "YCL001W"]
    dataset.genome = None
    with pytest.raises(RuntimeError, match="requires a genome"):
        dataset.compute_gene_set()


def test_a_genome_with_no_gene_in_the_span_is_refused(dataset: Dataset) -> None:
    class Empty:
        gene_set = ["YFL026W"]
        db = panel.StubGenome.db

    dataset.genome = Empty()  # type: ignore[assignment]
    with pytest.raises(ValueError, match="no S288C gene overlaps the marker span"):
        dataset.compute_gene_set()


def test_records_are_built_in_process_only(dataset: Dataset) -> None:
    with pytest.raises(NotImplementedError, match="process"):
        dataset.create_experiment()
    with pytest.raises(NotImplementedError, match="no gene perturbations"):
        Dataset.extract_systematic_gene_names({})
    frame = pd.DataFrame()
    assert dataset.preprocess_raw(frame) is frame
    assert dataset.experiment_class is SegregantGrowthExperiment
    assert dataset.reference_class is SegregantGrowthExperimentReference


# --------------------------------------------------------------------------- #
# Refusals in process()
# --------------------------------------------------------------------------- #
def _refuse(root: Path, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        Dataset(root=str(root), genome=panel.genome())


def test_process_refuses_another_stored_count(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = rel.stage(tmp_path, monkeypatch)
    monkeypatch.setattr(m, "EXPECTED_RECORDS", 70)
    _refuse(root, "wrote 69 records .* expected 70")


def test_process_refuses_a_phenotype_file_with_another_count(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = rel.stage(tmp_path, monkeypatch)
    monkeypatch.setattr(m, "EXPECTED_STORED", {**rel.EXPECTED_STORED, "23C": 3})
    _refuse(root, "pheno_data_23C.txt.gz: 4 strains with a phenotype, expected 3")


def test_process_refuses_another_strain_or_marker_count(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = rel.stage(tmp_path, monkeypatch)
    monkeypatch.setattr(m, "N_SEGREGANTS", 5)
    _refuse(root, "segregant_info.txt holds 4 strains, expected 5")
    monkeypatch.setattr(m, "N_SEGREGANTS", 4)
    monkeypatch.setattr(m, "N_MARKERS", 5)
    _refuse(root, "SNP_list.txt holds 4 SNPs, expected 5")


def test_process_refuses_a_phenotype_file_keyed_by_other_numbers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = rel.stage(tmp_path, monkeypatch)
    rel.write_gz(
        root / "raw" / m.pheno_name("cu"), rel.pheno_text("cu", numbers=[0, 1, 3, 2])
    )
    _refuse(root, "pheno_data_cu.txt.gz: its Number column is not segregant_info")
    reordered = m.read_phenotypes(root / "raw" / m.pheno_name("cu"))
    assert reordered.numbers == [0, 1, 3, 2]
    assert reordered.n_with_phenotype == 4


@pytest.mark.parametrize(
    ("rows", "match"),
    [
        ({3: [1.0] * 4, 9: [0.0] * 4}, "geno strain 9 is not in segregant_info.txt"),
        ({2: [1.0] * 4}, "geno strain 2 appears twice"),
        ({}, r"1 strains of segregant_info.txt have no genotype row \(first \[3\]\)"),
    ],
)
def test_process_refuses_a_geno_row_set_other_than_the_strain_table(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    rows: dict[int, list[float]],
    match: str,
) -> None:
    root = rel.stage(tmp_path, monkeypatch)
    panel.geno_gz(root / "raw" / "geno_data_3.txt.gz", rows)
    _refuse(root, match)
    assert not (root / "processed" / "experiment_reference_index.json").exists()


def test_process_refuses_a_mosaic_that_does_not_round_trip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = rel.stage(tmp_path, monkeypatch)
    monkeypatch.setattr(m, "round_trip_error", lambda *_: (False, 0.0))
    _refuse(root, "strain 0: posterior round trip failed")


def test_process_refuses_a_raw_file_edited_after_the_pin(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    real_verify_raw_files: Callable[[str, Mapping[str, str]], None],
) -> None:
    """The conftest swaps in a presence-only recorder; the real byte check refuses."""
    root = rel.stage(tmp_path, monkeypatch)
    monkeypatch.setattr(m, "verify_raw_files", real_verify_raw_files)
    with pytest.raises(RawSha256MismatchError, match="sha256 mismatch for"):
        Dataset(root=str(root), genome=panel.genome())
    assert not (root / "processed" / "lmdb").exists()


# --------------------------------------------------------------------------- #
# download()
# --------------------------------------------------------------------------- #
def test_download_links_every_mirror_file_and_the_store_builds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    staged = rel.stage(tmp_path, monkeypatch)
    pins = rel.write_mirror(tmp_path / "data_root", staged / "raw")
    monkeypatch.setattr(m, "RAW_SHA256", pins)
    store = tmp_path / "store"
    dataset = Dataset(root=str(store), genome=panel.genome())
    assert len(dataset) == 69
    linked = sorted(p.name for p in (store / "raw").iterdir())
    assert linked == sorted(pins)
    assert all((store / "raw" / name).is_symlink() for name in linked)
    assert _exp(dataset, 0).genotype.marker_matrix_sha256 == pins["geno_data_1.txt.gz"]


def test_download_refuses_a_manifest_that_records_another_digest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    staged = rel.stage(tmp_path, monkeypatch)
    pins = rel.write_mirror(tmp_path / "data_root", staged / "raw")
    monkeypatch.setattr(m, "RAW_SHA256", {**pins, m.SNP_LIST_NAME: "0" * 64})
    with pytest.raises(ManifestPinMismatchError) as err:
        Dataset(root=str(tmp_path / "store"), genome=panel.genome())
    assert (err.value.relpath, err.value.recorded, err.value.pin) == (
        "dryad/SNP_list.txt",
        pins[m.SNP_LIST_NAME],
        "0" * 64,
    )


def test_download_refuses_a_missing_mirror_file_and_an_unlisted_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    staged = rel.stage(tmp_path, monkeypatch)
    data_root = tmp_path / "data_root"
    pins = rel.write_mirror(data_root, staged / "raw")
    monkeypatch.setattr(m, "RAW_SHA256", pins)
    mirror = m.raw_mirror_dir(str(data_root))
    assert mirror == data_root / "torchcell-raw" / "nguyenbaBarcodedBulkQTL2022"
    (mirror / "dryad" / "README.txt").unlink()
    with pytest.raises(RuntimeError, match="required raw artifact missing from mirror"):
        Dataset(root=str(tmp_path / "store"), genome=panel.genome())
    with pytest.raises(KeyError, match="dryad/other.txt is not in the raw-mirror"):
        m.manifest_sha256(m.load_manifest(str(data_root)), "dryad/other.txt")


# --------------------------------------------------------------------------- #
# Readers
# --------------------------------------------------------------------------- #
def test_read_phenotypes_keeps_nan_rows_and_the_closing_count(tmp_path: Path) -> None:
    path = _write_pheno(
        tmp_path / "p.txt.gz",
        [
            "Number\tFitness\tStd Error",
            "0\tnan\tnan",
            "1\t-0.1020694202834307035\t0.015263147992526300209",
            "2\t0.0\t0.0",
            "Individuals with phenotypes: \t2",
        ],
    )
    table = m.read_phenotypes(path)
    assert table.numbers == [0, 1, 2]
    assert table.n_with_phenotype == 2
    assert table.measured.tolist() == [False, True, True]
    assert np.isnan(table.fitness[0]) and np.isnan(table.std_error[0])
    # the nearest float64 of the released 19-digit decimals; a standard error of 0 stays
    assert table.fitness[1] == -0.10206942028343070
    assert table.std_error[1] == 0.015263147992526300
    assert (table.fitness[2], table.std_error[2]) == (0.0, 0.0)


@pytest.mark.parametrize(
    ("lines", "match"),
    [
        (["Number\tFitness\tSE", "0\t1\t1", "X"], "header .* is not"),
        (["Number\tFitness\tStd Error", "0\t1\t1"], "is not the phenotype count"),
        (
            ["Number\tFitness\tStd Error", "0\t1", "Individuals with phenotypes: \t1"],
            "does not have three fields",
        ),
        (
            [
                "Number\tFitness\tStd Error",
                "0\t1\t1",
                "0\t2\t1",
                "Individuals with phenotypes: \t2",
            ],
            "a Number repeats",
        ),
        (
            [
                "Number\tFitness\tStd Error",
                "0\t1\tnan",
                "Individuals with phenotypes: \t1",
            ],
            "one of fitness and standard error as nan",
        ),
        (
            [
                "Number\tFitness\tStd Error",
                "0\tinf\t1",
                "Individuals with phenotypes: \t1",
            ],
            "an infinite value",
        ),
        (
            [
                "Number\tFitness\tStd Error",
                "0\t1\t-0.1",
                "Individuals with phenotypes: \t1",
            ],
            "a negative standard error",
        ),
        (
            [
                "Number\tFitness\tStd Error",
                "0\t1\t1",
                "1\tnan\tnan",
                "Individuals with phenotypes: \t2",
            ],
            "1 rows carry a fitness, but the file's closing line counts 2",
        ),
    ],
)
def test_read_phenotypes_refuses_another_layout(
    tmp_path: Path, lines: list[str], match: str
) -> None:
    path = _write_pheno(tmp_path / "p.txt.gz", lines)
    with pytest.raises(ValueError, match=match):
        m.read_phenotypes(path)


def test_read_segregant_numbers_keeps_file_order_and_checks_the_header(
    tmp_path: Path,
) -> None:
    path = tmp_path / "segregant_info.txt"
    path.write_text(rel.segregant_info([5, 2, 9]))
    assert m.read_segregant_numbers(path) == [5, 2, 9]
    path.write_text(rel.segregant_info([5, 5]))
    with pytest.raises(ValueError, match="a Number repeats"):
        m.read_segregant_numbers(path)
    path.write_text("Number\tBatch\n1\t1\n")
    with pytest.raises(ValueError, match="is not the deposited"):
        m.read_segregant_numbers(path)


def test_iter_genotype_rows_streams_number_and_posteriors(tmp_path: Path) -> None:
    path = tmp_path / "geno.txt.gz"
    with gzip.open(path, "wt") as handle:
        handle.write("7.0\t0.25\t1.0\n8\t0\t4.6e-06\n")
    rows = list(m.iter_genotype_rows(path, 2))
    assert [n for n, _ in rows] == [7, 8]
    assert [v.tolist() for _, v in rows] == [[0.25, 1.0], [0.0, 4.6e-06]]
    with pytest.raises(ValueError, match="strain 7 has 2 posteriors, expected 3"):
        list(m.iter_genotype_rows(path, 3))


@pytest.mark.parametrize("bad", ["1.5", "-0.1", "nan"])
def test_iter_genotype_rows_refuses_a_value_outside_the_unit_interval(
    tmp_path: Path, bad: str
) -> None:
    path = tmp_path / "geno.txt.gz"
    with gzip.open(path, "wt") as handle:
        handle.write(f"3\t0.5\t{bad}\n")
    with pytest.raises(ValueError, match="strain 3 holds a value outside"):
        list(m.iter_genotype_rows(path, 2))


def test_build_parents_refuses_an_index_without_rm(tmp_path: Path) -> None:
    from tests.torchcell.datasets.scerevisiae._boocock2025_release import (
        _write_genomes_tier,
    )

    _write_genomes_tier(tmp_path)
    assemblies = ParentAssemblyRefs.from_tier(str(tmp_path))
    stripped = assemblies.model_copy(update={"index": {}})
    with pytest.raises(RuntimeError, match="RM11-1a: Peter id AAA is not in"):
        m.build_parents(stripped)


def test_the_condition_layout_must_be_table_1(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(m, "CONDITION_NAMES", m.CONDITION_NAMES[:-1])
    with pytest.raises(ValueError, match="not Table 1's 18 names in order"):
        m.build_conditions()


# --------------------------------------------------------------------------- #
# Sourcing
# --------------------------------------------------------------------------- #
def test_every_quote_names_its_pinned_file() -> None:
    assert {sv.provenance.source_uri for sv in m.SOURCED.values()} == {"paper.md"}
    assert {sv.provenance.sha256 for sv in m.SOURCED.values()} == {m.PAPER_MD_SHA256}
    assert {sv.provenance.source_uri for sv in m.RELEASE_SOURCED.values()} == {
        "dryad/README.txt"
    }
    assert {sv.provenance.sha256 for sv in m.RELEASE_SOURCED.values()} == {
        m.RAW_SHA256["README.txt"]
    }
    assert m.sourced_values() == list(m.SOURCED.values())
    assert {f"condition_{c}" for c in m.CONDITION_NAMES} <= set(m.SOURCED)
    assert (m.SOURCED["n_replicates"].value, m.N_SAMPLES) == (2, 2)
    assert m.SOURCED["duration_generations"].value == m.DURATION_GENERATIONS == 49.0
    assert m.SOURCED["default_temperature_c"].value == m.DEFAULT_TEMPERATURE_C == 30.0
    assert m.SOURCED["n_lineages"].value == m.N_SEGREGANTS
    assert m.SOURCED["n_snps"].value == m.N_MARKERS


def test_the_class_declares_its_organism() -> None:
    assert "organism" in vars(Dataset)
    assert dataset_organism(Dataset) is Organism.scerevisiae


_MIRROR = Path("/scratch/projects/torchcell-scratch")


@pytest.mark.skipif(
    not (_MIRROR / "torchcell-library" / m.CITATION_KEY / "paper.md").exists(),
    reason="literature mirror not mounted",
)
def test_every_quote_is_verbatim_in_the_mirror_bytes() -> None:
    from torchcell.verification.sourced import audit_sourced_value

    paper = [
        audit_sourced_value(sv, _MIRROR / "torchcell-library")
        for sv in m.SOURCED.values()
    ]
    release = [
        audit_sourced_value(sv, _MIRROR / "torchcell-raw")
        for sv in m.RELEASE_SOURCED.values()
    ]
    assert [a.details for a in paper + release if not a.passed] == []


@pytest.mark.skipif(
    not (_MIRROR / "torchcell-raw" / m.CITATION_KEY / "manifest.json").exists(),
    reason="raw mirror not mounted",
)
def test_the_module_pins_are_the_raw_mirror_manifest_records() -> None:
    manifest = m.load_manifest(str(_MIRROR))
    recorded = {
        name: m.manifest_sha256(manifest, m.raw_relpath(name)) for name in m.RAW_SHA256
    }
    assert recorded == m.RAW_SHA256
    assert len(manifest.files) == 26


# --------------------------------------------------------------------------- #
# main()
# --------------------------------------------------------------------------- #
def test_main_builds_under_the_data_root_with_the_genome(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    calls: dict[str, Any] = {}

    class FakeGenome:
        def __init__(self, **kwargs: Any) -> None:
            calls["genome"] = kwargs

    class FakeDataset:
        def __init__(self, **kwargs: Any) -> None:
            calls["dataset"] = kwargs

        def __len__(self) -> int:
            return 2

    monkeypatch.setenv("DATA_ROOT", str(tmp_path))
    monkeypatch.setattr(m, "SCerevisiaeGenome", FakeGenome)
    monkeypatch.setattr(m, "SegregantFitnessNguyenBa2022Dataset", FakeDataset)
    m.main()
    assert calls["genome"] == {
        "genome_root": str(tmp_path / "data/sgd/genome"),
        "go_root": str(tmp_path / "data/go"),
        "overwrite": False,
    }
    assert calls["dataset"]["root"] == str(tmp_path / "data/torchcell/nguyenba2022")
    assert isinstance(calls["dataset"]["genome"], FakeGenome)
    assert capsys.readouterr().out == "len = 2\n"
