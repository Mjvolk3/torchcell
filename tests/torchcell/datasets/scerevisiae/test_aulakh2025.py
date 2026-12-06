# tests/torchcell/datasets/scerevisiae/test_aulakh2025.py
# [[tests.torchcell.datasets.scerevisiae.test_aulakh2025]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/datasets/scerevisiae/test_aulakh2025.py
"""Aulakh 2025 loader: Table S15 rows to records, and Methods Table S9 to media.

Fixture: a two-sheet workbook whose ``ST_15`` sheet holds seven rows copied by hand from
the released sheet (sha256 ``517fd765...``) plus one wholly blank row, read by the real
``pd.read_excel``. Seven rows in, seven records out of each dataset class, in sheet
order; the blank row is counted and stores nothing.

The tests marked ``data`` read the real mirror (the 17.6 MB workbook, the recipe
workbook and ``paper.md``) and skip where it is absent: the released sheet's exact
shape, the two identities the module docstring states about it, every recipe cell the
media quote, and every paper quote.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from torchcell.datamodels.schema import (
    AssayType,
    ConcentrationUnit,
    Environment,
    EnvironmentResponseExperiment,
    EnvironmentResponseExperimentReference,
    EnvironmentResponsePhenotype,
    Genotype,
    KanMxDeletionPerturbation,
    MeasurementType,
    ReferenceGenome,
    ReleasedIdentifierPerturbation,
    ReleasedKind,
    SampleUnit,
    SmallMoleculePerturbation,
    Temperature,
)
from torchcell.datasets.scerevisiae import aulakh2025 as a
from torchcell.sequence.genome.registry import (
    SGD_S288C_R64,
    SGD_S288C_R64_GENBANK_ACCESSION,
)
from torchcell.verification.sourced import SourcedValue

#: Seven released ST_15 rows, verbatim, and one wholly blank row (index 3).
_ROWS: list[tuple[Any, ...]] = [
    ("YAL002W", "AE", 0.0, -0.412455071290188, 5.0, 1.0, 1.0, False, "AE", False, True),
    (
        "YAL002W",
        "Ca",
        0.115536866729087,
        -0.296918204561102,
        5.0,
        0.167670428867336,
        0.659304698678155,
        False,
        "Ca",
        False,
        True,
    ),
    (
        "YBR298C",
        "K20",
        -0.0479341942440013,
        -0.0148696433988872,
        3.0,
        0.555231569320399,
        0.749835939326931,
        False,
        "K",
        False,
        False,
    ),
    (None,) * 11,
    (
        "YBR298C",
        "Fe_DiP",
        0.0548180332749262,
        0.0878825841200404,
        4.0,
        0.433313369440381,
        0.911630282212645,
        False,
        "Fe",
        False,
        False,
    ),
    (
        "YAL043C-a",
        "AE",
        0.0,
        -0.0203856451727052,
        5.0,
        1.0,
        1.0,
        False,
        "AE",
        False,
        False,
    ),
    (
        "YOR202W",
        "Mg100",
        0.0182390634874535,
        0.04301836568069,
        1776.0,
        2.57452674217781e-12,
        1.23731755229066e-08,
        False,
        "Mg",
        False,
        False,
    ),
    (
        "YPR201W",
        "Zn5000",
        0.00824693203964987,
        0.0889539159180739,
        3.0,
        0.882841472858475,
        0.963309042261432,
        False,
        "Zn",
        False,
        False,
    ),
]

_SPEC = {spec.label: spec for spec in a._CONDITIONS}
_FITNESS = "EnvMetalDepletionFitnessAulakh2025Dataset"
_EFFECT = "EnvMetalDepletionEffectAulakh2025Dataset"


def _write_xlsx(
    path: Path,
    rows: list[tuple[Any, ...]] | None = None,
    columns: list[str] | None = None,
) -> None:
    """The released layout: a decoy first sheet, then ``ST_15``."""
    frame = pd.DataFrame(
        rows if rows is not None else _ROWS, columns=columns or list(a.GROWTH_COLUMNS)
    )
    with pd.ExcelWriter(path) as writer:
        pd.DataFrame({"Metal Salt": ["Ca (CaCl2)"]}).to_excel(
            writer, sheet_name="ST_1", index=False
        )
        frame.to_excel(writer, sheet_name=a._GROWTH_SHEET, index=False)


def _build(cls: type[Any], root: Path) -> Any:
    (root / "raw").mkdir(parents=True)
    _write_xlsx(root / "raw" / a._TABLES_FILENAME)
    return cls(root=str(root))


@pytest.fixture
def fitness(tmp_path: Path) -> a.EnvMetalDepletionFitnessAulakh2025Dataset:
    """The fitness dataset built over the eight-row fixture sheet."""
    built: a.EnvMetalDepletionFitnessAulakh2025Dataset = _build(
        a.EnvMetalDepletionFitnessAulakh2025Dataset, tmp_path / "fitness"
    )
    return built


@pytest.fixture
def effect(tmp_path: Path) -> a.EnvMetalDepletionEffectAulakh2025Dataset:
    """The effect dataset built over the eight-row fixture sheet."""
    built: a.EnvMetalDepletionEffectAulakh2025Dataset = _build(
        a.EnvMetalDepletionEffectAulakh2025Dataset, tmp_path / "effect"
    )
    return built


def _genome_reference() -> ReferenceGenome:
    return ReferenceGenome(
        species="Saccharomyces cerevisiae",
        strain="S288C",
        assembly_set=SGD_S288C_R64,
        assembly_accession=SGD_S288C_R64_GENBANK_ACCESSION,
    )


def _fitness_phenotype(value: float, n: int | None) -> EnvironmentResponsePhenotype:
    return EnvironmentResponsePhenotype(
        measurement_type=MeasurementType.log2_ratio,
        assay_type=AssayType.colony_size_array,
        environment_response=value,
        n_samples=n,
        sample_unit=SampleUnit.colony,
        units=a.FITNESS_UNITS,
    )


# --------------------------------------------------------------------------- #
# Records
# --------------------------------------------------------------------------- #
def test_fitness_build_stores_every_released_row_in_sheet_order(
    fitness: a.EnvMetalDepletionFitnessAulakh2025Dataset,
) -> None:
    assert len(fitness) == 7
    stored = [
        (
            fitness[i]["experiment"]["genotype"]["perturbations"][0][
                "systematic_gene_name"
            ],
            fitness[i]["experiment"]["phenotype"]["environment_response"],
            fitness[i]["experiment"]["phenotype"]["n_samples"],
        )
        for i in range(7)
    ]
    assert stored == [
        ("YAL002W", -0.412455071290188, 5),
        ("YAL002W", -0.296918204561102, 5),
        ("YBR298C", -0.0148696433988872, 3),
        ("YBR298C", 0.0878825841200404, 4),
        ("YAL043C-a", -0.0203856451727052, 5),
        ("YOR202W", 0.04301836568069, 1776),
        ("YPR201W", 0.0889539159180739, 3),
    ]


def test_fitness_record_equals_the_hand_built_experiment(
    fitness: a.EnvMetalDepletionFitnessAulakh2025Dataset,
) -> None:
    """Record 2 is YBR298C on K_x/20: the whole record, and its same-medium reference."""
    environment = a.condition_environment(_SPEC["K20"])
    expected = EnvironmentResponseExperiment(
        dataset_name=_FITNESS,
        genotype=Genotype(
            perturbations=[
                KanMxDeletionPerturbation(
                    systematic_gene_name="YBR298C", perturbed_gene_name="YBR298C"
                )
            ]
        ),
        environment=environment,
        phenotype=_fitness_phenotype(-0.0148696433988872, 3),
    )
    reference = EnvironmentResponseExperimentReference(
        dataset_name=_FITNESS,
        genome_reference=_genome_reference(),
        environment_reference=environment,
        phenotype_reference=_fitness_phenotype(0.0, None),
    )
    record = fitness[2]
    assert record["experiment"] == expected.model_dump()
    assert record["reference"] == reference.model_dump()
    assert record["publication"]["doi"] == "10.1016/j.cels.2025.101319"
    assert record["publication"]["doi_url"] == (
        "https://doi.org/10.1016/j.cels.2025.101319"
    )


def test_effect_record_carries_the_released_test_and_the_control_medium_reference(
    effect: a.EnvMetalDepletionEffectAulakh2025Dataset,
) -> None:
    """Record 5 is the control strain YOR202W on Mg_x/100, tested over 1,776 colonies."""
    assert len(effect) == 7
    expected = EnvironmentResponseExperiment(
        dataset_name=_EFFECT,
        genotype=Genotype(
            perturbations=[
                KanMxDeletionPerturbation(
                    systematic_gene_name="YOR202W", perturbed_gene_name="YOR202W"
                )
            ]
        ),
        environment=a.condition_environment(_SPEC["Mg100"]),
        phenotype=EnvironmentResponsePhenotype(
            measurement_type=MeasurementType.differential_fitness,
            assay_type=AssayType.colony_size_array,
            environment_response=0.0182390634874535,
            n_samples=1776,
            sample_unit=SampleUnit.colony,
            units=a.EFFECT_UNITS,
            environment_response_p_value=2.57452674217781e-12,
            environment_response_p_value_adjusted=1.23731755229066e-08,
            p_value_adjustment_method="benjamini_hochberg",
        ),
    )
    reference = EnvironmentResponseExperimentReference(
        dataset_name=_EFFECT,
        genome_reference=_genome_reference(),
        environment_reference=a.condition_environment(_SPEC["AE"]),
        phenotype_reference=EnvironmentResponsePhenotype(
            measurement_type=MeasurementType.differential_fitness,
            assay_type=AssayType.colony_size_array,
            environment_response=0.0,
            sample_unit=SampleUnit.colony,
            units=a.EFFECT_UNITS,
        ),
    )
    record = effect[5]
    assert record["experiment"] == expected.model_dump()
    assert record["reference"] == reference.model_dump()


def test_effect_stores_the_control_medium_rows_as_released(
    effect: a.EnvMetalDepletionEffectAulakh2025Dataset,
) -> None:
    """An AE row is the release's own 0 / 1 / 1, on the medium its reference names."""
    record = effect[0]
    phenotype = record["experiment"]["phenotype"]
    assert phenotype["environment_response"] == 0.0
    assert phenotype["environment_response_p_value"] == 1.0
    assert phenotype["environment_response_p_value_adjusted"] == 1.0
    assert phenotype["n_samples"] == 5
    assert (
        record["experiment"]["environment"]
        == record["reference"]["environment_reference"]
    )
    assert [
        effect[i]["experiment"]["phenotype"]["environment_response"] for i in range(7)
    ] == [
        0.0,
        0.115536866729087,
        -0.0479341942440013,
        0.0548180332749262,
        0.0,
        0.0182390634874535,
        0.00824693203964987,
    ]


def test_the_two_datasets_share_genotype_and_environment_per_row(
    fitness: a.EnvMetalDepletionFitnessAulakh2025Dataset,
    effect: a.EnvMetalDepletionEffectAulakh2025Dataset,
) -> None:
    for i in range(7):
        assert (
            fitness[i]["experiment"]["genotype"] == effect[i]["experiment"]["genotype"]
        )
        assert (
            fitness[i]["experiment"]["environment"]
            == effect[i]["experiment"]["environment"]
        )


def test_release_accounting_is_written_exactly(
    fitness: a.EnvMetalDepletionFitnessAulakh2025Dataset,
) -> None:
    with open(Path(fitness.root) / "release_accounting.json") as handle:
        assert json.load(handle) == {
            "dataset": _FITNESS,
            "sheet": "ST_15",
            "n_sheet_rows": 8,
            "n_blank_rows": 1,
            "n_released_rows": 7,
            "n_stored_records": 7,
            "n_orfs": 5,
            "n_conditions": 6,
        }


def test_schema_classes_raw_file_and_the_inline_stubs(
    fitness: a.EnvMetalDepletionFitnessAulakh2025Dataset,
) -> None:
    assert fitness.experiment_class is EnvironmentResponseExperiment
    assert fitness.reference_class is EnvironmentResponseExperimentReference
    assert fitness.raw_file_names == ["metallica_manuscript_supplementary_tables.xlsx"]
    frame = pd.DataFrame({"x": [1]})
    assert fitness.preprocess_raw(frame) is frame
    with pytest.raises(NotImplementedError):
        fitness.create_experiment()


@pytest.mark.parametrize("name", a.REGISTRY_NAMES)
def test_verify_build_runs_the_registry_entry_named_by_the_store_root(
    name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from torchcell.verification import runners

    calls: list[tuple[str, str]] = []

    def entry(entry_name: str, data_root: str) -> str:
        calls.append((entry_name, data_root))
        return f"report of {entry_name}"

    monkeypatch.setattr(runners, "verify_environment_response_entry", entry)
    store = tmp_path / "data" / "torchcell" / name
    assert a.verify_build(f"{store}/", data_root=str(tmp_path)) == f"report of {name}"
    monkeypatch.setenv("DATA_ROOT", str(tmp_path / "from_env"))
    assert a.verify_build(str(store)) == f"report of {name}"
    assert calls == [(name, str(tmp_path)), (name, str(tmp_path / "from_env"))]


def test_verify_build_refuses_a_root_that_is_neither_store(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="is not an Aulakh 2025 store"):
        a.verify_build(str(tmp_path / "env_chemgen_costanzo2021"), data_root="unused")


def test_the_registry_holds_both_stores_with_the_released_count() -> None:
    from torchcell.verification import runners

    for name in a.REGISTRY_NAMES:
        spec = runners.ENVIRONMENT_RESPONSE_DATASETS[name]
        assert spec["root"] == f"data/torchcell/{name}"
        assert spec["expected_count"] == 80833
        assert spec["expected_unperturbed"] == 4759
        assert spec["provenance"].citation_key == a.CITATION_KEY
        assert spec["provenance"].sha256 == a._TABLES_SHA256


def test_the_shared_base_names_no_column_of_its_own() -> None:
    base = a._Aulakh2025GrowthDataset.__new__(a._Aulakh2025GrowthDataset)
    with pytest.raises(NotImplementedError):
        base._phenotype(None)
    with pytest.raises(NotImplementedError):
        base._reference_phenotype()
    with pytest.raises(NotImplementedError):
        base._reference_environment(_SPEC["AE"])


# --------------------------------------------------------------------------- #
# Genotype
# --------------------------------------------------------------------------- #
def test_an_orf_shaped_cell_is_a_kanmx_deletion_under_its_released_name() -> None:
    assert a.released_deletion("YOR202W") == KanMxDeletionPerturbation(
        systematic_gene_name="YOR202W", perturbed_gene_name="YOR202W"
    )


@pytest.mark.parametrize("orf", ["YAL043C-a", "YLR287-A", "YML009c"])
def test_a_released_spelling_that_is_not_orf_shaped_is_kept_verbatim(orf: str) -> None:
    perturbation = a.released_deletion(orf)
    assert isinstance(perturbation, ReleasedIdentifierPerturbation)
    assert perturbation.systematic_gene_name == orf
    assert perturbation.perturbed_gene_name == orf
    assert perturbation.released_kind is ReleasedKind.deletion
    assert perturbation.cassette == "KanMX"
    assert perturbation.identifier_kind == "ORF column entry of Table S15, as released"


# --------------------------------------------------------------------------- #
# Media and environment
# --------------------------------------------------------------------------- #
def _amounts(spec: a.ConditionSpec) -> dict[str, float | None]:
    return {
        c.compound.name: (c.concentration.value if c.concentration else None)
        for c in a.condition_medium(spec).components
    }


def test_the_control_medium_is_the_complete_recipe() -> None:
    medium = a.condition_medium(_SPEC["AE"])
    assert medium is a.SM_ALLELE_AULAKH2025
    assert medium.state == "solid"
    assert medium.is_synthetic is True
    assert medium.dropouts == []
    assert medium.is_fully_characterized
    assert _amounts(_SPEC["AE"]) == {
        "myo-inositol": 2.0,
        "niacin": 0.4,
        "pyridoxine hydrochloride": 0.4,
        "riboflavin": 0.2,
        "thiamine hydrochloride": 0.4,
        "boric acid": 0.5,
        "calcium chloride": 100.0,
        "copper sulfate": 0.04,
        "iron(III) chloride": 0.2,
        "potassium dihydrogen phosphate": 1000.0,
        "magnesium sulfate": 500.0,
        "manganese(II) chloride tetrahydrate": 0.4,
        "ammonium heptamolybdate tetrahydrate": 0.2,
        "sodium chloride": 100.0,
        "zinc sulfate": 0.4,
        "potassium iodide": 0.1,
        "ammonium sulfate": 5000.0,
        "biotin": 0.002,
        "calcium pantothenate": 0.4,
        "folic acid": 0.002,
        "4-aminobenzoic acid": 0.2,
        "D-glucose": 2.0,
        "agarose": 1.0,
    }
    units = {
        c.compound.name: c.concentration.unit
        for c in medium.components
        if c.concentration
    }
    assert units["D-glucose"] is ConcentrationUnit.percent_w_v
    assert units["agarose"] is ConcentrationUnit.percent_w_v
    assert units["boric acid"] is ConcentrationUnit.ug_per_ml


@pytest.mark.parametrize(
    ("label", "salt"),
    [
        ("Ca", "calcium chloride"),
        ("Cu", "copper sulfate"),
        ("Fe", "iron(III) chloride"),
        ("Fe_DiP", "iron(III) chloride"),
        ("Mn", "manganese(II) chloride tetrahydrate"),
        ("Mo", "ammonium heptamolybdate tetrahydrate"),
        ("Na", "sodium chloride"),
    ],
)
def test_an_omission_moves_exactly_one_salt_into_dropouts(
    label: str, salt: str
) -> None:
    medium = a.condition_medium(_SPEC[label])
    control = _amounts(_SPEC["AE"])
    assert [d.name for d in medium.dropouts] == [salt]
    assert _amounts(_SPEC[label]) == {k: v for k, v in control.items() if k != salt}
    assert medium.name == (
        f"SM agarose, {_SPEC[label].recipe_row} (Aulakh 2025 Methods Table S9)"
    )
    assert medium.provenance[0].value == 0.0
    assert medium.provenance[0].quote == "0"


@pytest.mark.parametrize(
    ("label", "salt", "amount", "substitute", "added"),
    [
        (
            "K20",
            "potassium dihydrogen phosphate",
            50.0,
            "sodium dihydrogen phosphate",
            950.0,
        ),
        (
            "K50",
            "potassium dihydrogen phosphate",
            20.0,
            "sodium dihydrogen phosphate",
            980.0,
        ),
        (
            "K100",
            "potassium dihydrogen phosphate",
            10.0,
            "sodium dihydrogen phosphate",
            990.0,
        ),
        ("Mg100", "magnesium sulfate", 5.0, "Sodium sulfate", 495.0),
        ("Mg500", "magnesium sulfate", 1.0, "Sodium sulfate", 499.0),
        ("Mg1000", "magnesium sulfate", 0.5, "Sodium sulfate", 499.5),
        ("Zn100", "zinc sulfate", 0.004, None, None),
        ("Zn1000", "zinc sulfate", 0.0004, None, None),
        ("Zn5000", "zinc sulfate", 0.00008, None, None),
    ],
)
def test_a_reduction_restates_one_salt_and_adds_the_recipe_substitute(
    label: str, salt: str, amount: float, substitute: str | None, added: float | None
) -> None:
    medium = a.condition_medium(_SPEC[label])
    expected = dict(_amounts(_SPEC["AE"]))
    expected[salt] = amount
    if substitute is not None:
        expected[substitute] = added
    assert _amounts(_SPEC[label]) == expected
    assert medium.dropouts == []
    assert medium.base_medium == "SM_ALLELE_AULAKH2025"
    reduced = next(c for c in medium.components if c.compound.name == salt)
    assert reduced.provenance[0].quote == _SPEC[label].depleted_cell


def test_the_mo_medium_records_the_contradiction_in_its_recipe_row() -> None:
    note = a.condition_medium(_SPEC["Mo"]).provenance[0].note
    assert note is not None
    assert "=round(D18/268.83,2)" in note


def test_environment_is_30_c_two_days_and_only_fe_dip_adds_the_chelator() -> None:
    for spec in a._CONDITIONS:
        environment = a.condition_environment(spec)
        assert environment.temperature == Temperature(value=30.0)
        assert environment.duration_hours == 48.0
        assert environment.media == a.condition_medium(spec)
        assert len(environment.perturbations) == (1 if spec.label == "Fe_DiP" else 0)
    chelator = a.condition_environment(_SPEC["Fe_DiP"]).perturbations[0]
    assert isinstance(chelator, SmallMoleculePerturbation)
    assert chelator.compound.name == "2,2'-bipyridine"
    assert chelator.concentration.value == 0.05
    assert chelator.concentration.unit is ConcentrationUnit.millimolar
    assert isinstance(a.condition_environment(_SPEC["AE"]), Environment)


def test_seventeen_condition_labels_map_to_seventeen_recipe_rows() -> None:
    assert [(s.label, s.recipe_row) for s in a._CONDITIONS] == [
        ("Ca", "Ca_0x"),
        ("Cu", "Cu_0x"),
        ("Fe", "Fe_0x"),
        ("Fe_DiP", "Fe_0x+DiP"),
        ("K20", "K_x/20"),
        ("K50", "K_x/50"),
        ("K100", "K_x/100"),
        ("Mg100", "Mg_x/100"),
        ("Mg500", "Mg_x/500"),
        ("Mg1000", "Mg_x/1000"),
        ("Mn", "Mn_0x"),
        ("Mo", "Mo_0x"),
        ("Na", "Na_0x"),
        ("Zn100", "Zn_x/100"),
        ("Zn1000", "Zn_x/1000"),
        ("Zn5000", "Zn_x/5000"),
        ("AE", "SM_AllEle"),
    ]


# --------------------------------------------------------------------------- #
# Refusals
# --------------------------------------------------------------------------- #
def _sheet(tmp_path: Path, rows: list[tuple[Any, ...]], **kwargs: Any) -> str:
    path = tmp_path / "sheet.xlsx"
    _write_xlsx(path, rows, **kwargs)
    return str(path)


def test_read_growth_sheet_counts_the_blank_row(tmp_path: Path) -> None:
    frame, n_blank = a.read_growth_sheet(_sheet(tmp_path, _ROWS))
    assert n_blank == 1
    assert len(frame) == 7
    assert list(frame.columns) == list(a.GROWTH_COLUMNS)


def test_a_sheet_missing_a_column_is_refused_by_name(tmp_path: Path) -> None:
    columns = [c for c in a.GROWTH_COLUMNS if c != "p_Welch_BH"]
    rows = [
        tuple(
            v
            for v, c in zip(_ROWS[0], a.GROWTH_COLUMNS, strict=True)
            if c != "p_Welch_BH"
        )
    ]
    with pytest.raises(a.GrowthSheetError) as err:
        a.read_growth_sheet(_sheet(tmp_path, rows, columns=columns))
    assert str(err.value) == "sheet ST_15 lacks column(s) ['p_Welch_BH']"


def test_a_partly_blank_row_is_refused(tmp_path: Path) -> None:
    partial = (*_ROWS[1][:3], None, *_ROWS[1][4:])
    with pytest.raises(a.GrowthSheetError) as err:
        a.read_growth_sheet(_sheet(tmp_path, [_ROWS[0], partial]))
    assert str(err.value) == (
        "sheet ST_15 has 1 partly blank row(s), first at data row 2; refusing to "
        "guess a missing cell"
    )


def test_an_unknown_condition_label_is_refused(tmp_path: Path) -> None:
    unknown = (_ROWS[1][0], "Ca_EGTA", *_ROWS[1][2:])
    with pytest.raises(a.GrowthSheetError) as err:
        a.read_growth_sheet(_sheet(tmp_path, [_ROWS[0], unknown]))
    assert str(err.value) == (
        "sheet ST_15 has condition label(s) ['Ca_EGTA'] with no medium in _CONDITIONS"
    )


def test_a_repeated_orf_condition_is_refused(tmp_path: Path) -> None:
    with pytest.raises(a.GrowthSheetError) as err:
        a.read_growth_sheet(_sheet(tmp_path, [_ROWS[0], _ROWS[1], _ROWS[1]]))
    assert str(err.value) == (
        "sheet ST_15 repeats (YAL002W, Ca); one strain on one medium is one row"
    )


# --------------------------------------------------------------------------- #
# Download
# --------------------------------------------------------------------------- #
def test_download_refuses_when_the_mirror_file_is_absent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DATA_ROOT", str(tmp_path / "data_root"))
    monkeypatch.delenv("TC_DATA_URL", raising=False)
    with pytest.raises(RuntimeError) as err:
        a.EnvMetalDepletionFitnessAulakh2025Dataset(root=str(tmp_path / "ds"))
    mirror = (
        tmp_path
        / "data_root/torchcell-raw/aulakhMolecularLandscapeCellular2025/si"
        / "metallica_manuscript_supplementary_tables.xlsx"
    )
    assert str(err.value) == (
        f"raw-mirror file not found: {mirror}. Retrieve "
        "metallica_manuscript_supplementary_tables.xlsx from "
        "https://zenodo.org/records/18428635 into the raw mirror (sha256 "
        "517fd765133191b77cd5ab978a8fc63ba9c351c5d874ccfeb99e797c1fb1f518), then "
        "rebuild."
    )


def test_download_links_the_mirror_file_after_verifying_the_pin(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data_root = tmp_path / "data_root"
    mirror = data_root / a.RAW_MIRROR_REL / a._TABLES_RAW_RELPATH
    mirror.parent.mkdir(parents=True)
    _write_xlsx(mirror)
    monkeypatch.setenv("DATA_ROOT", str(data_root))
    monkeypatch.delenv("TC_DATA_URL", raising=False)
    monkeypatch.setattr(
        a, "_TABLES_SHA256", hashlib.sha256(mirror.read_bytes()).hexdigest()
    )
    dataset = a.EnvMetalDepletionEffectAulakh2025Dataset(root=str(tmp_path / "ds"))
    link = tmp_path / "ds" / "raw" / a._TABLES_FILENAME
    assert link.is_symlink()
    assert os.readlink(link) == str(mirror)
    assert len(dataset) == 7


# --------------------------------------------------------------------------- #
# The real mirror
# --------------------------------------------------------------------------- #
def _mirror(*parts: str) -> Path:
    return Path(os.environ.get("DATA_ROOT", "/nonexistent")).joinpath(*parts)


_TABLES = _mirror(a.RAW_MIRROR_REL, a._TABLES_RAW_RELPATH)
_METHODS = _mirror(a.RAW_MIRROR_REL, a._METHODS_RAW_RELPATH)
_PAPER = _mirror("torchcell-library", a.CITATION_KEY, "paper.md")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.mark.data
@pytest.mark.skipif(not _TABLES.exists(), reason="raw mirror not on this machine")
def test_the_released_sheet_has_80833_rows_and_the_stated_identities() -> None:
    assert _sha256(_TABLES) == a._TABLES_SHA256
    frame, n_blank = a.read_growth_sheet(str(_TABLES))
    assert (len(frame), n_blank) == (80833, 0)
    assert frame["ORF"].nunique() == 4759
    assert frame["condition"].nunique() == 17
    assert int(frame["observation_count"].sum()) == 352380
    assert frame["condition"].value_counts().to_dict() == {
        "AE": 4759,
        "Ca": 4759,
        "Cu": 4759,
        "Fe": 4759,
        "Fe_DiP": 4759,
        "Mg100": 4759,
        "Mo": 4759,
        "Na": 4759,
        "Mn": 4758,
        "Zn5000": 4758,
        "K100": 4756,
        "K20": 4756,
        "Mg1000": 4756,
        "Mg500": 4756,
        "Zn100": 4756,
        "Zn1000": 4756,
        "K50": 4709,
    }
    control = frame[frame["condition"] == "AE"].set_index("ORF")["mean_fitness_log2"]
    recomputed = frame["mean_fitness_log2"] - frame["ORF"].map(control)
    assert (recomputed - frame["mean_effect_size_log2"]).abs().max() < 2e-14
    threshold, fold = a._SIGNIFICANCE_RULE.value
    called = (frame["p_Welch_BH"] < threshold) & (
        frame["mean_effect_size_log2"].abs() > math.log2(fold)
    )
    assert (called == frame["significant"].astype(bool)).all()
    shaped = frame["ORF"].map(lambda orf: bool(a._SYSTEMATIC_RE.match(orf)))
    assert sorted(frame.loc[~shaped, "ORF"].unique()) == [
        "YAL043C-a",
        "YLR287-A",
        "YML009c",
    ]
    assert int((~shaped).sum()) == 51


@pytest.mark.data
@pytest.mark.skipif(not _METHODS.exists(), reason="raw mirror not on this machine")
def test_every_quoted_recipe_cell_is_the_cell_of_methods_table_s9() -> None:
    import openpyxl

    assert _sha256(_METHODS) == a._METHODS_SHA256
    book = openpyxl.load_workbook(_METHODS, read_only=True)
    rows = [list(r) for r in book[a._RECIPE_SHEET].iter_rows(values_only=True)]
    header, in_sm = rows[0], rows[2]
    assert in_sm[0] == "Conc. (in mg/L) in SM"
    column = {name: i for i, name in enumerate(header) if name is not None}

    def cell(name: str) -> Any:
        return in_sm[column[name]]

    for name, _, _, amount, quote in a._SM_RECIPE:
        released = cell(name)
        if isinstance(released, str):
            assert released == quote
            assert float(released.split()[0]) == amount
        else:
            assert float(released) == amount == float(quote)
    assert cell(a._BASE_HEADER) == a._BASE_CELL
    assert [v for _, v in a._BASE_VITAMINS] == [2.0, 0.4, 0.4, 0.2, 0.4]
    assert cell("Glucose") == a._GLUCOSE_CELL
    assert cell("Agarose") == a._AGAROSE_CELL
    assert cell("DiP (Fe2+ chelator)") == a._DIP_CELL == a._DIP_MILLIMOLAR.quote
    assert float(a._DIP_CELL.split("mM")[0]) == a._DIP_MILLIMOLAR.value == 0.05
    assert cell("NaH2PO4") == a._NAH2PO4_CELL
    assert cell("Na2SO4") == a._NA2SO4_CELL

    by_name = {r[0]: r for r in rows[5:25]}
    assert len(by_name) == 20
    depleted = column["Depleted Conc (mg/L)"]
    for spec in a._CONDITIONS:
        row = by_name[spec.recipe_row]
        if spec.salt is None:
            assert row[depleted] == "-"
            continue
        released = row[depleted]
        if isinstance(released, str):
            assert released == spec.depleted_cell
        else:
            assert float(released) == spec.depleted_mg_per_l == 0.0
        if spec.substitute is not None:
            name = "NaH2PO4" if spec.substitute == a._NAH2PO4 else "Na2SO4"
            assert row[column[name]] == spec.substitute_cell
        assert (row[column["DiP (Fe2+ chelator)"]] != 0) is spec.chelator
    assert by_name["Mo_0x"][column["(NH4)6Mo7O24 \xb7 4H2O"]] == "=round(D18/268.83,2)"


@pytest.mark.data
@pytest.mark.skipif(not _PAPER.exists(), reason="library mirror not on this machine")
def test_every_paper_quote_is_verbatim_in_the_pinned_ocr() -> None:
    assert _sha256(_PAPER) == a._PAPER_MD_SHA256
    text = _PAPER.read_text()
    # one object per quote: the media block's AULAKH2025_MEDIA_SET is also bound as
    # _MEDIA_SET in the loader namespace
    quotes = list(
        {
            id(value): value
            for value in vars(a).values()
            if isinstance(value, SourcedValue)
            and value.provenance.source_uri == "paper.md"
        }.values()
    )
    assert len(quotes) == 13
    for sourced in quotes:
        assert sourced.quote is not None
        assert sourced.quote in text
