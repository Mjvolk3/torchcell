# tests/torchcell/datasets/scerevisiae/test_mavor2016.py
# [[tests.torchcell.datasets.scerevisiae.test_mavor2016]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/datasets/scerevisiae/test_mavor2016.py
"""Mavor 2016 ubiquitin deep mutational scan: hermetic build, accounting, real pins.

The hermetic build writes ten four-row matrices into ``<root>/raw/`` (PyG then never
calls ``download()``): every condition releases ``Q2STOP``, ``G75E``, ``K48K`` and
``M1W``, and a cell is a record exactly when its fitness cell carries a number. The
real-data tests (``--data``) build from the raw mirror and compare the store with the
counts and the named cells of the pinned release.
"""

from __future__ import annotations

import json
import os
import os.path as osp
from pathlib import Path
from typing import Any

import pytest

from torchcell.datamodels.media import SD
from torchcell.datamodels.schema import (
    AssayType,
    ConcentrationUnit,
    Localization,
    MeasurementType,
    MediaComponentRole,
    SampleUnit,
    SmallMoleculePerturbation,
    StrainReferenceGenome,
)
from torchcell.datasets.scerevisiae import mavor2016 as m
from torchcell.verification.sourced import (
    ProvenanceGapReason,
    SourcedValue,
    audit_sourced_value,
)

LABELS = ["Q2STOP", "G75E", "K48K", "M1W"]

#: Per condition: the four fitness cells and the four standard-deviation cells.
SYNTHETIC: dict[str, tuple[list[str], list[str]]] = {
    "DMSO": (["-0.5", "-0.25", "0.0", "--"], ["--", "0.125", "--", "--"]),
    "Caffeine": (["-0.5", "0.5", "0.0", "--"], ["0.0625", "0.25", "--", "--"]),
    "DTT": (["--", "-0.125", "0.0", "--"], ["--", "0.5", "--", "--"]),
    "HU": (["-0.375", "--", "0.0", "--"], ["0.75", "--", "--", "--"]),
    "MG132": (["-0.5", "-0.4375", "0.015625", "0.03125"], ["--", "--", "--", "1.0"]),
}


def _write(path: Path, cells: list[str]) -> None:
    path.write_text(
        "".join(f"{label} , {cell}\n" for label, cell in zip(LABELS, cells))
    )


def _root(tmp_path: Path) -> Path:
    root = tmp_path / "dms_ubiquitin_mavor2016"
    (root / "raw").mkdir(parents=True)
    for condition in m.CONDITIONS:
        fitness, sd = SYNTHETIC[condition.key]
        _write(root / "raw" / condition.fitness_file, fitness)
        _write(root / "raw" / condition.sd_file, sd)
    return root


@pytest.fixture
def dataset(tmp_path: Path) -> m.DmsUbiquitinMavor2016Dataset:
    return m.DmsUbiquitinMavor2016Dataset(root=str(_root(tmp_path)))


def _row(item: dict[str, Any]) -> tuple[str, str, float]:
    experiment = item["experiment"]
    perturbation = experiment["environment"]["perturbations"][0]
    return (
        perturbation["compound"]["name"],
        experiment["genotype"]["perturbations"][0]["variant"],
        experiment["phenotype"]["environment_response"],
    )


def test_one_record_per_valued_cell_in_release_order(
    dataset: m.DmsUbiquitinMavor2016Dataset,
) -> None:
    """Twenty cells, fourteen with a number: fourteen records, condition by condition
    in the paper's order and row by row in file order, each value as released
    (negative scores are kept, the wild-type ``K48K`` rows are records).
    """
    assert len(dataset) == 14
    assert [_row(dataset[i]) for i in range(14)] == [
        ("dimethyl sulfoxide", "Q2STOP", -0.5),
        ("dimethyl sulfoxide", "G75E", -0.25),
        ("dimethyl sulfoxide", "K48K", 0.0),
        ("caffeine", "Q2STOP", -0.5),
        ("caffeine", "G75E", 0.5),
        ("caffeine", "K48K", 0.0),
        ("dithiothreitol", "G75E", -0.125),
        ("dithiothreitol", "K48K", 0.0),
        ("hydroxyurea", "Q2STOP", -0.375),
        ("hydroxyurea", "K48K", 0.0),
        ("MG132", "Q2STOP", -0.5),
        ("MG132", "G75E", -0.4375),
        ("MG132", "K48K", 0.015625),
        ("MG132", "M1W", 0.03125),
    ]


def test_the_genotype_is_the_plasmid_borne_ubiquitin_variant(
    dataset: m.DmsUbiquitinMavor2016Dataset,
) -> None:
    perturbations = dataset[1]["experiment"]["genotype"]["perturbations"]
    assert len(perturbations) == 1
    perturbation = perturbations[0]
    assert perturbation["perturbation_type"] == "gene_addition"
    assert perturbation["systematic_gene_name"] == "ubiquitin"
    assert perturbation["perturbed_gene_name"] == "ubiquitin"
    assert perturbation["variant"] == "G75E"
    assert perturbation["source_organism"] == "Saccharomyces cerevisiae"
    assert perturbation["is_heterologous"] is False
    assert perturbation["localization"] == Localization.episomal_replicon.value
    assert perturbation["construct_name"] == "N18BC-UbLib"
    assert perturbation["placement"] is None
    assert [
        (gap["field"], gap["reason"]) for gap in perturbation["provenance_gaps"]
    ] == [("placement", ProvenanceGapReason.not_released_by_primary.value)]


def test_each_condition_carries_its_compound_at_the_stated_dose() -> None:
    got = {}
    for condition in m.CONDITIONS:
        environment = m.environment(condition)
        assert len(environment.perturbations) == 1
        perturbation = environment.perturbations[0]
        assert isinstance(perturbation, SmallMoleculePerturbation)
        got[condition.key] = (
            perturbation.compound.name,
            perturbation.concentration.value,
            perturbation.concentration.unit,
            [gap.field for gap in perturbation.provenance_gaps],
        )
        assert environment.temperature is None
        assert [(gap.field, gap.reason) for gap in environment.provenance_gaps] == [
            ("temperature", ProvenanceGapReason.deferred_pending_source_review)
        ]
    assert got == {
        "DMSO": ("dimethyl sulfoxide", 0.5, ConcentrationUnit.percent, []),
        "Caffeine": ("caffeine", 7.5, ConcentrationUnit.millimolar, ["solvent"]),
        "DTT": ("dithiothreitol", 1.0, ConcentrationUnit.millimolar, ["solvent"]),
        "HU": ("hydroxyurea", 25.0, ConcentrationUnit.millimolar, ["solvent"]),
        "MG132": ("MG132", 50.0, ConcentrationUnit.micromolar, ["solvent"]),
    }


def test_the_medium_is_sd_plus_g418_with_no_invented_amount() -> None:
    medium = m.medium()
    assert medium.name == "SD (synthetic, 2% glucose) + G418"
    assert medium.base_medium == "SD"
    assert medium.is_synthetic is True
    assert medium.components[:-1] == SD.components
    g418 = medium.components[-1]
    assert g418.compound.name == resolved_g418_name()
    assert g418.role is MediaComponentRole.selection_agent
    assert g418.concentration is None
    assert g418.provenance == [m.MEDIUM]


def resolved_g418_name() -> str:
    """The canonical name the shared identity table gives the G418 label."""
    from torchcell.datamodels.compound_identity import resolved_compound

    return resolved_compound("G418 (geneticin)").name


def test_the_phenotype_is_a_signed_score_with_its_uncertainty_held_out() -> None:
    """DMSO states three biological replicates; the other conditions state none. The
    released standard deviation is not stored on any record: a typed gap says so.
    """
    dmso, caffeine = m.CONDITIONS[0], m.CONDITIONS[1]
    stated = m.phenotype(dmso, -0.25)
    assert stated.measurement_type is MeasurementType.relative_fitness
    assert stated.assay_type is AssayType.pooled_competitive_growth_barcode
    assert stated.environment_response == -0.25
    assert (stated.n_samples, stated.sample_unit) == (
        3,
        SampleUnit.biological_replicate,
    )
    assert stated.environment_response_uncertainty is None
    assert stated.environment_response_se is None
    assert [(gap.field, gap.reason) for gap in stated.provenance_gaps] == [
        (
            "environment_response_uncertainty",
            ProvenanceGapReason.deferred_pending_source_review,
        )
    ]
    unstated = m.phenotype(caffeine, 0.5)
    assert (unstated.n_samples, unstated.sample_unit) == (None, None)
    assert [(gap.field, gap.reason) for gap in unstated.provenance_gaps] == [
        ("n_samples", ProvenanceGapReason.not_reported_by_primary),
        (
            "environment_response_uncertainty",
            ProvenanceGapReason.deferred_pending_source_review,
        ),
    ]
    assert stated.units == m.UNITS and "wild type = 0" in m.UNITS


def test_the_reference_is_wild_type_ubiquitin_in_sub328_at_zero(
    dataset: m.DmsUbiquitinMavor2016Dataset,
) -> None:
    reference = dataset[3]["reference"]
    assert reference["phenotype_reference"]["environment_response"] == 0.0
    assert [
        gap["field"] for gap in reference["phenotype_reference"]["provenance_gaps"]
    ] == ["n_samples"]
    assert (
        reference["environment_reference"]["perturbations"][0]["compound"]["name"]
        == "caffeine"
    )
    genome = reference["genome_reference"]
    assert genome["strain"] == "SUB328"
    assert genome["background"]["name"] == "SUB328"
    assert genome["background"]["reference_strain"] == "S288C"
    assert genome["background"]["genotype_statement"] == m.GENOTYPE_STATEMENT
    assert genome["background"]["alleles"] == []
    assert m.GENOTYPE_STATEMENT in m.STRAIN.quote
    assert "ubi4-**D**2::LEU2 (pUB146) (pUB100)" in m.GENOTYPE_STATEMENT
    assert isinstance(m.reference_genome(), StrainReferenceGenome)


def test_the_drop_log_counts_empty_cells_and_the_held_out_sd(
    dataset: m.DmsUbiquitinMavor2016Dataset,
) -> None:
    log = json.loads(
        (Path(dataset.preprocess_dir) / "dropped_records.json").read_text()
    )
    assert (log["source_records"], log["kept_records"], log["dropped_records"]) == (
        20,
        14,
        6,
    )
    empty, held_out = log["rules"]
    assert (empty["rule"], empty["n_records"]) == ("cell_without_value", 6)
    assert (held_out["rule"], held_out["n_records"]) == (
        "standard_deviation_held_out",
        6,
    )
    assert empty["items"][0] == {
        "condition": "DMSO",
        "rows": 4,
        "fitness_cells_with_value": 3,
        "fitness_cells_without_value": 1,
        "sd_cells_with_value_not_stored": 1,
    }
    assert [row["sd_cells_with_value_not_stored"] for row in empty["items"]] == [
        1,
        2,
        1,
        1,
        1,
    ]


def test_read_matrix_refuses_a_malformed_line_and_a_repeated_label(
    tmp_path: Path,
) -> None:
    good = tmp_path / "good.csv"
    good.write_text("Q2STOP , -0.5\nG75E , --\n")
    assert m.read_matrix(good) == {"Q2STOP": "-0.5", "G75E": "--"}
    assert m.valued(m.read_matrix(good)) == {"Q2STOP": -0.5}
    bad = tmp_path / "bad.csv"
    bad.write_text("Q2STOP,-0.5\n")
    with pytest.raises(ValueError, match="not a '<label> , <value>' line"):
        m.read_matrix(bad)
    twice = tmp_path / "twice.csv"
    twice.write_text("Q2STOP , -0.5\nQ2STOP , -0.25\n")
    with pytest.raises(ValueError, match="row label 'Q2STOP' is repeated"):
        m.read_matrix(twice)


def test_a_build_refuses_matrices_whose_row_labels_disagree(tmp_path: Path) -> None:
    root = _root(tmp_path)
    (root / "raw" / "HU_stdev.csv").write_text("G75E , --\nQ2STOP , --\n")
    with pytest.raises(RuntimeError) as err:
        m.DmsUbiquitinMavor2016Dataset(root=str(root))
    assert str(err.value) == (
        "HU_stdev.csv and HU_floored.csv do not carry the same row labels in the "
        "same order"
    )


def test_manifest_sha256_reads_a_record_and_refuses_an_unknown_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DATA_ROOT", str(tmp_path))
    mirror = m.raw_mirror_dir()
    assert mirror == tmp_path / "torchcell-raw" / m.CITATION_KEY
    mirror.mkdir(parents=True)
    (mirror / "manifest.json").write_text(
        json.dumps(
            {
                "citation_key": m.CITATION_KEY,
                "files": [
                    {
                        "path": m.DMSO_FLOORED_REL,
                        "role": "si_data",
                        "bytes": 1,
                        "sha256": m.DMSO_FLOORED_SHA256,
                    }
                ],
            }
        )
    )
    manifest = m.load_manifest()
    assert manifest_pin(manifest) == m.DMSO_FLOORED_SHA256
    with pytest.raises(KeyError, match="code/absent.csv is not in the raw-mirror"):
        m.manifest_sha256(manifest, "code/absent.csv")


def manifest_pin(manifest: Any) -> str:
    return m.manifest_sha256(manifest, m.DMSO_FLOORED_REL)


def test_the_class_declares_its_schema_classes_and_pins() -> None:
    dataset = m.DmsUbiquitinMavor2016Dataset.__new__(m.DmsUbiquitinMavor2016Dataset)
    assert dataset.experiment_class.__name__ == "EnvironmentResponseExperiment"
    assert dataset.reference_class.__name__ == (
        "EnvironmentResponseExperimentReference"
    )
    assert dataset.raw_file_names == list(m.RAW_PINS)
    assert len(m.RAW_PINS) == 10
    assert {c.fitness_file for c in m.CONDITIONS} | {
        c.sd_file for c in m.CONDITIONS
    } == set(m.RAW_PINS)
    assert dataset.preprocess_raw("unchanged") == "unchanged"
    with pytest.raises(NotImplementedError):
        dataset.create_experiment()
    assert m.DmsUbiquitinMavor2016Dataset.organism.value == "scerevisiae"
    assert sum(f for f, _ in m.RELEASED_VALUED_CELLS.values()) == 7007
    assert sum(sd for _, sd in m.RELEASED_VALUED_CELLS.values()) == 6262


def _library_root() -> str | None:
    data_root = os.environ.get("DATA_ROOT")
    if data_root is None:
        return None
    root = osp.join(data_root, "torchcell-library")
    return root if osp.isdir(osp.join(root, m.CITATION_KEY)) else None


def test_every_sourced_value_is_backed_by_its_verbatim_quote() -> None:
    root = _library_root()
    if root is None:
        pytest.skip("torchcell-library mirror not mounted")
    values = [value for value in vars(m).values() if isinstance(value, SourcedValue)]
    assert len(values) == 15
    for value in values:
        result = audit_sourced_value(value, root)
        assert result.passed, f"{value.value!r}: {result.message}"
    paper = Path(root, m.CITATION_KEY, m.PAPER_MD).read_text(encoding="utf-8")
    assert m.GENOTYPE_STATEMENT in paper


@pytest.mark.data
def test_the_real_release_gives_7007_records_with_the_released_values(
    tmp_path: Path,
) -> None:
    """Built from the pinned mirror: 5 x 1,596 = 7,980 fitness cells, 7,007 with a
    value, one record each; 973 empty cells; 6,262 standard deviations held out.
    """
    dataset = m.DmsUbiquitinMavor2016Dataset(
        root=str(tmp_path / "dms_ubiquitin_mavor2016")
    )
    assert len(dataset) == 7007
    by_condition: dict[str, dict[str, float]] = {}
    for i in range(len(dataset)):
        compound, variant, value = _row(dataset[i])
        by_condition.setdefault(compound, {})[variant] = value
    assert {name: len(cells) for name, cells in by_condition.items()} == {
        "dimethyl sulfoxide": 1449,
        "caffeine": 1405,
        "dithiothreitol": 1401,
        "hydroxyurea": 1389,
        "MG132": 1363,
    }
    assert by_condition["dimethyl sulfoxide"]["Q2STOP"] == -0.5
    assert by_condition["dimethyl sulfoxide"]["G76E"] == -0.395940749576
    assert by_condition["dimethyl sulfoxide"]["K11R"] == -0.00851454388943
    assert by_condition["dimethyl sulfoxide"]["M1M"] == 0.0
    assert by_condition["caffeine"]["K11R"] == -0.0102610462006
    assert by_condition["dithiothreitol"]["K11R"] == 0.00742779212367
    assert by_condition["hydroxyurea"]["K11R"] == -0.0913598881873
    assert by_condition["MG132"]["K48R"] == -0.439392698479
    assert by_condition["MG132"]["G76G"] == -0.00271609723826
    assert "M1STOP" not in by_condition["dimethyl sulfoxide"]
    assert "G76E" not in by_condition["MG132"]
    log = json.loads(
        (Path(dataset.preprocess_dir) / "dropped_records.json").read_text()
    )
    assert (log["source_records"], log["kept_records"], log["dropped_records"]) == (
        7980,
        7007,
        973,
    )
    assert log["rules"][1]["n_records"] == 6262
    assert {
        row["condition"]: (
            row["fitness_cells_with_value"],
            row["sd_cells_with_value_not_stored"],
        )
        for row in log["rules"][0]["items"]
    } == m.RELEASED_VALUED_CELLS
    assert all(row["rows"] == m.ROWS_PER_MATRIX for row in log["rules"][0]["items"])
