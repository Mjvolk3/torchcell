# tests/torchcell/verification/test_promoter_activity_yeast_runner.py
# [[tests.torchcell.verification.test_promoter_activity_yeast_runner]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/verification/test_promoter_activity_yeast_runner.py
"""The yeast promoter-activity family in ``torchcell.verification.runners``.

Stores are written the way the loaders write theirs (``<root>/processed/lmdb``, one
pickled ``{"experiment", "reference"}`` dump per key), with records composed from the
Duveau 2021 loader's own builders, so the runner is exercised on the released shape.
"""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any

import lmdb
import pytest

import torchcell.datasets.scerevisiae.duveau2021 as duveau
import torchcell.verification.sourced as sourced
from torchcell.datamodels.schema import (
    Genotype,
    PromoterActivityExperiment,
    PromoterActivityExperimentReference,
)
from torchcell.verification import runners
from torchcell.verification.report import Level, LevelResult
from torchcell.verification.sourced import SourcedValue

SINGLE = "promoter_activity_single_site_duveau2021"
EMS = "promoter_activity_ems_duveau2021"
RETEST = "promoter_activity_ems_retest_duveau2021"
# Keren 2013 (#1462) shares the family; its own runner tests live with its loader.
KEREN = "promoter_reporter_keren2013"
DUVEAU = (SINGLE, EMS, RETEST)


def _record(strain: str, value: float) -> dict[str, Any]:
    env = duveau.environment()
    experiment = PromoterActivityExperiment(
        dataset_name=SINGLE,
        genotype=Genotype(perturbations=[duveau.reporter("YPW1139")]),
        environment=env,
        phenotype=duveau.phenotype(value, 0.01, 4, strain),
    )
    reference = PromoterActivityExperimentReference(
        dataset_name=SINGLE,
        genome_reference=duveau.genome_reference("YPW1139"),
        environment_reference=env.model_copy(),
        phenotype_reference=duveau.reference_phenotype("YPW1139"),
    )
    return {"experiment": experiment.model_dump(), "reference": reference.model_dump()}


def _write_store(root: Path, records: list[dict[str, Any]]) -> None:
    lmdb_dir = root / "processed" / "lmdb"
    lmdb_dir.mkdir(parents=True)
    env = lmdb.open(str(lmdb_dir), map_size=int(5e7))
    with env.begin(write=True) as txn:
        for index, record in enumerate(records):
            txn.put(f"{index}".encode(), pickle.dumps(record))
    env.close()


def _by_name(report: Any) -> dict[str, LevelResult]:
    return {result.name: result for result in report.results}


def test_registry_pins_the_three_duveau_stores_and_their_released_counts() -> None:
    registry = runners.PROMOTER_ACTIVITY_DATASETS
    assert {name: spec["expected_count"] for name, spec in registry.items()} == {
        SINGLE: 41,
        EMS: 97,
        RETEST: 40,
        KEREN: 8413,
    }
    assert {name: spec["dataset_class"] for name, spec in registry.items()} == {
        SINGLE: duveau.PromoterActivitySingleSiteDuveau2021Dataset.__name__,
        EMS: duveau.PromoterActivityEmsDuveau2021Dataset.__name__,
        RETEST: duveau.PromoterActivityEmsRetestDuveau2021Dataset.__name__,
        KEREN: "PromoterReporterKeren2013Dataset",
    }
    assert {registry[name]["loader_module"] for name in DUVEAU} == {duveau.__name__}
    assert registry[SINGLE]["provenance"].sha256 == duveau.SINGLE_SITE_SHA256
    assert registry[EMS]["provenance"].sha256 == duveau.EMS_SHA256
    assert registry[RETEST]["provenance"].sha256 == duveau.SINGLE_SITE_SHA256
    assert {registry[name]["provenance"].citation_key for name in DUVEAU} == {
        duveau.CITATION_KEY
    }


def test_a_store_of_41_distinct_strains_passes_without_opening_the_genome(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def no_genome(data_root: str) -> Any:
        raise AssertionError("no record names a promoter gene to resolve")

    monkeypatch.setattr(runners, "_genome", no_genome)
    root = tmp_path / "data/torchcell" / SINGLE
    _write_store(root, [_record(f"S{i}", 0.5 + i / 100) for i in range(41)])
    report = runners.verify_promoter_activity_dataset(SINGLE, str(tmp_path))
    assert report.passed
    assert report.dataset_name == "PromoterActivitySingleSiteDuveau2021Dataset"
    results = _by_name(report)
    assert results["count"].passed
    assert results["promoter_gene_is_a_locus"].details["n_null_records"] == 41
    # No library mirror under this data root, so no quote audit ran.
    assert len(report.results) == 7


def test_a_short_store_and_a_repeated_strain_each_fail_their_own_rule(
    tmp_path: Path,
) -> None:
    root = tmp_path / "store"
    _write_store(root, [_record("S0", 0.9), _record("S0", 1.1)])
    report = runners.verify_promoter_activity_dataset(
        SINGLE, str(tmp_path), abs_root=str(root)
    )
    results = _by_name(report)
    assert not report.passed
    assert not results["count"].passed
    assert not results["reading_uniqueness"].passed
    assert results["value_fidelity"].passed


def test_every_sourced_value_of_the_loader_is_audited_when_the_library_is_mounted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    audited: list[tuple[str, str]] = []

    def audit(value: SourcedValue, library_root: str) -> LevelResult:
        audited.append((value.quote, library_root))
        return LevelResult(
            level=Level.L3, name=f"quote_{len(audited)}", passed=True, message="ok"
        )

    monkeypatch.setattr(sourced, "audit_sourced_value", audit)
    (tmp_path / "torchcell-library").mkdir()
    root = tmp_path / "store"
    _write_store(root, [_record(f"S{i}", 1.0) for i in range(41)])
    report = runners.verify_promoter_activity_dataset(
        SINGLE, str(tmp_path), abs_root=str(root)
    )
    expected = [
        value.quote
        for value in vars(duveau).values()
        if isinstance(value, SourcedValue)
    ]
    assert len(expected) == 16
    assert audited == [
        (quote, str(tmp_path / "torchcell-library")) for quote in expected
    ]
    assert len(report.results) == 7 + 16
    assert report.passed


def test_run_promoter_activity_writes_one_report_per_store_and_ands_the_verdicts(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    # The run loop over Duveau 2021's three stores; Keren 2013's store is not built here.
    monkeypatch.setattr(
        runners,
        "PROMOTER_ACTIVITY_DATASETS",
        {name: runners.PROMOTER_ACTIVITY_DATASETS[name] for name in DUVEAU},
    )
    single = tmp_path / "data/torchcell" / SINGLE
    ems = tmp_path / "data/torchcell" / EMS
    retest = tmp_path / "data/torchcell" / RETEST
    _write_store(single, [_record(f"S{i}", 1.0) for i in range(41)])
    _write_store(ems, [_record(f"E{i}", 1.0) for i in range(92)])
    _write_store(retest, [_record(f"R{i}", 1.0) for i in range(40)])
    assert runners.run_promoter_activity(str(tmp_path)) is False
    assert (single / "preprocess" / "verification_report.json").is_file()
    assert (ems / "preprocess" / "verification_report.json").is_file()
    assert (retest / "preprocess" / "verification_report.json").is_file()
    assert capsys.readouterr().out.count("-> wrote") == 3

    _write_store(
        tmp_path / "second/data/torchcell" / SINGLE,
        [_record(f"S{i}", 1.0) for i in range(41)],
    )
    _write_store(
        tmp_path / "second/data/torchcell" / EMS,
        [_record(f"E{i}", 1.0) for i in range(97)],
    )
    _write_store(
        tmp_path / "second/data/torchcell" / RETEST,
        [_record(f"R{i}", 1.0) for i in range(40)],
    )
    assert runners.run_promoter_activity(str(tmp_path / "second")) is True
