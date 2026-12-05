# tests/torchcell/verification/test_pooled_growth_selection.py
# [[tests.torchcell.verification.test_pooled_growth_selection]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/verification/test_pooled_growth_selection.py
"""The pooled growth-selection verifier's levels, and the runner that calls them (#1454).

Each level is held against hand-built records, so a failure names the rule rather than
the dataset; the runner is then run end to end over a small store built from schema
objects by the loader's own ``genotype`` / ``phenotype`` / ``environment`` builders, with
the released table replaced by the rows that store was built from.
"""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any

import lmdb
import pandas as pd
import pytest

import torchcell.datasets.scerevisiae.cuperus2017 as cuperus
from torchcell.datamodels.schema import (
    PooledGrowthSelectionReporterExperiment,
    PooledGrowthSelectionReporterExperimentReference,
)
from torchcell.verification import pooled_growth_selection as pgs
from torchcell.verification import runners
from torchcell.verification.report import Provenance

SEQUENCE = "ACGT" * 12 + "AA"


def _record(**phenotype: Any) -> dict[str, Any]:
    """One record shaped like a stored one, with the phenotype fields overridden."""
    base: dict[str, Any] = {
        "log2_growth_rate": 0.5,
        "input_reads": 40,
        "selection_reads": 60,
        "selection_units": "log2 enrichment",
        "sequence_id": SEQUENCE,
        "readout": "growth_selection",
        "reporter_gene": "HIS3",
        "provenance_gaps": [
            {"field": "log2_growth_rate_uncertainty"},
            {"field": "log2_growth_rate_uncertainty_type"},
        ],
    }
    base.update(phenotype)
    return {
        "experiment": {
            "phenotype": base,
            "genotype": {
                "perturbations": [
                    {"utr_variant_id": base["sequence_id"], "utr_sequence": SEQUENCE}
                ]
            },
        }
    }


def test_units_declared_accepts_the_growth_selection_member() -> None:
    """The growth-selection readout passes and the readout census is in the report."""
    result = pgs._l3_units_declared([_record(), _record()])
    assert result.passed
    assert result.details == {
        "n_records": 2,
        "n_missing": 0,
        "readouts": {"growth_selection": 2},
        "not_growth_selection": {},
    }
    assert pgs.GROWTH_SELECTION_READOUTS == frozenset({"growth_selection"})


def test_units_declared_refuses_a_sort_seq_readout_and_missing_units() -> None:
    """A sort-seq member is another technology; blank units are an undeclared number."""
    result = pgs._l3_units_declared(
        [_record(readout="sort_seq_fluorescence"), _record(selection_units=" ")]
    )
    assert not result.passed
    assert result.details["n_missing"] == 1
    assert result.details["not_growth_selection"] == {"sort_seq_fluorescence": 1}


def test_sequence_is_the_genotype_passes_and_counts_the_lengths() -> None:
    """The UTR on the genotype is the record's own, and its length is censused."""
    result = pgs._l3_sequence_is_the_genotype([_record(), _record()])
    assert result.passed
    assert result.details["sequence_lengths"] == {50: 2}
    assert result.details["n_problems"] == 0


def test_sequence_is_the_genotype_refuses_each_break() -> None:
    """A mismatched id, an ambiguous base and a second UTR each fail, each named."""
    mismatched = _record()
    mismatched["experiment"]["genotype"]["perturbations"][0]["utr_variant_id"] = "x"
    ambiguous = _record()
    ambiguous["experiment"]["genotype"]["perturbations"][0]["utr_sequence"] = "ACGN"
    doubled = _record()
    doubled["experiment"]["genotype"]["perturbations"] *= 2
    result = pgs._l3_sequence_is_the_genotype([mismatched, ambiguous, doubled])
    assert not result.passed
    assert [problem["why"] for problem in result.details["problems"]] == [
        "the genotype's variant id is not the phenotype's sequence id",
        "the UTR sequence is not unambiguous ACGT",
        "2 UTR-bearing perturbations",
    ]
    assert result.details["n_problems"] == 3


def test_uncertainty_is_typed_or_gapped_counts_both_honest_forms() -> None:
    """A typed uncertainty and a typed gap both pass; a silent None does not."""
    typed = _record(log2_growth_rate_uncertainty_type="sample_sd", provenance_gaps=[])
    result = pgs._l3_uncertainty_is_typed_or_gapped([typed, _record()])
    assert result.passed
    assert (result.details["n_typed"], result.details["n_gapped"]) == (1, 1)
    silent = pgs._l3_uncertainty_is_typed_or_gapped(
        [_record(sequence_id="S", provenance_gaps=None)]
    )
    assert not silent.passed
    assert silent.details["silent"] == ["S"]
    assert silent.details["n_silent"] == 1


def test_released_values_compares_value_and_both_read_counts() -> None:
    """The store equals the release on the enrichment and on each read count."""
    released = {"A": (0.5, 40, 60), "B": (-1.25, 7, 0)}
    records = [
        _record(sequence_id="A"),
        _record(
            sequence_id="B", log2_growth_rate=-1.25, input_reads=7, selection_reads=0
        ),
    ]
    result = pgs.l2_released_values(records, released)
    assert result.passed
    assert result.details["max_abs_delta"] == 0.0
    assert result.details["n_released"] == 2


def test_released_values_refuses_drift_strays_and_unstored_rows() -> None:
    """A changed read count, a sequence outside the release and a lost row all fail."""
    released = {"A": (0.5, 40, 60), "B": (0.5, 40, 60), "C": (0.5, 40, 60)}
    records = [
        _record(sequence_id="A", selection_reads=61),
        _record(sequence_id="B", log2_growth_rate=0.75),
        _record(sequence_id="Z"),
    ]
    result = pgs.l2_released_values(records, released)
    assert not result.passed
    assert result.details["n_drifted"] == 2
    assert result.details["drifted"] == [
        {"sequence_id": "A", "delta": 0.0},
        {"sequence_id": "B", "delta": 0.25},
    ]
    assert result.details["not_in_release"] == ["Z"]
    assert result.details["n_released_not_stored"] == 1


def test_read_depth_reports_rather_than_requires() -> None:
    """Thinly read sequences are reported, never failed; an empty store says so."""
    result = pgs.l4_read_depth(
        [_record(input_reads=3, selection_reads=0), _record(), _record()]
    )
    assert result.passed
    assert result.details == {
        "n_records": 3,
        "min_input_reads": 3,
        "median_input_reads": 40,
        "min_selection_reads": 0,
        "median_selection_reads": 60,
        "n_zero_selection_reads": 1,
    }
    empty = pgs.l4_read_depth([])
    assert empty.passed
    assert empty.message == "no records"


ROWS = [
    ("YAL001C:38:0", "AGAGGACGTTTGGTTGAAGCCAACTAGCCACAAGAAAA", 0.25, 120, 150),
    ("YAL002W:50:0", "ACGT" * 12 + "AC", -1.5, 30, 4),
    ("YAL003W:12:3", "ACGTACGTACGT", 2.0, 9, 0),
]


def _table(library_id: str, random: bool) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "sequence_id": [row[1] if random else row[0] for row in ROWS],
            "utr_sequence": [row[1] for row in ROWS],
            "log2_growth_rate": [row[2] for row in ROWS],
            "input_reads": [row[3] for row in ROWS],
            "selection_reads": [row[4] for row in ROWS],
            "library_id": library_id,
        }
    )


def _build_store(root: Path, table: pd.DataFrame, dataset_name: str) -> None:
    """Write the records the loader's ``process`` would, from the same builders."""
    (root / "processed").mkdir(parents=True)
    env = cuperus.environment()
    reference_genome = cuperus._genome_reference()
    store = lmdb.open(str(root / "processed" / "lmdb"), map_size=int(1e8))
    with store.begin(write=True) as txn:
        for index, row in enumerate(table.itertuples(index=False)):
            measured = cuperus.phenotype(
                float(row.log2_growth_rate),  # type: ignore[arg-type]
                int(row.input_reads),  # type: ignore[arg-type]
                int(row.selection_reads),  # type: ignore[arg-type]
                str(row.sequence_id),
                str(row.library_id),
            )
            experiment = PooledGrowthSelectionReporterExperiment(
                dataset_name=dataset_name,
                genotype=cuperus.genotype(str(row.sequence_id), str(row.utr_sequence)),
                environment=env,
                phenotype=measured,
            )
            reference = PooledGrowthSelectionReporterExperimentReference(
                dataset_name=dataset_name,
                genome_reference=reference_genome,
                environment_reference=env.model_copy(),
                phenotype_reference=measured,
            )
            txn.put(
                f"{index}".encode(),
                pickle.dumps(
                    {
                        "experiment": experiment.model_dump(),
                        "reference": reference.model_dump(),
                        "publication": cuperus._publication().model_dump(),
                    }
                ),
            )
    store.close()


@pytest.mark.parametrize(
    ("name", "random", "dataset_name"),
    [
        ("random_utr_growth_cuperus2017", True, "RandomUtrGrowthCuperus2017Dataset"),
        ("native_utr_growth_cuperus2017", False, "NativeUtrGrowthCuperus2017Dataset"),
    ],
)
def test_the_runner_verifies_a_store_against_its_released_table(
    name: str,
    random: bool,
    dataset_name: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Every level passes on a faithful store, and L2 fails when a row is not stored."""
    spec = runners.POOLED_GROWTH_SELECTION_DATASETS[name]
    table = _table(
        cuperus.RANDOM_LIBRARY_ID if random else cuperus.NATIVE_LIBRARY_ID, random
    )
    root = tmp_path / spec["root"]
    _build_store(root, table, dataset_name)
    read: list[str] = []

    def fake_reader(path: str | Path) -> pd.DataFrame:
        read.append(str(path))
        return table

    monkeypatch.setattr(
        cuperus, "read_random" if random else "read_native", fake_reader
    )
    monkeypatch.setitem(spec, "expected_count", len(ROWS))
    report = runners.verify_pooled_growth_selection_dataset(name, str(tmp_path))
    raw_name = cuperus.RANDOM_NAME if random else cuperus.NATIVE_NAME
    assert read == [str(root / "raw" / raw_name)]
    assert report.dataset_name == dataset_name
    assert report.passed, report.summary()
    assert [result.name for result in report.results][:9] == [
        "structural",
        "count",
        "sequence_uniqueness",
        "value_fidelity",
        "units_declared",
        "sequence_is_the_genotype",
        "uncertainty_is_typed_or_gapped",
        "released_values",
        "read_depth",
    ]
    by_name = {result.name: result for result in report.results}
    assert by_name["count"].details == {"observed": 3, "expected": 3}
    assert by_name["sequence_is_the_genotype"].details["sequence_lengths"] == {
        38: 1,
        50: 1,
        12: 1,
    }
    assert by_name["read_depth"].details["n_zero_selection_reads"] == 1

    # The release now lists a row the store does not hold: L2 must fail.
    extra = pd.concat(
        [table, table.iloc[[0]].assign(sequence_id="ACGTTTTT")], ignore_index=True
    )
    monkeypatch.setattr(
        cuperus, "read_random" if random else "read_native", lambda path: extra
    )
    failing = runners.verify_pooled_growth_selection_dataset(
        name, str(tmp_path), abs_root=str(root)
    )
    assert not failing.passed
    lost = {result.name: result for result in failing.results}["released_values"]
    assert lost.details["n_released_not_stored"] == 1


def test_run_pooled_growth_selection_writes_one_report_per_store(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The family runner verifies both stores and is False when either fails."""
    from torchcell.verification.report import Level, LevelResult, VerificationReport

    written: list[str] = []

    def fake_verify(name: str, data_root: str) -> VerificationReport:
        report = VerificationReport(
            dataset_name=name, provenance=Provenance(source_uri="x")
        )
        report.add(
            LevelResult(
                level=Level.L1,
                name="count",
                passed=name.startswith("random"),
                message=name,
            )
        )
        return report

    def fake_write(report: VerificationReport, out_dir: str) -> str:
        written.append(out_dir)
        return out_dir

    monkeypatch.setattr(runners, "verify_pooled_growth_selection_dataset", fake_verify)
    monkeypatch.setattr(runners, "_write_report", fake_write)
    assert runners.run_pooled_growth_selection("/root") is False
    assert written == [
        "/root/data/torchcell/random_utr_growth_cuperus2017/preprocess",
        "/root/data/torchcell/native_utr_growth_cuperus2017/preprocess",
    ]
    assert "wrote" in capsys.readouterr().out
