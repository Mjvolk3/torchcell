# tests/torchcell/verification/test_segregant_barcode_fitness.py
"""The Nguyen Ba 2022 verifier on the synthetic release: 4 strains, 18 conditions, 69
records (``tests/torchcell/datasets/scerevisiae/_nguyenba2022_release.py``).
"""

from __future__ import annotations

import copy
import hashlib
from pathlib import Path
from typing import Any

import pytest

from tests.torchcell.datasets.scerevisiae import _nguessan2025_release as panel
from tests.torchcell.datasets.scerevisiae import _nguyenba2022_release as rel
from torchcell.datasets.scerevisiae import nguyenba2022 as m
from torchcell.datasets.scerevisiae.bloom2019 import ParentAssemblyRefs
from torchcell.verification import runners
from torchcell.verification import segregant_barcode_fitness as v
from torchcell.verification.report import FindingClass, Provenance, VerificationReport
from torchcell.verification.sourced import SourcedValue

Dataset = m.SegregantFitnessNguyenBa2022Dataset


@pytest.fixture
def built(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Dataset:
    return rel.build(tmp_path, monkeypatch)


def _quote(tmp_path: Path) -> tuple[Path, SourcedValue]:
    library = tmp_path / "library"
    (library / "K").mkdir(parents=True, exist_ok=True)
    paper = library / "K" / "paper.md"
    paper.write_text("a verbatim sentence.\n")
    return library, SourcedValue(
        value=1,
        provenance=Provenance(
            source_uri="paper.md",
            citation_key="K",
            sha256=hashlib.sha256(paper.read_bytes()).hexdigest(),
        ),
        quote="verbatim sentence",
    )


def _parents(tmp_path: Path) -> list[dict[str, Any]]:
    refs = ParentAssemblyRefs.from_tier(str(tmp_path / "data_root"))
    return [parent.model_dump() for parent in m.build_parents(refs)]


def _verify(
    dataset: Dataset,
    tmp_path: Path,
    records: list[dict[str, Any]] | None = None,
    **overrides: Any,
) -> VerificationReport:
    library, quote = _quote(tmp_path)
    kwargs: dict[str, Any] = {
        "dataset_name": "nguyenba2022",
        "provenance": Provenance(source_uri="synthetic", citation_key="K"),
        "expected_count": rel.N_RECORDS,
        "raw_dir": dataset.raw_dir,
        "library_root": library,
        "raw_root": library,
        "expected_parents": _parents(tmp_path),
        "genome": panel.genome(),
        "sgd_genes": set(panel.GENES),
        "gene_set": {"YAL001C", "YCL001W"},
        "sourced": [quote],
        "release_sourced": [quote],
    }
    kwargs.update(overrides)
    stream = records if records is not None else runners.stream_records(dataset.root)
    return v.verify_segregant_barcode_fitness_streaming(stream, **kwargs)


def _by_name(report: VerificationReport) -> dict[str, Any]:
    return {r.name: r for r in report.results}


def _records(dataset: Dataset) -> list[dict[str, Any]]:
    return copy.deepcopy(list(runners.stream_records(dataset.root)))


def test_every_rule_passes_on_the_synthetic_build(
    built: Dataset, tmp_path: Path
) -> None:
    report = _verify(built, tmp_path)
    results = _by_name(report)
    assert sorted(name for name, r in results.items() if not r.passed) == []
    assert report.passed
    assert results["count"].details == {
        "observed": 69,
        "expected": 69,
        "released_rows": 72,
    }
    assert results["pair_uniqueness"].details["n_pairs"] == 69
    by_condition = results["condition_counts"].details["records_by_condition"]
    assert by_condition == rel.EXPECTED_STORED
    assert (by_condition["30C"], by_condition["li"], by_condition["23C"]) == (3, 3, 4)
    assert results["strain_membership"].details["n_stored_strains"] == 4
    # the two head rows of geno_data_1 and the single rows of geno_data_2 and 3
    assert results["mosaic_round_trip"].details["n_checked"] == 4
    assert results["mosaic_round_trip"].details["worst_posterior_error"] <= 0.025
    for name in ("parents_pinned", "marker_reference", "gene_containment_sgd"):
        assert results[name].finding_class is FindingClass.report


def test_the_copied_records_pass_like_the_interned_stream(
    built: Dataset, tmp_path: Path
) -> None:
    """Records that share no object (no interning) verify the same way."""
    assert _verify(built, tmp_path, _records(built)).passed


def test_count_and_condition_counts_catch_a_dropped_record(
    built: Dataset, tmp_path: Path
) -> None:
    results = _by_name(_verify(built, tmp_path, _records(built)[1:]))
    assert not results["count"].passed
    assert results["condition_counts"].details["off_conditions"] == {
        "23C": {"stored": 3, "released": 4}
    }


def test_pair_uniqueness_catches_a_record_stored_twice(
    built: Dataset, tmp_path: Path
) -> None:
    records = _records(built)
    results = _by_name(_verify(built, tmp_path, [*records, records[0]]))
    assert results["pair_uniqueness"].details["n_duplicated"] == 1
    assert not results["pair_uniqueness"].passed


def test_value_fidelity_catches_a_changed_fitness_and_a_changed_error(
    built: Dataset, tmp_path: Path
) -> None:
    records = _records(built)
    records[0]["experiment"]["phenotype"]["environment_response"] = 0.5
    records[1]["experiment"]["phenotype"]["environment_response_uncertainty"] = 0.5
    result = _by_name(_verify(built, tmp_path, records))["value_fidelity"]
    assert result.details["n_mismatch"] == 2
    assert result.details["examples"][0] == {
        "strain": 0,
        "condition": "23C",
        "stored": [0.5, 0.001],
        "released": ["-0.01", "0.001"],
    }


def test_a_record_for_a_released_nan_row_is_a_value_mismatch(
    built: Dataset, tmp_path: Path
) -> None:
    """Strain 0 has no fitness in 30C; a record claiming one cannot match ``nan``."""
    records = _records(built)
    by_30c = next(
        r
        for r in records
        if r["experiment"]["genotype"]["segregant_id"] == "1"
        and r["experiment"]["environment"]["temperature"]["value"] == 30.0
        and not r["experiment"]["environment"]["perturbations"]
        and r["experiment"]["environment"]["media"]
        == records[0]["experiment"]["environment"]["media"]
    )
    forged = copy.deepcopy(by_30c)
    forged["experiment"]["genotype"] = copy.deepcopy(
        records[0]["experiment"]["genotype"]
    )
    results = _by_name(_verify(built, tmp_path, [*records, forged]))
    assert results["value_fidelity"].details["examples"][0]["released"] == [
        "nan",
        "nan",
    ]
    assert results["condition_counts"].details["off_conditions"] == {
        "30C": {"stored": 4, "released": 3}
    }


def test_strain_membership_catches_a_strain_outside_the_table(
    built: Dataset, tmp_path: Path
) -> None:
    records = _records(built)
    records[0]["experiment"]["genotype"]["segregant_id"] = "99"
    results = _by_name(_verify(built, tmp_path, records))
    assert results["strain_membership"].details["unknown"] == [99]
    assert not results["value_fidelity"].passed


def test_mosaic_rules_catch_a_dropped_block_and_a_flipped_parent(
    built: Dataset, tmp_path: Path
) -> None:
    records = _records(built)
    blocks = records[0]["experiment"]["genotype"]["blocks"]
    flipped = records[-1]["experiment"]["genotype"]["blocks"]
    for record in records:
        genotype = record["experiment"]["genotype"]
        if genotype["segregant_id"] == "0":
            genotype["blocks"] = blocks[:-1]
        if genotype["segregant_id"] == "3":
            genotype["blocks"] = [{**b, "parent": 1} for b in flipped]
        if genotype["segregant_id"] == "2":
            genotype["marker_matrix_sha256"] = "0" * 64
    results = _by_name(_verify(built, tmp_path, records))
    assert results["mosaic_invariants"].details["failures"] == [
        "0: blocks do not span every SNP",
        "2: not a pinned geno file",
    ]
    assert results["mosaic_round_trip"].details["failures"] == [
        "0: blocks cover 3 of 4 markers",
        "3",
    ]


def test_one_strain_with_two_genotypes_is_refused(
    built: Dataset, tmp_path: Path
) -> None:
    records = _records(built)
    # the copied records of one strain still share one genotype object
    other = copy.deepcopy(records[1]["experiment"]["genotype"])
    other["call_method"] = "another call"
    records[1]["experiment"]["genotype"] = other
    result = _by_name(_verify(built, tmp_path, records))["mosaic_invariants"]
    assert result.details["failures"] == ["0: two different genotypes"]


def test_conditions_documented_catches_another_environment(
    built: Dataset, tmp_path: Path
) -> None:
    records = _records(built)
    other = copy.deepcopy(records[0]["experiment"]["environment"])
    other["temperature"]["value"] = 24.0
    records[0]["experiment"]["environment"] = other
    results = _by_name(_verify(built, tmp_path, records))
    assert results["conditions_documented"].details == {
        "n_unknown_environment": 1,
        "unseen": [],
    }
    assert not results["conditions_documented"].passed


def test_phenotype_statement_and_reference_zero_catch_drift(
    built: Dataset, tmp_path: Path
) -> None:
    records = _records(built)
    records[0]["experiment"]["phenotype"]["n_samples"] = 3
    records[1]["reference"]["phenotype_reference"]["environment_response"] = 0.1
    results = _by_name(_verify(built, tmp_path, records))
    assert results["phenotype_statement"].details["n_failures"] == 1
    assert results["reference_zero"].details["worst"] == 0.1
    assert not results["reference_zero"].passed


def test_sourced_values_catch_a_quote_that_left_the_bytes(
    built: Dataset, tmp_path: Path
) -> None:
    _, quote = _quote(tmp_path)
    bad = quote.model_copy(update={"quote": "not in the paper"})
    result = _by_name(_verify(built, tmp_path, release_sourced=[bad]))["sourced_values"]
    assert not result.passed and len(result.details["failures"]) == 1


def test_genome_findings_report_and_never_gate(built: Dataset, tmp_path: Path) -> None:
    parents = _parents(tmp_path)
    parents[1]["peter_strain_id"] = "ZZZ"
    report = _verify(built, tmp_path, expected_parents=parents, sgd_genes={"YAL001C"})
    results = _by_name(report)
    assert not results["parents_pinned"].passed
    assert results["gene_containment_sgd"].details["outside_reference"] == ["YCL001W"]
    assert report.passed


def test_read_head_posteriors_takes_the_first_rows_of_each_file(built: Dataset) -> None:
    head = v.read_head_posteriors(built.raw_dir, [1, 3, 0, 2], 1)
    assert sorted(head) == [0, 2, 3]
    assert head[0].tolist() == [0.99, 0.97, 0.20, 0.98]


def test_verify_build_reads_the_registry_entry_and_the_store(
    built: Dataset, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``verify_build`` passes the registry's provenance and count, the store's gene
    set and the genomes-tier parents to the verifier.
    """
    import torchcell.verification.segregant_barcode_fitness as module

    captured: dict[str, Any] = {}

    def fake(records: Any, **kwargs: Any) -> str:
        captured.update(kwargs)
        captured["n"] = len(list(records))
        return "report"

    monkeypatch.setattr(module, "verify_segregant_barcode_fitness_streaming", fake)
    monkeypatch.setattr(m, "SCerevisiaeGenome", lambda **kwargs: kwargs)
    monkeypatch.setattr(runners, "_sgd_gene_set", lambda root: {"YAL001C"})
    data_root = str(tmp_path / "data_root")
    assert m.verify_build(built.root, data_root=data_root) == "report"
    spec = runners.SEGREGANT_GROWTH_DATASETS["nguyenba2022"]
    assert captured["n"] == 69
    assert captured["dataset_name"] == "nguyenba2022"
    assert captured["expected_count"] == spec["expected_count"] == 1760473
    assert captured["provenance"] is spec["provenance"]
    assert captured["raw_dir"] == f"{built.root}/raw"
    assert captured["library_root"] == f"{data_root}/torchcell-library"
    assert captured["raw_root"] == f"{data_root}/torchcell-raw"
    assert captured["expected_parents"] == _parents(tmp_path)
    assert captured["gene_set"] == {"YAL001C", "YCL001W"}
    assert captured["sgd_genes"] == {"YAL001C"}
    assert captured["genome"] == {
        "genome_root": f"{data_root}/data/sgd/genome",
        "go_root": f"{data_root}/data/go",
        "overwrite": False,
    }
    assert captured["sourced"] == m.sourced_values()
    assert captured["release_sourced"] == list(m.RELEASE_SOURCED.values())


def test_the_family_runner_dispatches_to_the_loaders_verify_build(
    built: Dataset, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``run_segregant_growth`` gates this entry with ``verify_build`` and writes its
    report under the store's ``preprocess/``.
    """
    data_root = tmp_path / "data_root"
    spec = dict(runners.SEGREGANT_GROWTH_DATASETS["nguyenba2022"])
    spec["root"] = str(Path(built.root).relative_to(tmp_path))
    monkeypatch.setattr(runners, "SEGREGANT_GROWTH_DATASETS", {"nguyenba2022": spec})
    monkeypatch.setattr(runners, "_sgd_gene_set", lambda root: set(panel.GENES))
    monkeypatch.setattr(
        "torchcell.sequence.genome.scerevisiae.SCerevisiaeGenome",
        lambda **kwargs: panel.genome(),
    )
    calls: list[tuple[str, str]] = []

    def fake_verify_build(dataset_root: str, *, data_root: str) -> VerificationReport:
        calls.append((dataset_root, data_root))
        return _verify(built, tmp_path)

    monkeypatch.setattr(m, "verify_build", fake_verify_build)
    assert runners.run_segregant_growth(str(tmp_path)) is True
    assert calls == [(built.root, str(tmp_path))]
    assert data_root.exists()
    report = Path(built.root) / "preprocess" / "verification_report.json"
    assert VerificationReport.model_validate_json(report.read_text()).passed
