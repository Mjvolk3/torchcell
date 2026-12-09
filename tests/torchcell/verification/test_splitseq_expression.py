# tests/torchcell/verification/test_splitseq_expression.py
# [[tests.torchcell.verification.test_splitseq_expression]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/verification/test_splitseq_expression.py
"""``verify_splitseq_expression_streaming`` on the miniature Brettner 2024 release.

The store is built by the loader itself from the miniature
(``_brettner2024_release.py``: fourteen barcode combinations with a count, six stored
and eight held out) and read back the way the runner reads it, so a clean store passes
every gate; each defect below is then one edit to those records or to a pin, and the
test names the rules it must fail.
"""

from __future__ import annotations

import copy
import hashlib
from pathlib import Path
from typing import Any

import pytest

from tests.torchcell.datasets.scerevisiae import _brettner2024_release as rel
from torchcell.datasets.scerevisiae import brettner2024 as b
from torchcell.verification import runners
from torchcell.verification import splitseq_expression as v
from torchcell.verification.report import FindingClass, Provenance, VerificationReport

Record = dict[str, Any]
PROV = Provenance(source_uri="test://miniature", citation_key=b.CITATION_KEY)
SGD = {"YAL001C", "YBR002W"}
RELEASED = 14
RULES = [
    "structural",
    "count",
    "combination_uniqueness",
    "release_accounting",
    "raw_pins",
    "release_fidelity",
    "reference_fidelity",
    "release_totals",
    "measurement_type_consistent",
    "feature_universe",
    "conditions_documented",
    "sourced_values",
    "provenance_gaps",
    "canonical_gene_names",
    "uncertainty_sanity",
    "compound_identity",
    "media_compound_identity",
    "media_membership",
    "feature_containment",
]


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class Store:
    """The miniature's raw dir, library mirror and the records the loader built."""

    def __init__(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """Install the miniature, state every quote in its sources, build the store."""
        self.root = rel.install(tmp_path, monkeypatch)
        self.raw = self.root / "raw"
        script = self.raw / b.SCRIPT_NAME
        script.write_text(script.read_text() + "\n".join(b.SCRIPT_QUOTES) + "\n")
        monkeypatch.setitem(b.RAW_FILES, b.SCRIPT_NAME, _sha(script))
        self.library = tmp_path / "torchcell-library"
        paper = self.library / b.CITATION_KEY / b.PAPER_MD
        paper.parent.mkdir(parents=True)
        paper.write_text("\n\n".join(b.PAPER_QUOTES) + "\n", encoding="utf-8")
        monkeypatch.setattr(b, "PAPER_MD_SHA256", _sha(paper))
        self.paper = paper
        dataset = b.GrowthCurveSplitSeqBrettner2024Dataset(root=str(self.root))
        assert len(dataset) == 6
        dataset.close_lmdb()
        self.records: list[Record] = list(runners.stream_records(str(self.root)))

    def edited(self) -> list[Record]:
        """A deep copy of the clean records, to put one defect into."""
        return copy.deepcopy(self.records)

    def verify(
        self, records: list[Record] | None = None, **overrides: Any
    ) -> VerificationReport:
        """Run the verifier on the records (the clean ones by default)."""
        kwargs: dict[str, Any] = {
            "dataset_name": "ds",
            "provenance": PROV,
            "expected_count": 6,
            "expected_released": RELEASED,
            "expected_held_out": dict(rel.HELD_OUT),
            "raw_dir": self.raw,
            "library_root": self.library,
            "sgd_genes": SGD,
            "min_feature_containment": 0.4,
        }
        kwargs.update(overrides)
        return v.verify_splitseq_expression_streaming(
            self.records if records is None else records, **kwargs
        )


@pytest.fixture
def store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Store:
    return Store(tmp_path, monkeypatch)


def _failed(report: VerificationReport) -> list[str]:
    return [r.name for r in report.results if not r.passed]


def _by_name(report: VerificationReport, name: str) -> Any:
    return next(r for r in report.results if r.name == name)


def _index(records: list[Record], library: str, column: int) -> int:
    barcode = rel.LIBRARIES[library][1][column][0]
    return next(
        i
        for i, r in enumerate(records)
        if r["experiment"]["phenotype"]["barcodes"] == [barcode]
        and r["experiment"]["phenotype"]["barcode_libraries"] == [library]
    )


def test_a_clean_store_passes_every_rule(store: Store) -> None:
    report = store.verify()
    assert sorted(r.name for r in report.results) == sorted(RULES)
    assert _failed(report) == []
    assert report.passed is True
    assert _by_name(report, "structural").details["n_references"] == 2
    assert _by_name(report, "combination_uniqueness").details["n_combinations"] == 6
    assert _by_name(report, "release_accounting").details == {
        "n_released": 14,
        "n_stored": 6,
        "n_held_out": 8,
        "held_out": rel.HELD_OUT,
    }
    totals = _by_name(report, "release_totals").details
    assert (totals["record_entries"], totals["released_entries"]) == (12, 12)
    assert totals["record_umis"] == totals["released_umis"]
    assert totals["record_umis"] == pytest.approx(15.5285714)
    assert _by_name(report, "conditions_documented").details["records_per_hours"] == {
        "17": 4,
        "19": 1,
        "23": 1,
    }
    assert _by_name(report, "feature_universe").details["expected"] == [
        (5, rel.UNIVERSE_SHA256)
    ]
    assert _by_name(report, "sourced_values").details["n_audited"] == len(
        b.PAPER_QUOTES
    ) + len(b.SCRIPT_QUOTES)
    assert _by_name(report, "reference_fidelity").details["n_references"] == 2


def test_the_release_is_classified_with_the_loaders_rule(store: Store) -> None:
    release = v.Release(store.raw)
    assert release.n_released == RELEASED
    assert dict(release.held_out) == rel.HELD_OUT
    assert sorted(release.stored) == sorted(
        (library, rel.LIBRARIES[library][1][column][0])
        for library, column, *_ in rel.STORED
    )
    assert release.strains == ["BY4741", "S288C"]
    assert sorted(release.libraries) == ["exp3s1", "exp3s2"]
    assert release.universes == {(5, rel.UNIVERSE_SHA256)}
    pooled = release.reference_phenotype("BY4741")
    assert pooled["n_barcodes"] == 2
    assert pooled["library_barcode_counts"] == {"exp3s1": 1, "exp3s2": 1}
    assert dict(pooled["splitseq_umi_count"]) == {"YBR002W": 5.0, "tK(CUU)C": 2.0}
    assert pooled["barcodes"] is None


def test_feature_containment_is_a_finding_and_never_gates(store: Store) -> None:
    report = store.verify(min_feature_containment=0.9)
    finding = _by_name(report, "feature_containment")
    assert finding.passed is False
    assert finding.finding_class is FindingClass.report
    assert finding.details == {
        "n_features": 5,
        "n_outside": 3,
        "outside": ["RDN25-1", "RDN25-2", "tK(CUU)C"],
    }
    assert report.passed is True


def test_a_wrong_oracle_fails_its_own_rule(store: Store) -> None:
    assert _failed(store.verify(expected_count=7)) == ["count"]
    assert _failed(store.verify(expected_released=15)) == ["release_accounting"]
    held = {**rel.HELD_OUT, "exp3_well_without_sample": 2}
    report = store.verify(expected_held_out=held)
    assert _failed(report) == ["release_accounting"]
    assert "expected" in _by_name(report, "release_accounting").message


def test_a_missing_record_is_found_as_a_kept_combination_not_stored(
    store: Store,
) -> None:
    records = store.edited()
    dropped = records.pop(_index(records, "exp3s1", 3))
    report = store.verify(records)
    assert _failed(report) == [
        "count",
        "combination_uniqueness",
        "release_accounting",
        "release_fidelity",
        "release_totals",
        "conditions_documented",
    ]
    barcode = dropped["experiment"]["phenotype"]["barcodes"][0]
    assert _by_name(report, "combination_uniqueness").details["missing"] == [
        f"exp3s1/{barcode}"
    ]


def test_a_record_stored_twice_is_found(store: Store) -> None:
    records = store.edited()
    records.append(copy.deepcopy(records[0]))
    report = store.verify(records)
    assert _failed(report) == [
        "count",
        "combination_uniqueness",
        "release_accounting",
        "release_fidelity",
        "release_totals",
    ]
    assert len(_by_name(report, "combination_uniqueness").details["duplicated"]) == 1


def test_a_changed_count_fails_release_fidelity(store: Store) -> None:
    records = store.edited()
    i = _index(records, "exp3s1", 2)
    records[i]["experiment"]["phenotype"]["splitseq_umi_count"]["YBR002W"] = 3.5
    report = store.verify(records)
    assert _failed(report) == ["release_fidelity"]
    detail = _by_name(report, "release_fidelity").details
    assert detail["n_mismatched"] == 1
    assert "splitseq_umi_count" in detail["mismatches"][0]


def test_a_record_of_a_held_out_combination_is_not_the_release(store: Store) -> None:
    records = store.edited()
    held_out = rel.LIBRARIES["exp3s1"][1][4][0]
    i = _index(records, "exp3s1", 2)
    records[i]["experiment"]["phenotype"]["barcodes"] = [held_out]
    report = store.verify(records)
    assert _failed(report) == ["combination_uniqueness", "release_fidelity"]
    detail = _by_name(report, "combination_uniqueness").details
    assert detail["extra"] == [f"exp3s1/{held_out}"]
    assert len(detail["missing"]) == 1
    assert "not a stored combination" in str(
        _by_name(report, "release_fidelity").details["mismatches"]
    )


def test_a_record_must_be_one_listed_combination(store: Store) -> None:
    records = store.edited()
    phenotype = records[0]["experiment"]["phenotype"]
    phenotype["barcodes"] = None
    report = store.verify(records)
    failed = _failed(report)
    assert {"structural", "combination_uniqueness", "release_fidelity"} <= set(failed)
    assert _by_name(report, "combination_uniqueness").details["n_multi"] == 1
    assert _by_name(report, "structural").details["failures"][0]["index"] == 0


def test_the_culture_must_be_the_samples_sampling_time(store: Store) -> None:
    records = store.edited()
    first, last = _index(records, "exp3s1", 0), _index(records, "exp3s2", 1)
    records[first]["experiment"]["environment"] = copy.deepcopy(
        records[last]["experiment"]["environment"]
    )
    report = store.verify(records)
    assert _failed(report) == ["release_fidelity"]
    assert "sampling time" in str(
        _by_name(report, "release_fidelity").details["mismatches"]
    )


def test_an_environment_the_loader_does_not_build_is_undocumented(store: Store) -> None:
    records = store.edited()
    # interned records share one environment object per culture: edit a copy
    environment = copy.deepcopy(records[0]["experiment"]["environment"])
    environment["duration_hours"] = 18.0
    records[0]["experiment"]["environment"] = environment
    report = store.verify(records)
    assert _failed(report) == ["release_fidelity", "conditions_documented"]
    assert _by_name(report, "conditions_documented").details["n_unmatched_records"] == 1


def test_a_record_on_the_other_strains_reference_fails_release_fidelity(
    store: Store,
) -> None:
    records = store.edited()
    s288c, by4741 = _index(records, "exp3s1", 0), _index(records, "exp3s1", 2)
    records[s288c]["reference"] = copy.deepcopy(records[by4741]["reference"])
    report = store.verify(records)
    assert _failed(report) == ["release_fidelity"]
    assert "strain" in str(_by_name(report, "release_fidelity").details["mismatches"])


def test_a_reference_that_is_not_the_pooled_release_fails(store: Store) -> None:
    records = store.edited()
    strain = records[0]["reference"]["genome_reference"]["strain"]
    for record in records:
        if record["reference"]["genome_reference"]["strain"] == strain:
            record["reference"]["phenotype_reference"]["total_umis"] += 1.0
            record["reference"]["environment_reference"]["duration_hours"] = 19.0
    report = store.verify(records)
    assert _failed(report) == ["reference_fidelity"]
    message = str(_by_name(report, "reference_fidelity").details["mismatches"])
    assert "total_umis" in message and "reference-time culture" in message


def test_a_reference_of_an_unstored_strain_fails(store: Store) -> None:
    records = store.edited()
    reference = copy.deepcopy(records[0]["reference"])
    reference["genome_reference"]["strain"] = "W303"
    records[0]["reference"] = reference
    report = store.verify(records)
    assert _failed(report) == ["structural", "release_fidelity", "reference_fidelity"]
    message = str(_by_name(report, "reference_fidelity").details["mismatches"])
    assert "W303: not a stored strain" in message
    assert "not one per stored strain" in message


def test_a_foreign_universe_pin_fails_the_universe_rule(store: Store) -> None:
    records = store.edited()
    phenotype = records[0]["experiment"]["phenotype"]
    phenotype["feature_universe_sha256"] = "0" * 64
    phenotype["splitseq_umi_count"]["YZZ999W"] = 1.0
    report = store.verify(records)
    # the added count also lifts the stored sum above total_umis, which the leaf refuses
    assert _failed(report) == [
        "structural",
        "release_fidelity",
        "release_totals",
        "feature_universe",
    ]
    assert _by_name(report, "feature_universe").details["stray_keys"] == ["YZZ999W"]


def test_a_raw_file_off_its_pin_fails_raw_pins(
    store: Store, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(b.RAW_FILES, b.WHITELIST_NAME, "0" * 64)
    report = store.verify()
    assert _failed(report) == ["raw_pins"]
    assert _by_name(report, "raw_pins").details["drifted"] == [b.WHITELIST_NAME]


def test_a_drifted_or_unquoted_source_fails_sourced_values(
    store: Store, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(b, "SCRIPT_QUOTES", (*b.SCRIPT_QUOTES, "not in the script"))
    report = store.verify()
    assert _failed(report) == ["sourced_values"]
    assert (
        "quote not found" in _by_name(report, "sourced_values").details["failures"][0]
    )
    store.paper.write_text(store.paper.read_text() + "re-OCR'd\n")
    report = store.verify()
    assert _failed(report) == ["conditions_documented", "sourced_values"]
    assert any(
        "sha256 drift" in failure
        for failure in _by_name(report, "sourced_values").details["failures"]
    )
    assert _by_name(report, "conditions_documented").details["paper_sha256_ok"] is False


def test_verify_build_reads_the_store_it_is_given(
    store: Store, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The loader's hook names its registry entry and passes the built store's path."""
    calls: list[tuple[str, str, str | None]] = []

    def fake(name: str, data_root: str, abs_root: str | None = None) -> str:
        calls.append((name, data_root, abs_root))
        return "report"

    monkeypatch.setattr(runners, "verify_splitseq_expression_dataset", fake)
    assert b.verify_build(str(store.root), data_root="/data") == "report"
    assert calls == [("growth_curve_split_seq_brettner2024", "/data", str(store.root))]
    assert "growth_curve_split_seq_brettner2024" in runners.SPLITSEQ_EXPRESSION_DATASETS


def test_the_registry_entry_verifies_a_built_store(
    store: Store, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The runner's entry point on the miniature store, with the miniature's oracles."""
    name = "growth_curve_split_seq_brettner2024"
    spec = {
        **runners.SPLITSEQ_EXPRESSION_DATASETS[name],
        "expected_count": 6,
        "expected_released": RELEASED,
        "expected_held_out": dict(rel.HELD_OUT),
        "min_feature_containment": 0.4,
    }
    monkeypatch.setitem(runners.SPLITSEQ_EXPRESSION_DATASETS, name, spec)
    monkeypatch.setattr(runners, "_sgd_gene_set", lambda data_root: SGD)
    report = runners.verify_splitseq_expression_dataset(
        name, str(tmp_path), abs_root=str(store.root)
    )
    assert report.passed is True
    assert _failed(report) == []
    assert report.dataset_name == name
