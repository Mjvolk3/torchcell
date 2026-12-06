# tests/torchcell/verification/test_dropseq_expression.py
# [[tests.torchcell.verification.test_dropseq_expression]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/verification/test_dropseq_expression.py
"""``verify_dropseq_expression_streaming`` on the miniature Urbonaite 2021 release.

The records are built by the loader's own functions from the six-cell miniature
(``_urbonaite2021_release.py``), so a clean store passes every gate; each defect below
is then one edit to those records, and the test names the rule it must fail and the
rules it must leave alone.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import pytest

from tests.torchcell.datasets.scerevisiae import _urbonaite2021_release as rel
from torchcell.datamodels.schema import (
    DropSeqExpressionExperiment,
    DropSeqExpressionExperimentReference,
)
from torchcell.datasets.scerevisiae import urbonaite2021 as u
from torchcell.verification import dropseq_expression as v
from torchcell.verification.report import FindingClass, Provenance, VerificationReport

Record = dict[str, Any]
PROV = Provenance(source_uri="test://miniature", citation_key=u.CITATION_KEY)
SGD = {"YAL001C", "YGR192C", "YLR110C"}
RULES = [
    "structural",
    "count",
    "cell_uniqueness",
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
    "paper_statistics",
    "feature_containment",
]


class Store:
    """The miniature's raw dir, library mirror and loader-built records."""

    def __init__(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """Install the miniature and build its six records and one reference."""
        self.raw = rel.install(tmp_path, monkeypatch) / "raw"
        self.library = rel.install_library(tmp_path, monkeypatch)
        release = u.read_release(self.raw)
        environments = {s: u.condition_environment(c) for s, c in u.CONDITIONS.items()}
        reference = DropSeqExpressionExperimentReference(
            dataset_name="ds",
            genome_reference=u.reference_genome(),
            environment_reference=environments[u.CONTROL_SAMPLE],
            phenotype_reference=u.cells_phenotype(
                release, release.columns_of(u.CONTROL_SAMPLE)
            ),
        ).model_dump()
        self.records: list[Record] = [
            {
                "experiment": DropSeqExpressionExperiment(
                    dataset_name="ds",
                    genotype=u.wild_type_genotype(),
                    environment=environments[sample],
                    phenotype=u.cells_phenotype(release, [column]),
                ).model_dump(),
                "reference": copy.deepcopy(reference),
                "publication": u.publication().model_dump(),
            }
            for column, sample in enumerate(release.samples)
        ]

    def verify(
        self, records: list[Record] | None = None, **overrides: Any
    ) -> VerificationReport:
        """Run the verifier on the records (the clean ones by default)."""
        kwargs: dict[str, Any] = {
            "dataset_name": "ds",
            "provenance": PROV,
            "expected_count": 6,
            "raw_dir": self.raw,
            "library_root": self.library,
            "sgd_genes": SGD,
            "min_feature_containment": 0.5,
        }
        kwargs.update(overrides)
        return v.verify_dropseq_expression_streaming(
            self.records if records is None else records, **kwargs
        )


@pytest.fixture
def store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Store:
    return Store(tmp_path, monkeypatch)


def _failed(report: VerificationReport) -> list[str]:
    return [r.name for r in report.results if not r.passed]


def _by_name(report: VerificationReport, name: str) -> Any:
    return next(r for r in report.results if r.name == name)


def test_a_clean_store_passes_every_rule(store: Store) -> None:
    report = store.verify()
    assert sorted(r.name for r in report.results) == sorted(RULES)
    assert _failed(report) == []
    assert report.passed is True
    assert _by_name(report, "structural").details["n_references"] == 1
    assert _by_name(report, "cell_uniqueness").details["n_cells"] == 6
    assert _by_name(report, "release_totals").details == {
        "record_cells": 6,
        "record_entries": 15,
        "record_umis": 31,
        "released_cells": 6,
        "released_entries": 15,
        "released_umis": 31,
    }
    assert _by_name(report, "conditions_documented").details[
        "records_per_condition"
    ] == {"DMSO": 2, "Guanine": 1, "Guanine_MPA": 2, "MPA": 1}
    paper = _by_name(report, "paper_statistics").details
    assert paper["cells_per_sample"] == {
        "DMSO": 2,
        "Guanine": 1,
        "Guanine_MPA": 2,
        "MPA": 1,
    }
    assert paper["mean_umis_per_cell"] == {"Guanine": 2.0, "DMSO": 6.5}
    assert paper["mean_features_per_cell"] == rel.MEAN_FEATURES
    assert _by_name(report, "media_membership").details["matched_media"] == {
        "CSM minimal media containing 2% glucose": "derived:SC"
    }
    # 13 paper quotes + the background's and its four alleles' + per condition the
    # medium's and the culture format's two
    assert _by_name(report, "sourced_values").details["n_audited"] == 13 + 5 + 4 * 3


def test_feature_containment_is_a_finding_and_never_gates(store: Store) -> None:
    report = store.verify(min_feature_containment=0.9)
    finding = _by_name(report, "feature_containment")
    assert finding.passed is False
    assert finding.finding_class is FindingClass.report
    assert finding.details == {
        "n_features": 5,
        "n_outside": 2,
        "outside": ["LSR1", "tP(UGG)H"],
    }
    assert report.passed is True
    assert _by_name(store.verify(), "feature_containment").passed is True


def test_a_missing_record_fails_count_uniqueness_fidelity_and_totals(
    store: Store,
) -> None:
    report = store.verify(store.records[:-1])
    assert _failed(report) == [
        "count",
        "cell_uniqueness",
        "release_fidelity",
        "release_totals",
        "paper_statistics",
    ]
    assert _by_name(report, "count").message == "observed 5, expected 6"
    assert _by_name(report, "cell_uniqueness").details["missing"] == [
        "Guanine_MPA/TTGTTCCCCGGT"
    ]
    assert report.passed is False


def test_a_cell_stored_twice_fails_uniqueness(store: Store) -> None:
    records = [*store.records, copy.deepcopy(store.records[2])]
    report = store.verify(records, expected_count=7)
    assert _by_name(report, "cell_uniqueness").details["duplicated"] == [
        "Guanine/AAACGCCGCCGG"
    ]
    assert "cell_uniqueness" in _failed(report)
    assert "count" not in _failed(report)


def test_an_altered_count_fails_release_fidelity_and_totals(store: Store) -> None:
    records = copy.deepcopy(store.records)
    phenotype = records[3]["experiment"]["phenotype"]
    phenotype["dropseq_umi_count"]["YAL001C"] = 2
    phenotype["total_umis"] = 6
    phenotype["cell_total_umis"] = [6]
    report = store.verify(records)
    assert _failed(report) == ["release_fidelity", "release_totals"]
    assert _by_name(report, "release_fidelity").details["mismatches"] == [
        "MPA/CCCCGATTATGA: ['dropseq_umi_count', 'total_umis', 'cell_total_umis']"
    ]


def test_a_cell_in_another_samples_culture_fails_fidelity(store: Store) -> None:
    records = copy.deepcopy(store.records)
    records[2]["experiment"]["environment"] = copy.deepcopy(
        records[0]["experiment"]["environment"]
    )
    report = store.verify(records)
    assert _failed(report) == ["release_fidelity", "conditions_documented"]
    assert _by_name(report, "release_fidelity").details["mismatches"] == [
        "Guanine/AAACGCCGCCGG: [\"environment is not the cell's sample's\"]"
    ]
    assert _by_name(report, "conditions_documented").details[
        "records_per_condition"
    ] == {"DMSO": 3, "Guanine_MPA": 2, "MPA": 1}


def test_an_unknown_environment_or_barcode_is_named(store: Store) -> None:
    records = copy.deepcopy(store.records)
    records[4]["experiment"]["environment"]["duration_hours"] = 19.0
    records[5]["experiment"]["phenotype"]["cell_barcodes"] = ["NNNNNNNNNNNN"]
    report = store.verify(records)
    assert _by_name(report, "conditions_documented").details["n_unmatched_records"] == 1
    uniqueness = _by_name(report, "cell_uniqueness").details
    assert (uniqueness["missing"], uniqueness["extra"]) == (
        ["Guanine_MPA/TTGTTCCCCGGT"],
        ["Guanine_MPA/NNNNNNNNNNNN"],
    )
    assert _by_name(report, "release_fidelity").details["n_mismatched"] == 2


def test_a_pooled_or_perturbed_record_fails_uniqueness(store: Store) -> None:
    records = copy.deepcopy(store.records)
    pooled = records[0]["experiment"]["phenotype"]
    other = records[1]["experiment"]["phenotype"]
    pooled.update(
        n_cells=2,
        cell_barcodes=[*pooled["cell_barcodes"], *other["cell_barcodes"]],
        cell_libraries=["DMSO", "DMSO"],
        cell_total_umis=[8, 5],
        total_umis=13,
        library_cell_counts={"DMSO": 2},
        dropseq_umi_count=dict(rel.REFERENCE_COUNTS),
    )
    records[2]["experiment"]["genotype"]["perturbations"] = [
        {
            "systematic_gene_name": "YAL001C",
            "perturbed_gene_name": "TFC3",
            "perturbation_type": "deletion",
            "description": "Deletion via KanMX gene replacement",
            "strain_id": None,
            "deletion_type": "KanMX",
            "deletion_description": "Deletion via KanMX gene replacement.",
        }
    ]
    report = store.verify(records)
    details = _by_name(report, "cell_uniqueness").details
    assert (details["n_multi_cell"], details["n_perturbed"]) == (1, 1)
    assert "cell_uniqueness" in _failed(report)


def test_a_reference_that_is_not_the_pooled_control_fails(store: Store) -> None:
    records = copy.deepcopy(store.records)
    for record in records:
        phenotype = record["reference"]["phenotype_reference"]
        phenotype["dropseq_umi_count"]["YGR192C"] = 5
        phenotype["total_umis"] = 12
        phenotype["cell_total_umis"] = [8, 4]
    report = store.verify(records)
    assert _failed(report) == ["reference_fidelity"]
    assert _by_name(report, "reference_fidelity").details["mismatches"] == [
        "['dropseq_umi_count', 'total_umis', 'cell_total_umis']"
    ]
    two = copy.deepcopy(store.records)
    two[5]["reference"]["environment_reference"] = copy.deepcopy(
        two[5]["experiment"]["environment"]
    )
    report = store.verify(two)
    assert _failed(report) == ["reference_fidelity"]
    assert _by_name(report, "reference_fidelity").details["mismatches"] == [
        "2 distinct references, not 1",
        "['environment_reference is not the control culture']",
    ]


def test_a_foreign_feature_or_universe_fails_the_universe_rule(store: Store) -> None:
    records = copy.deepcopy(store.records)
    records[0]["experiment"]["phenotype"]["feature_universe_sha256"] = "0" * 64
    counts = records[1]["experiment"]["phenotype"]["dropseq_umi_count"]
    counts["YZZ999W"] = counts.pop("YAL001C")
    report = store.verify(records)
    universe = _by_name(report, "feature_universe")
    assert universe.passed is False
    assert universe.details["stray_keys"] == ["YZZ999W"]
    assert universe.details["expected"] == [5, rel.UNIVERSE_SHA256]


def test_a_record_of_another_family_fails_structural(store: Store) -> None:
    records = copy.deepcopy(store.records)
    records[0]["experiment"]["experiment_type"] = "pseudobulk_umi_count"
    records[1]["experiment"]["phenotype"]["measurement_type"] = "scrnaseq_umi_count"
    report = store.verify(records)
    structural = _by_name(report, "structural")
    assert structural.passed is False
    assert [f["index"] for f in structural.details["failures"]] == [0, 1]
    assert _by_name(report, "measurement_type_consistent").passed is False


def test_a_drifted_paper_or_a_missing_quote_fails_the_provenance_rules(
    store: Store, monkeypatch: pytest.MonkeyPatch
) -> None:
    paper = store.library / u.CITATION_KEY / u.PAPER_MD
    paper.write_text(paper.read_text(encoding="utf-8") + "an edit\n", encoding="utf-8")
    report = store.verify()
    assert _failed(report) == ["conditions_documented", "sourced_values"]
    assert _by_name(report, "conditions_documented").details["paper_sha256_ok"] is False
    assert _by_name(report, "sourced_values").details["n_audited"] == 30

    fresh = rel.install_library(store.library.parent, monkeypatch)
    assert fresh == store.library
    monkeypatch.setattr(u, "PAPER_QUOTES", (*u.PAPER_QUOTES, "a sentence not there"))
    report = store.verify()
    assert _failed(report) == ["sourced_values"]
    assert _by_name(report, "sourced_values").details["failures"] == [
        "'a sentence not there': quote no longer found in paper.md"
    ]


def test_expected_environments_keys_the_four_conditions() -> None:
    environments = v.expected_environments()
    assert sorted(environments.values()) == ["DMSO", "Guanine", "Guanine_MPA", "MPA"]
    assert len(environments) == 4
