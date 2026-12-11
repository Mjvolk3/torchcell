# tests/torchcell/verification/test_mosaic_growth_replicates.py
"""The Sadhu 2016 verifier on the synthetic release of the loader tests: a 3-line
panel (7 records), a 2-line fine-mapping panel (5) and a 2-segregant panel (5).
"""

from __future__ import annotations

import copy
import hashlib
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from tests.torchcell.datasets.scerevisiae import test_sadhu2016 as rel
from torchcell.datasets.scerevisiae import sadhu2016 as m
from torchcell.datasets.scerevisiae.bloom2019 import ParentAssemblyRefs
from torchcell.verification import mosaic_growth_replicates as v
from torchcell.verification import runners
from torchcell.verification.report import FindingClass, Provenance, VerificationReport
from torchcell.verification.sourced import SourcedValue

Panel = m.DiploidMosaicGrowthSadhu2016Dataset
Fine = m.FineMappingMosaicGrowthSadhu2016Dataset
Segregant = m.SegregantGrowthSadhu2016Dataset

#: S288C stand-in: the released reference alleles at positions 10, 20, 30 of chrI
#: (A, C, G) and 10, 20 of chrII (T, A); every other base is N.
_CHR1 = "N" * 9 + "A" + "N" * 9 + "C" + "N" * 9 + "G"
_CHR2 = "N" * 9 + "T" + "N" * 9 + "A"


def _genome(chr2: str = _CHR2) -> Any:
    return SimpleNamespace(
        chr_to_nc={1: "c1", 2: "c2"},
        fasta_dna={"c1": SimpleNamespace(seq=_CHR1), "c2": SimpleNamespace(seq=chr2)},
    )


def _objects() -> dict[str, Any]:
    return {
        m.PANEL_PHENO_NAME: {"Lpheno": rel._PANEL_PHENOS, "Spheno": rel._SEG_PHENOS},
        m.PANEL_GENO_NAME: rel._diploid_array(rel._DIPLOID_MARKERS, rel._PANEL_STATES),
        m.FINE_PHENO_NAME: {"Lpheno": rel._FINE_PHENOS},
        m.FINE_GENO_NAME: rel._diploid_array(rel._DIPLOID_MARKERS, rel._FINE_STATES),
        m.SEGREGANT_GENO_NAME: rel._seg_array(rel._SEG_MARKERS, rel._SEG_CALLS),
    }


_SHAPES = {Panel: rel._PANEL_SHAPE, Fine: rel._FINE_SHAPE, Segregant: rel._SEG_SHAPE}


def _build(
    cls: type[m._Sadhu2016Dataset], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> m._Sadhu2016Dataset:
    return rel._build(
        cls, tmp_path, monkeypatch, objects=_objects(), release=_SHAPES[cls]
    )


@pytest.fixture
def panel(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> m._Sadhu2016Dataset:
    return _build(Panel, tmp_path, monkeypatch)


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


def _records(dataset: m._Sadhu2016Dataset) -> list[dict[str, Any]]:
    return copy.deepcopy(list(runners.stream_records(dataset.root)))


def _verify(
    dataset: m._Sadhu2016Dataset,
    tmp_path: Path,
    records: list[dict[str, Any]] | None = None,
    **overrides: Any,
) -> VerificationReport:
    library, quote = _quote(tmp_path)
    cls = type(dataset)
    kwargs: dict[str, Any] = {
        "dataset_name": "synthetic",
        "dataset_cls": cls,
        "provenance": Provenance(source_uri="synthetic", citation_key="K"),
        "expected_count": _SHAPES[cls].records,
        "raw_dir": dataset.raw_dir,
        "library_root": library,
        "raw_root": library,
        "expected_parents": _parents(tmp_path),
        "genome": _genome(),
        "sgd_genes": {"YAL001C", "YBR001C"},
        "gene_set": {"YAL001C", "YBR001C"},
        "sourced": [quote],
        "release_sourced": [quote],
    }
    kwargs.update(overrides)
    stream = records if records is not None else runners.stream_records(dataset.root)
    return v.verify_mosaic_growth_replicates_streaming(stream, **kwargs)


def _by_name(report: VerificationReport) -> dict[str, Any]:
    return {r.name: r for r in report.results}


def _failed(report: VerificationReport) -> set[str]:
    return {r.name for r in report.results if not r.passed}


_OWN_RULES = [
    "structural",
    "count",
    "pair_uniqueness",
    "trait_counts",
    "strain_coverage",
    "value_fidelity",
    "mosaic_round_trip",
    "mosaic_invariants",
    "conditions_documented",
    "phenotype_statement",
    "reference_zero",
    "sourced_values",
    "parents_pinned",
    "marker_reference",
    "gene_containment_sgd",
]


def test_panel_store_passes_every_rule_and_states_the_release_accounting(
    panel: m._Sadhu2016Dataset, tmp_path: Path
) -> None:
    """12 released slots, 9 values, 2 of them of the ungenotyped BY-X9-9: 7 records."""
    report = _verify(panel, tmp_path)
    assert _failed(report) == set()
    assert report.passed
    rules = _by_name(report)
    assert [name for name in rules if name in _OWN_RULES] == _OWN_RULES
    assert rules["structural"].message == (
        "7 records validated as DiploidMosaicGrowthExperiment"
    )
    count = rules["count"].details
    assert (count["observed"], count["expected"]) == (7, 7)
    assert (count["released_slots"], count["released_values"]) == (12, 9)
    assert (count["held_out_values"], count["held_out_strains"]) == (2, ["BY-X9-9"])
    assert rules["trait_counts"].details["records_by_trait"] == {
        "YPD;": 4,
        "manganese_sulfate;10mM": 3,
    }
    assert rules["strain_coverage"].details["n_stored_strains"] == 3
    assert rules["mosaic_round_trip"].details["n_checked"] == 3
    assert rules["mosaic_invariants"].details["n_with_directed_break"] == 3
    assert rules["marker_reference"].details["ratio"] == 1.0
    for name in ("parents_pinned", "marker_reference", "gene_containment_sgd"):
        assert rules[name].finding_class is FindingClass.report


@pytest.mark.parametrize(
    ("cls", "experiment", "with_break"),
    [
        (Fine, "DiploidMosaicGrowthExperiment", 0),
        (Segregant, "SegregantGrowthExperiment", 0),
    ],
)
def test_fine_and_segregant_stores_pass_with_five_records_and_no_cut(
    cls: type[m._Sadhu2016Dataset],
    experiment: str,
    with_break: int,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dataset = _build(cls, tmp_path, monkeypatch)
    report = _verify(dataset, tmp_path)
    assert _failed(report) == set()
    rules = _by_name(report)
    assert rules["structural"].message == f"5 records validated as {experiment}"
    assert rules["count"].details["held_out_values"] == 1
    assert rules["strain_coverage"].details["n_stored_strains"] == 2
    assert rules["mosaic_invariants"].details["n_with_directed_break"] == with_break


def test_read_release_keys_the_panel_by_upper_case_line_and_group_cut(
    panel: m._Sadhu2016Dataset,
) -> None:
    release = v.read_release(Panel, panel.raw_dir)
    assert sorted(release.calls) == ["BY-A2-1", "BY-A2-2", "RM-G8-1"]
    assert release.calls["BY-A2-2"].tolist() == [0, 1, 1, 2, 2]
    assert release.cuts["BY-A2-1"] == {
        "chromosome": "chrVII",
        "position": 100,
        "cut_parent": 1,
    }
    assert release.cuts["RM-G8-1"] == {
        "chromosome": "chrVII",
        "position": 200,
        "cut_parent": 2,
    }
    assert (release.id_field, release.diploid) == ("line_id", True)


def test_a_changed_value_fails_value_fidelity_only(
    panel: m._Sadhu2016Dataset, tmp_path: Path
) -> None:
    records = _records(panel)
    records[0]["experiment"]["phenotype"]["environment_response"] += 0.5
    report = _verify(panel, tmp_path, records)
    assert _failed(report) == {"value_fidelity"}
    example = _by_name(report)["value_fidelity"].details["examples"][0]
    assert example["strain"] == "BY-A2-1"


def test_a_replicate_id_outside_the_released_vector_fails_value_fidelity(
    panel: m._Sadhu2016Dataset, tmp_path: Path
) -> None:
    records = _records(panel)
    records[0]["experiment"]["phenotype"]["replicate_id"] = "9"
    assert "value_fidelity" in _failed(_verify(panel, tmp_path, records))


def test_a_repeated_record_fails_count_uniqueness_and_trait_counts(
    panel: m._Sadhu2016Dataset, tmp_path: Path
) -> None:
    records = _records(panel)
    records.append(copy.deepcopy(records[0]))
    failed = _failed(_verify(panel, tmp_path, records))
    assert {"count", "pair_uniqueness", "trait_counts"} <= failed


def test_a_dropped_strain_fails_strain_coverage(
    panel: m._Sadhu2016Dataset, tmp_path: Path
) -> None:
    records = [
        r
        for r in _records(panel)
        if r["experiment"]["genotype"]["line_id"] != "RM-G8-1"
    ]
    report = _verify(panel, tmp_path, records)
    assert {"count", "trait_counts", "strain_coverage"} <= _failed(report)
    assert _by_name(report)["strain_coverage"].details["missing"] == ["RM-G8-1"]


def test_a_changed_block_state_fails_the_round_trip(
    panel: m._Sadhu2016Dataset, tmp_path: Path
) -> None:
    records = _records(panel)
    target = [r for r in records if r["experiment"]["genotype"]["line_id"] == "RM-G8-1"]
    blocks = copy.deepcopy(target[0]["experiment"]["genotype"]["blocks"])
    blocks[0]["parent_2_copies"] = 0
    for rec in target:
        rec["experiment"]["genotype"]["blocks"] = blocks
    report = _verify(panel, tmp_path, records)
    assert _failed(report) == {"mosaic_round_trip"}
    assert _by_name(report)["mosaic_round_trip"].details["failures"] == ["RM-G8-1"]


def test_misaligned_blocks_and_an_unreleased_strain_are_round_trip_failures(
    panel: m._Sadhu2016Dataset, tmp_path: Path
) -> None:
    records = _records(panel)
    for rec in records:
        genotype = rec["experiment"]["genotype"]
        if genotype["line_id"] == "BY-A2-1":
            genotype["blocks"] = genotype["blocks"][:1]
        if genotype["line_id"] == "RM-G8-1":
            genotype["line_id"] = "ZZ-1"
    failures = _by_name(_verify(panel, tmp_path, records))["mosaic_round_trip"]
    assert not failures.passed
    assert any(f.startswith("BY-A2-1: ") for f in failures.details["failures"])
    assert "ZZ-1: no released marker row" in failures.details["failures"]


def test_a_wrong_cut_matrix_pin_or_second_genotype_fails_the_invariants(
    panel: m._Sadhu2016Dataset, tmp_path: Path
) -> None:
    records = _records(panel)
    by_line: dict[str, list[dict[str, Any]]] = {}
    for rec in records:
        by_line.setdefault(rec["experiment"]["genotype"]["line_id"], []).append(rec)
    for rec in by_line["BY-A2-1"]:
        rec["experiment"]["genotype"]["directed_break"] = None
    for rec in by_line["BY-A2-2"]:
        rec["experiment"]["genotype"]["marker_matrix_sha256"] = "0" * 64
    last = by_line["RM-G8-1"][-1]["experiment"]
    last["genotype"] = {**last["genotype"], "call_method": "other"}
    report = _verify(panel, tmp_path, records)
    assert _failed(report) == {"mosaic_invariants"}
    assert sorted(_by_name(report)["mosaic_invariants"].details["failures"]) == [
        "BY-A2-1: directed break is not its group's released cut site",
        "BY-A2-2: not the pinned marker matrix",
        "RM-G8-1: two different genotypes",
    ]


def test_an_undocumented_environment_and_an_unseen_trait_fail_conditions(
    panel: m._Sadhu2016Dataset, tmp_path: Path
) -> None:
    records = _records(panel)
    ypd = m._environment(m.build_traits()["YPD;"]).model_dump()
    odd = m._environment(m.build_traits()["YPD_15C;"]).model_dump()
    # the swapped-in environment is a real one of the paper, but not of this panel
    assert (ypd["temperature"]["value"], odd["temperature"]["value"]) == (30.0, 15.0)
    for rec in records:
        if rec["experiment"]["environment"] != ypd:
            rec["experiment"]["environment"] = copy.deepcopy(odd)
    report = _verify(panel, tmp_path, records)
    details = _by_name(report)["conditions_documented"].details
    assert {"conditions_documented", "trait_counts"} <= _failed(report)
    assert details["n_unknown_environment"] == 3
    assert details["unseen"] == ["manganese_sulfate;10mM"]


def test_statement_reference_schema_and_quote_failures_are_gates(
    panel: m._Sadhu2016Dataset, tmp_path: Path
) -> None:
    records = _records(panel)
    records[0]["experiment"]["phenotype"]["units"] = "mm"
    records[1]["reference"]["phenotype_reference"]["environment_response"] = 1.0
    records[2]["experiment"]["experiment_type"] = "segregant_growth"
    _, quote = _quote(tmp_path)
    missing = quote.model_copy(update={"quote": "not in the file"})
    report = _verify(panel, tmp_path, records, sourced=[missing])
    assert _failed(report) >= {
        "structural",
        "phenotype_statement",
        "reference_zero",
        "sourced_values",
    }
    assert not report.passed


def test_genome_reference_rules_are_findings_that_do_not_fail_the_store(
    panel: m._Sadhu2016Dataset, tmp_path: Path
) -> None:
    """Other parents, an S288C that disagrees at chrII, and a gene outside SGD."""
    records = _records(panel)
    for rec in records:
        if rec["experiment"]["genotype"]["line_id"] == "RM-G8-1":
            rec["experiment"]["genotype"]["parent_2"]["name"] = "other"
    report = _verify(
        panel,
        tmp_path,
        records,
        genome=_genome(chr2="N" * 20),
        gene_set={"YAL001C", "YZZ999W"},
    )
    assert _failed(report) == {
        "parents_pinned",
        "marker_reference",
        "gene_containment_sgd",
    }
    rules = _by_name(report)
    assert rules["parents_pinned"].details["n_drift"] == 1
    assert rules["marker_reference"].details["ratio"] == 0.6
    assert rules["gene_containment_sgd"].details["outside_reference"] == ["YZZ999W"]
    assert report.passed


def test_marker_reference_reads_the_mitochondrion_under_key_zero() -> None:
    marker = m.parse_diploid_marker("chrM:3_G/A", 0)
    genome = SimpleNamespace(
        chr_to_nc={0: "mt"}, fasta_dna={"mt": SimpleNamespace(seq="NNg")}
    )
    result = v.marker_reference([marker], genome, 10, 0.95)
    assert result.passed and result.details["n_checked"] == 1


def test_sourced_value_lists_point_into_the_two_mirrors() -> None:
    paper = m.sourced_values()
    assert [sv.provenance.source_uri for sv in paper] == [m.SI_MD_REL] * 4
    assert paper[3].value == 358 and paper[3].quote == m.FINE_358_QUOTE
    release = m.release_sourced_values()
    assert [sv.provenance.source_uri for sv in release] == [
        m.PANEL_README_REL,
        m.FINE_README_REL,
        m.PANEL_CODE_REL,
        m.PANEL_CODE_REL,
        m.FINE_CODE_REL,
        m.FINE_CODE_REL,
    ]
    assert {sv.provenance.citation_key for sv in paper + release} == {m.CITATION_KEY}


def test_verify_build_names_the_store_by_its_directory_and_wires_the_verifier(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    built = _build(Fine, tmp_path, monkeypatch)
    name = "fine_mapping_mosaic_growth_sadhu2016"
    store = tmp_path / name
    Path(built.root).rename(store)
    captured: dict[str, Any] = {}

    def fake(records: Any, **kwargs: Any) -> str:
        captured.update(kwargs)
        captured["n"] = len(list(records))
        return "report"

    monkeypatch.setattr(v, "verify_mosaic_growth_replicates_streaming", fake)
    monkeypatch.setattr(m, "SCerevisiaeGenome", lambda **kwargs: kwargs)
    monkeypatch.setattr(runners, "_sgd_gene_set", lambda root: {"YAL001C"})
    data_root = str(tmp_path / "data_root")
    assert m.verify_build(f"{store}/", data_root=data_root) == "report"
    spec = runners.SEGREGANT_GROWTH_DATASETS[name]
    assert captured["n"] == 5
    assert captured["dataset_name"] == name
    assert captured["dataset_cls"] is Fine
    assert captured["expected_count"] == spec["expected_count"] == 6261
    assert captured["provenance"] is spec["provenance"]
    assert captured["raw_dir"] == f"{store}/raw"
    assert captured["library_root"] == f"{data_root}/torchcell-library"
    assert captured["raw_root"] == f"{data_root}/torchcell-raw"
    assert captured["expected_parents"] == _parents(tmp_path)
    assert captured["gene_set"] == {"YAL001C", "YBR001C"}
    assert captured["sgd_genes"] == {"YAL001C"}
    assert captured["genome"] == {
        "genome_root": f"{data_root}/data/sgd/genome",
        "go_root": f"{data_root}/data/go",
        "overwrite": False,
    }
    assert captured["sourced"] == m.sourced_values()
    assert captured["release_sourced"] == m.release_sourced_values()


def test_verify_build_refuses_a_root_that_is_none_of_its_three_stores(
    tmp_path: Path,
) -> None:
    with pytest.raises(ValueError, match="'not_a_store' is none of"):
        m.verify_build(str(tmp_path / "not_a_store"), data_root=str(tmp_path))


def test_runner_entries_pin_each_class_to_its_release_record_count() -> None:
    """Each entry's ``expected_count`` is the class's ``RELEASE_SHAPE.records`` and its
    root is the class's default root.
    """
    assert set(m.VERIFICATION_CLASSES) == {
        "diploid_mosaic_growth_sadhu2016",
        "fine_mapping_mosaic_growth_sadhu2016",
        "segregant_growth_sadhu2016",
    }
    counts = {}
    for name, cls in m.VERIFICATION_CLASSES.items():
        spec = runners.SEGREGANT_GROWTH_DATASETS[name]
        assert spec["root"] == f"data/torchcell/{name}"
        assert spec["verify_build_module"] == m.__name__
        assert spec["expected_count"] == cls.RELEASE_SHAPE.records
        assert spec["provenance"].sha256 in cls.RAW_FILES.values()
        counts[name] = spec["expected_count"]
    assert counts == {
        "diploid_mosaic_growth_sadhu2016": 11134,
        "fine_mapping_mosaic_growth_sadhu2016": 6261,
        "segregant_growth_sadhu2016": 20124,
    }
