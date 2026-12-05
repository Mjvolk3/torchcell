# tests/torchcell/datasets/scerevisiae/test_tkach2012
# [[tests.torchcell.datasets.scerevisiae.test_tkach2012]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/datasets/scerevisiae/test_tkach2012
"""Tkach 2012 loader: Table S1 parsing, the ledger, records, builds and the release.

The synthetic sheet is seven rows of the pinned Table S1, every cell as released, in
the frame ``read_excel(header=None, na_filter=False)`` returns. The tests of the real
release read the raw and literature mirrors under ``$DATA_ROOT`` and skip without them.
"""

import hashlib
import json
import os
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

import torchcell.datasets.scerevisiae.tkach2012 as module
from torchcell.data import RawSha256MismatchError
from torchcell.datamodels.schema import (
    ConcentrationUnit,
    Environment,
    FoldChangeScale,
    MarkedAllelePerturbation,
    ProteinAbundanceExperiment,
    ProteinAbundanceExperimentReference,
    ProteinFoldChangeExperiment,
    ProteinFoldChangeExperimentReference,
    SmallMoleculePerturbation,
)
from torchcell.datasets.scerevisiae.tkach2012 import (
    ProteinAbundanceTkach2012Dataset,
    ProteinFoldChangeTkach2012Dataset,
    ReleaseFormatError,
    TableRow,
    abundance_record,
    build_ledger,
    environment,
    fold_change_record,
    parse_table_s1,
    ratio_agreement,
)
from torchcell.verification import runners
from torchcell.verification.report import FindingClass, VerificationReport
from torchcell.verification.sourced import ProvenanceGapReason

E = ""
NA = "NA"
# Seven rows of the pinned Table S1 (sheet rows 5..11 here), every cell as released.
_ROWS: list[list[Any]] = [
    # every cell, both ratios equal log2(drug / control)
    ["YAL001C", E, 0.51983091, E, 0.685213979, 0.3985121620399609, E, 0.639256476,
     0.2983524482154221, E, E],
    # every cell, both ratios differ from log2(drug / control) by 0.0712
    ["YAL041W", E, 1.071271505, E, 1.258660766, 0.30373470275262615, E, 1.031646407,
     0.016793778223466543, E, E],
    # the ORF the release prints on two rows with the same numbers
    ["YBR163W", E, 0.599217056, E, 0.679725681, 0.18187394169956653, E, 0.66237318,
     0.1445655706692988, E, E],
    ["YBR163W", E, 0.599217056, E, 0.679725681, 0.18187394169956653, E, 0.66237318,
     0.1445655706692988, E, E],
    # only an HU median
    ["YDR334W", E, NA, E, NA, NA, E, 0.323462685, NA, E, E],
    # no number at all
    ["YGL201C", E, NA, E, NA, NA, E, NA, NA, E, E],
    # an HU ratio beside an NA HU median
    ["YIL115C", E, 1.487616403, E, 1.889504078, 0.3450050720642722, E, NA,
     -0.03466572514158801, E, E],
]  # fmt: skip


def _frame(rows: list[list[Any]] | None = None) -> pd.DataFrame:
    """The Table S1 sheet as ``read_excel(header=None, na_filter=False)`` returns it."""
    title: list[Any] = [module.TITLE, *[E] * 10]
    blank: list[Any] = [E] * 11
    columns: list[Any] = [module.COLUMN_HEADER.get(i, E) for i in range(11)]
    return pd.DataFrame(
        [title, blank, blank, columns, *(_ROWS if rows is None else rows)], dtype=object
    )


def _rows() -> list[TableRow]:
    return parse_table_s1(_frame())


def _by_orf() -> dict[str, TableRow]:
    return {row.orf: row for row in _rows()}


def _only_drug(env: Environment) -> SmallMoleculePerturbation:
    """The one small-molecule perturbation of a drug environment."""
    (perturbation,) = env.perturbations
    assert isinstance(perturbation, SmallMoleculePerturbation)
    return perturbation


# --------------------------------------------------------------------------- #
# Parsing
# --------------------------------------------------------------------------- #
def test_rows_parse_in_order_with_released_cells() -> None:
    rows = _rows()
    assert [(row.sheet_row, row.orf) for row in rows] == [
        (5, "YAL001C"),
        (6, "YAL041W"),
        (7, "YBR163W"),
        (8, "YBR163W"),
        (9, "YDR334W"),
        (10, "YGL201C"),
        (11, "YIL115C"),
    ]
    assert rows[0].abundance == {
        "Control": 0.51983091,
        "MMS": 0.685213979,
        "HU": 0.639256476,
    }
    assert rows[0].log2_ratio == {"MMS": 0.3985121620399609, "HU": 0.2983524482154221}
    assert rows[4].abundance == {"Control": None, "MMS": None, "HU": 0.323462685}
    assert rows[4].log2_ratio == {"MMS": None, "HU": None}
    assert rows[6].abundance["HU"] is None
    assert rows[6].log2_ratio["HU"] == -0.03466572514158801


def test_only_an_orf_printed_twice_carries_a_replicate_id() -> None:
    assert [row.replicate_id for row in _rows()] == [
        None,
        None,
        "table_s1_row_7",
        "table_s1_row_8",
        None,
        None,
        None,
    ]


def test_header_is_checked_exactly() -> None:
    narrow = _frame().iloc[:, :10]
    with pytest.raises(ReleaseFormatError, match="has 10 columns, expected 11"):
        parse_table_s1(narrow)
    retitled = _frame()
    retitled.iat[0, 0] = "Supplementary Table S2"
    with pytest.raises(ReleaseFormatError, match="title is 'Supplementary Table S2'"):
        parse_table_s1(retitled)
    swapped = _frame()
    swapped.iat[3, 4] = "HU"
    with pytest.raises(
        ReleaseFormatError, match="header column 4 is 'HU', expected 'MMS'"
    ):
        parse_table_s1(swapped)


def test_a_cell_that_is_neither_a_number_nor_na_and_a_missing_orf_are_refused() -> None:
    text = [list(row) for row in _ROWS]
    text[0][2] = "n/a"
    with pytest.raises(ReleaseFormatError, match="row 5 column 2 holds 'n/a'"):
        parse_table_s1(_frame(text))
    empty = [list(row) for row in _ROWS]
    empty[1][4] = E
    with pytest.raises(ReleaseFormatError, match="row 6 column 4 holds ''"):
        parse_table_s1(_frame(empty))
    boolean = [list(row) for row in _ROWS]
    boolean[0][7] = True
    with pytest.raises(ReleaseFormatError, match="row 5 column 7 holds True"):
        parse_table_s1(_frame(boolean))
    infinite = [list(row) for row in _ROWS]
    infinite[2][5] = float("inf")
    with pytest.raises(ReleaseFormatError, match="row 7 column 5 is not finite"):
        parse_table_s1(_frame(infinite))
    nameless = [list(row) for row in _ROWS]
    nameless[3][0] = float("nan")
    with pytest.raises(ReleaseFormatError, match="row 8 has no ORF"):
        parse_table_s1(_frame(nameless))


def test_read_table_s1_reads_the_named_sheet_without_a_header_or_na_filter(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: dict[str, Any] = {}

    def fake_read_excel(path: Any, **kwargs: Any) -> pd.DataFrame:
        seen["path"] = path
        seen["kwargs"] = kwargs
        return _frame()

    monkeypatch.setattr(pd, "read_excel", fake_read_excel)
    rows = module.read_table_s1("raw/si2.xls")
    assert len(rows) == 7
    assert seen == {
        "path": "raw/si2.xls",
        "kwargs": {
            "sheet_name": "Abundance Measurements",
            "header": None,
            "dtype": object,
            "na_filter": False,
            "engine": "xlrd",
        },
    }


# --------------------------------------------------------------------------- #
# The ratio columns and the ledger
# --------------------------------------------------------------------------- #
def test_ratio_agreement_separates_equal_different_and_uncomputable() -> None:
    rows = _rows()
    mms = ratio_agreement(rows, "MMS")
    assert (mms.n_equal, mms.n_different, mms.n_without_both_medians) == (4, 1, 0)
    assert mms.max_abs_difference == pytest.approx(0.07116936787411024, abs=1e-12)
    hu = ratio_agreement(rows, "HU")
    assert (hu.n_equal, hu.n_different, hu.n_without_both_medians) == (3, 1, 1)
    assert hu.max_abs_difference == pytest.approx(0.0711693668312236, abs=1e-12)


def test_ledger_counts_every_kind_of_cell() -> None:
    ledger = build_ledger(_rows())
    assert ledger.n_source_rows == 7
    assert ledger.n_distinct_orfs == 6
    assert ledger.duplicated_orfs == {"YBR163W": [7, 8]}
    assert ledger.n_abundance == {"Control": 5, "MMS": 5, "HU": 5}
    assert ledger.n_abundance_not_available == {"Control": 2, "MMS": 2, "HU": 2}
    assert ledger.n_log2_ratio == {"MMS": 5, "HU": 5}
    assert ledger.n_log2_ratio_not_available == {"MMS": 2, "HU": 2}
    assert ledger.ratio_agreement["HU"].n_without_both_medians == 1
    assert ledger.released_and_not_stored == module.RELEASED_NOT_STORED
    assert "(616)" in ledger.released_and_not_stored
    assert "70 rows of SGA score" in ledger.released_and_not_stored
    assert module.RELEASED_LOCALIZATION_CALLS == 616
    assert module.RELEASED_CMR1_SGA_ROWS == 70


# --------------------------------------------------------------------------- #
# Records
# --------------------------------------------------------------------------- #
def test_genotype_is_a_gfp_fusion_keyed_on_the_released_orf() -> None:
    genotype = module.genotype(_by_orf()["YIL115C"])
    assert len(genotype.perturbations) == 1
    allele = genotype.perturbations[0]
    assert isinstance(allele, MarkedAllelePerturbation)
    assert allele.systematic_gene_name == "YIL115C"
    assert allele.perturbed_gene_name == "YIL115C"
    assert allele.gene_namespace == "scerevisiae_s288c_sgd_systematic"
    assert (allele.tag, allele.terminus, allele.cassette) == ("GFP", None, "HIS3MX")
    assert allele.allele_effect == "not_stated"
    assert allele.collection == (
        "yeast GFP collection crossed with JTY7 (NUP49-mCherry::CaURA3) by SGA"
    )


def test_environments_are_the_screen_medium_with_the_printed_doses() -> None:
    control = environment("Control")
    assert control.media.name == "low-fluorescence medium (Tkach 2012 screen)"
    assert control.temperature is not None and control.temperature.value == 30.0
    assert control.duration_hours == 2.0
    assert control.perturbations == []
    amounts = {
        c.compound.name: (
            None
            if c.concentration is None
            else (c.concentration.value, c.concentration.unit)
        )
        for c in control.media.components
    }
    assert amounts == {
        "low-fluorescence yeast nitrogen base": None,
        "ammonium sulfate": (5.0, ConcentrationUnit.g_per_l),
        "D-glucose": (2.0, ConcentrationUnit.percent_w_v),
        "L-methionine": None,
        "L-histidine": None,
        "L-leucine": None,
        "uracil": None,
    }
    mms = _only_drug(environment("MMS"))
    assert mms.compound.name == "methyl methanesulfonate"
    assert mms.concentration.value == 0.03
    assert mms.concentration.unit is ConcentrationUnit.percent
    hu = _only_drug(environment("HU"))
    assert hu.compound.name == "hydroxyurea"
    assert hu.compound.inchikey == "VSNHCAURESNICA-UHFFFAOYSA-N"
    assert hu.concentration.value == 0.2
    assert hu.concentration.unit is ConcentrationUnit.molar


def test_abundance_record_carries_the_released_median_and_a_typed_se_gap() -> None:
    row = _by_orf()["YDR334W"]
    experiment, reference = abundance_record(row, "HU", "protein_abundance_tkach2012")
    phenotype = experiment.phenotype
    assert phenotype.protein_abundance == {"YDR334W": 0.323462685}
    assert phenotype.protein_abundance_se is None
    assert phenotype.n_replicates == {"YDR334W": 1}
    assert phenotype.measurement_type == module.ABUNDANCE_MEASUREMENT_TYPE
    assert phenotype.replicate_id is None
    assert [(g.field, g.reason) for g in phenotype.provenance_gaps] == [
        ("protein_abundance_se", ProvenanceGapReason.not_reported_by_primary)
    ]
    assert _only_drug(experiment.environment).compound.name == "hydroxyurea"
    # the reference is the record's own measurement in its own environment
    assert reference.phenotype_reference == phenotype
    assert reference.environment_reference == experiment.environment
    assert reference.genome_reference.strain == "BY4741"
    assert reference.genome_reference.assembly_set == "sgd_S288C_R64-4-1_20230830"
    with pytest.raises(ValueError, match=r"row 9 \(YDR334W\) has no MMS median"):
        abundance_record(row, "MMS", "protein_abundance_tkach2012")


def test_fold_change_record_is_a_log2_ratio_against_the_control_incubation() -> None:
    row = _by_orf()["YIL115C"]
    experiment, reference = fold_change_record(
        row, "HU", "protein_fold_change_tkach2012"
    )
    phenotype = experiment.phenotype
    assert phenotype.protein_fold_change == {"YIL115C": -0.03466572514158801}
    assert phenotype.fold_change_scale is FoldChangeScale.log2
    assert phenotype.reference_basis == module.REFERENCE_BASIS
    assert phenotype.protein_fold_change_se is None
    assert phenotype.n_replicates == {"YIL115C": 1}
    assert [(g.field, g.reason) for g in phenotype.provenance_gaps] == [
        ("protein_fold_change_se", ProvenanceGapReason.not_reported_by_primary)
    ]
    assert _only_drug(experiment.environment).compound.name == "hydroxyurea"
    assert reference.phenotype_reference.protein_fold_change == {"YIL115C": 0.0}
    assert reference.phenotype_reference.replicate_id is None
    assert reference.environment_reference.perturbations == []
    with pytest.raises(ValueError, match=r"row 9 \(YDR334W\) has no MMS log2 ratio"):
        fold_change_record(_by_orf()["YDR334W"], "MMS", "x")


def test_the_two_rows_of_one_orf_give_distinct_records() -> None:
    first, second = (row for row in _rows() if row.orf == "YBR163W")
    a, _ = abundance_record(first, "Control", "x")
    b, _ = abundance_record(second, "Control", "x")
    assert a.phenotype.protein_abundance == b.phenotype.protein_abundance
    assert a.phenotype.replicate_id == "table_s1_row_7"
    assert b.phenotype.replicate_id == "table_s1_row_8"
    assert a != b


def test_publication_names_the_article() -> None:
    pub = module.publication()
    assert pub.doi == "10.1038/ncb2549"
    assert pub.doi_url == "https://doi.org/10.1038/ncb2549"


# --------------------------------------------------------------------------- #
# Builds from the seven-row sheet
# --------------------------------------------------------------------------- #
@pytest.fixture
def seven_rows(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(module, "read_table_s1", lambda path: _rows())


def _root(tmp_path: Path, name: str) -> Path:
    root = tmp_path / name
    (root / "raw").mkdir(parents=True)
    (root / "raw" / module.S1_FILENAME).write_bytes(b"stand-in for Table S1")
    return root


def _drug(record: dict[str, Any]) -> str:
    perturbations = record["experiment"]["environment"]["perturbations"]
    return str(perturbations[0]["compound"]["name"]) if perturbations else "none"


def test_abundance_build_stores_one_record_per_released_median(
    tmp_path: Path, seven_rows: None
) -> None:
    dataset = ProteinAbundanceTkach2012Dataset(root=str(_root(tmp_path, "abundance")))
    assert len(dataset) == 15
    stored = [
        (
            _drug(d),
            d["experiment"]["phenotype"]["protein_abundance"],
            d["experiment"]["phenotype"]["replicate_id"],
        )
        for d in (dataset[i] for i in range(15))
    ]
    mms, hu = "methyl methanesulfonate", "hydroxyurea"
    assert stored == [
        ("none", {"YAL001C": 0.51983091}, None),
        (mms, {"YAL001C": 0.685213979}, None),
        (hu, {"YAL001C": 0.639256476}, None),
        ("none", {"YAL041W": 1.071271505}, None),
        (mms, {"YAL041W": 1.258660766}, None),
        (hu, {"YAL041W": 1.031646407}, None),
        ("none", {"YBR163W": 0.599217056}, "table_s1_row_7"),
        (mms, {"YBR163W": 0.679725681}, "table_s1_row_7"),
        (hu, {"YBR163W": 0.66237318}, "table_s1_row_7"),
        ("none", {"YBR163W": 0.599217056}, "table_s1_row_8"),
        (mms, {"YBR163W": 0.679725681}, "table_s1_row_8"),
        (hu, {"YBR163W": 0.66237318}, "table_s1_row_8"),
        (hu, {"YDR334W": 0.323462685}, None),
        ("none", {"YIL115C": 1.487616403}, None),
        (mms, {"YIL115C": 1.889504078}, None),
    ]
    assert dataset[0]["experiment"]["experiment_type"] == "protein_abundance"
    assert dataset[12]["reference"]["phenotype_reference"]["protein_abundance"] == {
        "YDR334W": 0.323462685
    }
    assert dataset.experiment_class is ProteinAbundanceExperiment
    assert dataset.reference_class is ProteinAbundanceExperimentReference
    assert dataset.raw_file_names == ["si2.xls"]
    assert dataset.organism.value == "scerevisiae"
    assert dataset.preprocess_raw("x") == "x"
    ledger = json.loads(
        (tmp_path / "abundance/preprocess/build_ledger.json").read_text()
    )
    assert ledger["n_abundance"] == {"Control": 5, "MMS": 5, "HU": 5}
    assert ledger["duplicated_orfs"] == {"YBR163W": [7, 8]}
    sourced = json.loads(
        (tmp_path / "abundance/preprocess/sourced_values.json").read_text()
    )
    assert sorted(sourced) == sorted(module.SOURCED_VALUES)
    assert sourced["hydroxyurea_molar"]["value"] == 0.2


def test_fold_change_build_stores_one_record_per_released_ratio(
    tmp_path: Path, seven_rows: None
) -> None:
    dataset = ProteinFoldChangeTkach2012Dataset(root=str(_root(tmp_path, "ratio")))
    assert len(dataset) == 10
    stored = [
        (_drug(d), d["experiment"]["phenotype"]["protein_fold_change"])
        for d in (dataset[i] for i in range(10))
    ]
    mms, hu = "methyl methanesulfonate", "hydroxyurea"
    assert stored == [
        (mms, {"YAL001C": 0.3985121620399609}),
        (hu, {"YAL001C": 0.2983524482154221}),
        (mms, {"YAL041W": 0.30373470275262615}),
        (hu, {"YAL041W": 0.016793778223466543}),
        (mms, {"YBR163W": 0.18187394169956653}),
        (hu, {"YBR163W": 0.1445655706692988}),
        (mms, {"YBR163W": 0.18187394169956653}),
        (hu, {"YBR163W": 0.1445655706692988}),
        (mms, {"YIL115C": 0.3450050720642722}),
        (hu, {"YIL115C": -0.03466572514158801}),
    ]
    assert dataset[0]["experiment"]["experiment_type"] == "protein_fold_change"
    assert dataset[0]["experiment"]["phenotype"]["fold_change_scale"] == "log2"
    reference = dataset[9]["reference"]
    assert reference["phenotype_reference"]["protein_fold_change"] == {"YIL115C": 0.0}
    assert reference["environment_reference"]["perturbations"] == []
    assert dataset.experiment_class is ProteinFoldChangeExperiment
    assert dataset.reference_class is ProteinFoldChangeExperimentReference
    # the shared base leaves the record rule to its subclasses
    with pytest.raises(NotImplementedError):
        module._Tkach2012Base.records_of(dataset, _rows()[0])


def test_a_raw_file_off_the_pin_is_refused_at_build_time(off_pin_raw: Any) -> None:
    staged = off_pin_raw(module, [module.S1_FILENAME])
    raw = staged.root / "raw" / module.S1_FILENAME
    with pytest.raises(RawSha256MismatchError) as excinfo:
        ProteinAbundanceTkach2012Dataset(root=str(staged.root))
    assert str(excinfo.value) == (
        f"sha256 mismatch for {raw}: expected "
        "d2c8e1d54c1758846c7ed864d992f405840ad5f793c06fa879e32ca609d1203a, "
        f"observed {staged.observed}"
    )
    assert not (staged.root / "preprocess").exists()


# --------------------------------------------------------------------------- #
# Verification of a built store
# --------------------------------------------------------------------------- #
_SEVEN_ROW_ORFS = {"YAL001C", "YAL041W", "YBR163W", "YDR334W", "YIL115C"}


@pytest.fixture
def seven_row_gate(monkeypatch: pytest.MonkeyPatch, seven_rows: None) -> None:
    """The gate's two pins and the S288C universe, sized to the seven-row sheet."""
    monkeypatch.setattr(module, "RELEASED_ABUNDANCE", 15)
    monkeypatch.setattr(module, "RELEASED_FOLD_CHANGE", 10)
    monkeypatch.setattr(
        runners, "_sgd_gene_set", lambda data_root: _SEVEN_ROW_ORFS - {"YIL115C"}
    )


def _outcomes(report: VerificationReport) -> dict[str, bool]:
    return {result.name: result.passed for result in report.results}


def test_verify_build_passes_the_abundance_store_and_reports_containment(
    tmp_path: Path, seven_row_gate: None
) -> None:
    root = _root(tmp_path, module.ABUNDANCE_STORE)
    ProteinAbundanceTkach2012Dataset(root=str(root))
    report = module.verify_build(str(root), data_root=str(tmp_path))
    assert report.dataset_name == "protein_abundance_tkach2012"
    assert report.provenance.sha256 == module.S1_SHA256
    assert report.provenance.method == module.ABUNDANCE_MEASUREMENT_TYPE
    outcomes = _outcomes(report)
    assert outcomes["stored_values_are_the_released_table_s1_cells"] is True
    # YIL115C is outside the stand-in universe: the finding says so, the store passes.
    assert outcomes["gene_containment_sgd"] is False
    assert all(
        passed for name, passed in outcomes.items() if name != "gene_containment_sgd"
    )
    assert report.passed is True
    containment = next(r for r in report.results if r.name == "gene_containment_sgd")
    assert containment.finding_class is FindingClass.report
    assert containment.details == {"n_orfs": 5, "outside": ["YIL115C"]}
    assert containment.message == (
        "0.8000 of 5 released ORFs are S288C systematic names; outside: ['YIL115C']"
    )
    values = next(
        r
        for r in report.results
        if r.name == "stored_values_are_the_released_table_s1_cells"
    )
    assert values.finding_class is FindingClass.gate
    assert values.details == {
        "n_released": 15,
        "n_stored": 15,
        "n_missing": 0,
        "n_added": 0,
    }
    assert values.message == "all 15 stored numbers are the 15 Table S1 cells"


def test_verify_build_passes_the_fold_change_store(
    tmp_path: Path, seven_row_gate: None
) -> None:
    root = _root(tmp_path, module.FOLD_CHANGE_STORE)
    ProteinFoldChangeTkach2012Dataset(root=str(root))
    report = module.verify_build(str(root), data_root=str(tmp_path))
    assert report.dataset_name == "protein_fold_change_tkach2012"
    assert report.provenance.method == module.FOLD_CHANGE_MEASUREMENT_TYPE
    outcomes = _outcomes(report)
    assert outcomes["contrast_uniqueness"] is True
    assert outcomes["reference_is_the_scales_neutral_value"] is True
    assert outcomes["stored_values_are_the_released_table_s1_cells"] is True
    assert report.passed is True


def test_verify_build_refuses_a_root_that_is_neither_store(tmp_path: Path) -> None:
    with pytest.raises(ValueError) as excinfo:
        module.verify_build(str(tmp_path / "ratio"), data_root=str(tmp_path))
    assert str(excinfo.value) == f"{tmp_path / 'ratio'} is not a Tkach 2012 store"


def test_released_and_stored_cells_are_read_row_by_row() -> None:
    rows = _rows()
    mms, hu = "methyl methanesulfonate", "hydroxyurea"
    assert module.released_cells(rows, module.ABUNDANCE_STORE)[:4] == [
        ("", "YAL001C", 0.51983091, None),
        (mms, "YAL001C", 0.685213979, None),
        (hu, "YAL001C", 0.639256476, None),
        ("", "YAL041W", 1.071271505, None),
    ]
    ratios = module.released_cells(rows, module.FOLD_CHANGE_STORE)
    assert len(ratios) == 10
    assert ratios[4:6] == [
        (mms, "YBR163W", 0.18187394169956653, "table_s1_row_7"),
        (hu, "YBR163W", 0.1445655706692988, "table_s1_row_7"),
    ]
    experiment, _ = abundance_record(rows[2], "HU", "x")
    record = {"experiment": experiment.model_dump(mode="json")}
    assert module.stored_cells([record], "protein_abundance") == [
        (hu, "YBR163W", 0.66237318, "table_s1_row_7")
    ]


def test_a_changed_or_missing_stored_number_fails_the_release_comparison() -> None:
    rows = _rows()
    records = [
        {"experiment": abundance_record(row, condition, "x")[0].model_dump(mode="json")}
        for row in rows
        for condition in module.CONDITIONS
        if row.abundance[condition] is not None
    ]
    assert len(records) == 15
    records[3]["experiment"]["phenotype"]["protein_abundance"]["YAL041W"] = 1.0
    changed = module.check_values_match_release(records, rows, module.ABUNDANCE_STORE)
    assert changed.passed is False
    assert changed.message == (
        "1 Table S1 cells are not stored and 1 stored numbers are not Table S1 cells"
    )
    short = module.check_values_match_release(records[:2], rows, module.ABUNDANCE_STORE)
    assert short.passed is False
    assert short.details == {
        "n_released": 15,
        "n_stored": 2,
        "n_missing": 13,
        "n_added": 0,
    }
    empty = module.check_sgd_containment([], {"YAL001C"})
    assert empty.passed is False
    assert empty.details == {"n_orfs": 0, "outside": []}


def test_registry_entries_point_at_this_module_and_the_released_counts() -> None:
    abundance = runners.PROTEIN_DATASETS["protein_abundance_tkach2012"]
    ratios = runners.PROTEIN_DATASETS["protein_fold_change_tkach2012"]
    assert abundance["verify_build_module"] == module.__name__
    assert ratios["verify_build_module"] == module.__name__
    assert abundance["expected_count"] == module.RELEASED_ABUNDANCE == 12203
    assert ratios["expected_count"] == module.RELEASED_FOLD_CHANGE == 8125
    for spec, store in (
        (abundance, module.ABUNDANCE_STORE),
        (ratios, module.FOLD_CHANGE_STORE),
    ):
        assert spec["root"] == f"data/torchcell/{store}"
        assert spec["provenance"].sha256 == module.S1_SHA256
        assert spec["provenance"].source_uri == module.S1_SOURCE_URL
        assert spec["provenance"].citation_key == module.CITATION_KEY
    assert ProteinAbundanceTkach2012Dataset.expected_records == 12203
    assert ProteinFoldChangeTkach2012Dataset.expected_records == 8125


# --------------------------------------------------------------------------- #
# Retrieval from the raw mirror
# --------------------------------------------------------------------------- #
def test_download_without_a_mirror_names_the_source(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DATA_ROOT", str(tmp_path / "data_root"))
    with pytest.raises(FileNotFoundError, match="NIHMS390373-supplement-5.xls"):
        ProteinFoldChangeTkach2012Dataset(root=str(tmp_path / "ratio"))


def test_download_refuses_a_mirror_file_off_the_pin_and_links_one_on_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, seven_rows: None
) -> None:
    data_root = tmp_path / "data_root"
    monkeypatch.setenv("DATA_ROOT", str(data_root))
    mirror = module.raw_mirror_dir() / module.S1_RELPATH
    assert mirror == (
        data_root / "torchcell-raw/tkachDissectingDNADamage2012/si/si2.xls"
    )
    mirror.parent.mkdir(parents=True)
    mirror.write_bytes(b"not the release")
    with pytest.raises(RawSha256MismatchError):
        ProteinFoldChangeTkach2012Dataset(root=str(tmp_path / "refused"))
    observed = hashlib.sha256(b"not the release").hexdigest()
    monkeypatch.setattr(module, "S1_SHA256", observed)
    dataset = ProteinFoldChangeTkach2012Dataset(root=str(tmp_path / "linked"))
    link = tmp_path / "linked/raw/si2.xls"
    assert link.is_symlink() and os.readlink(link) == str(mirror)
    assert len(dataset) == 10
    dataset.download()  # a raw file already in place is kept
    assert os.readlink(link) == str(mirror)


def test_main_builds_both_datasets_under_the_data_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    built: list[str] = []

    class _Fake:
        def __init__(self, root: str) -> None:
            built.append(root)

        def __len__(self) -> int:
            return 3

    monkeypatch.setenv("DATA_ROOT", str(tmp_path))
    monkeypatch.setattr(module, "ProteinAbundanceTkach2012Dataset", _Fake)
    monkeypatch.setattr(module, "ProteinFoldChangeTkach2012Dataset", _Fake)
    module.main()
    assert built == [
        f"{tmp_path}/data/torchcell/protein_abundance_tkach2012",
        f"{tmp_path}/data/torchcell/protein_fold_change_tkach2012",
    ]
    assert capsys.readouterr().out.splitlines() == [
        "protein_abundance_tkach2012: 3 records",
        "protein_fold_change_tkach2012: 3 records",
    ]


# --------------------------------------------------------------------------- #
# The real release (skipped where the mirror is absent)
# --------------------------------------------------------------------------- #
def _mirror_file(*parts: str) -> Path:
    data_root = os.environ.get("DATA_ROOT")
    if not data_root:
        pytest.skip("DATA_ROOT is not set")
    path = Path(data_root).joinpath(*parts)
    if not path.exists():
        pytest.skip(f"{path} is not mirrored here")
    return path


@pytest.fixture(scope="module")
def released_rows() -> list[TableRow]:
    path = _mirror_file("torchcell-raw", module.CITATION_KEY, module.S1_RELPATH)
    assert hashlib.sha256(path.read_bytes()).hexdigest() == module.S1_SHA256
    return module.read_table_s1(path)


def test_released_table_counts(released_rows: list[TableRow]) -> None:
    ledger = build_ledger(released_rows)
    assert ledger.n_source_rows == 4148
    assert ledger.n_distinct_orfs == 4144
    assert ledger.duplicated_orfs == {
        "YBR163W": [260, 261],
        "YGL201C": [1432, 1433],
        "YMR288W": [3145, 3146],
        "YOR117W": [3642, 3643],
    }
    assert ledger.n_abundance == {"Control": 4067, "MMS": 4067, "HU": 4069}
    assert ledger.n_abundance_not_available == {"Control": 81, "MMS": 81, "HU": 79}
    assert ledger.n_log2_ratio == {"MMS": 4062, "HU": 4063}
    assert ledger.n_log2_ratio_not_available == {"MMS": 86, "HU": 85}
    assert sum(ledger.n_abundance.values()) == module.RELEASED_ABUNDANCE == 12203
    assert sum(ledger.n_log2_ratio.values()) == module.RELEASED_FOLD_CHANGE == 8125
    mms, hu = ledger.ratio_agreement["MMS"], ledger.ratio_agreement["HU"]
    assert (mms.n_equal, mms.n_different, mms.n_without_both_medians) == (3972, 90, 0)
    assert (hu.n_equal, hu.n_different, hu.n_without_both_medians) == (3882, 180, 1)
    assert mms.max_abs_difference == pytest.approx(0.26296528900028854, abs=1e-12)
    assert hu.max_abs_difference == pytest.approx(0.9790528177963713, abs=1e-12)
    assert ProteinAbundanceTkach2012Dataset.expected_records == 12203
    assert ProteinFoldChangeTkach2012Dataset.expected_records == 8125


def test_released_named_rows(released_rows: list[TableRow]) -> None:
    by_row = {row.sheet_row: row for row in released_rows}
    first, last = by_row[5], by_row[4152]
    assert (first.orf, first.abundance["Control"]) == ("YAL001C", 0.51983091)
    assert (last.orf, last.abundance["MMS"]) == ("YPR191W", 1.318046508)
    cmr1 = next(row for row in released_rows if row.orf == "YDL156W")
    assert cmr1.abundance == {
        "Control": 0.521791013,
        "MMS": 0.687772957,
        "HU": 0.660049671,
    }
    assert cmr1.log2_ratio == {"MMS": 0.3984602955795388, "HU": 0.33910249978958845}
    assert by_row[260].abundance == by_row[261].abundance
    assert by_row[260].replicate_id == "table_s1_row_260"
    assert by_row[1947].orf == "YIL115C" and by_row[1947].abundance["HU"] is None
    assert by_row[1947].log2_ratio["HU"] == -0.03466572514158801


def test_every_record_of_the_release_validates(released_rows: list[TableRow]) -> None:
    n_abundance = n_fold_change = 0
    for row in released_rows:
        for condition in module.CONDITIONS:
            median = row.abundance[condition]
            if median is not None:
                stored, _ = abundance_record(row, condition, "x")
                assert stored.phenotype.protein_abundance == {row.orf: median}
                n_abundance += 1
        for treatment in module.TREATMENTS:
            ratio = row.log2_ratio[treatment]
            if ratio is not None:
                experiment, _ = fold_change_record(row, treatment, "x")
                assert experiment.phenotype.protein_fold_change == {row.orf: ratio}
                n_fold_change += 1
    assert (n_abundance, n_fold_change) == (12203, 8125)


def test_held_out_tables_carry_the_counts_the_ledger_states() -> None:
    si = _mirror_file("torchcell-library", module.CITATION_KEY, "si")
    table_s2 = pd.read_excel(
        si / "si3.xls",
        sheet_name="Localization scoring",
        header=None,
        dtype=object,
        na_filter=False,
        engine="xlrd",
    )
    assert [str(table_s2.iat[3, c]) for c in (5, 6, 7)] == [
        "Control Localization",
        "MMS Localization",
        "HU Localization",
    ]
    calls = [
        sum(1 for r in range(4, table_s2.shape[0]) if str(table_s2.iat[r, c]).strip())
        for c in (5, 6, 7)
    ]
    assert calls == [254, 189, 173]
    assert sum(calls) == module.RELEASED_LOCALIZATION_CALLS
    table_s8 = pd.read_excel(
        si / "si9.xls", header=None, dtype=object, na_filter=False, engine="xlrd"
    )
    assert str(table_s8.iat[0, 0]).startswith(
        "Supplementary Table S8. Summary of YDL156W negative genetic interactions"
    )
    assert [str(table_s8.iat[3, c]) for c in (6, 7, 8)] == [
        "SGA score",
        "Standard Deviation",
        "P-value",
    ]
    scored = [
        r for r in range(4, table_s8.shape[0]) if isinstance(table_s8.iat[r, 6], float)
    ]
    assert len(scored) == module.RELEASED_CMR1_SGA_ROWS == 70
    assert all("YDL156W" in (table_s8.iat[r, 0], table_s8.iat[r, 3]) for r in scored)


def test_every_sourced_quote_is_verbatim_in_the_mirror() -> None:
    paper = _mirror_file("torchcell-library", module.CITATION_KEY, "paper.md")
    data = paper.read_bytes()
    assert hashlib.sha256(data).hexdigest() == module.PAPER_MD_SHA256
    text = data.decode("utf-8")
    strains = _mirror_file("torchcell-raw", module.CITATION_KEY, module.S9_RELPATH)
    assert hashlib.sha256(strains.read_bytes()).hexdigest() == module.S9_SHA256
    table_s9 = pd.read_excel(strains, header=None, dtype=object, na_filter=False)
    cells = {str(cell) for cell in table_s9.to_numpy().ravel()}
    for key, value in module.SOURCED_VALUES.items():
        if value.provenance.source_uri == module.S9_RELPATH:
            assert value.provenance.sha256 == module.S9_SHA256
            assert value.quote in cells, key
        else:
            assert value.provenance.sha256 == module.PAPER_MD_SHA256
            assert value.quote in text, key
    for gap in (module.ABUNDANCE_SE_GAP, module.FOLD_CHANGE_SE_GAP):
        assert gap.looked_in is not None
        assert gap.looked_in.sha256 == module.PAPER_MD_SHA256
