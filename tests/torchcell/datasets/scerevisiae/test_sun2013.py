# tests/torchcell/datasets/scerevisiae/test_sun2013.py
# [[tests.torchcell.datasets.scerevisiae.test_sun2013]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/datasets/scerevisiae/test_sun2013.py
"""Sun 2013 cDTA loader: the readers, the released design, the records and the ledgers.

The synthetic tests write a three-ORF release in the exact layout of the supplementary
files (carriage-return line ends, decimal commas with a trailing blank, ``low - high``
intervals, the 53 column blocks of ``DESIGN``) and build a store from it. The
real-mirror tests at the end read the deposited bytes and skip when the mirror is not
on disk.
"""

from __future__ import annotations

import hashlib
import json
import os
import os.path as osp
from pathlib import Path
from typing import Any

import openpyxl
import pytest
from pydantic import ValidationError

from torchcell.data import ManifestPinMismatchError
from torchcell.datamodels import schema as s
from torchcell.datamodels.media import YPD_LIQUID
from torchcell.datasets.scerevisiae import sun2013 as m
from torchcell.literature.manifest import ArtifactRecord, Manifest
from torchcell.verification.report import Level, LevelResult
from torchcell.verification.runners import load_records

_ORFS = ["YAL001C", "YAL002W", "YAL008W"]
_STATS = ["1,646 ", "1,290 ", "0,367 ", "-2,908 ", "0,011 ", "0,040 ", "-3,102 "]


def _name(code: str, tail: str) -> str:
    return f"{code}{tail} (median)"


def _header() -> list[str]:
    cells = ["orf", "gene"]
    for c in m.DESIGN:
        reference = _name(c.reference_code, "refKO6")
        sample = _name(c.sample_code, "smpKO6")
        versus = f"({sample[:-9]} vs {reference[:-9]})"
        cells += [
            reference,
            reference.replace("(median)", "(confidence)"),
            sample,
            sample.replace("(median)", "(confidence)"),
            *(f"{name} {versus}" for name, _ in m._CONTRAST_COLUMNS),
            f"significance (normalized) {versus}",
        ]
    return cells


def _row(orf: str, table: int, edits: dict[tuple[int, int], str]) -> list[str]:
    """One ORF row: block k holds reference ``table + k/100`` and sample twice that."""
    cells = [orf, orf.lower()]
    for c in m.DESIGN:
        ref = table + c.index / 100
        block = [
            f"{ref:.3f} ".replace(".", ","),
            f"{ref - 0.5:.3g} - {ref + 0.5:.3g}",
            f"{2 * ref:.3f} ".replace(".", ","),
            f"{2 * ref - 0.5:.3g} - {2 * ref + 0.5:.3g}",
            *_STATS,
            "induced",
        ]
        for (index, offset), text in edits.items():
            if index == c.index:
                block[offset] = text
        cells += block
    return cells


def _table_text(
    table: int,
    edits: dict[str, dict[tuple[int, int], str]] | None = None,
    orfs: list[str] | None = None,
) -> str:
    rows = [_header()]
    for orf in orfs or _ORFS:
        rows.append(_row(orf, table, (edits or {}).get(orf, {})))
    return "\r".join("\t".join(row) for row in rows)


#: The cells the synthetic degradation-rate table leaves empty or unreadable.
_RATE_EDITS: dict[str, dict[tuple[int, int], str]] = {
    "YAL002W": {(0, 2): "NA", (0, 3): "NA", **{(0, k): "NA" for k in range(4, 12)}},
    "YAL008W": {(0, 0): "NaN", (0, 1): "NA", (0, 4): "NA", (0, 5): "NA", (0, 11): "NA"},
}
_TOTAL_EDITS: dict[str, dict[tuple[int, int], str]] = {
    "YAL001C": {(3, 3): "41598,000 "}
}


def _write_s2(path: Path, rows: list[tuple[Any, ...]] | None = None) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    workbook = openpyxl.Workbook()
    sheet = workbook.active
    assert sheet is not None
    sheet.append([*m.S2_HEADER, None, None])
    body = rows or [
        (c.condition, c.reference, *(c.index + j / 10 for j in range(13)))
        for c in m.DESIGN
    ]
    for i, row in enumerate(body):
        sheet.append([*row, None, "TE.folds is the measured" if i == 0 else None])
    workbook.save(path)
    return path


@pytest.fixture
def synthetic(monkeypatch: pytest.MonkeyPatch) -> None:
    """Point the module's release-size constant at the three-ORF release."""
    monkeypatch.setattr(m, "N_ORFS", len(_ORFS))


def _raw_root(tmp_path: Path, name: str = "mrna_turnover_sun2013") -> Path:
    root = tmp_path / name
    _write_s2(root / "raw" / "si2.xlsx")
    for name, table, edits in (
        ("si3.txt", 3, _TOTAL_EDITS),
        ("si4.txt", 1, None),
        ("si5.txt", 0, _RATE_EDITS),
    ):
        (root / "raw" / name).write_text(_table_text(table, edits), newline="")
    return root


# --------------------------------------------------------------------------- #
# the released design
# --------------------------------------------------------------------------- #
def test_design_is_53_comparisons_of_which_three_are_held_out() -> None:
    assert len(m.DESIGN) == m.N_COMPARISONS == 53
    assert [c.index for c in m.DESIGN] == list(range(53))
    kinds = [c.kind for c in m.DESIGN]
    assert kinds.count("deletion") == 46
    assert kinds.count("phenanthroline") == kinds.count("cycloheximide") == 2
    held = [(c.index, c.condition, c.reference) for c in m.DESIGN if c.held_out]
    assert held == [
        (45, "xrn1pm", "Isogenic WT"),
        (47, "XRN1-AA", "XRN1-AA w/o Treatment"),
        (48, "xrn1", "xrn1pm"),
    ]
    assert m.EXPECTED_RECORDS == 53 - 3
    assert (m.DESIGN[0].condition, m.DESIGN[0].sample_code) == ("air1", "AIR1AIR1")
    assert (m.DESIGN[10].condition, m.DESIGN[10].sample_code) == ("edc2", "EC2SEDC2")
    assert (m.DESIGN[46].condition, m.DESIGN[46].reference_code) == ("xrn1", "WILD")
    assert m.DESIGN[52].condition == "cycloheximide 60 min"


def test_every_deletion_strain_is_bound_to_its_table_s1_row() -> None:
    assert len(m.STRAIN_ORFS) == 46
    assert m.STRAIN_ORFS["air1"].value == "YIL079C"
    assert m.STRAIN_ORFS["air1"].quote == (
        "| air1 | BY4741 MATa his3Δ1; leu2Δ0;met15Δ0; ura3Δ0; yil079c::kanMX4 |"
    )
    assert m.STRAIN_ORFS["caf40"].quote.endswith("ura3Δ0;ynl288w::kanMX4 |")
    assert m.STRAIN_ORFS["xrn1"].quote == (
        "|  |  | met15Δ0; ura3Δ0; ygl173c::kanMX4 |  |"
    )
    # 10 method values, 46 deletion strains, 5 quotes behind the held-out reasons
    assert len(m.SOURCED_VALUES) == 10 + 46 + 5
    assert {
        i: [s.value for s in c.held_out_source]
        for i, c in enumerate(m.DESIGN)
        if c.held_out_source
    } == {
        45: ["xrn1pm", "XRN1-WT"],
        47: ["Y40343", "XRN1AA"],
        48: ["xrn1pm is made from the xrn1 deletion strain", "xrn1pm"],
    }
    assert m.N_REPLICATES.value == 2
    # the doses and the culture volume are read from the OCR variant that prints
    # their unit; paper.md garbles the "ml"
    for value in (m.CYCLOHEXIMIDE_UG_PER_ML, m.PHENANTHROLINE_UG_PER_ML, m.MEDIUM):
        assert value.provenance.source_uri == m.PAPER_OCR300_MD
        assert value.provenance.sha256 == m.PAPER_OCR300_MD_SHA256
        assert " ml" in value.quote or "g/ml" in value.quote
    assert (m.CYCLOHEXIMIDE_UG_PER_ML.value, m.PHENANTHROLINE_UG_PER_ML.value) == (
        0.1,
        25.0,
    )


# --------------------------------------------------------------------------- #
# readers
# --------------------------------------------------------------------------- #
def test_read_table_s2_keeps_every_row_under_its_released_labels(
    tmp_path: Path,
) -> None:
    rows = m.read_table_s2(_write_s2(tmp_path / "si2.xlsx"))
    assert len(rows) == 53
    assert (rows[0].condition, rows[0].reference) == ("air1", "WT")
    assert rows[7].theoretical_total_level_fold == 7.0
    assert rows[7].total_level_fold == 7.1
    assert rows[7].synthesis_rate_fold == 7 + 11 / 10
    assert rows[7].synthesis_rate_fold_sd == 7 + 12 / 10
    assert rows[52].condition == "cycloheximide 60 min"


def test_read_table_s2_refuses_a_release_off_the_design(tmp_path: Path) -> None:
    body = [
        (c.condition, c.reference, *(float(j) for j in range(13))) for c in m.DESIGN
    ]
    with pytest.raises(RuntimeError, match="Table S2 has 52 rows, expected 53"):
        m.read_table_s2(_write_s2(tmp_path / "a.xlsx", body[:-1]))
    shifted = [body[1], body[0], *body[2:]]
    with pytest.raises(RuntimeError, match="Table S2 row 0 is"):
        m.read_table_s2(_write_s2(tmp_path / "b.xlsx", shifted))
    path = tmp_path / "c.xlsx"
    workbook = openpyxl.Workbook()
    sheet = workbook.active
    assert sheet is not None
    sheet.append(["Condition", "Ref"])
    workbook.save(path)
    with pytest.raises(RuntimeError, match="Table S2 header is"):
        m.read_table_s2(path)


def test_read_table_reads_the_release_format_and_counts_what_is_empty(
    synthetic: None, tmp_path: Path
) -> None:
    path = tmp_path / "si5.txt"
    path.write_text(_table_text(0, _RATE_EDITS), newline="")
    orfs, blocks = m.read_table(path, "si/si5.txt")
    assert orfs == _ORFS
    assert len(blocks) == 53
    first = blocks[0]
    assert first.label == "AIR1AIR1smpKO6 vs WILDrefKO6"
    assert blocks[52].label == (
        "WTCCxxxxxxxxmmmmppppeeeeaaaaaaaaaaaaaaaaCYCL60smpKO6 vs WTCCrefKO6"
    )
    # block 0 of table 0: reference 0.000, sample 0.000; YAL002W's sample is NA and
    # YAL008W's reference is NaN, so neither is a key
    assert first.sample.center == {"YAL001C": 0.0, "YAL008W": 0.0}
    assert first.reference.center == {"YAL001C": 0.0, "YAL002W": 0.0}
    assert (first.sample.n_na, first.sample.n_nan) == (1, 0)
    assert (first.reference.n_na, first.reference.n_nan) == (0, 1)
    assert (first.sample.n_interval_na, first.reference.n_interval_na) == (1, 1)
    assert first.sample.lower == {"YAL001C": -0.5, "YAL008W": -0.5}
    assert first.sample.upper == {"YAL001C": 0.5, "YAL008W": 0.5}
    assert first.contrast["fold_change"] == {"YAL001C": 1.646}
    assert first.contrast["t_statistic"] == {"YAL001C": -2.908, "YAL008W": -2.908}
    assert first.contrast["log_odds"]["YAL001C"] == -3.102
    assert first.call == {"YAL001C": "induced"}
    # YAL002W: 7 statistics and the call; YAL008W: both folds and the call
    assert first.n_contrast_na == 8 + 3
    tenth = blocks[10]
    assert tenth.reference.center["YAL002W"] == 0.1
    assert tenth.sample.center["YAL002W"] == 0.2
    assert (tenth.sample.lower["YAL002W"], tenth.sample.upper["YAL002W"]) == (-0.3, 0.7)
    assert tenth.n_contrast_na == 0


def test_read_table_keeps_a_date_serial_interval_out_of_the_bounds(
    synthetic: None, tmp_path: Path
) -> None:
    path = tmp_path / "si3.txt"
    path.write_text(_table_text(3, _TOTAL_EDITS), newline="")
    _, blocks = m.read_table(path, "si/si3.txt")
    side = blocks[3].sample
    assert side.unreadable_intervals == {"YAL001C": "41598,000 "}
    assert sorted(side.lower) == ["YAL002W", "YAL008W"]
    assert side.center["YAL001C"] == 6.06


@pytest.mark.parametrize(
    ("text", "message"),
    [
        (_table_text(0).replace("orf\tgene", "ORF\tgene"), "header is not orf, gene"),
        (
            _table_text(0).replace("AIR1AIR1", "AIR2AIR2"),
            "column block 0 is not 'air1'",
        ),
        (
            _table_text(0).replace("P.Value (AIR1", "p (AIR1"),
            "column block 0 is not 'air1'",
        ),
        (_table_text(0, orfs=_ORFS[:2]), "2 ORF rows, expected 3"),
        (_table_text(0, orfs=["YAL001C", "YAL001C", "YAL002W"]), "listed twice"),
        (_table_text(0) + "\tx", "row YAL008W has 639 cells"),
    ],
)
def test_read_table_refuses_a_file_off_the_released_layout(
    synthetic: None, tmp_path: Path, text: str, message: str
) -> None:
    path = tmp_path / "t.txt"
    path.write_text(text, newline="")
    with pytest.raises(RuntimeError, match=message):
        m.read_table(path, "si/si5.txt")


# --------------------------------------------------------------------------- #
# records
# --------------------------------------------------------------------------- #
def test_environment_and_genotype_state_the_drug_or_the_deletion() -> None:
    air1 = m.DESIGN[0]
    env = m.environment_of(air1, reference=False)
    assert env.media == YPD_LIQUID
    assert env.temperature is not None and env.temperature.value == 30.0
    assert (env.perturbations, env.duration_hours) == ([], None)
    perturbation = m.genotype_of(air1).perturbations[0]
    assert isinstance(perturbation, s.KanMxDeletionPerturbation)
    assert (perturbation.systematic_gene_name, perturbation.perturbed_gene_name) == (
        "YIL079C",
        "air1",
    )
    phen18, chx60 = m.DESIGN[49], m.DESIGN[52]
    assert m.genotype_of(phen18).perturbations == []
    treated = m.environment_of(phen18, reference=False)
    drug = treated.perturbations[0]
    assert isinstance(drug, s.SmallMoleculePerturbation)
    assert drug.compound.inchikey == "DGEZNRSVGBDHLK-UHFFFAOYSA-N"
    assert (drug.concentration.value, drug.concentration.unit) == (
        25.0,
        s.ConcentrationUnit.ug_per_ml,
    )
    assert treated.duration_hours == 18 / 60
    assert m.environment_of(phen18, reference=True) == env
    chx = m.environment_of(chx60, reference=False)
    drug = chx.perturbations[0]
    assert isinstance(drug, s.SmallMoleculePerturbation)
    assert drug.compound.inchikey == "YPHMISFOHDHNIV-FSZOTQKASA-N"
    assert (drug.concentration.value, chx.duration_hours) == (0.1, 1.0)
    untimed = chx60.model_copy(update={"condition": "cycloheximide"})
    with pytest.raises(RuntimeError, match="names no treatment time"):
        m.environment_of(untimed, reference=False)


def _by_condition(records: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Records keyed by the released condition their genotype and environment name."""
    out: dict[str, dict[str, Any]] = {}
    for record in records:
        comparison = m._comparison_of(record)
        assert comparison is not None
        out[comparison.condition] = record
    return out


def test_process_stores_fifty_records_and_writes_both_ledgers(
    synthetic: None, tmp_path: Path, raw_pin_calls: list[Any]
) -> None:
    root = _raw_root(tmp_path)
    dataset = m.MrnaTurnoverSun2013Dataset(root=str(root))
    assert len(dataset) == 50
    assert dataset.experiment_class is s.MRNATurnoverExperiment
    assert dataset.reference_class is s.MRNATurnoverExperimentReference
    assert dataset.preprocess_raw(1) == 1
    with pytest.raises(NotImplementedError):
        dataset.create_experiment()
    assert raw_pin_calls[-1] == (
        "sun2013",
        str(root / "raw"),
        {
            "si2.xlsx": m.S2_SHA256,
            "si3.txt": m.S3_SHA256,
            "si4.txt": m.S4_SHA256,
            "si5.txt": m.S5_SHA256,
        },
    )
    dataset.close_lmdb()
    records = load_records(str(root))
    assert len(records) == 50
    air1 = records[0]
    assert air1["experiment"]["experiment_type"] == "mrna_turnover"
    assert air1["experiment"]["genotype"]["perturbations"][0][
        "systematic_gene_name"
    ] == ("YIL079C")
    phenotype = air1["experiment"]["phenotype"]
    assert phenotype["label_name"] == "mrna_degradation_rate"
    assert phenotype["mrna_degradation_rate"] == {"YAL001C": 0.0, "YAL008W": 0.0}
    assert phenotype["total_level"] == dict.fromkeys(_ORFS, 6.0)
    assert phenotype["labeled_level"] == dict.fromkeys(_ORFS, 2.0)
    assert phenotype["total_level_lower"]["YAL002W"] == 5.5
    assert phenotype["total_level_upper"]["YAL002W"] == 6.5
    # nothing about the contrast is on the per-arm leaf
    assert not [name for name in phenotype if "contrast" in name or "fold" in name]
    assert phenotype["measurement_type"] == m.MEASUREMENT_TYPE
    assert (phenotype["labeling_time_minutes"], phenotype["n_replicates"]) == (6.0, 2)
    assert phenotype["rate_time_unit"] is None
    assert sorted(g["field"] for g in phenotype["provenance_gaps"]) == [
        "confidence_level",
        "interval_method",
        "rate_time_unit",
    ]
    reference = air1["reference"]
    assert reference["genome_reference"]["strain"] == "BY4741"
    ref_phenotype = reference["phenotype_reference"]
    assert ref_phenotype["mrna_degradation_rate"] == {"YAL001C": 0.0, "YAL002W": 0.0}
    assert ref_phenotype["total_level"] == dict.fromkeys(_ORFS, 3.0)
    # every stored comparison once (LMDB keys sort as text, so not in release order)
    by_condition = _by_condition(records)
    assert sorted(by_condition) == sorted(
        c.condition for c in m.DESIGN if c.held_out is None
    )
    phen60 = by_condition["phenanthrolin 60 min"]
    chx10 = by_condition["cycloheximide 10 min"]
    assert phen60["experiment"]["genotype"]["perturbations"] == []
    assert phen60["experiment"]["phenotype"]["labeling_time_minutes"] is None
    assert "labeling_time_minutes" in {
        g["field"] for g in phen60["experiment"]["phenotype"]["provenance_gaps"]
    }
    assert phen60["reference"]["phenotype_reference"]["labeling_time_minutes"] == 6.0
    assert chx10["experiment"]["phenotype"]["labeling_time_minutes"] == 10.0
    assert chx10["experiment"]["environment"]["duration_hours"] == 10 / 60
    assert chx10["reference"]["environment_reference"]["perturbations"] == []
    # record 3 (ccr4) carries the date-serial interval: no bound for that ORF
    ccr4 = by_condition["ccr4"]["experiment"]["phenotype"]
    assert sorted(ccr4["total_level_lower"]) == ["YAL002W", "YAL008W"]
    assert sorted(ccr4["total_level"]) == _ORFS

    held = json.loads((root / "preprocess" / "held_out.json").read_text())
    assert (
        held["released_comparisons"],
        held["stored_comparisons"],
        held["held_out_comparisons"],
        held["orf_rows_per_table"],
    ) == (53, 50, 3, 3)
    assert [h["index"] for h in held["held_out"]] == [45, 47, 48]
    # every held-out reason carries the verbatim quotes it rests on
    assert [[s["value"] for s in h["held_out_source"]] for h in held["held_out"]] == [
        ["xrn1pm", "XRN1-WT"],
        ["Y40343", "XRN1AA"],
        ["xrn1pm is made from the xrn1 deletion strain", "xrn1pm"],
    ]
    assert held["held_out"][1]["held_out_source"][0]["quote"] == (
        "| 49 | Y40343 | W303 MATalpha tor1-1fpr1::NAT RPL13A-2×FKBP12::TRP1 |"
    )
    census = json.loads((root / "preprocess" / "cell_census.json").read_text())
    assert sorted(census) == ["labeled_level", "mrna_degradation_rate", "total_level"]
    rate0 = census["mrna_degradation_rate"][0]
    assert rate0["sample"] == {
        "values": 2,
        "na": 1,
        "nan": 0,
        "intervals": 2,
        "interval_na": 1,
        "interval_unreadable": 0,
    }
    assert (rate0["reference_side"]["nan"], rate0["contrast_na"]) == (1, 11)
    assert census["total_level"][3]["unreadable_intervals"]["sample"] == {
        "YAL001C": "41598,000 "
    }
    assert [row["stored"] for row in census["total_level"]].count(False) == 3


def test_process_stores_fifty_contrast_records_with_gapped_references(
    synthetic: None, tmp_path: Path
) -> None:
    root = _raw_root(tmp_path, "mrna_turnover_contrast_sun2013")
    dataset = m.MrnaTurnoverContrastSun2013Dataset(root=str(root))
    assert len(dataset) == 50
    assert dataset.experiment_class is s.MRNATurnoverContrastExperiment
    assert dataset.reference_class is s.MRNATurnoverContrastExperimentReference
    assert dataset.raw_file_names == ["si2.xlsx", "si3.txt", "si4.txt", "si5.txt"]
    assert dataset.preprocess_raw(1) == 1
    with pytest.raises(NotImplementedError):
        dataset.create_experiment()
    dataset.close_lmdb()
    records = load_records(str(root))
    assert len(records) == 50
    by_condition = _by_condition(records)
    assert sorted(by_condition) == sorted(
        c.condition for c in m.DESIGN if c.held_out is None
    )
    air1 = by_condition["air1"]
    assert air1["experiment"]["experiment_type"] == "mrna_turnover_contrast"
    assert air1["experiment"]["genotype"]["perturbations"][0][
        "systematic_gene_name"
    ] == ("YIL079C")
    phenotype = air1["experiment"]["phenotype"]
    assert phenotype["label_name"] == "mrna_degradation_rate_contrast"
    assert phenotype["contrast_label"] == "AIR1AIR1smpKO6 vs WILDrefKO6"
    assert phenotype["measurement_type"] == m.CONTRAST_MEASUREMENT_TYPE
    rate = phenotype["mrna_degradation_rate_contrast"]
    assert rate["fold_change"] == {"YAL001C": 1.646}
    assert rate["call"] == {"YAL001C": "induced"}
    assert rate["p_value_adjusted"] == {"YAL001C": 0.04, "YAL008W": 0.04}
    assert phenotype["total_level_contrast"]["p_value"] == dict.fromkeys(_ORFS, 0.011)
    assert phenotype["labeled_level_contrast"]["log_odds"] == dict.fromkeys(
        _ORFS, -3.102
    )
    assert phenotype["global_fold_summary"]["condition"] == "air1"
    assert phenotype["global_fold_summary"]["degradation_rate_fold"] == 0.7
    assert (phenotype["test_name"], phenotype["p_value_adjustment_method"]) == (
        None,
        None,
    )
    assert sorted(g["field"] for g in phenotype["provenance_gaps"]) == [
        "p_value_adjustment_method",
        "test_name",
    ]
    assert (
        phenotype["n_replicates_condition"],
        phenotype["n_replicates_reference"],
    ) == (2, 2)
    # the reference arm tests nothing: three typed gaps and no summary
    reference = air1["reference"]["phenotype_reference"]
    assert reference["contrast_label"] == phenotype["contrast_label"]
    assert reference["global_fold_summary"] is None
    assert [reference[f"{q}_contrast"] for q in m.TABLE_QUANTITY.values()] == [
        None,
        None,
        None,
    ]
    assert sorted(g["field"] for g in reference["provenance_gaps"]) == [
        "labeled_level_contrast",
        "mrna_degradation_rate_contrast",
        "total_level_contrast",
    ]
    xrn1 = by_condition["xrn1"]["experiment"]["phenotype"]["global_fold_summary"]
    assert (xrn1["condition"], xrn1["reference"]) == ("xrn1", "WT")
    chx10 = by_condition["cycloheximide 10 min"]
    assert chx10["experiment"]["environment"]["duration_hours"] == 10 / 60
    assert chx10["reference"]["environment_reference"]["perturbations"] == []
    held = json.loads((root / "preprocess" / "held_out.json").read_text())
    assert held["dataset"] == dataset.name
    assert (held["stored_comparisons"], held["held_out_comparisons"]) == (50, 3)
    assert [h["index"] for h in held["held_out"]] == [45, 47, 48]


def test_contrast_label_refuses_tables_that_disagree(
    synthetic: None, tmp_path: Path
) -> None:
    path = tmp_path / "si5.txt"
    path.write_text(_table_text(0, _RATE_EDITS), newline="")
    _, blocks = m.read_table(path, "si/si5.txt")
    assert m.contrast_label_of({"a": blocks[0], "b": blocks[0]}) == blocks[0].label
    with pytest.raises(RuntimeError, match="label one comparison"):
        m.contrast_label_of({"a": blocks[0], "b": blocks[1]})


def test_process_refuses_tables_whose_orf_rows_differ(
    synthetic: None, tmp_path: Path
) -> None:
    root = _raw_root(tmp_path)
    other = ["YAL001C", "YAL002W", "YAL009W"]
    (root / "raw" / "si4.txt").write_text(_table_text(1, orfs=other), newline="")
    with pytest.raises(RuntimeError, match="ORF rows differ from the other tables"):
        m.MrnaTurnoverSun2013Dataset(root=str(root))


def test_download_links_the_pinned_files_and_refuses_a_manifest_off_the_pin(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data_root = tmp_path / "dr"
    mirror = data_root / m.RAW_DIR_REL
    pins: dict[str, str] = {}
    records = []
    for relpath in m.RAW_PINS:
        path = mirror / relpath
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(f"synthetic {relpath}".encode())
        pins[relpath] = hashlib.sha256(path.read_bytes()).hexdigest()
        records.append(
            ArtifactRecord(
                path=relpath,
                role="si_data",
                bytes=path.stat().st_size,
                sha256=pins[relpath],
                source="synthetic",
            )
        )
    manifest = Manifest(citation_key=m.CITATION_KEY, doi=m.DOI, files=records)
    (mirror / "manifest.json").write_text(manifest.model_dump_json())
    assert m.manifest_sha256(manifest, "si/si3.txt") == pins["si/si3.txt"]
    with pytest.raises(KeyError):
        m.manifest_sha256(manifest, "si/si9.txt")
    monkeypatch.setenv("DATA_ROOT", str(data_root))
    monkeypatch.setattr(m, "RAW_PINS", pins)
    dataset = m.MrnaTurnoverSun2013Dataset.__new__(m.MrnaTurnoverSun2013Dataset)
    dataset.root = str(tmp_path / "store")
    assert dataset.raw_file_names == ["si2.xlsx", "si3.txt", "si4.txt", "si5.txt"]
    m.MrnaTurnoverSun2013Dataset.download(dataset)
    raw = tmp_path / "store" / "raw"
    assert sorted(os.listdir(raw)) == ["si2.xlsx", "si3.txt", "si4.txt", "si5.txt"]
    assert os.readlink(raw / "si3.txt") == str(mirror / "si/si3.txt")
    (mirror / "si/si5.txt").rename(mirror / "si/gone.txt")
    with pytest.raises(RuntimeError, match="required raw artifact missing"):
        m.MrnaTurnoverSun2013Dataset.download(dataset)
    monkeypatch.setattr(m, "RAW_PINS", {**pins, "si/si2.xlsx": "0" * 64})
    with pytest.raises(ManifestPinMismatchError):
        m.MrnaTurnoverSun2013Dataset.download(dataset)
    # the contrast store links the same four pinned files
    monkeypatch.setattr(m, "RAW_PINS", pins)
    (mirror / "si/gone.txt").rename(mirror / "si/si5.txt")
    contrast = m.MrnaTurnoverContrastSun2013Dataset.__new__(
        m.MrnaTurnoverContrastSun2013Dataset
    )
    contrast.root = str(tmp_path / "contrast_store")
    m.MrnaTurnoverContrastSun2013Dataset.download(contrast)
    assert sorted(os.listdir(tmp_path / "contrast_store" / "raw")) == [
        "si2.xlsx",
        "si3.txt",
        "si4.txt",
        "si5.txt",
    ]


# --------------------------------------------------------------------------- #
# the schema leaf
# --------------------------------------------------------------------------- #
def _phenotype_fields() -> dict[str, Any]:
    return {
        "mrna_degradation_rate": {"YAL001C": 0.06},
        "mrna_degradation_rate_lower": {"YAL001C": 0.04},
        "mrna_degradation_rate_upper": {"YAL001C": 0.09},
        "total_level": {"YAL001C": 2.8, "YAL002W": 1.0},
        "measurement_type": "cdta",
        "rate_time_unit": "per_minute",
        "labeling_time_minutes": 6.0,
        "confidence_level": 0.95,
        "interval_method": "bootstrap",
        "n_replicates": 2,
    }


def test_mrna_turnover_phenotype_holds_rates_levels_and_an_interval() -> None:
    phenotype = s.MRNATurnoverPhenotype(**_phenotype_fields())
    assert (phenotype.label_name, phenotype.graph_level) == (
        "mrna_degradation_rate",
        "node",
    )
    # the label is not the served protein leaf's (owner ruling of 2026-12-07)
    assert (
        s.ProteinTurnoverPhenotype.model_fields["label_name"].default
        != phenotype.label_name
    )
    assert phenotype.label_statistic_name is None
    assert phenotype.replicate_id is None
    restored = s.MRNATurnoverPhenotype.model_validate_json(phenotype.model_dump_json())
    assert restored == phenotype
    # the center need not lie inside its released interval
    outside = {**_phenotype_fields(), "mrna_degradation_rate": {"YAL001C": 0.5}}
    assert s.MRNATurnoverPhenotype(**outside).mrna_degradation_rate == {"YAL001C": 0.5}
    # a contrast statistic is not a field of the per-arm leaf
    assert not [
        name
        for name in s.MRNATurnoverPhenotype.model_fields
        if "contrast" in name or "fold" in name
    ]
    with pytest.raises(ValidationError):
        s.MRNATurnoverPhenotype(
            **{**_phenotype_fields(), "total_level_contrast": _contrast_fields()}
        )


@pytest.mark.parametrize(
    ("edit", "message"),
    [
        ({"mrna_degradation_rate": {}}, "mrna_degradation_rate cannot be empty"),
        ({"n_replicates": 0}, "n_replicates must be >= 1"),
        ({"mrna_degradation_rate": {"YAL001C": -0.1}}, "finite and non-negative"),
        ({"total_level": {"YAL001C": float("inf")}}, "finite and non-negative"),
        ({"mrna_degradation_rate_upper": None}, "needs both bounds or neither"),
        ({"mrna_degradation_rate_upper": {"YAL002W": 1.0}}, "keys differ"),
        ({"mrna_degradation_rate_upper": {"YAL001C": 0.01}}, "are not ordered"),
        (
            {"total_level": None, "total_level_lower": {}, "total_level_upper": {}},
            "bounds are stored without total_level",
        ),
        ({"confidence_level": None}, "an interval states its confidence_level"),
        ({"interval_method": None}, "an interval states its interval_method"),
        ({"confidence_level": 95.0}, r"a fraction in \(0, 1\)"),
        (
            {"mrna_degradation_rate_lower": None, "mrna_degradation_rate_upper": None},
            "confidence_level describes stored bounds",
        ),
        ({"rate_time_unit": None}, "rate_time_unit is set or carries"),
        ({"labeling_time_minutes": None}, "labeling_time_minutes is set or carries"),
        ({"labeling_time_minutes": 0.0}, "labeling_time_minutes must be positive"),
    ],
)
def test_mrna_turnover_phenotype_refuses(edit: dict[str, Any], message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        s.MRNATurnoverPhenotype(**{**_phenotype_fields(), **edit})


def test_mrna_turnover_phenotype_accepts_typed_gaps_for_unstated_values() -> None:
    fields = {
        **_phenotype_fields(),
        "confidence_level": None,
        "interval_method": None,
        "rate_time_unit": None,
        "provenance_gaps": [
            m.RATE_UNIT_GAP,
            m.CONFIDENCE_LEVEL_GAP,
            m.INTERVAL_METHOD_GAP,
        ],
    }
    phenotype = s.MRNATurnoverPhenotype(**fields)
    assert phenotype.gapped_fields() == {
        "rate_time_unit",
        "confidence_level",
        "interval_method",
    }


def _contrast_fields() -> dict[str, Any]:
    return {
        "fold_change": {"YAL001C": 1.6},
        "fold_change_normalized": {"YAL001C": 1.3},
        "log_fold_change": {"YAL001C": 0.37},
        "t_statistic": {"YAL001C": -2.9},
        "p_value": {"YAL001C": 0.011},
        "p_value_adjusted": {"YAL001C": 0.04},
        "log_odds": {"YAL001C": -3.1},
        "call": {"YAL001C": "repressed"},
    }


def test_contrast_statistics_hold_the_released_columns_and_refuse_bad_ones() -> None:
    contrast = s.MRNAContrastStatistics(**_contrast_fields())
    assert contrast.call == {"YAL001C": s.MRNAContrastCall.repressed}
    assert [c.value for c in s.MRNAContrastCall] == ["not", "induced", "repressed"]
    with pytest.raises(ValidationError, match="t_statistic for YAL001C must be finite"):
        s.MRNAContrastStatistics(
            **{**_contrast_fields(), "t_statistic": {"YAL001C": float("nan")}}
        )
    with pytest.raises(ValidationError, match="p_value for YAL001C must lie in"):
        s.MRNAContrastStatistics(**{**_contrast_fields(), "p_value": {"YAL001C": 1.5}})
    with pytest.raises(ValidationError, match="p_value_adjusted for YAL001C must lie"):
        s.MRNAContrastStatistics(
            **{**_contrast_fields(), "p_value_adjusted": {"YAL001C": -0.1}}
        )
    with pytest.raises(ValidationError):
        s.MRNAContrastStatistics(**{**_contrast_fields(), "call": {"YAL001C": "up"}})
    # the adjusted p-value is named as the served leaves name theirs
    assert "p_value_adjusted" in s.MRNAContrastStatistics.model_fields
    assert "adjusted_p_value" not in s.MRNAContrastStatistics.model_fields
    assert (
        "protein_fold_change_p_value_adjusted"
        in s.ProteinFoldChangePhenotype.model_fields
    )


def _contrast_phenotype_fields() -> dict[str, Any]:
    return {
        "measurement_type": "cdta_contrast",
        "contrast_label": "air1 vs WT",
        "test_name": "moderated t test",
        "mrna_degradation_rate_contrast": _contrast_fields(),
        "total_level_contrast": _contrast_fields(),
        "labeled_level_contrast": _contrast_fields(),
        "p_value_adjustment_method": "benjamini_hochberg",
        "n_replicates_condition": 2,
        "n_replicates_reference": 2,
    }


_NO_BLOCKS: dict[str, Any] = {
    "mrna_degradation_rate_contrast": None,
    "total_level_contrast": None,
    "labeled_level_contrast": None,
}


def test_contrast_phenotype_holds_the_blocks_and_gaps_a_reference() -> None:
    phenotype = s.MRNATurnoverContrastPhenotype(**_contrast_phenotype_fields())
    assert (phenotype.label_name, phenotype.graph_level) == (
        "mrna_degradation_rate_contrast",
        "node",
    )
    assert phenotype.global_fold_summary is None
    restored = s.MRNATurnoverContrastPhenotype.model_validate_json(
        phenotype.model_dump_json()
    )
    assert restored == phenotype
    # a source that names neither its test nor its correction: two typed gaps
    unnamed = s.MRNATurnoverContrastPhenotype(
        **{
            **_contrast_phenotype_fields(),
            "test_name": None,
            "p_value_adjustment_method": None,
            "provenance_gaps": [m.TEST_NAME_GAP, m.P_VALUE_ADJUSTMENT_GAP],
        }
    )
    assert unnamed.gapped_fields() == {"test_name", "p_value_adjustment_method"}
    # the reference arm: every block a typed gap, no test and no correction
    reference = s.MRNATurnoverContrastPhenotype(
        measurement_type="cdta_contrast",
        contrast_label="air1 vs WT",
        **_NO_BLOCKS,
        provenance_gaps=list(m.REFERENCE_CONTRAST_GAPS),
    )
    assert reference.gapped_fields() == set(_NO_BLOCKS)
    assert [gap.field for gap in m.REFERENCE_CONTRAST_GAPS] == [
        "total_level_contrast",
        "labeled_level_contrast",
        "mrna_degradation_rate_contrast",
    ]


@pytest.mark.parametrize(
    ("edit", "message"),
    [
        ({"total_level_contrast": None}, "is unset and carries no ProvenanceGap"),
        ({"test_name": None}, "a stored contrast states its test_name"),
        (
            {"p_value_adjustment_method": None},
            "a stored contrast states its p_value_adjustment_method",
        ),
        ({"n_replicates_condition": 0}, "n_replicates_condition must be a positive"),
        ({"n_replicates_reference": 0}, "n_replicates_reference must be a positive"),
        ({"measurement_type": " "}, "measurement_type cannot be blank"),
        ({"contrast_label": ""}, "contrast_label cannot be blank"),
    ],
)
def test_contrast_phenotype_refuses(edit: dict[str, Any], message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        s.MRNATurnoverContrastPhenotype(**{**_contrast_phenotype_fields(), **edit})


@pytest.mark.parametrize(
    ("edit", "message"),
    [
        ({"test_name": "t test"}, "test_name describes stored contrast blocks"),
        (
            {"p_value_adjustment_method": "benjamini_hochberg"},
            "p_value_adjustment_method describes stored contrast blocks",
        ),
        (
            {"global_fold_summary": "summary"},
            "global_fold_summary summarizes a stored contrast",
        ),
    ],
)
def test_contrast_reference_phenotype_refuses(
    edit: dict[str, Any], message: str, tmp_path: Path
) -> None:
    if "global_fold_summary" in edit:
        edit = {
            "global_fold_summary": m.read_table_s2(_write_s2(tmp_path / "s2.xlsx"))[0]
        }
    with pytest.raises(ValidationError, match=message):
        s.MRNATurnoverContrastPhenotype(
            measurement_type="cdta_contrast",
            contrast_label="air1 vs WT",
            **_NO_BLOCKS,
            provenance_gaps=list(m.REFERENCE_CONTRAST_GAPS),
            **edit,
        )


def test_the_experiment_pair_is_registered_under_mrna_turnover() -> None:
    assert s.MRNATurnoverExperiment.model_fields["experiment_type"].default == (
        "mrna_turnover"
    )
    assert (
        s.MRNATurnoverExperimentReference.model_fields[
            "experiment_reference_type"
        ].default
        == "mrna_turnover"
    )
    assert s.EXPERIMENT_TYPE_MAP["mrna_turnover"] is s.MRNATurnoverExperiment
    assert (
        s.EXPERIMENT_TYPE_MAP["mrna_turnover_contrast"]
        is s.MRNATurnoverContrastExperiment
    )
    assert (
        s.EXPERIMENT_REFERENCE_TYPE_MAP["mrna_turnover_contrast"]
        is s.MRNATurnoverContrastExperimentReference
    )
    assert (
        s.MRNATurnoverContrastExperiment.model_fields["phenotype"].annotation
        is s.MRNATurnoverContrastPhenotype
    )


# --------------------------------------------------------------------------- #
# verification: the family gate plus this release's pins, on the synthetic store
# --------------------------------------------------------------------------- #
#: Released cells the synthetic stores hold. A full per-arm record is 3 quantities x 2
#: sides x 3 ORFs x (median, low, high) = 54, so 50 are 2,700; the edits remove 3
#: (YAL002W's sample median and interval in the air1 rate block), 3 (YAL008W's
#: reference median and interval) and 2 (the date-serial interval of ccr4). A full
#: contrast record is 3 quantities x 3 ORFs x 8 contrast columns + 13 Table S2 cells =
#: 85, so 50 are 4,250; the edits remove 8 (YAL002W's contrast cells in the air1 rate
#: block) and 3 (YAL008W's two folds and its call).
_SYNTHETIC_ARM_CELLS = 2700 - 3 - 3 - 2
_SYNTHETIC_CONTRAST_CELLS = 4250 - 8 - 3


def _built(
    tmp_path: Path, *, contrast: bool = False
) -> tuple[Path, list[dict[str, Any]]]:
    """A synthetic store under ``<tmp>/data/torchcell`` and its records."""
    parent = tmp_path / "data" / "torchcell"
    parent.mkdir(parents=True, exist_ok=True)
    dataset: Any
    if contrast:
        root = _raw_root(parent, "mrna_turnover_contrast_sun2013")
        dataset = m.MrnaTurnoverContrastSun2013Dataset(root=str(root))
    else:
        root = _raw_root(parent)
        dataset = m.MrnaTurnoverSun2013Dataset(root=str(root))
    dataset.close_lmdb()
    return root, load_records(str(root))


def _by_name(report: Any) -> dict[str, Any]:
    return {result.name: result for result in report.results}


_FAMILY_RESULTS = [
    ("L0", "structural", True),
    ("L1", "count", True),
    ("L1", "one_record_per_contrast", True),
    ("L1", "provenance_gaps", True),
    ("L2", "reference_side_carries_no_contrast", True),
    ("L3", "measurement_type_consistent", True),
    ("L3", "reference_shares_measurement_basis", True),
    ("L1", "released_design_accounted", True),
    ("L2", "stored_cells_are_the_released_cells", True),
]
_ACCOUNTED = {
    "released": 53,
    "stored": 50,
    "held_out": [45, 47, 48],
    "unrecognized_records": 0,
    "missing": [],
}


def test_verify_build_runs_the_family_gate_and_the_release_pins(
    synthetic: None,
    tmp_path: Path,
    raw_pin_calls: list[Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root, _ = _built(tmp_path)
    report = m.verify_build(str(root), data_root=str(tmp_path))
    assert raw_pin_calls[-1][1] == str(root / "raw")
    assert report.dataset_name == "mrna_turnover_sun2013"
    assert report.provenance.sha256 == m.S5_SHA256
    assert report.provenance.method is not None
    assert "one MRNATurnoverExperiment per stored comparison" in (
        report.provenance.method
    )
    # no library mirror under tmp_path, so no quote row is added
    assert [(r.level.name, r.name, r.passed) for r in report.results] == [
        *_FAMILY_RESULTS,
        ("L2", "rated_orfs_have_levels", True),
    ]
    results = _by_name(report)
    assert results["count"].details == {"observed": 50, "expected": 50}
    assert results["released_design_accounted"].details == _ACCOUNTED
    assert results["stored_cells_are_the_released_cells"].details == {
        "n_cells": _SYNTHETIC_ARM_CELLS,
        "differing": [],
    }
    # 50 records x 2 sides x 3 ORFs, less the one rate each side of air1 leaves empty
    assert results["rated_orfs_have_levels"].details["n_rates"] == 300 - 2
    assert report.passed
    written = json.loads((root / "preprocess" / "verification_report.json").read_text())
    assert written["dataset_name"] == "mrna_turnover_sun2013"
    assert len(written["results"]) == 10

    # with a library mirror present the quotes are audited too
    library = tmp_path / "torchcell-library"
    library.mkdir()
    monkeypatch.setattr(
        m,
        "audit_quotes",
        lambda library_root: [
            LevelResult(
                level=Level.L3,
                name="quote_stub",
                passed=True,
                message=str(library_root),
            )
        ],
    )
    quoted = m.verify_build(str(root), data_root=str(tmp_path))
    assert quoted.passed
    assert _by_name(quoted)["quote_stub"].message == str(library)
    assert len(quoted.results) == 11


def test_verify_build_reads_the_contrast_store_by_its_experiment_type(
    synthetic: None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root, _ = _built(tmp_path, contrast=True)
    report = m.verify_build(str(root), data_root=str(tmp_path))
    assert report.dataset_name == "mrna_turnover_contrast_sun2013"
    assert report.provenance.method is not None
    assert "one MRNATurnoverContrastExperiment per stored comparison" in (
        report.provenance.method
    )
    assert [(r.level.name, r.name, r.passed) for r in report.results] == [
        *_FAMILY_RESULTS,
        ("L4", "table_s2_folds_match_per_orf_median_folds", False),
    ]
    results = _by_name(report)
    assert results["released_design_accounted"].details == _ACCOUNTED
    assert results["stored_cells_are_the_released_cells"].details == {
        "n_cells": _SYNTHETIC_CONTRAST_CELLS,
        "differing": [],
    }
    # 50 samples with two gaps each and 50 references with three
    assert results["reference_side_carries_no_contrast"].details["carrying"] == []
    # the synthetic Table S2 holds index + j/10, not a fold: the cross-table rule fails
    cross = results["table_s2_folds_match_per_orf_median_folds"]
    assert cross.details["n_deletion_records"] == 46
    assert cross.details["tolerance"] == 0.05
    assert not report.passed
    # with the cross-table tolerance lifted the same store passes
    monkeypatch.setattr(m, "S2_FOLD_TOLERANCE", 1e9)
    assert m.verify_build(str(root), data_root=str(tmp_path)).passed


def test_runner_dispatches_to_the_loader_gate_and_pins_the_registry_count(
    synthetic: None,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from torchcell.verification import runners

    root, _ = _built(tmp_path)
    spec = runners.MRNA_TURNOVER_DATASETS["mrna_turnover_sun2013"]
    assert spec["root"] == "data/torchcell/mrna_turnover_sun2013"
    assert spec["expected_count"] == m.EXPECTED_RECORDS == 50
    assert spec["provenance"].citation_key == m.CITATION_KEY
    assert spec["provenance"].sha256 == m.S5_SHA256
    report = runners.verify_mrna_turnover_dataset(
        "mrna_turnover_sun2013", str(tmp_path)
    )
    assert report.results[-1].name == "registry_count"
    assert report.results[-1].details == {"observed": 50, "expected": 50}
    assert report.passed
    contrast_root, _ = _built(tmp_path, contrast=True)
    contrast_spec = runners.MRNA_TURNOVER_DATASETS["mrna_turnover_contrast_sun2013"]
    assert contrast_spec["root"] == "data/torchcell/mrna_turnover_contrast_sun2013"
    assert contrast_spec["expected_count"] == m.EXPECTED_RECORDS
    assert contrast_spec["provenance"].sha256 == m.S5_SHA256
    contrast_report = runners.verify_mrna_turnover_dataset(
        "mrna_turnover_contrast_sun2013", str(tmp_path)
    )
    assert contrast_report.results[-1].name == "registry_count"
    assert contrast_report.results[-1].details == {"observed": 50, "expected": 50}
    # the synthetic release's Table S2 folds are not its per-ORF medians, so the
    # cross-table L4 is the one rule the synthetic contrast store fails
    assert [r.name for r in contrast_report.results if not r.passed] == [
        "table_s2_folds_match_per_orf_median_folds"
    ]
    assert runners.run_mrna_turnover(str(tmp_path)) is False
    out = capsys.readouterr().out
    assert f"-> wrote {root / 'preprocess'}" in out
    assert f"-> wrote {contrast_root / 'preprocess'}" in out
    monkeypatch.delitem(
        runners.MRNA_TURNOVER_DATASETS, "mrna_turnover_contrast_sun2013"
    )
    assert runners.run_mrna_turnover(str(tmp_path)) is True

    # a registry count the store does not have fails the family run
    monkeypatch.setitem(
        runners.MRNA_TURNOVER_DATASETS,
        "mrna_turnover_sun2013",
        {**spec, "expected_count": 51},
    )
    assert runners.run_mrna_turnover(str(tmp_path)) is False


def test_release_rules_name_what_a_broken_store_breaks(
    synthetic: None, tmp_path: Path
) -> None:
    root, records = _built(tmp_path)
    by_condition = _by_condition(records)

    # a record dropped from the store is missing from the released design
    without = [r for r in records if r is not by_condition["air1"]]
    accounted = m._l1_released_design_accounted(without)
    assert not accounted.passed
    assert accounted.details["missing"] == [0]
    reread = m._l2_stored_cells_are_the_released_cells(
        without, root / "raw", contrast=False
    )
    assert reread.details["differing"] == [{"index": 0, "side": "absent"}]

    # a record whose genotype is no stored comparison's is counted, not matched
    stray = json.loads(json.dumps(by_condition["air1"], default=str))
    stray["experiment"]["genotype"]["perturbations"] = []
    assert m._comparison_of(stray) is None
    unrecognized = m._l1_released_design_accounted([*without, stray])
    assert not unrecognized.passed
    assert unrecognized.details["unrecognized_records"] == 1

    # one stored cell off the released bytes is found on its side of its comparison
    ccr4 = by_condition["ccr4"]
    ccr4["reference"]["phenotype_reference"]["total_level"]["YAL001C"] += 1.0
    reread = m._l2_stored_cells_are_the_released_cells(
        records, root / "raw", contrast=False
    )
    assert not reread.passed
    assert reread.details["differing"] == [{"index": 3, "side": "reference"}]

    # a rate whose level is absent is named by record, side, field and ORF
    air1 = by_condition["air1"]["experiment"]["phenotype"]
    del air1["labeled_level"]["YAL008W"]
    rated = m._l2_rated_orfs_have_levels([by_condition["air1"]])
    assert not rated.passed
    assert rated.details["missing"] == [
        {"index": 0, "side": "sample", "field": "labeled_level", "orf": "YAL008W"}
    ]
    assert not m._l2_rated_orfs_have_levels([]).passed


def test_contrast_rules_name_what_a_broken_contrast_store_breaks(
    synthetic: None, tmp_path: Path
) -> None:
    root, records = _built(tmp_path, contrast=True)
    by_condition = _by_condition(records)

    # one contrast cell off the released bytes is found on the sample side
    ccr4 = by_condition["ccr4"]["experiment"]["phenotype"]
    ccr4["total_level_contrast"]["t_statistic"]["YAL001C"] += 1.0
    reread = m._l2_stored_cells_are_the_released_cells(
        records, root / "raw", contrast=True
    )
    assert not reread.passed
    assert reread.details["differing"] == [{"index": 3, "side": "sample"}]

    # the cross-table rule: 1.646 is every per-ORF fold of the synthetic release
    air1 = by_condition["air1"]["experiment"]["phenotype"]
    for field in m.S2_FOLD_FIELDS.values():
        air1["global_fold_summary"][field] = 1.646 + 0.03
    cross = m._l4_table_s2_folds_match_per_orf_medians([by_condition["air1"]])
    assert cross.passed
    assert cross.details["mean_abs_difference"] == pytest.approx(
        dict.fromkeys(m.S2_FOLD_FIELDS, 0.03)
    )
    air1["global_fold_summary"]["degradation_rate_fold"] = 1.646 + 0.06
    assert not m._l4_table_s2_folds_match_per_orf_medians([by_condition["air1"]]).passed
    # a drug record has no deletion and no deletion record means no evidence
    drug = by_condition["cycloheximide 10 min"]
    empty = m._l4_table_s2_folds_match_per_orf_medians([drug])
    assert (empty.passed, empty.details["n_deletion_records"]) == (False, 0)


# --------------------------------------------------------------------------- #
# the real mirrors
# --------------------------------------------------------------------------- #
def _data_root() -> str:
    from dotenv import load_dotenv

    load_dotenv()
    return os.environ.get("DATA_ROOT", "")


_RAW = osp.join(_data_root(), m.RAW_DIR_REL)
#: Released cells of the 50 stored comparisons on the pinned release, by store: the
#: medians and interval bounds of both arms, and the contrast columns with the Table
#: S2 rows. Their sum, 8,930,578, is every readable cell of a stored comparison.
_REAL_ARM_CELLS = 3_856_447
_REAL_CONTRAST_CELLS = 5_074_131
_LIBRARY = osp.join(_data_root(), "torchcell-library")


@pytest.mark.data
@pytest.mark.skipif(
    not osp.isfile(osp.join(_RAW, "manifest.json")),
    reason="Sun 2013 raw mirror not on disk",
)
def test_the_release_is_the_pinned_supplement() -> None:
    manifest = Manifest.model_validate_json(Path(_RAW, "manifest.json").read_text())
    for relpath, sha256 in m.RAW_PINS.items():
        assert m.manifest_sha256(manifest, relpath) == sha256
    summaries = m.read_table_s2(Path(_RAW) / m.S2_RELPATH)
    assert len(summaries) == 53
    assert (summaries[46].condition, summaries[46].total_level_fold) == ("xrn1", 3.17)
    assert summaries[3].degradation_rate_fold == 0.447
    tables = {
        quantity: m.read_table(Path(_RAW) / relpath, relpath)
        for relpath, quantity in m.TABLE_QUANTITY.items()
    }
    for orfs, blocks in tables.values():
        assert (len(orfs), len(blocks)) == (4305, 53)
        assert orfs == tables["total_level"][0]
    total, labeled, rate = (
        tables[q][1] for q in ("total_level", "labeled_level", "mrna_degradation_rate")
    )
    # YAL001C in air1 against wild type, the first data row of each table
    assert total[0].reference.center["YAL001C"] == 2.815
    assert total[0].sample.center["YAL001C"] == 4.267
    assert (total[0].sample.lower["YAL001C"], total[0].sample.upper["YAL001C"]) == (
        4.15,
        4.37,
    )
    assert total[0].contrast["fold_change"]["YAL001C"] == 1.646
    assert total[0].contrast["log_odds"]["YAL001C"] == -3.102
    assert {t[0].label for t in (total, labeled, rate)} == {
        "AIR1AIR1xxxxmmmmppppeeeeaaaaaaaaaaaaaaaassssttWILDKO6 vs "
        "WILDxxxxxxxxmmmmppppeeeeaaaaaaaaaaaaaaaassssttrrrrKO6"
    }
    assert labeled[0].sample.center["YAL001C"] == 1.384
    assert rate[0].sample.center["YAL001C"] == 0.057
    assert rate[0].reference.center["YAL001C"] == 0.062
    assert rate[52].sample.center["YAL001C"] == 0.0
    assert "YAL001C" not in rate[52].contrast["fold_change"]
    # every stored center is non-negative, and the unreadable intervals are the 253
    # date serials, all in the level tables
    unreadable = {
        q: sum(
            len(b.sample.unreadable_intervals) + len(b.reference.unreadable_intervals)
            for b in blocks
        )
        for q, (_, blocks) in tables.items()
    }
    assert unreadable == {
        "total_level": 239,
        "labeled_level": 14,
        "mrna_degradation_rate": 0,
    }
    stored = [c for c in m.DESIGN if c.held_out is None]
    assert len(stored) == m.EXPECTED_RECORDS == 50
    assert sum(len(rate[c.index].sample.center) for c in stored) == 213_121
    assert sum(len(total[c.index].sample.center) for c in stored) == 50 * 4305
    # held-out row 48 (xrn1 vs xrn1pm) repeats the stored xrn1 sample (row 46) and
    # the held-out xrn1pm sample (row 45); its contrast columns are its own
    assert [m.DESIGN[i].condition for i in (45, 46, 48)] == ["xrn1pm", "xrn1", "xrn1"]
    for _, blocks in tables.values():
        assert blocks[48].sample == blocks[46].sample
        assert blocks[48].reference == blocks[45].sample
        assert blocks[48].contrast != blocks[46].contrast


@pytest.mark.data
@pytest.mark.skipif(
    not osp.isdir(osp.join(_LIBRARY, m.CITATION_KEY)),
    reason="Sun 2013 library mirror not on disk",
)
def test_every_quote_reads_from_the_library_mirror() -> None:
    results = m.audit_quotes(_LIBRARY)
    assert len(results) == 61
    assert [r.details for r in results if not r.passed] == []


@pytest.mark.data
@pytest.mark.skipif(
    not osp.isfile(osp.join(_RAW, "manifest.json")),
    reason="Sun 2013 raw mirror not on disk",
)
def test_the_release_satisfies_its_own_verification_rules() -> None:
    """The three release rules of ``verify_build`` hold on the pinned bytes.

    The phenotypes are built from the mirror exactly as ``process`` builds them and
    dumped as a store holds them; only the fields the three rules read are kept.
    """
    summaries, tables, n_orfs = m.read_release(_RAW + "/si")
    assert n_orfs == 4305
    records: list[dict[str, Any]] = []
    contrasts: list[dict[str, Any]] = []
    for comparison in m.DESIGN:
        if comparison.held_out is not None:
            continue
        blocks = {q: tables[q][comparison.index] for q in tables}
        identity = {
            "genotype": m.genotype_of(comparison).model_dump(),
            "environment": m.environment_of(comparison, reference=False).model_dump(),
        }
        sides = [
            m.phenotype_of(comparison, blocks, reference=reference).model_dump()
            for reference in (False, True)
        ]
        records.append(
            {
                "experiment": {**identity, "phenotype": sides[0]},
                "reference": {"phenotype_reference": sides[1]},
            }
        )
        contrast = m.contrast_phenotype_of(
            blocks, summaries[comparison.index], reference=False
        )
        contrasts.append(
            {"experiment": {**identity, "phenotype": contrast.model_dump()}}
        )
    assert m._l1_released_design_accounted(contrasts).passed
    # every released cell of a stored comparison is in exactly one of the two stores
    n_arm = sum(
        m._n_cells(s.MRNATurnoverPhenotype.model_validate(side))
        for record in records
        for side in (
            record["experiment"]["phenotype"],
            record["reference"]["phenotype_reference"],
        )
    )
    n_contrast = sum(
        m._n_cells(
            s.MRNATurnoverContrastPhenotype.model_validate(c["experiment"]["phenotype"])
        )
        for c in contrasts
    )
    assert (n_arm, n_contrast) == (_REAL_ARM_CELLS, _REAL_CONTRAST_CELLS)
    accounted = m._l1_released_design_accounted(records)
    assert accounted.passed
    assert (accounted.details["stored"], accounted.details["held_out"]) == (
        50,
        [45, 47, 48],
    )
    rated = m._l2_rated_orfs_have_levels(records)
    assert (rated.passed, rated.details["n_rates"]) == (True, 427985)
    cross = m._l4_table_s2_folds_match_per_orf_medians(contrasts)
    assert cross.passed
    assert cross.details["n_deletion_records"] == 46
    assert cross.details["mean_abs_difference"] == pytest.approx(
        {
            "total_level": 0.0176,
            "labeled_level": 0.0085,
            "mrna_degradation_rate": 0.0127,
        },
        abs=5e-5,
    )
