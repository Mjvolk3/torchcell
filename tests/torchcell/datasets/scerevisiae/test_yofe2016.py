# tests/torchcell/datasets/scerevisiae/test_yofe2016.py
# [[tests.torchcell.datasets.scerevisiae.test_yofe2016]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/datasets/scerevisiae/test_yofe2016.py
"""Yofe 2016 N' SWAT-GFP abundance, built end to end on a synthetic Table S4.

The synthetic sheet holds four strains that exercise every branch: a SWAT-GFP strain
with both intensity columns, a SWAT-SP-GFP strain with both, a SWAT-GFP strain whose
native column is ``N/D``, and a strain whose two columns are both ``N/D``. The real
release (3,197 records from 1,759 strains) is asserted in the ``data``-marked test that
reads the mirror.
"""

from __future__ import annotations

import os
import os.path as osp
from pathlib import Path
from typing import Any

import openpyxl
import pytest

import torchcell.datasets.scerevisiae.yofe2016 as m

# --------------------------------------------------------------------------- #
# Synthetic release
# --------------------------------------------------------------------------- #
HEADER = [
    "ORF",
    "Gene",
    "SWAT GFP localization",
    "mCherry localization",
    "Seamless GFP localization",
    "C' GFP localization",
    "SWAT GFP intensity median (a.u.)",
    "Seamless GFP intensity median (a.u.)",
    "Library tybe",
]
#: (orf, gene, swat_loc, mch_loc, seam_loc, c_loc, generic, native, library)
ROWS: list[tuple[Any, ...]] = [
    (
        "YAL002W",
        "VPS8",
        "punctate",
        "punctate",
        "punctate",
        "punctate",
        73.1699485,
        10.311178,
        "SWAT-GFP",
    ),
    (
        "YAL007C",
        "ERP2",
        "ER,punctate",
        "ER",
        "punctate",
        "ER",
        118.34397,
        43.03727,
        "SWAT-SP-GFP",
    ),
    (
        "YAL005C",
        "SSA1",
        "cytosol",
        "cytosol",
        "cytosol",
        "cytosol",
        202.998645,
        "N/D",
        "SWAT-GFP",
    ),
    ("YBR001C", "FOO1", "ER", "ER", "ER", "ER", "N/D", "N/D", "SWAT-GFP"),
]


def write_raw(raw_dir: Path, rows: list[tuple[Any, ...]] = ROWS) -> Path:
    """Write a synthetic Table S4 workbook into ``raw_dir`` and return its path."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    workbook = openpyxl.Workbook()
    sheet = workbook.active
    sheet.title = m.SHEET_NAME
    sheet.append(["Table S4: title line"] + [None] * 8)
    sheet.append(HEADER)
    for row in rows:
        sheet.append(list(row))
    path = raw_dir / m.SI4_FILENAME
    workbook.save(path)
    return path


@pytest.fixture
def store(tmp_path: Path) -> m.GfpAbundanceYofe2016Dataset:
    root = tmp_path / "gfp_abundance_yofe2016"
    write_raw(root / "raw")
    return m.GfpAbundanceYofe2016Dataset(root=str(root))


def _by_orf(root: str) -> dict[str, dict[str, Any]]:
    """Map each ``(orf, measurement_type)`` to its stored record."""
    out: dict[str, dict[str, Any]] = {}
    for record in m.read_store(root):
        phenotype = record["experiment"]["phenotype"]
        orf = next(iter(phenotype["protein_abundance"]))
        out[f"{orf}:{phenotype['measurement_type']}"] = record
    return out


# --------------------------------------------------------------------------- #
# Release parsing
# --------------------------------------------------------------------------- #
def test_as_value_treats_not_determined_and_blank_as_absent() -> None:
    assert m._as_value("N/D") is None
    assert m._as_value("") is None
    assert m._as_value(None) is None
    assert m._as_value(73.1699485) == pytest.approx(73.1699485)
    assert m._as_value("12.5") == pytest.approx(12.5)


def test_read_table_s4_parses_every_strain(tmp_path: Path) -> None:
    rows = m.read_table_s4(write_raw(tmp_path / "raw"))
    assert [r.orf for r in rows] == ["YAL002W", "YAL007C", "YAL005C", "YBR001C"]
    swat_sp = next(r for r in rows if r.orf == "YAL007C")
    assert swat_sp.library_type == "SWAT-SP-GFP"
    assert swat_sp.generic_intensity == pytest.approx(118.34397)
    ssa1 = next(r for r in rows if r.orf == "YAL005C")
    assert ssa1.native_intensity is None


def test_read_table_s4_refuses_a_repeated_orf(tmp_path: Path) -> None:
    rows = ROWS + [ROWS[0]]
    with pytest.raises(ValueError, match="repeats ORF"):
        m.read_table_s4(write_raw(tmp_path / "raw", rows))


def test_read_table_s4_refuses_a_blank_gene(tmp_path: Path) -> None:
    # The release names every gene; a blank is not filled in with the ORF.
    row = ("YCR001W", None, "ER", "ER", "ER", "ER", 5.0, 6.0, "SWAT-GFP")
    with pytest.raises(ValueError, match="blank gene"):
        m.read_table_s4(write_raw(tmp_path / "raw", [row]))


def test_read_table_s4_refuses_a_row_with_content_and_no_orf(tmp_path: Path) -> None:
    # A row carrying values is never skipped silently for a missing identifier.
    row = (None, "ABC1", "ER", "ER", "ER", "ER", 5.0, 6.0, "SWAT-GFP")
    with pytest.raises(ValueError, match="blank ORF"):
        m.read_table_s4(write_raw(tmp_path / "raw", [ROWS[0], row]))


def test_read_table_s4_skips_only_a_fully_empty_row(tmp_path: Path) -> None:
    empty: tuple[Any, ...] = (None,) * 9
    rows = m.read_table_s4(write_raw(tmp_path / "raw", [ROWS[0], empty, ROWS[1]]))
    assert [r.orf for r in rows] == ["YAL002W", "YAL007C"]


def test_read_table_s4_refuses_a_non_numeric_intensity(tmp_path: Path) -> None:
    row = ("YCR001W", "ABC1", "ER", "ER", "ER", "ER", "oops", 6.0, "SWAT-GFP")
    with pytest.raises(ValueError):
        m.read_table_s4(write_raw(tmp_path / "raw", [row]))


def test_read_table_s4_refuses_an_empty_sheet(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="zero strains"):
        m.read_table_s4(write_raw(tmp_path / "raw", []))


# --------------------------------------------------------------------------- #
# The store
# --------------------------------------------------------------------------- #
def test_store_holds_one_record_per_released_numeric_cell(
    store: m.GfpAbundanceYofe2016Dataset,
) -> None:
    # 3 generic (YAL002W, YAL007C, YAL005C) + 2 native (YAL002W, YAL007C) = 5.
    assert len(store) == 5


def test_ledger_counts_every_cell_and_held_out(
    store: m.GfpAbundanceYofe2016Dataset,
) -> None:
    import json

    ledger = json.loads(
        (Path(store.root) / "preprocess" / "yofe2016_ledger.json").read_text()
    )
    assert ledger["n_release_strains"] == 4
    assert ledger["n_release_cells"] == 8
    assert ledger["n_generic_measured"] == 3
    assert ledger["n_native_measured"] == 2
    assert ledger["n_stored_records"] == 5
    assert ledger["n_held_out_not_determined"] == 3
    assert ledger["library_counts"] == {"SWAT-GFP": 3, "SWAT-SP-GFP": 1}
    assert ledger["n_reference_proteins"] == 2


def test_named_records_store_the_released_values(
    store: m.GfpAbundanceYofe2016Dataset,
) -> None:
    records = _by_orf(store.root)
    generic = records["YAL002W:" + m.GENERIC_MEASUREMENT_TYPE]
    native = records["YAL002W:" + m.NATIVE_MEASUREMENT_TYPE]
    assert generic["experiment"]["phenotype"]["protein_abundance"]["YAL002W"] == (
        pytest.approx(73.1699485)
    )
    assert native["experiment"]["phenotype"]["protein_abundance"]["YAL002W"] == (
        pytest.approx(10.311178)
    )
    assert "YAL005C:" + m.NATIVE_MEASUREMENT_TYPE not in records
    assert "YBR001C:" + m.GENERIC_MEASUREMENT_TYPE not in records


def test_generic_perturbation_carries_the_swat_module(
    store: m.GfpAbundanceYofe2016Dataset,
) -> None:
    pert = _by_orf(store.root)["YAL002W:" + m.GENERIC_MEASUREMENT_TYPE]["experiment"][
        "genotype"
    ]["perturbations"][0]
    assert pert["perturbation_type"] == "marked_allele"
    assert pert["tag"] == "GFP"
    assert pert["terminus"] == "N"
    assert pert["allele_effect"] == "not_stated"
    assert pert["collection"] == "SWAT-GFP"
    assert pert["cassette"] is not None and "SpNOP1" in pert["cassette"]
    assert "start codon" in pert["insertion_site"]


def test_native_perturbation_is_seamless_without_a_cassette(
    store: m.GfpAbundanceYofe2016Dataset,
) -> None:
    pert = _by_orf(store.root)["YAL002W:" + m.NATIVE_MEASUREMENT_TYPE]["experiment"][
        "genotype"
    ]["perturbations"][0]
    assert pert["cassette"] is None
    assert pert["terminus"] == "N"


def test_sp_library_perturbation_names_the_signal_peptide(
    store: m.GfpAbundanceYofe2016Dataset,
) -> None:
    pert = _by_orf(store.root)["YAL007C:" + m.GENERIC_MEASUREMENT_TYPE]["experiment"][
        "genotype"
    ]["perturbations"][0]
    assert pert["collection"] == "SWAT-SP-GFP"
    assert "Kar2 signal peptide" in pert["cassette"]
    assert "signal-peptide cleavage site" in pert["insertion_site"]


def test_phenotype_se_is_a_single_measurement_gap(
    store: m.GfpAbundanceYofe2016Dataset,
) -> None:
    phenotype = _by_orf(store.root)["YAL002W:" + m.GENERIC_MEASUREMENT_TYPE][
        "experiment"
    ]["phenotype"]
    assert phenotype["protein_abundance_se"] is None
    assert phenotype["n_replicates"]["YAL002W"] == 1
    gaps = phenotype["provenance_gaps"]
    assert any(
        g["field"] == "protein_abundance_se"
        and g["reason"] == "not_applicable_single_measurement"
        for g in gaps
    )


def test_medium_is_a_typed_gap_not_a_guessed_recipe(
    store: m.GfpAbundanceYofe2016Dataset,
) -> None:
    environment = _by_orf(store.root)["YAL002W:" + m.GENERIC_MEASUREMENT_TYPE][
        "experiment"
    ]["environment"]
    media = environment["media"]
    assert media["name"] is None and media["state"] is None
    assert media["is_synthetic"] is None
    gapped = {g["field"] for g in media["provenance_gaps"]}
    assert gapped == {"name", "state", "is_synthetic"}
    assert environment["temperature"] is None
    assert any(g["field"] == "temperature" for g in environment["provenance_gaps"])


def test_reference_is_the_native_regulation_profile(
    store: m.GfpAbundanceYofe2016Dataset,
) -> None:
    record = _by_orf(store.root)["YAL002W:" + m.GENERIC_MEASUREMENT_TYPE]
    reference = record["reference"]
    assert reference["genome_reference"]["strain"] == "BY4741"
    profile = reference["phenotype_reference"]["protein_abundance"]
    # The native (seamless) values of the two strains that have one.
    assert profile == {
        "YAL002W": pytest.approx(10.311178),
        "YAL007C": pytest.approx(43.03727),
    }
    assert reference["phenotype_reference"]["measurement_type"] == (
        m.NATIVE_MEASUREMENT_TYPE
    )


def test_dataset_declares_the_organism() -> None:
    from torchcell.data import Organism

    assert m.GfpAbundanceYofe2016Dataset.organism == Organism.scerevisiae


def test_publication_identifiers() -> None:
    assert m.PUBLICATION.pubmed_id == "26928762"
    assert m.PUBLICATION.doi == "10.1038/nmeth.3795"


def test_deposit_then_download_links_from_the_mirror(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``deposit_raw_mirror`` writes a pinned manifest and ``download`` links from it."""
    import hashlib

    # A synthetic Table S4, pinned to its own digest for this test.
    source = write_raw(tmp_path / "retrieved")
    pin = hashlib.sha256(source.read_bytes()).hexdigest()
    monkeypatch.setattr(m, "SI4_SHA256", pin)
    data_root = tmp_path / "data_root"
    monkeypatch.setenv("DATA_ROOT", str(data_root))

    mirror = m.deposit_raw_mirror(source, data_root=str(data_root))
    assert (mirror / m.SI4_REL).is_file()
    manifest = m.load_manifest(str(data_root))
    assert m.manifest_sha256(manifest, m.SI4_REL) == pin
    with pytest.raises(KeyError):
        m.manifest_sha256(manifest, "si/absent.xlsx")

    # download() reads the manifest pin and links the mirror file into raw/.
    root = tmp_path / "gfp_abundance_yofe2016_dl"
    store = m.GfpAbundanceYofe2016Dataset(root=str(root))
    assert len(store) == 5
    assert osp.islink(osp.join(store.raw_dir, m.SI4_FILENAME))


# --------------------------------------------------------------------------- #
# Real mirror (sourced quotes + the real release counts)
# --------------------------------------------------------------------------- #
def _library_mirror_paper() -> Path:
    data_root = Path(os.environ["DATA_ROOT"])
    return data_root / "torchcell-library" / m.CITATION_KEY / m.PAPER_MD


@pytest.mark.data
def test_sourced_quotes_are_verbatim_in_the_mirror() -> None:
    import hashlib

    paper = _library_mirror_paper()
    text = paper.read_text()
    assert hashlib.sha256(paper.read_bytes()).hexdigest() == m.PAPER_MD_SHA256
    for sourced in m.SOURCED_VALUES.values():
        assert sourced.quote in text


@pytest.mark.data
def test_raw_table_s4_builds_the_whole_release(tmp_path: Path) -> None:
    root = tmp_path / "gfp_abundance_yofe2016_real"
    store = m.GfpAbundanceYofe2016Dataset(root=str(root))
    assert len(store) == 3197
    records = _by_orf(store.root)
    assert records["YAL002W:" + m.GENERIC_MEASUREMENT_TYPE]["experiment"]["phenotype"][
        "protein_abundance"
    ]["YAL002W"] == pytest.approx(73.1699485)
    assert records["YAL005C:" + m.NATIVE_MEASUREMENT_TYPE]["experiment"]["phenotype"][
        "protein_abundance"
    ]["YAL005C"] == pytest.approx(257.07407)
    # Independent of the loader's parser: read Table S4 straight from the workbook and
    # check that the store is exactly its numeric intensity cells, name and value.
    sheet = openpyxl.load_workbook(
        osp.join(store.raw_dir, m.SI4_FILENAME), read_only=True, data_only=True
    )[m.SHEET_NAME]
    body = list(sheet.iter_rows(values_only=True))[2:]
    assert len(body) == 1759
    columns = {6: m.GENERIC_MEASUREMENT_TYPE, 7: m.NATIVE_MEASUREMENT_TYPE}
    released = {
        (row[0], row[1], row[8], columns[col]): float(row[col])
        for row in body
        for col in columns
        if isinstance(row[col], (int, float))
    }
    not_determined = sum(1 for row in body for col in columns if row[col] == "N/D")
    assert len(released) == 3197
    assert not_determined == 321
    assert len(released) + not_determined == 2 * len(body)
    stored = {cell[:4]: cell[4] for cell in m.stored_cells(m.read_store(store.root))}
    assert stored == released
    ledger = (Path(store.preprocess_dir) / "yofe2016_ledger.json").read_text()
    assert m.YofeLedger.model_validate_json(ledger) == m.YofeLedger(
        n_release_strains=1759,
        n_release_cells=3518,
        n_generic_measured=1629,
        n_generic_not_determined=130,
        n_native_measured=1568,
        n_native_not_determined=191,
        n_stored_records=3197,
        n_held_out_not_determined=321,
        library_counts={"SWAT-GFP": 1441, "SWAT-SP-GFP": 318},
        n_reference_proteins=1568,
    )


# --------------------------------------------------------------------------- #
# The gate (verify_build)
# --------------------------------------------------------------------------- #
SGD = {"YAL002W", "YAL007C", "YAL005C"}


def _verify(
    store: m.GfpAbundanceYofe2016Dataset,
    monkeypatch: pytest.MonkeyPatch,
    sgd: set[str] = SGD,
    expected_count: int = 5,
) -> dict[str, Any]:
    """Run the gate on the synthetic store; results keyed by rule name."""
    import torchcell.verification.runners as runners

    monkeypatch.setattr(runners, "_sgd_gene_set", lambda data_root: sgd)
    report = m.verify_build(
        store.root, data_root="unused", expected_count=expected_count
    )
    return {result.name: result for result in report.results}


def test_expected_records_is_the_released_numeric_cell_count() -> None:
    assert m.EXPECTED_RECORDS == 3197


def test_release_cells_are_the_numeric_cells_in_store_order(
    store: m.GfpAbundanceYofe2016Dataset,
) -> None:
    rows = m.read_table_s4(osp.join(store.root, "raw", m.SI4_FILENAME))
    cells = m.release_cells(rows)
    assert [(c[0], c[3]) for c in cells] == [
        ("YAL002W", m.GENERIC_MEASUREMENT_TYPE),
        ("YAL002W", m.NATIVE_MEASUREMENT_TYPE),
        ("YAL007C", m.GENERIC_MEASUREMENT_TYPE),
        ("YAL007C", m.NATIVE_MEASUREMENT_TYPE),
        ("YAL005C", m.GENERIC_MEASUREMENT_TYPE),
    ]
    assert cells == m.stored_cells(m.read_store(store.root))
    assert cells[4][:4] == ("YAL005C", "SSA1", "SWAT-GFP", m.GENERIC_MEASUREMENT_TYPE)
    assert cells[4][4] == pytest.approx(202.998645)


def test_verify_build_passes_every_rule_on_a_faithful_store(
    store: m.GfpAbundanceYofe2016Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    results = _verify(store, monkeypatch)
    assert list(results) == [
        "structural",
        "count",
        "release_cells_accounted",
        "value_fidelity",
        "values_match_table_s4",
        "one_tagged_orf_one_measurement",
        "reference_is_released_native_profile",
        "gene_containment_sgd",
    ]
    assert all(result.passed for result in results.values())
    assert results["values_match_table_s4"].details == {
        "n_stored": 5,
        "n_released": 5,
        "n_missing": 0,
        "n_unexpected": 0,
    }
    assert results["reference_is_released_native_profile"].details == {
        "n_reference_proteins": 2,
        "n_bad": 0,
    }
    assert results["gene_containment_sgd"].details == {"n_orfs": 3, "outside": []}


def test_verify_build_count_rule_fails_on_another_count(
    store: m.GfpAbundanceYofe2016Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    results = _verify(store, monkeypatch, expected_count=6)
    assert results["count"].passed is False
    assert results["count"].details == {"observed": 5, "expected": 6}


def test_sgd_containment_is_a_finding_that_never_gates(
    store: m.GfpAbundanceYofe2016Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    from torchcell.verification.report import FindingClass, finding_class_of

    results = _verify(store, monkeypatch, sgd={"YAL002W"})
    finding = results["gene_containment_sgd"]
    assert finding.passed is False
    assert finding.details == {"n_orfs": 3, "outside": ["YAL005C", "YAL007C"]}
    assert finding_class_of(finding.name) is FindingClass.report


def _tampered(store: m.GfpAbundanceYofe2016Dataset) -> list[dict[str, Any]]:
    return m.read_store(store.root)


def test_value_rule_counts_a_changed_value_and_a_missing_record(
    store: m.GfpAbundanceYofe2016Dataset,
) -> None:
    rows = m.read_table_s4(osp.join(store.root, "raw", m.SI4_FILENAME))
    records = _tampered(store)
    records[0]["experiment"]["phenotype"]["protein_abundance"]["YAL002W"] += 1.0
    result = m.check_values_match_release(records[:-1], rows)
    assert result.passed is False
    # The changed value is one released cell missing and one stored cell unexpected; the
    # dropped record is one more released cell missing.
    assert result.details == {
        "n_stored": 4,
        "n_released": 5,
        "n_missing": 2,
        "n_unexpected": 1,
    }


def test_value_rule_counts_one_missing_record_once_wherever_it_sorts(
    store: m.GfpAbundanceYofe2016Dataset,
) -> None:
    # A pairwise comparison of sorted lists would misalign every cell after the gap;
    # the multiset comparison counts the one missing cell once.
    rows = m.read_table_s4(osp.join(store.root, "raw", m.SI4_FILENAME))
    first = min(m.release_cells(rows))
    records = [r for r in _tampered(store) if m.stored_cells([r])[0] != first]
    result = m.check_values_match_release(records, rows)
    assert result.passed is False
    assert result.details == {
        "n_stored": 4,
        "n_released": 5,
        "n_missing": 1,
        "n_unexpected": 0,
    }


def test_ledger_rule_fails_when_a_record_is_missing(
    store: m.GfpAbundanceYofe2016Dataset,
) -> None:
    ledger = m.YofeLedger.model_validate_json(
        (Path(store.root) / "preprocess" / "yofe2016_ledger.json").read_text()
    )
    records = _tampered(store)
    assert m.check_ledger(records, ledger).passed is True
    assert m.check_ledger(records[:-1], ledger).passed is False


def test_shape_rule_counts_a_native_record_that_keeps_a_cassette(
    store: m.GfpAbundanceYofe2016Dataset,
) -> None:
    records = _tampered(store)
    native = next(
        r
        for r in records
        if r["experiment"]["phenotype"]["measurement_type"] == m.NATIVE_MEASUREMENT_TYPE
    )
    native["experiment"]["genotype"]["perturbations"][0]["cassette"] = "URA3"
    result = m.check_record_shape(records)
    assert result.passed is False
    assert result.details == {"n_records": 5, "n_bad": 1}


def test_reference_rule_counts_a_record_with_another_profile(
    store: m.GfpAbundanceYofe2016Dataset,
) -> None:
    rows = m.read_table_s4(osp.join(store.root, "raw", m.SI4_FILENAME))
    records = _tampered(store)
    records[2]["reference"]["phenotype_reference"]["protein_abundance"] = {
        "YAL002W": 1.0
    }
    result = m.check_reference(records, rows)
    assert result.passed is False
    assert result.details == {"n_reference_proteins": 2, "n_bad": 1}
