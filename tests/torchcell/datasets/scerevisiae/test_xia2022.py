# tests/torchcell/datasets/scerevisiae/test_xia2022.py
# [[tests.torchcell.datasets.scerevisiae.test_xia2022]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/datasets/scerevisiae/test_xia2022.py
"""Xia 2022 absolute proteome loader (``torchcell.datasets.scerevisiae.xia2022``).

The synthetic tests write a workbook laid out as Supplementary Data 1 is (two header
rows, the specific growth rate over the first column of each sample triple, empty cells,
one ``Gene Name`` cell holding a date) and drive the reader, its refusals, the medium,
the phenotype builders, ``download()`` against a synthetic mirror and a full
``process()`` into ``tmp_path``.

The ``@pytest.mark.data`` tests read the real mirrors and pin what the module states:
2,821 protein rows, 27 sample columns, 58,551 values and 17,616 empty cells, named
values of named proteins, the date cell on row 1905, and every quote verbatim in its
pinned artifact.
"""

from __future__ import annotations

import datetime
import json
import os
import zipfile
from pathlib import Path
from typing import Any

import openpyxl
import pandas as pd
import pytest

import torchcell.datasets.scerevisiae.xia2022 as xia
from torchcell.data import ManifestPinMismatchError, file_sha256
from torchcell.datamodels.schema import MediaComponentRole
from torchcell.literature.manifest import Manifest
from torchcell.verification.sourced import ProvenanceGapReason

#: Synthetic rows: (index, accession, Gene Name cell, category, {sample: value}).
#: P00001 is complete, P00002 misses S2 and S3, P00003 is in S2 only, and P00004's
#: gene cell is a date, as one released row's is.
_ALL = {s: 100.0 + i for i, s in enumerate(xia.SAMPLES)}
ROWS: list[tuple[int, str, Any, str | None, dict[str, float]]] = [
    (1, "P00001", "FAS2", "lipid metabolism", dict(_ALL)),
    (
        2,
        "P00002",
        "ACC1",
        "Other",
        {s: 2.0 * v for s, v in _ALL.items() if s not in ("S2", "S3")},
    ),
    (3, "P00003", "SUS1", "Transcription", {"S2": 7.5}),
    (4, "P00004", datetime.datetime(2020, 10, 1), None, {"S1": 1.0, "S3": 4.0}),
]


def _labels() -> list[Any]:
    labels: list[Any] = [None, None, None]
    for rate in xia.GROWTH_RATES_PER_HOUR:
        labels.extend([f"μ = {rate:.3f}h-1", None, None])
    return [*labels, None]


def write_workbook(
    path: Path,
    *,
    rows: list[tuple[int, str, Any, str | None, dict[str, float]]] | None = None,
    header: list[Any] | None = None,
    labels: list[Any] | None = None,
    sheet: str = xia.SHEET,
    cells: dict[str, Any] | None = None,
) -> Path:
    """A workbook in Supplementary Data 1's layout; ``cells`` overwrites by address."""
    book = openpyxl.Workbook()
    ws = book.active
    ws.title = sheet
    ws.append(
        header
        or [None, xia.COL_ACCESSION, xia.COL_GENE, *xia.SAMPLES, xia.COL_CATEGORY]
    )
    ws.append(labels or _labels())
    for index, accession, gene, category, values in rows or ROWS:
        ws.append(
            [index, accession, gene, *(values.get(s) for s in xia.SAMPLES), category]
        )
    for address, value in (cells or {}).items():
        ws[address] = value
    book.save(path)
    return path


@pytest.fixture
def workbook(tmp_path: Path) -> Path:
    """The synthetic workbook, written once per test."""
    return write_workbook(tmp_path / xia.DATA_FILENAME)


# --------------------------------------------------------------------------- #
# Declared constants and sourcing
# --------------------------------------------------------------------------- #
def test_declared_shape_is_9_growth_rates_by_3_samples() -> None:
    assert xia.CITATION_KEY == "xiaProteomeAllocationsChange2022"
    assert len(xia.GROWTH_RATES_PER_HOUR) == 9
    assert xia.SAMPLES[0] == "S1" and xia.SAMPLES[-1] == "S27"
    assert xia.EXPECTED_RECORDS == 27 == len(xia.SAMPLES)
    assert xia.EXPECTED_RECORDS == (
        len(xia.GROWTH_RATES_PER_HOUR) * xia.N_REPLICATES_PER_CONDITION
    )
    assert xia.EXPECTED_VALUES + xia.EXPECTED_EMPTY_CELLS == (
        xia.EXPECTED_PROTEIN_ROWS * xia.N_SAMPLES
    )
    assert xia.ProteomeXia2022Dataset.organism.value == "scerevisiae"


def test_sourced_values_name_their_pinned_artifacts() -> None:
    sv = xia.SOURCED_VALUES
    assert sv["strain"].value == "CEN.PK113-7D"
    assert sv["strain"].provenance.sha256 == xia.PAPER_MD_SHA256
    assert sv["unit"].value == "molecules per cell"
    assert sv["unit"].provenance.sha256 == xia.DESCRIPTION_SHA256
    assert sv["temperature_c"].value == 30.0
    assert sv["ph"].value == 4.5
    assert sv["feed_glucose_g_per_l"].value == 7.5
    assert sv["growth_rates_per_hour"].value == [
        0.027,
        0.044,
        0.102,
        0.152,
        0.214,
        0.254,
        0.284,
        0.334,
        0.379,
    ]
    assert sv["technical_replicates_per_sample"].value == 1
    assert sv["replicate_kind"].value == "biological"
    assert {v.provenance.citation_key for v in sv.values()} == {xia.CITATION_KEY}
    quotes = {*xia.PAPER_QUOTES.values(), *xia.DESCRIPTION_QUOTES.values()}
    assert {v.quote for v in sv.values()} <= quotes
    assert xia.RECORD_SE_GAP.reason is (
        ProvenanceGapReason.not_applicable_single_measurement
    )
    assert xia.REFERENCE_SE_GAP.reason is ProvenanceGapReason.not_reported_by_primary


# --------------------------------------------------------------------------- #
# The reader
# --------------------------------------------------------------------------- #
def test_read_proteome_keeps_every_row_and_keys_only_quantified_samples(
    workbook: Path,
) -> None:
    table = xia.read_proteome(workbook)
    assert [s.sample for s in table.samples] == list(xia.SAMPLES)
    assert table.samples[0].growth_rate_label == "μ = 0.027h-1"
    assert [s.growth_rate_per_hour for s in table.samples[:4]] == [
        0.027,
        0.027,
        0.027,
        0.044,
    ]
    assert [s.position for s in table.samples[:4]] == [1, 2, 3, 1]
    assert table.samples_by_growth_rate()[0.379] == ("S25", "S26", "S27")
    assert list(table.samples_by_growth_rate()) == list(xia.GROWTH_RATES_PER_HOUR)

    assert [r.accession for r in table.rows] == ["P00001", "P00002", "P00003", "P00004"]
    assert [r.row_number for r in table.rows] == [1, 2, 3, 4]
    assert table.rows[0].abundance == _ALL
    assert "S2" not in table.rows[1].abundance
    assert table.rows[1].abundance["S1"] == 200.0
    assert table.rows[2].abundance == {"S2": 7.5}
    assert table.rows[2].category == "Transcription"
    # 0 + 2 + 26 + 25 empty sample cells
    assert table.empty_cells == 53
    assert sum(len(r.abundance) for r in table.rows) == 4 * 27 - 53


def test_a_date_gene_cell_is_kept_as_its_iso_date_and_flagged(workbook: Path) -> None:
    rows = xia.read_proteome(workbook).rows
    assert rows[3].released_gene == "2020-10-01"
    assert rows[3].gene_cell_is_date is True
    assert rows[3].category is None
    assert rows[0].released_gene == "FAS2"
    assert rows[0].gene_cell_is_date is False


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"sheet": "Sheet1"}, "sheets"),
        ({"header": [None, "Protein", "Gene", *xia.SAMPLES, "Categories"]}, "header"),
        ({"cells": {"D2": "0.027"}}, "no specific growth rate over S1"),
        ({"cells": {"E2": "μ = 0.030h-1"}}, "unexpected label over S2"),
        ({"cells": {"D2": "μ = 0.028h-1"}}, "the module states"),
        ({"cells": {"D3": "n.d."}}, "row 1, S1: non-numeric cell"),
        ({"cells": {"D3": True}}, "row 1, S1: non-numeric cell"),
        ({"cells": {"B4": "P00001"}}, "repeats an accession"),
        ({"cells": {"C3": 5}}, "row 1: Gene Name cell"),
        ({"cells": {"A3": "one"}}, "row without an index or an accession"),
    ],
)
def test_reader_refuses_a_workbook_off_the_declared_layout(
    tmp_path: Path, kwargs: dict[str, Any], message: str
) -> None:
    path = write_workbook(tmp_path / "off.xlsx", **kwargs)
    with pytest.raises(xia.ReleaseShapeError, match=message):
        xia.read_proteome(path)


def test_a_non_finite_cell_is_refused() -> None:
    # a workbook cannot hold an infinity as a number, so the row is given directly
    cells = [1, "P00001", "FAS2", float("inf"), *[None] * 26, "Other"]
    with pytest.raises(xia.ReleaseShapeError, match="row 1, S1: non-finite cell"):
        xia._protein_row(cells)


def test_description_text_joins_the_runs_of_each_paragraph(tmp_path: Path) -> None:
    path = tmp_path / "description.docx"
    xml = (
        '<w:document><w:body><w:p w:rsidR="1"><w:r><w:t>Protein abundance </w:t></w:r>'
        '<w:r><w:t xml:space="preserve">values &amp; units</w:t></w:r></w:p>'
        "<w:p><w:r><w:t>second</w:t></w:r></w:p></w:body></w:document>"
    )
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("word/document.xml", xml)
    assert xia.description_text(path) == "Protein abundance values & units\nsecond"


# --------------------------------------------------------------------------- #
# Medium, environment, reference genome, publication
# --------------------------------------------------------------------------- #
def test_feed_medium_states_every_component_at_its_final_concentration() -> None:
    media = xia.chemostat_feed_medium()
    assert media.is_synthetic is True and media.state == "liquid"
    grams = {
        c.compound.name: c.concentration.value
        for c in media.components
        if c.concentration is not None
    }
    assert len(media.components) == 21 == len(grams)
    assert grams["D-glucose"] == 7.5
    assert grams["ammonium sulfate"] == 5.0
    assert grams["potassium dihydrogen phosphate"] == 3.0
    assert grams["magnesium sulfate"] == 0.5
    # 1 ml of stock per liter: 3 g/l -> 0.003 g/l, 19 g/l -> 0.019 g/l, 50 mg/l -> 5e-5
    assert grams["iron(II) sulfate heptahydrate"] == 0.003
    assert grams["zinc sulfate heptahydrate"] == 0.0045
    assert grams["disodium EDTA dihydrate"] == 0.019
    assert grams["biotin"] == 0.00005
    assert grams["myo-inositol"] == 0.025
    roles = [c.role for c in media.components]
    assert roles.count(MediaComponentRole.carbon_source) == 1
    assert roles.count(MediaComponentRole.trace_element) == 9
    assert roles.count(MediaComponentRole.vitamin) == 7
    assert all(c.provenance for c in media.components)
    assert {sv.provenance.sha256 for c in media.components for sv in c.provenance} == {
        xia.PAPER_MD_SHA256
    }
    # the one label with no structure row carries a typed gap, not a silent None
    unkeyed = [c.compound for c in media.components if c.compound.inchikey is None]
    assert [c.name for c in unkeyed] == ["disodium EDTA dihydrate"]
    assert [g.field for g in unkeyed[0].provenance_gaps] == ["inchikey"]


def test_environments_differ_only_in_dilution_rate() -> None:
    media = xia.chemostat_feed_medium()
    slow = xia.build_environment(0.027, media)
    fast = xia.build_environment(0.379, media)
    assert slow.dilution_rate_per_hour == 0.027
    assert fast.dilution_rate_per_hour == 0.379
    assert slow.temperature is not None and slow.temperature.value == 30.0
    assert slow.aerobicity == "aerobic"
    assert len(slow.perturbations) == 1
    ph = slow.perturbations[0]
    assert ph.perturbation_type == "environment_physical"
    assert ph.factor.value == "pH"
    assert ph.magnitude is not None and ph.magnitude.value == 4.5
    assert slow.model_dump(exclude={"dilution_rate_per_hour"}) == fast.model_dump(
        exclude={"dilution_rate_per_hour"}
    )


def test_reference_genome_and_publication() -> None:
    genome = xia.reference_genome()
    assert genome.strain == "CEN.PK113-7D"
    assert genome.assembly_set == "scerevisiae_CENPK113-7D_ASM257140v2"
    assert genome.assembly_accession == "GCA_002571405.2"
    assert genome.ploidy == "haploid"
    pub = xia.publication()
    assert pub.doi == "10.1038/s41467-022-30513-2"
    assert pub.doi_url == "https://doi.org/10.1038/s41467-022-30513-2"


# --------------------------------------------------------------------------- #
# Phenotypes
# --------------------------------------------------------------------------- #
def test_sample_phenotype_is_one_released_column(workbook: Path) -> None:
    table = xia.read_proteome(workbook)
    s2 = xia.sample_phenotype(table, "S2")
    assert s2.protein_abundance == {"P00001": 101.0, "P00003": 7.5}
    assert s2.n_replicates == {"P00001": 1, "P00003": 1}
    assert s2.protein_abundance_se is None
    assert s2.replicate_id == "S2"
    assert s2.measurement_type == xia.MEASUREMENT_TYPE
    assert s2.gapped_fields() == {"protein_abundance_se"}
    s1 = xia.sample_phenotype(table, "S1")
    assert s1.protein_abundance == {"P00001": 100.0, "P00002": 200.0, "P00004": 1.0}


def test_condition_reference_is_the_mean_over_the_samples_that_quantify(
    workbook: Path,
) -> None:
    table = xia.read_proteome(workbook)
    triple = ("S1", "S2", "S3")
    reference = xia.condition_reference_phenotype(
        table, triple, ["P00001", "P00002", "P00004"]
    )
    assert reference.protein_abundance == {
        "P00001": 101.0,  # (100 + 101 + 102) / 3
        "P00002": 200.0,  # S1 only
        "P00004": 2.5,  # (1 + 4) / 2
    }
    assert reference.n_replicates == {"P00001": 3, "P00002": 1, "P00004": 2}
    assert reference.replicate_id is None
    assert reference.protein_abundance_se is None
    assert reference.gapped_fields() == {"protein_abundance_se"}


def test_condition_reference_refuses_a_key_it_cannot_state(workbook: Path) -> None:
    table = xia.read_proteome(workbook)
    with pytest.raises(RuntimeError, match="P00003: no sample of"):
        xia.condition_reference_phenotype(table, ("S4", "S5", "S6"), ["P00003"])
    with pytest.raises(RuntimeError, match="keys not in Supplementary Data 1"):
        xia.condition_reference_phenotype(table, ("S1", "S2", "S3"), ["P99999"])


# --------------------------------------------------------------------------- #
# download() against a synthetic mirror
# --------------------------------------------------------------------------- #
def _mirror(data_root: Path, recorded_sha256: str | None = None) -> Path:
    mirror = data_root / xia.RAW_DIR_REL
    (mirror / "si").mkdir(parents=True)
    path = write_workbook(mirror / xia.DATA_MIRROR_RELPATH)
    manifest = Manifest.model_validate(
        {
            "citation_key": xia.CITATION_KEY,
            "files": [
                {
                    "path": xia.DATA_MIRROR_RELPATH,
                    "role": "si_data",
                    "bytes": path.stat().st_size,
                    "sha256": recorded_sha256 or file_sha256(path),
                }
            ],
        }
    )
    (mirror / "manifest.json").write_text(manifest.model_dump_json())
    return path


def _bare_dataset(root: Path) -> xia.ProteomeXia2022Dataset:
    dataset = xia.ProteomeXia2022Dataset.__new__(xia.ProteomeXia2022Dataset)
    dataset.root = str(root)
    return dataset


def test_download_links_the_mirrored_workbook_after_both_checks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data_root = tmp_path / "data_root"
    source = _mirror(data_root)
    monkeypatch.setenv("DATA_ROOT", str(data_root))
    monkeypatch.setattr(xia, "DATA_SHA256", file_sha256(source))
    dataset = _bare_dataset(tmp_path / "store")
    assert dataset.raw_file_names == ["si4.xlsx"]
    dataset.download()
    linked = Path(dataset.raw_dir) / xia.DATA_FILENAME
    assert linked.is_symlink() and linked.resolve() == source.resolve()

    manifest = xia.load_manifest(str(data_root))
    assert xia.manifest_sha256(manifest, xia.DATA_MIRROR_RELPATH) == file_sha256(source)
    with pytest.raises(KeyError, match="si/si9.xlsx"):
        xia.manifest_sha256(manifest, "si/si9.xlsx")


def test_download_refuses_a_manifest_that_records_another_digest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data_root = tmp_path / "data_root"
    _mirror(data_root, recorded_sha256="0" * 64)
    monkeypatch.setenv("DATA_ROOT", str(data_root))
    with pytest.raises(ManifestPinMismatchError):
        _bare_dataset(tmp_path / "store").download()


def test_download_refuses_a_mirror_without_the_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data_root = tmp_path / "data_root"
    source = _mirror(data_root, recorded_sha256=xia.DATA_SHA256)
    source.unlink()
    monkeypatch.setenv("DATA_ROOT", str(data_root))
    with pytest.raises(RuntimeError, match="missing from mirror"):
        _bare_dataset(tmp_path / "store").download()


# --------------------------------------------------------------------------- #
# A full build on the synthetic workbook
# --------------------------------------------------------------------------- #
def test_process_builds_one_record_per_sample_column(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "proteome_xia2022"
    raw = root / "raw"
    raw.mkdir(parents=True)
    path = write_workbook(raw / xia.DATA_FILENAME)
    monkeypatch.setattr(xia, "DATA_SHA256", file_sha256(path))

    dataset = xia.ProteomeXia2022Dataset(root=str(root))
    assert len(dataset) == 27
    assert dataset.experiment_class.__name__ == "ProteinAbundanceExperiment"
    assert dataset.reference_class.__name__ == "ProteinAbundanceExperimentReference"
    items = [dataset.transform_item(dataset[i]) for i in range(len(dataset))]
    experiments = [i["experiment"] for i in items]
    references = [i["reference"] for i in items]
    assert [e.phenotype.replicate_id for e in experiments] == list(xia.SAMPLES)
    assert {len(e.genotype.perturbations) for e in experiments} == {0}
    assert [e.environment.dilution_rate_per_hour for e in experiments] == [
        rate for rate in xia.GROWTH_RATES_PER_HOUR for _ in range(3)
    ]
    assert len({e.environment.model_dump_json() for e in experiments}) == 9
    # S1 carries 3 of the four proteins; every other sample carries 2
    assert [len(e.phenotype.protein_abundance) for e in experiments] == [3, *[2] * 26]
    assert experiments[1].phenotype.protein_abundance == {
        "P00001": 101.0,
        "P00003": 7.5,
    }
    assert experiments[26].phenotype.protein_abundance == {
        "P00001": 126.0,
        "P00002": 252.0,
    }
    for experiment, reference in zip(experiments, references, strict=True):
        assert reference.environment_reference == experiment.environment
        assert set(reference.phenotype_reference.protein_abundance) == set(
            experiment.phenotype.protein_abundance
        )
        assert reference.phenotype_reference.replicate_id is None
        assert reference.genome_reference.strain == "CEN.PK113-7D"
    # S2's reference: P00001 over three samples, P00003 over its one
    assert references[1].phenotype_reference.protein_abundance == {
        "P00001": 101.0,
        "P00003": 7.5,
    }
    assert references[1].phenotype_reference.n_replicates == {"P00001": 3, "P00003": 1}
    assert items[0]["publication"].doi == xia.PAPER_DOI
    assert set(dataset.gene_set) == {"P00001", "P00002", "P00003", "P00004"}
    assert dataset.preprocess_raw("unchanged") == "unchanged"
    with pytest.raises(NotImplementedError):
        dataset.create_experiment()

    preprocess = Path(dataset.preprocess_dir)
    ledger = json.loads((preprocess / "dropped_records.json").read_text())
    assert ledger["source_sample_columns"] == 27 == ledger["kept_records"]
    assert ledger["source_protein_rows"] == 4 == ledger["kept_protein_rows"]
    assert ledger["source_values"] == 55 == ledger["kept_values"]
    assert ledger["source_empty_cells"] == 53
    assert ledger["dropped_values"] == 0
    assert ledger["not_stored"]["profiles"] == 9
    assert ledger["not_stored"]["mrnas"] == 5401
    also = {entry["rule"]: entry["values"] for entry in ledger["also_not_stored"]}
    assert also == {
        "no_served_leaf_for_total_protein_fraction": 59,
        "aggregate_of_unstored_per_sample_values": 36,
        "annotation_not_measurement": 3556,
        "derived_from_stored_values": None,
        "outside_the_si_follow_up": None,
    }
    sourced = json.loads((preprocess / "sourced_values.json").read_text())
    assert set(sourced) == set(xia.SOURCED_VALUES)
    identifiers = pd.read_csv(preprocess / "protein_identifiers.csv")
    assert identifiers["stored_key"].tolist() == [
        "P00001",
        "P00002",
        "P00003",
        "P00004",
    ]
    assert identifiers["released_gene_name"].tolist()[3] == "2020-10-01"
    assert identifiers["gene_cell_is_date"].tolist() == [False, False, False, True]
    assert identifiers["n_samples_quantified"].tolist() == [27, 25, 1, 2]
    records = pd.read_csv(preprocess / "records.csv")
    assert records["sample"].tolist() == list(xia.SAMPLES)
    assert records["n_protein_keys"].sum() == 55


# --------------------------------------------------------------------------- #
# Data-gated: the real mirrors
# --------------------------------------------------------------------------- #
def _data_root() -> Path:
    data_root = os.environ.get("DATA_ROOT")
    if data_root is None:
        pytest.skip("DATA_ROOT is not set")
    return Path(data_root)


def _real_workbook() -> Path:
    path = _data_root() / xia.RAW_DIR_REL / xia.DATA_MIRROR_RELPATH
    if not path.exists():
        pytest.skip(f"raw mirror not deposited: {path}")
    return path


@pytest.mark.data
def test_real_quotes_are_verbatim_in_their_pinned_artifacts() -> None:
    paper = _data_root() / xia.LIBRARY_DIR_REL / xia.PAPER_MD
    description = _data_root() / xia.RAW_DIR_REL / xia.DESCRIPTION_MIRROR_RELPATH
    if not paper.exists() or not description.exists():
        pytest.skip("literature or raw mirror not deposited")
    assert file_sha256(paper) == xia.PAPER_MD_SHA256
    assert file_sha256(description) == xia.DESCRIPTION_SHA256
    paper_text = paper.read_text(encoding="utf-8")
    for name, quote in xia.PAPER_QUOTES.items():
        assert quote in paper_text, name
    description_text = xia.description_text(description)
    for name, quote in xia.DESCRIPTION_QUOTES.items():
        assert quote in description_text, name


@pytest.mark.data
def test_real_release_is_2821_rows_27_samples_58551_values() -> None:
    path = _real_workbook()
    assert file_sha256(path) == xia.DATA_SHA256
    table = xia.read_proteome(path)
    assert len(table.samples) == xia.EXPECTED_RECORDS == 27
    assert len(table.rows) == xia.EXPECTED_PROTEIN_ROWS == 2821
    assert table.empty_cells == xia.EXPECTED_EMPTY_CELLS == 17616
    assert sum(len(r.abundance) for r in table.rows) == xia.EXPECTED_VALUES == 58551
    assert [r.row_number for r in table.rows] == list(range(1, 2822))
    assert table.samples_by_growth_rate() == {
        rate: xia.SAMPLES[3 * i : 3 * i + 3]
        for i, rate in enumerate(xia.GROWTH_RATES_PER_HOUR)
    }
    per_sample = [sum(s in r.abundance for r in table.rows) for s in xia.SAMPLES]
    assert per_sample[0] == 2303 == max(per_sample)
    assert per_sample[14] == 1812 == min(per_sample)
    assert min(v for r in table.rows for v in r.abundance.values()) > 0.0

    by_accession = {r.accession: r for r in table.rows}
    fas2 = by_accession["P19097"]
    assert fas2.row_number == 1 and fas2.released_gene == "FAS2"
    assert fas2.category == "lipid metabolism"
    assert fas2.abundance["S1"] == 82452.2702052395
    assert fas2.abundance["S27"] == 74664.0843768664
    sus1 = by_accession["Q6WNK7"]
    assert sus1.row_number == 2821 and sus1.released_gene == "SUS1"
    assert sus1.abundance == {
        "S2": 1218.79737276483,
        "S18": 2521.53623846506,
        "S25": 1553.03651527215,
    }
    dates = [r for r in table.rows if r.gene_cell_is_date]
    assert [(r.row_number, r.accession, r.released_gene) for r in dates] == [
        (1905, "P35999", "2020-10-01")
    ]

    s1 = xia.sample_phenotype(table, "S1")
    assert len(s1.protein_abundance) == 2303
    assert "Q6WNK7" not in s1.protein_abundance
    reference = xia.condition_reference_phenotype(
        table, ("S1", "S2", "S3"), list(s1.protein_abundance)
    )
    assert reference.protein_abundance["P19097"] == pytest.approx(
        (82452.2702052395 + 79779.5230093023 + 84618.6320240552) / 3, rel=1e-15
    )
    assert reference.n_replicates["P19097"] == 3
    # no single condition quantifies every protein another sample carries
    reference_condition = {
        r.accession for r in table.rows if {"S7", "S8", "S9"} & set(r.abundance)
    }
    assert len(reference_condition) == 2477
    assert len(set(s1.protein_abundance) - reference_condition) == 84
