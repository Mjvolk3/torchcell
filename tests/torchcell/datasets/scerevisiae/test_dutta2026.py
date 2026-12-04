# tests/torchcell/datasets/scerevisiae/test_dutta2026.py
# [[tests.torchcell.datasets.scerevisiae.test_dutta2026]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/datasets/scerevisiae/test_dutta2026.py
"""Dutta 2026 loader: a synthetic end-to-end build plus real-release pins.

The synthetic release is a workbook with the four sheets the loader reads, a Piotrowski
2017 Data Set 4 workbook, and the three-isolate genomes tier of the Peter 2018 synthetic
test (AAA is HO-deleted, SACE_YAU carries the prefix, ZZZ is plain). ``DATA_ROOT`` points
into ``tmp_path`` and the pins are monkeypatched to the synthetic bytes. The synthetic
rows cover every rule: 11 benchmark rows (3 stored), 12 screen rows (9 stored).

The ``data`` tests read the real mirror and assert the pinned counts and named values.
"""

from __future__ import annotations

import gzip
import hashlib
import io
import json
import os
import os.path as osp
import tarfile
from pathlib import Path
from typing import Any

import openpyxl
import pytest

from tests.torchcell.sequence._peter_tier import (
    LofRow,
    TableS1Row,
    frameshift_matrix,
    lof_matrix,
    tables_workbook,
)
from torchcell.data import ManifestPinMismatchError
from torchcell.datamodels.schema import (
    BarcodedKanMxDeletionPerturbation,
    ConcentrationUnit,
    Genotype,
    MarkerDeletionPerturbation,
)
from torchcell.datasets.scerevisiae import dutta2026 as d
from torchcell.datasets.scerevisiae import piotrowski2017
from torchcell.literature.manifest import ArtifactRecord, Manifest
from torchcell.sequence import natural_isolate as ni
from torchcell.sequence.genome.registry import (
    PETER2018_1011,
    SGD_S288C_R64,
    GenomeManifest,
)

_SGD_FSA = (
    ">ref|NC_001133| [org=Saccharomyces cerevisiae] [chromosome=I]\n"
    "AAAACCCC\nGGGGTTTT\n"
    ">ref|NC_001134| [org=Saccharomyces cerevisiae] [chromosome=II]\n"
    "ACCCTTTGGA\n"
)
_GENE_FILES = [
    (
        "YAL001C.fasta",
        ">AAA_YAL001C_TFC3 chromosome1:1-8 +\nAAAACCCC\n"
        ">SACE_YAU_YAL001C_TFC3 chromosome1:1-8 +\nAAAACCCT\n"
        ">ZZZ_YAL001C_TFC3 chromosome1:1-8 +\nGGGGGGGG\n",
    ),
    (
        "YBR001W.fasta",
        ">AAA_YBR001W_NTH2 chromosome2:2-5 -\nAGGC\n"
        ">SACE_YAU_YBR001W_NTH2 chromosome2:2-5 -\nAGGG\n"
        ">ZZZ_YBR001W_NTH2 chromosome2:2-5 -\nAGGG\n",
    ),
]
_COLUMNS = ["X1.YAL001C", "X2.EC1118_1F14_0012g", "X3.YBR001W", "X4.contig_7"]
_PRESENCE = {
    "AAA": ["1", "1", "1", "0"],
    "SACE_YAU": ["1", "0", "0", "1"],
    "ZZZ": ["1", "0", "1", "0"],
}
_COPYNUMBER = {
    "AAA": ["1", "2.5", "1", "0"],
    "SACE_YAU": ["1", "0", "0", "NA"],
    "ZZZ": ["1", "0", "1", "0"],
}
_PANEL = ["AAA", "SACE_YAU", "ZZZ"]
_LOF = [
    LofRow(
        code=3, name="YBR001W", gene="NTH2", ch=2, start=2, stop=5,
        calls=frozenset({"AAA"}),
    )
]  # fmt: skip
_TABLE_S1 = [
    TableS1Row(isolate="AAA", ho_deletion="yes", ploidy=1),
    TableS1Row(isolate="SACE_YAU"),
    TableS1Row(isolate="ZZZ"),
]
_ETHANOL_INCHI = "InChI=1S/C2H6O/c1-2-3/h3H,2H2,1H3"
_ETHANOL_KEY = "LFQSCWFLJHTTHZ-UHFFFAOYSA-N"

_STRAIN_ROWS: list[list[Any]] = [
    ["AAA", 1, "BC_P1", 1, 1, "ACGTACGTACGTACGTACGT", "KanMx"],
    ["YAU", 2, "BC_P1", 2, 1, "TTTTCCCCGGGGAAAATTTT", "HphMx"],
    ["ZZZ", 3, "BC_P1", 3, 1, "GGGGGGGGGGAAAAAAAAAA", "KanMx"],
    ["ZZZ", 4, "BC_P2", 4, 2, "CCCCCCCCCCTTTTTTTTTT", "KanMx"],
    ["FY4", 5, "BC_P2", 5, 2, "ACACACACACACACACACAC", "KanMx"],
]
_BENCHMARK_ROWS: list[list[Any]] = [
    ["AAA", "ypd", "Glu_2", -1.5, "Glu", "BC"],
    ["YAU", "ypd", "Glu_2", 0.25, "Glu", "BC"],
    ["ZZZ", "ypd", "Glu_2", 2.0, "Glu", "BC"],
    ["FY4", "ypd", "Glu_2", 0.5, "Glu", "BC"],
    ["QQQ-2", "ypd", "Glu_2", 0.75, "Glu", "BC"],
    ["AAA", "4nqo_1", "4NQO_1", -2.0, "4NQO", "BC"],
    ["YAU", "4nqo_1", "4NQO_1", -3.0, "4NQO", "BC"],
    ["ZZZ", "4nqo_1", "4NQO_1", -4.0, "4NQO", "BC"],
    ["AAA", "CAF10", "CAF_10", 1.0, "CAF", "BC"],
    ["FY4", "CAF10", "CAF_10", 1.5, "CAF", "BC"],
    ["QQQ-2", "NaCl05", "NaCl_05", 2.5, "NaCl", "BC"],
]
_SCREEN_ROWS: list[list[Any]] = [
    ["P1_A2", "BC1", "AAA", -3.058796961, "NPD145", "Comp_01_NPD145", 1],
    ["P1_A2", "BC2", "YAU", 0.5, "NPD145", "Comp_01_NPD145", 1],
    ["P1_A2", "BC3", "ZZZ", 1.25, "NPD145", "Comp_01_NPD145", 1],
    ["P1_A3", "BC1", "AAA", -8.5, "NPD999", "Comp_02_NPD999", 2],
    ["P1_A3", "BC2", "YAU", -7.5, "NPD999", "Comp_02_NPD999", 2],
    ["P1_A3", "BC3", "ZZZ", -6.5, "NPD999", "Comp_02_NPD999", 2],
    ["P1_A4", "BC1", "AAA", 0.125, "SHIKONIN", "Comp_03_Shikonin", 2],
    ["P1_A4", "BC2", "YAU", 0.375, "SHIKONIN", "Comp_03_Shikonin", 2],
    ["P1_A5", "BC1", "AAA", 4.0, "TRYPTANTHRIN", "Comp_04_Tryptanthrin", 3],
    ["P1_A5", "BC3", "ZZZ", 5.0, "TRYPTANTHRIN", "Comp_04_Tryptanthrin", 3],
    ["P1_A6", "BC1", "AAA", -0.5, "NPD777", "Comp_05_NPD777", 3],
    ["P1_A6", "BC2", "YAU", -0.75, "NPD777", "Comp_05_NPD777", 3],
]
_PIOTROWSKI_ROWS: list[list[Any]] = [
    ["Cond-000001", "NPD145", "10-ug/ml", "RIKEN NPDepo", True, True, 50.0, "CCO"]
    + [_ETHANOL_INCHI],
    ["Cond-000002", "NPD777", "10-ug/ml", "RIKEN NPDepo", True, False, 60.0]
    + ["CC(=O)O", "NA"],
    ["Cond-000003", "NPD999", "10-ug/ml", "RIKEN NPDepo", True, False, 70.0]
    + ["NA", "NA"],
    ["Cond-000004", "NPD145", "10-ug/ml", "RIKEN NPDepo", True, True, 55.0, "CCO"]
    + [_ETHANOL_INCHI],
]


def _xlsx(book: openpyxl.Workbook) -> bytes:
    buffer = io.BytesIO()
    book.save(buffer)
    return buffer.getvalue()


def _sheet(
    book: openpyxl.Workbook,
    title: str,
    blank_rows: int,
    header: list[Any],
    rows: list[list[Any]],
) -> None:
    sheet = book.create_sheet(title)
    sheet.append([f"{title}. A title row."])
    for _ in range(blank_rows):
        sheet.append([])
    sheet.append(header)
    for row in rows:
        sheet.append(row)


def _dutta_workbook(
    *,
    strains: list[list[Any]] | None = None,
    benchmark: list[list[Any]] | None = None,
    screen: list[list[Any]] | None = None,
    screen_header: list[Any] | None = None,
) -> bytes:
    """The released workbook: the four sheets, each with its title rows and layout."""
    book = openpyxl.Workbook()
    assert book.active is not None
    book.remove(book.active)
    _sheet(
        book,
        d.STRAIN_SHEET,
        2,
        [*d.STRAIN_HEADER, "BC_Comments"],
        [[*r, "NA"] for r in (strains or _STRAIN_ROWS)],
    )
    _sheet(book, d.BENCHMARK_SHEET, 1, list(d.BENCHMARK_HEADER), benchmark or [])
    # Supplementary data 6 carries a second table (6B) six columns to the right
    gap: list[Any] = [None] * 6
    side: list[list[Any]] = [["NPD145", 1], ["NPD999", 2]]
    rows = [[*r, *gap, *side[i]] if i < 2 else r for i, r in enumerate(screen or [])]
    _sheet(
        book,
        d.SCREEN_SHEET,
        2,
        [*(screen_header or d.SCREEN_HEADER), *gap, "Compound ", "cluster"],
        rows,
    )
    _sheet(
        book,
        d.SHARED_SHEET,
        3,
        [*d.SHARED_HEADER, "p_value"],
        [["NPD145", 167, 122, 289, 0.0095]],
    )
    return _xlsx(book)


def _piotrowski_workbook(rows: list[list[Any]]) -> bytes:
    book = openpyxl.Workbook()
    sheet = book.active
    assert sheet is not None
    sheet.title = "Suppl. dataset 4"
    for _ in range(5):
        sheet.append(["note"])
    sheet.append(list(piotrowski2017._CONDITION_HEADER))
    for row in rows:
        sheet.append(row)
    return _xlsx(book)


def _gz(text: str) -> bytes:
    return gzip.compress(text.encode(), mtime=0)


def _matrix(rows: dict[str, list[str]]) -> bytes:
    lines = ["\t".join(["strain", *_COLUMNS])]
    lines += ["\t".join([name, *values]) for name, values in rows.items()]
    return _gz("\n".join(lines) + "\n")


def _tarball() -> bytes:
    buffer = io.BytesIO()
    with (
        gzip.GzipFile(fileobj=buffer, mode="wb", mtime=0) as gz,
        tarfile.open(fileobj=gz, mode="w") as tar,
    ):
        for name, text in _GENE_FILES:
            data = text.encode()
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return buffer.getvalue()


def _write_tier(data_root: Path, assembly_set: str, files: dict[str, bytes]) -> None:
    tier = data_root / "torchcell-genomes" / assembly_set
    tier.mkdir(parents=True)
    records = []
    for name, data in files.items():
        (tier / name).write_bytes(data)
        records.append(
            ArtifactRecord(
                path=name,
                role="sequence",
                bytes=len(data),
                sha256=hashlib.sha256(data).hexdigest(),
            )
        )
    manifest = GenomeManifest(
        assembly_set=assembly_set,
        organism="Saccharomyces cerevisiae",
        strain_or_population="synthetic",
        source="test",
        release="test",
        files=records,
        provenance_complete=True,
        created_at="2026-10-11T00:00:00+00:00",
    )
    (tier / "manifest.json").write_text(manifest.model_dump_json(indent=2))


def _write_mirror(mirror: Path, key: str, relpath: str, data: bytes) -> None:
    target = mirror / relpath
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(data)
    manifest = Manifest(
        citation_key=key,
        files=[
            ArtifactRecord(
                path=relpath,
                role="raw_data",
                bytes=len(data),
                sha256=hashlib.sha256(data).hexdigest(),
            )
        ],
    )
    (mirror / "manifest.json").write_text(manifest.model_dump_json(indent=2))


_WORKBOOK = _dutta_workbook(benchmark=_BENCHMARK_ROWS, screen=_SCREEN_ROWS)
_PIOTROWSKI = _piotrowski_workbook(_PIOTROWSKI_ROWS)


@pytest.fixture
def data_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path / "data_root"
    monkeypatch.setenv("DATA_ROOT", str(root))
    monkeypatch.setattr(d, "XLSX_SHA256", hashlib.sha256(_WORKBOOK).hexdigest())
    monkeypatch.setattr(
        d, "PIOTROWSKI_CONDITIONS_SHA256", hashlib.sha256(_PIOTROWSKI).hexdigest()
    )
    monkeypatch.setattr(d, "BENCHMARK_ROWS_RELEASED", 11)
    monkeypatch.setattr(d, "SCREEN_ROWS_RELEASED", 12)
    monkeypatch.setattr(d, "BENCHMARK_ROWS_STORED", 3)
    monkeypatch.setattr(d, "SCREEN_ROWS_STORED", 9)
    _write_tier(root, SGD_S288C_R64, {ni.SGD_FSA_NAME: _SGD_FSA.encode()})
    _write_tier(
        root,
        PETER2018_1011,
        {
            ni.REFGENE_TAR_NAME: _tarball(),
            ni.PRESENCE_NAME: _matrix(_PRESENCE),
            ni.COPYNUMBER_NAME: _matrix(_COPYNUMBER),
            ni.LOF_NAME: lof_matrix(_PANEL, _LOF),
            ni.FRAMESHIFT_NAME: frameshift_matrix(_PANEL, []),
            ni.SUPPLEMENTARY_TABLES_NAME: tables_workbook(_TABLE_S1),
        },
    )
    _write_mirror(root / d.RAW_DIR_REL, d.CITATION_KEY, d.XLSX_REL, _WORKBOOK)
    _write_mirror(
        root / piotrowski2017.RAW_DIR_REL,
        d.PIOTROWSKI_KEY,
        d.PIOTROWSKI_CONDITIONS_REL,
        _PIOTROWSKI,
    )
    return root


@pytest.fixture
def dataset(data_root: Path) -> d.IsolateBarseqDutta2026Dataset:
    return d.IsolateBarseqDutta2026Dataset(root=str(data_root / "store"))


def _records(dataset: d.IsolateBarseqDutta2026Dataset) -> list[dict[str, Any]]:
    """Records in index order."""
    records = [dataset.get_single_item(i) for i in range(len(dataset))]
    dataset.close_lmdb()
    return records


def _write(tmp_path: Path, name: str, data: bytes) -> Path:
    path = tmp_path / name
    path.write_bytes(data)
    return path


# --------------------------------------------------------------------------- #
# The synthetic build
# --------------------------------------------------------------------------- #
def test_build_stores_twelve_strain_major_records(
    dataset: d.IsolateBarseqDutta2026Dataset,
) -> None:
    assert len(dataset) == 12
    records = _records(dataset)
    rows = [
        (
            r["experiment"]["genotype"]["natural_isolate"]["isolate"],
            r["experiment"]["phenotype"]["screen_id"],
            [
                p["compound"]["name"]
                for p in r["experiment"]["environment"]["perturbations"]
            ],
            r["experiment"]["phenotype"]["environment_response"],
        )
        for r in records
    ]
    assert rows == [
        ("AAA", "Supplementary data 2", [], -1.5),
        ("AAA", "Supplementary data 6A", ["NPD145"], -3.058796961),
        ("AAA", "Supplementary data 6A", ["SHIKONIN"], 0.125),
        ("AAA", "Supplementary data 6A", ["tryptanthrin"], 4.0),
        ("AAA", "Supplementary data 6A", ["NPD777"], -0.5),
        ("SACE_YAU", "Supplementary data 2", [], 0.25),
        ("SACE_YAU", "Supplementary data 6A", ["NPD145"], 0.5),
        ("SACE_YAU", "Supplementary data 6A", ["SHIKONIN"], 0.375),
        ("SACE_YAU", "Supplementary data 6A", ["NPD777"], -0.75),
        ("ZZZ", "Supplementary data 2", [], 2.0),
        ("ZZZ", "Supplementary data 6A", ["NPD145"], 1.25),
        ("ZZZ", "Supplementary data 6A", ["tryptanthrin"], 5.0),
    ]


def test_record_states_the_assay_the_dose_and_the_typed_gaps(
    dataset: d.IsolateBarseqDutta2026Dataset,
) -> None:
    record = _records(dataset)[1]
    experiment, reference = record["experiment"], record["reference"]
    phenotype = experiment["phenotype"]
    assert (phenotype["measurement_type"], phenotype["assay_type"]) == (
        "log2_ratio",
        "pooled_competitive_growth_barcode",
    )
    assert (phenotype["n_samples"], phenotype["environment_response_se"]) == (
        None,
        None,
    )
    assert [g["field"] for g in phenotype["provenance_gaps"]] == [
        "n_samples",
        "environment_response_se",
    ]
    environment = experiment["environment"]
    assert (
        environment["media"]["base_medium"],
        environment["media"]["state"],
        environment["temperature"]["value"],
        environment["duration_hours"],
        environment["aerobicity"],
    ) == ("YPD", "liquid", 30.0, 24.0, None)
    assert [g["field"] for g in environment["provenance_gaps"]] == ["aerobicity"]
    (perturbation,) = environment["perturbations"]
    assert perturbation["concentration"] == {
        "value": 100.0,
        "unit": ConcentrationUnit.micromolar,
        "basis": "fixed",
    }
    assert [g["field"] for g in perturbation["provenance_gaps"]] == ["solvent"]
    assert (
        perturbation["compound"]["inchikey"],
        perturbation["compound"]["inchi"],
        perturbation["compound"]["smiles"],
    ) == (_ETHANOL_KEY, _ETHANOL_INCHI, "CCO")
    assert (
        reference["phenotype_reference"]["environment_response"],
        reference["environment_reference"]["duration_hours"],
        reference["environment_reference"]["perturbations"],
        reference["genome_reference"]["strain"],
    ) == (0.0, 0.0, [], "S288C")
    assert record["publication"]["doi"] == d.PAPER_DOI


def test_genotype_is_the_isolate_plus_the_ho_cassette(
    dataset: d.IsolateBarseqDutta2026Dataset,
) -> None:
    records = _records(dataset)
    by_isolate = {
        r["experiment"]["genotype"]["natural_isolate"]["isolate"]: {
            p["perturbation_type"]: p
            for p in r["experiment"]["genotype"]["perturbations"]
            if p["systematic_gene_name"] == "YDL227C"
        }
        for r in records
    }
    # AAA: Peter 2018 marks it HO-deleted, and the KanMx cassette carries its barcode
    aaa = by_isolate["AAA"]
    assert sorted(aaa) == ["barcoded_kanmx_deletion", "deletion"]
    kan = aaa["barcoded_kanmx_deletion"]
    assert (kan["barcode"], kan["cassette"], kan["perturbed_gene_name"]) == (
        "ACGTACGTACGTACGTACGT",
        "KanMx",
        "HO",
    )
    assert (
        kan["construction"]["strain_accession"],
        kan["construction"]["plate"],
        kan["construction"]["well"],
    ) == ("AAA", "BC_P1", "Row 1, Column 1")
    assert kan["description"] == d.HO_DESCRIPTION
    # SACE_YAU: released as YAU, HphMx, so a marker deletion under the panel code
    yau = by_isolate["SACE_YAU"]
    assert sorted(yau) == ["marker_deletion"]
    assert (yau["marker_deletion"]["marker"], yau["marker_deletion"]["strain_id"]) == (
        "HphMx",
        "SACE_YAU",
    )
    # ZZZ: two transformants in the strain table, so the barcode is a typed gap
    zzz = by_isolate["ZZZ"]["barcoded_kanmx_deletion"]
    assert (zzz["barcode"], zzz["construction"]["plate"]) == (None, None)
    assert [g["field"] for g in zzz["provenance_gaps"]] == ["barcode"]
    # the isolate's own perturbations are still there
    types = {
        p["perturbation_type"]
        for p in records[0]["experiment"]["genotype"]["perturbations"]
    }
    assert "natural_loss_of_function" in types


def test_ledger_accounts_for_every_released_row(
    dataset: d.IsolateBarseqDutta2026Dataset,
) -> None:
    ledger = json.loads(Path(dataset.preprocess_dir, "release_ledger.json").read_text())
    assert ledger["benchmark"] == {
        "sheet": "Supplementary data 2",
        "rows_released": 11,
        "rows_stored": 3,
        "held_out": {
            "dose_unit_not_stated": 6,
            "strain_has_no_panel_genome": 1,
            "strain_not_in_supplementary_data_1": 1,
        },
    }
    assert ledger["screen"] == {
        "sheet": "Supplementary data 6A",
        "rows_released": 12,
        "rows_stored": 9,
        "held_out": {"compound_identity_not_released": 3},
    }
    assert (ledger["records_released"], ledger["records_stored"]) == (23, 12)
    assert ledger["compound_routes"] == {
        "curated_table": 1,
        "held_out": 1,
        "piotrowski_structure": 2,
        "released_name": 1,
    }
    assert ledger["strains_held_out"] == {
        "strain_has_no_panel_genome": ["FY4"],
        "strain_not_in_supplementary_data_1": ["QQQ-2"],
    }
    compounds = {c["compound"]: c for c in ledger["compounds"]}
    assert compounds["NPD145"] == {
        "compound": "NPD145",
        "comp_id": "Comp_01_NPD145",
        "sub_lib": "P1_A2",
        "cluster": 1,
        "route": "piotrowski_structure",
        "in_supplementary_data_8": True,
        "piotrowski_condition_ids": ["Cond-000001", "Cond-000004"],
        "rows_released": 3,
        "rows_stored": 3,
    }
    assert (
        compounds["NPD777"]["in_supplementary_data_8"],
        compounds["NPD999"]["route"],
        compounds["NPD999"]["rows_stored"],
    ) == (False, "held_out", 0)
    conditions = {c["condition"]: c for c in ledger["conditions"]}
    assert conditions["ypd"] == {
        "condition": "ypd",
        "cond": "Glu_2",
        "compound": "Glu",
        "rows_released": 5,
        "rows_stored": 3,
    }
    assert conditions["4nqo_1"]["rows_stored"] == 0
    strains = json.loads(Path(dataset.preprocess_dir, "strains.json").read_text())
    assert strains["YAU"]["panel_code"] == "SACE_YAU"
    assert [r["barcode"] for r in strains["ZZZ"]["rows"]] == [
        "GGGGGGGGGGAAAAAAAAAA",
        "CCCCCCCCCCTTTTTTTTTT",
    ]
    assert Path(dataset.preprocess_dir, "data.csv").read_text().splitlines() == [
        "strain_id,panel_code",
        "AAA,AAA",
        "YAU,SACE_YAU",
        "ZZZ,ZZZ",
    ]


def _audited_library(data_root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A synthetic sourced quote, Peter's Table S1 in the library, an S288C gene set."""
    from torchcell.verification import runners
    from torchcell.verification.report import Provenance
    from torchcell.verification.sourced import SourcedValue

    text = b"The pool was grown for 24 h in YPD.\n"
    folder = data_root / "torchcell-library" / d.CITATION_KEY
    folder.mkdir(parents=True)
    (folder / "paper.md").write_bytes(text)
    sourced = SourcedValue(
        value=24,
        quote="grown for 24 h",
        provenance=Provenance(
            source_uri="paper.md",
            citation_key=d.CITATION_KEY,
            sha256=hashlib.sha256(text).hexdigest(),
        ),
    )
    monkeypatch.setattr(d, "SOURCED_VALUES", [sourced])
    workbook = tables_workbook(_TABLE_S1)
    tables = data_root / "torchcell-library" / ni.CITATION_KEY / ni.LIBRARY_TABLES_REL
    tables.parent.mkdir(parents=True)
    tables.write_bytes(workbook)
    monkeypatch.setattr(ni, "TABLES_SHA256", hashlib.sha256(workbook).hexdigest())
    monkeypatch.setattr(runners, "_sgd_gene_set", lambda data_root: {"YAL001C"})


def test_verify_build_passes_the_synthetic_store(
    dataset: d.IsolateBarseqDutta2026Dataset,
    data_root: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _audited_library(data_root, monkeypatch)
    # release the fixture's LMDB handle before verify_build opens the same store
    dataset.close_lmdb()
    report = d.verify_build(dataset.root, data_root=str(data_root))
    results = {r.name: r for r in report.results}
    assert report.passed, report.summary()
    assert report.dataset_name == "store"
    assert results["count"].details == {
        "observed": 12,
        "expected": 12,
        "released": 23,
        "held_out": 11,
    }
    assert results["release_accounting"].details["measured"] == {
        "benchmark_rows_released": 11,
        "screen_rows_released": 12,
        "benchmark_rows_stored": 3,
        "screen_rows_stored": 9,
    }
    assert results["released_value_fidelity"].details == {
        "not_released": [],
        "not_stored": [],
    }
    assert results["ho_cassette_matches_supplementary_data_1"].message == (
        "3 genotypes each hold exactly the HO cassette their Supplementary data 1 "
        "rows state"
    )
    # the cassette is set aside, so each isolate's genotype equals its re-derivation
    assert results["isolate_genotype_round_trip"].message == (
        "3 stored genotypes equal their re-derivation from the pinned Peter 2018 "
        "releases"
    )
    assert results["measurement_type_consistent"].details == {
        "measurement_types": ["log2_ratio"]
    }
    assert results["reference_zero"].passed
    assert results["sourced_quotes_are_verbatim"].details == {"failed": []}
    # a genome-reference finding: reported with its statistic, never a gate
    containment = results["s288c_gene_containment"]
    assert containment.finding_class.value == "report"
    assert containment.details["n_genes"] >= containment.details["n_inside"] >= 1


def test_verify_build_fails_a_store_that_departs_from_the_release(
    dataset: d.IsolateBarseqDutta2026Dataset,
    data_root: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import pickle

    import lmdb

    _audited_library(data_root, monkeypatch)
    dataset.close_lmdb()
    env = lmdb.open(osp.join(dataset.processed_dir, "lmdb"), map_size=int(1e9))
    with env.begin(write=True) as txn:
        raw = txn.get(b"0")
        assert raw is not None
        record = pickle.loads(raw)
        assert record["experiment"]["phenotype"]["environment_response"] == -1.5
        record["experiment"]["phenotype"]["environment_response"] = float("inf")
        txn.put(b"0", pickle.dumps(record))
    env.close()
    # the declared per-sheet count moves too: the accounting row names both sides
    monkeypatch.setattr(d, "SCREEN_ROWS_STORED", 10)
    report = d.verify_build(dataset.root, data_root=str(data_root))
    results = {r.name: r for r in report.results}
    assert not report.passed
    assert [
        r.name
        for r in report.results
        if not r.passed and r.finding_class.value == "gate"
    ] == ["release_accounting", "released_value_fidelity", "finite_values"]
    assert results["released_value_fidelity"].details == {
        "not_released": [["AAA", "Supplementary data 2", float("inf")]],
        "not_stored": [["AAA", "Supplementary data 2", -1.5]],
    }
    assert results["finite_values"].details == {
        "failures": [{"index": 0, "value": "inf"}]
    }
    assert results["count"].passed


def test_gene_set_reads_back_from_the_store(
    dataset: d.IsolateBarseqDutta2026Dataset, data_root: Path
) -> None:
    built = set(dataset.compute_gene_set())
    assert {"YDL227C", "YAL001C", "YBR001W"} <= built
    reopened = d.IsolateBarseqDutta2026Dataset(root=str(data_root / "store"))
    assert set(reopened.compute_gene_set()) == built
    assert reopened.experiment_class.__name__ == "EnvironmentResponseExperiment"
    assert reopened.reference_class.__name__ == (
        "EnvironmentResponseExperimentReference"
    )
    assert reopened.raw_file_names[:2] == [d.XLSX_NAME, d.PIOTROWSKI_CONDITIONS_NAME]
    frame = reopened.preprocess_raw(__import__("pandas").DataFrame({"a": [1]}))
    assert list(frame["a"]) == [1]
    with pytest.raises(NotImplementedError, match="builds its records in process"):
        reopened.create_experiment()
    reopened.close_lmdb()


def test_build_refuses_a_release_whose_counts_moved(
    data_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(d, "SCREEN_ROWS_STORED", 10)
    with pytest.raises(ValueError, match="release counts moved"):
        d.IsolateBarseqDutta2026Dataset(root=str(data_root / "store"))


def test_download_refuses_a_manifest_that_records_another_digest(
    data_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(d, "XLSX_SHA256", "0" * 64)
    with pytest.raises(ManifestPinMismatchError):
        d.IsolateBarseqDutta2026Dataset(root=str(data_root / "store"))


def test_manifest_sha256_reads_the_mirror_and_refuses_an_unlisted_file(
    data_root: Path,
) -> None:
    mirror = d.raw_mirror_dir(str(data_root))
    assert mirror == data_root / "torchcell-raw" / d.CITATION_KEY
    assert d.manifest_sha256(mirror, d.XLSX_REL) == (
        hashlib.sha256(_WORKBOOK).hexdigest()
    )
    with pytest.raises(KeyError, match="not in the raw-mirror manifest"):
        d.manifest_sha256(mirror, "data/other.xlsx")
    assert d.piotrowski_mirror_dir(str(data_root)) == (
        data_root / "torchcell-raw" / d.PIOTROWSKI_KEY
    )


def test_main_prints_the_accounting(
    data_root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    d.main()
    printed = json.loads(capsys.readouterr().out)
    assert (printed["records_released"], printed["records_stored"]) == (23, 12)
    assert "compounds" not in printed


# --------------------------------------------------------------------------- #
# Readers and rules, one at a time
# --------------------------------------------------------------------------- #
def test_iter_table_finds_the_header_and_skips_the_side_table(tmp_path: Path) -> None:
    path = _write(tmp_path, "w.xlsx", _WORKBOOK)
    rows = list(d.iter_table(path, d.SCREEN_SHEET, d.SCREEN_HEADER))
    assert len(rows) == 12
    assert rows[0] == (
        "P1_A2",
        "BC1",
        "AAA",
        -3.058796961,
        "NPD145",
        "Comp_01_NPD145",
        1,
    )
    with pytest.raises(d.ReleaseShapeError, match="no sheet"):
        list(d.iter_table(path, "Supplementary data 99", d.SCREEN_HEADER))
    with pytest.raises(d.ReleaseShapeError, match="no header 'missing'"):
        list(d.iter_table(path, d.SCREEN_SHEET, ("missing",)))
    moved = _write(
        tmp_path,
        "moved.xlsx",
        _dutta_workbook(
            screen=_SCREEN_ROWS,
            screen_header=["sub_lib", "bc_id", "strain", "Fitness", "c", "i", "k"],
        ),
    )
    with pytest.raises(d.ReleaseShapeError, match="header changed"):
        list(d.iter_table(moved, d.SCREEN_SHEET, d.SCREEN_HEADER))


def test_readers_return_the_released_rows_verbatim(tmp_path: Path) -> None:
    path = _write(tmp_path, "w.xlsx", _WORKBOOK)
    strains = d.read_strains(path)
    assert sorted(strains) == ["AAA", "FY4", "YAU", "ZZZ"]
    assert strains["AAA"] == [
        d.BarcodedStrain(
            strain="AAA",
            plate="BC_P1",
            row=1,
            column=1,
            barcode="ACGTACGTACGTACGTACGT",
            cassette="KanMx",
        )
    ]
    assert [s.plate for s in strains["ZZZ"]] == ["BC_P1", "BC_P2"]
    benchmark = d.read_benchmark(path)
    assert len(benchmark) == 11
    assert benchmark[5] == d.BenchmarkRow(
        strain="AAA",
        condition="4nqo_1",
        cond="4NQO_1",
        log2fc=-2.0,
        compound="4NQO",
        category="BC",
    )
    screen = d.read_screen(path)
    assert screen[3] == d.ScreenRow(
        sub_lib="P1_A3",
        bc_id="BC1",
        strain="AAA",
        fitness=-8.5,
        compound="NPD999",
        comp_id="Comp_02_NPD999",
        cluster=2,
    )
    assert d.read_shared_compounds(path) == frozenset({"NPD145"})


def test_readers_refuse_cells_the_release_does_not_carry(tmp_path: Path) -> None:
    bad_cassette = _write(
        tmp_path,
        "c.xlsx",
        _dutta_workbook(strains=[["AAA", 1, "BC_P1", 1, 1, "ACGT", "NatMx"]]),
    )
    with pytest.raises(d.ReleaseShapeError, match="unknown cassette 'NatMx'"):
        d.read_strains(bad_cassette)
    bad_value = _write(
        tmp_path,
        "v.xlsx",
        _dutta_workbook(
            benchmark=[["AAA", "ypd", "Glu_2", "NA", "Glu", "BC"]],
            screen=[["P1_A2", "BC1", "AAA", "NA", "NPD145", "Comp_01_NPD145", 1]],
        ),
    )
    with pytest.raises(d.ReleaseShapeError, match="non-numeric log2fc 'NA'"):
        d.read_benchmark(bad_value)
    with pytest.raises(d.ReleaseShapeError, match="non-numeric fitness 'NA'"):
        d.read_screen(bad_value)


def test_piotrowski_structures_keep_one_structure_per_code(tmp_path: Path) -> None:
    structures = d.read_piotrowski_structures(_write(tmp_path, "p.xlsx", _PIOTROWSKI))
    assert sorted(structures) == ["NPD145", "NPD777"]
    assert structures["NPD145"] == d.ReleasedStructure(
        label="NPD145",
        smiles="CCO",
        inchi=_ETHANOL_INCHI,
        condition_ids=("Cond-000001", "Cond-000004"),
    )
    assert (structures["NPD777"].smiles, structures["NPD777"].inchi) == (
        "CC(=O)O",
        None,
    )
    conflicting = _piotrowski_workbook(
        [
            *_PIOTROWSKI_ROWS,
            ["Cond-000005", "NPD145", "10-ug/ml", "RIKEN NPDepo", True, True, 1.0]
            + ["CCC", "NA"],
        ]
    )
    with pytest.raises(d.ReleaseShapeError, match="gives 'NPD145' 2 structures"):
        d.read_piotrowski_structures(_write(tmp_path, "q.xlsx", conflicting))


@pytest.mark.parametrize(
    ("label", "is_code"),
    [
        ("NPD145", True),
        ("FSL0530", True),
        ("HRT-0077", True),
        ("NPL20198-01", True),
        ("NP481", True),
        ("Z1234", True),
        ("SHIKONIN", False),
        ("TANSHINONE I", False),
        ("(S)-(+)-CAMPTOTHECIN", False),
        ("ALPHA-MANGOSTIN", False),
    ],
)
def test_code_label_separates_registry_codes_from_names(
    label: str, is_code: bool
) -> None:
    assert d.is_code_label(label) is is_code


def test_compound_route_and_identity() -> None:
    structures = {
        "NPD145": d.ReleasedStructure(
            label="NPD145", smiles="CCO", inchi=_ETHANOL_INCHI, condition_ids=("c",)
        )
    }
    assert d.compound_route("TRYPTANTHRIN", structures) == "curated_table"
    assert d.compound_route("SHIKONIN", structures) == "released_name"
    assert d.compound_route("NPD145", structures) == "piotrowski_structure"
    assert d.compound_route("NPD999", structures) == "held_out"
    admitted = d.screen_compound("NPD145", structures)
    assert (admitted.name, admitted.inchikey, admitted.provenance_gaps) == (
        "NPD145",
        _ETHANOL_KEY,
        [],
    )
    named = d.screen_compound("SHIKONIN", structures)
    assert (named.name, named.inchikey) == ("SHIKONIN", None)
    assert [g.field for g in named.provenance_gaps] == ["inchikey"]
    curated = d.screen_compound("TRYPTANTHRIN", structures)
    assert (curated.name, curated.inchikey) == (
        "tryptanthrin",
        "VQQVWGVXDIPORV-UHFFFAOYSA-N",
    )
    with pytest.raises(ValueError, match="'NPD999' has no released identity"):
        d.screen_compound("NPD999", structures)


def test_panel_code_reads_the_released_code_then_the_prefixed_one() -> None:
    panel = {"AAA", "SACE_YAU"}
    assert d.panel_code("AAA", panel) == "AAA"
    assert d.panel_code("YAU", panel) == "SACE_YAU"
    assert d.panel_code("FY4", panel) is None


def test_ho_perturbation_by_cassette() -> None:
    def row(cassette: str, barcode: str = "ACGT") -> d.BarcodedStrain:
        return d.BarcodedStrain(
            strain="BMB",
            plate="BC_P3",
            row=7,
            column=9,
            barcode=barcode,
            cassette=cassette,
        )

    kan = d.ho_perturbation([row("KanMx")], "BMB")
    assert isinstance(kan, BarcodedKanMxDeletionPerturbation)
    assert (kan.systematic_gene_name, kan.barcode, kan.cassette) == (
        "YDL227C",
        "ACGT",
        "KanMx",
    )
    assert kan.construction is not None
    assert kan.construction.well == "Row 7, Column 9"
    hph = d.ho_perturbation([row("HphMx"), row("HphMx", "TTTT")], "SACE_BMB")
    assert isinstance(hph, MarkerDeletionPerturbation)
    assert (hph.marker, hph.strain_id) == ("HphMx", "SACE_BMB")
    twice = d.ho_perturbation([row("KanMx"), row("KanMx", "TTTT")], "BMB")
    assert isinstance(twice, BarcodedKanMxDeletionPerturbation)
    assert twice.barcode is None
    assert [g.note for g in twice.provenance_gaps] == [d._BARCODE_NOTE]
    with pytest.raises(d.ReleaseShapeError, match="'BMB' has 2 cassettes"):
        d.ho_perturbation([row("KanMx"), row("HphMx")], "BMB")
    genotype = d.barcoded_genotype(Genotype(perturbations=[]), [row("KanMx")])
    assert genotype.perturbation_types == ["barcoded_kanmx_deletion"]


def test_account_refuses_a_compound_with_two_wells(tmp_path: Path) -> None:
    rows = [*_SCREEN_ROWS, ["P9_H9", "BC3", "ZZZ", 1.0, "NPD777", "Comp_05_NPD777", 3]]
    release = d.read_release(
        _write(tmp_path, "w.xlsx", _dutta_workbook(screen=rows)),
        _write(tmp_path, "p.xlsx", _PIOTROWSKI),
    )
    with pytest.raises(d.ReleaseShapeError, match="'NPD777' has two comp_id"):
        d.account(release, set(_PANEL))


def test_ledgers_refuse_counts_that_do_not_add_up() -> None:
    with pytest.raises(ValueError, match="stored \\+ held out must equal released"):
        d.SheetLedger(sheet="s", rows_released=3, rows_stored=1, held_out={"r": 1})
    sheet = d.SheetLedger(sheet="s", rows_released=2, rows_stored=1, held_out={"r": 1})

    def ledger(released: int, stored: int) -> d.ReleaseLedger:
        return d.ReleaseLedger(
            xlsx_sha256="x",
            piotrowski_conditions_sha256="p",
            benchmark=sheet,
            screen=sheet,
            records_released=released,
            records_stored=stored,
            compound_routes={},
            compounds=[],
            conditions=[],
            strains_held_out={},
        )

    assert ledger(4, 2).records_stored == 2
    with pytest.raises(ValueError, match="records_released must be the sum"):
        ledger(5, 2)
    with pytest.raises(ValueError, match="records_stored must be the sum"):
        ledger(4, 3)


def test_sourced_values_carry_the_pinned_sources() -> None:
    assert len(d.SOURCED_VALUES) == 21
    for sourced in d.SOURCED_VALUES:
        assert sourced.provenance.citation_key == d.CITATION_KEY
        assert sourced.provenance.sha256 in (d.PAPER_MD_SHA256, d.XLSX_SHA256)
    assert d.SCREEN_DOSE.value == 100.0
    assert d.SCREEN_DOSE.quote == (
        "whereas our barcoded collection was screened at 100 μM"
    )
    assert d.FITNESS_DEFINITION.provenance.page == "paper.md line 195"
    assert d.SHARED_COLUMN.provenance.page == "sheet 'Supplementary data 8' cell L7"
    assert [p.quote for p in d.DUTTA_YPD.provenance[-2:]] == [
        d.YPD_RECIPE.quote,
        d.INOCULATION.quote,
    ]
    assert d.EXPECTED_RECORDS == 62062
    assert d.RECORDS_RELEASED == 201574


# --------------------------------------------------------------------------- #
# The real release
# --------------------------------------------------------------------------- #
def _real_root() -> str:
    from dotenv import load_dotenv

    load_dotenv()
    return os.environ.get("DATA_ROOT", "")


_RAW = osp.join(_real_root(), d.RAW_DIR_REL)
_LIBRARY = osp.join(_real_root(), "torchcell-library", d.CITATION_KEY)
_OTHER = osp.join(_real_root(), piotrowski2017.RAW_DIR_REL)
_TIER = osp.join(_real_root(), "torchcell-genomes", PETER2018_1011)
_HAVE_RELEASE = (
    osp.isfile(osp.join(_RAW, d.XLSX_REL))
    and osp.isfile(osp.join(_OTHER, d.PIOTROWSKI_CONDITIONS_REL))
    and osp.isfile(osp.join(_TIER, ni.PRESENCE_NAME))
)


@pytest.mark.data
@pytest.mark.skipif(not _HAVE_RELEASE, reason="Dutta 2026 raw mirror not on disk")
def test_the_real_release_matches_the_pinned_accounting() -> None:
    xlsx = Path(_RAW) / d.XLSX_REL
    assert hashlib.sha256(xlsx.read_bytes()).hexdigest() == d.XLSX_SHA256
    assert d.manifest_sha256(Path(_RAW), d.XLSX_REL) == d.XLSX_SHA256
    release = d.read_release(xlsx, Path(_OTHER) / d.PIOTROWSKI_CONDITIONS_REL)
    ledger = d.account(release, ni.panel_isolates(_TIER))
    assert ledger.benchmark.model_dump() == {
        "sheet": "Supplementary data 2",
        "rows_released": 19432,
        "rows_stored": 424,
        "held_out": {
            "dose_unit_not_stated": 18986,
            "strain_has_no_panel_genome": 19,
            "strain_not_in_supplementary_data_1": 3,
        },
    }
    assert ledger.screen.model_dump() == {
        "sheet": "Supplementary data 6A",
        "rows_released": 182142,
        "rows_stored": 61638,
        "held_out": {"compound_identity_not_released": 120504},
    }
    assert (ledger.records_released, ledger.records_stored) == (201574, 62062)
    assert ledger.compound_routes == {
        "curated_table": 3,
        "held_out": 302,
        "piotrowski_structure": 145,
        "released_name": 5,
    }
    admitted = [c for c in ledger.compounds if c.route == "piotrowski_structure"]
    assert sum(c.in_supplementary_data_8 for c in admitted) == 98
    assert len(release.shared) == 98
    assert all(
        c.route != "held_out" for c in ledger.compounds if c.compound in release.shared
    )
    assert ledger.strains_held_out["strain_not_in_supplementary_data_1"] == [
        "CQA-2",
        "YAP-2",
        "YBF-1",
    ]
    assert len(ledger.strains_held_out["strain_has_no_panel_genome"]) == 19
    # named rows, as released
    assert release.benchmark[0] == d.BenchmarkRow(
        strain="AAD",
        condition="4nqo_1",
        cond="4NQO_1",
        log2fc=-1.22192204603569,
        compound="4NQO",
        category="BC",
    )
    assert release.screen[0] == d.ScreenRow(
        sub_lib="P1_A2",
        bc_id="BC100",
        strain="BKH",
        fitness=-3.058796961,
        compound="FSL0530",
        comp_id="Comp_01_FSL0530",
        cluster=1,
    )
    by_pair = {(r.strain, r.compound): r.fitness for r in release.screen}
    assert by_pair[("BKH", "SHIKONIN")] == -1.13807319
    assert by_pair[("BKH", "NPD145")] == -1.402135975
    ypd = {r.strain: r.log2fc for r in release.benchmark if r.condition == "ypd"}
    assert (len(ypd), ypd["AAD"]) == (446, -2.62192221656638)
    assert len(release.strains) == 532
    assert release.strains["CIA"][0].barcode == "GATACCGGTGCATTTTTGCG"
    assert sorted(s for s, rows in release.strains.items() if len(rows) > 1) == [
        "BMB",
        "BSL",
        "CML",
    ]
    assert d.screen_compound("NPD145", release.structures).inchikey == (
        "AMLPMOKTYSXKFI-XGAZSHPYSA-N"
    )


@pytest.mark.data
@pytest.mark.skipif(
    not osp.isfile(osp.join(_LIBRARY, d.PAPER_MD)),
    reason="Dutta 2026 literature mirror not on disk",
)
def test_every_paper_quote_reads_from_the_mirror() -> None:
    data = Path(_LIBRARY, d.PAPER_MD).read_bytes()
    assert hashlib.sha256(data).hexdigest() == d.PAPER_MD_SHA256
    lines = data.decode().split("\n")
    quoted = [s for s in d.SOURCED_VALUES if s.provenance.source_uri == d.PAPER_MD]
    assert len(quoted) == 19
    for sourced in quoted:
        assert sourced.provenance.page is not None
        line = int(sourced.provenance.page.rsplit(" ", 1)[1])
        assert sourced.quote is not None
        assert sourced.quote in lines[line - 1]


@pytest.mark.data
@pytest.mark.skipif(not _HAVE_RELEASE, reason="Dutta 2026 raw mirror not on disk")
def test_the_two_workbook_quotes_are_the_cells_they_name() -> None:
    book = openpyxl.load_workbook(Path(_RAW) / d.XLSX_REL, read_only=True)
    assert book[d.SHARED_SHEET]["L7"].value == d.SHARED_COLUMN.quote
    assert book["Supplementary data 7"]["L6"].value == d.STRAIN_CODE.quote
    book.close()
