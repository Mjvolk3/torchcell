# tests/torchcell/datasets/scerevisiae/test_weill2018.py
# [[tests.torchcell.datasets.scerevisiae.test_weill2018]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/datasets/scerevisiae/test_weill2018.py
"""Weill 2018 loader: the Table S1 reader, the three library builds, the deposit.

Synthetic release: six strain rows covering the three tagging types, a released 0, a
lower-case ORF and ``#N/A`` cells. Numeric cells per column: NOP1pr-GFP 5 (one #N/A),
NATIVEpr-GFP 4 (two #N/A), Tef2pr-mCherry 5 (one #N/A); so the three stores hold 5, 4
and 5 records in release-row order, and the split-Venus column's 4 numeric cells are
counted as released and stored nowhere.

The ``data`` tests read the pinned mirrors: every quote verbatim under its sha256, and
the real Table S1 giving 5,455 / 5,300 / 5,171 numeric cells with named strains.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

import openpyxl
import pytest

from torchcell.data import ManifestPinMismatchError
from torchcell.datamodels.schema import (
    CultureGrowthPhase,
    EukaryoticStrainBackground,
    Genotype,
    MarkedAllelePerturbation,
    MatingType,
    ProteinAbundanceExperiment,
    ProteinAbundanceExperimentReference,
    StrainReferenceGenome,
)
from torchcell.datasets.scerevisiae import weill2018 as w
from torchcell.verification.sourced import ProvenanceGapReason

NA = w.NOT_AVAILABLE

#: (ORF, gene, tagging type, NOP1pr, NATIVEpr, TEF2pr, VC/VN) of the synthetic rows.
CELLS: list[tuple[str, str, str, Any, Any, Any, Any]] = [
    ("YAL002W", "VPS8", "SWAT", 68.438324, 21.1227875, 49.843973, 31.913239),
    ("YBR160W", "CDC28", "SWAT", 76.463623, 0, NA, NA),
    ("YNL055c", "POR1", "SWAT", 12.5, NA, 3.25, 0),
    ("YDR234W", "LYS4", "SWAT-MTS", 40.0, 7.5, 0, 1.5),
    ("YJL034W", "KAR2", "SWAT-SP", NA, NA, 99.0, NA),
    ("YAL005C", "SSA1", "SWAT", 251.51482, 587.54333, 218.64052, 89.157265),
]


def _data_rows() -> list[tuple[Any, ...]]:
    """The ``Data`` sheet: the released header, then one 20-cell row per strain."""
    rows: list[tuple[Any, ...]] = [w.HEADER]
    for orf, gene, tagging, nop1, native, tef2, vc_vn in CELLS:
        rows.append(
            (orf, gene, "description", tagging, "cytosol", "missing", "ambiguous")
            + ("cytosol", NA if vc_vn == NA else "below threshold")
            + (nop1, native, tef2, vc_vn)
            + (NA,) * 7
        )
    return rows


def _legend_rows() -> list[tuple[Any, ...]]:
    """The ``Tables legend`` sheet: title, the library sentence, the relied-on rows."""
    return [
        ("Table S1. strains of the SWAT libraries", None),
        (f"Information for every yeast strain in the {w.LEGEND_LIBRARIES}", None),
        ("ORF ", "Open reading frame designation"),
        *[(f"{name} ", text) for name, text in w.LEGEND_ROWS.items()],
    ]


ROWS = w.parse_release(_legend_rows(), _data_rows())
EXPECTED: dict[str, list[tuple[str, float]]] = {
    "nop1pr_gfp": [
        ("YAL002W", 68.438324),
        ("YBR160W", 76.463623),
        ("YNL055C", 12.5),
        ("YDR234W", 40.0),
        ("YAL005C", 251.51482),
    ],
    "nativepr_gfp": [
        ("YAL002W", 21.1227875),
        ("YBR160W", 0.0),
        ("YDR234W", 7.5),
        ("YAL005C", 587.54333),
    ],
    "tef2pr_mcherry": [
        ("YAL002W", 49.843973),
        ("YNL055C", 3.25),
        ("YDR234W", 0.0),
        ("YJL034W", 99.0),
        ("YAL005C", 218.64052),
    ],
}


def _build(cls: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    """A real scratch build of one library from the synthetic release."""
    monkeypatch.setattr(cls, "_read_release", lambda self: list(ROWS))
    monkeypatch.setattr(w, "check_release", lambda rows: None)
    monkeypatch.setattr(w, "verify_raw_files", lambda raw_dir, pins: None)
    root = tmp_path / cls.LIBRARY.key
    (root / "raw").mkdir(parents=True)
    (root / "raw" / w.TABLE_S1_FILENAME).write_bytes(b"placeholder: reader is stubbed")
    return cls(root=str(root))


def _exp(dataset: Any, idx: int) -> ProteinAbundanceExperiment:
    return ProteinAbundanceExperiment.model_validate(dataset[idx]["experiment"])


def _ref(dataset: Any, idx: int) -> ProteinAbundanceExperimentReference:
    return ProteinAbundanceExperimentReference.model_validate(
        dict(dataset[idx]["reference"])
    )


def _background(dataset: Any, idx: int) -> EukaryoticStrainBackground:
    genome = _ref(dataset, idx).genome_reference
    assert isinstance(genome, StrainReferenceGenome)
    background = genome.background
    assert isinstance(background, EukaryoticStrainBackground)
    return background


def _allele(dataset: Any, idx: int) -> MarkedAllelePerturbation:
    genotype = _exp(dataset, idx).genotype
    assert isinstance(genotype, Genotype)
    (perturbation,) = genotype.perturbations
    assert isinstance(perturbation, MarkedAllelePerturbation)
    return perturbation


# --------------------------------------------------------------------------- #
# The builds
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("cls", w.DATASET_CLASSES, ids=lambda c: c.LIBRARY.key)
def test_each_numeric_cell_is_one_record_with_its_released_score(
    cls: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dataset = _build(cls, tmp_path, monkeypatch)
    lib = cls.LIBRARY
    expected = EXPECTED[lib.key]
    assert len(dataset) == len(expected)
    for idx, (orf, score) in enumerate(expected):
        experiment = _exp(dataset, idx)
        phenotype = experiment.phenotype
        assert phenotype.protein_abundance == {orf: score}
        assert phenotype.n_replicates == {orf: 1}
        assert phenotype.protein_abundance_se is None
        assert phenotype.replicate_id is None
        assert phenotype.measurement_type == lib.measurement_type
        (gap,) = phenotype.provenance_gaps
        assert gap.field == "protein_abundance_se"
        assert gap.reason is ProvenanceGapReason.not_applicable_single_measurement
        assert _allele(dataset, idx).systematic_gene_name == orf
        reference = _ref(dataset, idx)
        assert reference.phenotype_reference.protein_abundance == {orf: 0.0}
        assert reference.phenotype_reference.n_replicates == {orf: 1}
        assert reference.phenotype_reference.measurement_type == lib.measurement_type
        (ref_gap,) = reference.phenotype_reference.provenance_gaps
        assert ref_gap.reason is ProvenanceGapReason.not_released_by_primary

    accounting = json.loads(
        (Path(dataset.preprocess_dir) / w.ACCOUNTING_FILENAME).read_text()
    )
    assert accounting["strain_rows"] == 6
    assert accounting["numeric_cells"] == accounting["stored_records"] == len(expected)
    assert accounting["not_available_cells"] == 6 - len(expected)
    assert accounting["zero_cells"] == sum(score == 0 for _, score in expected)
    assert accounting["upper_cased_orfs"] == ["YNL055c"]
    assert accounting["intensity_column"] == lib.intensity_column
    held = {h["what"]: h["n_cells"] for h in accounting["table_cells_not_stored"]}
    assert held == {
        "Tef2pr-VC and Cyto-VN intensity": 4,
        "NOP1pr-GFP localization ": 6,
        "TEF2pr-mCherry localization": 6,
        "NATIVEpr-GFP localization": 6,
        "Tef2pr-VC and Cyto-VN localization": 4,
    }

    assert dataset.preprocess_raw("frame") == "frame"
    with pytest.raises(NotImplementedError):
        dataset.create_experiment()
    assert dataset.raw_file_names == ["si3.xlsx"]
    assert dataset.experiment_class is ProteinAbundanceExperiment
    assert dataset.reference_class is ProteinAbundanceExperimentReference
    assert cls.organism.value == "scerevisiae"
    dataset.close_lmdb()


def test_acceptor_library_strains_carry_the_released_cassette_and_tag(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dataset = _build(w.ProteinAbundanceNop1prGfpWeill2018Dataset, tmp_path, monkeypatch)
    plain, lower, mts = (_allele(dataset, i) for i in (0, 2, 3))
    assert plain.model_dump() == {
        "systematic_gene_name": "YAL002W",
        "perturbed_gene_name": "VPS8",
        "gene_namespace": "scerevisiae_s288c_sgd_systematic",
        "identifier_mapping": None,
        "provenance": "engineered",
        "mechanism_so_id": "SO:0001218",
        "mechanism_so_name": "transgenic_insertion",
        "description": "Gene with a selectable cassette integrated at a terminus, "
        "optionally fusing an in-frame tag; the open reading frame is intact",
        "perturbation_type": "marked_allele",
        "cassette": "URA-Nop1p-GFP",
        "insertion_site": "SWAT",
        "tag": "GFP",
        "terminus": "N",
        "allele_effect": "not_stated",
        "collection": "NOP1pr-GFP",
        "construction": None,
    }
    assert (lower.systematic_gene_name, lower.perturbed_gene_name) == (
        "YNL055C",
        "POR1",
    )
    assert (mts.insertion_site, mts.tag, mts.collection) == (
        "SWAT-MTS",
        "MTS-GFP",
        "NOP1pr-MTS-GFP",
    )

    reference = _ref(dataset, 0)
    background = _background(dataset, 0)
    assert (background.name, background.ploidy) == ("BY4741", "haploid")
    assert background.mating_type is MatingType.a
    assert sorted(a.allele_name for a in background.alleles) == [
        "his3Δ1",
        "leu2Δ0",
        "met15Δ0",
        "ura3Δ0",
    ]
    assert background.provenance is not None
    assert background.provenance[0].value == "BY4741"

    environment = _exp(dataset, 0).environment
    assert environment.media.base_medium == "SD"
    assert environment.media.state == "liquid"
    assert environment.temperature is not None
    assert environment.temperature.value == 30.0
    assert environment.growth_phase is CultureGrowthPhase.exponential
    assert environment.perturbations == []
    quoted = [sv.provenance.citation_key for sv in environment.media.provenance]
    assert quoted[-3:] == [w.CITATION_KEY, w.BREKER_2013_KEY, w.BREKER_2013_KEY]
    assert reference.environment_reference == environment
    dataset.close_lmdb()


def test_swapped_libraries_state_their_construct_and_the_sga_progeny_background(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    native = _build(
        w.ProteinAbundanceNativeprGfpWeill2018Dataset, tmp_path, monkeypatch
    )
    allele = _allele(native, 2)
    assert (allele.systematic_gene_name, allele.cassette, allele.tag) == (
        "YDR234W",
        None,
        "GFP",
    )
    assert (allele.insertion_site, allele.collection, allele.terminus) == (
        "SWAT-MTS",
        "NATIVEpr-GFP",
        "N",
    )
    background = _background(native, 0)
    assert background.name == w.SWAPPED_BACKGROUND
    assert background.parents == ["BY4741", "yMS2085"]
    assert background.alleles == []
    assert background.genotype_statement == "can1Δ::GAL1pr-SceI::STE2pr-SpHIS5"
    assert background.mating_type is MatingType.alpha
    assert background.provenance is not None and len(background.provenance) == 5
    native.close_lmdb()

    cherry = _build(
        w.ProteinAbundanceTef2prMcherryWeill2018Dataset, tmp_path, monkeypatch
    )
    sp = _allele(cherry, 3)
    assert (sp.systematic_gene_name, sp.cassette, sp.tag, sp.collection) == (
        "YJL034W",
        "NAT-Tef2-mCherry",
        "SP-mCherry",
        "TEF2pr-SP-mCherry",
    )
    assert _background(cherry, 3).name == w.SWAPPED_BACKGROUND
    cherry.close_lmdb()


def test_two_released_orfs_that_coincide_upper_cased_stop_the_build(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cls = w.ProteinAbundanceNop1prGfpWeill2018Dataset
    clash = [*ROWS, ROWS[2].model_copy(update={"orf": "YNL055C"})]
    monkeypatch.setattr(cls, "_read_release", lambda self: clash)
    monkeypatch.setattr(w, "check_release", lambda rows: None)
    monkeypatch.setattr(w, "verify_raw_files", lambda raw_dir, pins: None)
    (tmp_path / "raw").mkdir()
    (tmp_path / "raw" / w.TABLE_S1_FILENAME).write_bytes(b"placeholder")
    with pytest.raises(RuntimeError, match="coincide once upper-cased"):
        cls(root=str(tmp_path))


def test_accounting_refuses_a_record_count_off_the_numeric_cells() -> None:
    cls = w.ProteinAbundanceNativeprGfpWeill2018Dataset
    dataset = cls.__new__(cls)
    dataset.name = "protein_abundance_nativepr_gfp_weill2018"
    assert dataset._accounting(ROWS, 4).stored_records == 4
    with pytest.raises(RuntimeError, match="4 numeric cells but 5 records"):
        dataset._accounting(ROWS, 5)


# --------------------------------------------------------------------------- #
# The release reader
# --------------------------------------------------------------------------- #
def test_reader_parses_names_scores_and_not_available_cells() -> None:
    assert len(ROWS) == 6
    assert ROWS[1] == w.ReleaseRow(
        orf="YBR160W",
        gene="CDC28",
        tagging_type="SWAT",
        intensities={
            "nop1pr_gfp": 76.463623,
            "nativepr_gfp": 0.0,
            "tef2pr_mcherry": None,
        },
        vc_vn_intensity=None,
        localizations={
            "NOP1pr-GFP localization ": "cytosol",
            "TEF2pr-mCherry localization": "missing",
            "NATIVEpr-GFP localization": "ambiguous",
            "Tef2pr-VC and Cyto-VN localization": NA,
        },
    )
    assert w.stored_orf("YNL055c") == "YNL055C"


def test_reader_reads_the_two_sheets_of_a_workbook(tmp_path: Path) -> None:
    workbook = openpyxl.Workbook()
    legend = workbook.active
    assert legend is not None
    legend.title = w.LEGEND_SHEET
    for legend_row in _legend_rows():
        legend.append(legend_row)
    data = workbook.create_sheet(w.DATA_SHEET)
    for data_row in _data_rows():
        data.append(data_row)
    path = tmp_path / "table_s1.xlsx"
    workbook.save(path)
    assert w.read_release(path) == ROWS


def _with_cell(row: int, column: str, value: Any) -> list[tuple[Any, ...]]:
    data = [list(r) for r in _data_rows()]
    data[row][w.HEADER.index(column)] = value
    return [tuple(r) for r in data]


@pytest.mark.parametrize(
    ("data", "message"),
    [
        (_with_cell(1, "NOP1pr-GFP Intensity", "n.d."), "neither a number nor #N/A"),
        (_with_cell(1, "Tef2pr-mCherry intensity", True), "boolean cell"),
        (_with_cell(2, "Tagging type", "SWAT-XYZ"), "tagging type 'SWAT-XYZ'"),
        (_with_cell(3, "ORF", None), "row without an ORF"),
        (_with_cell(0, "FACS", "Facs"), "Data header is"),
    ],
)
def test_reader_refuses_what_the_release_does_not_write(
    data: list[tuple[Any, ...]], message: str
) -> None:
    with pytest.raises(w.ReleaseError, match=message):
        w.parse_release(_legend_rows(), data)


def test_reader_refuses_a_legend_that_no_longer_says_what_the_loader_relies_on() -> (
    None
):
    legend = _legend_rows()
    reworded = [
        (name, "Mean of GFP intensity")
        if name == "NATIVEpr-GFP intensity "
        else (name, text)
        for name, text in legend
    ]
    with pytest.raises(w.ReleaseError, match="legend row 'NATIVEpr-GFP intensity'"):
        w.parse_release(reworded, _data_rows())
    without_libraries = [legend[0], ("no library sentence", None), *legend[2:]]
    with pytest.raises(w.ReleaseError, match="no longer names the libraries"):
        w.parse_release(without_libraries, _data_rows())


def _release(n: int = w.N_STRAINS) -> list[w.ReleaseRow]:
    """A release of ``n`` rows with the pinned tagging-type and per-column counts."""
    rows: list[w.ReleaseRow] = []
    types = [t for t, count in w.N_TAGGING_TYPE.items() for _ in range(count)]
    for i in range(n):
        intensities: dict[str, float | None] = {}
        for lib in w.LIBRARIES:
            if i < lib.n_not_available:
                intensities[lib.key] = None
            elif i < lib.n_not_available + lib.n_zero:
                intensities[lib.key] = 0.0
            else:
                intensities[lib.key] = 1.0 + i
        rows.append(
            w.ReleaseRow(
                orf=f"Y{i}",
                gene=f"G{i}",
                tagging_type=types[i % len(types)],
                intensities=intensities,
                vc_vn_intensity=None if i >= w.N_VC_VN_NUMERIC else 2.0,
                localizations=dict.fromkeys(w.LOCALIZATION_COLUMNS, "cytosol"),
            )
        )
    return rows


def test_check_release_holds_the_pinned_counts() -> None:
    rows = _release()
    w.check_release(rows)
    with pytest.raises(w.ReleaseError, match="5456 strain rows, not 5457"):
        w.check_release(rows[:-1])
    retyped = [rows[0].model_copy(update={"tagging_type": "SWAT-SP"}), *rows[1:]]
    with pytest.raises(w.ReleaseError, match="tagging types"):
        w.check_release(retyped)
    last = rows[-1]
    emptied = last.model_copy(
        update={"intensities": {**last.intensities, "nativepr_gfp": None}}
    )
    with pytest.raises(w.ReleaseError, match=r"'NATIVEpr-GFP intensity': \(numeric"):
        w.check_release([*rows[:-1], emptied])
    negative = last.model_copy(
        update={"intensities": {**last.intensities, "nop1pr_gfp": -1.0}}
    )
    with pytest.raises(w.ReleaseError, match="a negative score"):
        w.check_release([*rows[:-1], negative])
    extra = last.model_copy(update={"vc_vn_intensity": 3.0})
    with pytest.raises(w.ReleaseError, match="5001 numeric split-Venus cells"):
        w.check_release([*rows[:-1], extra])


# --------------------------------------------------------------------------- #
# The deposit
# --------------------------------------------------------------------------- #
def _manifest(sha256: str, n_bytes: int) -> dict[str, Any]:
    return {
        "version": 1,
        "citation_key": w.CITATION_KEY,
        "doi": w.DOI,
        "title": "Genome-wide SWAp-Tag yeast libraries for proteome exploration",
        "files": [
            {
                "path": w.TABLE_S1_RAW_REL,
                "role": "si_data",
                "bytes": n_bytes,
                "sha256": sha256,
            }
        ],
    }


def test_download_links_the_mirror_file_and_refuses_a_bad_manifest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cls = w.ProteinAbundanceNop1prGfpWeill2018Dataset
    monkeypatch.setenv("DATA_ROOT", str(tmp_path))
    payload = b"table s1 bytes"
    digest = hashlib.sha256(payload).hexdigest()
    monkeypatch.setattr(w, "TABLE_S1_SHA256", digest)
    dataset = cls.__new__(cls)
    raw_dir = tmp_path / "store" / "raw"
    monkeypatch.setattr(cls, "raw_dir", property(lambda self: str(raw_dir)))
    with pytest.raises(RuntimeError, match="raw mirror manifest missing"):
        dataset.download()

    mirror = w.raw_mirror_dir()
    assert mirror == tmp_path / "torchcell-raw" / w.CITATION_KEY
    (mirror / "si").mkdir(parents=True)
    (mirror / "manifest.json").write_text(json.dumps(_manifest(digest, len(payload))))
    with pytest.raises(RuntimeError, match="missing from mirror"):
        dataset.download()
    (mirror / w.TABLE_S1_RAW_REL).write_bytes(payload)
    dataset.download()
    assert (raw_dir / w.TABLE_S1_FILENAME).read_bytes() == payload

    with pytest.raises(KeyError, match="not in the raw-mirror manifest"):
        w.manifest_sha256(w.load_manifest(), "si/si4.xlsx")
    monkeypatch.setattr(w, "TABLE_S1_SHA256", "f" * 64)
    with pytest.raises(ManifestPinMismatchError):
        dataset.download()


# --------------------------------------------------------------------------- #
# Sourcing audits (``--data``; skip when the mirrors are absent)
# --------------------------------------------------------------------------- #
def _data_root() -> Path | None:
    root = os.environ.get("DATA_ROOT")
    return None if root is None else Path(root)


def _library_root() -> Path | None:
    root = _data_root()
    if root is None:
        return None
    library = root / "torchcell-library"
    return library if (library / w.CITATION_KEY / w.PAPER_MD).exists() else None


def _table_s1() -> Path | None:
    root = _data_root()
    if root is None:
        return None
    path = root / w.RAW_DIR_REL / w.TABLE_S1_RAW_REL
    return path if path.exists() else None


@pytest.mark.data
@pytest.mark.skipif(_library_root() is None, reason="literature mirror not present")
def test_every_sourced_value_is_a_verbatim_quote_in_its_pinned_mirror() -> None:
    root = _library_root()
    assert root is not None
    assert len(w.SOURCED_VALUES) == 16
    for value in w.SOURCED_VALUES:
        payload = value.source_path(root).read_bytes()
        assert hashlib.sha256(payload).hexdigest() == value.provenance.sha256
        assert value.quote in payload.decode("utf-8"), value.value


@pytest.mark.data
@pytest.mark.skipif(_table_s1() is None, reason="raw mirror not present")
def test_the_deposited_release_reads_with_its_pinned_counts_and_named_strains() -> None:
    path = _table_s1()
    assert path is not None
    assert hashlib.sha256(path.read_bytes()).hexdigest() == w.TABLE_S1_SHA256
    rows = w.read_release(path)
    w.check_release(rows)
    assert [lib.n_numeric for lib in w.LIBRARIES] == [5455, 5300, 5171]
    by_orf = {row.orf: row for row in rows}
    assert len(by_orf) == 5457
    vps8 = by_orf["YAL002W"]
    assert (vps8.gene, vps8.tagging_type) == ("VPS8", "SWAT")
    assert vps8.intensities == {
        "nop1pr_gfp": 68.438324,
        "nativepr_gfp": 21.1227875,
        "tef2pr_mcherry": 49.843973,
    }
    assert vps8.vc_vn_intensity == 31.913239
    cdc28 = by_orf["YBR160W"]
    assert cdc28.intensities == {
        "nop1pr_gfp": 76.463623,
        "nativepr_gfp": 0.0,
        "tef2pr_mcherry": None,
    }
    assert cdc28.localizations["NATIVEpr-GFP localization"] == "missing"
    assert by_orf["YAL005C"].intensities["nativepr_gfp"] == 587.54333
    assert sorted(o for o in by_orf if w.stored_orf(o) != o) == [
        "YBR179c",
        "YDR470c",
        "YIL065c",
        "YNL055c",
        "YNL131w",
        "YOL026c",
        "YOR045w",
    ]
    assert {h.what: h.n_cells for h in w.held_out(rows)} == {
        "Tef2pr-VC and Cyto-VN intensity": 5000,
        "NOP1pr-GFP localization ": 5457,
        "TEF2pr-mCherry localization": 5457,
        "NATIVEpr-GFP localization": 5457,
        "Tef2pr-VC and Cyto-VN localization": 3252,
    }
