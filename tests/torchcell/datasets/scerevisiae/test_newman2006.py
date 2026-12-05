# tests/torchcell/datasets/scerevisiae/test_newman2006.py
# [[tests.torchcell.datasets.scerevisiae.test_newman2006]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/datasets/scerevisiae/test_newman2006.py
"""Newman 2006 GFP-library loader: Table S1 parsing, both datasets, and the release counts.

The synthetic tests build from six rows copied cell for cell from the pinned Table S1
(``si/si3.xls``), so they run without the mirror. The tests at the end read the real
file from ``$DATA_ROOT`` and are skipped where the mirror is absent; they hold the
released counts (4,159 rows, 4,978 abundances, 4,271 coefficients of variation).
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

import torchcell.datasets.scerevisiae.newman2006 as module
from torchcell.data import RawSha256MismatchError
from torchcell.datamodels.media import SD, YPD_LIQUID
from torchcell.datamodels.schema import (
    CoefficientOfVariationScale,
    ConcentrationUnit,
    MarkedAllelePerturbation,
    ProteinAbundanceExperiment,
    ProteinAbundanceExperimentReference,
    ProteinNoiseExperiment,
    ProteinNoiseExperimentReference,
)
from torchcell.datasets.scerevisiae.newman2006 import (
    ProteinAbundanceNewman2006Dataset,
    ProteinNoiseNewman2006Dataset,
    TableRow,
    abundance_record,
    build_ledger,
    derived_column_check,
    environment,
    noise_record,
    parse_table_s1,
    verify_build,
)
from torchcell.verification import runners, sourced
from torchcell.verification.report import FindingClass, Level, LevelResult
from torchcell.verification.sourced import ProvenanceGapReason

N = None
# Six rows of the pinned Table S1, every cell as released (None is an empty cell).
_ROWS: list[list[Any]] = [
    # no number in either medium
    ["YAL001C", "TFC3", N, N, N, N, N, N, N, N, N, N, N, N, N, N, N, N, N,
     "Abundance Low", "Failed QC/Abundance Low", N, N, N, N, N, N],
    # every cell
    ["YAL005C", "SSA1", N, 32395, 1125.6616635634748, 27461.5, 1076.0697649507845, N,
     0.8477079796264856, 0.04439645185063996, N, -0.23836072738773043,
     0.07555731744580918, N, 1, N, N, N, N, N, N, N, N, 25.1, 13.096602760306945,
     21.07, 9.466912106813336],
    # empty Name cell
    ["YAL061W", N, N, 47.5, 21.368468727127578, 129, 24.313874989408742, N,
     2.7157894736842105, 1.3246285007927494, N, 1.4413716470923064,
     0.7036756669217783, N, N, N, N, N, N, N, N, N, N, N, N, 24.335,
     7.566768946337611],
    # the Name cell is a number in the release (a spreadsheet date conversion)
    ["YKL134C", 37164, N, N, N, 58, 22.55660729531673, N, N, N, N, N, N, N, N, N, N,
     N, N, "Abundance Low", N, N, N, N, N, N, N],
    # a YEPD coefficient of variation of 0 with no abundance
    ["YOR045W", "TOM6", N, N, N, N, N, N, N, N, N, N, N, N, N, N, N, N, N,
     "Abundance Low", "Abundance Low", N, N, 0, 0, N, N],
    # YEPD abundance without a coefficient of variation; SD with both
    ["YPR190C", "RPC82", N, 143, 22.807650229761002, 80.5, 22.993650818669487, N,
     0.5629370629370629, 0.18416384625312815, N, -0.8289544586637726,
     0.4719750842380229, N, N, N, N, N, N, N, N, N, N, N, N, 17.51,
     -0.44798177057421285],
]  # fmt: skip


def _frame(rows: list[list[Any]] | None = None) -> pd.DataFrame:
    """The Table S1 sheet as ``read_excel(header=None)`` returns it."""
    title: list[Any] = [module.TITLE, *[N] * 26]
    blank: list[Any] = [N] * 27
    groups: list[Any] = [module.GROUP_HEADER.get(i) for i in range(27)]
    columns: list[Any] = [module.COLUMN_HEADER.get(i) for i in range(27)]
    return pd.DataFrame(
        [title, blank, groups, columns, *(_ROWS if rows is None else rows)],
        dtype=object,
    )


def _rows() -> list[TableRow]:
    return parse_table_s1(_frame())


def _by_orf() -> dict[str, TableRow]:
    return {row.orf: row for row in _rows()}


# --------------------------------------------------------------------------- #
# Parsing
# --------------------------------------------------------------------------- #
def test_rows_parse_in_order_with_released_cells() -> None:
    rows = _rows()
    assert [row.orf for row in rows] == [
        "YAL001C",
        "YAL005C",
        "YAL061W",
        "YKL134C",
        "YOR045W",
        "YPR190C",
    ]
    assert [row.row_index for row in rows] == [4, 5, 6, 7, 8, 9]
    ssa1 = rows[1]
    assert ssa1.cells["YEPD"].model_dump() == {
        "abundance": 32395.0,
        "abundance_error": 1125.6616635634748,
        "cv": 25.1,
        "dm": 13.096602760306945,
        "reason_absent": None,
    }
    assert ssa1.cells["SD"].model_dump() == {
        "abundance": 27461.5,
        "abundance_error": 1076.0697649507845,
        "cv": 21.07,
        "dm": 9.466912106813336,
        "reason_absent": None,
    }
    assert ssa1.ratio == 0.8477079796264856
    assert ssa1.log2_ratio == -0.23836072738773043
    tfc3 = rows[0]
    assert tfc3.cells["YEPD"].reason_absent == "Abundance Low"
    assert tfc3.cells["SD"].reason_absent == "Failed QC/Abundance Low"
    assert tfc3.cells["YEPD"].abundance is None and tfc3.ratio is None


def test_name_cell_is_kept_as_released() -> None:
    rows = _by_orf()
    assert rows["YAL061W"].name_cell is None
    assert rows["YAL061W"].gene_name == "YAL061W"
    assert rows["YKL134C"].name_cell == "37164"
    assert rows["YKL134C"].gene_name == "37164"
    assert rows["YAL005C"].gene_name == "SSA1"


def test_header_is_checked_exactly() -> None:
    frame = _frame()
    frame.iat[3, 23] = "CV YEPD"
    with pytest.raises(ValueError, match="Table S1 header row 3 is"):
        parse_table_s1(frame)
    frame = _frame()
    frame.iat[0, 0] = "Another table"
    with pytest.raises(ValueError, match="Table S1 title is 'Another table'"):
        parse_table_s1(frame)
    with pytest.raises(ValueError, match="Table S1 has 26 columns, expected 27"):
        parse_table_s1(_frame().iloc[:, :26])


def test_a_text_cell_in_a_numeric_column_and_a_missing_orf_are_refused() -> None:
    bad = [list(row) for row in _ROWS]
    bad[1][3] = "n/a"
    with pytest.raises(
        ValueError, match="Table S1 row 5 column 3: expected a number, got 'n/a'"
    ):
        parse_table_s1(_frame(bad))
    bad = [list(row) for row in _ROWS]
    bad[2][0] = N
    with pytest.raises(ValueError, match="Table S1 row 6 has no ORF"):
        parse_table_s1(_frame(bad))


def test_read_table_s1_reads_the_first_sheet_without_a_header(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: dict[str, Any] = {}

    def fake_read_excel(path: Any, **kwargs: Any) -> pd.DataFrame:
        seen["path"] = path
        seen["kwargs"] = kwargs
        return _frame()

    monkeypatch.setattr(pd, "read_excel", fake_read_excel)
    rows = module.read_table_s1("raw/si3.xls")
    assert len(rows) == 6
    assert seen == {
        "path": "raw/si3.xls",
        "kwargs": {"sheet_name": 0, "header": None, "engine": "xlrd"},
    }


# --------------------------------------------------------------------------- #
# Derived columns and the ledger
# --------------------------------------------------------------------------- #
def test_ratio_columns_are_reproduced_from_the_abundances() -> None:
    check = derived_column_check(_rows())
    assert check.n_rows_with_ratio == 3
    assert check.n_rows_with_both_abundances == 3
    assert check.max_abs_ratio_deviation == 0.0
    assert check.max_abs_ratio_error_deviation < 1e-12
    assert check.max_abs_log2_deviation < 1e-12
    assert check.max_abs_log2_error_deviation < 1e-12


def test_a_ratio_without_both_abundances_is_refused() -> None:
    bad = [list(row) for row in _ROWS]
    bad[3][8] = 1.5  # YKL134C has no YEPD abundance
    with pytest.raises(ValueError, match=r"row 7 \(YKL134C\) prints a ratio without"):
        derived_column_check(parse_table_s1(_frame(bad)))


def test_ledger_counts_every_kind_of_cell() -> None:
    ledger = build_ledger(_rows())
    assert ledger.model_dump() == {
        "n_source_rows": 6,
        "n_distinct_orfs": 6,
        "n_empty_name_cells": 1,
        "n_abundance": {"YEPD": 3, "SD": 4},
        "n_cv": {"YEPD": 2, "SD": 3},
        "n_cv_without_abundance": {"YEPD": 1, "SD": 0},
        "n_abundance_without_cv": {"YEPD": 2, "SD": 1},
        "reason_absent": {
            "YEPD": {"Abundance Low": 3},
            "SD": {"Abundance Low": 1, "Failed QC/Abundance Low": 1},
        },
        "n_rows_with_no_number": 1,
        "derived_columns": derived_column_check(_rows()).model_dump(),
        "not_loaded": module.TABLE_S2_NOT_LOADED,
    }


# --------------------------------------------------------------------------- #
# Records
# --------------------------------------------------------------------------- #
def test_genotype_is_a_c_terminal_gfp_fusion_keyed_on_the_released_orf() -> None:
    genotype = module.genotype(_by_orf()["YKL134C"])
    assert genotype.perturbations == [
        MarkedAllelePerturbation(
            systematic_gene_name="YKL134C",
            perturbed_gene_name="37164",
            gene_namespace="scerevisiae_s288c_sgd_systematic",
            collection="GFP library prepared by Huh et al.",
            cassette="HIS5 gene of Schizosaccharomyces pombe",
            tag="GFP",
            terminus="C",
            allele_effect="not_stated",
        )
    ]


def test_environments_are_the_library_media_at_thirty_degrees() -> None:
    ypd = environment("YEPD")
    assert ypd.media.components == YPD_LIQUID.components
    assert ypd.media.provenance[-1] == module.SOURCED_VALUES["yepd_recipe"]
    assert ypd.temperature is not None and ypd.temperature.value == 30.0
    assert ypd.duration_hours == 6.0
    sd = environment("SD")
    assert sd.duration_hours == 6.75
    assert sd.media.name == "SD+Leu+Met+Ura (Newman 2006)"
    assert sd.media.base_medium == "SD"
    assert sd.media.components[: len(SD.components)] == SD.components
    added = sd.media.components[len(SD.components) :]
    assert [
        (c.compound.name, c.role.value, c.concentration.value, c.concentration.unit)
        for c in added
        if c.concentration is not None
    ] == [
        ("L-leucine", "amino_acid", 0.1, ConcentrationUnit.g_per_l),
        ("L-methionine", "amino_acid", 0.02, ConcentrationUnit.g_per_l),
        ("uracil", "nucleobase", 0.02, ConcentrationUnit.g_per_l),
    ]


def test_abundance_record_carries_the_released_value_and_error() -> None:
    experiment, reference = abundance_record(_by_orf()["YAL005C"], "SD", "ds")
    assert isinstance(experiment, ProteinAbundanceExperiment)
    assert experiment.dataset_name == "ds"
    assert experiment.environment == environment("SD")
    phenotype = experiment.phenotype
    assert phenotype.protein_abundance == {"YAL005C": 27461.5}
    assert phenotype.protein_abundance_se == {"YAL005C": 1076.0697649507845}
    assert phenotype.n_replicates == {"YAL005C": 2}
    assert phenotype.measurement_type == (
        "gfp_fusion_flow_cytometry_autofluorescence_corrected_median_fluorescence_au"
    )
    assert isinstance(reference, ProteinAbundanceExperimentReference)
    assert reference.genome_reference.strain == "BY4741"
    assert reference.environment_reference == environment("SD")
    assert reference.phenotype_reference.protein_abundance == {"YAL005C": 0.0}
    assert reference.phenotype_reference.protein_abundance_se is None
    assert reference.phenotype_reference.n_replicates == {"YAL005C": 1}


def test_noise_record_carries_cv_dm_and_typed_gaps() -> None:
    experiment, reference = noise_record(_by_orf()["YPR190C"], "SD", "ds")
    assert isinstance(experiment, ProteinNoiseExperiment)
    phenotype = experiment.phenotype
    assert phenotype.protein_noise_cv == {"YPR190C": 17.51}
    assert phenotype.cv_distance_to_median == {"YPR190C": -0.44798177057421285}
    assert phenotype.cv_scale is CoefficientOfVariationScale.percent
    assert phenotype.n_replicates == {"YPR190C": 2}
    assert phenotype.measurement_type == "gfp_fusion_flow_cytometry_fsc_ssc_gated_cv"
    assert phenotype.protein_noise_cv_se is None
    assert [(g.field, g.reason, g.keys) for g in phenotype.provenance_gaps] == [
        ("protein_noise_cv_se", ProvenanceGapReason.not_reported_by_primary, [])
    ]
    assert isinstance(reference, ProteinNoiseExperimentReference)
    ref = reference.phenotype_reference
    assert ref.protein_noise_cv == {} and ref.n_replicates == {}
    assert [(g.field, g.reason, g.keys) for g in ref.provenance_gaps] == [
        ("protein_noise_cv", ProvenanceGapReason.not_reported_by_primary, ["YPR190C"])
    ]


def test_a_released_cv_of_zero_without_an_abundance_is_a_noise_record() -> None:
    row = _by_orf()["YOR045W"]
    experiment, _ = noise_record(row, "YEPD", "ds")
    assert experiment.phenotype.protein_noise_cv == {"YOR045W": 0.0}
    assert experiment.phenotype.cv_distance_to_median == {"YOR045W": 0.0}
    with pytest.raises(ValueError, match=r"row 8 \(YOR045W\) has no YEPD abundance"):
        abundance_record(row, "YEPD", "ds")
    with pytest.raises(ValueError, match=r"row 8 \(YOR045W\) has no SD CV"):
        noise_record(row, "SD", "ds")


def test_publication_names_the_article() -> None:
    publication = module.publication()
    assert publication.doi == "10.1038/nature04785"
    assert publication.pubmed_id == "16699522"


# --------------------------------------------------------------------------- #
# Builds from the six-row sheet
# --------------------------------------------------------------------------- #
@pytest.fixture
def six_rows(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(module, "read_table_s1", lambda path: _rows())


def _root(tmp_path: Path, name: str) -> Path:
    root = tmp_path / name
    (root / "raw").mkdir(parents=True)
    (root / "raw" / module.S1_FILENAME).write_bytes(b"stand-in for Table S1")
    return root


def test_abundance_build_stores_one_record_per_released_abundance(
    tmp_path: Path, six_rows: None
) -> None:
    dataset = ProteinAbundanceNewman2006Dataset(root=str(_root(tmp_path, "abundance")))
    assert len(dataset) == 7
    stored = [
        (
            d["experiment"]["genotype"]["perturbations"][0]["systematic_gene_name"],
            d["experiment"]["environment"]["media"]["base_medium"],
            d["experiment"]["phenotype"]["protein_abundance"],
        )
        for d in (dataset[i] for i in range(7))
    ]
    assert stored == [
        ("YAL005C", "YPD", {"YAL005C": 32395.0}),
        ("YAL005C", "SD", {"YAL005C": 27461.5}),
        ("YAL061W", "YPD", {"YAL061W": 47.5}),
        ("YAL061W", "SD", {"YAL061W": 129.0}),
        ("YKL134C", "SD", {"YKL134C": 58.0}),
        ("YPR190C", "YPD", {"YPR190C": 143.0}),
        ("YPR190C", "SD", {"YPR190C": 80.5}),
    ]
    assert dataset[0]["experiment"]["experiment_type"] == "protein_abundance"
    assert dataset[0]["reference"]["phenotype_reference"]["protein_abundance"] == {
        "YAL005C": 0.0
    }
    assert dataset.experiment_class is ProteinAbundanceExperiment
    assert dataset.reference_class is ProteinAbundanceExperimentReference
    assert dataset.raw_file_names == ["si3.xls"]
    assert dataset.organism.value == "scerevisiae"
    assert dataset.preprocess_raw("x") == "x"
    ledger = json.loads(
        (tmp_path / "abundance/preprocess/build_ledger.json").read_text()
    )
    assert ledger["n_abundance"] == {"YEPD": 3, "SD": 4}
    sourced = json.loads(
        (tmp_path / "abundance/preprocess/sourced_values.json").read_text()
    )
    assert sorted(sourced) == sorted(module.SOURCED_VALUES)
    assert sourced["cv_n_measurements"]["value"] == 2


def test_noise_build_stores_one_record_per_released_cv(
    tmp_path: Path, six_rows: None
) -> None:
    dataset = ProteinNoiseNewman2006Dataset(root=str(_root(tmp_path, "noise")))
    assert len(dataset) == 5
    stored = [
        (
            d["experiment"]["environment"]["media"]["base_medium"],
            d["experiment"]["phenotype"]["protein_noise_cv"],
            d["experiment"]["phenotype"]["cv_distance_to_median"],
        )
        for d in (dataset[i] for i in range(5))
    ]
    assert stored == [
        ("YPD", {"YAL005C": 25.1}, {"YAL005C": 13.096602760306945}),
        ("SD", {"YAL005C": 21.07}, {"YAL005C": 9.466912106813336}),
        ("SD", {"YAL061W": 24.335}, {"YAL061W": 7.566768946337611}),
        ("YPD", {"YOR045W": 0.0}, {"YOR045W": 0.0}),
        ("SD", {"YPR190C": 17.51}, {"YPR190C": -0.44798177057421285}),
    ]
    assert dataset[0]["experiment"]["experiment_type"] == "protein_noise"
    assert dataset[0]["reference"]["phenotype_reference"]["protein_noise_cv"] == {}
    assert dataset.experiment_class is ProteinNoiseExperiment
    assert dataset.reference_class is ProteinNoiseExperimentReference
    # the shared base leaves the record rule to its subclasses
    row = _by_orf()["YAL005C"]
    with pytest.raises(NotImplementedError):
        module._Newman2006Base._has_record(dataset, row.cells["YEPD"])
    with pytest.raises(NotImplementedError):
        module._Newman2006Base.create_experiment(dataset, row, "YEPD")


def test_a_raw_file_off_the_pin_is_refused_at_build_time(off_pin_raw: Any) -> None:
    staged = off_pin_raw(module, [module.S1_FILENAME])
    raw = staged.root / "raw" / module.S1_FILENAME
    with pytest.raises(RawSha256MismatchError) as excinfo:
        ProteinAbundanceNewman2006Dataset(root=str(staged.root))
    assert str(excinfo.value) == (
        f"sha256 mismatch for {raw}: expected "
        "8bbda9e9b7779273d6ad49c5e849f66fd3bfd6afce15aa530accd1e5713e14ab, "
        f"observed {staged.observed}"
    )
    assert not (staged.root / "preprocess").exists()


# --------------------------------------------------------------------------- #
# Retrieval from the raw mirror
# --------------------------------------------------------------------------- #
def test_download_without_a_mirror_names_the_deposit_script(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DATA_ROOT", str(tmp_path / "data_root"))
    with pytest.raises(FileNotFoundError, match="newman2006_deposit_raw.py"):
        ProteinNoiseNewman2006Dataset(root=str(tmp_path / "noise"))


def test_download_refuses_a_mirror_file_off_the_pin_and_links_one_on_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, six_rows: None
) -> None:
    data_root = tmp_path / "data_root"
    monkeypatch.setenv("DATA_ROOT", str(data_root))
    mirror = module.raw_mirror_dir() / module.S1_RELPATH
    assert mirror == (
        data_root / "torchcell-raw/newmanSinglecellProteomicAnalysis2006/si/si3.xls"
    )
    mirror.parent.mkdir(parents=True)
    mirror.write_bytes(b"not the release")
    with pytest.raises(RawSha256MismatchError):
        ProteinNoiseNewman2006Dataset(root=str(tmp_path / "refused"))
    observed = hashlib.sha256(b"not the release").hexdigest()
    monkeypatch.setattr(module, "S1_SHA256", observed)
    dataset = ProteinNoiseNewman2006Dataset(root=str(tmp_path / "linked"))
    link = tmp_path / "linked/raw/si3.xls"
    assert link.is_symlink() and os.readlink(link) == str(mirror)
    assert len(dataset) == 5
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

        def __getitem__(self, index: int) -> str:
            return f"record {index}"

    monkeypatch.setenv("DATA_ROOT", str(tmp_path))
    monkeypatch.setattr(module, "ProteinAbundanceNewman2006Dataset", _Fake)
    monkeypatch.setattr(module, "ProteinNoiseNewman2006Dataset", _Fake)
    module.main()
    assert built == [
        f"{tmp_path}/data/torchcell/protein_abundance_newman2006",
        f"{tmp_path}/data/torchcell/protein_noise_newman2006",
    ]
    assert capsys.readouterr().out.count("_Fake: len = 3") == 2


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
    assert ledger.n_source_rows == 4159
    assert ledger.n_distinct_orfs == 4159
    assert ledger.n_empty_name_cells == 731
    assert ledger.n_abundance == {"YEPD": 2528, "SD": 2450}
    assert ledger.n_cv == {"YEPD": 2213, "SD": 2058}
    assert ledger.n_cv_without_abundance == {"YEPD": 1, "SD": 22}
    assert ledger.n_abundance_without_cv == {"YEPD": 316, "SD": 414}
    assert ledger.reason_absent == {
        "YEPD": {
            "Abundance Low": 1542,
            "Failed QC": 61,
            "Failed QC/Abundance Low": 24,
            "No Measurement": 4,
        },
        "SD": {
            "Abundance Low": 1568,
            "Failed QC": 65,
            "Failed QC/Abundance Low": 63,
            "No Measurement": 13,
        },
    }
    assert ledger.n_rows_with_no_number == 1376
    # every cell is a number or a reason, never both and never neither
    for medium in module.MEDIA:
        assert (
            ledger.n_abundance[medium] + sum(ledger.reason_absent[medium].values())
            == 4159
        )
    derived = ledger.derived_columns
    assert derived.n_rows_with_ratio == derived.n_rows_with_both_abundances == 2215
    assert derived.max_abs_ratio_deviation < 1e-12
    assert derived.max_abs_ratio_error_deviation < 1e-12
    assert derived.max_abs_log2_deviation < 1e-12
    assert derived.max_abs_log2_error_deviation < 1e-12


def test_released_named_rows_match_the_paper(released_rows: list[TableRow]) -> None:
    by_orf = {row.orf: row for row in released_rows}
    assert released_rows[0].orf == "YAL001C" and released_rows[-1].orf == "YPR191W"
    assert by_orf["YAL005C"].model_dump() == _by_orf()["YAL005C"].model_dump() | {
        "row_index": 6
    }
    assert by_orf["YKL134C"].name_cell == "37164"
    assert by_orf["YOR045W"].cells["YEPD"].cv == 0.0
    # Figure 2 legend abundances: Tef2 30,700; Rps25A 6,132; Atp4 1,276; His4 2,090.
    # The table prints 30699.5, 6131.5, 1275.5 and 2089.0, so the rows are not shifted.
    names = {row.name_cell: row for row in released_rows if row.name_cell}
    assert {
        name: names[name].cells["YEPD"].abundance
        for name in ("TEF2", "RPS25A", "ATP4", "HIS4")
    } == {"TEF2": 30699.5, "RPS25A": 6131.5, "ATP4": 1275.5, "HIS4": 2089.0}
    assert (names["TEF2"].orf, names["HIS4"].orf) == ("YBR118W", "YCL030C")
    # Figure 2a contrasts a quiet and a noisy protein of similar abundance.
    assert names["RPL35A"].cells["YEPD"].cv == 11.62
    assert names["NOP8"].cells["YEPD"].cv == 43.705


def test_every_record_of_the_release_validates(released_rows: list[TableRow]) -> None:
    abundance_keys: list[str] = []
    noise_keys: list[str] = []
    for row in released_rows:
        for medium in module.MEDIA:
            cells = row.cells[medium]
            if cells.abundance is not None:
                experiment, _ = abundance_record(row, medium, "ds")
                assert experiment.phenotype.protein_abundance == {
                    row.orf: cells.abundance
                }
                abundance_keys.append(row.orf)
            if cells.cv is not None:
                noise, _ = noise_record(row, medium, "ds")
                assert noise.phenotype.protein_noise_cv == {row.orf: cells.cv}
                noise_keys.append(row.orf)
    assert (len(abundance_keys), len(noise_keys)) == (4978, 4271)
    # strains quantified in at least one medium, and in both
    assert len(set(abundance_keys)) == 2763
    assert len(abundance_keys) - len(set(abundance_keys)) == 2215


def test_every_sourced_quote_is_verbatim_in_the_mirrored_ocr() -> None:
    texts = {
        module.PAPER_MD: (module.PAPER_MD_SHA256, ("paper.md",)),
        module.SI_NOTES_MD: (module.SI_NOTES_MD_SHA256, ("si", "si2.md")),
    }
    loaded: dict[str, str] = {}
    for uri, (sha, parts) in texts.items():
        path = _mirror_file("torchcell-library", module.CITATION_KEY, *parts)
        data = path.read_bytes()
        assert hashlib.sha256(data).hexdigest() == sha
        loaded[uri] = data.decode("utf-8")
    for key, value in module.SOURCED_VALUES.items():
        assert value.provenance.sha256 == texts[value.provenance.source_uri][0]
        assert value.quote in loaded[value.provenance.source_uri], key


# --------------------------------------------------------------------------- #
# The L0-L4 gate (``verify_build``) on stores built from the six-row sheet
# --------------------------------------------------------------------------- #
_STAND_IN_SHA256 = hashlib.sha256(b"stand-in for Table S1").hexdigest()
_SIX_ROW_COUNTS = {"protein_abundance_newman2006": 7, "protein_noise_newman2006": 5}
_DATASETS: dict[str, type[Any]] = {
    "protein_abundance_newman2006": ProteinAbundanceNewman2006Dataset,
    "protein_noise_newman2006": ProteinNoiseNewman2006Dataset,
}


def _ok(sv: Any, library_root: Any) -> LevelResult:
    return LevelResult(level=Level.L3, name="quote", passed=True, message="ok")


@pytest.fixture
def gate(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Stand-ins for what the gate reads off the data root; returns the roots asked."""
    asked: list[str] = []

    def sgd(data_root: str) -> set[str]:
        asked.append(data_root)
        return {"YAL005C", "YAL061W", "YKL134C", "YOR045W"}

    monkeypatch.setattr(runners, "_sgd_gene_set", sgd)
    monkeypatch.setattr(sourced, "audit_sourced_value", _ok)
    return asked


def _built(tmp_path: Path, name: str) -> str:
    root = _root(tmp_path, name)
    _DATASETS[name](root=str(root))
    return str(root)


@pytest.mark.parametrize("name", sorted(_SIX_ROW_COUNTS))
def test_verify_build_passes_a_store_that_is_its_released_cells(
    name: str,
    tmp_path: Path,
    six_rows: None,
    gate: list[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(module, "S1_SHA256", _STAND_IN_SHA256)
    monkeypatch.setitem(
        module.STORES,
        name,
        module.STORES[name].model_copy(
            update={"expected_records": _SIX_ROW_COUNTS[name]}
        ),
    )
    report = verify_build(_built(tmp_path, name), data_root=str(tmp_path))
    assert gate == [str(tmp_path)]
    assert report.dataset_name == name
    assert report.provenance.source_uri == module.S1_SOURCE_URL
    by_name = {result.name: result for result in report.results}
    middle = [
        "stored_equals_released_cells",
        "one_record_per_released_cell",
        "build_ledger_matches_release",
        "raw_file_on_pin",
        "values_match_table_s1",
        "experiment_type_consistent",
        "measurement_type_consistent",
        "n_replicates_is_the_sourced_two",
    ]
    own = ["cv_scale_is_percent"] if name == "protein_noise_newman2006" else []
    tail = [
        "reference_matches_record",
        "sourced_quotes_verbatim",
        "gene_containment_sgd",
    ]
    assert [r.name for r in report.results][2:] == middle + own + tail
    assert [r.level for r in report.results][:2] == [Level.L0, Level.L1]
    # YPR190C is outside the stand-in genome set: a finding, and the store still passes
    containment = by_name["gene_containment_sgd"]
    assert containment.passed is False
    assert containment.details["outside"] == ["YPR190C"]
    assert containment.finding_class is FindingClass.report
    assert all(r.passed for r in report.results if r is not containment)
    assert report.passed is True
    n = _SIX_ROW_COUNTS[name]
    assert by_name["stored_equals_released_cells"].message.startswith(
        f"{n} stored records for {n} Table S1 cells"
    )
    assert by_name["stored_equals_released_cells"].details == {"n_source_rows": 6}


def test_verify_build_fails_a_six_row_store_against_the_release_pins(
    tmp_path: Path, six_rows: None, gate: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Unpatched, the count is 7 of 4,978 and the stand-in raw file is off the pin."""
    monkeypatch.setenv("DATA_ROOT", str(tmp_path))
    report = verify_build(_built(tmp_path, "protein_abundance_newman2006"))
    assert gate == [str(tmp_path)]
    failed = {r.name for r in report.gate_results if not r.passed}
    assert failed == {"count", "raw_file_on_pin"}
    assert report.passed is False


def test_a_root_of_neither_store_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="is not a Newman 2006 store"):
        verify_build(str(tmp_path / "proteome_messner2021"), data_root=str(tmp_path))
    name, spec = module.store_spec("/x/protein_noise_newman2006/")
    assert (name, spec.label_key) == ("protein_noise_newman2006", "protein_noise_cv")


def _records(name: str) -> list[dict[str, Any]]:
    """The six-row records of a store as plain dicts, without an LMDB."""
    out = []
    for row in _rows():
        for medium in module.MEDIA:
            cells = row.cells[medium]
            experiment: Any
            reference: Any
            if name == "protein_abundance_newman2006":
                if cells.abundance is None:
                    continue
                experiment, reference = abundance_record(row, medium, name)
            else:
                if cells.cv is None:
                    continue
                experiment, reference = noise_record(row, medium, name)
            out.append(
                {
                    "experiment": experiment.model_dump(),
                    "reference": reference.model_dump(),
                }
            )
    return out


def test_released_values_are_keyed_by_orf_and_stored_base_medium() -> None:
    abundance = module.released_values(_rows(), "protein_abundance")
    noise = module.released_values(_rows(), "protein_noise_cv")
    assert len(abundance) == 7 and len(noise) == 5
    assert abundance[("YAL005C", "YPD")] == (32395.0, 1125.6616635634748)
    assert noise[("YOR045W", "YPD")] == (0.0, 0.0)
    assert ("YOR045W", "YPD") not in abundance
    assert [module.record_key(r) for r in _records("protein_noise_newman2006")] == list(
        noise
    )


def test_a_released_number_without_its_companion_is_refused() -> None:
    row = _by_orf()["YAL005C"]
    cells = row.cells["YEPD"].model_copy(update={"dm": None})
    broken = row.model_copy(update={"cells": row.cells | {"YEPD": cells}})
    with pytest.raises(ValueError, match="YAL005C.*YEPD.*without its companion"):
        module.released_values([broken], "protein_noise_cv")


def test_key_rule_names_duplicated_missing_and_unreleased_records() -> None:
    records = _records("protein_abundance_newman2006")
    released = module.released_values(_rows(), "protein_abundance")
    assert module.check_keys(records, released).passed is True
    fewer = dict(released)
    del fewer[("YAL005C", "YPD")]
    result = module.check_keys(
        [*records[1:], records[1]], fewer | {("Q", "SD"): (1.0, 1.0)}
    )
    assert result.passed is False
    assert result.details == {
        "duplicated": [("YAL005C", "SD")],
        "missing": [("Q", "SD")],
        "unreleased": [],
    }
    assert module.check_keys(records, fewer).details["unreleased"] == [
        ("YAL005C", "YPD")
    ]


@pytest.mark.parametrize(
    ("name", "label_key", "field"),
    [
        ("protein_abundance_newman2006", "protein_abundance", "protein_abundance"),
        ("protein_abundance_newman2006", "protein_abundance", "protein_abundance_se"),
        ("protein_noise_newman2006", "protein_noise_cv", "protein_noise_cv"),
        ("protein_noise_newman2006", "protein_noise_cv", "cv_distance_to_median"),
    ],
)
def test_value_rule_catches_one_changed_number(
    name: str, label_key: str, field: str
) -> None:
    records = _records(name)
    released = module.released_values(_rows(), label_key)
    assert module.check_values(records, released, label_key).passed is True
    orf, medium = module.record_key(records[1])
    records[1]["experiment"]["phenotype"][field] = {orf: 1e-3}
    result = module.check_values(records, released, label_key)
    assert result.passed is False
    assert result.details == {"wrong": [[orf, medium]]}
    # a record whose cell the release does not carry is wrong too
    records = _records(name)
    del released[(orf, medium)]
    assert module.check_values(records[:1], released, label_key).passed is True
    assert module.check_values(records[1:2], released, label_key).passed is False


def _failed(name: str, records: list[dict[str, Any]]) -> list[str]:
    results = module.check_conventions(records, module.STORES[name])
    return [r.name for r in results if not r.passed]


def test_convention_rules_hold_and_each_breaks_on_its_own_field() -> None:
    for name in sorted(_SIX_ROW_COUNTS):
        assert _failed(name, _records(name)) == []

    abundance = _records("protein_abundance_newman2006")
    abundance[0]["reference"]["phenotype_reference"]["protein_abundance"] = {"Q": 0.0}
    assert _failed("protein_abundance_newman2006", abundance) == [
        "reference_matches_record"
    ]
    abundance = _records("protein_abundance_newman2006")
    abundance[0]["experiment"]["phenotype"]["n_replicates"] = {"YAL005C": 3}
    abundance[1]["experiment"]["phenotype"]["measurement_type"] = "other"
    assert _failed("protein_abundance_newman2006", abundance) == [
        "measurement_type_consistent",
        "n_replicates_is_the_sourced_two",
    ]
    noise = _records("protein_noise_newman2006")
    noise[0]["experiment"]["experiment_type"] = "protein_abundance"
    noise[0]["experiment"]["phenotype"]["cv_scale"] = "fraction"
    noise[1]["reference"]["phenotype_reference"]["provenance_gaps"][0]["keys"] = ["Q"]
    assert _failed("protein_noise_newman2006", noise) == [
        "experiment_type_consistent",
        "cv_scale_is_percent",
        "reference_matches_record",
    ]
    noise = _records("protein_noise_newman2006")
    noise[2]["reference"]["phenotype_reference"]["protein_noise_cv"] = {"YAL061W": 1.0}
    assert _failed("protein_noise_newman2006", noise) == ["reference_matches_record"]


def test_sourced_rule_reports_each_quote_that_left_the_mirror(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: list[str] = []

    def audit(sv: Any, library_root: Any) -> LevelResult:
        seen.append(library_root)
        return LevelResult(
            level=Level.L3,
            name="quote",
            passed=len(seen) != 2,
            message="",
            details={"n": len(seen)},
        )

    monkeypatch.setattr(sourced, "audit_sourced_value", audit)
    result = module.check_sourced("/lib")
    n = len(module.SOURCED_VALUES)
    assert seen == ["/lib"] * n
    assert result.passed is False
    assert result.message == f"{n - 1}/{n} quotes verbatim in the mirror"
    assert result.details == {"failed": [{"n": 2}]}


def test_registry_entries_point_at_this_module_and_the_released_counts() -> None:
    for name, spec in module.STORES.items():
        entry = runners.PROTEIN_DATASETS[name]
        assert entry["verify_build_module"] == module.__name__
        assert entry["expected_count"] == spec.expected_records
        assert entry["root"] == f"data/torchcell/{name}"
        assert entry["provenance"].sha256 == module.S1_SHA256
        assert entry["provenance"].source_uri == module.S1_SOURCE_URL
        assert entry["provenance"].citation_key == module.CITATION_KEY
    assert {n: s.expected_records for n, s in module.STORES.items()} == {
        "protein_abundance_newman2006": 4978,
        "protein_noise_newman2006": 4271,
    }


def test_the_released_table_holds_the_pinned_record_counts(
    released_rows: list[TableRow],
) -> None:
    for spec in module.STORES.values():
        assert (
            len(module.released_values(released_rows, spec.label_key))
            == spec.expected_records
        )
