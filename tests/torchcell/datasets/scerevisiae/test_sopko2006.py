# tests/torchcell/datasets/scerevisiae/test_sopko2006
# [[tests.torchcell.datasets.scerevisiae.test_sopko2006]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/datasets/scerevisiae/test_sopko2006
"""Sopko 2006 overexpression toxicity loader.

The synthetic tests build a tiny store from fake workbooks served through
``xlrd.open_workbook`` and assert the stored records, the reference, the ledger and
every refusal exactly. ``test_the_pinned_release_counts_and_named_rows`` (``data``)
reads the mirrored workbooks: 769 Table S6 rows and 768 Table S9 rows are 1537
records with nothing dropped, 184 Table S7 rows and 120 Table S8 rows are counted and
not stored, and every sourced quote is a verbatim substring of its pinned artifact.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any, cast

import pytest
import xlrd

from torchcell.data import Organism, RawSha256MismatchError
from torchcell.datamodels.schema import (
    AssayType,
    ConcentrationUnit,
    EnvironmentResponseExperiment,
    EnvironmentResponseExperimentReference,
    EnvironmentResponsePhenotype,
    GeneAdditionPerturbation,
    Genotype,
    Localization,
    MeasurementType,
    ResponseCategory,
)
from torchcell.datasets.scerevisiae import sopko2006 as m
from torchcell.verification.sourced import (
    ProvenanceGap,
    ProvenanceGapReason,
    SourcedValue,
)

Dataset = m.OverexpressionToxicitySopko2006Dataset

#: A sheet is a list of rows; a row is a list of cell values.
Rows = list[list[Any]]

_S6_HEAD: Rows = [
    ["Table S6 -769 Toxic Genes ", "", ""],
    ["Systematic Name", "Standard Name", "Toxic upon oe"],
]
#: (systematic, standard, score) below the Table S6 header, and each row's fill.
_S6_ROWS: Rows = [
    ["YBL003C", "HTA2", 1.0],
    [" YLR054C ", "YLR054C", 3.0],
    ["YLR054C", " OSW2 ", 3.0],
    ["YOR170W", "YOR170W", 3.5],
    ["YGR109W-A", "YGR109W-A", 4.0],
    ["YLR403W", "SFP1", 1.0],
]
_S6_FILLS = [64, 64, 64, 42, 47, 64]

_S7: Rows = [
    ["Table S7"],
    [""],
    ["H = high"],
    ["M = medium"],
    ["L=low"],
    [""],
    ["Systematic Name"],
    ["YAL030W"],
    ["YPR171W"],
    ["YBL003C"],
]
_S8: Rows = [["Table S8"], [""], ["Systematic Name"], ["YLR228C"], ["YDR497C"]]

_S9_HEAD: Rows = [
    ["Table S9 - Overexpression versus deletion phenotypes", "", ""],
    ["S-name", "Name", "Toxicity Score 1=dead"],
]
_S9_ROWS: Rows = [
    ["YBL003C", "HTA2", 1.0],
    ["YLR054C", "YLR054C", 1.0],
    ["YOR170W", "YOR170W", 3.0],
    ["YGR032W", "GSC2", 2.0],
    ["YGR032W", "GSC2", 2.0],
    ["YGR109W-A", "YGR109W-A", 4.0],
]


class _Background:
    def __init__(self, index: int) -> None:
        self.pattern_colour_index = index


class _Xf:
    def __init__(self, index: int) -> None:
        self.background = _Background(index)


class FakeSheet:
    """The members of ``xlrd.sheet.Sheet`` the loader reads."""

    def __init__(self, rows: Rows, header_rows: int = 0) -> None:
        """Hold the rows; ``header_rows`` offsets the fill lookup."""
        self.rows = rows
        self.nrows = len(rows)
        self.header_rows = header_rows

    def cell_value(self, r: int, c: int) -> Any:
        """One cell's value; a cell past the row's end is empty."""
        row = self.rows[r]
        return row[c] if c < len(row) else ""

    def cell_xf_index(self, r: int, c: int) -> int:
        """The format index of a standard-name cell: its row below the header."""
        assert c == 1
        return r - self.header_rows


class FakeBook:
    """A workbook of named sheets; ``xf_list[i]`` is data row ``i``'s fill."""

    def __init__(
        self, sheets: list[tuple[str, FakeSheet]], fills: list[int] | None = None
    ) -> None:
        """Hold the sheets and one format per Table S6 data row."""
        self.sheets = sheets
        self.xf_list = [_Xf(index) for index in fills or []]

    def sheet_by_index(self, i: int) -> FakeSheet:
        """The sheet at position ``i``."""
        return self.sheets[i][1]

    def sheet_names(self) -> list[str]:
        """The sheet names, in order."""
        return [name for name, _ in self.sheets]


BOOKS: dict[str, FakeBook] = {}


@pytest.fixture
def fake_xlrd(monkeypatch: pytest.MonkeyPatch) -> None:
    """``xlrd.open_workbook`` serves the registered fake books by resolved path."""
    BOOKS.clear()

    def open_workbook(path: str, formatting_info: bool = False) -> FakeBook:
        assert formatting_info is True
        return BOOKS[str(Path(path).resolve())]

    monkeypatch.setattr(xlrd, "open_workbook", open_workbook)


def _si2(
    path: Path,
    rows: Rows | None = None,
    fills: list[int] | None = None,
    *,
    names: list[str] | None = None,
    s7: Rows | None = None,
) -> str:
    """Register a fake ``si2.xls`` (Tables S6, S7, S8) at ``path``."""
    body = _S6_ROWS if rows is None else rows
    sheets = [
        FakeSheet(_S6_HEAD + body, header_rows=len(_S6_HEAD)),
        FakeSheet(_S7 if s7 is None else s7),
        FakeSheet(_S8),
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"xls placeholder")
    BOOKS[str(path.resolve())] = FakeBook(
        list(zip(names or m.SI2_SHEETS, sheets, strict=True)),
        _S6_FILLS if fills is None else fills,
    )
    return str(path)


def _si3(path: Path, rows: Rows | None = None, head: Rows | None = None) -> str:
    """Register a fake ``si3.xls`` (Table S9) at ``path``."""
    sheet = FakeSheet((head or _S9_HEAD) + (_S9_ROWS if rows is None else rows))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"xls placeholder")
    BOOKS[str(path.resolve())] = FakeBook([(m.SI3_SHEETS[0], sheet)])
    return str(path)


@pytest.fixture
def built(tmp_path: Path, fake_xlrd: None) -> Dataset:
    """A tiny end-to-end build over the two synthetic workbooks."""
    _si2(tmp_path / "raw" / m.TABLE_S6_FILENAME)
    _si3(tmp_path / "raw" / m.TABLE_S9_FILENAME)
    return Dataset(root=str(tmp_path))


def _bare() -> Dataset:
    return Dataset.__new__(Dataset)


def _stored(dataset: Dataset, i: int) -> dict[str, Any]:
    return cast(dict[str, Any], dataset[i]["experiment"])


# ---- parsing ---------------------------------------------------------------------- #
def test_read_score_table_keeps_every_row_with_its_mark(
    tmp_path: Path, fake_xlrd: None
) -> None:
    rows = m.read_score_table(_si2(tmp_path / "si2.xls"), m.TABLE_S6)
    assert [
        (r.table, r.sheet_row, r.systematic_name, r.standard_name, r.score, r.mark)
        for r in rows
    ] == [
        ("Table S6", 3, "YBL003C", "HTA2", 1.0, None),
        ("Table S6", 4, "YLR054C", "YLR054C", 3.0, None),
        ("Table S6", 5, "YLR054C", "OSW2", 3.0, None),
        ("Table S6", 6, "YOR170W", "YOR170W", 3.5, "dubious ORF"),
        ("Table S6", 7, "YGR109W-A", "YGR109W-A", 4.0, "Ty element"),
        ("Table S6", 8, "YLR403W", "SFP1", 1.0, None),
    ]
    s9 = m.read_score_table(_si3(tmp_path / "si3.xls"), m.TABLE_S9)
    assert [(r.sheet_row, r.systematic_name, r.score, r.mark) for r in s9] == [
        (3, "YBL003C", 1.0, None),
        (4, "YLR054C", 1.0, None),
        (5, "YOR170W", 3.0, None),
        (6, "YGR032W", 2.0, None),
        (7, "YGR032W", 2.0, None),
        (8, "YGR109W-A", 4.0, None),
    ]


def test_count_unstored_rows_counts_the_strain_rows(
    tmp_path: Path, fake_xlrd: None
) -> None:
    assert m.count_unstored_rows(_si2(tmp_path / "si2.xls")) == {
        "Table S7": 3,
        "Table S8": 2,
    }


def test_unexpected_sheet_names_refuse(tmp_path: Path, fake_xlrd: None) -> None:
    path = _si2(tmp_path / "si2.xls", names=["a", "b", "c"])
    with pytest.raises(m.TableFormatError) as info:
        m.read_score_table(path, m.TABLE_S6)
    assert str(info.value) == "si2.xls sheets ['a', 'b', 'c']"


def test_an_unexpected_header_refuses(tmp_path: Path, fake_xlrd: None) -> None:
    head = [["title", "", ""], ["S-name", "Name", "Score"]]
    path = _si3(tmp_path / "si3.xls", head=head)
    with pytest.raises(m.TableFormatError) as info:
        m.read_score_table(path, m.TABLE_S9)
    assert str(info.value) == "Table S9 header ('S-name', 'Name', 'Score')"


def test_an_unexpected_morphology_header_refuses(
    tmp_path: Path, fake_xlrd: None
) -> None:
    shifted = [["Systematic Name"], *_S7[:-1]]
    path = _si2(tmp_path / "si2.xls", s7=shifted)
    with pytest.raises(m.TableFormatError) as info:
        m.count_unstored_rows(path)
    assert str(info.value) == "Table S7 header row 7"


@pytest.mark.parametrize(
    ("row", "fill", "message"),
    [
        (["", "HTA2", 1.0], 64, "Table S6 sheet row 3: a name cell is empty"),
        (["YBL003C", " ", 1.0], 64, "Table S6 sheet row 3: a name cell is empty"),
        (
            ["YBL003C", "HTA2", "dead"],
            64,
            "Table S6 sheet row 3: score 'dead' for 'YBL003C' is not a number in "
            "[1.0, 5.0]",
        ),
        (
            ["YBL003C", "HTA2", 0.5],
            64,
            "Table S6 sheet row 3: score 0.5 for 'YBL003C' is not a number in "
            "[1.0, 5.0]",
        ),
        (
            ["YBL003C", "HTA2", 2.0],
            13,
            "Table S6 sheet row 3: fill color index 13 is not in the legend",
        ),
    ],
)
def test_a_row_off_the_released_shape_refuses_naming_the_row(
    tmp_path: Path, fake_xlrd: None, row: list[Any], fill: int, message: str
) -> None:
    path = _si2(tmp_path / "si2.xls", [row], [fill])
    with pytest.raises(m.TableFormatError) as info:
        m.read_score_table(path, m.TABLE_S6)
    assert str(info.value) == message


def test_a_refused_table_leaves_no_store(tmp_path: Path, fake_xlrd: None) -> None:
    _si2(tmp_path / "raw" / m.TABLE_S6_FILENAME)
    _si3(tmp_path / "raw" / m.TABLE_S9_FILENAME, [["YBL003C", "HTA2", 9.0]])
    with pytest.raises(m.TableFormatError):
        Dataset(root=str(tmp_path))
    assert not (tmp_path / "processed" / "lmdb").exists()
    assert not (tmp_path / m.LEDGER_FILENAME).exists()


# ---- the build -------------------------------------------------------------------- #
def test_every_score_row_is_one_record_table_s6_then_table_s9(built: Dataset) -> None:
    assert len(built) == 12
    stored = [_stored(built, i) for i in range(12)]
    assert [
        (
            e["genotype"]["perturbations"][0]["systematic_gene_name"],
            e["genotype"]["perturbations"][0]["perturbed_gene_name"],
            e["phenotype"]["environment_response"],
            e["phenotype"]["category_label"],
            e["phenotype"]["category"],
            e["phenotype"]["screen_id"],
            e["phenotype"]["replicate_id"],
        )
        for e in stored
    ] == [
        ("YBL003C", "HTA2", 1.0, "1", "severely_reduced", "Table S6", None),
        ("YLR054C", "YLR054C", 3.0, "3", "reduced", "Table S6", "sheet row 4"),
        ("YLR054C", "OSW2", 3.0, "3", "reduced", "Table S6", "sheet row 5"),
        ("YOR170W", "YOR170W", 3.5, "3.5", "reduced", "Table S6", None),
        ("YGR109W-A", "YGR109W-A", 4.0, "4", "reduced", "Table S6", None),
        ("YLR403W", "SFP1", 1.0, "1", "severely_reduced", "Table S6", None),
        ("YBL003C", "HTA2", 1.0, "1", "severely_reduced", "Table S9", None),
        ("YLR054C", "YLR054C", 1.0, "1", "severely_reduced", "Table S9", None),
        ("YOR170W", "YOR170W", 3.0, "3", "reduced", "Table S9", None),
        ("YGR032W", "GSC2", 2.0, "2", "reduced", "Table S9", "sheet row 6"),
        ("YGR032W", "GSC2", 2.0, "2", "reduced", "Table S9", "sheet row 7"),
        ("YGR109W-A", "YGR109W-A", 4.0, "4", "reduced", "Table S9", None),
    ]
    assert len({json.dumps(e, sort_keys=True, default=str) for e in stored}) == 12


def test_a_record_equals_the_hand_built_experiment(built: Dataset) -> None:
    placement_gap = ProvenanceGap(
        field="placement",
        reason=ProvenanceGapReason.not_released_by_primary,
        looked_in=m._REPLICON.provenance,
        note="Table S2 describes the vector as '2μ pGAL1/10-GST-6xHis' and cites Zhu "
        "et al. (2000); neither the paper nor its Supplemental Data deposits a "
        "plasmid sequence",
    )
    expected = EnvironmentResponseExperiment(
        dataset_name="OverexpressionToxicitySopko2006Dataset",
        genotype=Genotype(
            perturbations=[
                GeneAdditionPerturbation(
                    systematic_gene_name="YLR054C",
                    gene_namespace="scerevisiae_s288c_sgd_systematic",
                    perturbed_gene_name="OSW2",
                    source_organism="Saccharomyces cerevisiae",
                    is_heterologous=False,
                    localization=Localization.episomal_replicon,
                    replicon_statement="2μ pGAL1/10-GST-6xHis",
                    construct_name="pGAL1/10-GST-6xHis-ORF",
                    placement=None,
                    provenance_gaps=[placement_gap],
                )
            ]
        ),
        environment=_bare()._environment(),
        phenotype=EnvironmentResponsePhenotype(
            measurement_type=MeasurementType.ordinal,
            assay_type=AssayType.spot_dilution,
            environment_response=3.0,
            category=ResponseCategory.reduced,
            category_label="3",
            units=m.MEASUREMENT_UNITS,
            screen_id="Table S6",
            replicate_id="sheet row 5",
            provenance_gaps=[
                ProvenanceGap(
                    field="n_samples",
                    reason=ProvenanceGapReason.not_reported_by_primary,
                ),
                ProvenanceGap(
                    field="sample_unit",
                    reason=ProvenanceGapReason.not_reported_by_primary,
                ),
            ],
        ),
    )
    assert _stored(built, 2) == expected.model_dump()
    phenotype = _stored(built, 2)["phenotype"]
    assert phenotype["n_samples"] is None
    assert phenotype["sample_unit"] is None
    assert phenotype["environment_response_se"] is None


def test_the_reference_is_the_empty_vector_strain_on_the_same_plate(
    built: Dataset,
) -> None:
    reference = cast(dict[str, Any], built[0]["reference"])
    assert reference == built[11]["reference"]
    genome = reference["genome_reference"]
    assert (genome["species"], genome["strain"], genome["ploidy"]) == (
        "Saccharomyces cerevisiae",
        "Y4741",
        "haploid",
    )
    assert reference["environment_reference"] == _stored(built, 0)["environment"]
    phenotype = reference["phenotype_reference"]
    assert phenotype["environment_response"] is None
    assert phenotype["category"] == ResponseCategory.no_change
    assert phenotype["category_label"] == "5"
    assert phenotype["measurement_type"] == MeasurementType.ordinal
    assert phenotype["assay_type"] == AssayType.spot_dilution
    assert phenotype["units"] == m.MEASUREMENT_UNITS
    assert phenotype["screen_id"] is None
    publication = cast(dict[str, Any], built[0]["publication"])
    assert publication["doi"] == "10.1016/j.molcel.2005.12.011"


def test_the_ledger_accounts_for_every_row(built: Dataset) -> None:
    ledger = m.ReleaseLedger.model_validate_json(
        (Path(built.root) / m.LEDGER_FILENAME).read_text()
    )
    assert ledger.dataset == "OverexpressionToxicitySopko2006Dataset"
    assert ledger.rule == m.RETENTION_RULE
    assert ledger.n_rows == {"Table S6": 6, "Table S9": 6}
    assert (ledger.n_records, ledger.n_dropped_records) == (12, 0)
    assert ledger.score_counts == {
        "Table S6": {"1": 2, "3": 2, "3.5": 1, "4": 1},
        "Table S9": {"1": 2, "2": 2, "3": 1, "4": 1},
    }
    assert [r.model_dump() for r in ledger.repeated] == [
        {
            "table": "Table S6",
            "systematic_name": "YLR054C",
            "sheet_rows": [4, 5],
            "standard_names": ["YLR054C", "OSW2"],
            "scores": [3.0, 3.0],
        },
        {
            "table": "Table S9",
            "systematic_name": "YGR032W",
            "sheet_rows": [6, 7],
            "standard_names": ["GSC2", "GSC2"],
            "scores": [2.0, 2.0],
        },
    ]
    assert ledger.only_in == {"Table S6": ["YLR403W"], "Table S9": ["YGR032W"]}
    assert [d.model_dump() for d in ledger.discordant] == [
        {
            "systematic_name": "YLR054C",
            "scores": {"Table S6": [3.0, 3.0], "Table S9": [1.0]},
        },
        {
            "systematic_name": "YOR170W",
            "scores": {"Table S6": [3.5], "Table S9": [3.0]},
        },
    ]
    assert ledger.marks == {"dubious ORF": ["YOR170W"], "Ty element": ["YGR109W-A"]}
    assert ledger.n_released_rows_not_stored == {"Table S7": 3, "Table S8": 2}


def test_dataset_schema_classes_and_raw_files(built: Dataset) -> None:
    assert built.experiment_class is EnvironmentResponseExperiment
    assert built.reference_class is EnvironmentResponseExperimentReference
    assert built.raw_file_names == ["si2.xls", "si3.xls"]
    assert Dataset.organism is Organism.scerevisiae
    assert m.RAW_PINS == {
        "si2.xls": "6ee1d5d1a11a416e7c29c933f95e1a1f690f20d47e5b465bc07be555e555d053",
        "si3.xls": "2aea78de282098a8b1b98d9d086a2b30624f597e8f85534117ac5624f06f285e",
    }


def test_environment_is_sg_plates_with_galactose_as_the_inducer() -> None:
    environment = _bare()._environment()
    media = environment.media
    assert (media.name, media.state, media.is_synthetic, media.base_medium) == (
        "SG (minimal medium + 2% galactose; Sopko 2006)",
        "solid",
        True,
        "SD",
    )
    assert [
        (c.compound.name, c.role.value, c.concentration.value, c.concentration.unit)
        for c in media.components
        if c.concentration is not None
    ] == [("galactose", "carbon_source", 2.0, ConcentrationUnit.percent_w_v)]
    assert media.provenance == [m._MEDIUM, m._SCORING]
    assert environment.temperature is None
    assert [(g.field, g.reason) for g in environment.provenance_gaps] == [
        ("temperature", ProvenanceGapReason.not_reported_by_primary)
    ]
    assert len(environment.perturbations) == 1
    inducer = environment.perturbations[0]
    assert inducer.perturbation_type == "small_molecule"
    assert inducer.compound.name == "galactose"
    assert inducer.compound.inchikey == "WQZGKKKJIJFFOK-SVZMEOIVSA-N"
    assert inducer.concentration is not None
    assert (inducer.concentration.value, inducer.concentration.unit) == (
        2.0,
        ConcentrationUnit.percent_w_v,
    )


def test_category_of_uses_only_the_two_legend_anchors() -> None:
    assert m.category_of(1.0) is ResponseCategory.severely_reduced
    assert m.category_of(5.0) is ResponseCategory.no_change
    for score in (1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5):
        assert m.category_of(score) is ResponseCategory.reduced


def test_sourced_constants_carry_their_values_and_pins() -> None:
    assert m._BACKGROUND.value == "Y4741"
    assert m._BACKGROUND_ORIGIN.value == "S288C"
    assert m._REPLICON.value == "2μ pGAL1/10-GST-6xHis"
    assert m._CONSTRUCT_NAME.value == "pGAL1/10-GST-6xHis-ORF"
    assert m._SCORING.value == (1.0, 5.0)
    assert m._MEDIUM.value == "SG"
    assert m._LISTING.value is ResponseCategory.reduced
    pins = {
        "paper.md": "f06e05a00957d83d20cb143ba27acd2cc8a4173dc409228e10c4286aeb33203a",
        "si/si1.md": "8edbf6d7597ab47ffa194b99adb4742486c901aa7ff0ab66e4bda06d76e86a73",
    }
    sourced = [v for v in vars(m).values() if isinstance(v, SourcedValue)]
    assert len(sourced) == 9
    for value in sourced:
        assert value.provenance.citation_key == "sopkoMappingPathwaysPhenotypes2006"
        assert value.provenance.sha256 == pins[value.provenance.source_uri]
        assert value.quote


def test_inline_construction_hooks_are_inert() -> None:
    dataset = _bare()
    frame = object()
    assert dataset.preprocess_raw(frame) is frame
    with pytest.raises(NotImplementedError):
        dataset.create_experiment()


# ---- download and the raw mirror -------------------------------------------------- #
_PAYLOADS = {"si2.xls": b"workbook two", "si3.xls": b"workbook three"}
_PAYLOAD_PINS = {k: hashlib.sha256(v).hexdigest() for k, v in _PAYLOADS.items()}


class _Response:
    def __init__(self, payload: bytes) -> None:
        self.payload = payload

    def __enter__(self) -> _Response:
        return self

    def __exit__(self, *exc: object) -> None:
        return None

    def read(self) -> bytes:
        return self.payload


def _for_download(tmp_path: Path) -> Dataset:
    dataset = _bare()
    dataset.root = str(tmp_path / "ds")
    return dataset


def test_raw_mirror_dir_prefers_the_argument_then_the_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("DATA_ROOT", "/env/root")
    key = "sopkoMappingPathwaysPhenotypes2006"
    assert m.raw_mirror_dir() == f"/env/root/torchcell-raw/{key}"
    assert m.raw_mirror_dir("/arg/root") == f"/arg/root/torchcell-raw/{key}"


def test_download_copies_from_the_mirror_without_a_request(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(m, "RAW_PINS", _PAYLOAD_PINS)
    monkeypatch.setenv("DATA_ROOT", str(tmp_path / "data_root"))
    mirror_dir = Path(m.raw_mirror_dir())
    assert mirror_dir == (
        tmp_path / "data_root" / "torchcell-raw" / "sopkoMappingPathwaysPhenotypes2006"
    )
    (mirror_dir / "si").mkdir(parents=True)
    (mirror_dir / "si" / "si2.xls").write_bytes(b"workbook two")
    (mirror_dir / "si" / "si3.xls").write_bytes(b"workbook three")

    def urlopen(url: str, timeout: int) -> _Response:
        raise AssertionError("the mirror holds the files; no request is made")

    monkeypatch.setattr("urllib.request.urlopen", urlopen)
    dataset = _for_download(tmp_path)
    dataset.download()
    si2 = tmp_path / "ds" / "raw" / "si2.xls"
    si3 = tmp_path / "ds" / "raw" / "si3.xls"
    assert si2.read_bytes() == b"workbook two"
    assert si3.read_bytes() == b"workbook three"
    # A second call finds both files in raw/ and touches nothing.
    (mirror_dir / "si" / "si2.xls").unlink()
    dataset.download()
    assert si2.read_bytes() == b"workbook two"
    assert si3.read_bytes() == b"workbook three"


def test_download_fetches_the_publisher_cdn_when_the_mirror_lacks_a_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(m, "RAW_PINS", _PAYLOAD_PINS)
    monkeypatch.setenv("DATA_ROOT", str(tmp_path / "data_root"))
    calls: list[tuple[str, int]] = []

    def urlopen(url: str, timeout: int) -> _Response:
        calls.append((url, timeout))
        return _Response(_PAYLOADS["si2.xls" if "mmc2" in url else "si3.xls"])

    monkeypatch.setattr("urllib.request.urlopen", urlopen)
    _for_download(tmp_path).download()
    base = "https://ars.els-cdn.com/content/image/1-s2.0-S1097276505018538-"
    assert calls == [(f"{base}mmc2.xls", 180), (f"{base}mmc3.xls", 180)]
    assert (tmp_path / "ds" / "raw" / "si2.xls").read_bytes() == b"workbook two"
    assert (tmp_path / "ds" / "raw" / "si3.xls").read_bytes() == b"workbook three"


def test_download_refuses_a_cdn_payload_off_the_pin(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DATA_ROOT", str(tmp_path / "data_root"))
    monkeypatch.setattr(
        "urllib.request.urlopen", lambda url, timeout: _Response(b"a changed upload")
    )
    with pytest.raises(RawSha256MismatchError) as info:
        _for_download(tmp_path).download()
    assert str(info.value) == (
        f"sha256 mismatch for {m.TABLE_S6_URL}: expected {m.TABLE_S6_SHA256}, "
        f"observed {hashlib.sha256(b'a changed upload').hexdigest()}"
    )
    assert list((tmp_path / "ds" / "raw").iterdir()) == []


def test_download_refuses_a_mirror_file_with_the_wrong_digest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DATA_ROOT", str(tmp_path / "data_root"))
    mirror = Path(m.raw_mirror_dir()) / "si" / "si2.xls"
    mirror.parent.mkdir(parents=True)
    mirror.write_bytes(b"not the SI")
    with pytest.raises(RawSha256MismatchError) as info:
        _for_download(tmp_path).download()
    assert str(info.value) == (
        f"sha256 mismatch for {mirror}: expected {m.TABLE_S6_SHA256}, "
        f"observed {hashlib.sha256(b'not the SI').hexdigest()}"
    )
    assert list((tmp_path / "ds" / "raw").iterdir()) == []


def test_a_raw_file_off_the_pin_is_refused_at_build_time(
    off_pin_raw: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("TC_DATA_URL", raising=False)
    staged = off_pin_raw(m, [m.TABLE_S6_FILENAME, m.TABLE_S9_FILENAME])
    raw = staged.root / "raw" / "si2.xls"
    with pytest.raises(RawSha256MismatchError) as info:
        Dataset(root=str(staged.root))
    assert str(info.value) == (
        f"sha256 mismatch for {raw}: expected {m.TABLE_S6_SHA256}, "
        f"observed {staged.observed}"
    )
    assert list((staged.root / "processed").iterdir()) == []


# ---- the pinned release ----------------------------------------------------------- #
@pytest.mark.data
def test_the_pinned_release_counts_and_named_rows() -> None:
    """The mirrored workbooks: 769 + 768 score rows, 0 dropped, 184 + 120 not stored."""
    mirror = Path(m.raw_mirror_dir())
    s6_path = mirror / m.TABLE_S6_RELPATH
    s9_path = mirror / m.TABLE_S9_RELPATH
    if not s6_path.exists() or not s9_path.exists():
        pytest.skip(f"raw mirror not present: {mirror}")
    assert hashlib.sha256(s6_path.read_bytes()).hexdigest() == m.TABLE_S6_SHA256
    assert hashlib.sha256(s9_path.read_bytes()).hexdigest() == m.TABLE_S9_SHA256
    s6 = m.read_score_table(str(s6_path), m.TABLE_S6)
    s9 = m.read_score_table(str(s9_path), m.TABLE_S9)
    unstored = m.count_unstored_rows(str(s6_path))
    ledger = m.build_ledger("OverexpressionToxicitySopko2006Dataset", s6 + s9, unstored)
    assert ledger.n_rows == {"Table S6": 769, "Table S9": 768}
    assert (ledger.n_records, ledger.n_dropped_records) == (1537, 0)
    assert ledger.n_released_rows_not_stored == {"Table S7": 184, "Table S8": 120}
    assert ledger.score_counts == {
        "Table S6": {
            "1": 97,
            "1.5": 106,
            "2": 137,
            "2.5": 154,
            "3": 129,
            "3.5": 72,
            "4": 74,
        },
        "Table S9": {
            "1": 96,
            "1.5": 105,
            "2": 139,
            "2.5": 154,
            "3": 130,
            "3.5": 70,
            "4": 74,
        },
    }
    assert [
        (r.table, r.systematic_name, r.sheet_rows, r.standard_names, r.scores)
        for r in ledger.repeated
    ] == [
        ("Table S6", "YLR054C", [576, 577], ["YLR054C", "OSW2"], [3.0, 3.0]),
        ("Table S9", "YGR032W", [253, 254], ["GSC2", "GSC2"], [2.0, 2.0]),
        ("Table S9", "YOR029W", [321, 322], ["YOR029W", "YOR029W"], [2.0, 2.0]),
    ]
    assert ledger.only_in == {"Table S6": ["YLR403W", "YLR006C"], "Table S9": []}
    assert {d.systematic_name: d.scores for d in ledger.discordant} == {
        "YMR070W": {"Table S6": [1.0], "Table S9": [2.5]},
        "YPL079W": {"Table S6": [1.5], "Table S9": [3.0]},
        "YPR011C": {"Table S6": [2.5], "Table S9": [1.5]},
        "YLR054C": {"Table S6": [3.0, 3.0], "Table S9": [1.0]},
        "YDL188C": {"Table S6": [3.5], "Table S9": [3.0]},
        "YOR170W": {"Table S6": [3.5], "Table S9": [3.0]},
    }
    assert len(ledger.marks["dubious ORF"]) == 28
    assert ledger.marks["dubious ORF"][:3] == ["YLR311C", "YNL028W", "YPR177C"]
    assert ledger.marks["Ty element"] == ["YGR109W-A"]
    by_row = {r.sheet_row: (r.systematic_name, r.standard_name, r.score) for r in s6}
    assert by_row[3] == ("YBL003C", "HTA2", 1.0)
    assert by_row[8] == ("YBR192W", "RIM2", 1.0)
    assert by_row[771] == ("YPR139C", "VPS66", 4.0)
    s6_scores = {(r.systematic_name, r.standard_name): r.score for r in s6}
    assert s6_scores[("YLR403W", "SFP1")] == 1.0
    assert s6_scores[("YDL188C", "PPH22")] == 3.5
    by_row9 = {r.sheet_row: (r.systematic_name, r.standard_name, r.score) for r in s9}
    assert by_row9[3] == ("YBL003C", "HTA2", 1.0)
    assert by_row9[770] == ("YPR139C", "VPS66", 4.0)
    s9_scores = {(r.systematic_name, r.standard_name): r.score for r in s9}
    assert s9_scores[("YMR070W", "MOT3")] == 2.5
    assert s9_scores[("YDL188C", "PPH22")] == 3.0
    # Every quote is a verbatim substring of the artifact its provenance pins.
    library = Path(os.environ["DATA_ROOT"]) / "torchcell-library" / m.CITATION_KEY
    texts: dict[str, str] = {}
    for relpath, pin in ((m.PAPER_MD, m.PAPER_MD_SHA256), (m.SI_MD, m.SI_MD_SHA256)):
        artifact = library / relpath
        assert hashlib.sha256(artifact.read_bytes()).hexdigest() == pin
        texts[relpath] = artifact.read_text()
    for value in vars(m).values():
        if isinstance(value, SourcedValue):
            assert value.quote is not None
            assert value.quote in texts[value.provenance.source_uri]
    sheet = xlrd.open_workbook(str(s6_path)).sheet_by_index(0)
    assert {
        r + 1: str(sheet.cell_value(r, 4))
        for r in range(sheet.nrows)
        if sheet.cell_value(r, 4) != ""
    } == m.SCALE_LEGEND_CELLS
