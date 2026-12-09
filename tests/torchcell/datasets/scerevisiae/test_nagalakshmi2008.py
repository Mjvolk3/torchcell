# tests/torchcell/datasets/scerevisiae/test_nagalakshmi2008.py
# [[tests.torchcell.datasets.scerevisiae.test_nagalakshmi2008]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/datasets/scerevisiae/test_nagalakshmi2008.py
"""Nagalakshmi 2008 loader: the schema leaves, the reader, a slice build, the mirror.

The pure half runs anywhere. The reader runs on a stub ``xlrd`` sheet laid out like
Table S4 (CI has no mirror and nothing here can write an ``.xls``), holding ten ORF
rows copied from the release. The slice build puts a zip with a stand-in
``TableS4.xls`` member into a temporary raw mirror, hands the stub sheet to the
loader in place of the workbook, and builds both stores, so ``download()`` and
``process()`` run without the mirror. The ``data``-marked half reads the released zip
and asserts the counts and named rows the module docstring states.
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import os
import os.path as osp
import zipfile
from pathlib import Path
from typing import Any

import pytest
import xlrd
from pydantic import ValidationError

from torchcell.data import ManifestPinMismatchError, Organism
from torchcell.datamodels.schema import (
    EXPERIMENT_REFERENCE_TYPE_MAP,
    EXPERIMENT_TYPE_MAP,
    ArtifactRef,
    CoordinateConvention,
    CultureGrowthPhase,
    ReleasedGenomeBuild,
    RNASeqLogExpressionExperiment,
    RNASeqLogExpressionExperimentReference,
    RNASeqLogExpressionPhenotype,
    StrainReferenceGenome,
    TranscriptBoundaryCall,
    TranscriptBoundaryExperiment,
    TranscriptBoundaryExperimentReference,
    TranscriptBoundaryPhenotype,
)
from torchcell.datasets.scerevisiae import nagalakshmi2008 as n
from torchcell.literature.manifest import ArtifactRecord, Manifest
from torchcell.verification.sourced import ProvenanceGapReason


def _data_root() -> str:
    from dotenv import load_dotenv

    load_dotenv()
    return os.environ.get("DATA_ROOT", "")


_REAL_DATA_ROOT = _data_root()
_RAW = osp.join(_REAL_DATA_ROOT, n.RAW_DIR_REL)
_LIBRARY = osp.join(_REAL_DATA_ROOT, n.LIBRARY_DIR_REL)
_HAS_RAW = osp.isfile(osp.join(_RAW, n.ZIP_RELPATH))

_FLAG = "Potential_AUG_annotation_error"
#: Ten ORF rows of Table S4, cells as released (``None`` is an empty cell): no value,
#: a level only, both ends and a level, a 3' end only, both ends and no level, a flag
#: in place of the 5' length, a Crick ORF, a 5' end only, a mitochondrial ORF with a
#: level of 0, and the table's last row.
ROWS: list[tuple[Any, ...]] = [
    ("YAL069W", "chrI", 335.0, 649.0, None, None, None, None, None),
    ("YAL067C", "chrI", 9017.0, 7236.0, None, None, None, None, 1.58496250072116),
    ("YAL062W", "chrI", 31568.0, 32941.0, 31390.0, 33035.0, 178.0, 94.0, 3.32192809488736),
    ("YAL059W", "chrI", 36510.0, 37148.0, None, 37249.0, None, 101.0, 4.61470984411521),
    ("YAL058W", "chrI", 37465.0, 38973.0, 37415.0, 39028.0, 50.0, 55.0, None),
    ("YBL059W", "chrII", 110596.0, 111246.0, 110629.0, 111279.0, _FLAG, 33.0, 4.75488750216347),
    ("YFL039C", "chrVI", 54695.0, 53260.0, 54823.0, 53178.0, 128.0, 82.0, 9.79279029430106),
    ("YBR109W-A", "chrII", 458602.0, 458826.0, 458619.0, None, _FLAG, None, None),
    ("Q0032", "chrMito", 11667.0, 11957.0, None, None, None, None, 0.0),
    ("YPR204C-A", "chrXVI", 947334.0, 946852.0, None, None, None, None, None),
]  # fmt: skip
N_SLICE_LEVELS = 6
N_SLICE_CALLS = 6


class StubSheet:
    """An ``xlrd`` sheet stand-in: a title row, a blank row, a header and ORF rows."""

    def __init__(
        self,
        rows: list[tuple[Any, ...]],
        *,
        title: str = n.TABLE_S4_TITLE,
        header: tuple[str, ...] = n.TABLE_S4_HEADER,
    ) -> None:
        """Lay the rows out under the title and header rows."""
        width = len(header)
        self.cells: list[list[Any]] = [
            [title, *[None] * (width - 1)],
            [None] * width,
            list(header),
            *[list(row) for row in rows],
        ]
        self.nrows = len(self.cells)
        self.ncols = width

    def cell_value(self, rowx: int, colx: int) -> Any:
        """The cell's value, an empty string for an empty cell as xlrd gives it."""
        value = self.cells[rowx][colx]
        return "" if value is None else value

    def cell_type(self, rowx: int, colx: int) -> int:
        """The xlrd type code of the cell."""
        value = self.cells[rowx][colx]
        if value is None:
            return int(xlrd.XL_CELL_EMPTY)
        if isinstance(value, str):
            return int(xlrd.XL_CELL_TEXT)
        if isinstance(value, bool):
            return int(xlrd.XL_CELL_BOOLEAN)
        return int(xlrd.XL_CELL_NUMBER)


class StubBook:
    """An ``xlrd`` book stand-in holding one sheet."""

    def __init__(self, sheet: StubSheet) -> None:
        """Hold the one sheet."""
        self.sheet = sheet

    def sheet_by_index(self, index: int) -> StubSheet:
        """The one sheet, which the loader asks for by index 0."""
        assert index == 0
        return self.sheet


def _rows() -> list[n.ReleasedOrfRow]:
    return n.read_table_s4(StubSheet(ROWS), len(ROWS))


def _call(**update: Any) -> TranscriptBoundaryCall:
    fields: dict[str, Any] = {
        "gene": "YAL062W",
        "chromosome": "chrI",
        "start": 31568,
        "end": 32941,
        "strand": "+",
        "five_prime_end": 31390,
        "three_prime_end": 33035,
        "five_prime_utr_length": 178,
        "three_prime_utr_length": 94,
    }
    fields.update(update)
    return TranscriptBoundaryCall(**fields)


def _build() -> ReleasedGenomeBuild:
    return ReleasedGenomeBuild(
        name="SGD", coordinate_convention=CoordinateConvention.one_based_closed
    )


def _ref() -> ArtifactRef:
    return ArtifactRef(tier="raw", key="k", path="si/si2.zip", sha256="a" * 64)


# --------------------------------------------------------------------------- #
# The schema leaves
# --------------------------------------------------------------------------- #
def test_a_boundary_call_keeps_the_released_columns() -> None:
    call = _call()
    assert (call.gene, call.chromosome, call.start, call.end, call.strand) == (
        "YAL062W",
        "chrI",
        31568,
        32941,
        "+",
    )
    assert (call.five_prime_end, call.three_prime_end) == (31390, 33035)
    assert (call.five_prime_utr_length, call.three_prime_utr_length) == (178, 94)
    assert call.five_prime_utr_flag is None
    assert TranscriptBoundaryCall.model_validate(call.model_dump()) == call


def test_a_boundary_call_may_state_one_end_or_a_flag_for_the_length() -> None:
    three_only = _call(five_prime_end=None, five_prime_utr_length=None)
    assert three_only.five_prime_end is None and three_only.three_prime_end == 33035
    flagged = _call(five_prime_utr_length=None, five_prime_utr_flag=_FLAG)
    assert flagged.five_prime_utr_flag == _FLAG


@pytest.mark.parametrize(
    ("update", "message"),
    [
        ({"gene": ""}, "verbatim gene name"),
        ({"gene": " YAL062W"}, "verbatim gene name"),
        ({"end": None}, "annotated interval and its strand are required"),
        ({"strand": None}, "annotated interval and its strand are required"),
        (
            {
                "five_prime_end": None,
                "three_prime_end": None,
                "five_prime_utr_length": None,
                "three_prime_utr_length": None,
            },
            "a 5' end, a 3' end or both",
        ),
        ({"five_prime_end": -1}, "five_prime_end must be non-negative"),
        ({"three_prime_utr_length": -5}, "three_prime_utr_length must be non-negative"),
        ({"five_prime_end": None}, "a 5' end that is not stated"),
        (
            {
                "five_prime_end": None,
                "five_prime_utr_length": None,
                "five_prime_utr_flag": _FLAG,
            },
            "a 5' end that is not stated",
        ),
        ({"three_prime_end": None}, "a 3' end that is not stated"),
        ({"five_prime_utr_flag": _FLAG}, "never beside it"),
        (
            {"five_prime_utr_length": None, "five_prime_utr_flag": " padded"},
            "non-empty verbatim string or None",
        ),
        (
            {"five_prime_utr_length": None, "five_prime_utr_flag": ""},
            "non-empty verbatim string or None",
        ),
    ],
)
def test_a_boundary_call_refuses_what_a_release_cannot_print(
    update: dict[str, Any], message: str
) -> None:
    with pytest.raises(ValidationError, match=message):
        _call(**update)


def test_a_boundary_phenotype_round_trips_and_summarizes_itself() -> None:
    phenotype = TranscriptBoundaryPhenotype(
        genome_build=_build(), boundaries=[_call()], call_ref=_ref()
    )
    assert phenotype.graph_level == "global"
    assert phenotype.label_name == "boundaries"
    assert repr(phenotype) == (
        "TranscriptBoundaryPhenotype(genome_build='SGD', boundaries=1)"
    )
    again = TranscriptBoundaryPhenotype.model_validate(phenotype.model_dump())
    assert again == phenotype


def test_a_boundary_phenotype_without_calls_needs_the_typed_gap() -> None:
    with pytest.raises(ValidationError, match="carries no ProvenanceGap"):
        TranscriptBoundaryPhenotype(genome_build=_build(), boundaries=None)
    with pytest.raises(ValidationError, match="set exactly when boundaries is set"):
        TranscriptBoundaryPhenotype(genome_build=_build(), boundaries=[_call()])
    with pytest.raises(ValidationError, match="set exactly when boundaries is set"):
        TranscriptBoundaryPhenotype(
            genome_build=_build(),
            boundaries=None,
            call_ref=_ref(),
            provenance_gaps=[n.REFERENCE_BOUNDARIES_GAP],
        )
    gapped = n.reference_boundary_phenotype()
    assert gapped.boundaries is None and gapped.call_ref is None
    assert repr(gapped).endswith("boundaries=None)")
    assert gapped.provenance_gaps[0].reason is (
        ProvenanceGapReason.not_reported_by_primary
    )


def test_a_boundary_phenotype_reads_its_loci_under_the_stated_convention() -> None:
    with pytest.raises(ValidationError):
        TranscriptBoundaryPhenotype(
            genome_build=_build(), boundaries=[_call(start=0)], call_ref=_ref()
        )


def test_a_log_expression_phenotype_holds_finite_values_and_names_its_chain() -> None:
    phenotype = RNASeqLogExpressionPhenotype(
        expression_log2={"YAL067C": 1.58496250072116, "Q0032": 0.0, "YX": -1.0},
        measurement_type=n.MEASUREMENT_TYPE,
    )
    assert phenotype.graph_level == "node"
    assert phenotype.label_name == "expression_log2"
    assert phenotype.replicate_id is None
    assert phenotype.expression_log2["YX"] == -1.0
    with pytest.raises(ValidationError, match="cannot be empty"):
        RNASeqLogExpressionPhenotype(expression_log2={}, measurement_type="x")
    with pytest.raises(ValidationError, match="is not finite"):
        RNASeqLogExpressionPhenotype(
            expression_log2={"YAL067C": -math.inf}, measurement_type="x"
        )
    with pytest.raises(ValidationError, match="measurement_type cannot be blank"):
        RNASeqLogExpressionPhenotype(
            expression_log2={"YAL067C": 1.0}, measurement_type=" "
        )


def test_both_experiment_pairs_are_registered_under_their_type_names() -> None:
    assert EXPERIMENT_TYPE_MAP["rnaseq_log_expression"] is RNASeqLogExpressionExperiment
    assert (
        EXPERIMENT_REFERENCE_TYPE_MAP["rnaseq_log_expression"]
        is RNASeqLogExpressionExperimentReference
    )
    assert EXPERIMENT_TYPE_MAP["transcript_boundary"] is TranscriptBoundaryExperiment
    assert (
        EXPERIMENT_REFERENCE_TYPE_MAP["transcript_boundary"]
        is TranscriptBoundaryExperimentReference
    )


# --------------------------------------------------------------------------- #
# Pins and sourced values
# --------------------------------------------------------------------------- #
def test_the_pins_name_one_zip_one_workbook_and_the_released_counts() -> None:
    assert n.CITATION_KEY == "nagalakshmiTranscriptionalLandscapeYeast2008"
    assert n.RAW_PINS == {
        "si2.zip": "3f4fbe1db9fdf88997183a710e0d9023f47826c22dc4bb0811027ad131437260"
    }
    assert n.TABLE_S4_MEMBER == "TableS4.xls"
    assert (n.N_RELEASED_ROWS, n.N_LEVELS, n.N_BOUNDARY_ROWS) == (6604, 5099, 5238)
    assert (n.N_FIVE_PRIME_ENDS, n.N_THREE_PRIME_ENDS) == (4560, 5212)
    assert n.N_FIVE_PRIME_FLAGS == 141
    for cls in (
        n.RnaSeqLogExpressionNagalakshmi2008Dataset,
        n.TranscriptBoundaryNagalakshmi2008Dataset,
    ):
        assert cls.organism is Organism.scerevisiae
        assert cls.has_gene_perturbations is False


def test_the_held_out_tables_are_named_with_their_counts() -> None:
    assert [(t.member, t.n_rows) for t in n.HELD_OUT_TABLES] == [
        ("TableS2.xls", 697),
        ("TableS3.xls", 1414),
        ("TableS5.xls", 22),
        ("TableS6.xls", 321),
    ]
    assert all(len(t.sha256) == 64 and t.reason for t in n.HELD_OUT_TABLES)


def test_every_sourced_value_names_the_citation_key_and_a_pinned_ocr_file() -> None:
    assert len(n.SOURCED_VALUES) == 16
    for sv in n.SOURCED_VALUES.values():
        assert sv.provenance.citation_key == n.CITATION_KEY
        assert sv.provenance.source_uri in (n.PAPER_MD, n.SI_MD)
        assert sv.provenance.sha256 in (n.PAPER_MD_SHA256, n.SI_MD_SHA256)
        assert sv.quote
    assert n.SOURCED_VALUES["temperature"].value == 30.0
    assert n.SOURCED_VALUES["three_prime_count"].value == 5212
    assert n.SOURCED_VALUES["replicates"].provenance.source_uri == n.PAPER_MD


def test_audit_quotes_names_every_value_whose_ocr_file_differs(tmp_path: Path) -> None:
    library = tmp_path / n.LIBRARY_DIR_REL / n.CITATION_KEY
    (library / "si").mkdir(parents=True)
    (library / n.PAPER_MD).write_text("not the pinned bytes")
    (library / n.SI_MD).write_text("not the pinned bytes")
    assert n.audit_quotes(str(tmp_path)) == list(n.SOURCED_VALUES)


# --------------------------------------------------------------------------- #
# The reader
# --------------------------------------------------------------------------- #
def test_the_reader_keeps_every_row_and_every_cell_as_printed() -> None:
    rows = _rows()
    assert [row.name for row in rows] == [row[0] for row in ROWS]
    assert rows[0] == n.ReleasedOrfRow(
        name="YAL069W",
        chromosome="chrI",
        sgd_start=335,
        sgd_end=649,
        five_prime_utr_start=None,
        three_prime_utr_end=None,
        five_prime_utr_length=None,
        five_prime_utr_flag=None,
        three_prime_utr_length=None,
        transcription_level_log2=None,
    )
    assert not rows[0].has_boundary
    crick = rows[6]
    assert (crick.sgd_start, crick.sgd_end) == (54695, 53260)
    assert (crick.five_prime_utr_start, crick.three_prime_utr_end) == (54823, 53178)
    assert (crick.five_prime_utr_length, crick.three_prime_utr_length) == (128, 82)
    assert crick.transcription_level_log2 == 9.79279029430106
    flagged = rows[5]
    assert flagged.five_prime_utr_length is None
    assert flagged.five_prime_utr_flag == _FLAG
    assert rows[7].has_boundary and rows[7].three_prime_utr_end is None
    assert rows[8].transcription_level_log2 == 0.0


def _with(row_index: int, col: int, value: Any) -> StubSheet:
    rows = [list(row) for row in ROWS]
    rows[row_index][col] = value
    return StubSheet([tuple(row) for row in rows])


@pytest.mark.parametrize(
    ("sheet", "message"),
    [
        (StubSheet(ROWS, header=n.TABLE_S4_HEADER[:8]), "has 8 columns"),
        (StubSheet(ROWS, title="Table S4"), "title is 'Table S4'"),
        (StubSheet(ROWS, header=("ORF", *n.TABLE_S4_HEADER[1:])), r"header is \('ORF'"),
        (StubSheet(ROWS[:9]), "has 9 ORF rows, expected 10"),
        (_with(0, 0, 335.0), "'Name': expected text"),
        (_with(0, 1, " chrI"), "'Chrom': blank or padded text ' chrI'"),
        (_with(0, 2, None), "'SGD_Start': empty"),
        (_with(0, 3, "649"), "'SGD_End': expected a number or an empty cell"),
        (_with(2, 4, 31390.5), "31390.5 is not a whole number"),
        (_with(2, 8, True), "expected a number or an empty cell"),
        (_with(5, 6, " "), "UTR_length.: blank or padded text ' '"),
    ],
)
def test_the_reader_refuses_a_table_of_another_shape(
    sheet: StubSheet, message: str
) -> None:
    with pytest.raises(n.ReleaseShapeError, match=message):
        n.read_table_s4(sheet, len(ROWS))


def test_levels_are_keyed_by_the_released_name_and_skip_rows_that_print_none() -> None:
    levels = n.transcription_levels(_rows())
    assert levels == {
        "YAL067C": 1.58496250072116,
        "YAL062W": 3.32192809488736,
        "YAL059W": 4.61470984411521,
        "YBL059W": 4.75488750216347,
        "YFL039C": 9.79279029430106,
        "Q0032": 0.0,
    }
    assert len(levels) == N_SLICE_LEVELS
    doubled = [*_rows(), _rows()[1]]
    with pytest.raises(n.ReleaseShapeError, match="prints YAL067C twice"):
        n.transcription_levels(doubled)


def test_boundary_calls_keep_release_order_and_the_printed_strand() -> None:
    calls = n.boundary_calls(_rows())
    assert [call.gene for call in calls] == [
        "YAL062W",
        "YAL059W",
        "YAL058W",
        "YBL059W",
        "YFL039C",
        "YBR109W-A",
    ]
    assert len(calls) == N_SLICE_CALLS
    assert calls[0] == _call()
    crick = calls[4]
    assert (crick.start, crick.end, crick.strand) == (53260, 54695, "-")
    assert (crick.five_prime_end, crick.three_prime_end) == (54823, 53178)
    three_only = calls[1]
    assert three_only.five_prime_end is None
    assert (three_only.three_prime_end, three_only.three_prime_utr_length) == (
        37249,
        101,
    )
    five_only = calls[5]
    assert (five_only.five_prime_end, five_only.three_prime_end) == (458619, None)
    assert five_only.five_prime_utr_flag == _FLAG
    assert five_only.five_prime_utr_length is None


def test_every_printed_utr_length_is_the_distance_to_the_orf_end() -> None:
    for call in n.boundary_calls(_rows()):
        assert call.end is not None
        start_codon, stop = (
            (call.start, call.end) if call.strand == "+" else (call.end, call.start)
        )
        if call.five_prime_utr_length is not None:
            assert call.five_prime_end is not None
            assert abs(start_codon - call.five_prime_end) == call.five_prime_utr_length
        if call.three_prime_utr_length is not None:
            assert call.three_prime_end is not None
            assert abs(call.three_prime_end - stop) == call.three_prime_utr_length


# --------------------------------------------------------------------------- #
# Record parts
# --------------------------------------------------------------------------- #
def test_the_medium_is_liquid_ypad_with_the_som_sentence_attached() -> None:
    media = n.nagalakshmi_media()
    assert media.state == "liquid"
    assert media.base_medium == "YPAD"
    assert media.name == "YPAD (YPD + adenine), liquid"
    assert "adenine" in [c.compound.name for c in media.components]
    assert media.provenance[-1].quote == n.CULTURE_QUOTE


def test_the_environment_states_30_c_and_exponential_phase_and_gaps_oxygen() -> None:
    environment = n.nagalakshmi_environment()
    assert environment.temperature is not None
    assert environment.temperature.value == 30.0
    assert environment.growth_phase is CultureGrowthPhase.exponential
    assert environment.aerobicity is None
    assert [gap.field for gap in environment.provenance_gaps] == ["aerobicity"]
    assert environment.perturbations == []


def test_the_reference_genome_is_haploid_by4741_on_the_s288c_set() -> None:
    genome = n.reference_genome()
    assert isinstance(genome, StrainReferenceGenome)
    assert genome.strain == "BY4741"
    assert genome.ploidy == "haploid"
    assert genome.background.name == "BY4741"
    alleles = [allele.allele_name for allele in genome.background.alleles]
    assert sorted(alleles) == ["his3Δ1", "leu2Δ0", "met15Δ0", "ura3Δ0"]
    for allele in genome.background.alleles:
        assert allele.provenance is not None
        assert allele.provenance[0].quote == n.CULTURE_QUOTE


def test_the_build_and_the_table_reference_are_the_released_ones() -> None:
    build = n.released_genome_build()
    assert build.name == "SGD reference yeast genome assembly, downloaded January 2008"
    assert build.coordinate_convention is CoordinateConvention.one_based_closed
    ref = n.table_s4_ref()
    assert (ref.path, ref.member, ref.sha256) == (
        "si/si2.zip",
        "TableS4.xls",
        n.ZIP_SHA256,
    )
    assert ref.bytes == 478137
    publication = n.publication()
    assert publication.doi == "10.1126/science.1158441"


# --------------------------------------------------------------------------- #
# Count accounting
# --------------------------------------------------------------------------- #
def test_the_ledger_counts_the_rows_of_each_kind() -> None:
    ledger = n.release_ledger("d", _rows(), N_SLICE_LEVELS, "f" * 64)
    assert ledger.released_rows == 10
    assert (ledger.rows_with_level, ledger.rows_without_level) == (6, 4)
    assert (ledger.rows_with_boundary, ledger.rows_without_boundary) == (6, 4)
    assert ledger.rows_with_five_prime_end == 5
    assert ledger.rows_with_three_prime_end == 5
    assert ledger.rows_with_five_prime_flag == 2
    assert ledger.rows_with_neither == 2
    assert ledger.stored_records == 1
    assert ledger.held_out_tables == n.HELD_OUT_TABLES


@pytest.mark.parametrize(
    ("update", "message"),
    [
        ({"rows_without_level": 3}, "level rows do not add up"),
        ({"rows_without_boundary": 5}, "boundary rows do not add up"),
        ({"stored_values": 5}, "5 stored values is neither"),
        ({"stored_records": 2}, "one record per released table"),
    ],
)
def test_the_ledger_refuses_counts_that_do_not_add_up(
    update: dict[str, int], message: str
) -> None:
    good = n.release_ledger("d", _rows(), N_SLICE_LEVELS, "f" * 64).model_dump()
    with pytest.raises(ValidationError, match=message):
        n.ReleaseLedger(**{**good, **update})


def test_manifest_sha256_refuses_a_file_the_manifest_does_not_record() -> None:
    manifest = Manifest(citation_key=n.CITATION_KEY, doi=n.PAPER_DOI, title="t")
    with pytest.raises(KeyError, match="not in the raw-mirror manifest"):
        n.manifest_sha256(manifest, n.ZIP_RELPATH)


# --------------------------------------------------------------------------- #
# A slice build: download() and process() over ten released rows
# --------------------------------------------------------------------------- #
_MEMBER_BYTES = b"stand-in for TableS4.xls; the stub sheet holds its cells"


def _stage_slice(
    data_root: Path, monkeypatch: pytest.MonkeyPatch, *, manifest_digest: str | None
) -> str:
    """Write the zip and its manifest under ``data_root``; return the zip's digest."""
    monkeypatch.setattr("dotenv.load_dotenv", lambda *args, **kwargs: False)
    monkeypatch.setenv("DATA_ROOT", str(data_root))
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr(n.TABLE_S4_MEMBER, _MEMBER_BYTES)
    data = buffer.getvalue()
    digest = hashlib.sha256(data).hexdigest()
    mirror = n.raw_mirror_dir(str(data_root))
    dest = mirror / n.ZIP_RELPATH
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(data)
    (mirror / "manifest.json").write_text(
        Manifest(
            citation_key=n.CITATION_KEY,
            doi=n.PAPER_DOI,
            title=n.PAPER_TITLE,
            files=[
                ArtifactRecord(
                    path=n.ZIP_RELPATH,
                    role="si_data",
                    bytes=len(data),
                    sha256=manifest_digest or digest,
                    source="test slice",
                )
            ],
        ).model_dump_json()
    )
    monkeypatch.setattr(n, "RAW_PINS", {n.ZIP_FILENAME: digest})
    monkeypatch.setattr(n, "ZIP_SHA256", digest)
    monkeypatch.setattr(n, "ZIP_BYTES", len(data))
    monkeypatch.setattr(n, "TABLE_S4_SHA256", hashlib.sha256(_MEMBER_BYTES).hexdigest())
    monkeypatch.setattr(n, "N_RELEASED_ROWS", len(ROWS))

    def open_stub(*, file_contents: bytes) -> StubBook:
        assert file_contents == _MEMBER_BYTES
        return StubBook(StubSheet(ROWS))

    monkeypatch.setattr(xlrd, "open_workbook", open_stub)
    return digest


def test_a_slice_build_stores_the_levels_as_one_record(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _stage_slice(tmp_path, monkeypatch, manifest_digest=None)
    root = tmp_path / "data/torchcell/rnaseq_log_expression_nagalakshmi2008"
    dataset = n.RnaSeqLogExpressionNagalakshmi2008Dataset(root=str(root))
    assert dataset.raw_file_names == ["si2.zip"]
    assert dataset.experiment_class is RNASeqLogExpressionExperiment
    assert dataset.reference_class is RNASeqLogExpressionExperimentReference
    assert len(dataset) == 1
    experiment = RNASeqLogExpressionExperiment.model_validate(dataset[0]["experiment"])
    assert experiment.experiment_type == "rnaseq_log_expression"
    assert experiment.dataset_name == "RnaSeqLogExpressionNagalakshmi2008Dataset"
    assert experiment.genotype.perturbations == []
    assert experiment.environment.media.base_medium == "YPAD"
    assert experiment.phenotype.measurement_type == n.MEASUREMENT_TYPE
    assert dict(experiment.phenotype.expression_log2) == n.transcription_levels(_rows())
    assert experiment.phenotype.expression_log2["YFL039C"] == 9.79279029430106
    assert "YAL069W" not in experiment.phenotype.expression_log2
    reference = RNASeqLogExpressionExperimentReference.model_validate(
        dataset[0]["reference"]
    )
    assert isinstance(reference.genome_reference, StrainReferenceGenome)
    assert reference.genome_reference.strain == "BY4741"
    assert reference.phenotype_reference == experiment.phenotype
    assert dataset[0]["publication"]["doi"] == n.PAPER_DOI
    ledger = json.loads((root / "preprocess" / "release_ledger.json").read_text())
    assert ledger["released_rows"] == 10
    assert ledger["stored_values"] == N_SLICE_LEVELS
    assert ledger["rows_without_level"] == 4
    assert [t["n_rows"] for t in ledger["held_out_tables"]] == [697, 1414, 22, 321]
    with pytest.raises(NotImplementedError, match="builds records in process"):
        dataset.create_experiment()
    assert dataset.preprocess_raw("frame") == "frame"


def test_a_slice_build_stores_the_transcript_ends_as_one_record(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    digest = _stage_slice(tmp_path, monkeypatch, manifest_digest=None)
    root = tmp_path / "data/torchcell/transcript_boundary_nagalakshmi2008"
    dataset = n.TranscriptBoundaryNagalakshmi2008Dataset(root=str(root))
    assert dataset.experiment_class is TranscriptBoundaryExperiment
    assert dataset.reference_class is TranscriptBoundaryExperimentReference
    assert len(dataset) == 1
    experiment = TranscriptBoundaryExperiment.model_validate(dataset[0]["experiment"])
    assert experiment.experiment_type == "transcript_boundary"
    assert experiment.dataset_name == "TranscriptBoundaryNagalakshmi2008Dataset"
    assert experiment.genotype.perturbations == []
    phenotype = experiment.phenotype
    assert phenotype.boundaries == n.boundary_calls(_rows())
    assert phenotype.call_ref is not None
    assert (phenotype.call_ref.sha256, phenotype.call_ref.member) == (
        digest,
        "TableS4.xls",
    )
    assert phenotype.genome_build.coordinate_convention is (
        CoordinateConvention.one_based_closed
    )
    reference = TranscriptBoundaryExperimentReference.model_validate(
        dataset[0]["reference"]
    )
    assert reference.phenotype_reference.boundaries is None
    assert reference.phenotype_reference.gapped_fields() == {"boundaries"}
    assert reference.environment_reference == experiment.environment
    ledger = json.loads((root / "preprocess" / "release_ledger.json").read_text())
    assert ledger["stored_values"] == N_SLICE_CALLS
    assert ledger["rows_without_boundary"] == 4


#: The zip's pinned digest, read before any test patches the module's pins.
_REAL_ZIP_SHA256 = n.ZIP_SHA256
#: What the ten-row slice holds, for the gates ``verify_build`` runs on a slice store.
_SLICE_TABLE = "si/si2.zip::TableS4.xls"
_SLICE_ENDS = {
    "five_prime_end": 5,
    "three_prime_end": 5,
    "five_prime_utr_length": 3,
    "three_prime_utr_length": 5,
    "five_prime_utr_flag": 2,
}


def test_verify_build_gates_the_level_store_with_the_rnaseq_family(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The level store is an ``RNASEQ_DATASETS`` entry: six record rules and L4."""
    from torchcell.verification import runners

    _stage_slice(tmp_path, monkeypatch, manifest_digest=None)
    root = tmp_path / "data/torchcell/rnaseq_log_expression_nagalakshmi2008"
    n.RnaSeqLogExpressionNagalakshmi2008Dataset(root=str(root))
    genes = set(n.transcription_levels(_rows()))
    monkeypatch.setattr(runners, "_sgd_gene_set", lambda data_root: genes)
    spec = runners.RNASEQ_DATASETS["rnaseq_log_expression_nagalakshmi2008"]
    assert (spec["expected_count"], spec["replicate_aware"]) == (1, True)
    assert spec["provenance"].citation_key == n.CITATION_KEY
    assert spec["provenance"].sha256 == _REAL_ZIP_SHA256
    report = n.verify_build(str(root))
    assert report.passed is True
    assert [r.name for r in report.results] == [
        "structural",
        "count",
        "replicate_groups",
        "log2_value_fidelity",
        "measurement_type_consistent",
        "reference_finite",
        "gene_containment_sgd",
    ]
    fidelity = next(r for r in report.results if r.name == "log2_value_fidelity")
    assert fidelity.details["n_values"] == N_SLICE_LEVELS


def test_verify_build_gates_the_boundary_store_against_the_released_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The boundary store is re-read from its own raw zip and compared row by row."""
    from torchcell.verification import runners

    _stage_slice(tmp_path, monkeypatch, manifest_digest=None)
    name = "transcript_boundary_nagalakshmi2008"
    root = tmp_path / "data/torchcell" / name
    n.TranscriptBoundaryNagalakshmi2008Dataset(root=str(root))
    spec = runners.TRANSCRIPT_BOUNDARY_DATASETS[name]
    assert spec["expected_count"] == 1
    assert spec["expected_calls"] == {_SLICE_TABLE: n.N_BOUNDARY_ROWS}
    assert spec["expected_ends"][_SLICE_TABLE] == {
        "five_prime_end": n.N_FIVE_PRIME_ENDS,
        "three_prime_end": n.N_THREE_PRIME_ENDS,
        "five_prime_utr_length": n.N_FIVE_PRIME_ENDS - n.N_FIVE_PRIME_FLAGS,
        "three_prime_utr_length": n.N_THREE_PRIME_ENDS,
        "five_prime_utr_flag": n.N_FIVE_PRIME_FLAGS,
    }
    assert spec["inside_flags"] == (_FLAG,)
    assert str(spec["paper_three_prime_genes"]) in n.THREE_PRIME_COUNT_QUOTE
    assert spec["provenance"].sha256 == _REAL_ZIP_SHA256
    # The full table's pins refuse the slice: the counts and the paper's count differ.
    refused = n.verify_build(str(root), data_root=str(tmp_path))
    assert [r.name for r in refused.results if not r.passed] == [
        "call_count",
        "end_counts",
        "paper_three_prime_gene_count",
    ]
    monkeypatch.setitem(spec, "expected_calls", {_SLICE_TABLE: N_SLICE_CALLS})
    monkeypatch.setitem(spec, "expected_ends", {_SLICE_TABLE: _SLICE_ENDS})
    monkeypatch.setitem(spec, "paper_three_prime_genes", 5)
    report = n.verify_build(str(root), data_root=str(tmp_path))
    assert report.passed is True
    assert report.dataset_name == "TranscriptBoundaryNagalakshmi2008Dataset"
    released = next(r for r in report.results if r.name == "released_calls")
    assert released.details["n_compared"] == N_SLICE_CALLS
    flags = next(
        r
        for r in report.results
        if r.name == "flagged_five_prime_ends_lie_inside_the_released_orf"
    )
    assert flags.details["flags"] == {_FLAG: 2}
    # The family runner reads the same store under the data root and writes its report.
    assert runners.run_transcript_boundary(str(tmp_path)) is True
    assert (root / "preprocess" / "verification_report.json").is_file()


def test_verify_build_refuses_a_root_that_is_neither_store(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="is not a Nagalakshmi 2008 store"):
        n.verify_build(str(tmp_path / "data/torchcell/other_store"), data_root="x")


def test_main_builds_both_stores_under_the_data_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _stage_slice(tmp_path, monkeypatch, manifest_digest=None)
    n.main()
    out = capsys.readouterr().out
    assert "RnaSeqLogExpressionNagalakshmi2008Dataset: len = 1" in out
    assert "TranscriptBoundaryNagalakshmi2008Dataset: len = 1" in out


def test_download_refuses_a_manifest_that_records_another_digest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _stage_slice(tmp_path, monkeypatch, manifest_digest="0" * 64)
    root = tmp_path / "data/torchcell/rnaseq_log_expression_nagalakshmi2008"
    with pytest.raises(ManifestPinMismatchError):
        n.RnaSeqLogExpressionNagalakshmi2008Dataset(root=str(root))


def test_the_reader_refuses_a_workbook_with_another_digest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _stage_slice(tmp_path, monkeypatch, manifest_digest=None)
    raw_dir = n.raw_mirror_dir(str(tmp_path)) / "si"
    assert len(n.table_s4_rows(raw_dir)) == len(ROWS)
    with pytest.raises(n.ReleaseShapeError, match="pinned 0000"):
        n.table_s4_rows(raw_dir, member_sha256="0" * 64)
    with pytest.raises(n.ReleaseShapeError, match="expected 3"):
        n.table_s4_rows(raw_dir, n_rows=3)


# --------------------------------------------------------------------------- #
# The released table in the raw mirror
# --------------------------------------------------------------------------- #
_NEEDS_RAW = pytest.mark.skipif(
    not _HAS_RAW, reason="Nagalakshmi 2008 raw mirror not on disk"
)


@pytest.mark.data
@_NEEDS_RAW
def test_the_mirror_manifest_records_the_pinned_zip_and_its_members() -> None:
    manifest = n.load_manifest(_REAL_DATA_ROOT)
    assert manifest.citation_key == n.CITATION_KEY
    assert n.manifest_sha256(manifest, n.ZIP_RELPATH) == n.ZIP_SHA256
    data = Path(_RAW, n.ZIP_RELPATH).read_bytes()
    assert hashlib.sha256(data).hexdigest() == n.ZIP_SHA256
    assert len(data) == n.ZIP_BYTES
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        digests = {
            name: hashlib.sha256(archive.read(name)).hexdigest()
            for name in archive.namelist()
        }
    assert digests == {
        n.TABLE_S4_MEMBER: n.TABLE_S4_SHA256,
        **{table.member: table.sha256 for table in n.HELD_OUT_TABLES},
    }


@pytest.mark.data
@_NEEDS_RAW
def test_table_s4_is_6604_rows_with_the_stated_counts_and_named_rows() -> None:
    rows = n.table_s4_rows(Path(_RAW, "si"))
    assert len(rows) == n.N_RELEASED_ROWS == 6604
    assert len({row.name for row in rows}) == 6604
    for index, expected in ((0, 0), (4, 1), (12, 2), (15, 3), (17, 4), (179, 5)):
        assert rows[index] == _rows()[expected]
    assert rows[2215] == _rows()[6]
    assert rows[359] == _rows()[7]
    assert rows[6603] == _rows()[9]
    levels = n.transcription_levels(rows)
    assert len(levels) == n.N_LEVELS == 5099
    assert levels["Q0032"] == 0.0
    assert min(levels.values()) == -1.0
    assert sum(1 for value in levels.values() if value == -1.0) == 13
    assert max(levels, key=lambda name: levels[name]) == "YLR167W"
    assert levels["YLR167W"] == 13.2227949028681
    # 2**level is the median tag count over 30 bp: a half-integer on every row.
    assert all(
        abs(2 * 2**value - round(2 * 2**value)) < 1e-6 for value in levels.values()
    )
    calls = n.boundary_calls(rows)
    assert len(calls) == n.N_BOUNDARY_ROWS == 5238
    assert sum(1 for c in calls if c.five_prime_end is not None) == 4560
    assert sum(1 for c in calls if c.three_prime_end is not None) == 5212
    assert sum(1 for c in calls if c.five_prime_utr_flag is not None) == 141
    assert {c.five_prime_utr_flag for c in calls} == {None, _FLAG}
    assert sum(1 for c in calls if c.strand == "-") == 2616
    assert max(c.five_prime_utr_length or 0 for c in calls) == 990
    assert max(c.three_prime_utr_length or 0 for c in calls) == 1461
    ledger = n.release_ledger("d", rows, len(calls), n.TABLE_S4_SHA256)
    assert (ledger.rows_without_level, ledger.rows_without_boundary) == (1505, 1366)
    assert ledger.rows_with_neither == 740
    # The printed order of SGD_Start and SGD_End agrees with the W or C of the name.
    for row in rows:
        if row.name.startswith("Y"):
            assert (row.name[6] == "W") == (row.sgd_start < row.sgd_end)
    for call in calls:
        assert call.end is not None
        start_codon, stop = (
            (call.start, call.end) if call.strand == "+" else (call.end, call.start)
        )
        if call.five_prime_utr_length is not None:
            assert call.five_prime_end is not None
            assert abs(start_codon - call.five_prime_end) == call.five_prime_utr_length
        if call.three_prime_utr_length is not None:
            assert call.three_prime_end is not None
            assert abs(call.three_prime_end - stop) == call.three_prime_utr_length


@pytest.mark.data
@_NEEDS_RAW
def test_the_held_out_tables_have_the_rows_the_ledger_states() -> None:
    with zipfile.ZipFile(Path(_RAW, n.ZIP_RELPATH)) as archive:
        books = {
            table.member: xlrd.open_workbook(file_contents=archive.read(table.member))
            for table in n.HELD_OUT_TABLES
        }
    go_rows = 0
    for name in ("High", "Meidum", "Low", "None"):
        sheet = books["TableS2.xls"].sheet_by_name(name)
        header = next(
            r for r in range(sheet.nrows) if sheet.cell_value(r, 0) == "GO-ID"
        )
        go_rows += sheet.nrows - header - 1
    counted = {
        "TableS2.xls": go_rows,
        "TableS3.xls": books["TableS3.xls"].sheet_by_index(0).nrows - 3,
        "TableS5.xls": books["TableS5.xls"].sheet_by_index(0).nrows - 4,
        "TableS6.xls": books["TableS6.xls"].sheet_by_index(0).nrows - 2,
    }
    assert counted == {table.member: table.n_rows for table in n.HELD_OUT_TABLES}
    for table in n.HELD_OUT_TABLES:
        assert books[table.member].sheet_by_index(0).cell_value(0, 0) == table.title


@pytest.mark.data
@pytest.mark.skipif(
    not osp.isdir(osp.join(_LIBRARY, n.CITATION_KEY)),
    reason="Nagalakshmi 2008 library mirror not on disk",
)
def test_every_quote_reads_back_from_the_sha256_pinned_ocr() -> None:
    assert n.audit_quotes(_REAL_DATA_ROOT) == []
