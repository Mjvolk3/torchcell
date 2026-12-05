# torchcell/datasets/scerevisiae/sopko2006
# [[torchcell.datasets.scerevisiae.sopko2006]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/datasets/scerevisiae/sopko2006
# Test file: tests/torchcell/datasets/scerevisiae/test_sopko2006.py
r"""Sopko 2006 overexpression toxicity (plasmid gene addition -> ordinal growth score).

Sopko et al. 2006 (Molecular Cell 21:319-330, doi:10.1016/j.molcel.2005.12.011)
arrayed 5280 strains of Y4741, each carrying one yeast ORF as an amino-terminal
GST-6xHis fusion under the galactose-inducible GAL1/10 promoter on a 2 micron plasmid,
pinned the array to glucose and galactose, and confirmed the slow growers by serial
spot dilution against a strain carrying the empty plasmid pEGH. The spot dilutions
were scored on a number system from 1 (no growth) to 5 (wild-type growth).

WHAT THE RELEASE CARRIES -- per-strain values sit in two workbooks (counted from the
pinned bytes):

    si/si2.xls  Table S6  769 rows: Systematic Name, Standard Name, 'Toxic upon oe'
                Table S7  184 rows: 27 eye-scored morphological descriptors (Y/H/M/L)
                Table S8  120 rows: FACS DNA-content percentage shifts
    si/si3.xls  Table S9  768 rows: S-name, Name, 'Toxicity Score 1=dead', then the
                          authors' morphology summary, their FACS value, and columns
                          restating other studies' deletion phenotypes

WHAT IS STORED -- every toxicity score the release carries, 769 + 768 = 1537 records:
one per row of Table S6 and one per row of Table S9. The two tables are NOT copies of
each other. Table S9 lacks two Table S6 strains (YLR403W, YLR006C), repeats two rows
(YGR032W, YOR029W), and gives six strains a different score (YMR070W, YPL079W,
YPR011C, YLR054C, YDL188C, YOR170W); Table S6 lists YLR054C twice, under two standard
names. The paper names neither table as authoritative, so both are stored as released
and ``screen_id`` says which table a record came from (``"Table S6"`` or
``"Table S9"``; the paper describes ONE screen, so the field is naming the released
table and not a second experiment). A systematic name a table lists more than once is
one record per row, with the one-based sheet row in ``replicate_id``.

WHAT IS NOT STORED -- Table S7 (184 strain rows) and Table S8 (120 strain rows) are
morphology and cell-cycle phenotypes of a different kind; no served phenotype class
holds an eye-scored categorical morphology descriptor or a DNA-content shift, so they
are counted in the ledger (``n_released_rows_not_stored``) and left for a schema
decision. The Table S9 columns of the same kind are held out by the same rule; they
are cells of stored Table S9 rows, not extra rows. Its 'oe phenotype' column has a
morphology summary on 184 rows: 183 are Table S7 strains, and YMR052C-A ('hyperpol')
is not in Table S7, which lists YLR006C instead (a strain Table S9 lacks). Its 'FACS'
column has a value on 120 rows, the same 120 strains as Table S8 (9 of which Table S7
does not list, although the paper says the FACS strains were the 184 with a
morphological abnormality). The 'LF/GF?' (45 rows) and 'complex based on YPD?' (25
rows) columns are the authors' annotations, and the remaining Table S9 columns are
other publications' data. The 4511 strains of the array that were not toxic have no
released row: the release lists only the confirmed slow growers.

SCHEMA PLACEMENT -- existing classes only. The perturbation is a
``GeneAdditionPerturbation`` (an extra native copy on its own replicon; the promoter
and tag are in ``construct_name``, the replicon in ``replicon_statement``, and the
construct sequence is a typed gap). The inducer is a ``SmallMoleculePerturbation``
(galactose) on the environment, the one canonical encoding the schema sets out for an
inducible part. The readout is an ``EnvironmentResponsePhenotype`` with
``MeasurementType.ordinal`` and ``AssayType.spot_dilution``: ``environment_response``
is the released score verbatim (half steps included, which the legend does not
explain) and ``category_label`` the same score as the sheet prints it. The typed
``category`` (required of an ordinal readout) uses only what the source states: a
score of 1 is ``severely_reduced`` (the legend's "1 = dead"), every other released
score is ``reduced`` (each listed strain was "confirmed to be slow growing"), and no
finer severity is read into the steps between. The reference is the pEGH empty-vector
strain on the same galactose plate, carried as ``no_change`` with the legend's ``5``
as its label, the shape Smith 2006 uses for an ordinal census.

GENE IDENTITY -- ``systematic_gene_name`` is the systematic-name cell and
``perturbed_gene_name`` the standard-name cell, both verbatim after stripping
whitespace. No genome is consulted: nothing is renamed, merged or dropped. Table S6
marks 28 standard-name cells green ("dubious ORF") and one pink ("Ty element"); those
marks are in the ledger, not on a record.

DATA SOURCE -- ``si/si2.xls`` and ``si/si3.xls`` in
``$DATA_ROOT/torchcell-raw/<CITATION_KEY>/``, retrieved from the publisher's
supplementary CDN (``TABLE_S6_URL``, ``TABLE_S9_URL``) and sha256-pinned. A build
reads the mirror and goes to the CDN only when the mirror does not hold a file.
"""

import logging
import os
import os.path as osp
import pickle
from collections import Counter
from collections.abc import Callable
from typing import Any

import lmdb
import xlrd
from pydantic import BaseModel, Field
from tqdm import tqdm

from torchcell.data import (
    ExperimentDataset,
    Organism,
    copy_verified,
    post_process,
    verify_raw_files,
    write_verified,
)
from torchcell.datamodels.compound_identity import resolved_compound
from torchcell.datamodels.schema import (
    AssayType,
    Concentration,
    ConcentrationUnit,
    Environment,
    EnvironmentResponseExperiment,
    EnvironmentResponseExperimentReference,
    EnvironmentResponsePhenotype,
    Experiment,
    ExperimentReference,
    GeneAdditionPerturbation,
    Genotype,
    Localization,
    MeasurementType,
    Media,
    MediaComponent,
    MediaComponentRole,
    Publication,
    ReferenceGenome,
    ResponseCategory,
    SmallMoleculePerturbation,
)
from torchcell.datasets.dataset_registry import register_dataset
from torchcell.sequence.genome.registry import (
    SGD_S288C_R64,
    SGD_S288C_R64_GENBANK_ACCESSION,
)
from torchcell.verification.report import Provenance
from torchcell.verification.sourced import (
    ProvenanceGap,
    ProvenanceGapReason,
    SourcedValue,
)

logging.basicConfig(level=logging.INFO)
log = logging.getLogger(__name__)

DOI = "10.1016/j.molcel.2005.12.011"
CITATION_KEY = "sopkoMappingPathwaysPhenotypes2006"

PAPER_MD = "paper.md"
PAPER_MD_SHA256 = "f06e05a00957d83d20cb143ba27acd2cc8a4173dc409228e10c4286aeb33203a"
SI_MD = "si/si1.md"
SI_MD_SHA256 = "8edbf6d7597ab47ffa194b99adb4742486c901aa7ff0ab66e4bda06d76e86a73"

#: Supplemental workbook holding Tables S6, S7 and S8.
TABLE_S6_FILENAME = "si2.xls"
TABLE_S6_SHA256 = "6ee1d5d1a11a416e7c29c933f95e1a1f690f20d47e5b465bc07be555e555d053"
TABLE_S6_RELPATH = f"si/{TABLE_S6_FILENAME}"
TABLE_S6_URL = "https://ars.els-cdn.com/content/image/1-s2.0-S1097276505018538-mmc2.xls"
#: Supplemental workbook holding Table S9.
TABLE_S9_FILENAME = "si3.xls"
TABLE_S9_SHA256 = "2aea78de282098a8b1b98d9d086a2b30624f597e8f85534117ac5624f06f285e"
TABLE_S9_RELPATH = f"si/{TABLE_S9_FILENAME}"
TABLE_S9_URL = "https://ars.els-cdn.com/content/image/1-s2.0-S1097276505018538-mmc3.xls"

#: ``{raw file name: sha256}`` for the two files a build reads.
RAW_PINS: dict[str, str] = {
    TABLE_S6_FILENAME: TABLE_S6_SHA256,
    TABLE_S9_FILENAME: TABLE_S9_SHA256,
}

RAW_MIRROR_REL = f"torchcell-raw/{CITATION_KEY}"
LEDGER_FILENAME = "release_ledger.json"

#: The sheet names of each workbook, as released (trailing spaces and all).
SI2_SHEETS = [
    "Table S6 - 769 toxic genes",
    "Table S7 - 184 morph phenotype",
    "Table S8 -120 cell cycle arrest",
]
SI3_SHEETS = ["oe vs deletion phenotypes"]


class ScoreTableSpec(BaseModel):
    """Where one released toxicity-score table sits and what its header reads."""

    label: str = Field(description="the table's name; stored as `screen_id`")
    filename: str
    sheets: list[str] = Field(description="every sheet name of the workbook")
    sheet_index: int
    header_row: int = Field(description="zero-based sheet row of the header")
    header: tuple[str, str, str] = Field(
        description="the three leading header cells: systematic name, name, score"
    )
    read_marks: bool = Field(
        description="read the fill color of the standard-name cell (Table S6 legend)"
    )


TABLE_S6 = ScoreTableSpec(
    label="Table S6",
    filename=TABLE_S6_FILENAME,
    sheets=SI2_SHEETS,
    sheet_index=0,
    header_row=1,
    header=("Systematic Name", "Standard Name", "Toxic upon oe"),
    read_marks=True,
)
TABLE_S9 = ScoreTableSpec(
    label="Table S9",
    filename=TABLE_S9_FILENAME,
    sheets=SI3_SHEETS,
    sheet_index=0,
    header_row=1,
    header=("S-name", "Name", "Toxicity Score 1=dead"),
    read_marks=False,
)
SCORE_TABLES: tuple[ScoreTableSpec, ...] = (TABLE_S6, TABLE_S9)

#: The two tables of ``si2.xls`` whose rows are counted and not stored:
#: ``(label, sheet index, zero-based header row)``. Rows below the header with a
#: systematic name are strain rows.
UNSTORED_TABLES: tuple[tuple[str, int, int], ...] = (
    ("Table S7", 1, 6),
    ("Table S8", 2, 2),
)

#: Table S6 fill colors of the standard-name cell, by the workbook's palette index.
#: The sheet's own legend reads "green = dubious ORF" and "pink = Ty element".
NO_FILL_INDEX = 64
FILL_MARKS: dict[int, str] = {42: "dubious ORF", 47: "Ty element"}

SCORE_MIN = 1.0
SCORE_MAX = 5.0


def _sv(value: Any, quote: str, note: str | None = None) -> SourcedValue:
    """A value sourced from the mirrored OCR of the paper."""
    return SourcedValue(
        value=value,
        quote=quote,
        note=note,
        provenance=Provenance(
            source_uri=PAPER_MD,
            citation_key=CITATION_KEY,
            sha256=PAPER_MD_SHA256,
            method="MinerU OCR of the publisher PDF (library mirror)",
            page="Mol Cell 2006 21:319-330",
        ),
    )


def _sv_si(value: Any, quote: str, note: str | None = None) -> SourcedValue:
    """A value sourced from the mirrored OCR of the Supplemental Data PDF."""
    return SourcedValue(
        value=value,
        quote=quote,
        note=note,
        provenance=Provenance(
            source_uri=SI_MD,
            citation_key=CITATION_KEY,
            sha256=SI_MD_SHA256,
            method="MinerU OCR of the Supplemental Data PDF (library mirror)",
            page="Supplemental Data, Tables S1 and S2",
        ),
    )


_BACKGROUND = _sv(
    "Y4741",
    "Miniprep DNA was introduced into strain Y4741 by using a high-throughput "
    "adaptation of a lithium acetate transformation method (Gietz and Woods, 2002).",
    note="the strain name is stored as the paper prints it; _BACKGROUND_ORIGIN is "
    "the Supplemental Data's statement of what Y4741 is",
)

_BACKGROUND_ORIGIN = _sv_si(
    "S288C",
    "Y4741 is the parent strain for the yeast deletion consortium strains (S288C "
    "origin).",
    note="Table S1 of the same file gives the genotype 'MATa ura3Δ0 leu2Δ0 his3Δ1 "
    "met15Δ0' with the reference (Winzeler et al., 1999)",
)

_CONSTRUCT = _sv(
    "GAL1/10 promoter, amino-terminal GST fusion, multicopy plasmid",
    "Each strain carries a different yeast ORF tagged at its amino terminus with GST "
    "and expressed from the inducible GAL1/10 promoter on a multicopy plasmid (Zhu "
    "et al., 2001).",
)

_REPLICON = _sv_si(
    "2μ pGAL1/10-GST-6xHis",
    "| pEGH | 2μ pGAL1/10-GST-6xHis | (Zhu et al., 2000) |",
    note="Table S2's description of the empty vector the ORF library is built in; "
    "the value is GeneAdditionPerturbation.replicon_statement, verbatim",
)

_CONSTRUCT_NAME = _sv_si(
    "pGAL1/10-GST-6xHis-ORF",
    "each carrying a pGAL1/10-GST-6xHis-ORF plasmid.",
    note="the Supplemental Data's name for a library plasmid; the paper's OCR renders "
    "the same name as 'pGAL1/10-GST-63His-ORF'",
)

_ARRAY_SCREEN = _sv(
    "colony-area screen on glucose and galactose, repeated four times",
    "Using a VersArray Colony Arrayer (BioRad), the array was pinned to glucose or "
    "galactose containing medium. Digital photographs were taken after 2 or 3 days "
    "at 30ºC. The screen was repeated four times.",
    note="the PRIMARY screen that nominated 994 strains; its colony areas and p "
    "values are not released. The stored score is the confirmation spot dilution "
    "(_SCORING), whose temperature, duration and replicate count the paper does not "
    "state, so none of this sentence's values is asserted for a record",
)

_SCORING = _sv(
    (SCORE_MIN, SCORE_MAX),
    "Serial spot dilutions to glucose and galactose confirmed a slowgrowth phenotype "
    "relative to a strain carrying an empty control plasmid (pEGH). Inability to "
    "grow was scored based on a number system: 1 (no growth) to 5 (wt growth).",
    note="the assay, the scale and the reference strain (empty pEGH) in one "
    "statement. The released scores include half steps (1.5, 2.5, 3.5), which "
    "neither the paper nor the table legend explains; they are stored as released",
)

#: The legend cells of the Table S6 sheet, column E, by one-based sheet row. They
#: restate ``_SCORING`` and define the two fill colors ``FILL_MARKS`` reads.
SCALE_LEGEND_CELLS: dict[int, str] = {
    3: "growth assessment by spot dilution",
    4: "1 = dead",
    5: "5 = wild-type growth",
    7: "green = dubious ORF",
    8: "pink = Ty element",
}

_MEDIUM = _sv_si(
    "SG",
    "Minimal media supplemented with 2% dextrose (SD), raffinose (SR), or galactose "
    "(SG) and the appropriate amino acids were used for maintaining plasmids.",
    note="the only medium recipe the release states. The spot-dilution sentence "
    "(_SCORING) says only 'glucose and galactose'; SG is the galactose medium the "
    "plasmid-bearing strains are kept on, and reading the spot plates as SG is that "
    "inference, flagged for review. '2%' is stored as percent w/v. The amino acids "
    "are 'appropriate' and not listed, so no supplement component is asserted",
)

_LISTING = _sv(
    ResponseCategory.reduced,
    "769 strains were confirmed to be slow growing in the presence of galactose.",
    note="why every listed strain above a score of 1 is the typed call 'reduced': "
    "the tables list only strains confirmed slow growing against the empty-vector "
    "strain, and the legend grades no step between its two anchors",
)

#: The galactose level, which is both the carbon source and the inducer's dose.
GALACTOSE_PERCENT = 2.0

MEASUREMENT_UNITS = (
    "ordinal serial spot-dilution growth score on galactose (GAL1/10 induction) "
    "against a strain carrying the empty plasmid pEGH: 1 = dead (no growth), 5 = "
    "wild-type growth; released in half steps from 1 to 4. The score is an ORDER, "
    "not a quantity"
)

#: The reference strain's place on the scale, as the legend prints it.
REFERENCE_LABEL = "5"


def category_of(score: float) -> ResponseCategory:
    """The typed call for a released score: 1 is dead, anything else listed is slow."""
    if score == SCORE_MIN:
        return ResponseCategory.severely_reduced
    if score == SCORE_MAX:
        return ResponseCategory.no_change
    category: ResponseCategory = _LISTING.value
    return category


RETENTION_RULE = (
    "one record per row of Table S6 and per row of Table S9, under the systematic "
    "and standard names the row releases (whitespace stripped) and the released "
    "score; screen_id names the table; a systematic name a table lists more than "
    "once is one record per row with its sheet row in replicate_id; no genome is "
    "consulted, nothing is renamed, merged, deduplicated or dropped. Tables S7 and "
    "S8 (morphology descriptors, FACS shifts) are counted and not stored"
)

SG_SOLID = Media(
    name="SG (minimal medium + 2% galactose; Sopko 2006)",
    state="solid",
    is_synthetic=True,
    base_medium="SD",
    components=[
        MediaComponent(
            compound=resolved_compound("D-galactose"),
            role=MediaComponentRole.carbon_source,
            concentration=Concentration(
                value=GALACTOSE_PERCENT, unit=ConcentrationUnit.percent_w_v
            ),
            provenance=[_MEDIUM],
        )
    ],
    provenance=[_MEDIUM, _SCORING],
)
"""The galactose plates of the spot dilution. Solid because a spot dilution is read
on agar; the agar level and the minimal base's recipe are not stated."""


def _screen_gaps() -> list[ProvenanceGap]:
    """The replicate-design fields the spot dilution never reports (fresh per call)."""
    return [
        ProvenanceGap(
            field="n_samples", reason=ProvenanceGapReason.not_reported_by_primary
        ),
        ProvenanceGap(
            field="sample_unit", reason=ProvenanceGapReason.not_reported_by_primary
        ),
    ]


def _placement_gap() -> ProvenanceGap:
    """The typed absence of a construct sequence for a library plasmid."""
    return ProvenanceGap(
        field="placement",
        reason=ProvenanceGapReason.not_released_by_primary,
        looked_in=_REPLICON.provenance,
        note="Table S2 describes the vector as '2μ pGAL1/10-GST-6xHis' and cites Zhu "
        "et al. (2000); neither the paper nor its Supplemental Data deposits a "
        "plasmid sequence",
    )


def raw_mirror_dir(data_root: str | None = None) -> str:
    """``$DATA_ROOT/torchcell-raw/sopkoMappingPathwaysPhenotypes2006``."""
    return osp.join(data_root or os.environ["DATA_ROOT"], RAW_MIRROR_REL)


class TableFormatError(RuntimeError):
    """A workbook does not have the sheets, header or row shape the loader pins."""


class ScoreRow(BaseModel):
    """One row of a toxicity-score table as released."""

    table: str = Field(description="'Table S6' or 'Table S9'")
    sheet_row: int = Field(description="one-based row number in the worksheet")
    systematic_name: str = Field(description="first cell, whitespace stripped")
    standard_name: str = Field(description="second cell, whitespace stripped")
    score: float = Field(description="third cell, the released score")
    mark: str | None = Field(
        default=None,
        description="Table S6 legend meaning of the standard-name cell's fill color",
    )


def _open(path: str, sheets: list[str]) -> Any:
    """Open a workbook with formatting, refusing unexpected sheet names."""
    book = xlrd.open_workbook(path, formatting_info=True)
    if book.sheet_names() != sheets:
        raise TableFormatError(f"{osp.basename(path)} sheets {book.sheet_names()}")
    return book


def read_score_table(path: str, spec: ScoreTableSpec) -> list[ScoreRow]:
    """Read one score table; every row below the header is one strain row."""
    book = _open(path, spec.sheets)
    sheet = book.sheet_by_index(spec.sheet_index)
    header = tuple(str(sheet.cell_value(spec.header_row, c)) for c in range(3))
    if header != spec.header:
        raise TableFormatError(f"{spec.label} header {header}")
    rows: list[ScoreRow] = []
    for r in range(spec.header_row + 1, sheet.nrows):
        where = f"{spec.label} sheet row {r + 1}"
        systematic = str(sheet.cell_value(r, 0)).strip()
        standard = str(sheet.cell_value(r, 1)).strip()
        score = sheet.cell_value(r, 2)
        if not systematic or not standard:
            raise TableFormatError(f"{where}: a name cell is empty")
        if not isinstance(score, float) or not SCORE_MIN <= score <= SCORE_MAX:
            raise TableFormatError(
                f"{where}: score {score!r} for {systematic!r} is not a number in "
                f"[{SCORE_MIN}, {SCORE_MAX}]"
            )
        mark: str | None = None
        if spec.read_marks:
            fill = book.xf_list[
                sheet.cell_xf_index(r, 1)
            ].background.pattern_colour_index
            if fill != NO_FILL_INDEX:
                if fill not in FILL_MARKS:
                    raise TableFormatError(
                        f"{where}: fill color index {fill} is not in the legend"
                    )
                mark = FILL_MARKS[fill]
        rows.append(
            ScoreRow(
                table=spec.label,
                sheet_row=r + 1,
                systematic_name=systematic,
                standard_name=standard,
                score=score,
                mark=mark,
            )
        )
    return rows


def count_unstored_rows(path: str) -> dict[str, int]:
    """Strain rows of Tables S7 and S8 in ``si2.xls``: counted, never stored."""
    book = _open(path, SI2_SHEETS)
    counts: dict[str, int] = {}
    for label, sheet_index, header_row in UNSTORED_TABLES:
        sheet = book.sheet_by_index(sheet_index)
        if str(sheet.cell_value(header_row, 0)) != "Systematic Name":
            raise TableFormatError(f"{label} header row {header_row + 1}")
        counts[label] = sum(
            bool(str(sheet.cell_value(r, 0)).strip())
            for r in range(header_row + 1, sheet.nrows)
        )
    return counts


class RepeatedName(BaseModel):
    """A systematic name one table lists more than once."""

    table: str
    systematic_name: str
    sheet_rows: list[int]
    standard_names: list[str]
    scores: list[float]


class Discordance(BaseModel):
    """A systematic name whose released scores differ between the two tables."""

    systematic_name: str
    scores: dict[str, list[float]] = Field(description="table -> scores, sheet order")


class ReleaseLedger(BaseModel):
    """The build's accounting, written beside ``processed/``."""

    dataset: str
    rule: str
    n_rows: dict[str, int] = Field(description="score rows per stored table")
    n_records: int
    n_dropped_records: int
    score_counts: dict[str, dict[str, int]] = Field(
        description="table -> released score -> rows"
    )
    repeated: list[RepeatedName]
    only_in: dict[str, list[str]] = Field(
        description="table -> systematic names the other table does not list"
    )
    discordant: list[Discordance]
    marks: dict[str, list[str]] = Field(
        description="Table S6 legend mark -> systematic names (released, not a "
        "record field)"
    )
    n_released_rows_not_stored: dict[str, int] = Field(
        description="strain rows of the tables this loader counts and does not store"
    )


def repeated_names(rows: list[ScoreRow]) -> list[RepeatedName]:
    """Every (table, systematic name) with more than one row, in first-seen order."""
    grouped: dict[tuple[str, str], list[ScoreRow]] = {}
    for row in rows:
        grouped.setdefault((row.table, row.systematic_name), []).append(row)
    return [
        RepeatedName(
            table=table,
            systematic_name=name,
            sheet_rows=[row.sheet_row for row in group],
            standard_names=[row.standard_name for row in group],
            scores=[row.score for row in group],
        )
        for (table, name), group in grouped.items()
        if len(group) > 1
    ]


def build_ledger(
    dataset: str, rows: list[ScoreRow], unstored: dict[str, int]
) -> ReleaseLedger:
    """Account for every score row and for the rows counted and not stored."""
    labels = [spec.label for spec in SCORE_TABLES]
    by_table: dict[str, dict[str, list[float]]] = {label: {} for label in labels}
    for row in rows:
        by_table[row.table].setdefault(row.systematic_name, []).append(row.score)
    first, second = labels
    shared = [name for name in by_table[first] if name in by_table[second]]
    marks: dict[str, list[str]] = {mark: [] for mark in FILL_MARKS.values()}
    for row in rows:
        if row.mark is not None:
            marks[row.mark].append(row.systematic_name)
    return ReleaseLedger(
        dataset=dataset,
        rule=RETENTION_RULE,
        n_rows={label: sum(row.table == label for row in rows) for label in labels},
        n_records=len(rows),
        n_dropped_records=0,
        score_counts={
            label: {
                f"{score:g}": n
                for score, n in sorted(
                    Counter(row.score for row in rows if row.table == label).items()
                )
            }
            for label in labels
        },
        repeated=repeated_names(rows),
        only_in={
            first: [n for n in by_table[first] if n not in by_table[second]],
            second: [n for n in by_table[second] if n not in by_table[first]],
        },
        discordant=[
            Discordance(
                systematic_name=name,
                scores={first: by_table[first][name], second: by_table[second][name]},
            )
            for name in shared
            if set(by_table[first][name]) != set(by_table[second][name])
        ],
        marks=marks,
        n_released_rows_not_stored=unstored,
    )


def overexpression(row: ScoreRow) -> GeneAdditionPerturbation:
    """The plasmid-borne extra copy of the ORF a row names, under its released names."""
    return GeneAdditionPerturbation(
        systematic_gene_name=row.systematic_name,
        gene_namespace="scerevisiae_s288c_sgd_systematic",
        perturbed_gene_name=row.standard_name,
        source_organism="Saccharomyces cerevisiae",
        is_heterologous=False,
        localization=Localization.episomal_replicon,
        replicon_statement=_REPLICON.value,
        construct_name=_CONSTRUCT_NAME.value,
        placement=None,
        provenance_gaps=[_placement_gap()],
    )


@register_dataset
class OverexpressionToxicitySopko2006Dataset(ExperimentDataset):
    """GAL1/10 plasmid overexpression on galactose -> ordinal spot-dilution score."""

    organism = Organism.scerevisiae

    def __init__(
        self,
        root: str = "data/torchcell/overexpression_toxicity_sopko2006",
        io_workers: int = 0,
        transform: Callable[..., Any] | None = None,
        pre_transform: Callable[..., Any] | None = None,
        **kwargs: Any,
    ) -> None:
        """Initialize the dataset; every score row is stored under its released names."""
        super().__init__(root, io_workers, transform, pre_transform, **kwargs)

    @property
    def experiment_class(self) -> type[Experiment]:
        """Experiment schema class produced by this dataset."""
        return EnvironmentResponseExperiment

    @property
    def reference_class(self) -> type[ExperimentReference]:
        """Experiment-reference schema class produced by this dataset."""
        return EnvironmentResponseExperimentReference

    @property
    def raw_file_names(self) -> list[str]:
        """The two supplemental workbooks with per-strain toxicity scores."""
        return list(RAW_PINS)

    def download(self) -> None:
        """Take each workbook from the raw mirror, or the publisher CDN without it."""
        import urllib.request

        os.makedirs(self.raw_dir, exist_ok=True)
        for filename, relpath, url in (
            (TABLE_S6_FILENAME, TABLE_S6_RELPATH, TABLE_S6_URL),
            (TABLE_S9_FILENAME, TABLE_S9_RELPATH, TABLE_S9_URL),
        ):
            dest = osp.join(self.raw_dir, filename)
            if osp.exists(dest):
                continue
            mirror = osp.join(raw_mirror_dir(), relpath)
            if osp.exists(mirror):
                copy_verified(mirror, dest, RAW_PINS[filename])
                continue
            log.info("raw mirror missing %s; fetching %s", relpath, url)
            with urllib.request.urlopen(url, timeout=180) as resp:
                data = resp.read()
            write_verified(data, dest, RAW_PINS[filename], url)

    def _environment(self) -> Environment:
        """SG plates, with galactose also stated as the GAL1/10 inducer."""
        return Environment(
            media=SG_SOLID,
            perturbations=[
                SmallMoleculePerturbation(
                    compound=resolved_compound("D-galactose"),
                    concentration=Concentration(
                        value=GALACTOSE_PERCENT, unit=ConcentrationUnit.percent_w_v
                    ),
                )
            ],
            provenance_gaps=[
                ProvenanceGap(
                    field="temperature",
                    reason=ProvenanceGapReason.not_reported_by_primary,
                    looked_in=_ARRAY_SCREEN.provenance,
                    note="30 C is stated for the array screen's plates, not for the "
                    "confirmation spot dilution the score comes from",
                )
            ],
        )

    def _reference(
        self, environment: Environment
    ) -> EnvironmentResponseExperimentReference:
        """The empty-vector (pEGH) strain on the same plate: wild-type growth, '5'."""
        return EnvironmentResponseExperimentReference(
            dataset_name=self.name,
            genome_reference=ReferenceGenome(
                species="Saccharomyces cerevisiae",
                strain=_BACKGROUND.value,
                assembly_set=SGD_S288C_R64,
                assembly_accession=SGD_S288C_R64_GENBANK_ACCESSION,
            ),
            environment_reference=environment.model_copy(),
            phenotype_reference=EnvironmentResponsePhenotype(
                measurement_type=MeasurementType.ordinal,
                assay_type=AssayType.spot_dilution,
                category=ResponseCategory.no_change,
                category_label=REFERENCE_LABEL,
                units=MEASUREMENT_UNITS,
                provenance_gaps=_screen_gaps(),
            ),
        )

    def _experiment(
        self, *, row: ScoreRow, replicate_id: str | None, environment: Environment
    ) -> EnvironmentResponseExperiment:
        """One plasmid x galactose -> score experiment for one table row."""
        return EnvironmentResponseExperiment(
            dataset_name=self.name,
            genotype=Genotype(perturbations=[overexpression(row)]),
            environment=environment,
            phenotype=EnvironmentResponsePhenotype(
                measurement_type=MeasurementType.ordinal,
                assay_type=AssayType.spot_dilution,
                environment_response=row.score,
                category=category_of(row.score),
                category_label=f"{row.score:g}",
                units=MEASUREMENT_UNITS,
                screen_id=row.table,
                replicate_id=replicate_id,
                provenance_gaps=_screen_gaps(),
            ),
        )

    @post_process
    def process(self) -> None:
        """Parse both score tables into one record per row; write LMDB and ledger."""
        verify_raw_files(self.raw_dir, RAW_PINS)
        # Parse BEFORE the store exists: a refusal must not leave an empty
        # ``processed/lmdb`` that a retry would serve as a built dataset.
        rows: list[ScoreRow] = []
        for spec in SCORE_TABLES:
            rows.extend(read_score_table(osp.join(self.raw_dir, spec.filename), spec))
        unstored = count_unstored_rows(osp.join(self.raw_dir, TABLE_S6_FILENAME))
        ledger = build_ledger(self.name, rows, unstored)
        repeated = {(item.table, item.systematic_name) for item in ledger.repeated}

        pub_dump = Publication(doi=DOI, doi_url=f"https://doi.org/{DOI}").model_dump()
        environment = self._environment()
        ref_dump = self._reference(environment).model_dump()

        os.makedirs(self.preprocess_dir, exist_ok=True)
        os.makedirs(self.processed_dir, exist_ok=True)
        env = lmdb.open(osp.join(self.processed_dir, "lmdb"), map_size=int(1e11))
        with env.begin(write=True) as txn:
            for idx, row in enumerate(tqdm(rows, desc="Tables S6 and S9")):
                replicate_id = (
                    f"sheet row {row.sheet_row}"
                    if (row.table, row.systematic_name) in repeated
                    else None
                )
                experiment = self._experiment(
                    row=row, replicate_id=replicate_id, environment=environment
                )
                txn.put(
                    f"{idx}".encode(),
                    pickle.dumps(
                        {
                            "experiment": experiment.model_dump(),
                            "reference": ref_dump,
                            "publication": pub_dump,
                        }
                    ),
                )
        env.close()

        with open(osp.join(self.root, LEDGER_FILENAME), "w") as handle:
            handle.write(ledger.model_dump_json(indent=2))
        log.info(
            "Wrote %d Sopko2006 overexpression-toxicity experiments to LMDB (%s); "
            "counted and not stored: %s",
            ledger.n_records,
            ledger.n_rows,
            ledger.n_released_rows_not_stored,
        )

    def preprocess_raw(self, df: Any, preprocess: dict[str, Any] | None = None) -> Any:
        """Preprocessing is handled inside process() for this dataset."""
        return df

    def create_experiment(self) -> None:
        """Experiment construction is handled inline in process() for this dataset."""
        raise NotImplementedError


def main() -> None:
    """Build/load the dataset for interactive debugging."""
    from dotenv import load_dotenv

    load_dotenv()
    data_root = os.environ["DATA_ROOT"]
    root = osp.join(data_root, "data/torchcell/overexpression_toxicity_sopko2006")
    dataset = OverexpressionToxicitySopko2006Dataset(root=root)
    print(f"len = {len(dataset)}")
    print(dataset[0])


if __name__ == "__main__":
    main()
