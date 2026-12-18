# torchcell/datasets/scerevisiae/mira2010
# [[torchcell.datasets.scerevisiae.mira2010]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/datasets/scerevisiae/mira2010
# Test file: tests/torchcell/datasets/scerevisiae/test_mira2010.py
r"""Mira 2010 acetic acid susceptibility screen (env x geno -> ordinal response).

Mira et al. 2010 (Microbial Cell Factories 9:79, doi:10.1186/1475-2859-9-79;
PMC2972246) screened the BY4741 EUROSCARF HAPLOID single-deletion collection for
susceptibility to acetic acid (70, 90 and 110 mM) on MM4 agar at pH 4.5, 30 C, by
96-pin spotting against the parental strain. Every screened strain is a single-gene
KanMX deletion in BY4741.

WHAT THE RELEASE CARRIES -- Additional file 1 (Table S1, ``si/si1.xls``), one sheet
with a ``Gene`` / ``Function`` / ``Susceptibility to acetic acid`` header on sheet row
5 and 692 rows below it (counted from the pinned bytes):

    32   blank rows
    24   functional-class headings (a name in ``Gene``, nothing else)
    636  gene rows (a token and a function text), of which
         629 carry a grade (311 ``+``, 318 ``++``)
         7   carry NO grade (ATP4, PDC1, VPS36, ECM31, YBR204C, VPS66, YPR087W)

Only susceptible mutants are listed; the roughly 4,500 screened strains with no
phenotype are not released by name, so no ``no_change`` record exists to store. The
paper's prose says 648 mutants; the file holds 636 gene rows and the file is the count.

READOUT -- an ORDINAL grade stored as one, at the dose where the grades differ. The
sheet's own footnote (``_SCORING``) defines ``++`` as no growth at any concentration
tested and ``+`` as growth reduced against the parental strain at 70 mM with no growth
at 90 mM. Both grades therefore read "no growth" at 90 and 110 mM, and 70 mM is the one
dose at which the released symbol distinguishes anything: ``+`` is a partial deficit
(``ResponseCategory.reduced``, rank 1.0) and ``++`` is abolished growth
(``severely_reduced``, rank 2.0). Each stored row is ONE record on the 70 mM plate;
the 90 and 110 mM outcomes the symbol also implies are stated in
``MEASUREMENT_UNITS`` and are not expanded into records the release does not list.
The reference is the parental BY4741 on the same plate, rank 0.0 /
``no_change``; the source has no symbol for it, so its ``category_label`` is None.

THE 7 UNGRADED ROWS ARE STORED. The table's title is the call: it lists the mutants
"found to be more susceptible to the acid than the parental strain" (``_LISTING``),
so a listed gene with an empty grade cell is an UNGRADED hit, which is exactly
``ResponseCategory.sensitive``. Those records carry ``category=sensitive``,
``category_label=None``, ``environment_response=None`` and a typed
``ProvenanceGap(field="environment_response", not_reported_by_primary)``: no severity
is invented for them and no row is dropped.

SOURCE REPETITIONS. Ten tokens are listed more than once among the graded rows (ATP11,
CBF1, SEC22, VPS5, VPS52, MRPL36, MRPL49 three times, MRPL8, RPS1B, YBR197C): 629
graded rows over 618 distinct tokens. SEC22, VPS52, MRPL36 and MRPL49 carry BOTH
grades, and those rows are separate records. A row that repeats an EARLIER row's token
AND grade is the same call printed again and is not stored a second time (below). The
ledger beside ``processed/`` lists every repeated token with its grades in sheet order.

SEVEN OF THOSE REPETITIONS ARE ONE CALL PRINTED TWICE, and nothing in the release says
otherwise (2026-12-17, against the pinned ``si1.xls``). A record is a function of the
token and the grade alone, so a token listed twice with one grade would give two
byte-identical records, one ``Experiment`` content id and one graph node. Seven pairs do
that (sheet rows, one-based; ``Gene`` / grade / functional heading):

    rows  40,  41   ATP11    ++   Mitochondrial function (both)
    rows  88, 190   CBF1     ++   "Chromatin remodelling, nucleic acid metabolism and
                                  transcription" / "Transcription factors"
    rows 409, 410   VPS5     ++   Intracellular traficking and protein sorting (both)
    rows 451, 452   MRPL49   +    Protein synthesis (both)
    rows 455, 456   MRPL8    +    Protein synthesis (both)
    rows 478, 479   RPS1B    +    Protein synthesis (both)
    rows 624, 625   YBR197C  +    Unknown (both)

Compared cell by cell across all four released columns, the cell formatting and the
heading each row sits under: ``Gene`` and ``Susceptibility to acetic acid`` are equal in
every pair; the unnamed fourth column is empty on every row of the sheet; the bold flag
(the only released second observation) is off on all 14 rows, the fonts are the same
within each pair, no row is hidden and the sheet has no cell notes; the one row-height
difference (CBF1, 1040 against 780 twips) follows its wrapped ``Function`` text. ATP11,
MRPL49, MRPL8 and RPS1B are adjacent rows equal in every cell. The other three differ
only in annotation, which the sheet's own
footnote 1 ("Biological function is based on the information available in SGD
(www.yeastgenome.org)") marks as SGD text, not a measurement: CBF1 row 190's
``Function`` is row 88's cut short (it ends "required for nucleosome positioning at this
motif;" without "targets Isw1p to DNA"), VPS5 row 410 prefixes "Nexin-1 homolog" to
row 409's text, and YBR197C row 624 ends in "; " where row 625 ends in "function". CBF1
is the one gene listed under two functional headings, which the paper's clustering
explains: "Clustering of the genes required for maximal tolerance to acetic acid, based
on their biological function, was performed according to the MIPS functional catalogue"
and a catalogue class is an annotation of the gene, not a second strain. The paper
calls the table a gene list ("A full list of the genes whose deletion increased yeast
susceptibility to acetic acid is available in Additional file 1, Table S1"), and its
prose repeats a token the same way ("(HXK2, PFK1, GCR2, TYE7, GCR1, TYE7)").

Not verifiable from the release, and stated rather than assumed: SEC22, VPS52, MRPL36
and MRPL49's third row (453, ``++``) show the table does list some tokens twice with
DIFFERENT grades, which cannot be one call printed twice; the release does not say what
they are. Whether any of the seven identical pairs is likewise a second plate position
that happened to agree cannot be decided from the bytes, and no released column would
tell the two apart, so no synthetic discriminator is invented.

THE CONSEQUENCE (owner ruling, 2026-12-17: "yes we shouldn't be too literal and store
duplicates"): the call is stored ONCE, from the first row that prints it, and the later
row builds no record. The rule is read from the data (an earlier gene row with the same
token and the same grade), not from a list of the seven, so a repeat with a different
grade stays its own record. Every skipped row is written to
``preprocess/dropped_records.json`` with its sheet row, token, grade, the heading it
sat under and the sheet row it repeats. 636 gene rows -> 629 records, 7 skipped, and
the store's 629 records are 629 distinct ``Experiment`` content ids.

RELEASED BUT NOT STORED ON A RECORD (stated, not silent):
- The BOLD flag. The footnote says genes "whose elimination was found to slightly
  affect growth in the absence of acetic acid ... are highlighted in bold". That is a
  second observation in a DIFFERENT environment (the acid-free control plate), released
  as cell formatting on 25 graded rows (19 ``++``, 6 ``+``). The schema has no slot for
  it on an acetic-acid record, so the ledger lists the 25 tokens
  (``control_growth_slightly_reduced``) and no record is made of them here.
- The ``Function`` text and the functional-class headings are SGD/MIPS annotation, not
  measurements; the headings are listed in the ledger.
- Additional file 3 (Table S2, transcription factor to target-gene lists) is a derived
  regulatory annotation of the same gene list and Additional file 2 is a figure;
  neither holds a per-strain measurement.

ENVIRONMENT -- ``MM4_AGAR`` is built from the recipe the Methods state per liter
(``_MEDIUM``) plus the 2% agar row (``_AGAR``). The acidification is a typed
``EnvironmentPhysicalPerturbation(factor=ph, magnitude=4.5 pH, agent=hydrochloric
acid)`` (``_PH``), never part of the medium's name, and acetic acid is a
``SmallMoleculePerturbation`` at 70 mM. Both ride on the treated AND the reference
environment, because the comparator is the parental strain under the same acid.

TYPED ABSENCES -- ``n_samples`` and ``sample_unit`` are
``ProvenanceGap(not_reported_by_primary)``: the screening Methods state no replicate
count (the paper's only replicate statement, "in duplicates", belongs to the sugar
uptake assay). ``duration_hours`` is None: the Methods give "2 or 3 days" chosen
"Depending on the severity of growth inhibition" (``_DURATION``) and release no
per-strain value, so neither end is asserted for a record.

GENE IDENTITY -- every stored gene row is one record under the token its ``Gene`` cell
releases, verbatim after stripping whitespace. An upper-case S288C systematic name
goes on ``KanMxDeletionPerturbation``; any other token (a gene symbol, or the three
lower-case-strand tokens ``YJR096w``, ``YGL262w``, ``YNL208w``) goes on
``ReleasedIdentifierPerturbation`` exactly as printed. No genome is consulted: nothing
is renamed, merged or dropped for its name (the one skip is the repeated call above).

DATA SOURCE -- ``si/si1.xls`` in ``$DATA_ROOT/torchcell-raw/<CITATION_KEY>/``,
retrieved from the PMC open-data bucket (``TABLE_S1_URL``) and sha256-pinned. A build
reads the mirror and goes to the bucket only when the mirror does not hold the file.
"""

import logging
import os
import os.path as osp
import pickle
import re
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
    ComponentDefinition,
    Compound,
    Concentration,
    ConcentrationUnit,
    Environment,
    EnvironmentPhysicalPerturbation,
    EnvironmentResponseExperiment,
    EnvironmentResponseExperimentReference,
    EnvironmentResponsePhenotype,
    Experiment,
    ExperimentReference,
    Genotype,
    KanMxDeletionPerturbation,
    MeasurementType,
    Media,
    MediaComponent,
    MediaComponentRole,
    PhysicalFactor,
    Publication,
    ReferenceGenome,
    ReleasedIdentifierPerturbation,
    ReleasedKind,
    ResponseCategory,
    SmallMoleculePerturbation,
    Temperature,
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

DOI = "10.1186/1475-2859-9-79"
CITATION_KEY = "miraGenomewideIdentificationSaccharomyces2010"

PAPER_MD = "paper.md"
PAPER_MD_SHA256 = "a59bb1a2be83fa383bf90f2181b84d00ff9cf8f23d6071d15217028c96db973d"

#: Additional file 1 (Table S1), the one raw file the loader consumes.
TABLE_S1_FILENAME = "si1.xls"
TABLE_S1_SHA256 = "8588198e77fb2367e324bdf170fce214a9ed2d0270de8d0fb319a4ae1b0a88b1"
TABLE_S1_RELPATH = f"si/{TABLE_S1_FILENAME}"
TABLE_S1_URL = (
    "https://pmc-oa-opendata.s3.amazonaws.com/PMC2972246.1/1475-2859-9-79-S1.XLS"
)
TABLE_S1_SHEET = "Sheet1"
#: Zero-based sheet row of the header, and the three header cells as released (the
#: trailing ``1`` and ``2`` are the footnote marks).
TABLE_S1_HEADER_ROW = 4
TABLE_S1_HEADER = ("Gene", "Function1", "Susceptibility to acetic acid2")

RAW_MIRROR_REL = f"torchcell-raw/{CITATION_KEY}"
LEDGER_FILENAME = "release_ledger.json"
DROPPED_RECORDS_FILENAME = "dropped_records.json"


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
            page="Microb Cell Fact 2010 9:79",
        ),
    )


def _sv_table(value: Any, quote: str, note: str | None = None) -> SourcedValue:
    """A value sourced from a cell of the pinned Table S1 workbook."""
    return SourcedValue(
        value=value,
        quote=quote,
        note=note,
        provenance=Provenance(
            source_uri=TABLE_S1_RELPATH,
            citation_key=CITATION_KEY,
            sha256=TABLE_S1_SHA256,
            method="xlrd read of the released .xls (raw mirror)",
            page="Sheet1, footnote rows above the header",
        ),
    )


_BACKGROUND = _sv(
    "BY4741",
    "The parental strain Saccharomyces cerevisiae BY4741 (MATa, his3Δ1, leu2Δ0, "
    "met15Δ0, ura3Δ0) and the EUROSCARF collection of derived mutant strains, "
    "containing all the nonessential open reading frames replaced by the KanMX "
    "cassette, were used in this study.",
)

_MEDIUM = _sv(
    "MM4",
    "MM4 liquid medium that contains, per liter: 1.7 g yeast nitrogen base without "
    "amino acids or $\\mathrm{NH}_{4}^{+}$ (Difco Laboratories, Detroit, Mich.), 20 g "
    "glucose (Merck), 2.65 g $(\\mathrm{NH}_{4})_{2}\\mathrm{SO}_{4}$ (Merck), 20 mg "
    "methionine, 20 mg histidine, 60 mg leucine, 20 mg uracil, 40 mg tryptophan and "
    "30 mg lysine (all from Sigma; Spain).",
    note="the source writes the amino acids without a stereo prefix; they are stored "
    "as the L forms, the proteinogenic supplements BY4741's auxotrophies require. "
    "Amounts in mg per liter are stored in g/L (the library has no mg/L unit)",
)

_AGAR = _sv(
    2.0,
    "Using a 96-pin replica platter, the cells were spotted onto the surface of MM4 "
    "agarised medium (2% agar).",
)

_PH = _sv(
    4.5,
    "This growth medium, acidified with HCl until pH 4.5, was either or not "
    "supplemented with acetic acid at final concentrations of 70, 90 or 110 mM.",
    note="the pH and its agent ride on BOTH the treated and the reference "
    "environment. The same Methods paragraph states the acetic acid stock was "
    "adjusted to pH 4.5 with NaOH, raising sodium from 1.7 mM to at most 3.9 mM at "
    "110 mM acid; the sodium at 70 mM is not stated and is not modeled",
)

_DOSES = _sv(
    (70.0, 90.0, 110.0),
    "This growth medium, acidified with HCl until pH 4.5, was either or not "
    "supplemented with acetic acid at final concentrations of 70, 90 or 110 mM.",
    note="the three screened doses; the stored records sit at 70 mM, see _SCORING",
)

_TEMPERATURE = _sv(
    30.0,
    "Depending on the severity of growth inhibition, the plates were incubated at "
    "$30^{\\circ}\\mathrm{C}$ for 2 or 3 days.",
)

_DURATION = _sv(
    (48.0, 72.0),
    "Depending on the severity of growth inhibition, the plates were incubated at "
    "$30^{\\circ}\\mathrm{C}$ for 2 or 3 days.",
    note="a per-plate choice with no per-strain value released, so "
    "Environment.duration_hours is None for every record rather than either end",
)

_ASSAY = _sv(
    AssayType.spot_dilution,
    "Using a 96-pin replica platter, the cells were spotted onto the surface of MM4 "
    "agarised medium (2% agar).",
    note="a single-density 96-pin stamp read as spot growth; spot_dilution is the "
    "closest AssayType member and the difference (no dilution series) is recorded here",
)

_SCREEN_DESIGN = _sv(
    "mutant against the parental strain BY4741 at the same acetic acid dose",
    "based on the comparison of the susceptibility to acetic acid (70, 90 and 110 mM, "
    "at pH 4.5) of the mutants of the EUROSCARF haploid collection (approximately "
    "5100 mutants individually deleted for non-essential genes) with the parental "
    "strain BY4741.",
)

_LISTING = _sv(
    ResponseCategory.sensitive,
    "those found to be more susceptible to the acid than the parental strain were "
    "selected and are listed.",
    note="why a listed gene with an EMPTY grade cell is an ungraded hit: the table "
    "lists only mutants more susceptible than the parental strain",
)

_CONTROL_FILTER = _sv(
    "bold = growth on the acid-free control plate slightly reduced against wild type",
    "The mutants whose growth in control agar plates was found to be slightly reduced "
    "compared to wild-type strain growth are highlighted in Additional file 1, Table "
    "S1.",
    note="released as bold formatting of the Gene cell; ledgered, not a record field",
)

_SCORING = _sv_table(
    {"+": ResponseCategory.reduced, "++": ResponseCategory.severely_reduced},
    "2 Two levels of susceptibility to acetic acid were considered: ++ - highly "
    "susceptible mutant (the mutant cells don't grow at any of the concentrations "
    "tested); + - susceptible mutant (the mutant cells exhibit a reduced growth than "
    "the parental strain at 70 mM of acetic acid. At 90 mM the mutant cells do not "
    "exhibit growth). Genes whose elimination was found to slightly affect growth in "
    "the absence of acetic acid, compared to the growth of the wild-type strain, are "
    "highlighted in bold.",
    note="at 70 mM the two grades are a partial deficit (+) and no growth (++); at 90 "
    "and 110 mM both read no growth, so 70 mM is the dose the stored grade describes",
)

#: The dose every stored record sits at (the first of ``_DOSES``; see ``_SCORING``).
RECORD_DOSE_MM = 70.0

#: The ordinal scale. The rank is what ``environment_response`` carries; the spacing
#: between ranks means nothing, which is what ``MeasurementType.ordinal`` records.
_RANK = {"+": 1.0, "++": 2.0}
_REFERENCE_RANK = 0.0
#: The released content of an empty grade cell on a gene row.
UNGRADED = ""

MEASUREMENT_UNITS = (
    "ordinal spot-growth susceptibility grade vs the parental BY4741 strain on MM4 "
    "agar (pH 4.5, HCl) with 70 mM acetic acid: 0 = the parental strain's growth, "
    "1 = (+) growth reduced against the parental strain at 70 mM (and none at 90 mM), "
    "2 = (++) no growth at 70 mM (nor at 90 or 110 mM). The rank is an ORDER, not a "
    "quantity. A listed gene with no released grade has no rank (typed gap) and the "
    "ungraded call 'sensitive'"
)

RETENTION_RULE = (
    "one record per released call of Table S1 under the 'Gene' token verbatim (whitespace "
    "stripped): an upper-case systematic name on KanMxDeletionPerturbation, any other "
    "token on ReleasedIdentifierPerturbation; no genome is consulted and nothing is "
    "renamed or merged; a token listed again with a DIFFERENT grade is another "
    "record, a token listed again with the SAME grade is the source printing one call "
    "twice and is stored once (the first printed row; the later row is listed in "
    "preprocess/dropped_records.json), and a gene row with an empty grade cell is "
    "stored as an ungraded 'sensitive' call"
)

#: Why a repeated (token, grade) row builds no record, written on each ledger entry.
PRINTED_TWICE_REASON = (
    "the source printed one call twice: this row repeats an earlier gene row's 'Gene' "
    "token and grade, the only cells that describe the measurement (the Function text "
    "is SGD annotation and the heading a MIPS class), so the call is stored once, "
    "from the earlier row"
)

#: An S288C systematic name, the form that goes on the placed deletion leaf.
_SYSTEMATIC_RE = re.compile(
    r"^(Y[A-P][LR]\d{3}[WC](-[A-Z])?|Q\d{4}|YNC[A-Q]\d{4}[WC])$"
)

_GL = ConcentrationUnit.g_per_l


def _component(
    name: str, role: MediaComponentRole, grams_per_liter: float
) -> MediaComponent:
    """One single-substance MM4 ingredient at its stated amount per liter."""
    return MediaComponent(
        compound=resolved_compound(name),
        role=role,
        concentration=Concentration(value=grams_per_liter, unit=_GL),
        provenance=[_MEDIUM],
    )


MM4_AGAR = Media(
    name="MM4 (solid, 2% agar; Mira 2010)",
    state="solid",
    is_synthetic=True,
    # the grouping label is the shared library medium MM4 derives from: SD is YNB
    # without amino acids + ammonium sulfate + glucose, and MM4 is that with its own
    # ammonium sulfate amount, the BY4741 supplements and agar. "MM4" stays in the name.
    base_medium="SD",
    components=[
        MediaComponent(
            compound=Compound(
                name="yeast nitrogen base (w/o amino acids and ammonium sulfate)"
            ),
            role=MediaComponentRole.other,
            concentration=Concentration(value=1.7, unit=_GL),
            definition=ComponentDefinition.composition_deferred,
            provenance=[_MEDIUM],
            note="Difco YNB without amino acids or ammonium: a defined vitamin, "
            "trace-metal and salt mix whose rows the paper does not restate",
        ),
        _component("D-glucose", MediaComponentRole.carbon_source, 20.0),
        _component("ammonium sulfate", MediaComponentRole.nitrogen_source, 2.65),
        _component("L-methionine", MediaComponentRole.amino_acid, 0.02),
        _component("L-histidine", MediaComponentRole.amino_acid, 0.02),
        _component("L-leucine", MediaComponentRole.amino_acid, 0.06),
        _component("uracil", MediaComponentRole.nucleobase, 0.02),
        _component("L-tryptophan", MediaComponentRole.amino_acid, 0.04),
        _component("L-lysine", MediaComponentRole.amino_acid, 0.03),
        MediaComponent(
            compound=resolved_compound("agar"),
            role=MediaComponentRole.gelling_agent,
            concentration=Concentration(
                value=_AGAR.value, unit=ConcentrationUnit.percent_w_v
            ),
            provenance=[_AGAR],
        ),
    ],
    provenance=[_MEDIUM, _AGAR],
)
"""MM4 agar as the Methods state it: the screening plates of Mira 2010."""


def _screen_gaps() -> list[ProvenanceGap]:
    """The two replicate-design fields the screen never reports (fresh per phenotype)."""
    return [
        ProvenanceGap(
            field="n_samples", reason=ProvenanceGapReason.not_reported_by_primary
        ),
        ProvenanceGap(
            field="sample_unit", reason=ProvenanceGapReason.not_reported_by_primary
        ),
    ]


def raw_mirror_dir(data_root: str | None = None) -> str:
    """``$DATA_ROOT/torchcell-raw/miraGenomewideIdentificationSaccharomyces2010``."""
    return osp.join(data_root or os.environ["DATA_ROOT"], RAW_MIRROR_REL)


class TableFormatError(RuntimeError):
    """Table S1 does not have the sheet, header or row shape the loader pins."""


class GeneRow(BaseModel):
    """One gene row of Table S1 as released."""

    sheet_row: int = Field(description="one-based row number in the worksheet")
    token: str = Field(description="the 'Gene' cell, whitespace stripped")
    grade: str = Field(description="'+', '++' or '' (an empty grade cell)")
    bold: bool = Field(description="the Gene cell is set in a bold font")
    heading: str = Field(description="the functional-class heading the row sits under")


class ParsedTable(BaseModel):
    """Every row below the header, sorted into the three kinds the sheet holds."""

    n_rows_below_header: int
    n_blank_rows: int
    headings: list[str] = Field(description="functional-class heading rows, in order")
    genes: list[GeneRow]


def read_table_s1(path: str) -> ParsedTable:
    """Read Table S1, refusing an unexpected sheet, header, row shape or grade."""
    book = xlrd.open_workbook(path, formatting_info=True)
    if book.sheet_names() != [TABLE_S1_SHEET]:
        raise TableFormatError(f"Table S1 sheets {book.sheet_names()}")
    sheet = book.sheet_by_index(0)
    header = tuple(sheet.cell_value(TABLE_S1_HEADER_ROW, c) for c in range(3))
    if header != TABLE_S1_HEADER:
        raise TableFormatError(f"Table S1 header {header}")
    n_blank = 0
    headings: list[str] = []
    genes: list[GeneRow] = []
    heading: str | None = None
    for r in range(TABLE_S1_HEADER_ROW + 1, sheet.nrows):
        where = f"Table S1 sheet row {r + 1}"
        token, function, grade = (str(sheet.cell_value(r, c)).strip() for c in range(3))
        if not token and not function and not grade:
            n_blank += 1
            continue
        if not token:
            raise TableFormatError(f"{where}: cells without a 'Gene' token")
        if not function:
            if grade:
                raise TableFormatError(
                    f"{where}: {token!r} has grade {grade!r} and no function text"
                )
            headings.append(token)
            heading = token
            continue
        if grade != UNGRADED and grade not in _RANK:
            raise TableFormatError(
                f"{where}: grade {grade!r} for {token!r} is not one of "
                f"{sorted(_RANK)} or empty"
            )
        if heading is None:
            raise TableFormatError(f"{where}: {token!r} sits under no heading row")
        font = book.font_list[book.xf_list[sheet.cell_xf_index(r, 0)].font_index]
        genes.append(
            GeneRow(
                sheet_row=r + 1,
                token=token,
                grade=grade,
                bold=bool(font.bold),
                heading=heading,
            )
        )
    return ParsedTable(
        n_rows_below_header=sheet.nrows - TABLE_S1_HEADER_ROW - 1,
        n_blank_rows=n_blank,
        headings=headings,
        genes=genes,
    )


class RepeatedToken(BaseModel):
    """One token the table lists more than once, with every grade it carries."""

    token: str
    grades: list[str] = Field(description="the grade cells in sheet order")


class PrintedTwiceRow(BaseModel):
    """One gene row that repeats an earlier row's call and builds no record."""

    sheet_row: int = Field(description="one-based sheet row of the skipped row")
    token: str
    grade: str
    heading: str = Field(description="the heading the skipped row sits under")
    duplicates_sheet_row: int = Field(
        description="one-based sheet row of the earlier row whose record is stored"
    )
    reason: str


class DroppedRecords(BaseModel):
    """``preprocess/dropped_records.json``: every gene row that builds no record."""

    dataset: str
    rule: str
    source_records: int = Field(description="gene rows of Table S1")
    kept_records: int
    dropped_records: int
    printed_twice: list[PrintedTwiceRow]


def split_printed_twice(
    genes: list[GeneRow],
) -> tuple[list[GeneRow], list[PrintedTwiceRow]]:
    """Keep the first row of each (token, grade); a later one is the same call again."""
    first: dict[tuple[str, str], GeneRow] = {}
    kept: list[GeneRow] = []
    skipped: list[PrintedTwiceRow] = []
    for row in genes:
        key = (row.token, row.grade)
        if key in first:
            skipped.append(
                PrintedTwiceRow(
                    sheet_row=row.sheet_row,
                    token=row.token,
                    grade=row.grade,
                    heading=row.heading,
                    duplicates_sheet_row=first[key].sheet_row,
                    reason=PRINTED_TWICE_REASON,
                )
            )
            continue
        first[key] = row
        kept.append(row)
    return kept, skipped


class ReleaseLedger(BaseModel):
    """The build's accounting, written beside ``processed/``.

    Row counts (``n_gene_rows``, ``n_graded``, ``n_ungraded``, ``repeated``) describe the
    release; ``n_records`` and the two placement counts describe the stored records,
    which are the gene rows less ``n_dropped_records`` calls printed twice.
    """

    dataset: str
    rule: str
    n_rows_below_header: int
    n_blank_rows: int
    n_heading_rows: int
    n_gene_rows: int
    n_graded: dict[str, int]
    n_ungraded: int
    n_records: int
    n_dropped_records: int
    n_under_systematic_name: int
    n_under_released_symbol: int
    ungraded_tokens: list[str]
    repeated: list[RepeatedToken]
    control_growth_slightly_reduced: list[str] = Field(
        description="tokens of the gene rows set in bold (released, not a record field)"
    )
    headings: list[str]


def _released_deletion(
    token: str,
) -> KanMxDeletionPerturbation | ReleasedIdentifierPerturbation:
    """The deletion under the token the table releases."""
    if _SYSTEMATIC_RE.match(token):
        return KanMxDeletionPerturbation(
            systematic_gene_name=token, perturbed_gene_name=token
        )
    return ReleasedIdentifierPerturbation(
        systematic_gene_name=token,
        gene_namespace="scerevisiae_s288c_sgd_systematic",
        perturbed_gene_name=token,
        identifier_kind="gene name, as the table lists it",
        released_kind=ReleasedKind.deletion,
        cassette="KanMX",
    )


def build_ledger(dataset: str, table: ParsedTable) -> ReleaseLedger:
    """Account for every row below the header; a repeated call is not a second record."""
    kept, skipped = split_printed_twice(table.genes)
    by_token: dict[str, list[str]] = {}
    for row in table.genes:
        by_token.setdefault(row.token, []).append(row.grade)
    n_systematic = sum(bool(_SYSTEMATIC_RE.match(row.token)) for row in kept)
    return ReleaseLedger(
        dataset=dataset,
        rule=RETENTION_RULE,
        n_rows_below_header=table.n_rows_below_header,
        n_blank_rows=table.n_blank_rows,
        n_heading_rows=len(table.headings),
        n_gene_rows=len(table.genes),
        n_graded={
            grade: sum(row.grade == grade for row in table.genes) for grade in _RANK
        },
        n_ungraded=sum(row.grade == UNGRADED for row in table.genes),
        n_records=len(kept),
        n_dropped_records=len(skipped),
        n_under_systematic_name=n_systematic,
        n_under_released_symbol=len(kept) - n_systematic,
        ungraded_tokens=[row.token for row in table.genes if row.grade == UNGRADED],
        repeated=[
            RepeatedToken(token=token, grades=grades)
            for token, grades in by_token.items()
            if len(grades) > 1
        ],
        control_growth_slightly_reduced=[row.token for row in table.genes if row.bold],
        headings=table.headings,
    )


@register_dataset
class EnvChemgenMira2010Dataset(ExperimentDataset):
    """Acetic acid (70 mM, pH 4.5, MM4 agar) env x geno -> ordinal susceptibility."""

    organism = Organism.scerevisiae

    def __init__(
        self,
        root: str = "data/torchcell/env_chemgen_mira2010",
        io_workers: int = 0,
        transform: Callable[..., Any] | None = None,
        pre_transform: Callable[..., Any] | None = None,
        **kwargs: Any,
    ) -> None:
        """Initialize the dataset; every gene row is stored under its released token."""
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
        """Table S1, the one released file with per-strain calls."""
        return [TABLE_S1_FILENAME]

    def download(self) -> None:
        """Take Table S1 from the raw mirror, or the PMC bucket when the mirror lacks it."""
        import urllib.request

        os.makedirs(self.raw_dir, exist_ok=True)
        dest = osp.join(self.raw_dir, TABLE_S1_FILENAME)
        if osp.exists(dest):
            return
        mirror = osp.join(raw_mirror_dir(), TABLE_S1_RELPATH)
        if osp.exists(mirror):
            copy_verified(mirror, dest, TABLE_S1_SHA256)
            return
        log.info("raw mirror missing Table S1; fetching %s", TABLE_S1_URL)
        with urllib.request.urlopen(TABLE_S1_URL, timeout=180) as resp:
            data = resp.read()
        write_verified(data, dest, TABLE_S1_SHA256, TABLE_S1_URL)

    def _environment(self) -> Environment:
        """Aerobic MM4 agar at pH 4.5 (HCl) carrying 70 mM acetic acid, 30 C."""
        return Environment(
            media=MM4_AGAR,
            temperature=Temperature(value=_TEMPERATURE.value),
            perturbations=[
                SmallMoleculePerturbation(
                    compound=resolved_compound("acetic acid"),
                    concentration=Concentration(
                        value=RECORD_DOSE_MM, unit=ConcentrationUnit.millimolar
                    ),
                ),
                EnvironmentPhysicalPerturbation(
                    factor=PhysicalFactor.ph,
                    magnitude=Concentration(value=_PH.value, unit=ConcentrationUnit.ph),
                    agent=resolved_compound("hydrochloric acid"),
                ),
            ],
            aerobicity="aerobic",
        )

    def _reference(
        self, environment: Environment
    ) -> EnvironmentResponseExperimentReference:
        """Parental BY4741 on the same acid plate: rank 0, no source symbol."""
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
                assay_type=_ASSAY.value,
                environment_response=_REFERENCE_RANK,
                category=ResponseCategory.no_change,
                units=MEASUREMENT_UNITS,
                provenance_gaps=_screen_gaps(),
            ),
        )

    def _phenotype(self, grade: str) -> EnvironmentResponsePhenotype:
        """The graded call, or the ungraded hit with a typed gap on its rank."""
        if grade == UNGRADED:
            return EnvironmentResponsePhenotype(
                measurement_type=MeasurementType.ordinal,
                assay_type=_ASSAY.value,
                category=_LISTING.value,
                units=MEASUREMENT_UNITS,
                provenance_gaps=[
                    *_screen_gaps(),
                    ProvenanceGap(
                        field="environment_response",
                        reason=ProvenanceGapReason.not_reported_by_primary,
                        note="Table S1 lists the gene among the susceptible mutants "
                        "and leaves its grade cell empty",
                    ),
                ],
            )
        return EnvironmentResponsePhenotype(
            measurement_type=MeasurementType.ordinal,
            assay_type=_ASSAY.value,
            environment_response=_RANK[grade],
            category=_SCORING.value[grade],
            category_label=grade,
            units=MEASUREMENT_UNITS,
            provenance_gaps=_screen_gaps(),
        )

    def _experiment(
        self, *, row: GeneRow, environment: Environment
    ) -> EnvironmentResponseExperiment:
        """One env x geno -> susceptibility experiment for one gene row."""
        return EnvironmentResponseExperiment(
            dataset_name=self.name,
            genotype=Genotype(perturbations=[_released_deletion(row.token)]),
            environment=environment,
            phenotype=self._phenotype(row.grade),
        )

    @post_process
    def process(self) -> None:
        """Parse Table S1 into one record per call; write the LMDB and both ledgers."""
        verify_raw_files(self.raw_dir, {TABLE_S1_FILENAME: TABLE_S1_SHA256})
        # Parse BEFORE the store exists: a refusal must not leave an empty
        # ``processed/lmdb`` that a retry would serve as a built dataset.
        table = read_table_s1(osp.join(self.raw_dir, TABLE_S1_FILENAME))
        ledger = build_ledger(self.name, table)
        kept, skipped = split_printed_twice(table.genes)
        dropped = DroppedRecords(
            dataset=self.name,
            rule=RETENTION_RULE,
            source_records=len(table.genes),
            kept_records=len(kept),
            dropped_records=len(skipped),
            printed_twice=skipped,
        )

        pub_dump = Publication(doi=DOI, doi_url=f"https://doi.org/{DOI}").model_dump()
        environment = self._environment()
        ref_dump = self._reference(environment).model_dump()

        os.makedirs(self.preprocess_dir, exist_ok=True)
        os.makedirs(self.processed_dir, exist_ok=True)
        env = lmdb.open(osp.join(self.processed_dir, "lmdb"), map_size=int(1e11))
        with env.begin(write=True) as txn:
            for idx, row in enumerate(tqdm(kept, desc="Table S1")):
                experiment = self._experiment(row=row, environment=environment)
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
        with open(
            osp.join(self.preprocess_dir, DROPPED_RECORDS_FILENAME), "w"
        ) as handle:
            handle.write(dropped.model_dump_json(indent=2))
        log.info(
            "Wrote %d Mira2010 environment-response experiments to LMDB (%s graded, "
            "%d ungraded, %d tokens listed more than once, %d rows printing a call "
            "twice skipped)",
            ledger.n_records,
            ledger.n_graded,
            ledger.n_ungraded,
            len(ledger.repeated),
            ledger.n_dropped_records,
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
    root = osp.join(data_root, "data/torchcell/env_chemgen_mira2010")
    dataset = EnvChemgenMira2010Dataset(root=root)
    print(f"len = {len(dataset)}")
    print(dataset[0])


if __name__ == "__main__":
    main()
