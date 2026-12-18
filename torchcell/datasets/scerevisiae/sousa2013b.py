# torchcell/datasets/scerevisiae/sousa2013b
# [[torchcell.datasets.scerevisiae.sousa2013b]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/datasets/scerevisiae/sousa2013b
# Test file: tests/torchcell/datasets/scerevisiae/test_sousa2013b.py
r"""Sousa 2013 acetic-acid programmed-cell-death screen (env x geno -> survival call).

Sousa et al. 2013 (BMC Genomics 14:838, doi:10.1186/1471-2164-14-838; PMC4046756)
exposed the BY4741 EUROSCARF haploid deletion collection to 400 mM acetic acid in YPD
at pH 3.0 in 96-well plates and, after 100, 300 and 350 minutes, pinned a drop of every
well into acid-free YPD; a well with no increase in OD640 after 48 h was read as holding
no culturable cell (``_SCREEN_READOUT``). Additional file 3 (one sheet, ``Folha2``)
lists every strain the screen called, one row per strain, with the call in the
``Screening result`` column: ``+`` resistant or ``-`` sensitive (the sheet's own
legend). 38 of those rows also carry a second call in the ``Individual Test`` column,
the colony-forming-unit assay the authors ran on single strains.

READOUT -- an UNGRADED categorical call, stored on the served
``EnvironmentResponsePhenotype``: ``measurement_type=categorical``, ``category`` =
``ResponseCategory.resistant`` / ``sensitive`` (the members that exist for exactly
this, a hit call with no scored severity), ``category_label`` the sheet's own symbol,
``screen_id`` the sheet's own column header. No number is released, so
``environment_response`` is ``None``. ``assay_type`` is ``AssayType.other`` on both
columns: the strain is not grown in the acid, it is killed in it and the survivors are
grown out without it, which none of the growth-assay members describes; ``units``
states the readout in full. No schema change is made.

THE CALL IS MADE AT A TIME POINT, and the time is part of the environment
(``_CALL_RULE``): a mutant is sensitive when it has no culturable cell at 100 min, where
the wild type still has, and resistant when it still has culturable cells at both 300
and 350 min, where the wild type has none. So a ``-`` record's environment lasts 100 min
and its reference is the wild type that is still viable then; a ``+`` record's
environment lasts 350 min, the later of the two readings its call needs, and its
reference is the wild type that is no longer viable. The wild type's own state is the
reference phenotype's ``category_label`` (``viable`` / ``no longer viable``, the
paper's words) under ``ResponseCategory.no_change``.

ENVIRONMENT -- the shared ``media.YPD_LIQUID`` (the paper's 1% yeast extract, 2%
peptone, 2% glucose), acetic acid as a ``SmallMoleculePerturbation`` at its sourced
molarity, and the acidification as a typed ``EnvironmentPhysicalPerturbation(factor=ph,
magnitude=3.0, agent=hydrochloric acid)``. The screen's plates were not agitated and
the paper itself calls that "low oxygen availability" (``_SCREEN_AEROBICITY``), stored
as ``microaerobic``. The temperature of the ACID exposure in the screen is not stated:
30 C is given for the inoculum and for the acid-free recovery plates, never for the
treatment plate, so ``temperature`` is ``None`` with a typed
``ProvenanceGap(not_reported_by_primary)``. The individual test states 30 C and an
orbital shaker at 200 rpm (``_CFU_CONDITIONS``).

REPLICATES -- the screen states no replicate count, so ``n_samples`` and
``sample_unit`` are typed gaps on the screen records. The individual test states "at
least 3 independent experiments" (``_CFU_FIGURE_2``); the conservative lower end, 3, is
stored.

GENE IDENTITY -- every row is stored under the two names it releases, verbatim after
stripping surrounding whitespace (a trailing non-breaking space is common in the
sheet): the ``ORF name`` cell is the strain's identifier and the ``Gene`` cell is
``perturbed_gene_name``. An ``ORF name`` in the S288C systematic form goes on
``KanMxDeletionPerturbation``; any other spelling (``YDR322c-A``, ``YL011W``,
``YDL230``, ``YBL008w-A:``, ``YAL016C –B``) goes on ``ReleasedIdentifierPerturbation``
(kind ``deletion``, cassette KanMX) exactly as printed. No genome is consulted, nothing
is renamed, merged or dropped.

SOURCE REPETITIONS. Twelve ``ORF name`` values are listed on two rows each: ten twice
with the same call (nine ``+``, one ``-``), under two functional categories or two gene
names, and two (YJL151C, YMR282C) once as ``+`` and once as ``-``. A row that differs
from its twin in a released cell (the ``Gene`` spelling or a call) is its own record;
a row equal to an earlier row in every cell that describes the measurement (``Gene``,
``ORF name``, ``Screening result``, ``Individual Test``) is the same call printed again
and is not stored a second time (``printed_twice``, below). The ledger written beside
``processed/`` lists every repeated ORF with its sheet rows, gene names, categories and
calls, and every row not stored as a reprint with the row it repeats. The functional
category a row sits under is the authors' manual clustering, not a measurement, and is
kept in that ledger only.

TWO OF THOSE REPETITIONS ARE ONE MEASUREMENT PRINTED TWICE, and nothing in the release
says otherwise (measured cell by cell in the pinned ``si3.xlsx``, 2026-12-17). The
workbook has two sheets; ``Folha3`` is empty (``A1:A1``, no value), so every row is on
``Folha2``, whose used range is ``A1:AP2682`` (42 columns). GIS4 / YML006C on sheet rows
422 and 1444, and AIM29 / YKR074W on sheet rows 1420 and 1711, are EQUAL in all 42
columns: ``Gene``, ``ORF name`` and ``Screening result`` are byte-identical (``GIS4``,
``YML006C``, ``+``; ``AIM29``, ``YKR074W``, ``+``; no stray whitespace in any of the
four rows), ``Individual Test`` and the 38 columns after it are empty, and no cell
comment, hyperlink or merged range touches the four rows. They are the only two such
pairs among the 2,583 strain rows. The two rows of a pair differ in exactly two things,
neither of which names a measurement:

- the functional-category heading each row sits under: row 422 under ``Chromatin
  remodelling, nucleic acid metabolism and transcription`` (heading row 371) and row
  1444 under ``Signal transduction`` (heading row 1439); row 1420 under ``Response to
  stress`` (heading row 1315) and row 1711 under ``Function unknown`` (heading row
  1708). The heading is the authors' manual clustering, and the paper says that
  clustering was meant to file each gene once (``_CLUSTERING``): "manually clustered
  into functional categories, without repetitions". A strain under two headings is
  therefore one call filed twice, not a second screen, plate or time point, and the
  sheet releases no plate, well, replicate or screen column that could say otherwise;
- one cell's horizontal alignment (A1420 is left-aligned, A1711 has the default),
  which is formatting, not a released value.

The prose totals agree with one screen call per strain on the resistant side: the
2,159 resistant strains of ``_HIT_COUNTS`` are exactly the 2,159 distinct ORFs the sheet
calls ``+`` and never ``-`` (2,170 ``+`` rows, less 9 same-call repeats, these two pairs
among them, less YJL151C and YMR282C, which also carry a ``-``). The sensitive side
does not reconcile as cleanly (410 such ORFs against the prose's 409), so this count is
supporting arithmetic, not the proof; the proof is the 42 equal cells and the quoted
clustering rule.

THE REPRINT IS STORED ONCE (owner ruling, 2026-12-17: "yes we shouldn't be too literal
and store duplicates"). The rule is read off the data, not off a list: a strain row whose
``Gene``, ``ORF name``, ``Screening result`` and ``Individual Test`` cells (surrounding
whitespace stripped) equal those of an EARLIER strain row is not built into a record,
and the ledger's ``printed_twice`` entry names its sheet row, ORF, gene, call, the
heading it sat under and the sheet row it repeats. On the pinned release the rule
catches exactly rows 1444 (repeats 422, YML006C) and 1711 (repeats 1420, YKR074W), so
the first printed row of each pair is the stored record. Until this change both rows
were stored, as byte-identical experiment dumps that the graph collapsed to one node
each (a declared collision of 2). Nothing synthetic is added to either record. The
other ten repeated ORFs differ in a released cell (the ``Gene`` spelling, e.g. ``CAF 20``
/ ``CAF20`` and ``JIP4`` / ``YDR475C``, or the call), so the rule leaves both of their
rows as records, exactly as before.

COUNTS -- the sheet holds 2,583 strain rows: 2,170 ``+`` and 413 ``-`` (the paper's
prose says 2159 and 409, ``_HIT_COUNTS``; the sheet is what is stored). They carry 2,583
screening calls and 38 individual-test calls (32 ``+``, 6 ``-``), 2,621 released calls.
The store holds 2,587 records: 2,581 screening calls (the 2,583 rows less the two
reprinted rows) and 6 individual-test calls. 2,621 = 2,587 stored + 32 held out + the
2 screening calls on the reprinted rows, each already stored from its first printing.

HELD OUT, 32 individual-test calls -- every ``+`` in the ``Individual Test`` column.
The individual tests were run in two setups: Figure 2 (100 mM acetic acid for 100 min,
31 mutants) and Additional file 2 Figure S2C (120 mM for 120 min, 8 mutants). Figure 2's
caption names the six strains with lower viability, which are exactly the sheet's six
``-`` individual-test rows, so their dose and time are sourced. Which 8 of the 32 ``+``
strains were tested at 120 mM is drawn only in the figures' axis labels, which the
mirrored text does not carry, and a dose cannot be a typed gap on
``SmallMoleculePerturbation``. Those 32 calls therefore have no stated environment and
are held out, each listed in the ledger with the quotes, rather than stored at a
guessed dose; reading the strain names off the two figure images would admit them. The
strains the screen did not call (5080 analysed, ``_HIT_COUNTS``) are not listed in any
released file, so no record exists for them.

DATA SOURCE -- Additional file 3 (``12864_2013_5541_MOESM3_ESM.xlsx``) from the PMC
open-access bucket, held in ``$DATA_ROOT/torchcell-raw/<citation key>/si/si3.xlsx``
and sha256-pinned. The mirror is the source of record; the bucket URL is used only
when the mirror does not hold the file.
"""

import logging
import os
import os.path as osp
import pickle
import re
from collections.abc import Callable
from typing import Any

import lmdb
import openpyxl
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
from torchcell.datamodels.media import YPD_LIQUID
from torchcell.datamodels.schema import (
    AssayType,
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
    PhysicalFactor,
    Publication,
    ReferenceGenome,
    ReleasedIdentifierPerturbation,
    ReleasedKind,
    ResponseCategory,
    SampleUnit,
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

log = logging.getLogger(__name__)

DOI = "10.1186/1471-2164-14-838"
CITATION_KEY = "sousaGenomewideIdentificationGenes2013"

_PAPER_MD = "paper.md"
_PAPER_MD_SHA256 = "ddc6ab88eae4f688506d0dc3fe325798572dd0f4420246cbf93a67c011a599aa"
_SI2_DOCX = "si/si2.docx"
_SI2_DOCX_SHA256 = "81393d565b5b5507bfac1d2970b8c4cf490d231b79466b242508543efb11f0c2"

#: Additional file 3, the one released table: its name in ``raw/``, its path in the
#: raw mirror, its pin and the PMC open-access object it was retrieved from.
XLSX_FILENAME = "12864_2013_5541_MOESM3_ESM.xlsx"
XLSX_SHA256 = "3ae3ddc24cc7a11d5c35eeb40933a5263a7f097cc47a55322abc58bbd88a6f16"
XLSX_RAW_RELPATH = "si/si3.xlsx"
XLSX_URL = (
    "https://pmc-oa-opendata.s3.amazonaws.com/PMC4046756.1/"
    "12864_2013_5541_MOESM3_ESM.xlsx"
)

RAW_MIRROR_REL = f"torchcell-raw/{CITATION_KEY}"
_LEDGER_FILENAME = "dropped_records.json"


def _sv(value: Any, quote: str, note: str | None = None) -> SourcedValue:
    """A value sourced from the mirrored OCR of the paper."""
    return SourcedValue(
        value=value,
        quote=quote,
        note=note,
        provenance=Provenance(
            source_uri=_PAPER_MD,
            citation_key=CITATION_KEY,
            sha256=_PAPER_MD_SHA256,
            method="MinerU OCR of the publisher PDF (library mirror)",
            page="BMC Genomics 2013 14:838",
        ),
    )


_BACKGROUND = _sv(
    "BY4741",
    "The parental strain Saccharomyces cerevisiae BY4741 (MATa his3Δ1 leu2Δ0 met15Δ0 "
    "ura3Δ0) and the respective EUROSCARF collection of derived deletion mutant "
    "strains, containing all the non-essential open reading frames replaced by the "
    "KanMX cassette, were used",
)

_MEDIUM = _sv(
    YPD_LIQUID,
    "strains were transferred into 96-well plates with YPD (yeast extract $( 1 \\% )$ "
    ", bacto-peptone $( 2 \\% )$ and glucose $( 2 \\% ) ,$ ), and grown for an "
    "additional 24 hours at $3 0 ^ { \\circ } \\mathrm { C }$ (no agitation) to be used "
    "as inocula.",
    note="1% yeast extract, 2% peptone, 2% glucose in 96-well plates = the shared "
    "media.YPD_LIQUID. The 30 C here is the inoculum's, not the acid exposure's",
)

_SCREEN_TREATMENT = _sv(
    {"acetic_acid_mM": 400.0, "ph": 3.0, "ph_agent": "hydrochloric acid"},
    "$2 ~ \\mu \\mathrm { l }$ were transferred to new 96-well plates containing "
    "$1 5 0 ~ \\mu \\mathrm { L }$ of YPD medium adjusted to $\\mathrm { p H } 3 . 0$ "
    "with HCl, and with acetic acid at a final concentration of $4 0 0 ~ \\mathrm "
    "{ m M }$ .",
    note="the pH is a typed EnvironmentPhysicalPerturbation(factor=ph) whose agent is "
    "the HCl this sentence names; the next sentence adds that the 2 M acetic acid "
    "stock was itself adjusted to pH 3.0 with NaOH",
)

_SCREEN_READOUT = _sv(
    (100.0, 300.0, 350.0),
    "At different times of incubation (100, 300 and 350 minutes), a 96-pin replicator "
    "was used to transfer a drop (approximately $3 ~ \\mu \\mathrm { l }$ transfer "
    "volume) from each well into new 96-well plates containing YPD medium without "
    "acetic acid, and the plates were incubated at $3 0 ^ { \\circ } \\mathrm { C }$ "
    "for 48 hours. Optical density $\\left( \\mathrm { O D } _ { 6 4 0 \\ \\mathrm "
    "{ n m } } \\right)$ of the cultures was then read in a microplate reader "
    "(SpectraMax Plus, Molecular Devices) and the absence of any increase in "
    "$\\mathrm { O D } _ { 6 4 0 \\ \\mathrm { n m } }$ was interpreted as indicative "
    "of the absence of viable/culturable cells.",
    note="the three exposure times in minutes. The 30 C is the acid-free recovery "
    "plate's; no sentence gives the temperature of the acid exposure itself",
)

_CALL_RULE = _sv(
    {"-": 100.0, "+": 350.0},
    "Mutants that were not viable at a specific time point where the control strain "
    "remained viable $\\mathrm { { 1 0 0 } ~ m i n ) }$ were considered sensitive. In "
    "contrast, mutants that remained viable at both time points where the control "
    "strain was no longer viable (300 and $3 5 0 ~ \\mathrm { { m i n } }$ ) were "
    "considered resistant.",
    note="minutes of acid exposure at which each call is complete: sensitive at the "
    "100 min reading; resistant needs both the 300 and the 350 min reading, so 350, "
    "the later one, is the time the stored call was made",
)

_SCREEN_AEROBICITY = _sv(
    "microaerobic",
    "This resistance might be related with the high sensitivity of our assay in "
    "detecting even very few culturable cells in the treatment medium, as well as "
    "with the low oxygen availability, due to lack of agitation of the plates.",
    note="the paper's own statement of the oxygen regime of the unagitated 96-well "
    "treatment plates, stored as the vocabulary's 'microaerobic'",
)

_CFU_CONDITIONS = _sv(
    {"temperature_c": 30.0, "ph": 3.0, "ph_agent": "hydrochloric acid"},
    "The strains were then harvested and suspended $\\mathrm { ( 1 0 ^ { 7 } ~ c e l l "
    "s / m l ) }$ in the treatment medium consisting of YPD at $\\mathrm { p H } 3 . "
    "0$ (set with HCl) containing $1 0 0 ~ \\mathrm { m M }$ acetic acid, and "
    "incubated in an orbital shaker, at $3 0 ^ { \\circ } \\mathrm { C } ,$ $2 0 0 \\ "
    "\\mathrm { r p m }$ . After 100 minutes of treatment, culture samples were taken, "
    "diluted, spread on YPDA plates and incubated at $3 0 ^ { \\circ } \\mathrm { C }$ "
    ". Cell viability was determined by counting colony-forming units (CFU) that grew "
    "after 2 days.",
    note="the individual test: shaken at 200 rpm (aerobic), 30 C stated for the acid "
    "exposure itself",
)

_CFU_FIGURE_2 = _sv(
    {"acetic_acid_mM": 100.0, "minutes": 100.0, "n_samples": 3},
    "Figure 2 Cell viability (c.f.u.) of Saccharomyces cerevisiae BY4741 and of 31 "
    "isogenic mutant strains tested individually. Cells were exposed to $1 0 0 ~ "
    "{ \\mathsf { m } } { \\mathsf { M } }$ acetic acid in YPD medium at pH 3.0, for "
    "$1 0 0 \\ \\mathrm { m i n }$ . The sag1Δ strain was the only strain whose "
    "viability was not statistically different from the wild-type strain. The strains "
    "map1Δ, gpm2Δ, nnf2Δ, msr1Δ, iba57Δ and bas1Δ have lower cell viability, while the "
    "remaining strains have a higher survival than the wild-type strain. All the "
    "results are in accordance with those of the screening. Values represent means "
    "and standard deviations of at least 3 independent experiments.",
    note="the six strains named as lower are exactly the sheet's six '-' "
    "individual-test rows (MAP1, GPM2, NNF2, MSR1, IBA57, BAS1), so their dose and "
    "time are this figure's. 'at least 3' is stored as 3, the conservative lower end",
)

_CFU_FIGURE_S2C = SourcedValue(
    value={"acetic_acid_mM": 120.0, "minutes": 120.0, "n_strains": 8},
    quote="C. Cell viability (c.f.u.) of Saccharomyces cerevisiae BY4741 and of 8 "
    "isogenic mutant strains tested individually, where the cells were exposed to 120 "
    "mM acetic acid in YPD medium at pH 3.0, for 120 min.",
    note="the second individual-test setup. Neither caption names its '+' strains, so "
    "the 32 '+' individual-test rows cannot be assigned to 100 mM or 120 mM from text",
    provenance=Provenance(
        source_uri=_SI2_DOCX,
        citation_key=CITATION_KEY,
        sha256=_SI2_DOCX_SHA256,
        method="the w:t text runs of word/document.xml, concatenated in order "
        "(Additional file 2, a Word document; library mirror)",
        page="Additional file 2: Figure S2 caption",
    ),
)

_HIT_COUNTS = _sv(
    {"analysed": 5080, "resistant": 2159, "sensitive": 409},
    "Of 5080 strains analysed, 2159 were more resistant to acetic acid–induced PCD "
    "than the wild-type strain, whereas 409 were more sensitive.",
    note="the prose totals. Additional file 3 lists 2,170 '+' rows and 413 '-' rows; "
    "the sheet is what is stored, and the strains with no call are in no released file",
)

_CLUSTERING = _sv(
    "without repetitions",
    "The genes whose deletion caused a resistant or sensitive phenotype were manually "
    "clustered into functional categories, without repetitions, according to the major "
    "function attributed by the Gene Ontology Database and the MIPS Functional "
    "Catalogue (Figure 1 and Additional file 3: Table S1).",
    note="the functional-category headings of Additional file 3 are this manual "
    "clustering, meant to file each gene once. GIS4/YML006C (sheet rows 422, 1444) and "
    "AIM29/YKR074W (1420, 1711) are filed under two headings with every released cell "
    "equal: one screen call printed twice, stored once (the first printed row)",
)

#: The sheet's legend: the symbol in a call column and the typed call it releases.
_CALLS: dict[str, ResponseCategory] = {
    "+": ResponseCategory.resistant,
    "-": ResponseCategory.sensitive,
}
#: The wild type's own state at each call's time point, in the words of ``_CALL_RULE``.
_REFERENCE_LABELS: dict[str, str] = {"-": "viable", "+": "no longer viable"}

#: The sheet's two call columns, by header; the header is stored as ``screen_id``.
SCREEN_COLUMN = "Screening result"
INDIVIDUAL_COLUMN = "Individual Test"
_HEADER = ("Gene", "ORF name", SCREEN_COLUMN, INDIVIDUAL_COLUMN)

SCREEN_UNITS = (
    "categorical call vs the wild-type BY4741 in the same screen, by culturability "
    "after exposure to 400 mM acetic acid in YPD at pH 3.0 (96-well plate, no "
    "agitation): a drop of the treated well is pinned into acid-free YPD and OD640 is "
    "read after 48 h at 30 C, no increase meaning no culturable cell. '-' sensitive = "
    "no culturable cell at 100 min, where the wild type has; '+' resistant = "
    "culturable cells at 300 and 350 min, where the wild type has none"
)
INDIVIDUAL_UNITS = (
    "categorical call vs the wild-type BY4741 by colony-forming units after 100 min "
    "in 100 mM acetic acid in YPD at pH 3.0 (30 C, orbital shaker, 200 rpm), plated "
    "on YPDA and counted after 2 days: '-' = lower cell viability than the wild type "
    "(Figure 2, one-way ANOVA)"
)

#: Retention rule: what is stored, and the one thing that is held out.
RETENTION_RULE = (
    "one record per screening call (every strain row of Additional file 3) under the "
    "'ORF name' and 'Gene' cells verbatim (surrounding whitespace stripped): a "
    "systematic ORF name on KanMxDeletionPerturbation, any other spelling on "
    "ReleasedIdentifierPerturbation; no genome is consulted and nothing is renamed. "
    "An ORF listed twice with a differing released cell (gene spelling or call) is "
    "two records; a strain row equal to an earlier one in every cell that describes "
    "the measurement (Gene, ORF name, Screening result, Individual Test) is the same "
    "call printed twice and is stored once, as the first printed row, the later row "
    "listed in the ledger's printed_twice. One more record per "
    "'-' individual-test call (Figure 2: 100 mM, 100 min). A '+' individual-test call "
    "is held out: it was measured at 100 mM for 100 min (Figure 2) or at 120 mM for "
    "120 min (Figure S2C), and which is stated only in the figure images"
)
PRINTED_TWICE_REASON = (
    "the source printed one call twice: this strain row equals an earlier strain row "
    "in every cell that describes the measurement (Gene, ORF name, Screening result, "
    "Individual Test) and differs only in the functional-category heading above it, "
    "the authors' manual clustering, which the paper says was made 'without "
    "repetitions'. The earlier row is the stored record"
)
HOLD_OUT_REASON = (
    "environment not stated per record: the '+' individual tests were run at 100 mM "
    "acetic acid for 100 min (Figure 2) or at 120 mM for 120 min (Additional file 2 "
    "Figure S2C), and neither caption names its '+' strains"
)

#: An S288C systematic name, the form that goes on the placed deletion leaf.
_SYSTEMATIC_RE = re.compile(
    r"^(Y[A-P][LR]\d{3}[WC](-[A-Z])?|Q\d{4}|YNC[A-Q]\d{4}[WC])$"
)


class SheetRow(BaseModel):
    """One strain row of Additional file 3, as released."""

    sheet_row: int = Field(description="1-based row number in the sheet")
    section: str | None = Field(
        description="'Resistant mutants' or 'Sensitive mutants'"
    )
    functional_category: str | None = Field(
        description="the authors' category heading the row sits under, stripped"
    )
    gene: str = Field(description="the 'Gene' cell, stripped")
    orf: str = Field(description="the 'ORF name' cell, stripped")
    screening_result: str = Field(description="'+' or '-'")
    individual_test: str | None = Field(description="'+', '-' or empty")


class RepeatedOrf(BaseModel):
    """One 'ORF name' the sheet lists on more than one row."""

    orf: str
    rows: list[SheetRow]


class HeldOutCall(BaseModel):
    """One released individual-test call the store does not hold."""

    row: SheetRow
    column: str
    call: str
    reason: str


class PrintedTwice(BaseModel):
    """A strain row not stored because it reprints an earlier row's call."""

    row: SheetRow
    repeats_sheet_row: int = Field(description="the earlier, stored sheet row")
    repeats_functional_category: str | None = Field(
        description="the heading the earlier, stored row sits under"
    )
    reason: str


class Ledger(BaseModel):
    """The build's accounting, written beside ``processed/``."""

    dataset: str
    rule: str
    n_sheet_rows: int = Field(description="strain rows in the sheet")
    n_screening_calls: int
    n_individual_test_calls: int
    n_released_calls: int
    n_screening_records: int
    n_individual_test_records: int
    n_kept_records: int
    n_held_out_calls: int
    n_dropped_records: int = Field(
        description="strain rows not stored because they reprint an earlier row "
        "(printed_twice); no other released row is discarded"
    )
    n_reprinted_calls: int = Field(
        description="released calls on the printed_twice rows, stored once already"
    )
    n_under_systematic_name: int
    n_under_released_identifier: int
    held_out: list[HeldOutCall] = Field(default_factory=list)
    held_out_quotes: list[SourcedValue] = Field(default_factory=list)
    repeated: list[RepeatedOrf] = Field(default_factory=list)
    printed_twice: list[PrintedTwice] = Field(default_factory=list)


def raw_mirror_dir(data_root: str | None = None) -> str:
    """``$DATA_ROOT/torchcell-raw/sousaGenomewideIdentificationGenes2013``."""
    return osp.join(data_root or os.environ["DATA_ROOT"], RAW_MIRROR_REL)


def _cell(value: Any) -> str | None:
    """A cell as released text: surrounding whitespace stripped, empty as ``None``."""
    if value is None:
        return None
    text = str(value).replace("\xa0", " ").strip()
    return text or None


def parse_sheet(path: str) -> list[SheetRow]:
    """Every strain row of Additional file 3's first sheet, in sheet order.

    A row with a single filled cell is a heading (the two section titles and the
    functional categories). A row under the column header with an ``ORF name`` is a
    strain row and must carry a screening call from the legend; anything else refuses
    the build rather than vanishing uncounted.
    """
    workbook = openpyxl.load_workbook(path, read_only=True)
    sheet = workbook[workbook.sheetnames[0]]
    cells = [
        [_cell(value) for value in (list(row) + [None] * 4)[:4]]
        for row in sheet.iter_rows(values_only=True)
    ]
    workbook.close()
    header_idx = next((i for i, row in enumerate(cells) if tuple(row) == _HEADER), None)
    if header_idx is None:
        raise RuntimeError(
            f"{osp.basename(path)}: no row reads {_HEADER} in the first sheet"
        )
    rows: list[SheetRow] = []
    section: str | None = "Resistant mutants"
    category: str | None = None
    for number, (gene, orf, screening, individual) in enumerate(
        cells[header_idx + 1 :], start=header_idx + 2
    ):
        if gene is None and orf is None and screening is None and individual is None:
            continue
        if orf is None and screening is None and individual is None:
            if gene in ("Resistant mutants", "Sensitive mutants"):
                section, category = gene, None
            else:
                category = gene
            continue
        if gene is None or orf is None or screening not in _CALLS:
            raise RuntimeError(
                f"{osp.basename(path)} row {number}: not a strain row with a "
                f"screening call in {sorted(_CALLS)}: "
                f"{(gene, orf, screening, individual)!r}"
            )
        if individual is not None and individual not in _CALLS:
            raise RuntimeError(
                f"{osp.basename(path)} row {number}: individual-test call "
                f"{individual!r} for {orf!r} is not one of {sorted(_CALLS)}"
            )
        rows.append(
            SheetRow(
                sheet_row=number,
                section=section,
                functional_category=category,
                gene=gene,
                orf=orf,
                screening_result=screening,
                individual_test=individual,
            )
        )
    return rows


def printed_twice(rows: list[SheetRow]) -> list[PrintedTwice]:
    """Every strain row equal to an EARLIER row in each cell describing the call.

    The cells compared are ``Gene``, ``ORF name``, ``Screening result`` and
    ``Individual Test`` as parsed (surrounding whitespace stripped), the same cells a
    record is built from, so a row listed here would build a record byte-identical to
    the earlier row's. The section and category headings are not compared: they are
    layout. A row that differs in any compared cell (another gene spelling, another
    call) is not listed and stays its own record.
    """
    first: dict[tuple[str, str, str, str | None], SheetRow] = {}
    reprints: list[PrintedTwice] = []
    for row in rows:
        key = (row.gene, row.orf, row.screening_result, row.individual_test)
        earlier = first.get(key)
        if earlier is None:
            first[key] = row
            continue
        reprints.append(
            PrintedTwice(
                row=row,
                repeats_sheet_row=earlier.sheet_row,
                repeats_functional_category=earlier.functional_category,
                reason=PRINTED_TWICE_REASON,
            )
        )
    return reprints


def _released_deletion(
    row: SheetRow,
) -> KanMxDeletionPerturbation | ReleasedIdentifierPerturbation:
    """The KanMX deletion under the two names the row releases."""
    if _SYSTEMATIC_RE.match(row.orf):
        return KanMxDeletionPerturbation(
            systematic_gene_name=row.orf, perturbed_gene_name=row.gene
        )
    return ReleasedIdentifierPerturbation(
        systematic_gene_name=row.orf,
        gene_namespace="scerevisiae_s288c_sgd_systematic",
        perturbed_gene_name=row.gene,
        identifier_kind="ORF name, as Additional file 3 lists it",
        released_kind=ReleasedKind.deletion,
        cassette="KanMX",
    )


def _acid_and_ph(millimolar: float, ph: float, agent: str) -> list[Any]:
    """Acetic acid at its sourced molarity plus the typed pH edit that sets the medium."""
    return [
        SmallMoleculePerturbation(
            compound=resolved_compound("acetic acid"),
            concentration=Concentration(
                value=millimolar, unit=ConcentrationUnit.millimolar
            ),
        ),
        EnvironmentPhysicalPerturbation(
            factor=PhysicalFactor.ph,
            magnitude=Concentration(value=ph, unit=ConcentrationUnit.ph),
            agent=resolved_compound(agent),
        ),
    ]


def screen_environment(call: str) -> Environment:
    """The screen's treatment plate up to the reading a ``+`` or ``-`` call is made at."""
    treatment = _SCREEN_TREATMENT.value
    return Environment(
        media=_MEDIUM.value,
        temperature=None,
        perturbations=_acid_and_ph(
            treatment["acetic_acid_mM"], treatment["ph"], treatment["ph_agent"]
        ),
        aerobicity=_SCREEN_AEROBICITY.value,
        duration_hours=_CALL_RULE.value[call] / 60.0,
        provenance_gaps=[
            ProvenanceGap(
                field="temperature",
                reason=ProvenanceGapReason.not_reported_by_primary,
                note="30 C is stated for the inoculum and for the acid-free recovery "
                "plates, never for the acetic acid treatment plate",
            )
        ],
    )


def individual_environment() -> Environment:
    """The Figure 2 individual test: 100 mM acetic acid, pH 3.0, 30 C, shaken, 100 min."""
    conditions, figure = _CFU_CONDITIONS.value, _CFU_FIGURE_2.value
    return Environment(
        media=_MEDIUM.value,
        temperature=Temperature(value=conditions["temperature_c"]),
        perturbations=_acid_and_ph(
            figure["acetic_acid_mM"], conditions["ph"], conditions["ph_agent"]
        ),
        aerobicity="aerobic",
        duration_hours=figure["minutes"] / 60.0,
    )


def _screen_gaps() -> list[ProvenanceGap]:
    """The replicate design the screen never reports; a fresh list per phenotype."""
    return [
        ProvenanceGap(
            field="n_samples", reason=ProvenanceGapReason.not_reported_by_primary
        ),
        ProvenanceGap(
            field="sample_unit", reason=ProvenanceGapReason.not_reported_by_primary
        ),
    ]


def screen_phenotype(
    category: ResponseCategory, label: str
) -> EnvironmentResponsePhenotype:
    """A screening-column call (or the wild type's state) with its typed gaps."""
    return EnvironmentResponsePhenotype(
        measurement_type=MeasurementType.categorical,
        assay_type=AssayType.other,
        category=category,
        category_label=label,
        units=SCREEN_UNITS,
        screen_id=SCREEN_COLUMN,
        provenance_gaps=_screen_gaps(),
    )


def individual_phenotype(
    category: ResponseCategory, label: str | None
) -> EnvironmentResponsePhenotype:
    """An individual-test call (or the wild type it is called against)."""
    return EnvironmentResponsePhenotype(
        measurement_type=MeasurementType.categorical,
        assay_type=AssayType.other,
        category=category,
        category_label=label,
        n_samples=_CFU_FIGURE_2.value["n_samples"],
        sample_unit=SampleUnit.biological_replicate,
        units=INDIVIDUAL_UNITS,
        screen_id=INDIVIDUAL_COLUMN,
    )


@register_dataset
class EnvChemgenSousa2013bDataset(ExperimentDataset):
    """Acetic-acid programmed cell death: deletion strain -> resistant/sensitive call."""

    organism = Organism.scerevisiae

    def __init__(
        self,
        root: str = "data/torchcell/env_chemgen_sousa2013b",
        io_workers: int = 0,
        transform: Callable[..., Any] | None = None,
        pre_transform: Callable[..., Any] | None = None,
        **kwargs: Any,
    ) -> None:
        """Initialize the dataset; every screening call is stored as released."""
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
        """Additional file 3, the one spreadsheet required before processing."""
        return [XLSX_FILENAME]

    def download(self) -> None:
        """Take Additional file 3 from the raw mirror; verify its pinned sha256.

        The mirror is the source of record. The PMC open-access object is fetched only
        when the mirror does not hold the file, and is verified against the same pin.
        """
        import urllib.request

        os.makedirs(self.raw_dir, exist_ok=True)
        dest = osp.join(self.raw_dir, XLSX_FILENAME)
        if osp.exists(dest):
            return
        mirror = osp.join(raw_mirror_dir(), XLSX_RAW_RELPATH)
        if osp.exists(mirror):
            copy_verified(mirror, dest, XLSX_SHA256)
            return
        log.info("raw mirror missing %s; fetching %s", XLSX_RAW_RELPATH, XLSX_URL)
        with urllib.request.urlopen(XLSX_URL, timeout=180) as resp:
            data = resp.read()
        write_verified(data, dest, XLSX_SHA256, XLSX_URL)

    def _reference(
        self, environment: Environment, phenotype: EnvironmentResponsePhenotype
    ) -> EnvironmentResponseExperimentReference:
        """The wild-type BY4741 in the same environment as the call it anchors."""
        return EnvironmentResponseExperimentReference(
            dataset_name=self.name,
            genome_reference=ReferenceGenome(
                species="Saccharomyces cerevisiae",
                strain=_BACKGROUND.value,
                assembly_set=SGD_S288C_R64,
                assembly_accession=SGD_S288C_R64_GENBANK_ACCESSION,
            ),
            environment_reference=environment.model_copy(),
            phenotype_reference=phenotype,
        )

    def _experiment(
        self,
        row: SheetRow,
        environment: Environment,
        phenotype: EnvironmentResponsePhenotype,
    ) -> EnvironmentResponseExperiment:
        """One deletion strain x one acid exposure -> one categorical call."""
        return EnvironmentResponseExperiment(
            dataset_name=self.name,
            genotype=Genotype(perturbations=[_released_deletion(row)]),
            environment=environment,
            phenotype=phenotype,
        )

    def _records(
        self, rows: list[SheetRow]
    ) -> list[tuple[EnvironmentResponseExperiment, dict[str, Any]]]:
        """Every stored record with its reference dump: screen first, then individual."""
        screen_refs: dict[str, tuple[Environment, dict[str, Any]]] = {}
        for call, label in _REFERENCE_LABELS.items():
            environment = screen_environment(call)
            reference = self._reference(
                environment, screen_phenotype(ResponseCategory.no_change, label)
            )
            screen_refs[call] = (environment, reference.model_dump())
        cfu_environment = individual_environment()
        cfu_reference = self._reference(
            cfu_environment, individual_phenotype(ResponseCategory.no_change, None)
        ).model_dump()

        records: list[tuple[EnvironmentResponseExperiment, dict[str, Any]]] = []
        for row in rows:
            call = row.screening_result
            environment, ref_dump = screen_refs[call]
            phenotype = screen_phenotype(_CALLS[call], call)
            records.append((self._experiment(row, environment, phenotype), ref_dump))
        for row in rows:
            if row.individual_test != "-":
                continue
            phenotype = individual_phenotype(_CALLS["-"], "-")
            records.append(
                (self._experiment(row, cfu_environment, phenotype), cfu_reference)
            )
        return records

    def _ledger(
        self, rows: list[SheetRow], reprints: list[PrintedTwice], n_records: int
    ) -> Ledger:
        """The accounting of the sheet against the store.

        ``rows`` is every strain row of the sheet; the ``reprints`` among them build
        no record and are listed, with the row each repeats.
        """
        by_orf: dict[str, list[SheetRow]] = {}
        for row in rows:
            by_orf.setdefault(row.orf, []).append(row)
        reprinted = {reprint.row.sheet_row for reprint in reprints}
        stored = [row for row in rows if row.sheet_row not in reprinted]
        held_out = [
            HeldOutCall(
                row=row, column=INDIVIDUAL_COLUMN, call="+", reason=HOLD_OUT_REASON
            )
            for row in stored
            if row.individual_test == "+"
        ]
        n_individual = sum(row.individual_test is not None for row in rows)
        n_systematic = sum(bool(_SYSTEMATIC_RE.match(row.orf)) for row in stored)
        return Ledger(
            dataset=self.name,
            rule=RETENTION_RULE,
            n_sheet_rows=len(rows),
            n_screening_calls=len(rows),
            n_individual_test_calls=n_individual,
            n_released_calls=len(rows) + n_individual,
            n_screening_records=len(stored),
            n_individual_test_records=sum(row.individual_test == "-" for row in stored),
            n_kept_records=n_records,
            n_held_out_calls=len(held_out),
            n_dropped_records=len(reprints),
            n_reprinted_calls=sum(
                1 + (reprint.row.individual_test is not None) for reprint in reprints
            ),
            n_under_systematic_name=n_systematic,
            n_under_released_identifier=len(stored) - n_systematic,
            held_out=held_out,
            held_out_quotes=[_CFU_FIGURE_2, _CFU_FIGURE_S2C] if held_out else [],
            repeated=[
                RepeatedOrf(orf=orf, rows=listed)
                for orf, listed in by_orf.items()
                if len(listed) > 1
            ],
            printed_twice=reprints,
        )

    @post_process
    def process(self) -> None:
        """Parse Additional file 3 into categorical records; write LMDB and ledger."""
        verify_raw_files(self.raw_dir, {XLSX_FILENAME: XLSX_SHA256})
        pub_dump = Publication(doi=DOI, doi_url=f"https://doi.org/{DOI}").model_dump()

        # Parse and build every record BEFORE the store exists: a refusal must not
        # leave an empty ``processed/lmdb`` that a retry would serve as a built dataset.
        rows = parse_sheet(osp.join(self.raw_dir, XLSX_FILENAME))
        reprints = printed_twice(rows)
        reprinted = {reprint.row.sheet_row for reprint in reprints}
        records = self._records([row for row in rows if row.sheet_row not in reprinted])
        ledger = self._ledger(rows, reprints, len(records))
        if ledger.n_released_calls != (
            ledger.n_kept_records + ledger.n_held_out_calls + ledger.n_reprinted_calls
        ):
            raise RuntimeError(
                f"{ledger.n_released_calls} released calls != "
                f"{ledger.n_kept_records} stored + {ledger.n_held_out_calls} held out "
                f"+ {ledger.n_reprinted_calls} on reprinted rows"
            )

        os.makedirs(self.preprocess_dir, exist_ok=True)
        os.makedirs(self.processed_dir, exist_ok=True)
        env = lmdb.open(osp.join(self.processed_dir, "lmdb"), map_size=int(1e11))
        with env.begin(write=True) as txn:
            for idx, (experiment, ref_dump) in enumerate(
                tqdm(records, desc="Sousa 2013 calls")
            ):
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

        with open(osp.join(self.root, _LEDGER_FILENAME), "w") as handle:
            handle.write(ledger.model_dump_json(indent=2))
        log.info(
            "Wrote %d Sousa 2013 records (%d screening calls, %d individual-test "
            "calls; %d individual-test calls held out; %d ORF names listed twice; "
            "%d rows reprinting an earlier row stored once)",
            ledger.n_kept_records,
            ledger.n_screening_records,
            ledger.n_individual_test_records,
            ledger.n_held_out_calls,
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
    root = osp.join(data_root, "data/torchcell/env_chemgen_sousa2013b")
    dataset = EnvChemgenSousa2013bDataset(root=root)
    print(f"len = {len(dataset)}")
    print(dataset[0])


if __name__ == "__main__":
    main()
