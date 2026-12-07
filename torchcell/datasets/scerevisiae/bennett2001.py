# torchcell/datasets/scerevisiae/bennett2001
# [[torchcell.datasets.scerevisiae.bennett2001]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/datasets/scerevisiae/bennett2001
# Test file: tests/torchcell/datasets/scerevisiae/test_bennett2001.py
r"""Bennett 2001 DNA-damage sensitivity of homozygous diploid deletions (env x geno).

Bennett et al. 2001 (Nature Genetics 29:426-434, doi:10.1038/ng778) screened 3,670
homozygous diploid deletion strains for growth on YPD after 80 Krad of gamma
irradiation, and released the 138 strains that came out sensitive (130 graded S, SS or
SSS and 8 with a delayed recovery, S/R) as Web Table A, with each strain's graded
sensitivity to five further agents: bleomycin, methyl methanesulfonate (MMS),
hydroxyurea (HU), camptothecin and ultraviolet light.

RELEASE -- Web Table A is the only per-strain table the paper releases in full, and it
is a PDF (``si/si1.pdf``). Its text is the pinned MinerU OCR ``si/si1.md``; both files
are raw files of this loader. The parser checks the OCR against the table itself: the
table ends with a ``Totals, n=138`` block giving, per agent, how many strains carry each
grade, and a build refuses (``TableIntegrityError``) unless the parsed rows number
exactly that ``n`` and every agent column reproduces its four totals, with one stated
exception. Four of the 24 printed totals are not the sum of the table's own rows
(``AUTHOR_TOTALS_DISCREPANCIES``: gamma-ray SS 39 printed vs 40 rows, S 60 vs 59; MMS S
26 vs 24, ``=`` 63 vs 65). The gamma-ray and MMS cells of all 138 rows were read
against the page images of the PDF (``si/images/si1/page_*_table_*.jpg``, 2026-12-06)
and agree with the OCR, so the difference is in the printed totals, not in the OCR. The
rows are stored as released and the four differences are written to the build ledger;
any other difference refuses the build. The article's Table 2 is a second check: it
puts each of the 130 radiation-sensitive genes in one sensitive/resistant profile over
the five cross-agents, and 647 of those 650 calls agree with the rows. The three that
do not (``TABLE2_DISAGREEMENTS``: RAD9 UV, RAD17 MMS, NUP188 MMS) print ``=`` on the
page image, and the two MMS cells are exactly the MMS totals discrepancy, so the totals
appear to have been counted from Table 2's calls. The rows are stored as Web Table A
prints them.

RECORD = one (released row x agent) ``EnvironmentResponseExperiment``: 138 rows x 6
agents = 828 records, the wild-type-level ``=`` calls included (a measured call, not an
absence).

READOUT -- an ORDINAL grade from dilution replica plating, stored as one
(``MeasurementType.ordinal``). The rank rides on ``environment_response`` (``=`` 0, ``S``
1, ``SS`` 2, ``SSS`` 3: the number of 5-fold dilutions lost, Fig. 1 legend), the shared
call on ``category`` and the table's own symbol on ``category_label``. ``S/R`` ("slow
recovery following irradiation, but no apparent loss in survival") is not a grade on
that scale, so its rank is ``None``; its category is ``mildly_reduced`` (a growth delay
short of the ``S`` grade) and the symbol stays verbatim on ``category_label``. The
reference is the wild type on the same treated plate, the table's ``=``.

ENVIRONMENT -- the shared ``media.YPD_AGAR`` (``_MEDIA``: YPD plates in the Fig. 1
legend, to which footnotes e-i defer) plus the typed perturbations of each agent
(``AGENT_SPECS``; camptothecin carries the drug, the pH 7.2 and the 25 mM HEPES). The gamma dose is released as an absorbed dose (80 Krads) with its
dose rate (2.5 Krad/min); ``PhysicalExposurePerturbation`` has no absorbed-dose field,
so the record carries the exposure time those two stated numbers fix (32 min = 1,920 s)
and the dose and source verbatim in ``source_description``. UV is a fluence (60 J/m2).
The paper states an incubation (48 h at 30 C) only for the gamma plates of Fig. 1, so
the five other agents carry a typed gap on ``temperature`` and no duration. No oxygen
regime is stated for any plate (typed gap on ``aerobicity``).

GENOTYPE -- every row is stored under the label the table releases, no genome
consulted. A cell that is exactly a systematic ORF name goes on
``KanMxDeletionPerturbation``; every other cell (a gene symbol, or a composite label
such as ``YCL016C(DCC1)`` or ``YDR149C-5'NUM1``, footnote a) goes on
``ReleasedIdentifierPerturbation`` with the leading name as the identifier and the whole
cell verbatim in ``strain_label``. The reference genome is diploid; the deletions are
homozygous (table title).

NOT STORED, counted in the build ledger (``dropped_records.json``):

- the two ``G2/M cells (checkpoint)`` columns (138 rows x 2 = 276 calls, 14 of them
  ``ND``): a binned percentage of large-budded cells, a cell-cycle readout that is not
  an environment response and has no class in the served schema;
- the human-homolog columns (gene and BLAST P value) and the functional-group headings,
  which annotate the gene and measure nothing in the strain.
"""

import html
import logging
import os
import os.path as osp
import pickle
import re
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

import lmdb
from pydantic import BaseModel, Field

from torchcell.data import (
    ExperimentDataset,
    Organism,
    copy_verified,
    post_process,
    verify_raw_files,
    verify_sha256,
)
from torchcell.datamodels.compound_identity import resolved_compound
from torchcell.datamodels.media import YPD_AGAR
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
    PhysicalExposurePerturbation,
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
from torchcell.literature.manifest import (
    ROLE_SI_OCR,
    ArtifactRecord,
    Manifest,
    ProcessingRecord,
    sha256_file,
)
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

DOI = "10.1038/ng778"
CITATION_KEY = "bennettGenesRequiredIonizing2001"

#: Web Table A as released (Springer ESM) and its pinned MinerU OCR.
SI_PDF = "si1.pdf"
SI_PDF_SHA256 = "c50662a3f2f761d0cb46324b663c877e645b95884e9af1259780752e93e8bd48"
SI_MD = "si1.md"
SI_MD_SHA256 = "38e151f139500bd6476ea8da0aad59e7c046fd859358cb3a97d22459441d0907"
SI_PDF_REL = f"si/{SI_PDF}"
SI_MD_REL = f"si/{SI_MD}"
SI_OCR_PROVENANCE_REL = "si/si1_ocr_provenance.json"
#: The article OCR the Methods and Fig. 1 quotes cite (library mirror, not a raw file).
PAPER_MD = "paper.md"
PAPER_MD_SHA256 = "2c707ef423dba3942f8d150ad253b5f7d0a01a4cdb8c913eb0ac9c4b32d25424"

RAW_MIRROR_REL = f"torchcell-raw/{CITATION_KEY}"
LIBRARY_MIRROR_REL = f"torchcell-library/{CITATION_KEY}"
_DROPPED_FILENAME = "dropped_records.json"


def _paper(value: Any, quote: str, note: str | None = None) -> SourcedValue:
    """A value sourced from the pinned OCR of the article."""
    return SourcedValue(
        value=value,
        quote=quote,
        note=note,
        provenance=Provenance(
            source_uri=PAPER_MD,
            citation_key=CITATION_KEY,
            sha256=PAPER_MD_SHA256,
            method="MinerU OCR of the publisher PDF (torchcell-library mirror)",
            page="Nat Genet 2001 29:426-434",
        ),
    )


def _si(value: Any, quote: str, note: str | None = None) -> SourcedValue:
    """A value sourced from the pinned OCR of Web Table A."""
    return SourcedValue(
        value=value,
        quote=quote,
        note=note,
        provenance=Provenance(
            source_uri=SI_MD_REL,
            citation_key=CITATION_KEY,
            sha256=SI_MD_SHA256,
            method="MinerU OCR of Web Table A (torchcell-library mirror)",
            page="Web Table A",
        ),
    )


_STRAINS = _paper(
    "BY4741 x BY4742 diploid",
    "Deletions of individual nonessential genes (or ORFs) were made in MATa (BY4741) "
    "and MATα (BY4742) haploid S. cerevisiae strains as part of The Saccharomyces Gene "
    "Deletion Project9. We obtained the diploid deletion strains (3,670 mutants) in "
    "96-well microtiter dishes (Research Genetics, Release I).",
    note="the paper names the two haploid parents and not the diploid; the strain is "
    "stored as the cross it states. The KanMX replacement is the Deletion Project's "
    "(the paper's ref. 9, Winzeler 1999, not mirrored); this paper names no cassette",
)

_PLOIDY = _si(
    "diploid",
    "Web Table A. Diploid homozygous deletion mutants that are sensitive to "
    "γ-irradiation: sensitivity to other agents, cell cycle responses and relatedness "
    "to human genes",
)

_COLLECTION = "Research Genetics, Release I"

_LABELS = _si(
    "leading name is the deleted gene or ORF",
    "a ORFs with reserved gene name are in parentheses. Deletions that result in "
    "partial overlapping deletions of genes or ORFs on the complimentary DNA strand "
    "are indicated below by the designation 5' or 3' to indicate which end of the gene "
    "or ORF has overlapping sequences.",
)

_GAMMA_DOSE = _paper(
    {"dose_krad": 80.0, "dose_rate_krad_per_min": 2.5, "exposure_seconds": 1920.0},
    "We immediately irradiated the YPD plates (80 Krads; $^ { 1 3 7 } \\mathrm { C s }$ "
    "source at a dose rate of $2 . 5 \\mathrm { K r a d / m i n }$ ) and examined them "
    "along with the unirradiated control plates after $2 4 \\mathrm { ~ h ~ }$ and "
    "$4 8 \\mathrm { ~ h ~ }$ of growth at",
    note="exposure_seconds = 80 Krads / 2.5 Krad/min = 32 min, from the two stated "
    "numbers; the absorbed dose itself has no typed field on "
    "PhysicalExposurePerturbation and rides verbatim in source_description",
)

_MEDIA = _paper(
    "YPD_AGAR",
    "serially diluted (left to right) by 5-fold dilutions in YPD medium, replica "
    "plated to YPD plates",
    note="the Fig. 1 legend states YPD plates for the gamma-ray grades. The five other "
    "agents defer to it: each of Web Table A footnotes e-i ends '(sensitivity defined "
    "as above)', i.e. footnote d's 'dilution replica plating and irradiation (see Fig. "
    "1)'. No other plate medium is named for any agent",
)

_ASSAY = _paper(
    AssayType.spot_dilution,
    "Putative $\\gamma$ -ray–sensitive mutants were confirmed by: (i) replica-plating "
    "serial dilutions of the strains grown overnight at $3 0 ~ ^ { \\mathrm { o } } "
    "\\mathrm { C }$ onto YPD medium and exposing them again to 80 Krads",
)

_FIG1 = _paper(
    {"temperature_c": 30.0, "duration_hours": 48.0, "dilution_fold": 5},
    "Cells were grown for 48 h in $2 0 0 \\mu \\mathrm { l }$ YPD medium, serially "
    "diluted (left to right) by 5-fold dilutions in YPD medium, replica plated to YPD "
    "plates and then $\\gamma -$ irradiated (80 Krads) and incubated for $4 8 \\ "
    "\\mathsf { h }$ at $3 0 \\ \\circ _ { \\mathsf { C } } .$ . RAD10 was classified as "
    '$" 5 "$ and the other deletions depicted here as ‘SSS’, where $" 5 "$ indicates '
    "radiation-induced reductions in colony-forming ability that correspond to one "
    "dilution (approximately 5-fold), ‘SS’ corresponds to two dilutions and ‘SSS’ to "
    "three or more dilutions.",
    note="the OCR renders the grade 'S' as '$\" 5 \"$' twice in this legend; the quote "
    "is kept as the mirrored artifact has it. This legend is the only place the three "
    "grades are defined by dilution count, and the only stated incubation, which is of "
    "the gamma plates",
)

_SCALE = _si(
    {
        "=": ResponseCategory.no_change,
        "S": ResponseCategory.mildly_reduced,
        "SS": ResponseCategory.reduced,
        "SSS": ResponseCategory.severely_reduced,
        "S/R": ResponseCategory.mildly_reduced,
    },
    "d The γ-ray dose is 80 Krads. Levels of radiation sensitivity as determined by "
    "ability of cells to give rise to colonies after dilution replica plating and "
    "irradiation (see Fig. 1); SS, moderate sensitivity; S, detectable sensitivity; =, "
    "wildtype levels of radiation toleration; S/R, slow recovery following "
    "irradiation, but no apparent loss in survival.",
    note="'detectable' -> mildly_reduced, 'moderate' -> reduced, SSS (three or more "
    "5-fold dilutions, Fig. 1 legend) -> severely_reduced. The footnote as mirrored "
    "does not define SSS. S/R is a growth delay without loss of survival: "
    "mildly_reduced, and no rank",
)

_AGENTS_TESTED = _paper(
    ("UV", "bleomycin", "MMS", "HU", "CAMP"),
    "We examined the 130 radiation-sensitive mutants and the S/R mutants for "
    "cross-sensitivity to the following DNA-damaging agents (Table 2 and Web Table A): "
    "ultraviolet light (UV), the radio-mimetic chemical bleomycin, the methylating "
    "agent methyl methanesulfonate (MMS), the DNA replication inhibitor hydroxyurea "
    "(HU) and the topoisomerase I inhibitor camptothecin (CAMP).",
)

_BLEO = _si(4.0, "e 4 µg/ml bleomycin (sensitivity defined as above).")
_MMS = _si(
    2.0,
    "f 2 mM methyl methanosulfonate (sensitivity defined as above).",
    note="the footnote's 'methanosulfonate' is the article's 'methyl methanesulfonate "
    "(MMS)' (_AGENTS_TESTED); the compound is resolved under the article's spelling",
)
_HU = _si(100.0, "g 100 mM hydroxyurea (sensitivity defined as above).")
_CAMP = _si(
    {"camptothecin_ug_per_ml": 10.0, "hepes_mm": 25.0, "ph": 7.2},
    "h 10 µg/ml camptothecin in 25 mM HEPES buffer, pH 7.2 (sensitivity defined as "
    "above).",
)
_UV = _si(60.0, "i 60 J/m2 ultraviolet light (sensitivity defined as above).")

_G2M = _si(
    "not stored",
    "j The % of large budded cells(corresponding to G2/M) determined in "
    "logarithmically growing cultures (unirradiated) or at 3 hrs post-irradiation (6 "
    "Krads) incubation in growth medium Levels comparable to wild type are denoted as "
    "'=' for 15–20% G2/M cells unirradiated and 30–40% irradiated; cells are "
    "considered checkpoint deficient (< ; <<) if the G2/M cells are <15% for "
    "uniradiated cells and <30% for irradiated cells. Enhanced γ-ray arrest (>) is "
    "indicated if the % G2/M cells is comparable to wildtype (=) for unirradiated "
    "cells but > 45% for the irradiated cells. Cells were considered as exhibiting "
    "high levels of spontaneous (i.e., constitutive arrest) if the unirradiated "
    "cultures had >35–40% large-budded cells. ND, not determined.",
    note="a binned large-budded-cell percentage in liquid culture: a cell-cycle "
    "readout, not an environment response, with no class in the served schema",
)

#: Every sourced value, by the pinned file its quote must be verbatim in.
SOURCED_VALUES: dict[str, SourcedValue] = {
    "strains": _STRAINS,
    "ploidy": _PLOIDY,
    "labels": _LABELS,
    "gamma_dose": _GAMMA_DOSE,
    "media": _MEDIA,
    "assay": _ASSAY,
    "fig1": _FIG1,
    "scale": _SCALE,
    "agents_tested": _AGENTS_TESTED,
    "bleomycin": _BLEO,
    "mms": _MMS,
    "hydroxyurea": _HU,
    "camptothecin": _CAMP,
    "uv": _UV,
    "g2m": _G2M,
}

#: Grade symbol -> ordinal rank (5-fold dilutions lost); S/R is off the scale.
RANK: dict[str, float | None] = {"=": 0.0, "S": 1.0, "SS": 2.0, "SSS": 3.0, "S/R": None}
REFERENCE_SYMBOL = "="
#: The symbols the two G2/M columns carry (parsed and counted, not stored).
G2M_SYMBOLS = frozenset({"=", "<", "<<", ">", ">>", "ND"})
#: The four rows of the table's own ``Totals`` block; ``=`` and ``S/R`` are pooled.
TOTALS_LABELS = ("SSS", "SS", "S", "= (or S/R)")
#: (agent, totals label) -> (count over the table's rows, count the table prints), for
#: the four printed totals that are not the sum of the released rows. Both columns were
#: read cell by cell against the PDF page images and match the OCR, so the rows stand.
AUTHOR_TOTALS_DISCREPANCIES: dict[tuple[str, str], tuple[int, int]] = {
    ("gamma_ray", "SS"): (40, 39),
    ("gamma_ray", "S"): (59, 60),
    ("mms", "S"): (24, 26),
    ("mms", "= (or S/R)"): (65, 63),
}

#: (row label, agent) -> the call Web Table A prints, for the three of 650 binary calls
#: (130 radiation-sensitive rows x 5 cross-agents) where the article's Table 2 places
#: the gene in a profile that calls the other side ('S' there, '=' here). The three
#: cells were read on the PDF page image (``si/images/si1/page_0_table_1.jpg``) and
#: print '=', so the rows are stored as released. The two MMS cells are exactly the
#: MMS totals discrepancy: counted as 'S' they give the printed S 26 and '=' 63.
TABLE2_DISAGREEMENTS: dict[tuple[str, str], str] = {
    ("RAD9", "uv"): "=",
    ("RAD17", "mms"): "=",
    ("NUP188", "mms"): "=",
}

MEASUREMENT_UNITS = (
    "ordinal dilution-replica-plating sensitivity grade vs the wild-type diploid on "
    "the same treated YPD plate: 0 = '=' wild-type level, 1 = 'S' (one 5-fold dilution "
    "lost), 2 = 'SS' (two), 3 = 'SSS' (three or more); 'S/R' (slow recovery, no "
    "apparent loss in survival) carries no rank. The rank is an ORDER, not a quantity"
)

RETENTION_RULE = (
    "one record per (released row x agent column) of Web Table A, '=' calls included, "
    "under the row's label verbatim; no genome is consulted and nothing is renamed, "
    "merged or dropped. The two G2/M checkpoint columns are counted and not stored"
)

#: Agent columns in table order: key, 0-based cell index, header as the table prints it.
AGENT_SPECS: list[dict[str, Any]] = [
    {"agent": "gamma_ray", "column": 3, "header": "γ-ray"},
    {"agent": "bleomycin", "column": 4, "header": "Bleo"},
    {"agent": "mms", "column": 5, "header": "MMS"},
    {"agent": "hydroxyurea", "column": 6, "header": "HU"},
    {"agent": "camptothecin", "column": 7, "header": "Camp"},
    {"agent": "uv", "column": 8, "header": "UV"},
]
_G2M_COLUMNS = (9, 10)
_N_CELLS = 11

_ORF = r"Y[A-P][LR]\d{3}[WC](?:-[A-Z])?"
_SYSTEMATIC_RE = re.compile(rf"^{_ORF}$")
_LABEL_RE = re.compile(
    rf"^(?P<head>{_ORF}|[A-Z0-9]+)"
    r"(?:\((?P<reserved>[A-Z0-9]+)\))?"
    r"(?:-(?P<overlap>.+))?$"
)
_ROW_RE = re.compile(r"<tr>(.*?)</tr>", re.S)
_CELL_RE = re.compile(r"<td[^>]*>(.*?)</td>", re.S)
_TAG_RE = re.compile(r"<[^>]+>")
_TOTALS_RE = re.compile(r"^Totals, n=(\d+)$")


class TableIntegrityError(ValueError):
    """The OCR of Web Table A does not agree with the table's own totals or shape."""


class ReleasedRow(BaseModel):
    """One strain row of Web Table A, as the OCR carries it."""

    label: str = Field(description="the 'Yeast gene/ORF' cell, verbatim")
    functional_group: str = Field(description="the heading the row sits under")
    calls: dict[str, str] = Field(description="agent key -> grade symbol")
    g2m_unirradiated: str
    g2m_irradiated: str


class TotalsDiscrepancy(BaseModel):
    """One printed total that is not the sum of the table's own rows."""

    agent: str
    label: str
    n_rows: int = Field(description="strains carrying the grade, counted over the rows")
    n_printed: int = Field(description="the count the Totals block prints")


class ParsedTable(BaseModel):
    """Web Table A: its strain rows and the totals the table prints about itself."""

    rows: list[ReleasedRow]
    declared_n: int = Field(description="the n of the 'Totals, n=' heading")
    declared_totals: dict[str, dict[str, int]] = Field(
        description="agent key -> totals-row label -> printed count"
    )
    totals_discrepancies: list[TotalsDiscrepancy] = Field(
        default_factory=list,
        description="printed totals the rows do not reproduce; each one is a pinned "
        "member of AUTHOR_TOTALS_DISCREPANCIES or the parse refused",
    )


def _cells(row_html: str) -> list[str]:
    """The text of each cell of one table row, tags stripped and entities decoded."""
    return [
        html.unescape(_TAG_RE.sub("", cell)).strip()
        for cell in _CELL_RE.findall(row_html)
    ]


def parse_web_table_a(text: str) -> ParsedTable:
    """Parse the OCR of Web Table A and check it against the table's own totals.

    A one-cell row is a functional-group heading, or the ``Totals, n=`` heading that
    opens the totals block. An 11-cell row is a strain row (or, in the totals block, a
    totals row); an all-blank 11-cell row is a spacer. The two header rows come before
    the first heading. Anything else, a grade symbol outside the scale, a row count
    that is not the printed ``n`` or a column total that differs from the rows in a
    way ``AUTHOR_TOTALS_DISCREPANCIES`` does not pin raises ``TableIntegrityError``.
    """
    rows: list[ReleasedRow] = []
    declared_n: int | None = None
    totals: dict[str, dict[str, int]] = {spec["agent"]: {} for spec in AGENT_SPECS}
    group: str | None = None
    for row_html in _ROW_RE.findall(text):
        cells = _cells(row_html)
        if len(cells) == 1:
            match = _TOTALS_RE.match(cells[0])
            if match:
                declared_n = int(match.group(1))
            else:
                group = cells[0]
            continue
        if len(cells) != _N_CELLS:
            if group is None:
                continue  # the two header rows
            raise TableIntegrityError(
                f"row with {len(cells)} cells after the first heading: {cells!r}"
            )
        if not any(cells):
            continue
        if declared_n is not None:
            if cells[0] not in TOTALS_LABELS:
                raise TableIntegrityError(f"unexpected totals row {cells[0]!r}")
            for spec in AGENT_SPECS:
                totals[spec["agent"]][cells[0]] = int(cells[spec["column"]])
            continue
        if group is None:
            raise TableIntegrityError(f"strain row {cells[0]!r} before any heading")
        calls = {spec["agent"]: cells[spec["column"]] for spec in AGENT_SPECS}
        bad = {k: v for k, v in calls.items() if v not in RANK}
        g2m = [cells[i] for i in _G2M_COLUMNS]
        if bad or not cells[0] or any(v not in G2M_SYMBOLS for v in g2m):
            raise TableIntegrityError(
                f"row {cells[0]!r}: symbols outside the table's scales: {bad!r}, "
                f"G2/M {g2m!r}"
            )
        rows.append(
            ReleasedRow(
                label=cells[0],
                functional_group=group,
                calls=calls,
                g2m_unirradiated=g2m[0],
                g2m_irradiated=g2m[1],
            )
        )
    if declared_n is None:
        raise TableIntegrityError("no 'Totals, n=' heading in the table")
    if len(rows) != declared_n:
        raise TableIntegrityError(
            f"parsed {len(rows)} strain rows; the table prints n={declared_n}"
        )
    discrepancies: list[TotalsDiscrepancy] = []
    for spec in AGENT_SPECS:
        counts = Counter(row.calls[spec["agent"]] for row in rows)
        parsed = {
            "SSS": counts["SSS"],
            "SS": counts["SS"],
            "S": counts["S"],
            "= (or S/R)": counts["="] + counts["S/R"],
        }
        printed = totals[spec["agent"]]
        if set(printed) != set(TOTALS_LABELS):
            raise TableIntegrityError(
                f"{spec['header']}: totals block carries rows {sorted(printed)}"
            )
        for label in TOTALS_LABELS:
            if parsed[label] == printed[label]:
                continue
            pair = (parsed[label], printed[label])
            if AUTHOR_TOTALS_DISCREPANCIES.get((spec["agent"], label)) != pair:
                raise TableIntegrityError(
                    f"{spec['header']} {label!r}: {pair[0]} rows carry the grade and "
                    f"the table prints {pair[1]}; not a pinned author discrepancy"
                )
            discrepancies.append(
                TotalsDiscrepancy(
                    agent=spec["agent"], label=label, n_rows=pair[0], n_printed=pair[1]
                )
            )
    return ParsedTable(
        rows=rows,
        declared_n=declared_n,
        declared_totals=totals,
        totals_discrepancies=discrepancies,
    )


def released_deletion(
    label: str,
) -> KanMxDeletionPerturbation | ReleasedIdentifierPerturbation:
    """The deletion under the label Web Table A releases, no genome consulted.

    A cell that is exactly a systematic ORF name is a placed KanMX deletion. Any other
    cell keeps its leading name as the identifier, the reserved name in parentheses
    (footnote a) as the gene name, and the whole cell verbatim as ``strain_label``.
    """
    if _SYSTEMATIC_RE.match(label):
        return KanMxDeletionPerturbation(
            systematic_gene_name=label, perturbed_gene_name=label
        )
    match = _LABEL_RE.match(label)
    if match is None:
        raise TableIntegrityError(f"row label {label!r} has no leading gene or ORF")
    head = match.group("head")
    return ReleasedIdentifierPerturbation(
        systematic_gene_name=head,
        gene_namespace="scerevisiae_s288c_sgd_systematic",
        perturbed_gene_name=match.group("reserved") or head,
        identifier_kind=(
            "ORF, as Web Table A lists it"
            if _SYSTEMATIC_RE.match(head)
            else "gene name, as Web Table A lists it"
        ),
        strain_label=None if label == head else label,
        released_kind=ReleasedKind.deletion,
        collection=_COLLECTION,
    )


def _screen_gaps() -> list[ProvenanceGap]:
    """The replicate design the paper never states for the plating grades."""
    return [
        ProvenanceGap(
            field="n_samples", reason=ProvenanceGapReason.not_reported_by_primary
        ),
        ProvenanceGap(
            field="sample_unit", reason=ProvenanceGapReason.not_reported_by_primary
        ),
    ]


def agent_perturbations(agent: str) -> list[Any]:
    """The typed environment perturbation(s) of one agent column."""
    if agent == "gamma_ray":
        return [
            PhysicalExposurePerturbation(
                factor=PhysicalFactor.radiation,
                exposure_duration_seconds=_GAMMA_DOSE.value["exposure_seconds"],
                source_description=(
                    "gamma rays, 80 Krads; 137Cs source at a dose rate of 2.5 Krad/min"
                ),
            )
        ]
    if agent == "uv":
        return [
            PhysicalExposurePerturbation(
                factor=PhysicalFactor.radiation,
                fluence_j_per_m2=_UV.value,
                source_description="ultraviolet light",
            )
        ]
    if agent == "bleomycin":
        return [
            SmallMoleculePerturbation(
                compound=resolved_compound("bleomycin"),
                concentration=Concentration(
                    value=_BLEO.value, unit=ConcentrationUnit.ug_per_ml
                ),
            )
        ]
    if agent == "mms":
        return [
            SmallMoleculePerturbation(
                compound=resolved_compound("methyl methanesulfonate"),
                concentration=Concentration(
                    value=_MMS.value, unit=ConcentrationUnit.millimolar
                ),
            )
        ]
    if agent == "hydroxyurea":
        return [
            SmallMoleculePerturbation(
                compound=resolved_compound("hydroxyurea"),
                concentration=Concentration(
                    value=_HU.value, unit=ConcentrationUnit.millimolar
                ),
            )
        ]
    if agent == "camptothecin":
        return [
            SmallMoleculePerturbation(
                compound=resolved_compound("camptothecin"),
                concentration=Concentration(
                    value=_CAMP.value["camptothecin_ug_per_ml"],
                    unit=ConcentrationUnit.ug_per_ml,
                ),
            ),
            EnvironmentPhysicalPerturbation(
                factor=PhysicalFactor.ph,
                magnitude=Concentration(
                    value=_CAMP.value["ph"], unit=ConcentrationUnit.ph
                ),
                agent=resolved_compound("HEPES"),
            ),
            # The buffer at its stated amount, as Nichols 2011 stores a named buffer
            # beside the pH it sets.
            SmallMoleculePerturbation(
                compound=resolved_compound("HEPES"),
                concentration=Concentration(
                    value=_CAMP.value["hepes_mm"], unit=ConcentrationUnit.millimolar
                ),
            ),
        ]
    raise KeyError(agent)


def agent_environment(agent: str) -> Environment:
    """Solid YPD carrying one agent; incubation is stated for the gamma plates only."""
    gaps = [
        ProvenanceGap(
            field="aerobicity", reason=ProvenanceGapReason.not_reported_by_primary
        )
    ]
    if agent == "gamma_ray":
        return Environment(
            media=YPD_AGAR,
            temperature=Temperature(value=_FIG1.value["temperature_c"]),
            perturbations=agent_perturbations(agent),
            aerobicity=None,
            duration_hours=_FIG1.value["duration_hours"],
            provenance_gaps=gaps,
        )
    gaps.append(
        ProvenanceGap(
            field="temperature",
            reason=ProvenanceGapReason.not_reported_by_primary,
            note="the paper states an incubation (48 h at 30 C) for the gamma plates "
            "of Fig. 1 only",
        )
    )
    return Environment(
        media=YPD_AGAR,
        temperature=None,
        perturbations=agent_perturbations(agent),
        aerobicity=None,
        provenance_gaps=gaps,
    )


def raw_mirror_dir(data_root: str | None = None) -> Path:
    """``$DATA_ROOT/torchcell-raw/bennettGenesRequiredIonizing2001``."""
    return Path(data_root or os.environ["DATA_ROOT"]) / RAW_MIRROR_REL


def library_mirror_dir(data_root: str | None = None) -> Path:
    """``$DATA_ROOT/torchcell-library/bennettGenesRequiredIonizing2001``."""
    return Path(data_root or os.environ["DATA_ROOT"]) / LIBRARY_MIRROR_REL


def deposit_raw_mirror(data_root: str | None = None) -> Path:
    """Add the pinned OCR of Web Table A to the raw mirror, beside its PDF.

    The pipeline deposits ``si/si1.pdf`` with its Springer ESM retrieval record. The
    loader reads the table from the MinerU OCR of that PDF, so the OCR is a consumed
    raw file too: it is copied from the library mirror after its sha256 is verified,
    and recorded in the raw manifest with the OCR run's own processing record.
    Idempotent by sha256.
    """
    library = library_mirror_dir(data_root)
    root = raw_mirror_dir(data_root)
    source = library / SI_MD_REL
    verify_sha256(source, SI_MD_SHA256)
    dest = root / SI_MD_REL
    if dest.exists():
        if sha256_file(dest) != SI_MD_SHA256:
            raise RuntimeError(f"{dest} exists with a different sha256; refusing")
    else:
        dest.write_bytes(source.read_bytes())
    manifest_path = root / "manifest.json"
    manifest = Manifest.model_validate_json(manifest_path.read_text())
    if all(record.path != SI_MD_REL for record in manifest.files):
        manifest.files.append(
            ArtifactRecord(
                path=SI_MD_REL,
                role=ROLE_SI_OCR,
                bytes=dest.stat().st_size,
                sha256=SI_MD_SHA256,
                source=f"{LIBRARY_MIRROR_REL}/{SI_MD_REL}",
                processing=ProcessingRecord.model_validate_json(
                    (library / SI_OCR_PROVENANCE_REL).read_text()
                ),
            )
        )
        manifest_path.write_text(manifest.model_dump_json(indent=2))
    return root


def verify_quotes(data_root: str | None = None) -> int:
    """Assert every sourced quote is verbatim in its sha256-pinned OCR file."""
    library = library_mirror_dir(data_root)
    texts: dict[str, str] = {}
    for relpath, expected in ((PAPER_MD, PAPER_MD_SHA256), (SI_MD_REL, SI_MD_SHA256)):
        verify_sha256(library / relpath, expected)
        texts[relpath] = (library / relpath).read_text(encoding="utf-8")
    for key, sourced in SOURCED_VALUES.items():
        if sourced.quote not in texts[sourced.provenance.source_uri]:
            raise ValueError(f"quote of {key!r} is not verbatim in its pinned file")
    return len(SOURCED_VALUES)


class HeldOut(BaseModel):
    """Something Web Table A releases that this loader does not store."""

    what: str
    n: int
    rule: str


class DropLog(BaseModel):
    """The build's accounting, written beside ``processed/``."""

    dataset: str
    rule: str
    n_released_rows: int
    n_released_calls: int = Field(description="rows x (6 agent + 2 G2/M columns)")
    n_kept_records: int
    n_dropped_records: int
    n_under_systematic_name: int
    n_under_released_label: int
    held_out: list[HeldOut] = Field(default_factory=list)
    author_totals_discrepancies: list[TotalsDiscrepancy] = Field(default_factory=list)


@register_dataset
class DnaDamageSensitivityBennett2001Dataset(ExperimentDataset):
    """Homozygous diploid deletion x DNA-damaging agent -> ordinal sensitivity grade."""

    organism = Organism.scerevisiae

    def __init__(
        self,
        root: str = "data/torchcell/dna_damage_sensitivity_bennett2001",
        io_workers: int = 0,
        transform: Callable[..., Any] | None = None,
        pre_transform: Callable[..., Any] | None = None,
        **kwargs: Any,
    ) -> None:
        """Initialize the dataset; every row x agent call is one record."""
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
        """Web Table A as released and the pinned OCR the table is read from."""
        return [SI_PDF, SI_MD]

    def download(self) -> None:
        """Copy both files from the raw mirror, each verified against its pin."""
        os.makedirs(self.raw_dir, exist_ok=True)
        mirror = raw_mirror_dir()
        for relpath, name, expected in (
            (SI_PDF_REL, SI_PDF, SI_PDF_SHA256),
            (SI_MD_REL, SI_MD, SI_MD_SHA256),
        ):
            source = mirror / relpath
            if not source.exists():
                raise RuntimeError(
                    f"required raw artifact missing from mirror: {source}"
                )
            copy_verified(source, osp.join(self.raw_dir, name), expected)

    def _reference(
        self, environment: Environment
    ) -> EnvironmentResponseExperimentReference:
        """The wild-type diploid on the same treated plate: the table's ``=``."""
        return EnvironmentResponseExperimentReference(
            dataset_name=self.name,
            genome_reference=ReferenceGenome(
                species="Saccharomyces cerevisiae",
                strain=_STRAINS.value,
                ploidy=_PLOIDY.value,
                assembly_set=SGD_S288C_R64,
                assembly_accession=SGD_S288C_R64_GENBANK_ACCESSION,
            ),
            environment_reference=environment.model_copy(),
            phenotype_reference=EnvironmentResponsePhenotype(
                measurement_type=MeasurementType.ordinal,
                assay_type=_ASSAY.value,
                environment_response=RANK[REFERENCE_SYMBOL],
                category=_SCALE.value[REFERENCE_SYMBOL],
                category_label=REFERENCE_SYMBOL,
                units=MEASUREMENT_UNITS,
                provenance_gaps=_screen_gaps(),
            ),
        )

    def _experiment(
        self, *, label: str, symbol: str, environment: Environment
    ) -> EnvironmentResponseExperiment:
        """One (row label, agent) ordinal sensitivity record."""
        return EnvironmentResponseExperiment(
            dataset_name=self.name,
            genotype=Genotype(perturbations=[released_deletion(label)]),
            environment=environment,
            phenotype=EnvironmentResponsePhenotype(
                measurement_type=MeasurementType.ordinal,
                assay_type=_ASSAY.value,
                environment_response=RANK[symbol],
                category=_SCALE.value[symbol],
                category_label=symbol,
                units=MEASUREMENT_UNITS,
                provenance_gaps=_screen_gaps(),
            ),
        )

    @post_process
    def process(self) -> None:
        """Parse Web Table A into ordinal records; write the LMDB and the ledger."""
        verify_raw_files(self.raw_dir, {SI_PDF: SI_PDF_SHA256, SI_MD: SI_MD_SHA256})
        # Parsed and checked against the table's own totals BEFORE the store exists,
        # so a refusal leaves no empty ``processed/lmdb`` behind.
        table = parse_web_table_a(Path(self.raw_dir, SI_MD).read_text(encoding="utf-8"))
        pub_dump = Publication(doi=DOI, doi_url=f"https://doi.org/{DOI}").model_dump()

        os.makedirs(self.preprocess_dir, exist_ok=True)
        os.makedirs(self.processed_dir, exist_ok=True)
        env = lmdb.open(osp.join(self.processed_dir, "lmdb"), map_size=int(1e9))
        idx = 0
        with env.begin(write=True) as txn:
            for spec in AGENT_SPECS:
                environment = agent_environment(spec["agent"])
                ref_dump = self._reference(environment).model_dump()
                for row in table.rows:
                    experiment = self._experiment(
                        label=row.label,
                        symbol=row.calls[spec["agent"]],
                        environment=environment,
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
                    idx += 1
        env.close()

        n_rows = len(table.rows)
        n_systematic = sum(bool(_SYSTEMATIC_RE.match(r.label)) for r in table.rows)
        n_g2m = n_rows * len(_G2M_COLUMNS)
        drop_log = DropLog(
            dataset=self.name,
            rule=RETENTION_RULE,
            n_released_rows=n_rows,
            n_released_calls=idx + n_g2m,
            n_kept_records=idx,
            n_dropped_records=0,
            n_under_systematic_name=n_systematic * len(AGENT_SPECS),
            n_under_released_label=(n_rows - n_systematic) * len(AGENT_SPECS),
            held_out=[
                HeldOut(
                    what="G2/M cells (checkpoint): Unirradiated and Irradiated columns",
                    n=n_g2m,
                    rule=str(_G2M.note),
                )
            ],
            author_totals_discrepancies=table.totals_discrepancies,
        )
        with open(osp.join(self.root, _DROPPED_FILENAME), "w") as handle:
            handle.write(drop_log.model_dump_json(indent=2))
        log.info(
            "Wrote %d Bennett 2001 records (%d rows x %d agents); %d G2/M calls "
            "counted and not stored",
            idx,
            n_rows,
            len(AGENT_SPECS),
            n_g2m,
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
    root = osp.join(data_root, "data/torchcell/dna_damage_sensitivity_bennett2001")
    dataset = DnaDamageSensitivityBennett2001Dataset(root=root)
    print(f"len = {len(dataset)}")
    print(dataset[0])


if __name__ == "__main__":
    main()
