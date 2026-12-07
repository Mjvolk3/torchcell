# torchcell/datasets/scerevisiae/christiano2014
# [[torchcell.datasets.scerevisiae.christiano2014]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/datasets/scerevisiae/christiano2014
# Test file: tests/torchcell/datasets/scerevisiae/test_christiano2014.py
"""Christiano 2014 proteome-wide protein turnover in wild-type BY4742 (Cell Rep 9:1959).

Christiano, Nagaraj, Frohlich and Walther 2014 (doi:10.1016/j.celrep.2014.10.065, PMID
25466257) prelabeled *S. cerevisiae* BY4742 with heavy lysine, chased with light lysine
and fitted the decay of the heavy signal per protein. One dataset class:

- ``ProteinTurnoverChristiano2014Dataset``: ONE ``ProteinTurnoverExperiment``, the
  wild-type BY4742 culture, holding every row of Table S1 ("Protein Half-lives in S.
  cerevisiae", publisher file ``mmc2.xlsx``, mirrored as ``si/si2.xlsx``): 3,772 rows,
  3,772 protein keys.

WHAT THE RECORD STORES, COLUMN BY COLUMN.

- ``degradation_rate``: "Degradation rates (min-1)" verbatim, per minute. The paper
  fits ``ln(r+1)`` linearly and then corrects the slope "for protein dilution due to
  cell growth rate (Kdil) using 2.5 and 4 hr as cells doubling time", so the released
  rate is the ACTIVE degradation rate, dilution removed; ``measurement_type`` says so.
- ``half_life``: "t1/2 (min)" verbatim, in minutes (the rate's own time unit). The
  "t1/2 (hours)" column is the same number over 60 (checked on every row at build
  time, relative error below 1e-5) and is not stored a second time.
- ``censoring``: stated for every key, because the release resolves it for every row.
  55 rows print ``n.d.`` for the rate and for "t1/2 (min)" and ``>= 100`` for "t1/2
  (hours)". Those rows are kept as RIGHT-CENSORED half-lives: ``half_life`` is the
  printed bound in the stored unit (100 h = 6,000 min) and ``degradation_rate`` is
  ``ln 2`` over it, the upper bound on the rate that the half-life bound implies (the
  release's own identity: ``t1/2 = ln 2 / rate`` holds on all 3,717 numeric rows to a
  relative error below 2e-3). The side is stated on the censored quantity, the
  half-life; the same key bounds the rate from above. The other 3,717 keys are
  ``uncensored``. Note what the release does and does not say: 9 numeric rows print a
  half-life ABOVE 100 h (up to 1,475.6 h), so ``>= 100`` is the authors' label for the
  55 rows they did not resolve, not a cap applied to the whole table.
- ``n_replicates``: 1 for every key, the conservative end. The design is "cultured in
  biological duplicates", but Table S1 prints one fitted rate per protein and no column
  says how many cultures or time points entered a protein's fit ("a minimum of two time
  points was required"). No companion statistic allows a back-solve, so the lower end
  is taken and the design is carried as a ``SourcedValue``.
- ``degradation_rate_se``: a typed gap. The release prints no standard error. It
  prints two fit-quality columns instead, "R2 (quality of curve fitting)" and "Cv of
  slope" (leave-one-out cross-validation), which are not a standard error and which
  ``ProteinTurnoverPhenotype`` has no field for. They are NOT on the record; both are
  written for every row to ``preprocess/table_s1_rows.csv`` beside the stored key.

EVERY RELEASED ROW IS A KEY, UNDER ITS RELEASED IDENTITY. The key is the "ENSG" cell
verbatim (the systematic ORF name, including the 68 semicolon-joined protein groups
such as ``YKL163W;YKL164C``, the 2-micron ``R0020C`` / ``R0040C`` and the mitochondrial
``Q0045`` / ``Q0140`` / ``Q0250``). No name is resolved against an annotation. Six rows
cannot be keyed by that cell alone, and each is keyed by its identifier and the
worksheet row the release prints it on (``YPR033C | Table S1 row 1187``,
:data:`ROW_SEPARATOR`; the Schmidt 2016 twice-filed convention):

- ``YPR033C`` and ``YER168C`` are each filed on two rows (two UniProt isoform
  accessions of one ORF). Both rows of each are stored; neither is preferred.
- two rows have an empty "ENSG" cell (``P38088-2`` and ``P0C2I7``, the Ty1 Gag-Pol
  polyprotein). Their only released identifier is the "UNIPROT" cell, which keys them.

One "Gene name" cell is an Excel date (``YKL134C``, whose symbol OCT1 the authors'
spreadsheet converted to 1 October 2014). The sidecar CSV carries the cell as the
workbook holds it; the record is keyed by the ORF, which is intact.

THE RECORD IS ITS OWN REFERENCE. The paper measures one unperturbed wild-type strain in
one condition, so the experiment and its ``phenotype_reference`` are the same strain,
environment and values; the genotype has no perturbation.

WHAT THE SOURCE CARRIES THAT THIS LOADER DOES NOT STORE.

- Table S2, "Protein Half-lives in S. pombe" (``mmc3.xlsx``, 3,075 rows): another
  organism (strain MKSP201). This package is *S. cerevisiae*; the rows are held out and
  the file is not consumed.
- Table S5 (in the supplemental PDF): 50 fold changes of degradation rate, wild type
  over ``hrd1`` deletion. A ratio of two rates with no per-strain rate released, so it
  is not a ``ProteinTurnoverPhenotype`` record.
- "R2" and "Cv of slope" of Table S1 (3,772 values each): see above, sidecar only.
- Tables S3 and S4 are literature comparisons and class assignments, not measurements.

PAPER COUNT, REPRODUCED. "Curve fitting and stringent filtering ... yielded
high-confidence half-life measurements for 3,676 (85% of identified proteins)": 3,676
of the 3,772 released rows have R2 >= 0.9 ("protein with R2 >= 0.9 were kept for
half-life calculation"). The release still prints the other 96 rows with their rates,
and they are stored; the R2 that separates them is in the sidecar.

TEMPERATURE IS A TYPED GAP. The paper states 30 C for the heavy-lysine preculture only
("precultured in 5 ml medium containing heavy lysine overnight at 30 C"; the OCR
prints the degree sign as a control character, kept verbatim in the quote); the
temperature of the 500 ml culture that was chased and sampled is not stated.
"""

from __future__ import annotations

import csv
import datetime as dt
import logging
import math
import os
import os.path as osp
import re
from collections import Counter
from pathlib import Path
from typing import Any

import openpyxl
from pydantic import BaseModel, ConfigDict

from torchcell.data import (
    ExperimentDataset,
    Organism,
    check_manifest_pin,
    link_verified,
    post_process,
    verify_raw_files,
)
from torchcell.datamodels.compound_identity import resolved_compound
from torchcell.datamodels.schema import (
    Censoring,
    ComponentDefinition,
    Compound,
    Concentration,
    ConcentrationUnit,
    Environment,
    EukaryoticStrainBackground,
    Experiment,
    ExperimentReference,
    Genotype,
    Media,
    MediaComponent,
    MediaComponentRole,
    ProteinTurnoverExperiment,
    ProteinTurnoverExperimentReference,
    ProteinTurnoverPhenotype,
    Publication,
    StrainReferenceGenome,
)
from torchcell.datamodels.strain_background import standard_background
from torchcell.datasets.dataset_registry import register_dataset
from torchcell.literature.manifest import Manifest
from torchcell.sequence.genome.registry import (
    SGD_S288C_R64,
    SGD_S288C_R64_GENBANK_ACCESSION,
)
from torchcell.verification.report import (
    Level,
    LevelResult,
    Provenance,
    VerificationReport,
)
from torchcell.verification.sourced import (
    ProvenanceGap,
    ProvenanceGapReason,
    SourcedValue,
)

logging.basicConfig(level=logging.INFO)
log = logging.getLogger(__name__)

# --------------------------------------------------------------------------- #
# Provenance anchors
# --------------------------------------------------------------------------- #
CITATION_KEY = "christianoGlobalProteomeTurnover2014"
DOI = "10.1016/j.celrep.2014.10.065"
PUBMED_ID = "25466257"
TITLE = "Global Proteome Turnover Analyses of the Yeasts S. cerevisiae and S. pombe"
RAW_DIR_REL = f"torchcell-raw/{CITATION_KEY}"
DATASET_ROOT_REL = "data/torchcell/protein_turnover_christiano2014"

PAPER_MD = "paper.md"
PAPER_MD_SHA256 = "ae0bea58bbca13436ebe363633470cb9f844055ca57377cbdcf3d0156e5db4fd"
SI_MD = "si/si1.md"
SI_MD_SHA256 = "56bc105909ddb249a60c13c261dc988a66ec15fc89bc9311eb883ddf0346d61f"

#: Table S1, the publisher's ``mmc2.xlsx``, under the name the mirror files it by.
TABLE_S1_FILENAME = "si2.xlsx"
TABLE_S1_REL = f"si/{TABLE_S1_FILENAME}"
TABLE_S1_SHA256 = "b819e33c2fc84ee5c80c0207925e572131aac009ce13e408e45732162e546252"
TABLE_S1_URL = (
    "https://ars.els-cdn.com/content/image/1-s2.0-S2211124714009346-mmc2.xlsx"
)
TABLE_S1_SHEET = "Sheet1"

MEASUREMENT_TYPE = (
    "pulse_silac_heavy_lysine_chase_dilution_corrected_degradation_rate_per_minute"
)
BACKGROUND_STRAIN = "BY4742"


# --------------------------------------------------------------------------- #
# Sourced statements (verbatim substrings of the mirrored OCR, audited by the tests)
# --------------------------------------------------------------------------- #
def _paper_sv(value: object, quote: str, note: str | None = None) -> SourcedValue:
    """A SourcedValue pinned to the mirrored ``paper.md``."""
    return SourcedValue(
        value=value,
        provenance=Provenance(
            source_uri=PAPER_MD, citation_key=CITATION_KEY, sha256=PAPER_MD_SHA256
        ),
        quote=quote,
        note=note,
    )


def _si_sv(value: object, quote: str, note: str | None = None) -> SourcedValue:
    """A SourcedValue pinned to the mirrored ``si/si1.md`` (the supplemental PDF)."""
    return SourcedValue(
        value=value,
        provenance=Provenance(
            source_uri=SI_MD, citation_key=CITATION_KEY, sha256=SI_MD_SHA256
        ),
        quote=quote,
        note=note,
    )


MEDIUM_QUOTE = (
    "S. cerevisiae strains were grown in synthetic medium containing 6.7 g/l yeast "
    "nitrogen base, 2 g/l dropout mix (US Biological) containing all amino acids "
    "except lysine and 2% glucose."
)
DESIGN_QUOTE = (
    "cells are cultured in biological duplicates up to optical density 600 = 0.4 in "
    "500 ml"
)

SOURCED_VALUES: dict[str, SourcedValue] = {
    "strain": _paper_sv(
        BACKGROUND_STRAIN,
        "All experiments with S. cerevisiae (wild-type) were performed with the BY4742 "
        "strain (Open Biosystems).",
    ),
    "strain_genotype": _paper_sv(
        "his3Δ1 leu2Δ0 lys2Δ0 ura3Δ0",
        "isogenic to wild-type BY4742 genetic background (his3D1; leu2D; lys2D; ura3D)",
        note="the OCR renders the deletion symbol as 'D' and the paper prints the "
        "alleles without the '0' suffix; these are BY4742's four standard markers",
    ),
    "medium": _paper_sv(
        "6.7 g/L yeast nitrogen base + 2 g/L lysine drop-out mix + 2% glucose",
        MEDIUM_QUOTE,
    ),
    "heavy_prelabel": _paper_sv(
        "30 mg/L [13C6/15N2] L-lysine",
        "For heavy prelabeling, heavy [13C6/15N2] L-lysine (Cambridge Isotope Labs) "
        "was added to a final concentration of 30 mg/l.",
    ),
    "preculture": _paper_sv(
        30.0,
        "Cells were precultured in 5 ml medium containing heavy lysine overnight at "
        "30\x04C and repeated twice.",
        note="the only temperature the paper states for S. cerevisiae; it is the "
        "preculture's, so the sampled culture's temperature is a typed gap. The OCR "
        "renders the degree sign as the control character U+0004, kept verbatim",
    ),
    "biological_duplicates": _paper_sv(2, DESIGN_QUOTE),
    "chase": _paper_sv(
        "light L-lysine chase",
        "After three washes at 4\x04C with cold SILAC medium without lysine, cells "
        "are transferred to SILAC medium containing light lysine.",
        note="the OCR renders the degree sign as the control character U+0004",
    ),
    "time_points_min": _paper_sv(
        [0, 5, 15, 30, 60, 120, 180],
        "For S. cerevisiae, cells are harvested at 0, 5, 15, 30, 60, 120, and 180 min.",
    ),
    "technical_duplicates": _paper_sv(
        2,
        "Mass spectrometry analysis was run for each time point in technical "
        "duplicates.",
    ),
    "minimum_time_points": _paper_sv(
        2,
        "For S. cerevisiae, which was fully labeled, a minimum of two time points was "
        "required to calculate decay rates (Kdeg).",
    ),
    "fit": _paper_sv(
        "linear fit of ln(r+1) against time",
        "ln(r+1) were linearly fitted to get access to apparent degradation",
    ),
    "dilution_correction": _paper_sv(
        2.5,
        "rates were further corrected for protein dilution due to cell growth rate "
        "(Kdil) using 2.5 and 4 hr as cells doubling time for S. cerevisiae and S. "
        "pombe, respectively",
        note="the doubling time in hours used for S. cerevisiae; the released rate is "
        "the fitted slope less ln 2 over it",
    ),
    "r2_filter": _paper_sv(
        0.9,
        "Goodness-of-fit of linear regressions (R<sup>2</sup>) were calculated and "
        "protein with R<sup>2</sup> R 0.9 were kept for half-life calculation.",
        note="the OCR renders the 'greater than or equal' sign as 'R'",
    ),
    "cv_of_slope": _paper_sv(
        "coefficient of variation of the slope, leave-one-out cross-validation",
        "coefficient of variation of the slope analyzed by leave-one-out "
        "cross-validation",
    ),
    "high_confidence_proteins": _paper_sv(
        3676,
        "yielded high-confidence half-life measurements for 3,676 (85% of identified "
        "proteins)",
        note="reproduced from Table S1: 3,676 of its 3,772 rows have R2 >= 0.9",
    ),
    "table_s1": _si_sv(
        "Table S1 columns",
        "This table contains the degradation rates (min-1), the quality of the curve "
        "fitting (R2), the protein half-lives in minutes and hours and the analysis of "
        "the slope variability analyzed by leave-one-out cross validation determined "
        "in S. cerevisiae.",
    ),
}
"""Every statement the record rests on that is not a released cell of Table S1."""


# --------------------------------------------------------------------------- #
# Table S1
# --------------------------------------------------------------------------- #
HEADER: tuple[str, ...] = (
    "UNIPROT",
    "ENSG",
    "Degradation rates (min-1)",
    "R2 (quality of curve fitting)",
    "t1/2 (min)",
    "t1/2 (hours)",
    "Cv of slope",
    "Gene name",
    "Protein name",
)
FIRST_DATA_ROW = 2
NOT_DETERMINED = "n.d."
BOUND_RE = re.compile(r"^>= (\d+)$")
MINUTES_PER_HOUR = 60.0
#: Joins an identifier to the worksheet row of a row the "ENSG" cell cannot key alone.
ROW_SEPARATOR = " | Table S1 row "

#: Counts of the pinned release, checked on every build (``check_release``).
EXPECTED_ROWS = 3772
#: The one wild-type record that holds every Table S1 row.
EXPECTED_RECORDS = 1
#: Share of the stored keys expected among the S288C systematic names (a finding, never
#: a gate: protein-group rows and row-keyed rows are stored as released).
MIN_SGD_CONTAINMENT = 0.99
EXPECTED_CENSORED = 55
EXPECTED_TWICE_FILED = 4
EXPECTED_WITHOUT_ORF = 2
EXPECTED_R2_AT_LEAST_FILTER = 3676
#: ``t1/2 (min) = ln 2 / rate`` holds to this relative error (released at 7 digits).
HALF_LIFE_IDENTITY_TOLERANCE = 2e-3
#: ``t1/2 (hours) = t1/2 (min) / 60`` holds to this relative error.
HOURS_IDENTITY_TOLERANCE = 1e-5

#: Released rows of the source this loader holds out, counted from the mirrored files.
S_POMBE_TABLE_S2_ROWS = 3075
HRD1_TABLE_S5_ROWS = 50


class SheetLayoutError(ValueError):
    """Table S1 does not have the layout the reader was written against."""


class ReleaseRow(BaseModel):
    """One row of Table S1, cell for cell.

    ``rate`` and ``half_life_min`` are ``None`` exactly on a row that prints ``n.d.``;
    such a row carries ``bound_hours``, the number after ``>=`` in "t1/2 (hours)".
    ``gene_name`` is the cell as the workbook holds it (one is an Excel date, kept as
    its ISO string).
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    row: int
    uniprot: str
    ensg: str | None
    rate: float | None
    r2: float
    half_life_min: float | None
    half_life_hours: float | None
    bound_hours: float | None
    cv_of_slope: float
    gene_name: str | None
    protein_name: str | None

    @property
    def censored(self) -> bool:
        """True for a row released as ``n.d.`` with a ``>=`` half-life bound."""
        return self.bound_hours is not None


def _number(value: Any, row: int, column: str) -> float:
    """A numeric cell as a float; anything else is a layout error."""
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise SheetLayoutError(f"Table S1 row {row} '{column}' is {value!r}")
    return float(value)


def _text(value: Any, row: int, column: str) -> str | None:
    """A text cell, ``None`` for an empty one; a date cell as its ISO string."""
    if value is None:
        return None
    if isinstance(value, dt.datetime):
        return value.isoformat()
    if not isinstance(value, str):
        raise SheetLayoutError(f"Table S1 row {row} '{column}' is {value!r}")
    return value


def parse_row(row: int, cells: tuple[Any, ...]) -> ReleaseRow:
    """One worksheet row as a ``ReleaseRow``; an unexpected cell raises."""
    if len(cells) != len(HEADER):
        raise SheetLayoutError(f"Table S1 row {row} has {len(cells)} cells")
    uniprot, ensg, rate, r2, hl_min, hl_hours, cv, gene_name, protein_name = cells
    if not isinstance(uniprot, str) or not uniprot:
        raise SheetLayoutError(f"Table S1 row {row} has no UNIPROT cell")
    if ensg is not None and (not isinstance(ensg, str) or not ensg):
        raise SheetLayoutError(f"Table S1 row {row} 'ENSG' is {ensg!r}")
    if rate == NOT_DETERMINED:
        match = BOUND_RE.match(hl_hours) if isinstance(hl_hours, str) else None
        if hl_min != NOT_DETERMINED or match is None:
            raise SheetLayoutError(
                f"Table S1 row {row} prints n.d. for the rate but "
                f"{hl_min!r} / {hl_hours!r} for the half-life"
            )
        measured: tuple[float | None, float | None, float | None, float | None] = (
            None,
            None,
            None,
            float(match.group(1)),
        )
    else:
        measured = (
            _number(rate, row, HEADER[2]),
            _number(hl_min, row, HEADER[4]),
            _number(hl_hours, row, HEADER[5]),
            None,
        )
    return ReleaseRow(
        row=row,
        uniprot=uniprot,
        ensg=ensg,
        rate=measured[0],
        r2=_number(r2, row, HEADER[3]),
        half_life_min=measured[1],
        half_life_hours=measured[2],
        bound_hours=measured[3],
        cv_of_slope=_number(cv, row, HEADER[6]),
        gene_name=_text(gene_name, row, HEADER[7]),
        protein_name=_text(protein_name, row, HEADER[8]),
    )


def read_release(path: str | Path) -> list[ReleaseRow]:
    """Every data row of Table S1, in worksheet order."""
    workbook = openpyxl.load_workbook(str(path), read_only=True, data_only=True)
    try:
        cells = [
            tuple(row) for row in workbook[TABLE_S1_SHEET].iter_rows(values_only=True)
        ]
    finally:
        workbook.close()
    if not cells or tuple(cells[0]) != HEADER:
        raise SheetLayoutError(
            f"Table S1 header is {cells[0] if cells else None!r}, expected {HEADER!r}"
        )
    return [
        parse_row(index, row) for index, row in enumerate(cells[1:], FIRST_DATA_ROW)
    ]


def stored_keys(rows: list[ReleaseRow]) -> list[str]:
    """The record key of each row, in row order; every row gets its own key.

    The "ENSG" cell verbatim when it is filled and no other row carries it. A row
    whose cell is empty, or is filed on another row too, is keyed by its identifier
    (the "ENSG" cell, else the "UNIPROT" cell) and its worksheet row.
    """
    filed = Counter(row.ensg for row in rows if row.ensg is not None)
    keys = [
        row.ensg
        if row.ensg is not None and filed[row.ensg] == 1
        else f"{row.ensg or row.uniprot}{ROW_SEPARATOR}{row.row}"
        for row in rows
    ]
    if len(set(keys)) != len(keys):
        raise RuntimeError("two rows of Table S1 produce one record key")
    return keys


def stored_half_life_min(row: ReleaseRow) -> float:
    """The half-life stored for a row, in minutes: the cell, or the printed bound."""
    if row.bound_hours is not None:
        return row.bound_hours * MINUTES_PER_HOUR
    if row.half_life_min is None:
        raise RuntimeError(
            f"Table S1 row {row.row} has neither a half-life nor a bound"
        )
    return row.half_life_min


def stored_rate(row: ReleaseRow) -> float:
    """The rate stored for a row, per minute: the cell, or ``ln 2`` over the bound."""
    if row.rate is not None:
        return row.rate
    return math.log(2) / stored_half_life_min(row)


def half_life_identity_error(rows: list[ReleaseRow]) -> float:
    """Maximum of ``|ln 2 / rate - t1/2 (min)| / t1/2 (min)`` over the numeric rows."""
    return max(
        abs(math.log(2) / row.rate - row.half_life_min) / row.half_life_min
        for row in rows
        if row.rate is not None and row.half_life_min is not None
    )


def hours_identity_error(rows: list[ReleaseRow]) -> float:
    """Maximum of ``|t1/2 (min) / 60 - t1/2 (hours)| / t1/2 (hours)``, numeric rows."""
    return max(
        abs(row.half_life_min / MINUTES_PER_HOUR - row.half_life_hours)
        / row.half_life_hours
        for row in rows
        if row.half_life_min is not None and row.half_life_hours is not None
    )


class Ledger(BaseModel):
    """What the build read from Table S1 and what it stored, row for row."""

    dataset: str
    release_rows: int
    stored_keys: int
    dropped_rows: int
    censored_keys: int
    uncensored_keys: int
    twice_filed_rows: int
    rows_without_orf: int
    row_keyed: list[str]
    protein_group_rows: int
    rows_r2_at_least_filter: int
    half_life_identity_max_relative_error: float
    hours_identity_max_relative_error: float
    held_out_s_pombe_table_s2_rows: int
    held_out_hrd1_table_s5_rows: int


def ledger(dataset: str, rows: list[ReleaseRow], keys: list[str]) -> Ledger:
    """The accounting of one build."""
    filed = Counter(row.ensg for row in rows if row.ensg is not None)
    censored = sum(row.censored for row in rows)
    return Ledger(
        dataset=dataset,
        release_rows=len(rows),
        stored_keys=len(keys),
        dropped_rows=len(rows) - len(keys),
        censored_keys=censored,
        uncensored_keys=len(rows) - censored,
        twice_filed_rows=sum(
            1 for row in rows if row.ensg is not None and filed[row.ensg] > 1
        ),
        rows_without_orf=sum(1 for row in rows if row.ensg is None),
        row_keyed=[key for key in keys if ROW_SEPARATOR in key],
        protein_group_rows=sum(
            1 for row in rows if row.ensg is not None and ";" in row.ensg
        ),
        rows_r2_at_least_filter=sum(
            1 for row in rows if row.r2 >= SOURCED_VALUES["r2_filter"].value
        ),
        half_life_identity_max_relative_error=half_life_identity_error(rows),
        hours_identity_max_relative_error=hours_identity_error(rows),
        held_out_s_pombe_table_s2_rows=S_POMBE_TABLE_S2_ROWS,
        held_out_hrd1_table_s5_rows=HRD1_TABLE_S5_ROWS,
    )


def check_release(rows: list[ReleaseRow]) -> Ledger:
    """Hold the parsed table to the pinned release's counts and its own identities."""
    keys = stored_keys(rows)
    if len({row.uniprot for row in rows}) != len(rows):
        raise RuntimeError("Table S1 repeats a UNIPROT cell")
    book = ledger("ProteinTurnoverChristiano2014Dataset", rows, keys)
    expected = {
        "release_rows": EXPECTED_ROWS,
        "censored_keys": EXPECTED_CENSORED,
        "twice_filed_rows": EXPECTED_TWICE_FILED,
        "rows_without_orf": EXPECTED_WITHOUT_ORF,
        "rows_r2_at_least_filter": EXPECTED_R2_AT_LEAST_FILTER,
        "dropped_rows": 0,
    }
    found = {name: getattr(book, name) for name in expected}
    if found != expected:
        raise RuntimeError(
            f"Table S1 counts are {found}, the pinned release {expected}"
        )
    if book.half_life_identity_max_relative_error > HALF_LIFE_IDENTITY_TOLERANCE:
        raise RuntimeError(
            "t1/2 (min) departs from ln 2 / rate by "
            f"{book.half_life_identity_max_relative_error:.2e}"
        )
    if book.hours_identity_max_relative_error > HOURS_IDENTITY_TOLERANCE:
        raise RuntimeError(
            "t1/2 (hours) departs from t1/2 (min) / 60 by "
            f"{book.hours_identity_max_relative_error:.2e}"
        )
    for row in rows:
        if row.rate is not None and not 0 < row.rate < math.inf:
            raise RuntimeError(f"Table S1 row {row.row} has the rate {row.rate}")
    return book


SIDECAR_COLUMNS: tuple[str, ...] = (
    "table_s1_row",
    "stored_key",
    "uniprot",
    "ensg",
    "degradation_rate_per_min",
    "r2",
    "half_life_min",
    "half_life_hours",
    "half_life_bound_hours",
    "cv_of_slope",
    "gene_name",
    "protein_name",
)


def write_sidecar(path: str | Path, rows: list[ReleaseRow], keys: list[str]) -> None:
    """Every released cell of every row beside its stored key (R2 and Cv included)."""
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(SIDECAR_COLUMNS)
        for row, key in zip(rows, keys, strict=True):
            writer.writerow(
                [
                    row.row,
                    key,
                    row.uniprot,
                    row.ensg,
                    row.rate,
                    row.r2,
                    row.half_life_min,
                    row.half_life_hours,
                    row.bound_hours,
                    row.cv_of_slope,
                    row.gene_name,
                    row.protein_name,
                ]
            )


# --------------------------------------------------------------------------- #
# Strain, medium, environment, phenotype
# --------------------------------------------------------------------------- #
def christiano_background() -> EukaryoticStrainBackground:
    """BY4742, sourced by the paper's strain sentence and its printed markers."""
    return standard_background(
        BACKGROUND_STRAIN,
        provenance=[SOURCED_VALUES["strain"], SOURCED_VALUES["strain_genotype"]],
    )


BY4742_GENOME = StrainReferenceGenome(
    species="Saccharomyces cerevisiae",
    strain=BACKGROUND_STRAIN,
    ploidy="haploid",
    background=christiano_background(),
    assembly_set=SGD_S288C_R64,
    assembly_accession=SGD_S288C_R64_GENBANK_ACCESSION,
)

CHASE_MEDIUM: Media = Media(
    name="synthetic medium (6.7 g/L YNB, 2 g/L lysine drop-out mix, 2% glucose) "
    "+ light L-lysine, liquid",
    state="liquid",
    is_synthetic=True,
    base_medium="SC",
    components=[
        MediaComponent(
            compound=Compound(name="yeast nitrogen base"),
            role=MediaComponentRole.other,
            concentration=Concentration(value=6.7, unit=ConcentrationUnit.g_per_l),
            definition=ComponentDefinition.composition_deferred,
            provenance=[SOURCED_VALUES["medium"]],
            note="the paper names neither a product nor whether the base carries "
            "amino acids or ammonium sulfate",
        ),
        MediaComponent(
            compound=Compound(name="drop-out mix without lysine (US Biological)"),
            role=MediaComponentRole.other,
            concentration=Concentration(value=2.0, unit=ConcentrationUnit.g_per_l),
            definition=ComponentDefinition.composition_deferred,
            provenance=[SOURCED_VALUES["medium"]],
            note="'containing all amino acids except lysine'; the product's "
            "composition is not printed",
        ),
        MediaComponent(
            compound=resolved_compound("D-glucose"),
            role=MediaComponentRole.carbon_source,
            concentration=Concentration(value=2.0, unit=ConcentrationUnit.percent_w_v),
            provenance=[SOURCED_VALUES["medium"]],
            note="the source writes '2%' with no w/v or v/v basis; recorded as w/v",
        ),
        MediaComponent(
            compound=resolved_compound("L-lysine"),
            role=MediaComponentRole.amino_acid,
            concentration=None,
            provenance=[SOURCED_VALUES["chase"]],
            note="the chase: unlabeled ('light') lysine replaces the 30 mg/L heavy "
            "[13C6/15N2] L-lysine of the prelabeling culture; the paper does not "
            "state the light lysine concentration",
        ),
    ],
    provenance=[
        SOURCED_VALUES["medium"],
        SOURCED_VALUES["heavy_prelabel"],
        SOURCED_VALUES["chase"],
        SOURCED_VALUES["time_points_min"],
    ],
)
"""The medium the turnover was measured in: the lysine drop-out synthetic medium after
the switch from heavy to light lysine, sampled from 0 to 180 min."""


def environment() -> Environment:
    """The chased culture; its temperature is a typed gap (stated for the preculture)."""
    return Environment(
        media=CHASE_MEDIUM,
        temperature=None,
        provenance_gaps=[
            ProvenanceGap(
                field="temperature",
                reason=ProvenanceGapReason.not_reported_by_primary,
                looked_in=Provenance(
                    source_uri=PAPER_MD,
                    citation_key=CITATION_KEY,
                    sha256=PAPER_MD_SHA256,
                    page="Experimental Procedures: Strains and Cell Culture; Pulse "
                    "SILAC",
                ),
                note="30 C is stated for the overnight heavy-lysine preculture only "
                "(SOURCED_VALUES['preculture']); the temperature of the 500 ml "
                "culture that was chased and sampled is not stated",
            )
        ],
    )


def phenotype(rows: list[ReleaseRow], keys: list[str]) -> ProteinTurnoverPhenotype:
    """Table S1 as one phenotype: rate, half-life and censoring for every row."""
    return ProteinTurnoverPhenotype(
        degradation_rate={
            key: stored_rate(row) for key, row in zip(keys, rows, strict=True)
        },
        half_life={
            key: stored_half_life_min(row) for key, row in zip(keys, rows, strict=True)
        },
        n_replicates={key: 1 for key in keys},
        measurement_type=MEASUREMENT_TYPE,
        censoring={
            key: Censoring.right if row.censored else Censoring.uncensored
            for key, row in zip(keys, rows, strict=True)
        },
        provenance_gaps=[
            ProvenanceGap(
                field="degradation_rate_se",
                reason=ProvenanceGapReason.not_reported_by_primary,
                looked_in=Provenance(
                    source_uri=SI_MD,
                    citation_key=CITATION_KEY,
                    sha256=SI_MD_SHA256,
                    page="Table S1 legend",
                ),
                note="Table S1 prints no standard error of the rate. It prints the "
                "fit's R2 and the leave-one-out coefficient of variation of the "
                "slope, which are not a standard error; both are in "
                "preprocess/table_s1_rows.csv for every row",
            )
        ],
    )


PUBLICATION = Publication(
    pubmed_id=PUBMED_ID,
    pubmed_url=f"https://pubmed.ncbi.nlm.nih.gov/{PUBMED_ID}/",
    doi=DOI,
    doi_url=f"https://doi.org/{DOI}",
)


# --------------------------------------------------------------------------- #
# Raw mirror
# --------------------------------------------------------------------------- #
def _data_root() -> str:
    """``DATA_ROOT`` from the environment or the repo ``.env``."""
    from dotenv import load_dotenv

    load_dotenv()
    return os.environ["DATA_ROOT"]


def raw_mirror_dir(data_root: str | None = None) -> Path:
    """``$DATA_ROOT/torchcell-raw/christianoGlobalProteomeTurnover2014``."""
    return Path(data_root or _data_root()) / RAW_DIR_REL


def load_manifest(data_root: str | None = None) -> Manifest:
    """Read the raw mirror's ``manifest.json`` (written by the retrieval stage)."""
    path = raw_mirror_dir(data_root) / "manifest.json"
    return Manifest.model_validate_json(path.read_text())


def manifest_sha256(manifest: Manifest, relpath: str) -> str:
    """The recorded sha256 of one mirror file."""
    for record in manifest.files:
        if record.path == relpath:
            return record.sha256
    raise KeyError(f"{relpath} is not in the raw-mirror manifest")


# --------------------------------------------------------------------------- #
# Dataset
# --------------------------------------------------------------------------- #
@register_dataset
class ProteinTurnoverChristiano2014Dataset(ExperimentDataset):
    """Pulse-SILAC degradation rates of wild-type BY4742, all of Table S1, one record."""

    organism = Organism.scerevisiae
    #: The one record is the unperturbed wild type, so the gene set is legitimately
    #: empty.
    has_gene_perturbations = False

    def __init__(
        self,
        root: str = DATASET_ROOT_REL,
        io_workers: int = 0,
        transform: Any | None = None,
        pre_transform: Any | None = None,
        **kwargs: Any,
    ) -> None:
        """Initialize the dataset (no genome: every row is keyed as released)."""
        super().__init__(root, io_workers, transform, pre_transform, **kwargs)

    @property
    def experiment_class(self) -> type[Experiment]:
        """Experiment schema class produced by this dataset."""
        return ProteinTurnoverExperiment

    @property
    def reference_class(self) -> type[ExperimentReference]:
        """Experiment-reference schema class produced by this dataset."""
        return ProteinTurnoverExperimentReference

    @property
    def raw_file_names(self) -> list[str]:
        """Table S1 under the name the mirror files it by."""
        return [TABLE_S1_FILENAME]

    def download(self) -> None:
        """Link Table S1 from the raw mirror into ``raw/`` after verifying its pin.

        The pin is canonical; the manifest is the retrieval record and must carry the
        same digest, else ``ManifestPinMismatchError`` names both.
        """
        data_root = _data_root()
        manifest = load_manifest(data_root)
        check_manifest_pin(
            TABLE_S1_REL, manifest_sha256(manifest, TABLE_S1_REL), TABLE_S1_SHA256
        )
        os.makedirs(self.raw_dir, exist_ok=True)
        link_verified(
            raw_mirror_dir(data_root) / TABLE_S1_REL,
            osp.join(self.raw_dir, TABLE_S1_FILENAME),
            TABLE_S1_SHA256,
        )
        log.info("Christiano 2014 Table S1 linked into %s", self.raw_dir)

    def _read_release(self) -> list[ReleaseRow]:
        """Table S1 from ``raw/`` (the file boundary the tests replace)."""
        return read_release(osp.join(self.raw_dir, TABLE_S1_FILENAME))

    @post_process
    def process(self) -> None:
        """Write the one wild-type record, the row sidecar and the ledger."""
        verify_raw_files(self.raw_dir, {TABLE_S1_FILENAME: TABLE_S1_SHA256})
        rows = self._read_release()
        book = check_release(rows).model_copy(update={"dataset": self.name})
        keys = stored_keys(rows)

        os.makedirs(self.preprocess_dir, exist_ok=True)
        os.makedirs(self.processed_dir, exist_ok=True)
        write_sidecar(osp.join(self.preprocess_dir, "table_s1_rows.csv"), rows, keys)
        with open(
            osp.join(self.preprocess_dir, "christiano2014_ledger.json"), "w"
        ) as handle:
            handle.write(book.model_dump_json(indent=2))

        culture = environment()
        measured = phenotype(rows, keys)
        experiment = ProteinTurnoverExperiment(
            dataset_name=self.name,
            genotype=Genotype(perturbations=[]),
            environment=culture,
            phenotype=measured,
        )
        reference = ProteinTurnoverExperimentReference(
            dataset_name=self.name,
            genome_reference=BY4742_GENOME,
            environment_reference=culture.model_copy(),
            phenotype_reference=measured.model_copy(),
        )
        env, interned_env = self._open_write_lmdb(osp.join(self.processed_dir, "lmdb"))
        with env.begin(write=True) as txn, interned_env.begin(write=True) as itxn:
            txn.put(b"0", self._intern_record(experiment, reference, PUBLICATION, itxn))
        env.close()
        interned_env.close()
        log.info(
            "Christiano 2014: wrote 1 record holding %d of %d Table S1 rows "
            "(%d right-censored half-lives)",
            book.stored_keys,
            book.release_rows,
            book.censored_keys,
        )

    def preprocess_raw(self, df: Any, preprocess: dict[str, Any] | None = None) -> Any:
        """Preprocessing is handled inside ``process()``."""
        return df

    def create_experiment(self) -> None:
        """The record is built inside ``process()``."""
        raise NotImplementedError("the record is built inside process()")


# --------------------------------------------------------------------------- #
# Verification
# --------------------------------------------------------------------------- #
VERIFICATION_NAME = "protein_turnover_christiano2014"


def _gate(level: Level, name: str, passed: bool, message: str) -> LevelResult:
    return LevelResult(level=level, name=name, passed=passed, message=message)


def check_keys(records: list[dict[str, Any]], rows: list[ReleaseRow]) -> LevelResult:
    """L1: every map of every record is keyed by exactly the released rows' keys."""
    keys = set(stored_keys(rows))
    maps = [
        set(phenotype[field])
        for record in records
        for phenotype in (
            record["experiment"]["phenotype"],
            record["reference"]["phenotype_reference"],
        )
        for field in ("degradation_rate", "half_life", "censoring", "n_replicates")
    ]
    wrong = sum(1 for held in maps if held != keys)
    return _gate(
        Level.L1,
        "every_released_row_is_one_key",
        wrong == 0 and len(keys) == EXPECTED_ROWS,
        f"{len(keys)} released rows (pinned {EXPECTED_ROWS}); {wrong} of {len(maps)} "
        "stored maps depart from the released key set",
    )


def check_unperturbed(records: list[dict[str, Any]]) -> LevelResult:
    """L1: the wild-type record carries no perturbation."""
    perturbed = sum(
        len(record["experiment"]["genotype"]["perturbations"]) for record in records
    )
    return _gate(
        Level.L1,
        "wild_type_has_no_perturbation",
        perturbed == 0,
        f"{perturbed} perturbations over {len(records)} records",
    )


def check_values_match_release(
    records: list[dict[str, Any]], rows: list[ReleaseRow]
) -> LevelResult:
    """L2: stored rate, half-life and censoring equal the re-read Table S1, cell for cell."""
    keys = stored_keys(rows)
    released = {
        key: (
            stored_rate(row),
            stored_half_life_min(row),
            (Censoring.right if row.censored else Censoring.uncensored).value,
        )
        for key, row in zip(keys, rows, strict=True)
    }
    mismatched = 0
    compared = 0
    for record in records:
        phenotype = record["experiment"]["phenotype"]
        for key, expected in released.items():
            compared += 1
            censoring = phenotype["censoring"].get(key)
            stored = (
                phenotype["degradation_rate"].get(key),
                phenotype["half_life"].get(key),
                getattr(censoring, "value", censoring),
            )
            mismatched += stored != expected
    return _gate(
        Level.L2,
        "stored_values_equal_table_s1",
        mismatched == 0 and compared > 0,
        f"{mismatched} of {compared} (key, rate, half-life, censoring) cells differ "
        "from the re-read release",
    )


def check_censoring(records: list[dict[str, Any]]) -> LevelResult:
    """L3: the pinned number of right-censored keys, each with ``ln 2`` over its bound."""
    censored = 0
    off_identity = 0
    for record in records:
        phenotype = record["experiment"]["phenotype"]
        for key, state in phenotype["censoring"].items():
            if getattr(state, "value", state) != Censoring.right.value:
                continue
            censored += 1
            implied = math.log(2) / float(phenotype["half_life"][key])
            off_identity += not math.isclose(
                float(phenotype["degradation_rate"][key]), implied, rel_tol=1e-12
            )
    return _gate(
        Level.L3,
        "censored_half_lives_are_the_printed_bound",
        censored == EXPECTED_CENSORED * len(records) and off_identity == 0,
        f"{censored} right-censored keys (pinned {EXPECTED_CENSORED} per record); "
        f"{off_identity} whose rate is not ln 2 over the stored bound",
    )


def check_half_life_identity(records: list[dict[str, Any]]) -> LevelResult:
    """L3: ``t1/2 = ln 2 / rate`` within the release's own rounding, every key."""
    worst = 0.0
    pairs = 0
    for record in records:
        phenotype = record["experiment"]["phenotype"]
        for key, rate in phenotype["degradation_rate"].items():
            half_life = float(phenotype["half_life"][key])
            worst = max(worst, abs(math.log(2) / float(rate) - half_life) / half_life)
            pairs += 1
    return _gate(
        Level.L3,
        "half_life_is_ln2_over_rate",
        pairs > 0 and worst <= HALF_LIFE_IDENTITY_TOLERANCE,
        f"max relative error {worst:.3g} over {pairs} (rate, half-life) pairs "
        f"(tolerance {HALF_LIFE_IDENTITY_TOLERANCE})",
    )


def check_own_reference(records: list[dict[str, Any]]) -> LevelResult:
    """L3: the record is its own reference (one wild type, one condition)."""
    differing = sum(
        1
        for record in records
        if record["reference"]["phenotype_reference"]
        != record["experiment"]["phenotype"]
        or record["reference"]["environment_reference"]
        != record["experiment"]["environment"]
    )
    return _gate(
        Level.L3,
        "record_is_its_own_reference",
        differing == 0,
        f"{differing} of {len(records)} records differ from their reference",
    )


def verify_build(
    dataset_root: str, *, data_root: str | None = None
) -> VerificationReport:
    """L0-L4 report for a built ``protein_turnover_christiano2014`` store.

    ``verify_protein_dataset`` reads ``phenotype['protein_abundance']`` and cannot see a
    rate, so the gate is composed here from the shared primitives, as Gupta 2024 does.
    L2 re-reads the pinned Table S1 from the store's ``raw/`` and compares every stored
    cell. L4 reads the stored keys against the S288C systematic names: a finding about
    our genome reference, never a gate.
    """
    from torchcell.verification.levels import (
        l0_structural,
        l1_count,
        l2_value_fidelity,
        l3_convention,
        validate_by_type_tag,
    )
    from torchcell.verification.protein import _l4_containment, _measured_keys
    from torchcell.verification.runners import _sgd_gene_set, load_records

    root = data_root or _data_root()
    records = load_records(dataset_root)
    raw_dir = osp.join(dataset_root, "raw")
    verify_raw_files(raw_dir, {TABLE_S1_FILENAME: TABLE_S1_SHA256})
    rows = read_release(osp.join(raw_dir, TABLE_S1_FILENAME))

    report = VerificationReport(
        dataset_name=VERIFICATION_NAME,
        provenance=Provenance(
            source_uri=TABLE_S1_URL,
            citation_key=CITATION_KEY,
            sha256=TABLE_S1_SHA256,
            method=(
                "pulse SILAC (heavy-lysine chase), dilution-corrected first-order "
                "degradation rate per minute; one wild-type BY4742 record holding "
                "every Table S1 row, which is its own reference"
            ),
            page="Cell Rep 9:1959; Table S1 (mmc2.xlsx)",
        ),
    )
    report.add(
        l0_structural((rec["experiment"] for rec in records), validate_by_type_tag)
    )
    report.add(l1_count(len(records), EXPECTED_RECORDS))
    report.add(check_keys(records, rows))
    report.add(check_unperturbed(records))
    report.add(
        l2_value_fidelity(
            [
                float(value)
                for rec in records
                for field in ("degradation_rate", "half_life")
                for value in rec["experiment"]["phenotype"][field].values()
            ],
            allow_nan=False,
            minimum=0.0,
        )
    )
    report.add(check_values_match_release(records, rows))
    report.add(check_half_life_identity(records))
    report.add(check_censoring(records))
    report.add(check_own_reference(records))
    types = {rec["experiment"]["phenotype"]["measurement_type"] for rec in records}
    report.add(
        l3_convention(
            "measurement_type_is_the_stated_assay",
            types == {MEASUREMENT_TYPE},
            detail=f"measurement_type values: {sorted(types)}",
        )
    )
    report.add(
        _l4_containment(
            _measured_keys(records, "degradation_rate"),
            _sgd_gene_set(root),
            MIN_SGD_CONTAINMENT,
            "gene_containment_sgd",
        )
    )
    return report


def main() -> None:
    """Build/load the dataset for interactive debugging."""
    from dotenv import load_dotenv

    load_dotenv()
    data_root = os.environ["DATA_ROOT"]
    dataset = ProteinTurnoverChristiano2014Dataset(
        root=osp.join(data_root, DATASET_ROOT_REL)
    )
    print(f"len = {len(dataset)}")
    print(dataset[0]["experiment"]["phenotype"]["measurement_type"])


if __name__ == "__main__":
    main()
