# torchcell/datasets/scerevisiae/newman2006
# [[torchcell.datasets.scerevisiae.newman2006]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/datasets/scerevisiae/newman2006
# Test file: tests/torchcell/datasets/scerevisiae/test_newman2006.py
"""Newman 2006: flow cytometry of the yeast GFP-fusion library in YEPD and SD.

Newman JRS, Ghaemmaghami S, Ihmels J, Breslow DK, Noble M, DeRisi JL, Weissman JS.
"Single-cell proteomic analysis of S. cerevisiae reveals the architecture of biological
noise." Nature 441:840-846 (2006). doi:10.1038/nature04785.

SOURCE. Supplementary Table S1 (``si/si3.xls`` in the raw mirror, Springer ESM file
``41586_2006_BFnature04785_MOESM3_ESM.xls``), one row per strain of the GFP library
(4,159 rows, 4,159 distinct ORFs). Each row states, for rich (YEPD) and minimal
(SD+Leu+Met+Ura) medium: the autofluorescence-corrected GFP fluorescence averaged over
two measurements with its propagated standard error, the coefficient of variation (CV,
percent) of single-cell fluorescence in a forward/side-scatter gate averaged over two
measurements, and ``DM``, the distance of that CV from a running median of CVs.

TWO DATASETS, one record per (strain, medium) that carries the number:

* ``ProteinAbundanceNewman2006Dataset`` (``ProteinAbundancePhenotype``): 2,528 YEPD and
  2,450 SD abundances, 4,978 records.
* ``ProteinNoiseNewman2006Dataset`` (``ProteinNoisePhenotype``): 2,213 YEPD and 2,058 SD
  CVs with their DM, 4,271 records. They are a separate dataset and not a field of the
  abundance record because the release carries one without the other: 23 (strain,
  medium) cells have a CV and no abundance, 730 an abundance and no CV (the two pass
  different quality rules on differently gated cells). Row YOR045W prints a YEPD CV
  and DM of exactly 0 beside the label ``Abundance Low``, which the SI's own rejection
  rule (corrected fluorescence below the detection threshold) would have left empty;
  it is stored as released, a CV of 0.0, and the contradiction is noted here.

GENOTYPE. Every strain is BY4741 carrying ONE open reading frame fused in frame at its
3' end to GFP at its own chromosomal locus, selected with the S. pombe HIS5 marker: a
``MarkedAllelePerturbation`` (tag GFP, terminus C). ``allele_effect`` is ``not_stated``:
the paper says most fusions stay functional but makes no claim per strain. The ORF and
the gene name are stored as the release prints them. A row with an empty ``Name`` cell
(731 rows) stores the ORF as the gene name; row YKL134C carries the number ``37164`` in
its ``Name`` cell (a spreadsheet date conversion in the release) and is stored as the
string ``"37164"``. No identifier is checked against an annotation.

ENVIRONMENT. YEPD is the library ``YPD_LIQUID`` (same three ingredients and amounts)
with this paper's recipe line appended. SD+Leu+Met+Ura is a loader-local medium: the
library ``SD`` plus leucine, methionine and uracil at the printed amounts. The paper
prints "6.7 g YNB without amino acids", which the library ``SD`` states as 1.7 g/L YNB
plus 5 g/L ammonium sulfate; that split is the standard composition of the commercial
powder, not a sentence of this paper, and is noted on the medium. 30 C; 6 h (YEPD) and
6.75 h (SD) to mid-log, the "typical" durations the SI gives.

REFERENCE. The corrected fluorescence is total fluorescence minus the autofluorescence
estimated from all strains in a medium, so the untagged parent's corrected fluorescence
is 0 by construction, and that is the abundance reference. Its ``n_replicates`` of 1
is not a measurement count: the schema requires one positive count per stated key and
forbids a per-key gap beside a stated value, and a value defined by construction is
one value, so 1 is the minimum the schema accepts. No CV of an untagged
population was measured or could be defined on a zero-mean signal, so the noise
reference carries a typed per-key gap on ``protein_noise_cv`` instead of a number.

RELEASED AND NOT STORED (each is counted in the build ledger or by
``experiments/database/scripts/newman2006_release_inventory.py``):

* Table S1 ratio columns (``Ratio``, ``Log2`` and their errors, 2,215 rows) and the four
  ``Up 99% confidence`` / ``Up 2-fold`` flag columns: exact functions of the stored
  abundances and errors (SI equations 6 and 7). ``derived_column_check`` recomputes them
  and the ledger records the largest deviation (below 1e-12).
* Table S1 ``Reason Absent?`` labels (1,631 YEPD and 1,709 SD cells): the release's
  statement of why a cell has no abundance. No number is attached, so no record exists;
  the ledger counts each label.
* Table S2 (``si/si4.xls``, 2,204 rows): a GFP log2 ratio and an mRNA (microarray) log2
  ratio of SD over YEPD per ORF. NOT LOADED HERE and flagged for the owner. The protein
  column restates the Table S1 contrast (2,145 rows agree with Table S1's ``Log2``
  within 1.3e-3; 59 rows carry a ratio where Table S1 prints no ``Log2``: 54 with one
  medium's abundance, 5 with neither, so these 59 are not derivable from the stores), and the
  mRNA column is a different assay on untagged strains whose array design the SI does
  not state. Both are representable (``ProteinFoldChangePhenotype``,
  ``MicroarrayExpressionRatioPhenotype``) and wait for a follow-up loader.
"""

import hashlib
import json
import logging
import math
import os
import os.path as osp
from collections import Counter
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, Literal

import pandas as pd
from pydantic import BaseModel, ConfigDict

from torchcell.data import (
    ExperimentDataset,
    Organism,
    link_verified,
    post_process,
    verify_raw_files,
)
from torchcell.datamodels.compound_identity import resolved_compound
from torchcell.datamodels.media import SD, YPD_LIQUID, restated
from torchcell.datamodels.schema import (
    SGD_S288C_NAMESPACE,
    CoefficientOfVariationScale,
    Concentration,
    ConcentrationUnit,
    Environment,
    Experiment,
    ExperimentReference,
    Genotype,
    MarkedAllelePerturbation,
    Media,
    MediaComponent,
    MediaComponentRole,
    ProteinAbundanceExperiment,
    ProteinAbundanceExperimentReference,
    ProteinAbundancePhenotype,
    ProteinNoiseExperiment,
    ProteinNoiseExperimentReference,
    ProteinNoisePhenotype,
    Publication,
    ReferenceGenome,
    Temperature,
)
from torchcell.datasets.dataset_registry import register_dataset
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

DOI = "10.1038/nature04785"
PMID = "16699522"
CITATION_KEY = "newmanSinglecellProteomicAnalysis2006"

# The mirrored MinerU OCR markdown every quote below is anchored to.
PAPER_MD = "paper.md"
PAPER_MD_SHA256 = "b87c6d9b472a39f90e5564623ee3a4f6235e18a2afa3bf4b85f63cb799d2039b"
SI_NOTES_MD = "si/si2.md"
SI_NOTES_MD_SHA256 = "c9614b6c441ada111e86e9b488a7aff8531751879badacd11de99e7f98bde624"

# Supplementary Table S1, the one raw file both datasets consume.
S1_FILENAME = "si3.xls"
S1_RELPATH = f"si/{S1_FILENAME}"
S1_SHA256 = "8bbda9e9b7779273d6ad49c5e849f66fd3bfd6afce15aa530accd1e5713e14ab"
S1_SOURCE_URL = (
    "https://static-content.springer.com/esm/art%3A10.1038%2Fnature04785/"
    "MediaObjects/41586_2006_BFnature04785_MOESM3_ESM.xls"
)

ABUNDANCE_MEASUREMENT_TYPE = (
    "gfp_fusion_flow_cytometry_autofluorescence_corrected_median_fluorescence_au"
)
NOISE_MEASUREMENT_TYPE = "gfp_fusion_flow_cytometry_fsc_ssc_gated_cv"
N_MEASUREMENTS = 2

Medium = Literal["YEPD", "SD"]
MEDIA: tuple[Medium, ...] = ("YEPD", "SD")

# --------------------------------------------------------------------------- #
# Table S1 layout: 27 columns, a title row, a blank row and two header rows.
# --------------------------------------------------------------------------- #
N_COLUMNS = 27
N_HEADER_ROWS = 4
TITLE = "Abundance and Variation Measurements for Strains Grown in YEPD and SD"
GROUP_HEADER: dict[int, str] = {
    3: "Corrected Abundance Measurements",
    8: "SD/YEPD Ratios",
    11: "Log2 (SD/YEPD) Ratios",
    14: "Changes in YEPD",
    16: "Changes in SD",
    19: "Reason Absent?",
}
COLUMN_HEADER: dict[int, str] = {
    0: "ORF",
    1: "Name",
    3: "Ave. YEPD",
    4: "Error",
    5: "Ave. SD",
    6: "Error",
    8: "Ratio",
    9: "Error",
    11: "Log2",
    12: "Error",
    14: "Up 99% confidence",
    15: "Up 2-fold",
    16: "Up 99% confidence",
    17: "Up 2-fold",
    19: "YEPD",
    20: "SD",
    23: "Ave. CV YEPD",
    24: "DM YEPD",
    25: "Ave. CV SD",
    26: "DM SD",
}
#: (abundance, error, CV, DM, reason-absent) column of each medium.
MEDIUM_COLUMNS: dict[Medium, tuple[int, int, int, int, int]] = {
    "YEPD": (3, 4, 23, 24, 19),
    "SD": (5, 6, 25, 26, 20),
}


def _sv(
    value: Any, quote: str, *, si: bool = True, note: str | None = None
) -> SourcedValue:
    """A ``SourcedValue`` anchored to the mirrored OCR text by sha256."""
    return SourcedValue(
        value=value,
        provenance=Provenance(
            source_uri=SI_NOTES_MD if si else PAPER_MD,
            citation_key=CITATION_KEY,
            sha256=SI_NOTES_MD_SHA256 if si else PAPER_MD_SHA256,
            method="MinerU OCR of the publisher PDF (mirrored artifact)",
        ),
        quote=quote,
        note=note,
    )


SOURCED_VALUES: dict[str, SourcedValue] = {
    "collection": _sv(
        "GFP library prepared by Huh et al.",
        "Each of the 4,159 strains from the GFP library prepared by Huh et al.",
    ),
    "fusion": _sv(
        "C-terminal GFP fusion at the chromosomal locus",
        "a collection of S. cerevisiae strains in which each protein is expressed as "
        "a carboxy-terminal GFP fusion from its endogenous promoter and natural "
        "chromosomal position",
        si=False,
    ),
    "background_strain": _sv(
        "BY4741", "The GFP library was constructed using the S288C derivative BY4741"
    ),
    "selection_marker": _sv(
        "HIS5 gene of Schizosaccharomyces pombe",
        "Both fluorescent proteins were selected using the HIS5 gene of "
        "Schizosaccharomyces pombe.",
    ),
    "allele_effect": _sv(
        "not_stated",
        "Although, for a subset of proteins, the presence of a GFP tag will alter "
        "abundances, the large majority of fusion proteins",
        si=False,
        note="a statement about the collection (more than 80 percent functional, "
        "judged on essential proteins); no strain is named, so each record's "
        "allele_effect is not_stated",
    ),
    "yepd_recipe": _sv(
        "20 g bactopeptone, 10 g yeast extract, 20 g dextrose per L",
        "<u>YEPD (per L)</u> 20 g bactopeptone 10 g yeast extract 20 g dextrose",
    ),
    "sd_recipe": _sv(
        "6.7 g YNB without amino acids, 20 g dextrose, 0.1 g leucine, 0.02 g "
        "methionine, 0.02 g uracil per L",
        "<u>SD+Leu+Met+Ura (per L)</u> 6.7 g YNB without amino acids 20 g dextrose "
        "0.1 g leucine 0.02 g methionine 0.02 g uracil",
        note="6.7 g/L 'YNB without amino acids' is stored as the library SD's 1.7 g/L "
        "yeast nitrogen base plus 5 g/L ammonium sulfate, the standard composition "
        "of that powder; the paper does not print the split",
    ),
    "temperature_c": _sv(
        30.0,
        "with shaking at 400 RPM, at $30^{\\circ}\\mathrm{C}$ and with periodic "
        "aeration.",
    ),
    "duration_hours": _sv(
        {"YEPD": 6.0, "SD": 6.75},
        "Typically, mid-log was reached after 6 hours of growth in YEPD and 6.75 "
        "hours in SD+Leu+Met+Ura.",
        note="the SI's typical duration, not a per-plate record",
    ),
    "abundance_statistic": _sv(
        "autofluorescence-corrected fluorescence, arbitrary units",
        "Corrected fluorescence (i.e., signal attributable to GFP) was calculated by "
        "subtracting the estimated autofluorescence from the total fluorescence for "
        "a given growth condition.",
    ),
    "abundance_n_measurements": _sv(
        N_MEASUREMENTS,
        "are the standard errors for each independent measurement, and",
        note="SI equation 3 averages two corrected signals, GFP1 and GFP2, and "
        "propagates their two standard errors; the quote is the sentence that "
        "defines them as independent measurements",
    ),
    "abundance_error_type": _sv(
        "standard_error",
        "The slope was then used to calculate the expected error for each "
        "measurement (in fluorescence units). Standard errors were calculated "
        "separately for each growth medium.",
        note="a modeled standard error: the spread of duplicate measurements fitted "
        "against intensity, combined with the autofluorescence standard error and "
        "propagated through the average (SI equations 1 to 3)",
    ),
    "abundance_reference_zero": _sv(
        0.0,
        "(note the average corrected fluorescence is now 0)",
        note="the autofluorescence estimate is subtracted, so a strain with no GFP "
        "signal has corrected fluorescence 0 by construction",
    ),
    "cv_statistic": _sv(
        "percent coefficient of variation of gated single-cell GFP fluorescence",
        "The smallest and largest 5% of the GFP values situated within a radius of "
        "4,096 centered about the FSC and SSC medians were discarded and the "
        "remaining GFP data within the radius were used to calculate the (percent) "
        "coefficient of variation:",
    ),
    "cv_n_measurements": _sv(
        N_MEASUREMENTS,
        "2213 pairs of CV measurements made in YEPD and 2058 pairs of CV "
        "measurements for cells grown in SD pass the above criteria.",
        note="the 2,213 and 2,058 are also the counts of CV cells in Table S1",
    ),
    "cv_distance_to_median": _sv(
        "DM",
        "we calculated the distance of each CV to a running median of CV values "
        "(hereafter referred to as DM; Supplementary Table S1)",
        si=False,
    ),
    "table_s1_title": _sv(TITLE, TITLE),
}

_CV_SE_GAP = ProvenanceGap(
    field="protein_noise_cv_se",
    reason=ProvenanceGapReason.not_reported_by_primary,
    note="Table S1 prints the average of two CV measurements and no spread; the SI "
    "states only that accepted pairs agree within 20 percent of their average",
)


def _reference_cv_gap(orf: str) -> ProvenanceGap:
    """The typed absence of a reference CV for one protein."""
    return ProvenanceGap(
        field="protein_noise_cv",
        reason=ProvenanceGapReason.not_reported_by_primary,
        keys=[orf],
        note="no CV of an untagged population was measured; the corrected signal of "
        "a strain without GFP is 0 by construction, so its CV is not defined",
    )


# --------------------------------------------------------------------------- #
# Media
# --------------------------------------------------------------------------- #
_GL = ConcentrationUnit.g_per_l


def _supplement(name: str, role: MediaComponentRole, grams: float) -> MediaComponent:
    """One of the three nutrients the SD recipe adds, at its printed g/L."""
    return MediaComponent(
        compound=resolved_compound(name),
        role=role,
        concentration=Concentration(value=grams, unit=_GL),
        provenance=[SOURCED_VALUES["sd_recipe"]],
    )


NEWMAN_YEPD: Media = restated(YPD_LIQUID, SOURCED_VALUES["yepd_recipe"])
"""Library liquid YPD (1% yeast extract, 2% peptone, 2% glucose) with Newman's line."""

NEWMAN_SD_LEU_MET_URA: Media = SD.model_copy(
    update={
        "name": "SD+Leu+Met+Ura (Newman 2006)",
        "components": [
            *SD.components,
            _supplement("L-leucine", MediaComponentRole.amino_acid, 0.1),
            _supplement("L-methionine", MediaComponentRole.amino_acid, 0.02),
            _supplement("uracil", MediaComponentRole.nucleobase, 0.02),
        ],
        "provenance": [*SD.provenance, SOURCED_VALUES["sd_recipe"]],
    }
)
"""Library ``SD`` plus the three supplements. Loader-local on purpose: ``media.py`` is a
value surface of the served graph, and editing it blocks incremental admission."""

_MEDIA_OBJECTS: dict[Medium, Media] = {"YEPD": NEWMAN_YEPD, "SD": NEWMAN_SD_LEU_MET_URA}
_DURATION_HOURS: dict[Medium, float] = {"YEPD": 6.0, "SD": 6.75}


def environment(medium: Medium) -> Environment:
    """The culture a strain was read from: the medium, 30 C, typical hours to mid-log."""
    return Environment(
        media=_MEDIA_OBJECTS[medium],
        temperature=Temperature(value=30.0),
        duration_hours=_DURATION_HOURS[medium],
    )


def raw_mirror_dir(data_root: str | None = None) -> Path:
    """``$DATA_ROOT/torchcell-raw/<citation_key>/``, the canonical raw copy."""
    root = data_root if data_root is not None else os.environ["DATA_ROOT"]
    return Path(root) / "torchcell-raw" / CITATION_KEY


# --------------------------------------------------------------------------- #
# Typed rows and the build ledger
# --------------------------------------------------------------------------- #
class MediumCells(BaseModel):
    """One medium's cells of a Table S1 row, each ``None`` when the cell is empty."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    abundance: float | None
    abundance_error: float | None
    cv: float | None
    dm: float | None
    reason_absent: str | None


class TableRow(BaseModel):
    """One strain's row of Table S1, as released."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    row_index: int
    orf: str
    name_cell: str | None
    cells: dict[Medium, MediumCells]
    ratio: float | None
    ratio_error: float | None
    log2_ratio: float | None
    log2_ratio_error: float | None

    @property
    def gene_name(self) -> str:
        """The released gene name, or the ORF when the ``Name`` cell is empty."""
        return self.name_cell if self.name_cell is not None else self.orf


class DerivedColumnCheck(BaseModel):
    """Largest deviation of each derived Table S1 column from its recomputation."""

    model_config = ConfigDict(extra="forbid")

    n_rows_with_ratio: int
    n_rows_with_both_abundances: int
    max_abs_ratio_deviation: float
    max_abs_ratio_error_deviation: float
    max_abs_log2_deviation: float
    max_abs_log2_error_deviation: float


class BuildLedger(BaseModel):
    """What Table S1 carries and what each dataset stores of it."""

    model_config = ConfigDict(extra="forbid")

    n_source_rows: int
    n_distinct_orfs: int
    n_empty_name_cells: int
    n_abundance: dict[Medium, int]
    n_cv: dict[Medium, int]
    n_cv_without_abundance: dict[Medium, int]
    n_abundance_without_cv: dict[Medium, int]
    reason_absent: dict[Medium, dict[str, int]]
    n_rows_with_no_number: int
    derived_columns: DerivedColumnCheck
    not_loaded: str


TABLE_S2_NOT_LOADED = (
    "Supplementary Table S2 (si/si4.xls): 2,204 GFP log2 ratios and 2,204 mRNA log2 "
    "ratios (SD over YEPD) are released and not loaded by this module; see the "
    "module docstring"
)


# --------------------------------------------------------------------------- #
# Parsing
# --------------------------------------------------------------------------- #
def _cell(value: Any) -> Any:
    """A spreadsheet cell, with pandas' NaN for an empty cell turned into ``None``."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return None
    return value


def _number(value: Any, row_index: int, column: int) -> float | None:
    """A numeric cell as a float; an empty cell is ``None``; text is refused."""
    cell = _cell(value)
    if cell is None:
        return None
    if isinstance(cell, bool) or not isinstance(cell, int | float):
        raise ValueError(
            f"Table S1 row {row_index} column {column}: expected a number, got {cell!r}"
        )
    return float(cell)


def _text(value: Any) -> str | None:
    """A text cell as released; a number in a text column keeps its digits."""
    cell = _cell(value)
    if cell is None:
        return None
    return cell if isinstance(cell, str) else str(cell)


def _check_header(frame: pd.DataFrame) -> None:
    """Refuse a sheet whose shape, title or header rows differ from the pinned file."""
    if frame.shape[1] != N_COLUMNS:
        raise ValueError(f"Table S1 has {frame.shape[1]} columns, expected {N_COLUMNS}")
    if _cell(frame.iat[0, 0]) != TITLE:
        raise ValueError(f"Table S1 title is {frame.iat[0, 0]!r}, expected {TITLE!r}")
    for row, expected in ((2, GROUP_HEADER), (3, COLUMN_HEADER)):
        found = {
            column: cell
            for column in range(N_COLUMNS)
            if (cell := _cell(frame.iat[row, column])) is not None
        }
        if found != expected:
            raise ValueError(
                f"Table S1 header row {row} is {found}, expected {expected}"
            )


def parse_table_s1(frame: pd.DataFrame) -> list[TableRow]:
    """Every strain row of the Table S1 sheet (read with ``header=None``), in order."""
    _check_header(frame)
    rows: list[TableRow] = []
    for row_index in range(N_HEADER_ROWS, frame.shape[0]):
        values = frame.iloc[row_index].tolist()
        orf = _text(values[0])
        if orf is None:
            raise ValueError(f"Table S1 row {row_index} has no ORF")
        cells: dict[Medium, MediumCells] = {}
        for medium, (a, e, cv, dm, reason) in MEDIUM_COLUMNS.items():
            cells[medium] = MediumCells(
                abundance=_number(values[a], row_index, a),
                abundance_error=_number(values[e], row_index, e),
                cv=_number(values[cv], row_index, cv),
                dm=_number(values[dm], row_index, dm),
                reason_absent=_text(values[reason]),
            )
        rows.append(
            TableRow(
                row_index=row_index,
                orf=orf,
                name_cell=_text(values[1]),
                cells=cells,
                ratio=_number(values[8], row_index, 8),
                ratio_error=_number(values[9], row_index, 9),
                log2_ratio=_number(values[11], row_index, 11),
                log2_ratio_error=_number(values[12], row_index, 12),
            )
        )
    return rows


def read_table_s1(path: str | Path) -> list[TableRow]:
    """Read and parse the pinned Table S1 workbook (first sheet)."""
    frame = pd.read_excel(path, sheet_name=0, header=None, engine="xlrd")
    return parse_table_s1(frame)


def derived_column_check(rows: Sequence[TableRow]) -> DerivedColumnCheck:
    """Recompute the ratio columns from the stored abundances (SI equations 6 and 7).

    This is the evidence for not storing them: every released ratio, log2 ratio and
    error is reproduced from the two abundances and their errors.
    """
    deviations = [0.0, 0.0, 0.0, 0.0]
    n_ratio = 0
    n_both = 0
    for row in rows:
        ypd, sd = row.cells["YEPD"], row.cells["SD"]
        both = ypd.abundance is not None and sd.abundance is not None
        n_both += both
        if row.ratio is None:
            continue
        n_ratio += 1
        if (
            ypd.abundance is None
            or sd.abundance is None
            or ypd.abundance_error is None
            or sd.abundance_error is None
            or row.ratio_error is None
            or row.log2_ratio is None
            or row.log2_ratio_error is None
        ):
            raise ValueError(
                f"Table S1 row {row.row_index} ({row.orf}) prints a ratio without "
                "both abundances, both errors and the log2 columns"
            )
        y, s = ypd.abundance, sd.abundance
        ey, es = ypd.abundance_error, sd.abundance_error
        recomputed = (
            (row.ratio, s / y),
            (row.ratio_error, math.sqrt(es**2 / y**2 + s**2 * ey**2 / y**4)),
            (row.log2_ratio, math.log2(s / y)),
            (
                row.log2_ratio_error,
                math.sqrt(
                    (es / (s * math.log(2))) ** 2 + (ey / (y * math.log(2))) ** 2
                ),
            ),
        )
        for i, (released, value) in enumerate(recomputed):
            deviations[i] = max(deviations[i], abs(released - value))
    return DerivedColumnCheck(
        n_rows_with_ratio=n_ratio,
        n_rows_with_both_abundances=n_both,
        max_abs_ratio_deviation=deviations[0],
        max_abs_ratio_error_deviation=deviations[1],
        max_abs_log2_deviation=deviations[2],
        max_abs_log2_error_deviation=deviations[3],
    )


def _reason_counts(rows: Sequence[TableRow], medium: Medium) -> dict[str, int]:
    """How many cells of one medium carry each ``Reason Absent?`` label."""
    counts: Counter[str] = Counter()
    for row in rows:
        reason = row.cells[medium].reason_absent
        if reason is not None:
            counts[reason] += 1
    return dict(sorted(counts.items()))


def build_ledger(rows: Sequence[TableRow]) -> BuildLedger:
    """Count what Table S1 carries, per medium, straight from the parsed rows."""

    def count(medium: Medium, keep: Callable[[MediumCells], bool]) -> int:
        return sum(keep(row.cells[medium]) for row in rows)

    return BuildLedger(
        n_source_rows=len(rows),
        n_distinct_orfs=len({row.orf for row in rows}),
        n_empty_name_cells=sum(row.name_cell is None for row in rows),
        n_abundance={m: count(m, lambda c: c.abundance is not None) for m in MEDIA},
        n_cv={m: count(m, lambda c: c.cv is not None) for m in MEDIA},
        n_cv_without_abundance={
            m: count(m, lambda c: c.cv is not None and c.abundance is None)
            for m in MEDIA
        },
        n_abundance_without_cv={
            m: count(m, lambda c: c.abundance is not None and c.cv is None)
            for m in MEDIA
        },
        reason_absent={m: _reason_counts(rows, m) for m in MEDIA},
        n_rows_with_no_number=sum(
            all(c.abundance is None and c.cv is None for c in row.cells.values())
            for row in rows
        ),
        derived_columns=derived_column_check(rows),
        not_loaded=TABLE_S2_NOT_LOADED,
    )


# --------------------------------------------------------------------------- #
# Record builders shared by both datasets
# --------------------------------------------------------------------------- #
def genotype(row: TableRow) -> Genotype:
    """BY4741 with this row's ORF fused at its C terminus to GFP, HIS5-selected."""
    return Genotype(
        perturbations=[
            MarkedAllelePerturbation(
                systematic_gene_name=row.orf,
                perturbed_gene_name=row.gene_name,
                gene_namespace=SGD_S288C_NAMESPACE,
                collection=SOURCED_VALUES["collection"].value,
                cassette=SOURCED_VALUES["selection_marker"].value,
                tag="GFP",
                terminus="C",
                allele_effect="not_stated",
            )
        ]
    )


def reference_genome() -> ReferenceGenome:
    """BY4741, written against the S288C R64 release."""
    return ReferenceGenome(
        species="Saccharomyces cerevisiae",
        strain="BY4741",
        assembly_set=SGD_S288C_R64,
        assembly_accession=SGD_S288C_R64_GENBANK_ACCESSION,
    )


def publication() -> Publication:
    """The Nature article."""
    return Publication(
        pubmed_id=PMID,
        pubmed_url=f"https://pubmed.ncbi.nlm.nih.gov/{PMID}/",
        doi=DOI,
        doi_url=f"https://doi.org/{DOI}",
    )


def abundance_record(
    row: TableRow, medium: Medium, dataset_name: str
) -> tuple[ProteinAbundanceExperiment, ProteinAbundanceExperimentReference]:
    """The abundance experiment and reference of one (strain, medium) cell."""
    cells = row.cells[medium]
    if cells.abundance is None or cells.abundance_error is None:
        raise ValueError(
            f"Table S1 row {row.row_index} ({row.orf}) has no {medium} abundance "
            "with its error"
        )
    env = environment(medium)
    experiment = ProteinAbundanceExperiment(
        dataset_name=dataset_name,
        genotype=genotype(row),
        environment=env,
        phenotype=ProteinAbundancePhenotype(
            protein_abundance={row.orf: cells.abundance},
            protein_abundance_se={row.orf: cells.abundance_error},
            n_replicates={row.orf: N_MEASUREMENTS},
            measurement_type=ABUNDANCE_MEASUREMENT_TYPE,
        ),
    )
    reference = ProteinAbundanceExperimentReference(
        dataset_name=dataset_name,
        genome_reference=reference_genome(),
        environment_reference=env.model_copy(),
        phenotype_reference=ProteinAbundancePhenotype(
            protein_abundance={row.orf: 0.0},
            protein_abundance_se=None,
            # 0 by construction, not measured: 1 is the schema's minimum count
            n_replicates={row.orf: 1},
            measurement_type=ABUNDANCE_MEASUREMENT_TYPE,
        ),
    )
    return experiment, reference


def noise_record(
    row: TableRow, medium: Medium, dataset_name: str
) -> tuple[ProteinNoiseExperiment, ProteinNoiseExperimentReference]:
    """The noise experiment and reference of one (strain, medium) cell."""
    cells = row.cells[medium]
    if cells.cv is None or cells.dm is None:
        raise ValueError(
            f"Table S1 row {row.row_index} ({row.orf}) has no {medium} CV with its DM"
        )
    env = environment(medium)
    experiment = ProteinNoiseExperiment(
        dataset_name=dataset_name,
        genotype=genotype(row),
        environment=env,
        phenotype=ProteinNoisePhenotype(
            protein_noise_cv={row.orf: cells.cv},
            cv_scale=CoefficientOfVariationScale.percent,
            protein_noise_cv_se=None,
            cv_distance_to_median={row.orf: cells.dm},
            n_replicates={row.orf: N_MEASUREMENTS},
            measurement_type=NOISE_MEASUREMENT_TYPE,
            provenance_gaps=[_CV_SE_GAP],
        ),
    )
    reference = ProteinNoiseExperimentReference(
        dataset_name=dataset_name,
        genome_reference=reference_genome(),
        environment_reference=env.model_copy(),
        phenotype_reference=ProteinNoisePhenotype(
            protein_noise_cv={},
            cv_scale=CoefficientOfVariationScale.percent,
            n_replicates={},
            measurement_type=NOISE_MEASUREMENT_TYPE,
            provenance_gaps=[_reference_cv_gap(row.orf)],
        ),
    )
    return experiment, reference


# --------------------------------------------------------------------------- #
# Datasets
# --------------------------------------------------------------------------- #
class _Newman2006Base(ExperimentDataset):
    """Shared retrieval and build of the two Table S1 datasets."""

    organism = Organism.scerevisiae

    def __init__(
        self,
        root: str,
        io_workers: int = 0,
        transform: Callable[..., Any] | None = None,
        pre_transform: Callable[..., Any] | None = None,
        genome: Any | None = None,
        **kwargs: Any,
    ) -> None:
        """Initialize the dataset. ``genome`` is accepted for the registry's uniform
        constructor and never read: no identifier is resolved at load time.
        """
        self.genome = genome
        super().__init__(root, io_workers, transform, pre_transform, **kwargs)

    @property
    def raw_file_names(self) -> list[str]:
        """Supplementary Table S1, required before processing."""
        return [S1_FILENAME]

    def download(self) -> None:
        """Link Table S1 from the sha256-verified raw mirror."""
        os.makedirs(self.raw_dir, exist_ok=True)
        dest = osp.join(self.raw_dir, S1_FILENAME)
        if osp.exists(dest):
            return
        source = raw_mirror_dir() / S1_RELPATH
        if not source.exists():
            raise FileNotFoundError(
                f"raw mirror file {source} is absent; fetch it with "
                "experiments/database/scripts/newman2006_deposit_raw.py "
                f"(source: {S1_SOURCE_URL})"
            )
        link_verified(source, dest, S1_SHA256)
        log.info("Linked %s from the raw mirror (sha256 verified)", S1_FILENAME)

    def _has_record(self, cells: MediumCells) -> bool:
        """Whether a (strain, medium) cell carries this dataset's number."""
        raise NotImplementedError

    def create_experiment(  # type: ignore[override]
        self, row: TableRow, medium: Medium
    ) -> tuple[Experiment, ExperimentReference, Publication]:
        """Build one (strain, medium) record of this dataset."""
        raise NotImplementedError

    def _build_store(self) -> None:
        """Verify the pin, parse Table S1, write the LMDB and the side files."""
        verify_raw_files(self.raw_dir, {S1_FILENAME: S1_SHA256})
        rows = read_table_s1(osp.join(self.raw_dir, S1_FILENAME))
        ledger = build_ledger(rows)
        os.makedirs(self.preprocess_dir, exist_ok=True)
        os.makedirs(self.processed_dir, exist_ok=True)

        env, interned_env = self._open_write_lmdb(osp.join(self.processed_dir, "lmdb"))
        index = 0
        # LIFO exit: the interned txn commits before the records txn (crash safety).
        with env.begin(write=True) as txn, interned_env.begin(write=True) as itxn:
            for row in rows:
                for medium in MEDIA:
                    if not self._has_record(row.cells[medium]):
                        continue
                    experiment, reference, pub = self.create_experiment(row, medium)
                    txn.put(
                        f"{index}".encode(),
                        self._intern_record(experiment, reference, pub, itxn),
                    )
                    index += 1
        env.close()
        interned_env.close()
        log.info(
            "%s: %d Table S1 rows -> %d records", self.name, ledger.n_source_rows, index
        )

        with open(osp.join(self.preprocess_dir, "build_ledger.json"), "w") as handle:
            handle.write(ledger.model_dump_json(indent=2))
        payload = {
            key: value.model_dump(mode="json")
            for key, value in sorted(SOURCED_VALUES.items())
        }
        with open(osp.join(self.preprocess_dir, "sourced_values.json"), "w") as handle:
            json.dump(payload, handle, indent=2, ensure_ascii=False)

    def preprocess_raw(self, df: Any, preprocess: dict[str, Any] | None = None) -> Any:
        """Preprocessing is handled inside process() for this dataset."""
        return df


@register_dataset
class ProteinAbundanceNewman2006Dataset(_Newman2006Base):
    """Newman 2006 corrected GFP fluorescence of the GFP library in YEPD and SD."""

    organism = Organism.scerevisiae

    def __init__(
        self,
        root: str = "data/torchcell/protein_abundance_newman2006",
        io_workers: int = 0,
        transform: Callable[..., Any] | None = None,
        pre_transform: Callable[..., Any] | None = None,
        genome: Any | None = None,
        **kwargs: Any,
    ) -> None:
        """Initialize the abundance dataset at its default root."""
        super().__init__(root, io_workers, transform, pre_transform, genome, **kwargs)

    @property
    def experiment_class(self) -> type[Experiment]:
        """Experiment schema class produced by this dataset."""
        return ProteinAbundanceExperiment

    @property
    def reference_class(self) -> type[ExperimentReference]:
        """Experiment-reference schema class produced by this dataset."""
        return ProteinAbundanceExperimentReference

    def _has_record(self, cells: MediumCells) -> bool:
        """A cell with a corrected abundance is a record."""
        return cells.abundance is not None

    def create_experiment(  # type: ignore[override]
        self, row: TableRow, medium: Medium
    ) -> tuple[Experiment, ExperimentReference, Publication]:
        """Build the abundance record of one (strain, medium) cell."""
        experiment, reference = abundance_record(row, medium, self.name)
        return experiment, reference, publication()

    @post_process
    def process(self) -> None:
        """Build the store; Table S1 is verified against its pin before any row is read."""
        self._build_store()


@register_dataset
class ProteinNoiseNewman2006Dataset(_Newman2006Base):
    """Newman 2006 cell-to-cell CV and DM of the GFP library in YEPD and SD."""

    organism = Organism.scerevisiae

    def __init__(
        self,
        root: str = "data/torchcell/protein_noise_newman2006",
        io_workers: int = 0,
        transform: Callable[..., Any] | None = None,
        pre_transform: Callable[..., Any] | None = None,
        genome: Any | None = None,
        **kwargs: Any,
    ) -> None:
        """Initialize the noise dataset at its default root."""
        super().__init__(root, io_workers, transform, pre_transform, genome, **kwargs)

    @property
    def experiment_class(self) -> type[Experiment]:
        """Experiment schema class produced by this dataset."""
        return ProteinNoiseExperiment

    @property
    def reference_class(self) -> type[ExperimentReference]:
        """Experiment-reference schema class produced by this dataset."""
        return ProteinNoiseExperimentReference

    def _has_record(self, cells: MediumCells) -> bool:
        """A cell with a coefficient of variation is a record."""
        return cells.cv is not None

    def create_experiment(  # type: ignore[override]
        self, row: TableRow, medium: Medium
    ) -> tuple[Experiment, ExperimentReference, Publication]:
        """Build the noise record of one (strain, medium) cell."""
        experiment, reference = noise_record(row, medium, self.name)
        return experiment, reference, publication()

    @post_process
    def process(self) -> None:
        """Build the store; Table S1 is verified against its pin before any row is read."""
        self._build_store()


# --------------------------------------------------------------------------- #
# Verification (L0-L4) of a built store
# --------------------------------------------------------------------------- #
class StoreSpec(BaseModel):
    """What one of this module's two stores holds, for its gate."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    experiment_type: str
    expected_records: int
    label_key: str
    method: str


#: Keyed by the store root's basename, which is how ``verify_build`` picks the gate.
STORES: dict[str, StoreSpec] = {
    "protein_abundance_newman2006": StoreSpec(
        experiment_type="protein_abundance",
        expected_records=4978,
        label_key="protein_abundance",
        method=(
            "flow cytometry of the GFP-fusion library, autofluorescence-corrected "
            "median fluorescence; one record per (strain, medium) cell of Table S1 "
            "that carries an abundance (2,528 YEPD + 2,450 SD), with the released "
            "error; the reference is the untagged signal, 0 by construction"
        ),
    ),
    "protein_noise_newman2006": StoreSpec(
        experiment_type="protein_noise",
        expected_records=4271,
        label_key="protein_noise_cv",
        method=(
            "flow cytometry of the GFP-fusion library, coefficient of variation of "
            "forward- and side-scatter gated cells in percent; one record per "
            "(strain, medium) cell of Table S1 that carries a CV (2,213 YEPD + "
            "2,058 SD), with the released distance to the running median (DM)"
        ),
    ),
}

#: The stored ``base_medium`` of each Table S1 medium.
_BASE_MEDIUM: dict[str, Medium] = {
    str(_MEDIA_OBJECTS[medium].base_medium): medium for medium in MEDIA
}


def _result(
    level: Level, name: str, passed: bool, message: str, **details: Any
) -> LevelResult:
    return LevelResult(
        level=level, name=name, passed=passed, message=message, details=details
    )


def store_spec(dataset_root: str) -> tuple[str, StoreSpec]:
    """The store a root names, by its basename; a root of neither store is refused."""
    name = osp.basename(osp.normpath(dataset_root))
    if name not in STORES:
        raise ValueError(
            f"{dataset_root} is not a Newman 2006 store; expected a root named one "
            f"of {sorted(STORES)}"
        )
    return name, STORES[name]


def record_key(record: dict[str, Any]) -> tuple[str, str]:
    """(released ORF, stored base medium) of one stored record."""
    experiment = record["experiment"]
    [perturbation] = experiment["genotype"]["perturbations"]
    return (
        str(perturbation["systematic_gene_name"]),
        str(experiment["environment"]["media"]["base_medium"]),
    )


def released_values(
    rows: Sequence[TableRow], label_key: str
) -> dict[tuple[str, str], tuple[float, float]]:
    """(ORF, base medium) -> the two released numbers a record of the store carries.

    Abundance with its error for the abundance store, CV with its DM for the noise
    store; one entry per Table S1 cell that carries the first number.
    """
    base = {medium: name for name, medium in _BASE_MEDIUM.items()}
    out: dict[tuple[str, str], tuple[float, float]] = {}
    for row in rows:
        for medium in MEDIA:
            cells = row.cells[medium]
            first, second = (
                (cells.abundance, cells.abundance_error)
                if label_key == "protein_abundance"
                else (cells.cv, cells.dm)
            )
            if first is None:
                continue
            if second is None:
                raise ValueError(
                    f"Table S1 row {row.row_index} ({row.orf}) {medium}: a released "
                    f"{label_key} without its companion number"
                )
            out[(row.orf, base[medium])] = (first, second)
    return out


def check_keys(
    records: Sequence[dict[str, Any]],
    released: dict[tuple[str, str], tuple[float, float]],
) -> LevelResult:
    """L1: the stored (ORF, medium) keys are exactly the released cells, once each."""
    counts = Counter(record_key(record) for record in records)
    duplicated = sorted(key for key, n in counts.items() if n > 1)
    missing = sorted(set(released) - set(counts))
    unreleased = sorted(set(counts) - set(released))
    return _result(
        Level.L1,
        "one_record_per_released_cell",
        not (duplicated or missing or unreleased),
        f"{len(counts)} distinct (ORF, medium) keys for {len(released)} released "
        f"cells; {len(duplicated)} duplicated, {len(missing)} released and not "
        f"stored, {len(unreleased)} stored and not released",
        duplicated=duplicated[:20],
        missing=missing[:20],
        unreleased=unreleased[:20],
    )


def check_values(
    records: Sequence[dict[str, Any]],
    released: dict[tuple[str, str], tuple[float, float]],
    label_key: str,
) -> LevelResult:
    """L2: every stored number equals its Table S1 cell exactly, under its own ORF."""
    companion = (
        "protein_abundance_se"
        if label_key == "protein_abundance"
        else "cv_distance_to_median"
    )
    wrong: list[list[str]] = []
    for record in records:
        key = record_key(record)
        phenotype = record["experiment"]["phenotype"]
        expected = released.get(key)
        stated = (
            None if expected is None else ({key[0]: expected[0]}, {key[0]: expected[1]})
        )
        if (phenotype[label_key], phenotype[companion]) != stated:
            wrong.append(list(key))
    return _result(
        Level.L2,
        "values_match_table_s1",
        not wrong,
        f"{len(records) - len(wrong)}/{len(records)} records carry their Table S1 "
        f"{label_key} and {companion} exactly",
        wrong=wrong[:20],
    )


def check_conventions(
    records: Sequence[dict[str, Any]], spec: StoreSpec
) -> list[LevelResult]:
    """L3: one experiment type and measurement type, two measurements, the reference."""
    types = sorted({r["experiment"]["experiment_type"] for r in records})
    measurement_types = sorted(
        {r["experiment"]["phenotype"]["measurement_type"] for r in records}
    )
    counts = sorted(
        {
            n
            for r in records
            for n in r["experiment"]["phenotype"]["n_replicates"].values()
        }
    )
    results = [
        _result(
            Level.L3,
            "experiment_type_consistent",
            types == [spec.experiment_type],
            f"experiment types {types}; expected [{spec.experiment_type!r}]",
        ),
        _result(
            Level.L3,
            "measurement_type_consistent",
            len(measurement_types) == 1,
            f"measurement types {measurement_types}",
        ),
        _result(
            Level.L3,
            "n_replicates_is_the_sourced_two",
            counts == [N_MEASUREMENTS],
            f"n_replicates values {counts}; the SI states {N_MEASUREMENTS} measurements",
        ),
    ]
    if spec.label_key == "protein_abundance":
        bad = sum(
            r["reference"]["phenotype_reference"]["protein_abundance"]
            != {record_key(r)[0]: 0.0}
            for r in records
        )
        detail = "reference abundance is 0 under the record's own ORF"
    else:
        scales = {str(r["experiment"]["phenotype"]["cv_scale"]) for r in records}
        results.append(
            _result(
                Level.L3,
                "cv_scale_is_percent",
                scales == {str(CoefficientOfVariationScale.percent)},
                f"cv_scale values {sorted(scales)}",
            )
        )
        bad = sum(
            r["reference"]["phenotype_reference"]["protein_noise_cv"] != {}
            or [
                gap["keys"]
                for gap in r["reference"]["phenotype_reference"]["provenance_gaps"]
                if gap["field"] == "protein_noise_cv"
            ]
            != [[record_key(r)[0]]]
            for r in records
        )
        detail = "reference CV is the typed gap naming the record's own ORF"
    results.append(
        _result(
            Level.L3,
            "reference_matches_record",
            bad == 0,
            f"{detail}: {len(records) - bad}/{len(records)} records",
        )
    )
    return results


def check_sourced(library_root: str) -> LevelResult:
    """L3: every quote is still a verbatim substring of its sha256-pinned mirror file."""
    from torchcell.verification.sourced import audit_sourced_value

    results = [
        audit_sourced_value(value, library_root) for value in SOURCED_VALUES.values()
    ]
    failed = [result.details for result in results if not result.passed]
    return _result(
        Level.L3,
        "sourced_quotes_verbatim",
        not failed,
        f"{len(results) - len(failed)}/{len(results)} quotes verbatim in the mirror",
        failed=failed,
    )


def check_sgd_containment(
    records: Sequence[dict[str, Any]], sgd_genes: set[str]
) -> LevelResult:
    """L4 (a finding, never a gate): released ORFs that are S288C R64 systematic names."""
    orfs = {record_key(record)[0] for record in records}
    outside = sorted(orfs - sgd_genes)
    return _result(
        Level.L4,
        "gene_containment_sgd",
        not outside,
        f"{len(orfs) - len(outside)} of {len(orfs)} released ORFs are S288C R64 "
        f"systematic names; outside: {outside[:10]}",
        n_orfs=len(orfs),
        outside=outside,
    )


def verify_build(
    dataset_root: str, *, data_root: str | None = None
) -> VerificationReport:
    """L0-L4 report for a built Newman 2006 store, picked by the root's basename.

    The released side of every rule is re-read from the store's own pinned copy of
    Table S1 (``raw/si3.xls``), so the report states released cells against stored
    records, not stored records against a count alone.
    """
    from pydantic import TypeAdapter

    from torchcell.datamodels.schema import ExperimentType
    from torchcell.verification import runners
    from torchcell.verification.levels import l0_structural, l1_count

    name, spec = store_spec(dataset_root)
    root = data_root if data_root is not None else os.environ["DATA_ROOT"]
    raw_path = osp.join(dataset_root, "raw", S1_FILENAME)
    raw_sha256 = hashlib.sha256(Path(raw_path).read_bytes()).hexdigest()
    rows = read_table_s1(raw_path)
    released = released_values(rows, spec.label_key)
    records = runners.load_records(dataset_root)
    stored_ledger = BuildLedger.model_validate_json(
        Path(dataset_root, "preprocess", "build_ledger.json").read_text()
    )

    report = VerificationReport(
        dataset_name=name,
        provenance=Provenance(
            source_uri=S1_SOURCE_URL,
            citation_key=CITATION_KEY,
            sha256=S1_SHA256,
            method=spec.method,
            page="Nature 441:840; Supplementary Table S1",
        ),
    )
    validate: Callable[[Any], object] = TypeAdapter(ExperimentType).validate_python
    report.add(l0_structural((r["experiment"] for r in records), validate))
    report.add(l1_count(len(records), spec.expected_records))
    report.add(
        _result(
            Level.L1,
            "stored_equals_released_cells",
            len(records) == len(released),
            f"{len(records)} stored records for {len(released)} Table S1 cells "
            f"carrying a {spec.label_key} (of {2 * len(rows)} strain-medium cells)",
            n_source_rows=len(rows),
        )
    )
    report.add(check_keys(records, released))
    report.add(
        _result(
            Level.L1,
            "build_ledger_matches_release",
            stored_ledger == build_ledger(rows),
            "the ledger written at build time equals the one recomputed from "
            "raw/si3.xls",
        )
    )
    report.add(
        _result(
            Level.L2,
            "raw_file_on_pin",
            raw_sha256 == S1_SHA256,
            f"raw/{S1_FILENAME} sha256 {raw_sha256}; pin {S1_SHA256}",
        )
    )
    report.add(check_values(records, released, spec.label_key))
    for result in check_conventions(records, spec):
        report.add(result)
    report.add(check_sourced(osp.join(root, "torchcell-library")))
    report.add(check_sgd_containment(records, runners._sgd_gene_set(root)))
    return report


def main() -> None:
    """Build/load both datasets for interactive debugging."""
    from dotenv import load_dotenv

    load_dotenv()
    data_root = os.environ["DATA_ROOT"]
    for cls, name in (
        (ProteinAbundanceNewman2006Dataset, "protein_abundance_newman2006"),
        (ProteinNoiseNewman2006Dataset, "protein_noise_newman2006"),
    ):
        dataset = cls(root=osp.join(data_root, "data/torchcell", name))
        print(f"{cls.__name__}: len = {len(dataset)}")
        print(dataset[0])


if __name__ == "__main__":
    main()
