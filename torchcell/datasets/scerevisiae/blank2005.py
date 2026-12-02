# torchcell/datasets/scerevisiae/blank2005
# [[torchcell.datasets.scerevisiae.blank2005]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/datasets/scerevisiae/blank2005
# Test file: tests/torchcell/datasets/scerevisiae/test_blank2005.py
"""Blank 2005: 13C-constrained net fluxes of 36 deletion mutants and their reference.

Blank, Kuepfer and Sauer 2005 (Genome Biol 6:R49, doi:10.1186/gb-2005-6-6-r49) built
prototrophic kanMX4 deletion mutants in CEN.PK113-7D, grew them in batch on glucose
minimal medium with 13C-labeled glucose, and fitted absolute intracellular fluxes of a
34-reaction model of central carbon metabolism to the measured uptake and production
rates and the METAFoR flux ratios. Additional data file 3
(``13059_2005_1084_MOESM3_ESM.xls``) is one "Net Flux Report" sheet per strain.

THE RELEASE, COUNTED ON THE PINNED FILE. 37 sheets: 36 deletion mutants and ``HO``, the
reference strain (CEN.PK 113-7D ho::kanMX4). Every sheet carries the same flux table in
rows 10 to 43: reactions 1 to 33 and an unnumbered ``Biomass`` row, each with a
``Flux (mmol/gh)`` and an ``Error (mmol/gh)``. That is 37 x 34 = 1,258 fluxes and 1,258
errors, all numeric, every error positive, ten fluxes negative.

WHAT IS STORED. One ``FluxExperiment`` per sheet, 37 records, sheet order. The ``HO``
sheet is stored twice over: as its own record (an ho deletion in CEN.PK113-7D) and as
the ``phenotype_reference`` of every record, because the paper names it the reference.

- ``net_flux`` keys are the release's own reaction identity, ``"<number> <equation>"``
  (``"1 GLC + ATP -> G6P"``), and ``"Biomass"`` for the unnumbered row. Three sheets
  (GPD1, SER33 and ZWF1) print reaction 16 with NADPH instead of NADH; the key keeps
  whichever equation the sheet prints.
- ``net_flux_lower`` / ``net_flux_upper`` are ``flux - Error`` and ``flux + Error``.
  ``FluxPhenotype`` has no field for a symmetric error, so the released Error is
  carried as the interval it spans; ``Error = upper - flux`` recovers it to float
  rounding. The workbook does not say what the Error is (a standard deviation or the
  half-width of a confidence interval), so ``confidence_level`` is a typed gap. FLAGGED
  FOR REVIEW: a verbatim ``net_flux_error`` field would be an additive change to a
  served class and was not made here.
- The column-B flag of each reaction (``i`` or ``r``) is written to
  ``preprocess/reaction_flags.json`` with each sheet's ``File:`` id; no field holds it.

WHAT THE RELEASE CARRIES THAT IS NOT STORED (``preprocess/not_stored.json`` counts each
on the pinned file): the RATIOS block (297 rows: 8 per sheet, 9 in MLS1; the fitted
ratio, the METAFoR ratio and its error), the METABOLITE BALANCES block (1,110 rows: the
fit's residual production rates and the biomass requirements), the one-cell
``Extracellular fluxes`` string per sheet (37: growth rate and uptake / secretion rates
with errors), the ``PO:`` cell per sheet (37) and 35 stray cells right of column F
(MDH1's 33 fluxes as percent of glucose uptake, one cell each in RPE1 and HO). No served
phenotype class holds a flux ratio or a specific exchange rate; a leaf for them is an
owner decision and none was added. Additional data file 1 (the iLL672 reaction
classification with a simulated reference flux solution) and file 2 (the model
definition, a ``.doc``) are not measurements and are not read.

IDENTIFIERS. The workbook names each strain by its sheet, a gene symbol (``ADH3``) or,
once, an ORF (``YGR043C``). The stored ``systematic_gene_name`` is the ORF the paper's
own Table 1 prints beside the symbol (``adh3/YMR083W``), recorded as a ``gene_symbol``
derivation of the released sheet name; no genome is consulted. Two strains are not
covered by Table 1 as printed:

- ``SOL2``: Table 1 prints the retired ``YCRX13W``, which no host namespace pattern
  admits. Additional data file 1 of the same paper prints ``YCR073W-A`` beside ``SOL2``,
  and that is what is stored.
- ``HO``: neither the paper nor the release prints an ORF for the reference strain's
  deleted gene. ``YDL227C`` is the standard systematic name of HO (the name Peter 2018's
  HO deletions are stored under) and is recorded as a derivation, not as a quote.

The released names are S288C systematic names while the host is CEN.PK113-7D; the
record states both (``gene_namespace`` and the reference's assembly set) and they meet
downstream. Table 1 lists 38 mutants; ``adh1`` and ``gnd1`` (lethal on glucose) have no
sheet, so the release holds 36 mutants where the text speaks of 37.

RELEASE OBSERVATION, MEASURED ON THE PINNED FILE. Sheets ``PCK1`` and ``SDH1`` print
the same ``File:`` id (``LB587``), the same extracellular string and the same 34 fluxes
and errors, cell for cell; they differ only in the biomass-requirement column of the
METABOLITE BALANCES block. No other pair of sheets shares a flux table. Both sheets are
stored as released, so two records carry one flux map under two genotypes. The sheets'
growth rate (0.293 per hour, against 0.405 on the ``HO`` sheet, a ratio of 0.72) equals
Table 1's minimal-medium fitness of sdh1 (0.72) and not of pck1 (1). Hypothesis
(untested): the ``PCK1`` sheet is a copy of the sdh1 report. Nothing is dropped or
relabeled on that reading; it is a follow-up for the dataset note.
"""

from __future__ import annotations

import json
import logging
import os
import os.path as osp
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, Final

import xlrd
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
    Concentration,
    ConcentrationUnit,
    CultureGrowthPhase,
    DerivedIdentifierMapping,
    Environment,
    EukaryoticStrainBackground,
    Experiment,
    ExperimentReference,
    FluxExperiment,
    FluxExperimentReference,
    FluxPhenotype,
    Genotype,
    KanMxDeletionPerturbation,
    MatingType,
    Media,
    MediaComponent,
    MediaComponentRole,
    Publication,
    StrainReferenceGenome,
)
from torchcell.datasets.dataset_registry import register_dataset
from torchcell.literature.manifest import Manifest
from torchcell.sequence.genome.registry import (
    SCEREVISIAE_CENPK113_7D,
    SCEREVISIAE_CENPK113_7D_GENBANK_ACCESSION,
)
from torchcell.verification.report import (
    Level,
    LevelResult,
    Provenance,
    VerificationReport,
    sha256_file,
)
from torchcell.verification.sourced import (
    ProvenanceGap,
    ProvenanceGapReason,
    SourcedValue,
    audit_sourced_value,
)

log = logging.getLogger(__name__)

# --------------------------------------------------------------------------- #
# Provenance anchors
# --------------------------------------------------------------------------- #
CITATION_KEY: Final = "blankLargescale13CfluxAnalysis2005"
PAPER_DOI: Final = "10.1186/gb-2005-6-6-r49"
PAPER_TITLE: Final = (
    "Large-scale 13C-flux analysis reveals mechanistic principles of metabolic "
    "network robustness to null mutations in yeast"
)
PAPER_MD: Final = "paper.md"
PAPER_MD_SHA256: Final = (
    "94dfe863edf1c0cf903150df38653cfe3f11dcb380a0b0a05d31b69f60b76d27"
)
RAW_DIR_REL: Final = f"torchcell-raw/{CITATION_KEY}"
LIBRARY_DIR_REL: Final = f"torchcell-library/{CITATION_KEY}"
DATASET_ROOT_REL: Final = "data/torchcell/flux_blank2005"

#: Additional data file 3, the one file the loader reads (Springer ESM, scripted).
WORKBOOK_NAME: Final = "13059_2005_1084_MOESM3_ESM.xls"
WORKBOOK_RELPATH: Final = f"data/{WORKBOOK_NAME}"
WORKBOOK_SHA256: Final = (
    "1586f37cc726c33c6c5ed954c4002f3c226f4ce49a12f5d3a5f63167ed79a780"
)
#: Additional data file 1, never read at build time: it is the source of SOL2's ORF.
CLASSIFICATION_NAME: Final = "13059_2005_1084_MOESM1_ESM.xls"
CLASSIFICATION_RELPATH: Final = f"data/{CLASSIFICATION_NAME}"
CLASSIFICATION_SHA256: Final = (
    "8102ae25d4395aeef283179ece08c4ac8fc3ce58693cd1715a47ef72af4e6416"
)

PAPER: Final = Provenance(
    source_uri=PAPER_MD,
    citation_key=CITATION_KEY,
    sha256=PAPER_MD_SHA256,
    method="MinerU OCR of the publisher PDF (torchcell-library mirror)",
)
WORKBOOK: Final = Provenance(
    source_uri=f"$DATA_ROOT/{RAW_DIR_REL}/{WORKBOOK_RELPATH}",
    citation_key=CITATION_KEY,
    sha256=WORKBOOK_SHA256,
    page="every sheet, rows 1 to 9 (report header and the flux table's header)",
)
PUBLICATION: Final = Publication(
    doi=PAPER_DOI, doi_url=f"https://doi.org/{PAPER_DOI}", title=PAPER_TITLE
)

MEASUREMENT_TYPE: Final = "c13_constrained_net_flux_mmol_per_g_per_h"
HOST_STRAIN: Final = "CEN.PK113-7D"
REFERENCE_SHEET: Final = "HO"


def _paper(
    value: Any, quote: str, *, page: str, note: str | None = None
) -> SourcedValue:
    """A value backed by a verbatim quote of the OCR'd paper."""
    return SourcedValue(
        value=value,
        provenance=PAPER.model_copy(update={"page": page}),
        quote=quote,
        note=note,
    )


_STRAINS_PAGE = "Materials and methods, 'Yeast strains'"
_MEDIA_PAGE = "Materials and methods, 'Media and growth conditions'"
_LABELING_PAGE = (
    "Materials and methods, 'Analytical procedures and 13C-labeling experiments'"
)

SOURCED_VALUES: Final[dict[str, SourcedValue]] = {
    "host_strain": _paper(
        HOST_STRAIN,
        "All prototrophic S. cerevisiae deletion mutants were constructed in the "
        "haploid, CEN.PK113-7D (Mata MAL2-8<sup>c</sup> SUC2) background with the "
        "homolog flanking region approach [17] (Table 1).",
        page=_STRAINS_PAGE,
    ),
    "cassette": _paper(
        "kanMX4",
        "The kanMX4 cassettes of each mutant were amplified by PCR with primers "
        "located about 500 bp upstream and downstream of the deleted genes.",
        page=_STRAINS_PAGE,
    ),
    "cassette_source": _paper(
        "amino-acid auxotrophic deletion mutants",
        "Briefly, genomic DNA was isolated from the corresponding amino-acid "
        "auxotrophic mutants [23].",
        page=_STRAINS_PAGE,
    ),
    "reference_strain": _paper(
        "CEN.PK 113-7D ho::kanMX4",
        "The reference strain was CEN.PK 113-7D with a deletion of the switching "
        "endonuclease, which was shown to be phenotypically neutral in chemostat "
        "competition experiments [51] and is commonly used as reference [52,53].",
        page=_STRAINS_PAGE,
    ),
    "reference_strain_genotype": _paper(
        "ho::kanMX4",
        "normalized to the reference strain CEN.PK 113-7D ho::kanMX4",
        page="Table 1 footnote",
    ),
    "medium": _paper(
        "yeast minimal medium (MM)",
        "The composition of the yeast minimal medium (MM) was [54]:",
        page=_MEDIA_PAGE,
        note="the sentence lists salts, trace elements and vitamins by mass without "
        "a volume, so only the components the paper gives a concentration for are "
        "stored as components",
    ),
    "buffer": _paper(
        {"pH": 5.0, "mM": 100.0},
        "The medium was buffered at pH 5.0 with 100 mM KH-phthalate",
        page=_MEDIA_PAGE,
    ),
    "geneticin": _paper(
        {"ug_per_ml": 300.0},
        "Filtersterilized glucose and geneticin (300 µg/ml) were added freshly to "
        "the media.",
        page=_MEDIA_PAGE,
    ),
    "culture": _paper(
        {"volume_ml": 1.2, "vessel": "deep-well plate", "rpm": 300},
        "Batch growth experiments (1.2 ml) were carried out in deep-well plates "
        "(System Duetz, Kühner AG, Switzerland) using an orbital shaker with 5 cm "
        "amplitude at 300 rpm to allow optimal mixing [22].",
        page=_MEDIA_PAGE,
    ),
    "tracer": _paper(
        {"g_per_l": 5.0},
        "growth on 5 g/l glucose as a mixture of 80% (w/w) unlabeled and 20% (w/w) "
        "uniformly labelled [U-13C]glucose",
        page=_LABELING_PAGE,
        note="the sentence continues 'or 100% [1-<sup>13</sup>C]glucose': two "
        "labeling experiments per strain, both on 5 g/l glucose",
    ),
    "growth_phase": _paper(
        "exponential",
        "All labeling experiments were carried out in batch cultures assuming "
        "pseudosteady-state conditions during the exponential growth phase [12,55].",
        page=_LABELING_PAGE,
    ),
    "flux_model": _paper(
        "13C-constrained flux analysis",
        "Absolute values of intracellular fluxes were calculated with a flux model "
        "comprising all the major pathways of yeast central carbon metabolism "
        "(Additional data file 2).",
        page="Materials and methods, '13C-constrained flux analysis'",
    ),
    "released_file": _paper(
        "Additional data file 3",
        "The physiological data, flux ratios and the calculated flux distributions "
        "are presented in Additional data file 3.",
        page="Additional data files",
    ),
    "confidence_statement": _paper(
        "95% confidence intervals, 5 to 10% for the major fluxes",
        "In general, the 95% confidence intervals were between 5 and 10% for the "
        "major fluxes.",
        page="Figure 5 caption",
        note="the only statement of an uncertainty level; it is made of Figure 5 and "
        "is not tied to the workbook's Error column",
    ),
    "sol2_orf": SourcedValue(
        value="YCR073W-A",
        provenance=Provenance(
            source_uri=f"$DATA_ROOT/{RAW_DIR_REL}/{CLASSIFICATION_RELPATH}",
            citation_key=CITATION_KEY,
            sha256=CLASSIFICATION_SHA256,
            page="sheet 'Additional data file 1', columns B (ORF) and C (GENE)",
        ),
        quote="YCR073W-A",
        note="the ORF cell of the row whose GENE cell is 'SOL2'; the paper's Table 1 "
        "prints 'sol2/YCRX13W', a retired name no host namespace pattern admits",
    ),
}


# --------------------------------------------------------------------------- #
# The strains: one per sheet, in sheet order
# --------------------------------------------------------------------------- #
class StrainSpec(BaseModel):
    """One released sheet: its name, the stored ORF and where the ORF comes from."""

    model_config = ConfigDict(frozen=True)

    sheet: str
    orf: str
    orf_source: SourcedValue | None


def _table_1(sheet: str, label: str) -> StrainSpec:
    """A strain whose ORF the paper's Table 1 prints as ``symbol/ORF``."""
    orf = label.split("/")[-1].strip()
    return StrainSpec(
        sheet=sheet, orf=orf, orf_source=_paper(orf, label, page="Table 1")
    )


STRAINS: Final[tuple[StrainSpec, ...]] = (
    _table_1("ADH3", "adh3/YMR083W"),
    _table_1("ALD5", "ald5/YER073W"),
    _table_1("ALD6", "ald6/YPL061W"),
    _table_1("COX5A", "cox5A/YNL052W"),
    _table_1("CTP1", "ctp1/YBR291C"),
    _table_1("DAL7", "dal7/YIR031C"),
    _table_1("FUM1", "fum1/YPL262W"),
    _table_1("GND2", "gnd2/YGR256W"),
    _table_1("GCV2", "gcv2/YMR189W"),
    _table_1("GLY1", "gly1/YEL046C"),
    _table_1("GPD1", "gpd1/YDL022W"),
    _table_1("ICL1", "icl1/YER065C"),
    _table_1("IDP1", "idp1/YDL066W"),
    _table_1("IDP2", "idp2/YLR174W"),
    _table_1("LSC1", "lsc1/YOR142W"),
    _table_1("MAE1", "mae1/YKL029C"),
    _table_1("MDH1", "mdh1/YKL085W"),
    _table_1("MDH2", "mdh2/YOL126C"),
    _table_1("MDH3", "mdh3/YDL078C"),
    _table_1("MLS1", "mls1/YNL117W"),
    _table_1("OAC1", "oac1/YKL120W"),
    _table_1("PCK1", "pck1/YKR097W"),
    _table_1("PDA1", "pda1/YER178W"),
    _table_1("PGM1", "pgm1/YKL127W"),
    _table_1("PGM2", "pgm2/YMR105C"),
    _table_1("RPE1", "rpe1/YJL121C"),
    _table_1("SDH1", "sdh1/YKL148C"),
    _table_1("SER33", "ser33/YIL074C"),
    _table_1("SFC1", "sfc1/YJR095W"),
    _table_1("SOL1", "sol1/YNR034W"),
    StrainSpec(sheet="SOL2", orf="YCR073W-A", orf_source=SOURCED_VALUES["sol2_orf"]),
    _table_1("SOL3", "sol3/ YHR163W"),
    _table_1("SOL4", "sol4/ YGR248W"),
    _table_1("TAL1", "tal1/ YLR354C"),
    _table_1("YGR043C", "YGR043C"),
    _table_1("ZWF1", "zwf1/YNL241C"),
    # No ORF is printed for the reference strain's HO deletion (module docstring).
    StrainSpec(sheet=REFERENCE_SHEET, orf="YDL227C", orf_source=None),
)
STRAIN_BY_SHEET: Final[dict[str, StrainSpec]] = {s.sheet: s for s in STRAINS}

EXPECTED_RECORDS: Final = 37
EXPECTED_REACTIONS: Final = 34

# --------------------------------------------------------------------------- #
# Typed gaps
# --------------------------------------------------------------------------- #
_PAPER_LOOKED_IN = PAPER.model_copy(
    update={"page": "Results, Materials and methods and every figure caption"}
)
CONFIDENCE_LEVEL_GAP: Final = ProvenanceGap(
    field="confidence_level",
    reason=ProvenanceGapReason.not_reported_by_primary,
    looked_in=WORKBOOK,
    note="the column is headed 'Error (mmol/gh)' and nothing in the workbook or the "
    "paper says whether it is a standard deviation or the half-width of a confidence "
    "interval; the bounds stored are flux - Error and flux + Error. Figure 5's "
    "caption speaks of 95% confidence intervals without tying them to this column "
    "(SOURCED_VALUES['confidence_statement'])",
)
N_SAMPLES_GAP: Final = ProvenanceGap(
    field="n_samples",
    reason=ProvenanceGapReason.not_reported_by_primary,
    looked_in=_PAPER_LOOKED_IN,
    note="no replicate count is stated for the labeling cultures behind a strain's "
    "fit; the 'triplicate experiments' of Table 1 are the growth-rate measurements",
)
SAMPLE_UNIT_GAP: Final = ProvenanceGap(
    field="sample_unit",
    reason=ProvenanceGapReason.not_reported_by_primary,
    looked_in=_PAPER_LOOKED_IN,
    note="what one sample of a strain's fit is, is not stated",
)
PHENOTYPE_GAPS: Final = (CONFIDENCE_LEVEL_GAP, N_SAMPLES_GAP, SAMPLE_UNIT_GAP)
TEMPERATURE_GAP: Final = ProvenanceGap(
    field="temperature",
    reason=ProvenanceGapReason.not_reported_by_primary,
    looked_in=_PAPER_LOOKED_IN,
    note="no temperature is stated for the deep-well batch cultures; the 30 C the "
    "paper prints are the agar-plate growth assay and the HPLC column",
)

# --------------------------------------------------------------------------- #
# Reading the workbook
# --------------------------------------------------------------------------- #
#: 0-based layout every sheet shares, MEASURED on the pinned file.
TITLE_CELL: Final = (0, 0, "Net Flux Report")
FILE_ID_CELL: Final = (2, 1)
HEADER_ROW: Final = 8
FLUX_HEADER: Final = "Flux (mmol/gh)"
ERROR_HEADER: Final = "Error (mmol/gh)"
FIRST_REACTION_ROW: Final = 9
BIOMASS_ROW: Final = 42
BIOMASS_KEY: Final = "Biomass"
RATIOS_LABEL: Final = "RATIOS"
BALANCES_LABEL: Final = "METABOLITE BALANCES"
#: Columns A to F hold the report; anything right of F is a stray cell.
REPORT_COLUMNS: Final = 6


class WorkbookFormatError(ValueError):
    """A sheet does not have the layout the loader was written against."""


class ReactionRow(BaseModel):
    """One row of a sheet's flux table, verbatim."""

    model_config = ConfigDict(frozen=True)

    key: str
    flag: str
    flux: float
    error: float


class SheetMap(BaseModel):
    """One sheet: its flux table and the counts of what else it carries."""

    model_config = ConfigDict(frozen=True)

    sheet: str
    file_id: str
    reactions: tuple[ReactionRow, ...]
    ratio_rows: int
    balance_rows: int
    stray_cells: int


def _number(sheet: Any, row: int, col: int) -> float:
    """A numeric cell, or a refusal: text is never coerced into a value."""
    if sheet.cell_type(row, col) != xlrd.XL_CELL_NUMBER:
        raise WorkbookFormatError(
            f"{sheet.name}: row {row + 1} column {col + 1} is not a number: "
            f"{sheet.cell_value(row, col)!r}"
        )
    return float(sheet.cell_value(row, col))


def _numeric_rows(sheet: Any, first: int, last: int) -> int:
    """Rows in ``[first, last)`` whose column D holds a number."""
    return sum(
        1
        for row in range(first, last)
        if sheet.cell_type(row, 3) == xlrd.XL_CELL_NUMBER
    )


def read_sheet(sheet: Any) -> SheetMap:
    """One sheet's flux table, verbatim, and its not-stored row counts."""
    row, col, title = TITLE_CELL
    if sheet.cell_value(row, col) != title:
        raise WorkbookFormatError(f"{sheet.name}: cell A1 is not {title!r}")
    header = (sheet.cell_value(HEADER_ROW, 3), sheet.cell_value(HEADER_ROW, 4))
    if header != (FLUX_HEADER, ERROR_HEADER):
        raise WorkbookFormatError(f"{sheet.name}: flux header reads {header!r}")
    reactions: list[ReactionRow] = []
    for row in range(FIRST_REACTION_ROW, BIOMASS_ROW + 1):
        equation = str(sheet.cell_value(row, 2))
        if row == BIOMASS_ROW:
            if (sheet.cell_value(row, 0), equation) != ("", BIOMASS_KEY):
                raise WorkbookFormatError(f"{sheet.name}: row {row + 1} is not Biomass")
            key = BIOMASS_KEY
        else:
            number = row - FIRST_REACTION_ROW + 1
            if sheet.cell_value(row, 0) != float(number):
                raise WorkbookFormatError(
                    f"{sheet.name}: row {row + 1} is not reaction {number}"
                )
            key = f"{number} {equation}"
        reactions.append(
            ReactionRow(
                key=key,
                flag=str(sheet.cell_value(row, 1)),
                flux=_number(sheet, row, 3),
                error=_number(sheet, row, 4),
            )
        )
    column_a = [sheet.cell_value(r, 0) for r in range(sheet.nrows)]
    if RATIOS_LABEL not in column_a or BALANCES_LABEL not in column_a:
        raise WorkbookFormatError(f"{sheet.name}: a report block label is missing")
    ratios, balances = column_a.index(RATIOS_LABEL), column_a.index(BALANCES_LABEL)
    stray = sum(
        1
        for r in range(sheet.nrows)
        for c in range(REPORT_COLUMNS, sheet.ncols)
        if sheet.cell_type(r, c) != xlrd.XL_CELL_EMPTY and sheet.cell_value(r, c) != ""
    )
    return SheetMap(
        sheet=sheet.name,
        file_id=str(sheet.cell_value(*FILE_ID_CELL)),
        reactions=tuple(reactions),
        ratio_rows=_numeric_rows(sheet, ratios + 1, balances),
        balance_rows=_numeric_rows(sheet, balances + 1, sheet.nrows),
        stray_cells=stray,
    )


def read_workbook(path: str | Path) -> list[SheetMap]:
    """Every sheet of Additional data file 3, in sheet order, against the roster."""
    book = xlrd.open_workbook(str(path))
    names = list(book.sheet_names())
    expected = [spec.sheet for spec in STRAINS]
    if names != expected:
        raise WorkbookFormatError(
            f"sheets differ from the pinned roster: {sorted(set(names) ^ set(expected))}"
            f" ({len(names)} sheets, {len(expected)} expected)"
        )
    return [read_sheet(book.sheet_by_name(name)) for name in names]


# --------------------------------------------------------------------------- #
# Schema objects
# --------------------------------------------------------------------------- #
def flux_phenotype(sheet: SheetMap) -> FluxPhenotype:
    """One sheet's fit: fluxes verbatim, bounds ``flux -/+ Error``, level a gap."""
    return FluxPhenotype(
        net_flux={r.key: r.flux for r in sheet.reactions},
        net_flux_lower={r.key: r.flux - r.error for r in sheet.reactions},
        net_flux_upper={r.key: r.flux + r.error for r in sheet.reactions},
        confidence_level=None,
        measurement_type=MEASUREMENT_TYPE,
        provenance_gaps=list(PHENOTYPE_GAPS),
    )


def genotype(spec: StrainSpec) -> Genotype:
    """The strain's one kanMX4 deletion, under the ORF the paper prints for it."""
    mapping = (
        None
        if spec.sheet == spec.orf
        else DerivedIdentifierMapping(source_identifier=spec.sheet, route="gene_symbol")
    )
    return Genotype(
        perturbations=[
            KanMxDeletionPerturbation(
                systematic_gene_name=spec.orf,
                perturbed_gene_name=spec.sheet,
                identifier_mapping=mapping,
            )
        ]
    )


def labeling_environment() -> Environment:
    """Glucose minimal medium batch culture, exponential phase; temperature a gap."""
    tracer = SOURCED_VALUES["tracer"]
    buffer = SOURCED_VALUES["buffer"]
    geneticin = SOURCED_VALUES["geneticin"]
    return Environment(
        media=Media(
            name=str(SOURCED_VALUES["medium"].value),
            state="liquid",
            is_synthetic=True,
            components=[
                MediaComponent(
                    compound=resolved_compound("D-glucose"),
                    role=MediaComponentRole.carbon_source,
                    concentration=Concentration(
                        value=float(tracer.value["g_per_l"]),
                        unit=ConcentrationUnit.g_per_l,
                    ),
                    provenance=[tracer],
                    note="13C tracer: 20% [U-13C] with 80% unlabeled glucose, or 100% "
                    "[1-13C]glucose; the compound table has no isotopologue entry",
                ),
                MediaComponent(
                    compound=resolved_compound("potassium hydrogen phthalate"),
                    role=MediaComponentRole.buffer,
                    concentration=Concentration(
                        value=float(buffer.value["mM"]),
                        unit=ConcentrationUnit.millimolar,
                    ),
                    provenance=[buffer],
                    note="buffered at pH 5.0",
                ),
                MediaComponent(
                    compound=resolved_compound("geneticin"),
                    role=MediaComponentRole.selection_agent,
                    concentration=Concentration(
                        value=float(geneticin.value["ug_per_ml"]),
                        unit=ConcentrationUnit.ug_per_ml,
                    ),
                    provenance=[geneticin],
                ),
            ],
            provenance=[SOURCED_VALUES["medium"], SOURCED_VALUES["culture"]],
        ),
        temperature=None,
        growth_phase=CultureGrowthPhase(str(SOURCED_VALUES["growth_phase"].value)),
        provenance_gaps=[TEMPERATURE_GAP],
    )


def host_background() -> EukaryoticStrainBackground:
    """CEN.PK113-7D, the prototrophic haploid every strain was built in."""
    return EukaryoticStrainBackground(
        name=HOST_STRAIN,
        reference_strain="CENPK113-7D",
        assembly_set=SCEREVISIAE_CENPK113_7D,
        genotype_statement="Mata MAL2-8<sup>c</sup> SUC2",
        mating_type=MatingType.a,
        ploidy="haploid",
        provenance=[SOURCED_VALUES["host_strain"]],
    )


def host_genome() -> StrainReferenceGenome:
    """The deposited CEN.PK113-7D assembly the host names."""
    return StrainReferenceGenome(
        species="Saccharomyces cerevisiae",
        strain=HOST_STRAIN,
        ploidy="haploid",
        assembly_set=SCEREVISIAE_CENPK113_7D,
        assembly_accession=SCEREVISIAE_CENPK113_7D_GENBANK_ACCESSION,
        background=host_background(),
    )


def build_reference(
    dataset_name: str, reference_sheet: SheetMap
) -> FluxExperimentReference:
    """The paper's reference: the ``HO`` sheet's fit, on the same medium."""
    return FluxExperimentReference(
        dataset_name=dataset_name,
        genome_reference=host_genome(),
        environment_reference=labeling_environment(),
        phenotype_reference=flux_phenotype(reference_sheet),
    )


def not_stored(sheets: Sequence[SheetMap]) -> list[dict[str, Any]]:
    """What the workbook carries that no record holds, each with its count."""
    return [
        {
            "what": "RATIOS rows (fitted ratio, METAFoR ratio, METAFoR error)",
            "count": sum(s.ratio_rows for s in sheets),
            "why": "no served phenotype class holds a flux ratio",
        },
        {
            "what": "METABOLITE BALANCES rows (residual rate, biomass requirement)",
            "count": sum(s.balance_rows for s in sheets),
            "why": "residuals and inputs of the fit, not fluxes",
        },
        {
            "what": "'Extracellular fluxes' cells (growth rate and exchange rates)",
            "count": len(sheets),
            "why": "one free-text cell per sheet; no served class holds a specific "
            "exchange rate with its error",
        },
        {
            "what": "'PO:' cells (the P/O ratio the model assumes)",
            "count": len(sheets),
            "why": "a model parameter, not a measurement",
        },
        {
            "what": "cells right of column F",
            "count": sum(s.stray_cells for s in sheets),
            "why": "outside the report: MDH1's fluxes as percent of glucose uptake "
            "and single unlabeled cells in RPE1 and HO",
        },
    ]


# --------------------------------------------------------------------------- #
# Raw mirror
# --------------------------------------------------------------------------- #
def _data_root() -> str:
    """``DATA_ROOT`` from the environment (the mirrors and the build tree)."""
    return os.environ["DATA_ROOT"]


def raw_mirror_dir(data_root: str | None = None) -> Path:
    """``$DATA_ROOT/torchcell-raw/blankLargescale13CfluxAnalysis2005``."""
    return Path(data_root or _data_root()) / RAW_DIR_REL


def manifest_sha256(data_root: str | None = None) -> str:
    """The sha256 the raw mirror's manifest records for the workbook."""
    manifest = Manifest.model_validate_json(
        (raw_mirror_dir(data_root) / "manifest.json").read_text()
    )
    return next(f.sha256 for f in manifest.files if f.path == WORKBOOK_RELPATH)


# --------------------------------------------------------------------------- #
# The dataset
# --------------------------------------------------------------------------- #
@register_dataset
class FluxBlank2005Dataset(ExperimentDataset):
    """Blank 2005's 37 released net-flux maps, each against the ``HO`` reference."""

    organism = Organism.scerevisiae

    def __init__(
        self,
        root: str = DATASET_ROOT_REL,
        io_workers: int = 0,
        transform: Callable[..., Any] | None = None,
        pre_transform: Callable[..., Any] | None = None,
        **kwargs: Any,
    ) -> None:
        """Initialize at the dev-tree root."""
        super().__init__(root, io_workers, transform, pre_transform, **kwargs)

    @property
    def experiment_class(self) -> type[Experiment]:
        """Experiment schema class produced by this dataset."""
        return FluxExperiment

    @property
    def reference_class(self) -> type[ExperimentReference]:
        """Experiment-reference schema class produced by this dataset."""
        return FluxExperimentReference

    @property
    def raw_file_names(self) -> list[str]:
        """The one consumed file, Additional data file 3."""
        return [WORKBOOK_NAME]

    def download(self) -> None:
        """Link the mirrored workbook after checking the manifest pin and sha256."""
        data_root = _data_root()
        check_manifest_pin(
            WORKBOOK_RELPATH, manifest_sha256(data_root), WORKBOOK_SHA256
        )
        src = raw_mirror_dir(data_root) / WORKBOOK_RELPATH
        os.makedirs(self.raw_dir, exist_ok=True)
        link_verified(src, osp.join(self.raw_dir, WORKBOOK_NAME), WORKBOOK_SHA256)

    @post_process
    def process(self) -> None:
        """One record per released sheet, 37 in all."""
        verify_raw_files(self.raw_dir, {WORKBOOK_NAME: WORKBOOK_SHA256})
        sheets = read_workbook(osp.join(self.raw_dir, WORKBOOK_NAME))
        if len(sheets) != EXPECTED_RECORDS:
            raise RuntimeError(f"{len(sheets)} sheets, expected {EXPECTED_RECORDS}")
        by_sheet = {sheet.sheet: sheet for sheet in sheets}
        os.makedirs(self.processed_dir, exist_ok=True)
        reference = build_reference(self.name, by_sheet[REFERENCE_SHEET])
        environment = labeling_environment()
        env, interned_env = self._open_write_lmdb(osp.join(self.processed_dir, "lmdb"))
        with env.begin(write=True) as txn, interned_env.begin(write=True) as itxn:
            for index, sheet in enumerate(sheets):
                experiment = FluxExperiment(
                    dataset_name=self.name,
                    genotype=genotype(STRAIN_BY_SHEET[sheet.sheet]),
                    environment=environment,
                    phenotype=flux_phenotype(sheet),
                )
                txn.put(
                    f"{index}".encode(),
                    self._intern_record(experiment, reference, PUBLICATION, itxn),
                )
        env.close()
        interned_env.close()
        self._write_ledgers(sheets)
        log.info("Blank 2005: %d released flux maps written", len(sheets))

    def _write_ledgers(self, sheets: Sequence[SheetMap]) -> None:
        """What is not stored (with counts) and the released per-reaction flags."""
        out = Path(self.preprocess_dir)
        out.mkdir(parents=True, exist_ok=True)
        (out / "not_stored.json").write_text(
            json.dumps(
                {
                    "dataset": self.name,
                    "released_sheets": len(sheets),
                    "stored_records": len(sheets),
                    "stored_fluxes": sum(len(s.reactions) for s in sheets),
                    "not_stored": not_stored(sheets),
                },
                indent=2,
            )
        )
        (out / "reaction_flags.json").write_text(
            json.dumps(
                {
                    s.sheet: {
                        "file_id": s.file_id,
                        "flags": {r.key: r.flag for r in s.reactions},
                    }
                    for s in sheets
                },
                indent=2,
            )
        )

    def preprocess_raw(self, df: Any, preprocess: dict[str, Any] | None = None) -> Any:
        """Preprocessing is handled inside process() for this dataset."""
        return df

    def create_experiment(self) -> None:
        """Experiment construction is handled inline in process()."""
        raise NotImplementedError("FluxBlank2005Dataset builds records in process()")


# --------------------------------------------------------------------------- #
# L0-L4 verification
# --------------------------------------------------------------------------- #
Record = Mapping[str, Any]

VERIFIER_PROVENANCE: Final = Provenance(
    source_uri=f"$DATA_ROOT/{RAW_DIR_REL}/{WORKBOOK_RELPATH}",
    citation_key=CITATION_KEY,
    sha256=WORKBOOK_SHA256,
    method="one FluxExperiment per released sheet of Additional data file 3: the Flux "
    "and Error columns of 33 reactions and Biomass, verbatim, the bounds stored as "
    "flux -/+ Error; the HO sheet's map is the reference",
    page="every sheet, rows 10 to 43",
)


def _sheet_of(record: Record) -> str:
    """The released sheet name a stored record carries on its one perturbation."""
    return str(
        record["experiment"]["genotype"]["perturbations"][0]["perturbed_gene_name"]
    )


def _l1_one_record_per_sheet(records: Sequence[Record]) -> LevelResult:
    """L1: the stored sheet names are the pinned roster, each exactly once."""
    stored = sorted(_sheet_of(r) for r in records)
    expected = sorted(spec.sheet for spec in STRAINS)
    return LevelResult(
        level=Level.L1,
        name="one_record_per_released_sheet",
        passed=stored == expected,
        message=f"{len(stored)} records; sheets off the roster: "
        f"{sorted(set(stored) ^ set(expected))}",
        details={"sheets": stored},
    )


def _l2_values_equal_workbook(
    records: Sequence[Record], sheets: Sequence[SheetMap]
) -> LevelResult:
    """L2: every stored flux and bound equals the re-read workbook, bit for bit."""
    by_sheet = {sheet.sheet: sheet for sheet in sheets}
    mismatched: list[str] = []
    n_values = 0
    for record in records:
        released = flux_phenotype(by_sheet[_sheet_of(record)])
        stored = record["experiment"]["phenotype"]
        for field in ("net_flux", "net_flux_lower", "net_flux_upper"):
            expected = getattr(released, field)
            n_values += len(expected)
            if stored[field] != expected:
                mismatched.append(f"{_sheet_of(record)}.{field}")
    return LevelResult(
        level=Level.L2,
        name="value_fidelity_to_workbook",
        passed=not mismatched,
        message=f"{n_values} stored values equal the workbook; mismatched {mismatched}",
        details={"n_values": n_values, "mismatched": mismatched},
    )


def _l3_type_level_gap_and_reference(
    records: Sequence[Record], reference_sheet: SheetMap
) -> LevelResult:
    """L3: one measurement type, a gapped confidence level, and the HO reference map."""
    types = {r["experiment"]["phenotype"]["measurement_type"] for r in records}
    ungapped = [
        _sheet_of(r)
        for r in records
        if r["experiment"]["phenotype"]["confidence_level"] is not None
        or not any(
            gap["field"] == "confidence_level"
            for gap in r["experiment"]["phenotype"]["provenance_gaps"]
        )
    ]
    reference_map = flux_phenotype(reference_sheet).net_flux
    off_reference = [
        _sheet_of(r)
        for r in records
        if r["reference"]["phenotype_reference"]["net_flux"] != reference_map
    ]
    passed = types == {MEASUREMENT_TYPE} and not ungapped and not off_reference
    return LevelResult(
        level=Level.L3,
        name="flux_type_level_gap_and_ho_reference",
        passed=passed,
        message=f"types {sorted(types)}; {len(ungapped)} records without the "
        f"confidence-level gap; {len(off_reference)} references off the HO map",
        details={"ungapped": ungapped, "off_reference": off_reference},
    )


def _l3_sol2_orf_in_additional_file_1(data_root: str) -> LevelResult:
    """L3: Additional data file 1 is the pinned file and prints SOL2 as YCR073W-A."""
    path = raw_mirror_dir(data_root) / CLASSIFICATION_RELPATH
    integrity = sha256_file(path) == CLASSIFICATION_SHA256
    orfs: set[str] = set()
    if integrity:
        sheet = xlrd.open_workbook(str(path)).sheet_by_index(0)
        orfs = {
            str(sheet.cell_value(row, 1)).strip()
            for row in range(sheet.nrows)
            if str(sheet.cell_value(row, 2)).strip() == "SOL2"
        }
    expected = {str(SOURCED_VALUES["sol2_orf"].value)}
    return LevelResult(
        level=Level.L3,
        name="sol2_orf_sourced_from_additional_file_1",
        passed=integrity and orfs == expected,
        message=f"sha256 ok {integrity}; ORF cells of the SOL2 row {sorted(orfs)}",
        details={"sha256_ok": integrity, "orfs": sorted(orfs)},
    )


def _l4_deleted_orfs_in_sgd(
    records: Sequence[Record], universe: set[str]
) -> LevelResult:
    """L4 (a finding, never a gate): the stored ORFs are S288C systematic names."""
    orfs = {
        p["systematic_gene_name"]
        for r in records
        for p in r["experiment"]["genotype"]["perturbations"]
    }
    missing = sorted(orfs - universe)
    return LevelResult(
        level=Level.L4,
        name="deleted_gene_containment_sgd",
        passed=not missing,
        message=f"{len(orfs) - len(missing)} of {len(orfs)} stored ORFs are S288C R64 "
        f"gene names; missing {missing} (reported as a finding: the genome never gates)",
        details={"orfs": sorted(orfs), "missing": missing},
    )


def verify_build(dataset_root: str, data_root: str | None = None) -> VerificationReport:
    """L0-L4 over the built store; writes ``preprocess/verification_report.json``."""
    from pydantic import TypeAdapter

    from torchcell.datamodels.schema import ExperimentType
    from torchcell.verification.levels import l0_structural, l1_count
    from torchcell.verification.runners import _sgd_gene_set, load_records

    base = data_root or _data_root()
    records = load_records(dataset_root)
    validate: Callable[[Any], object] = TypeAdapter(ExperimentType).validate_python
    report = VerificationReport(
        dataset_name=osp.basename(osp.normpath(dataset_root)),
        provenance=VERIFIER_PROVENANCE,
    )
    report.add(l0_structural((r["experiment"] for r in records), validate))
    report.add(l1_count(len(records), EXPECTED_RECORDS))
    report.add(_l1_one_record_per_sheet(records))
    sheets = read_workbook(raw_mirror_dir(base) / WORKBOOK_RELPATH)
    by_sheet = {sheet.sheet: sheet for sheet in sheets}
    report.add(_l2_values_equal_workbook(records, sheets))
    report.add(_l3_type_level_gap_and_reference(records, by_sheet[REFERENCE_SHEET]))
    sourced = [*SOURCED_VALUES.values()]
    sourced += [s.orf_source for s in STRAINS if s.orf_source is not None]
    for value in sourced:
        if value.provenance.source_uri == PAPER_MD:
            report.add(audit_sourced_value(value, Path(base) / "torchcell-library"))
    report.add(_l3_sol2_orf_in_additional_file_1(base))
    report.add(_l4_deleted_orfs_in_sgd(records, _sgd_gene_set(base)))
    out = osp.join(dataset_root, "preprocess", "verification_report.json")
    os.makedirs(osp.dirname(out), exist_ok=True)
    with open(out, "w") as handle:
        handle.write(report.model_dump_json(indent=2))
    return report
