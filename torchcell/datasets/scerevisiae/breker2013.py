# torchcell/datasets/scerevisiae/breker2013
# [[torchcell.datasets.scerevisiae.breker2013]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/datasets/scerevisiae/breker2013
# Test file: tests/torchcell/datasets/scerevisiae/test_breker2013.py
"""Breker 2013: the yeast GFP collection imaged in SD and under three stresses.

Breker, Gymrek and Schuldiner (J Cell Biol 2013, doi 10.1083/jcb.201301120) crossed a
constitutive cytosolic mCherry (TEF2pr-mCherry::URA3) into the yeast GFP collection by
SGA and imaged 5,330 strains, each carrying one protein fused C-terminally to GFP at
its own locus, in reference medium (SD, two independent measurements) and after DTT,
H2O2 and nitrogen starvation.

SOURCE. Table S1 (``si/si7.xlsx`` in the raw mirror, the PMC open-access copy of
``JCB_201301120_TableS1.xlsx``), one row per strain and six column groups: ``Control``
(the two SD measurements combined), ``Repeat 1``, ``Repeat 2``, ``DTT``, ``H2O2`` and
``Starvation``. Each group releases a median GFP intensity, the standard deviation
across cells and a manually assigned localization; the three stress groups also
release a fold change.

TWO DATASETS, because the table releases two measurements of different kinds:

- ``GfpAbundanceBreker2013Dataset``: one ``GfpFluorescenceAbundanceExperiment`` per
  (strain, column group) whose median is a number. 31,980 cells, 1,204 of them ``NA``,
  so 30,776 records. The released ``STD`` is stored as a sample SD over cells; the
  number of cells per strain is not released, so ``n_samples`` and the derived SE are
  typed gaps. A stress record also stores the released ``FoldChange`` beside its
  median (15,107 ratios, linear, over the ``Control`` group).
- ``ProteinLocalizationBreker2013Dataset``: one ``ProteinLocalizationExperiment`` per
  (strain, column group) whose localization cell is a call. 31,980 cells, 201 of them
  ``technical problem`` (the authors' statement that the well gave no observation), so
  31,779 records. ``below threshold`` and ``ambiguous`` are calls and are stored as
  released.

WHAT THE TABLE CARRIES THAT IS NOT A RECORD (each counted in the build ledger,
``preprocess/dropped_records.json``):

- 1,204 ``NA`` medians: no intensity was released (strains removed from the intensity
  analysis for the condition, bud-neck proteins, technical problems).
- 73 ``Control STD`` values whose ``Control Median`` is ``NA``: a spread with no
  intensity beside it states no measurement the abundance leaf can hold.
- 201 ``technical problem`` localization cells.
- the ``Description`` column: annotation text, not a measurement.

The three ``FoldChange`` columns ARE stored, on the stress record they sit beside
(``fold_change``): a ratio is released exactly where its stress median is. 14,923 of the
15,107 equal the stress median over the ``Control Median`` to the release's two
decimals, but 184 sit beside an ``NA`` ``Control Median`` (the denominator intensity
was withheld, not unmeasured), so the ratio is not recoverable from stored medians and
is stored as released.

Tables S2 to S7 restate subsets of Table S1 with analysis calls (significance against
the replicate noise model, a comparison with published mRNA data, Hartigan dip-test
p-values, lists of localization changes) and are not loaded here.

IDENTITY. Every strain is stored under the ORF and gene name the table prints; no
genome or synonym table is consulted. The genotype is one ``MarkedAllelePerturbation``
(GFP fused at the C terminus, HIS3-marked). The mCherry segmentation marker and the
SGA selection markers are common to every strain and are stated here and in
``BACKGROUND_CONSTRUCTS``, not repeated as per-record perturbations: the paper names
neither the mCherry source organism nor the final strain genotype, which the
gene-addition leaf would require.

REFERENCE. The paper's control for a fusion strain is the untagged wild type in the
same condition (86 wells per condition), and that autofluorescence value is not
released. No released number is a genotype control, so each record's reference is its
own measurement in its own environment (the ``PooledSortSeqExpression`` precedent of
Vaishnav 2022), on the S288C assembly.
"""

from __future__ import annotations

import json
import logging
import os
import os.path as osp
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

import openpyxl
from pydantic import BaseModel, ConfigDict
from tqdm import tqdm

from torchcell.data import (
    ExperimentDataset,
    Organism,
    check_manifest_pin,
    link_verified,
    post_process,
    verify_raw_files,
)
from torchcell.datamodels.compound_identity import resolved_compound
from torchcell.datamodels.media import SD, restated
from torchcell.datamodels.schema import (
    Concentration,
    ConcentrationUnit,
    Environment,
    EnvironmentPerturbationType,
    Experiment,
    ExperimentReference,
    FoldChangeScale,
    Genotype,
    GfpFluorescenceAbundanceExperiment,
    GfpFluorescenceAbundanceExperimentReference,
    GfpFluorescenceAbundancePhenotype,
    MarkedAllelePerturbation,
    Media,
    MediaComponentRole,
    ProteinLocalizationExperiment,
    ProteinLocalizationExperimentReference,
    ProteinLocalizationPhenotype,
    Publication,
    ReferenceGenome,
    ReporterReadout,
    SampleUnit,
    SmallMoleculePerturbation,
    Temperature,
    UncertaintyType,
)
from torchcell.datasets.dataset_registry import register_dataset
from torchcell.literature.manifest import Manifest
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

# --------------------------------------------------------------------------- #
# Provenance anchors
# --------------------------------------------------------------------------- #
CITATION_KEY = "brekerNovelSinglecellScreening2013"
DOI = "10.1083/jcb.201301120"
#: NCBI esearch on ``10.1083/jcb.201301120[doi]`` returns the single id 23509072
#: (2026-12-05).
PMID = "23509072"
RAW_DIR_REL = f"torchcell-raw/{CITATION_KEY}"
ABUNDANCE_ROOT_REL = "data/torchcell/gfp_abundance_breker2013"
LOCALIZATION_ROOT_REL = "data/torchcell/protein_localization_breker2013"

PAPER_MD = "paper.md"
PAPER_MD_SHA256 = "6e5873190d244850f55b3da16fa9bcd3daf02324b009cb393307ea498c375b91"


class RawFile(BaseModel):
    """One mirrored supplementary file: where it lives and what it must hash to."""

    model_config = ConfigDict(frozen=True)

    filename: str
    sha256: str
    bytes: int

    @property
    def raw_rel(self) -> str:
        """Path inside the raw mirror."""
        return f"si/{self.filename}"


#: Table S1 (PMC open-access object ``supp_jcb.201301120_JCB_201301120_TableS1.xlsx``).
TABLE_S1 = RawFile(
    filename="si7.xlsx",
    sha256="b7719e240e7bde35c6d85a5621275c2de1d65b96764fc9911f0fdf39c951363f",
    bytes=1359426,
)


def _paper(value: Any, quote: str, *, note: str | None = None) -> SourcedValue:
    """Bind a value to a verbatim quote in the sha256-pinned paper OCR mirror."""
    return SourcedValue(
        value=value,
        quote=quote,
        note=note,
        provenance=Provenance(
            source_uri=PAPER_MD,
            citation_key=CITATION_KEY,
            sha256=PAPER_MD_SHA256,
            method="MinerU OCR of the publisher PDF (torchcell-library mirror)",
            page="Results / Materials and methods",
        ),
    )


def _looked_in(page: str) -> Provenance:
    """Where a value was looked for and not found: the pinned paper OCR."""
    return Provenance(
        source_uri=PAPER_MD,
        citation_key=CITATION_KEY,
        sha256=PAPER_MD_SHA256,
        page=page,
    )


# --------------------------------------------------------------------------- #
# Sourced constants
# --------------------------------------------------------------------------- #
FUSION_SENTENCE = (
    "In this collection of strains, a GFP was integrated C-terminally into the genomic "
    "locus of each yeast ORF, maintaining the chromosomal context and preserving the "
    "natural promoter of each gene (Huh et al., 2003; Newman et al., 2006)."
)
TAG = _paper("GFP", FUSION_SENTENCE)
TERMINUS = _paper("C", FUSION_SENTENCE)
SGA_SENTENCE = (
    "TEF2prmCherry::URA3 integrated into the URA3 locus (plasmid for creation of the "
    "strain was a kind gift from D. Breslow, Stanford University, Stanford, CA; Breslow "
    "et al., 2008) against the GFP collection (::HIS3; the library was a kind gift "
    "from J. Weissman, University of California, San Francisco, San Francisco, CA; Huh "
    "et al., 2003)."
)
CASSETTE = _paper(
    "HIS3", SGA_SENTENCE, note="the collection's marker as the paper writes it"
)
COLLECTION = _paper("GFP collection (Huh et al., 2003)", SGA_SENTENCE)
BACKGROUND_CONSTRUCTS = _paper(
    "TEF2pr-mCherry::URA3 at the URA3 locus, in every strain",
    SGA_SENTENCE,
    note="the cytosolic segmentation marker crossed into the whole library by SGA; "
    "with the SGA selection markers it is common to all 5,330 strains and is not "
    "repeated as a per-record perturbation (module docstring, IDENTITY)",
)
N_STRAINS = _paper(
    5330,
    "The manipulated 5,330 strains were grown in 50 µl SD (0.67% yeast nitrogen base "
    "without amino acids [Conda Pronadisa] and 2% dextrose) containing the appropriate "
    "supplements for selection in 384-well plates",
)
SD_RECIPE = _paper(
    "SD",
    N_STRAINS.quote,
    note="0.67% yeast nitrogen base without amino acids (1.7 g/L base plus 5 g/L "
    "ammonium sulfate) and 2% dextrose: the shared SD composition. 'the appropriate "
    "supplements for selection' are not listed anywhere in the paper, so none is "
    "added to the composition",
)
GROWTH_SENTENCE = (
    "Plates were then transferred back to the incubator and were allowed to grow for "
    "3.5 h at 30°C to reach logarithmic growth phase, as was validated in preliminary "
    "calibration."
)
TEMPERATURE_C = _paper(
    30.0,
    GROWTH_SENTENCE,
    note="the growth temperature; imaging itself was at 24°C (IMAGING_TEMPERATURE_C)",
)
CONTROL_HOURS = _paper(
    3.5, GROWTH_SENTENCE, note="growth after back-dilution, before imaging"
)
IMAGING_TEMPERATURE_C = _paper(
    24.0,
    "Imaging of plates was performed in 384-well format using a 60× air lens (NA 0.9) "
    "in SD medium at 24°C with a cooled charge-coupled device camera (ORCA-ER; "
    "Hamamatsu).",
)
AEROBIC = _paper(
    "aerobic",
    "Liquid cultures were grown overnight in SD medium in a shaking incubator "
    "(LiCONiC Instruments) at 30°C.",
    note="shaken multiwell cultures in air; no oxygen limitation is described",
)
DTT_SENTENCE = (
    "For DTT treatment, cells grown overnight were back diluted into 2 mM DTT "
    "containing SD medium. After 3 h of incubation, plates were taken for microscopic "
    "imaging."
)
DTT_MM = _paper(2.0, DTT_SENTENCE)
DTT_HOURS = _paper(3.0, DTT_SENTENCE)
H2O2_MM = _paper(
    1.0,
    "was added at a final concentration of 1 mM. After 60 min of incubation, plates "
    "were taken for microscopic imaging.",
)
H2O2_HOURS = _paper(1.0, H2O2_MM.quote, note="60 min")
STARVATION_SENTENCE = (
    "For nitrogen starvation, cells were grown to early log phase and centrifuged "
    "mildly (1,000 g), then fresh SD (0.67% yeast nitrogen base without amino acids "
    "and without ammonium sulfate [Conda Pronadisa] and 2% dextrose) was added. After "
    "15 h of incubation, plates were taken to microscopy imaging."
)
STARVATION_MEDIUM = _paper(
    "SD without ammonium sulfate",
    STARVATION_SENTENCE,
    note="the sentence prints 0.67% for the base without ammonium sulfate, which is "
    "the weight of the base WITH it; the stored composition is SD's base and glucose "
    "with the nitrogen source removed",
)
STARVATION_HOURS = _paper(15.0, STARVATION_SENTENCE)
PER_CELL_MEAN = _paper(
    "per-cell mean GFP intensity",
    "The mean GFP intensity for each object (cell) of each strain was extracted to "
    "Excel files (Microsoft), allowing data processing for single-cell resolution from "
    "within a given population.",
)
MEDIAN_OVER_CELLS = _paper(
    "median over live cells",
    "The median GFP intensity for each strain was measured from the remaining objects "
    "for each strain under each condition after removing dead cells.",
)
BACKGROUND_CORRECTION = _paper(
    "rolling-ball background correction",
    "(b) Background correction using the rolling ball algorithm.",
)
ARBITRARY_UNITS = _paper(
    "arbitrary units",
    "median fluorescence values measured for each of the 5,330 strains of the yeast "
    "GFP library in two independent experiments in SD (a.u., arbitrary units)",
)
COMBINED_CONTROL = _paper(
    "Control = the two SD measurements combined",
    "Because we performed two independent measurements under reference conditions "
    "(SD), we combined scores from both measurements to get one median and standard "
    "deviation value for each strain under reference conditions (summarized in Table "
    "S1).",
    note="also sources the released spread as a standard deviation over the strain's "
    "cells (UncertaintyType.sample_sd, SampleUnit.cell); Table S1 heads it 'STD'",
)
MIN_OBJECTS = _paper(
    25,
    "(a) Strains in which <25 objects were detected.",
    note="the only statement of how many cells stand behind a released median: a "
    "floor, not a per-strain count, so n_samples is a typed gap",
)
MANUAL_LOCALIZATION = _paper(
    "manual assignment from images",
    "To analyze these images we have used an in-house script to browse manually and "
    "assign localization rapidly and efficiently.",
)
BELOW_THRESHOLD = _paper(
    "below threshold",
    "Strains below this cutoff are marked as “below threshold.”",
    note="median intensity not above the untagged strain's autofluorescence mean "
    "plus 2.58 SD in that condition; a released call, stored as released",
)
FOLD_CHANGE = _paper(
    "fold change = stress median / reference median",
    "For each stress condition, we calculated the ratio of median GFP intensity "
    "measured under stress to the median GFP intensity under reference conditions. "
    "Ratios are given in Table S1.",
    note="stored verbatim on the stress record (linear scale, denominator the "
    "'Control' column group); not recomputed, because 184 ratios stand beside an 'NA' "
    "Control Median",
)
AUTOFLUORESCENCE_CONTROL = _paper(
    86,
    "we screened 86 randomly placed wells containing a wildtype strain with no GFP "
    "tag in each measured condition.",
    note="the genotype control; its value is not released in any table",
)

#: Every quote this module binds, for the mirror audit in the tests.
SOURCED_VALUES: tuple[SourcedValue, ...] = (
    TAG,
    TERMINUS,
    CASSETTE,
    COLLECTION,
    BACKGROUND_CONSTRUCTS,
    N_STRAINS,
    SD_RECIPE,
    TEMPERATURE_C,
    CONTROL_HOURS,
    IMAGING_TEMPERATURE_C,
    AEROBIC,
    DTT_MM,
    DTT_HOURS,
    H2O2_MM,
    H2O2_HOURS,
    STARVATION_MEDIUM,
    STARVATION_HOURS,
    PER_CELL_MEAN,
    MEDIAN_OVER_CELLS,
    BACKGROUND_CORRECTION,
    ARBITRARY_UNITS,
    COMBINED_CONTROL,
    MIN_OBJECTS,
    MANUAL_LOCALIZATION,
    BELOW_THRESHOLD,
    FOLD_CHANGE,
    AUTOFLUORESCENCE_CONTROL,
)

FLUOROPHORE = "GFP"
INTENSITY_UNITS = (
    "arbitrary units (a.u.): the median, over the strain's live segmented cells, of "
    "each cell's mean GFP intensity after rolling-ball background correction (Olympus "
    "ScanR); the untagged strain's autofluorescence is not subtracted"
)
#: The denominator of every released ``FoldChange``: the ``Control`` column group.
FOLD_CHANGE_REFERENCE_BASIS = (
    "Control: the strain's median under reference conditions (SD), the two SD "
    "measurements combined"
)
_ORF_RE = re.compile(r"^Y[A-P][LR]\d{3}[WC](-[A-Z])?$")

# --------------------------------------------------------------------------- #
# The release: Table S1
# --------------------------------------------------------------------------- #
SHEET = "Sheet1"
HEADER_ROW = 4
FIRST_DATA_ROW = 5
#: The title cell as written, trailing space included.
TITLE_CELL = (
    "Supplementary Table SI: Intensity measurements and localization assignments "
)
NOT_AVAILABLE = "NA"
TECHNICAL_PROBLEM = "technical problem"
#: The fifteen terms the six localization columns are written in.
LOCALIZATION_TERMS: frozenset[str] = frozenset(
    {
        "ER",
        "ambiguous",
        "below threshold",
        "bud",
        "bud neck",
        "cell periphery",
        "cytosol",
        "mitochondria",
        "nuclear periphery",
        "nucleolus",
        "nucleus",
        "punctate",
        TECHNICAL_PROBLEM,
        "vacuole",
        "vacuole membrane",
    }
)
RELEASED_STRAINS = 5330


class ConditionSpec(BaseModel):
    """One column group of Table S1 and the culture it was measured in."""

    model_config = ConfigDict(frozen=True)

    label: str
    replicate_id: str | None
    has_fold_change: bool
    #: ``NA`` medians and ``technical problem`` calls the pinned file carries.
    na_medians: int
    technical_problems: int

    @property
    def columns(self) -> list[str]:
        """The group's column headers, in released order."""
        names = [f"{self.label} Median", f"{self.label} STD"]
        if self.has_fold_change:
            names.append(f"{self.label} FoldChange")
        return [*names, f"{self.label} Localization"]


CONTROL = ConditionSpec(
    label="Control",
    replicate_id=None,
    has_fold_change=False,
    na_medians=73,
    technical_problems=0,
)
REPEAT_1 = ConditionSpec(
    label="Repeat 1",
    replicate_id="Repeat 1",
    has_fold_change=False,
    na_medians=151,
    technical_problems=99,
)
REPEAT_2 = ConditionSpec(
    label="Repeat 2",
    replicate_id="Repeat 2",
    has_fold_change=False,
    na_medians=97,
    technical_problems=46,
)
DTT = ConditionSpec(
    label="DTT",
    replicate_id=None,
    has_fold_change=True,
    na_medians=262,
    technical_problems=22,
)
H2O2 = ConditionSpec(
    label="H2O2",
    replicate_id=None,
    has_fold_change=True,
    na_medians=229,
    technical_problems=16,
)
STARVATION = ConditionSpec(
    label="Starvation",
    replicate_id=None,
    has_fold_change=True,
    na_medians=392,
    technical_problems=18,
)
CONDITIONS: tuple[ConditionSpec, ...] = (
    CONTROL,
    REPEAT_1,
    REPEAT_2,
    DTT,
    H2O2,
    STARVATION,
)
#: ``Control STD`` cells that carry a number beside an ``NA`` ``Control Median``.
SD_WITHOUT_MEDIAN = 73
EXPECTED_HEADER: tuple[str, ...] = (
    "ORF",
    "Gene",
    *(name for spec in CONDITIONS for name in spec.columns),
    "Description",
)


class ConditionCells(BaseModel):
    """One strain's released cells in one column group, ``NA`` read as ``None``."""

    model_config = ConfigDict(frozen=True)

    median: float | None
    sd: float | None
    fold_change: float | None
    localization: str


class ReleaseRow(BaseModel):
    """One Table S1 row: the strain as released and its six column groups."""

    model_config = ConfigDict(frozen=True)

    orf: str
    gene: str
    cells: dict[str, ConditionCells]


def _number(value: Any, where: str) -> float | None:
    """A numeric cell as a float, ``NA`` as ``None``; anything else is refused."""
    if value == NOT_AVAILABLE:
        return None
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError(f"{where}: expected a number or 'NA', got {value!r}")
    return float(value)


def _text(value: Any, where: str) -> str:
    """A non-empty text cell exactly as written."""
    if not isinstance(value, str) or not value or value != value.strip():
        raise ValueError(f"{where}: expected unpadded text, got {value!r}")
    return value


def read_release(path: str | Path) -> list[ReleaseRow]:
    """Read Table S1 into one ``ReleaseRow`` per strain, refusing any other layout."""
    book = openpyxl.load_workbook(path, read_only=True, data_only=True)
    if book.sheetnames != [SHEET]:
        raise ValueError(f"expected the single sheet {SHEET!r}, got {book.sheetnames}")
    table = [list(row) for row in book[SHEET].iter_rows(values_only=True)]
    book.close()
    if table[2][0] != TITLE_CELL:
        raise ValueError(f"unexpected table title: {table[2][0]!r}")
    header = tuple(table[HEADER_ROW])
    if header != EXPECTED_HEADER:
        raise ValueError(f"unexpected Table S1 header: {header}")
    column = {name: index for index, name in enumerate(header)}
    rows: list[ReleaseRow] = []
    for number, cells in enumerate(table[FIRST_DATA_ROW:], start=FIRST_DATA_ROW + 1):
        orf = _text(cells[column["ORF"]], f"row {number} ORF")
        groups: dict[str, ConditionCells] = {}
        for spec in CONDITIONS:
            where = f"row {number} ({orf}) {spec.label}"
            fold_change = (
                _number(cells[column[f"{spec.label} FoldChange"]], where)
                if spec.has_fold_change
                else None
            )
            groups[spec.label] = ConditionCells(
                median=_number(cells[column[f"{spec.label} Median"]], where),
                sd=_number(cells[column[f"{spec.label} STD"]], where),
                fold_change=fold_change,
                localization=_text(cells[column[f"{spec.label} Localization"]], where),
            )
        rows.append(
            ReleaseRow(
                orf=orf,
                gene=_text(cells[column["Gene"]], f"row {number} Gene"),
                cells=groups,
            )
        )
    return rows


def localization_terms(cell: str) -> list[str]:
    """A localization cell's terms in released order (``nucleus,cytosol`` is two)."""
    return cell.split(",")


def check_release(rows: list[ReleaseRow]) -> None:
    """The pinned file's shape: strain count, ORF form, vocabulary and absences.

    Every count here is a property of the sha256-pinned bytes, so a mismatch means the
    reader changed, not the data. The ORF check is a format check on the file (all
    5,330 cells are ORF-shaped), never a lookup in an annotation.
    """
    if len(rows) != RELEASED_STRAINS:
        raise RuntimeError(f"Table S1 has {len(rows)} strains, not {RELEASED_STRAINS}")
    orfs = [row.orf for row in rows]
    if len(set(orfs)) != len(orfs):
        raise RuntimeError("Table S1 repeats an ORF")
    shapeless = [orf for orf in orfs if not _ORF_RE.match(orf)]
    if shapeless:
        raise RuntimeError(f"ORF cells that are not ORF-shaped: {shapeless[:5]}")
    sd_without_median = 0
    for spec in CONDITIONS:
        groups = [row.cells[spec.label] for row in rows]
        unknown = {
            term for cells in groups for term in localization_terms(cells.localization)
        } - LOCALIZATION_TERMS
        if unknown:
            raise RuntimeError(f"{spec.label}: unknown localization {sorted(unknown)}")
        na_medians = sum(cells.median is None for cells in groups)
        problems = sum(cells.localization == TECHNICAL_PROBLEM for cells in groups)
        if (na_medians, problems) != (spec.na_medians, spec.technical_problems):
            raise RuntimeError(
                f"{spec.label}: {na_medians} NA medians and {problems} technical "
                f"problems, expected {spec.na_medians} and {spec.technical_problems}"
            )
        if any(cells.median is not None and cells.sd is None for cells in groups):
            raise RuntimeError(f"{spec.label}: a median is released without its STD")
        if spec.has_fold_change and any(
            (cells.median is None) != (cells.fold_change is None) for cells in groups
        ):
            raise RuntimeError(f"{spec.label}: fold change and median disagree on NA")
        sd_without_median += sum(
            cells.median is None and cells.sd is not None for cells in groups
        )
    if sd_without_median != SD_WITHOUT_MEDIAN:
        raise RuntimeError(
            f"{sd_without_median} STD cells without a median, not {SD_WITHOUT_MEDIAN}"
        )


# --------------------------------------------------------------------------- #
# Schema objects
# --------------------------------------------------------------------------- #
BREKER_SD = restated(SD, SD_RECIPE)
BREKER_SD_NO_NITROGEN = Media(
    name="SD without ammonium sulfate (nitrogen starvation)",
    state="liquid",
    is_synthetic=True,
    base_medium="SD",
    components=[
        component
        for component in SD.components
        if component.role is not MediaComponentRole.nitrogen_source
    ],
    dropout_roles=[MediaComponentRole.nitrogen_source],
    provenance=[STARVATION_MEDIUM],
)
S288C_GENOME = ReferenceGenome(
    species="Saccharomyces cerevisiae",
    strain="S288C",
    assembly_set=SGD_S288C_R64,
    assembly_accession=SGD_S288C_R64_GENBANK_ACCESSION,
)


def _added(label: str, millimolar: float) -> SmallMoleculePerturbation:
    """One compound added to SD at a stated millimolar dose."""
    return SmallMoleculePerturbation(
        compound=resolved_compound(label),
        concentration=Concentration(
            value=millimolar, unit=ConcentrationUnit.millimolar
        ),
        solvent=None,
        provenance_gaps=[
            ProvenanceGap(
                field="solvent",
                reason=ProvenanceGapReason.not_reported_by_primary,
                looked_in=_looked_in("Materials and methods, Application of stress"),
                note="the stock's diluent is not named",
            )
        ],
    )


def environment(spec: ConditionSpec) -> Environment:
    """The culture a column group was imaged from: SD at 30 C, with its stress."""
    media = BREKER_SD
    perturbations: list[EnvironmentPerturbationType] = []
    duration = CONTROL_HOURS
    if spec.label == DTT.label:
        perturbations = [_added("dithiothreitol", DTT_MM.value)]
        duration = DTT_HOURS
    elif spec.label == H2O2.label:
        perturbations = [_added("hydrogen peroxide", H2O2_MM.value)]
        duration = H2O2_HOURS
    elif spec.label == STARVATION.label:
        media = BREKER_SD_NO_NITROGEN
        duration = STARVATION_HOURS
    return Environment(
        media=media,
        temperature=Temperature(value=TEMPERATURE_C.value),
        perturbations=perturbations,
        aerobicity=AEROBIC.value,
        duration_hours=duration.value,
    )


def genotype(row: ReleaseRow) -> Genotype:
    """The strain's one stated edit: GFP fused at the C terminus of the released ORF."""
    return Genotype(
        perturbations=[
            MarkedAllelePerturbation(
                systematic_gene_name=row.orf,
                perturbed_gene_name=row.gene,
                gene_namespace="scerevisiae_s288c_sgd_systematic",
                cassette=CASSETTE.value,
                tag=TAG.value,
                terminus=TERMINUS.value,
                allele_effect="not_stated",
                collection=COLLECTION.value,
            )
        ]
    )


def _cells_gap(field: str) -> ProvenanceGap:
    """The number of cells behind a released median is not released."""
    return ProvenanceGap(
        field=field,
        reason=ProvenanceGapReason.not_reported_by_primary,
        looked_in=_looked_in("Materials and methods, Data processing; Table S1"),
        note="the spread is a standard deviation over the strain's cells and Table S1 "
        "has no cell-count column; the paper states only a floor of 25 objects",
    )


def abundance_phenotype(
    row: ReleaseRow, spec: ConditionSpec
) -> GfpFluorescenceAbundancePhenotype | None:
    """The group's median, STD and fold change as released; ``None`` on an ``NA`` median."""
    cells = row.cells[spec.label]
    if cells.median is None:
        return None
    released_ratio = cells.fold_change is not None
    return GfpFluorescenceAbundancePhenotype(
        fluorescence_intensity=cells.median,
        fluorescence_intensity_uncertainty=cells.sd,
        fluorescence_intensity_uncertainty_type=UncertaintyType.sample_sd,
        sample_unit=SampleUnit.cell,
        tagged_protein=row.orf,
        fluorophore=FLUOROPHORE,
        readout=ReporterReadout.microscopy_fluorescence,
        intensity_units=INTENSITY_UNITS,
        replicate_id=spec.replicate_id,
        fold_change=cells.fold_change,
        fold_change_scale=FoldChangeScale.linear if released_ratio else None,
        fold_change_reference_basis=(
            FOLD_CHANGE_REFERENCE_BASIS if released_ratio else None
        ),
        provenance_gaps=[
            _cells_gap("n_samples"),
            _cells_gap("fluorescence_intensity_se"),
        ],
    )


def localization_phenotype(
    row: ReleaseRow, spec: ConditionSpec
) -> ProteinLocalizationPhenotype | None:
    """The group's localization call, or ``None`` for a ``technical problem`` cell."""
    cell = row.cells[spec.label].localization
    if cell == TECHNICAL_PROBLEM:
        return None
    return ProteinLocalizationPhenotype(
        localization=localization_terms(cell),
        tagged_protein=row.orf,
        fluorophore=FLUOROPHORE,
        readout=ReporterReadout.microscopy_fluorescence,
        assignment_method=MANUAL_LOCALIZATION.value,
        replicate_id=spec.replicate_id,
    )


# --------------------------------------------------------------------------- #
# Raw mirror
# --------------------------------------------------------------------------- #
def _data_root() -> str:
    """``DATA_ROOT`` from the environment (the mirrors and the build tree live there)."""
    return os.environ["DATA_ROOT"]


def raw_mirror_dir(data_root: str | None = None) -> Path:
    """``$DATA_ROOT/torchcell-raw/brekerNovelSinglecellScreening2013``."""
    return Path(data_root or _data_root()) / RAW_DIR_REL


def load_manifest(data_root: str | None = None) -> Manifest:
    """Read the raw mirror's ``manifest.json`` (the retrieval record)."""
    path = raw_mirror_dir(data_root) / "manifest.json"
    if not path.exists():
        raise RuntimeError(f"raw mirror manifest missing: {path}")
    return Manifest.model_validate_json(path.read_text())


def manifest_sha256(manifest: Manifest, relpath: str) -> str:
    """The recorded sha256 of one mirror file."""
    for record in manifest.files:
        if record.path == relpath:
            return record.sha256
    raise KeyError(f"{relpath} is not in the raw-mirror manifest")


# --------------------------------------------------------------------------- #
# Ledger
# --------------------------------------------------------------------------- #
class HeldOutRule(BaseModel):
    """Released cells that are not a record of this store, with the reason and count."""

    rule: str
    description: str
    n_cells: int


class DropLog(BaseModel):
    """The build's accounting: every released cell is a record or named by a rule."""

    dataset: str
    source_records: int
    kept_records: int
    dropped_records: int
    rules: list[HeldOutRule]


def _ledger(dataset: str, source: int, kept: int, rules: list[HeldOutRule]) -> DropLog:
    """The ledger, refusing a build whose rules do not account for the difference."""
    ledger = DropLog(
        dataset=dataset,
        source_records=source,
        kept_records=kept,
        dropped_records=source - kept,
        rules=rules,
    )
    if ledger.dropped_records != rules[0].n_cells:
        raise RuntimeError(
            f"{dataset}: {ledger.dropped_records} released cells have no record but "
            f"rule {rules[0].rule!r} names {rules[0].n_cells}"
        )
    return ledger


# --------------------------------------------------------------------------- #
# Datasets
# --------------------------------------------------------------------------- #
class _Breker2013Base(ExperimentDataset):
    """Shared retrieval and build loop of the two Table S1 stores."""

    def __init__(
        self,
        root: str,
        io_workers: int = 0,
        transform: Callable[..., Any] | None = None,
        pre_transform: Callable[..., Any] | None = None,
        **kwargs: Any,
    ) -> None:
        """Initialize the dataset (no genome: every strain is stored as released)."""
        super().__init__(root, io_workers, transform, pre_transform, **kwargs)

    @property
    def raw_file_names(self) -> list[str]:
        """Table S1 under its mirror file name."""
        return [TABLE_S1.filename]

    def download(self) -> None:
        """Link Table S1 into ``raw/`` after verifying it against its pin.

        The pin is canonical; the manifest is the retrieval record and must carry the
        same digest, else ``ManifestPinMismatchError`` names both.
        """
        data_root = _data_root()
        manifest = load_manifest(data_root)
        check_manifest_pin(
            TABLE_S1.raw_rel,
            manifest_sha256(manifest, TABLE_S1.raw_rel),
            TABLE_S1.sha256,
        )
        src = raw_mirror_dir(data_root) / TABLE_S1.raw_rel
        if not src.exists():
            raise RuntimeError(f"required raw artifact missing from mirror: {src}")
        os.makedirs(self.raw_dir, exist_ok=True)
        link_verified(src, osp.join(self.raw_dir, TABLE_S1.filename), TABLE_S1.sha256)
        log.info("Breker 2013 Table S1 linked into %s (sha256 verified)", self.raw_dir)

    # ---- the file boundary (tests stub this) ------------------------------------- #
    def _read_release(self) -> list[ReleaseRow]:
        return read_release(osp.join(self.raw_dir, TABLE_S1.filename))

    # ---- what differs between the two stores ------------------------------------- #
    def _record(
        self, row: ReleaseRow, spec: ConditionSpec, culture: Environment
    ) -> tuple[Experiment, ExperimentReference] | None:
        raise NotImplementedError

    def _held_out(self, rows: list[ReleaseRow]) -> list[HeldOutRule]:
        raise NotImplementedError

    # ---- build ------------------------------------------------------------------- #
    @post_process
    def process(self) -> None:
        """One record per (strain, column group) that releases a value; LMDB + ledger."""
        verify_raw_files(self.raw_dir, {TABLE_S1.filename: TABLE_S1.sha256})
        rows = self._read_release()
        check_release(rows)
        publication = Publication(
            pubmed_id=PMID,
            pubmed_url=f"https://pubmed.ncbi.nlm.nih.gov/{PMID}/",
            doi=DOI,
            doi_url=f"https://doi.org/{DOI}",
        )
        cultures = {spec.label: environment(spec) for spec in CONDITIONS}

        os.makedirs(self.preprocess_dir, exist_ok=True)
        os.makedirs(self.processed_dir, exist_ok=True)
        env, interned_env = self._open_write_lmdb(osp.join(self.processed_dir, "lmdb"))
        idx = 0
        with env.begin(write=True) as txn, interned_env.begin(write=True) as itxn:
            for row in tqdm(rows, desc=self.name):
                for spec in CONDITIONS:
                    record = self._record(row, spec, cultures[spec.label])
                    if record is None:
                        continue
                    experiment, reference = record
                    txn.put(
                        f"{idx}".encode(),
                        self._intern_record(experiment, reference, publication, itxn),
                    )
                    idx += 1
        env.close()
        interned_env.close()

        ledger = _ledger(
            self.name, len(rows) * len(CONDITIONS), idx, self._held_out(rows)
        )
        with open(osp.join(self.preprocess_dir, "dropped_records.json"), "w") as handle:
            handle.write(ledger.model_dump_json(indent=2))
        log.info(
            "%s: wrote %d records from %d released cells", self.name, idx, len(rows) * 6
        )

    def preprocess_raw(self, df: Any, preprocess: dict[str, Any] | None = None) -> Any:
        """Preprocessing is handled inside process() for this dataset."""
        return df

    def create_experiment(self) -> None:
        """Experiment construction is handled inline in process() for this dataset."""
        raise NotImplementedError


@register_dataset
class GfpAbundanceBreker2013Dataset(_Breker2013Base):
    """Breker 2013 Table S1 medians: GFP-fusion strain x condition -> intensity."""

    organism = Organism.scerevisiae

    def __init__(
        self,
        root: str = "data/torchcell/gfp_abundance_breker2013",
        io_workers: int = 0,
        transform: Callable[..., Any] | None = None,
        pre_transform: Callable[..., Any] | None = None,
        **kwargs: Any,
    ) -> None:
        """Initialize the dataset (no genome: every strain is stored as released)."""
        super().__init__(root, io_workers, transform, pre_transform, **kwargs)

    @property
    def experiment_class(self) -> type[Experiment]:
        """Experiment schema class produced by this dataset."""
        return GfpFluorescenceAbundanceExperiment

    @property
    def reference_class(self) -> type[ExperimentReference]:
        """Experiment-reference schema class produced by this dataset."""
        return GfpFluorescenceAbundanceExperimentReference

    def _record(
        self, row: ReleaseRow, spec: ConditionSpec, culture: Environment
    ) -> tuple[Experiment, ExperimentReference] | None:
        """The group's intensity record, with itself as its reference (no control)."""
        phenotype = abundance_phenotype(row, spec)
        if phenotype is None:
            return None
        experiment = GfpFluorescenceAbundanceExperiment(
            dataset_name=self.name,
            genotype=genotype(row),
            environment=culture,
            phenotype=phenotype,
        )
        reference = GfpFluorescenceAbundanceExperimentReference(
            dataset_name=self.name,
            genome_reference=S288C_GENOME,
            environment_reference=culture,
            phenotype_reference=phenotype,
        )
        return experiment, reference

    def _held_out(self, rows: list[ReleaseRow]) -> list[HeldOutRule]:
        """The ``NA`` medians (the difference), then the spreads that stand beside them."""
        groups = [row.cells[spec.label] for row in rows for spec in CONDITIONS]
        return [
            HeldOutRule(
                rule="median_not_released",
                description="the median cell is 'NA': no intensity was released for "
                "the strain in this column group",
                n_cells=sum(cells.median is None for cells in groups),
            ),
            HeldOutRule(
                rule="sd_without_median",
                description="a 'Control STD' number beside an 'NA' 'Control Median'; "
                "a spread with no intensity is not a measurement the leaf can state "
                "(these cells are among the NA medians above)",
                n_cells=sum(
                    cells.median is None and cells.sd is not None for cells in groups
                ),
            ),
        ]


@register_dataset
class ProteinLocalizationBreker2013Dataset(_Breker2013Base):
    """Breker 2013 Table S1 calls: GFP-fusion strain x condition -> localization."""

    organism = Organism.scerevisiae

    def __init__(
        self,
        root: str = "data/torchcell/protein_localization_breker2013",
        io_workers: int = 0,
        transform: Callable[..., Any] | None = None,
        pre_transform: Callable[..., Any] | None = None,
        **kwargs: Any,
    ) -> None:
        """Initialize the dataset (no genome: every strain is stored as released)."""
        super().__init__(root, io_workers, transform, pre_transform, **kwargs)

    @property
    def experiment_class(self) -> type[Experiment]:
        """Experiment schema class produced by this dataset."""
        return ProteinLocalizationExperiment

    @property
    def reference_class(self) -> type[ExperimentReference]:
        """Experiment-reference schema class produced by this dataset."""
        return ProteinLocalizationExperimentReference

    def _record(
        self, row: ReleaseRow, spec: ConditionSpec, culture: Environment
    ) -> tuple[Experiment, ExperimentReference] | None:
        """The group's localization record, with itself as its reference."""
        phenotype = localization_phenotype(row, spec)
        if phenotype is None:
            return None
        experiment = ProteinLocalizationExperiment(
            dataset_name=self.name,
            genotype=genotype(row),
            environment=culture,
            phenotype=phenotype,
        )
        reference = ProteinLocalizationExperimentReference(
            dataset_name=self.name,
            genome_reference=S288C_GENOME,
            environment_reference=culture,
            phenotype_reference=phenotype,
        )
        return experiment, reference

    def _held_out(self, rows: list[ReleaseRow]) -> list[HeldOutRule]:
        """The ``technical problem`` cells: the authors' statement of no observation."""
        return [
            HeldOutRule(
                rule="technical_problem",
                description="the localization cell reads 'technical problem': the "
                "well gave no observation, so there is no call to store",
                n_cells=sum(
                    row.cells[spec.label].localization == TECHNICAL_PROBLEM
                    for row in rows
                    for spec in CONDITIONS
                ),
            )
        ]


# --------------------------------------------------------------------------- #
# Verification
# --------------------------------------------------------------------------- #
def _canonical(node: Any) -> str:
    """A deterministic string of a dumped sub-object, enums read as their values."""
    return json.dumps(
        node, sort_keys=True, default=lambda value: getattr(value, "value", value)
    )


def _condition_index() -> dict[tuple[str, str | None], str]:
    """(dumped environment, replicate id) -> the Table S1 column group it is."""
    return {
        (_canonical(environment(spec).model_dump()), spec.replicate_id): spec.label
        for spec in CONDITIONS
    }


def record_key(
    record: dict[str, Any], conditions: dict[tuple[str, str | None], str]
) -> tuple[str, str]:
    """(released ORF, column group) of one stored record.

    The column group is read back from what the record states (its environment and its
    replicate label), so the key is recovered from the store alone and a record whose
    culture is none of the six groups raises instead of matching one.
    """
    experiment = record["experiment"]
    phenotype = experiment["phenotype"]
    condition = (_canonical(experiment["environment"]), phenotype["replicate_id"])
    return str(phenotype["tagged_protein"]), conditions[condition]


def released_abundance(rows: list[ReleaseRow]) -> dict[tuple[str, str], dict[str, Any]]:
    """Every released median with its STD and fold change, keyed by (ORF, group)."""
    return {
        (row.orf, spec.label): {
            "fluorescence_intensity": row.cells[spec.label].median,
            "fluorescence_intensity_uncertainty": row.cells[spec.label].sd,
            "fold_change": row.cells[spec.label].fold_change,
        }
        for row in rows
        for spec in CONDITIONS
        if row.cells[spec.label].median is not None
    }


def released_localization(
    rows: list[ReleaseRow],
) -> dict[tuple[str, str], dict[str, Any]]:
    """Every released localization call as its terms, keyed by (ORF, column group)."""
    return {
        (row.orf, spec.label): {
            "localization": localization_terms(row.cells[spec.label].localization)
        }
        for row in rows
        for spec in CONDITIONS
        if row.cells[spec.label].localization != TECHNICAL_PROBLEM
    }


def verify_build(dataset_root: str, *, data_root: str | None = None) -> Any:
    """L0-L4 report for one built Breker 2013 store, chosen by the root's basename.

    Both stores of this module reach this entry point, so the store is picked from the
    root and a root that is neither store is refused before any record is read.
    """
    from torchcell.verification.runners import verify_fusion_fluorescence_dataset

    name = osp.basename(osp.normpath(dataset_root))
    stores = {osp.basename(ABUNDANCE_ROOT_REL), osp.basename(LOCALIZATION_ROOT_REL)}
    if name not in stores:
        raise ValueError(
            f"{dataset_root}: {name} is not a Breker 2013 store ({sorted(stores)})"
        )
    return verify_fusion_fluorescence_dataset(
        name, data_root or _data_root(), abs_root=dataset_root
    )


def main() -> None:
    """Build/load both datasets for interactive debugging."""
    from dotenv import load_dotenv

    load_dotenv()
    data_root = os.environ["DATA_ROOT"]
    for cls, rel in (
        (GfpAbundanceBreker2013Dataset, ABUNDANCE_ROOT_REL),
        (ProteinLocalizationBreker2013Dataset, LOCALIZATION_ROOT_REL),
    ):
        dataset = cls(root=osp.join(data_root, rel))
        print(f"{cls.__name__}: len = {len(dataset)}")
        print(dataset[0])


if __name__ == "__main__":
    main()
