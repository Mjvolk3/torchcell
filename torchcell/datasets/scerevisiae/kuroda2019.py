# torchcell/datasets/scerevisiae/kuroda2019
# [[torchcell.datasets.scerevisiae.kuroda2019]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/datasets/scerevisiae/kuroda2019
# Test file: tests/torchcell/datasets/scerevisiae/test_kuroda2019.py
r"""Kuroda 2019 isobutanol tolerance screen of the BY4741 deletion collection.

Kuroda, Hammer, Watanabe, Montano Lopez, Fink, Stephanopoulos, Ueda & Avalos 2019
(Cell Syst 9:534-547.e5, doi:10.1016/j.cels.2019.10.006) grew each strain of the
Euroscarf BY4741 non-essential deletion collection for 24 h in static 96-well cultures
of in-house SC medium with and without 1.4% (v/v) isobutanol, read OD600 and defined a
TOLERANCE FACTOR = (OD600 with isobutanol) / (OD600 without isobutanol). Strains under
0.2 or over 0.8 went to a second screen at other isobutanol concentrations and in
ethanol.

WHAT THE RELEASE CARRIES, and where each cell is stored:

- Table S2 (``si/si2.xlsx`` in the raw mirror, sheet ``1st screen``): 4,451 rows in five
  side-by-side blocks, ``Sensitive`` (1,025), ``Normal`` (2,684), ``Tolerant`` (517),
  ``BY4741/WT`` (1) and ``N.D.`` (224). Every block releases OD600 at 0% and at 1.4%
  isobutanol; all but ``N.D.`` also release the tolerance factor. 4,227 x 3 + 224 x 2 =
  13,129 cells.
- Table S1 (the MinerU OCR ``si/si1.md`` of the supplemental PDF): the wild type's
  tolerance factor at five isobutanol concentrations and in 8% ethanol, 6 cells.
- Table S3 (same OCR): 164 strains x (0.6% isobutanol, 1.2% isobutanol, 8% ethanol),
  492 cells. Table S4: 36 strains x (1.5% isobutanol, 1.6% isobutanol, 9% ethanol),
  108 cells.

TWO DATASET CLASSES, because a ratio and an absolute absorbance are different readouts
with different references (``RATIO_MEASUREMENT_TYPES`` vs ``ABSOLUTE_MEASUREMENT_TYPES``):

- ``ToleranceFactorKuroda2019Dataset``: one record per released tolerance factor,
  ``MeasurementType.condition_growth_ratio`` (the SAME strain's growth with the alcohol
  over its growth without). 4,227 (Table S2) + 6 (S1) + 492 (S3) + 108 (S4) = 4,833
  records. Reference = 1.0, the same strain in SC without the alcohol, by construction.
- ``OpticalDensityKuroda2019Dataset``: one record per released OD600 cell of Table S2,
  ``MeasurementType.optical_density``. 4,451 x 2 = 8,902 records. Reference = the
  ``BY4741/WT`` row's OD600 in the same condition.

Together 13,735 records, one per released cell. Nothing is filtered, collapsed or
deduplicated.

RECORD FIELDS.

- GENOTYPE, AS RELEASED. No genome is consulted. Table S2 names a strain by one ORF
  cell and 26 of its 4,450 strain rows carry a name that is not a systematic name
  (``YMROB4W``, ``VER093C-A``, ``YJR044C6``, ``YJR033c``; the release itself writes
  them that way). A well-formed ORF is a ``BarcodedKanMxDeletionPerturbation``
  (collection Euroscarf, cassette kanMX4 from Table S9); any other cell is stored
  verbatim on a ``ReleasedIdentifierPerturbation`` of kind ``deletion``. 45 ORF cells
  occur twice in Table S2 (two rows with different readings); both rows are stored, and
  ``replicate_id`` (the row's block and spreadsheet row, ``Sensitive!107``) keeps them
  apart and pairs a row's three cells across the two classes. Tables S3 and S4 give a
  systematic and a common name; a common-name cell of ``-`` means none and the ORF is
  repeated. The ``BY4741/WT`` row and the Table S1 rows are the wild type: a genotype
  with no perturbation.
- ENVIRONMENT: a ``CultureEnvironment`` in the shared ``media.SC`` restated with this
  paper's sentence (in-house SC, 2% glucose; Table S8 prints the in-house recipe in
  mg/L, which the shared object's components do not carry and the restatement notes),
  30 C, static sealed 96-well culture of 200 uL, 24 h, from a 24 h static SC
  pre-culture. The alcohol is one ``SmallMoleculePerturbation``: isobutanol in percent
  v/v (the paper's stated basis) or ethanol in basis-free percent (the paper gives no
  basis for ethanol). The Methods describe the protocol once, for the initial screen,
  and say only that the second screen used other concentrations; the same protocol is
  stored for both.
- PHENOTYPE: ``assay_type=liquid_od_growth``. ``screen_id`` names the table a cell came
  from, which keeps the wild type's 1.4% factor of Table S1 (0.38) and of Table S2
  (0.3761...) as the two released cells they are. ``category`` is Table S2's block for
  the strain, on the tolerance-factor record and on the 1.4% OD600 record:
  ``Sensitive`` / ``Normal`` / ``Tolerant`` / ``N.D.`` mapped to ``sensitive`` /
  ``no_change`` / ``resistant`` / ``not_determined``. A Table S2 cell is one well
  (``n_samples=1``); Tables S3 and S4 follow a second screen the Methods give ``n = 3``
  for, without naming the statistic; Table S1 states no count (a typed gap). Tables S3
  and S4 mark their hypersensitive and hypertolerant strains by gray shading, which the
  OCR does not carry and the rule (stated in the captions) reproduces; it is checked,
  not stored.

NOT STORED, AND WHY. Table S6 (``si/si3.xlsx``) releases RNA-seq of wild type and gln3
deletion with and without 1.3% isobutanol: 8 samples (2 strains x 2 conditions x 2
replicates) x 6,532 genes, as FPKM + 1 with Cuffdiff contrasts. The served RNA-seq leaf
(``RNASeqExpressionPhenotype``) stores TPM, a different quantity, so these 8 sample
records need a schema decision and are held out of this loader; the count is stated in
the stage result and in the ledger this build writes.

DATA SOURCE: ``$DATA_ROOT/torchcell-raw/kurodaCriticalRolesPentose2019/si/si2.xlsx``
(publisher mmc2.xlsx) and ``$DATA_ROOT/torchcell-library/<key>/si/si1.md`` (MinerU OCR
of the publisher mmc1.pdf); both are sha256-pinned here and verified at build time.
"""

from __future__ import annotations

import json
import logging
import os
import os.path as osp
import re
from collections import Counter
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any, Literal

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
from torchcell.datamodels.media import SC, restated
from torchcell.datamodels.schema import (
    AssayType,
    BackgroundAllele,
    BarcodedKanMxDeletionPerturbation,
    Concentration,
    ConcentrationUnit,
    CultureEnvironment,
    CultureFormat,
    EndpointRule,
    EnvironmentPerturbationType,
    EnvironmentResponsePhenotype,
    EukaryoticStrainBackground,
    Experiment,
    ExperimentReference,
    Genotype,
    MatingType,
    MeasurementType,
    PreCulture,
    PreCultureSource,
    Publication,
    ReleasedIdentifierPerturbation,
    ReleasedKind,
    ResponseCategory,
    SampleUnit,
    SmallMoleculePerturbation,
    StrainEnvironmentResponseExperiment,
    StrainEnvironmentResponseExperimentReference,
    StrainReferenceGenome,
    Temperature,
)
from torchcell.datamodels.strain_background import (
    BRACHMANN_1998,
    GIAEVER_2002,
    STANDARD_BY_GENOTYPES,
    pending_source_review,
    standard_allele,
)
from torchcell.datasets.dataset_registry import register_dataset
from torchcell.sequence.genome.registry import (
    SGD_S288C_R64,
    SGD_S288C_R64_GENBANK_ACCESSION,
)
from torchcell.verification.report import Level, LevelResult, Provenance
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
CITATION_KEY = "kurodaCriticalRolesPentose2019"
DOI = "10.1016/j.cels.2019.10.006"
TITLE = (
    "Critical Roles of the Pentose Phosphate Pathway and GLN3 in Isobutanol-Specific "
    "Tolerance in Yeast"
)
RAW_DIR_REL = f"torchcell-raw/{CITATION_KEY}"
LIBRARY_DIR_REL = f"torchcell-library/{CITATION_KEY}"
TOLERANCE_ROOT_REL = "data/torchcell/tolerance_factor_kuroda2019"
OD_ROOT_REL = "data/torchcell/optical_density_kuroda2019"

PAPER_MD = "paper.md"
PAPER_MD_SHA256 = "e307a7a3e2b69a99b5875d463ce5133c50d9a1bd73c005310e3c209e0192c5a0"
SI1_MD = "si/si1.md"


class RawFile(BaseModel):
    """One pinned source file: its name in ``raw/``, where it lives, what it hashes to."""

    model_config = ConfigDict(frozen=True)

    filename: str
    mirror_rel: str
    sha256: str
    bytes: int


#: Table S2, the publisher's mmc2.xlsx, in the raw mirror.
TABLE_S2 = RawFile(
    filename="si2.xlsx",
    mirror_rel=f"{RAW_DIR_REL}/si/si2.xlsx",
    sha256="7ae9774ac16bfd7b26c60b93974772ea1ad4c3f50f8e29d712be54e823852915",
    bytes=246902,
)
#: The MinerU OCR of the publisher's mmc1.pdf (Tables S1, S3, S4, S8, S9), in the
#: literature mirror. PDF text is read from the pinned OCR, never from the PDF.
SI1_OCR = RawFile(
    filename="si1.md",
    mirror_rel=f"{LIBRARY_DIR_REL}/{SI1_MD}",
    sha256="8f16d0bb7137839381c41d2b031839dd19b76768a2f6e6212bdd7bfeb7f85d1f",
    bytes=30097,
)

#: What the release carries that this loader does not store (see the module docstring).
HELD_OUT_RNASEQ_SAMPLES = 8
HELD_OUT_NOTE = (
    "Table S6 (si/si3.xlsx): RNA-seq of wild type and gln3 deletion with and without "
    "1.3% isobutanol, 8 samples (2 strains x 2 conditions x 2 replicates) x 6,532 "
    "genes, released as FPKM + 1 with Cuffdiff contrasts; RNASeqExpressionPhenotype "
    "stores TPM, so storing these needs a schema decision"
)


def _sourced(
    value: Any, quote: str, uri: str, sha256: str, note: str | None
) -> SourcedValue:
    return SourcedValue(
        value=value,
        quote=quote,
        note=note,
        provenance=Provenance(
            source_uri=uri,
            citation_key=CITATION_KEY,
            sha256=sha256,
            method="MinerU OCR of the publisher PDF (torchcell-library mirror)",
        ),
    )


def _paper(value: Any, quote: str, *, note: str | None = None) -> SourcedValue:
    """Bind a value to a verbatim quote in the sha256-pinned paper OCR."""
    return _sourced(value, quote, PAPER_MD, PAPER_MD_SHA256, note)


def _si(value: Any, quote: str, *, note: str | None = None) -> SourcedValue:
    """Bind a value to a verbatim quote in the sha256-pinned supplemental OCR."""
    return _sourced(value, quote, SI1_MD, SI1_OCR.sha256, note)


# --------------------------------------------------------------------------- #
# Sourced constants
# --------------------------------------------------------------------------- #
#: The OCR writes the degree sign as the control character U+0001 ("30\x01C", kept in
#: the quotes because a quote is verbatim) and the micro sign of the Methods'
#: inoculation volumes as "m" ("5 mL ... 195 mL" in a 96-well plate).
OCR_GLYPHS = (
    "the OCR writes the degree sign as the control character U+0001 and the micro "
    "sign as 'm': the volumes are 5 uL into 195 uL, in the 96-well plates the "
    "pre-cultures were grown in at 200 uL"
)
COLLECTION = _paper(
    "Euroscarf",
    "Deletion mutants showing increased sensitivity or tolerance to isobutanol were "
    "isolated from the deletion collection of non-essential genes derived from the "
    "haploid BY4741 strain (Euroscarf, Frankfurt, Germany) (Winzeler et al., 1999)",
    note="the physical source of the strains, verbatim",
)
BY4741_GENOTYPE = _si(
    "BY4741",
    "| BY4741 | S288C MATa his3Δ1 leu2Δ0 met15Δ0 ura3Δ0 | Euroscarf: Y00000 |",
    note="Table S9: the background's mating type and four alleles",
)
CASSETTE = _si(
    "kanMX4",
    "| BY4741 gln3Δ | BY4741 gln3Δ::kanMX4 | Euroscarf: Y00173 |",
    note="Table S9 writes each Euroscarf deletion strain as <gene>Δ::kanMX4",
)
MEDIUM = _paper(
    "SC",
    "For all screens and analyses of alcohol tolerance, wild type and deletion strains "
    "were cultured in synthetic complete (SC) medium made inhouse (Table S8) at 30\x01C, "
    "and 2% glucose.",
    note="the shared SC object's composition (YNB, 20 amino acids, uracil, adenine, "
    "20 g/L glucose); Table S8 prints this paper's in-house amounts in mg/L, which "
    "the shared object's components do not carry. " + OCR_GLYPHS,
)
MEDIUM_RECIPE = _si(
    "Table S8, in-house column",
    "| Yeast nitrogen base without amino acids | 1700 | 1500 |",
    note="Table S8 lists 26 components with a commercial and an in-house column "
    "(mg/L); the screens used the in-house medium",
)
TEMPERATURE_C = _paper(30.0, MEDIUM.quote, note=OCR_GLYPHS)
PRECULTURE_SENTENCE = (
    "using a 96-pin replicator and pre-cultured at 30\x01C for 24 hrs without shaking"
)
PRECULTURE = _paper(PreCultureSource.timed_culture, PRECULTURE_SENTENCE)
PRECULTURE_HOURS = _paper(24.0, PRECULTURE_SENTENCE)
VESSEL = _paper(
    "96-well microplates (Falcon 353072)",
    "in 96-well microplates (Falcon 353072; Corning, NY, USA)",
)
INOCULATION_SENTENCE = (
    "For the initial screen, 5 mL of each pre-culture was inoculated into 195 mL of SC "
    "medium containing isobutanol at a final concentration of 1.4% (v/v) and SC medium "
    "without isobutanol."
)
WORKING_VOLUME_UL = _paper(
    200.0, INOCULATION_SENTENCE, note="5 uL + 195 uL. " + OCR_GLYPHS
)
ISOBUTANOL_PERCENT_V_V = _paper(1.4, INOCULATION_SENTENCE)
ONE_WELL_PER_CELL = _paper(
    1,
    INOCULATION_SENTENCE,
    note="each pre-culture went into one well with isobutanol and one without, so a "
    "Table S2 cell is one well; 45 ORF cells occur in two rows with different readings",
)
INCUBATION_SENTENCE = (
    "The microplates were sealed with aluminum foil tape (3M, MN, USA) to minimize "
    "evaporation and prevent contamination, and then incubated at 30\x01C for 24 hrs "
    "without shaking."
)
DURATION_HOURS = _paper(24.0, INCUBATION_SENTENCE)
STATIC_CULTURE = _paper(0.0, INCUBATION_SENTENCE, note="'without shaking' = 0 rpm")
READER = _paper(
    "OD600, Tecan Safire 2",
    "of each well was measured with a Tecan Safire 2 microplate reader (Tecan)",
)
TOLERANCE_FACTOR = _paper(
    "(OD600 with isobutanol) / (OD600 without isobutanol)",
    "A tolerance factor was calculated using the following formula: tolerance factor",
    note="the formula follows the quoted words in LaTeX markup: (OD600 with "
    "isobutanol) / (OD600 without isobutanol) (Table S2)",
)
WILD_TYPE_FACTOR = _paper(
    0.38,
    "During the screens, the wild type BY4741 strain showed a tolerance factor of 0.38 "
    "in the presence of 1.4% (v/v) isobutanol (Tables S1 and S2).",
)
CALL_RULE = _paper(
    {"sensitive": 1025, "tolerant": 517},
    "Deletion strains with tolerance factors < 0.2 (1025 strains) or > 0.8 (517 "
    "strains) in 1.4% isobutanol were defined as isobutanol-sensitive or -tolerant, "
    "respectively, and underwent the second screen.",
)
SECOND_SENSITIVE = _paper(
    (1.2, 0.6),
    "To isolate the most sensitive deletion strains, the second screen utilized "
    "reduced isobutanol concentrations of 1.2% and 0.6%.",
)
SECOND_SENSITIVE_N = _paper(
    3,
    "The second screen was repeated for the 164 most sensitive strains identified "
    "under these conditions to confirm the sensitive phenotypes of these deletion "
    "strains (n = 3).",
    note="Table S3 gives one value per strain and condition and does not name the "
    "statistic over the three",
)
HYPERSENSITIVE_RULE = _paper(
    46,
    "After the second screen, the 46 deletion strains with tolerance factors < 0.5 in "
    "0.6% isobutanol or tolerance factors < 0.1 in 1.2% isobutanol were defined as "
    "hypersensitive.",
)
SECOND_TOLERANT = _paper(
    (1.5, 1.6),
    "To identify deletion strains hypertolerant to isobutanol, a second set of screens "
    "in media containing 1.5% or 1.6% (v/v) isobutanol was performed.",
)
WILD_TYPE_SECOND = _paper(
    {1.5: 0.19, 1.6: 0.11},
    "During these screens, the tolerance factor of the wild type BY4741 strain in the "
    "presence of 1.5% or 1.6% isobutanol was 0.19 or 0.11, respectively (Table S1).",
)
SECOND_TOLERANT_N = _paper(
    3,
    "The second screen was repeated for the 36 most tolerant strains identified under "
    "these conditions to confirm the tolerant phenotypes of these deletion strains "
    "(n = 3).",
    note="Table S4 gives one value per strain and condition and does not name the "
    "statistic over the three",
)
HYPERTOLERANT_RULE = _paper(
    6,
    "After the second screen, the 6 deletion mutants exhibiting tolerance factors > "
    "0.4 in 1.5% isobutanol were defined as isobutanol hypertolerant.",
)
ETHANOL_PERCENT = _paper(
    (8.0, 9.0),
    "we also measured the growth of these selected strains in media containing "
    "ethanol: 8% for sensitive strains or 9% for tolerant strains",
    note="no v/v or w/v basis is given for ethanol, so the dose is basis-free percent",
)
INDEPENDENT_EXPERIMENTS = _paper(
    SampleUnit.biological_replicate,
    "Error bars represent the SEM of three, four, or six independent experiments.",
    note="the paper's unit of replication",
)

SOURCED_VALUES: tuple[SourcedValue, ...] = (
    COLLECTION,
    BY4741_GENOTYPE,
    CASSETTE,
    MEDIUM,
    MEDIUM_RECIPE,
    TEMPERATURE_C,
    PRECULTURE,
    PRECULTURE_HOURS,
    VESSEL,
    WORKING_VOLUME_UL,
    ISOBUTANOL_PERCENT_V_V,
    ONE_WELL_PER_CELL,
    DURATION_HOURS,
    STATIC_CULTURE,
    READER,
    TOLERANCE_FACTOR,
    WILD_TYPE_FACTOR,
    CALL_RULE,
    SECOND_SENSITIVE,
    SECOND_SENSITIVE_N,
    HYPERSENSITIVE_RULE,
    SECOND_TOLERANT,
    WILD_TYPE_SECOND,
    SECOND_TOLERANT_N,
    HYPERTOLERANT_RULE,
    ETHANOL_PERCENT,
    INDEPENDENT_EXPERIMENTS,
)
"""Every module-level ``SourcedValue``; the test audits each quote against its mirror."""


# --------------------------------------------------------------------------- #
# Table S2 (the workbook)
# --------------------------------------------------------------------------- #
GroupKey = Literal["sensitive", "normal", "tolerant", "wild_type", "not_determined"]

SHEET_NAME = "1st screen"
GROUP_ROW = 2
THRESHOLD_ROW = 3
COLUMN_ROW = 4
FIRST_DATA_ROW = 5
OD_0_HEADER = "0% Isobutanol"
OD_14_HEADER = "1.4% Isobutanol"
FACTOR_HEADER = "Tolerance factor"
#: The note the release writes under its last ``N.D.`` row, in the name column.
ND_LEGEND = (
    "N.D. Tolerance factor was not determined for strains that grow to OD<0.5 without "
    "isobutanol"
)


class Block(BaseModel):
    """One of Table S2's five side-by-side blocks: its headers and its columns.

    ``name_col`` is None for the ``BY4741/WT`` block, whose one row has no name cell.
    """

    model_config = ConfigDict(frozen=True)

    key: GroupKey
    label: str
    threshold: str | None
    name_col: int | None
    value_col: int
    has_factor: bool

    @property
    def label_col(self) -> int:
        """The column the block's group label and threshold are written in."""
        return self.value_col if self.name_col is None else self.name_col

    @property
    def headers(self) -> tuple[str, ...]:
        """The block's column headers, from ``value_col`` on."""
        both = (OD_0_HEADER, OD_14_HEADER)
        return (*both, FACTOR_HEADER) if self.has_factor else both


BLOCKS: tuple[Block, ...] = (
    Block(
        key="sensitive",
        label="Sensitive",
        threshold="TF<0.2",
        name_col=0,
        value_col=1,
        has_factor=True,
    ),
    Block(
        key="normal",
        label="Normal",
        threshold="0.2≦TF≦0.8",
        name_col=5,
        value_col=6,
        has_factor=True,
    ),
    Block(
        key="tolerant",
        label="Tolerant",
        threshold="0.8<TF",
        name_col=10,
        value_col=11,
        has_factor=True,
    ),
    Block(
        key="wild_type",
        label="BY4741/WT",
        threshold=None,
        name_col=None,
        value_col=15,
        has_factor=True,
    ),
    Block(
        key="not_determined",
        label="N.D.",
        threshold="OD600(0%)<0.5",
        name_col=19,
        value_col=20,
        has_factor=False,
    ),
)
BLOCK_BY_KEY: dict[GroupKey, Block] = {block.key: block for block in BLOCKS}
N_COLUMNS = 22
#: Rows per block in the deposited workbook; ``CALL_RULE`` quotes two of them.
RELEASED_COUNTS: dict[GroupKey, int] = {
    "sensitive": 1025,
    "normal": 2684,
    "tolerant": 517,
    "wild_type": 1,
    "not_determined": 224,
}


class ScreenRow(BaseModel):
    """One Table S2 row of one block. ``orf`` is None for the wild type; the factor is
    None in the ``N.D.`` block, which releases none.
    """

    model_config = ConfigDict(frozen=True)

    group: GroupKey
    excel_row: int
    orf: str | None
    od_0: float
    od_14: float
    tolerance_factor: float | None

    @property
    def replicate_id(self) -> str | None:
        """The row's position in the release, ``<block label>!<spreadsheet row>``."""
        if self.orf is None:
            return None
        return f"{BLOCK_BY_KEY[self.group].label}!{self.excel_row}"


def _number(value: Any, where: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise RuntimeError(f"Table S2 {where}: {value!r} is not a number")
    return float(value)


def _check_header(rows: list[tuple[Any, ...]]) -> None:
    for block in BLOCKS:
        got = (
            rows[GROUP_ROW][block.label_col],
            rows[THRESHOLD_ROW][block.label_col],
            tuple(
                rows[COLUMN_ROW][block.value_col : block.value_col + len(block.headers)]
            ),
        )
        want = (block.label, block.threshold, block.headers)
        if got != want:
            raise RuntimeError(f"Table S2 {block.label} header is {got}, not {want}")


def read_screen(path: str | Path) -> list[ScreenRow]:
    """Every row of every block of Table S2, block by block, in spreadsheet order.

    Refuses a header that is not the deposited one, a named row with a non-numeric
    reading and a reading with no name. The ``N.D.`` legend under the last ``N.D.`` row
    is the one non-data cell of a name column.
    """
    workbook = openpyxl.load_workbook(path, read_only=True, data_only=True)
    if workbook.sheetnames != [SHEET_NAME]:
        raise RuntimeError(f"Table S2 sheets are {workbook.sheetnames}")
    rows = [
        (*row, *([None] * N_COLUMNS))[:N_COLUMNS]
        for row in workbook[SHEET_NAME].iter_rows(values_only=True)
    ]
    workbook.close()
    _check_header(rows)
    out: list[ScreenRow] = []
    for block in BLOCKS:
        width = len(block.headers)
        for index in range(FIRST_DATA_ROW, len(rows)):
            row = rows[index]
            cells = row[block.value_col : block.value_col + width]
            name = None if block.name_col is None else row[block.name_col]
            where = f"{block.label} row {index + 1}"
            empty = all(cell is None for cell in cells)
            if block.name_col is not None and (name is None or name == ND_LEGEND):
                if not empty:
                    raise RuntimeError(f"Table S2 {where}: a reading with no name")
                continue
            if block.name_col is None and empty:
                continue
            if block.name_col is not None and not isinstance(name, str):
                raise RuntimeError(f"Table S2 {where}: name {name!r} is not text")
            values = [_number(cell, where) for cell in cells]
            out.append(
                ScreenRow(
                    group=block.key,
                    excel_row=index + 1,
                    orf=name,
                    od_0=values[0],
                    od_14=values[1],
                    tolerance_factor=values[2] if block.has_factor else None,
                )
            )
    return out


def check_screen(
    rows: list[ScreenRow], counts: dict[GroupKey, int] | None = None
) -> None:
    """The release against its own rules: block sizes, each block's threshold, and the
    factor as the ratio of the row's two readings.
    """
    want = RELEASED_COUNTS if counts is None else counts
    got = Counter(row.group for row in rows)
    if dict(got) != {key: n for key, n in want.items() if n}:
        raise RuntimeError(f"Table S2 block sizes are {dict(got)}, not {want}")
    for row in rows:
        factor = row.tolerance_factor
        where = f"{row.group} row {row.excel_row}"
        if factor is None:
            if not row.od_0 < 0.5:
                raise RuntimeError(f"Table S2 {where}: N.D. with OD600(0%) >= 0.5")
            continue
        if abs(factor - row.od_14 / row.od_0) > 1e-9:
            raise RuntimeError(f"Table S2 {where}: factor is not OD(1.4%) / OD(0%)")
        inside = {
            "sensitive": factor < 0.2,
            "normal": 0.2 <= factor <= 0.8,
            "tolerant": factor > 0.8,
            "wild_type": True,
        }[row.group]
        if not inside:
            raise RuntimeError(
                f"Table S2 {where}: factor {factor} is outside its block"
            )


# --------------------------------------------------------------------------- #
# Tables S1, S3, S4 (the OCR of the supplemental PDF)
# --------------------------------------------------------------------------- #
#: Table headers exactly as the OCR writes them: it reads the caption font's capital T
#: as "7", the space as the control character U+0003, the percent sign as U+0008 and
#: EtOH as "Et2H".
S1_HEADER = "| Isobutanol (%) | Tolerance factors of the wild type BY4741 |"
S1_ETHANOL_ROW = ("Ethanol (%)", "Tolerance factors of the wild type BY4741")


def _second_screen_header(first: str, second: str, ethanol: str) -> str:
    cells = [
        "Systematic\x03name",
        "Common\x03name",
        *(
            f"7olerance\x03factor\x03in{dose}\x08\x03{what}"
            for dose, what in (
                (first, "isobutanol"),
                (second, "isobutanol"),
                (ethanol, "Et2H"),
            )
        ),
    ]
    return "| " + " | ".join(cells) + " |"


S3_HEADER = _second_screen_header("0.6", "1.2", "8")
S4_HEADER = _second_screen_header("1.5", "1.6", "9")
NO_COMMON_NAME = "-"
_PRINTED_FACTOR = re.compile(r"^\d+\.\d+$")


class WildTypeRow(BaseModel):
    """One Table S1 row: the wild type's tolerance factor at one alcohol dose."""

    model_config = ConfigDict(frozen=True)

    compound: Literal["isobutanol", "ethanol"]
    percent: float
    tolerance_factor: float


class SecondScreenRow(BaseModel):
    """One Table S3 or S4 row: a strain and its three tolerance factors, in column
    order. ``common_name`` is the cell as printed (``-`` where the table gives none).
    """

    model_config = ConfigDict(frozen=True)

    systematic_name: str
    common_name: str
    factors: tuple[float, float, float]


class SupplementTables(BaseModel):
    """Tables S1, S3 and S4 as the OCR carries them."""

    wild_type: list[WildTypeRow]
    sensitive: list[SecondScreenRow]
    tolerant: list[SecondScreenRow]


def _table_after(lines: list[str], header: str) -> list[tuple[str, ...]]:
    """The body rows of the one markdown table whose header line is ``header``."""
    starts = [i for i, line in enumerate(lines) if line.strip() == header]
    if len(starts) != 1:
        raise RuntimeError(f"{len(starts)} tables with header {header!r}, not 1")
    body: list[tuple[str, ...]] = []
    for line in lines[starts[0] + 2 :]:
        if not line.startswith("|"):
            break
        body.append(tuple(cell.strip() for cell in line.strip().strip("|").split("|")))
    return body


def _printed(cell: str, where: str) -> float:
    if not _PRINTED_FACTOR.match(cell):
        raise RuntimeError(f"{where}: {cell!r} is not a printed decimal")
    return float(cell)


def _second_screen(lines: list[str], header: str, table: str) -> list[SecondScreenRow]:
    out: list[SecondScreenRow] = []
    for cells in _table_after(lines, header):
        if len(cells) != 5:
            raise RuntimeError(f"{table}: a row of {len(cells)} cells, not 5")
        where = f"{table} {cells[0]}"
        out.append(
            SecondScreenRow(
                systematic_name=cells[0],
                common_name=cells[1],
                factors=(
                    _printed(cells[2], where),
                    _printed(cells[3], where),
                    _printed(cells[4], where),
                ),
            )
        )
    return out


def read_supplement(path: str | Path) -> SupplementTables:
    """Tables S1, S3 and S4 from the pinned OCR markdown of the supplemental PDF."""
    lines = Path(path).read_text(encoding="utf-8").split("\n")
    wild_type: list[WildTypeRow] = []
    compound: Literal["isobutanol", "ethanol"] = "isobutanol"
    for cells in _table_after(lines, S1_HEADER):
        if cells == S1_ETHANOL_ROW:
            compound = "ethanol"
            continue
        if len(cells) != 2:
            raise RuntimeError(f"Table S1: a row of {len(cells)} cells, not 2")
        wild_type.append(
            WildTypeRow(
                compound=compound,
                percent=_printed(cells[0], "Table S1"),
                tolerance_factor=_printed(cells[1], "Table S1"),
            )
        )
    return SupplementTables(
        wild_type=wild_type,
        sensitive=_second_screen(lines, S3_HEADER, "Table S3"),
        tolerant=_second_screen(lines, S4_HEADER, "Table S4"),
    )


def n_hypersensitive(rows: list[SecondScreenRow]) -> int:
    """Table S3 rows the caption's rule shades: TF < 0.5 in 0.6% or < 0.1 in 1.2%."""
    return sum(row.factors[0] < 0.5 or row.factors[1] < 0.1 for row in rows)


def n_hypertolerant(rows: list[SecondScreenRow]) -> int:
    """Table S4 rows the caption's rule shades: TF > 0.4 in 1.5% isobutanol."""
    return sum(row.factors[0] > 0.4 for row in rows)


#: Table S1 as the paper's own text gives it where it does (``WILD_TYPE_FACTOR``,
#: ``WILD_TYPE_SECOND``), which is what checks the OCR's digits.
S1_FROM_TEXT: dict[tuple[str, float], float] = {
    ("isobutanol", 1.4): WILD_TYPE_FACTOR.value,
    **{("isobutanol", dose): tf for dose, tf in WILD_TYPE_SECOND.value.items()},
}
S1_DOSES: tuple[tuple[str, float], ...] = (
    ("isobutanol", 0.6),
    ("isobutanol", 1.2),
    ("isobutanol", 1.4),
    ("isobutanol", 1.5),
    ("isobutanol", 1.6),
    ("ethanol", 8.0),
)


def check_supplement(tables: SupplementTables) -> None:
    """The OCR tables against what the paper says of them: 164 strains in ascending
    order of the 0.6% factor with 46 hypersensitive, 36 in descending order of the
    1.5% factor with 6 hypertolerant, and the wild-type factors the Methods quote.
    """
    doses = tuple((row.compound, row.percent) for row in tables.wild_type)
    if doses != S1_DOSES:
        raise RuntimeError(f"Table S1 doses are {doses}, not {S1_DOSES}")
    for row in tables.wild_type:
        want = S1_FROM_TEXT.get((row.compound, row.percent), row.tolerance_factor)
        if row.tolerance_factor != want:
            raise RuntimeError(
                f"Table S1 {row.percent}% {row.compound}: OCR {row.tolerance_factor}, "
                f"the Methods say {want}"
            )
    sensitive = [row.factors[0] for row in tables.sensitive]
    tolerant = [row.factors[0] for row in tables.tolerant]
    facts = {
        "Table S3 rows": (len(sensitive), 164),
        "Table S3 hypersensitive": (
            n_hypersensitive(tables.sensitive),
            HYPERSENSITIVE_RULE.value,
        ),
        "Table S3 ascending": (sensitive == sorted(sensitive), True),
        "Table S4 rows": (len(tolerant), 36),
        "Table S4 hypertolerant": (
            n_hypertolerant(tables.tolerant),
            HYPERTOLERANT_RULE.value,
        ),
        "Table S4 descending": (tolerant == sorted(tolerant, reverse=True), True),
    }
    wrong = {name: pair for name, pair in facts.items() if pair[0] != pair[1]}
    if wrong:
        raise RuntimeError(f"the OCR tables differ from the paper (got, want): {wrong}")


# --------------------------------------------------------------------------- #
# Conditions
# --------------------------------------------------------------------------- #
ConditionKey = Literal[
    "none",
    "isobutanol_0.6",
    "isobutanol_1.2",
    "isobutanol_1.4",
    "isobutanol_1.5",
    "isobutanol_1.6",
    "ethanol_8",
    "ethanol_9",
]


class ConditionSpec(BaseModel):
    """A released condition: the alcohol added to SC and its dose (none for 0%)."""

    model_config = ConfigDict(frozen=True)

    key: ConditionKey
    label: str
    compound_label: str | None
    dose: Concentration | None


def _isobutanol(key: ConditionKey, percent: float) -> ConditionSpec:
    return ConditionSpec(
        key=key,
        label=f"{percent}% isobutanol",
        compound_label="isobutanol",
        dose=Concentration(value=percent, unit=ConcentrationUnit.percent_v_v),
    )


def _ethanol(key: ConditionKey, percent: float) -> ConditionSpec:
    return ConditionSpec(
        key=key,
        label=f"{percent:g}% ethanol",
        compound_label="ethanol",
        dose=Concentration(value=percent, unit=ConcentrationUnit.percent),
    )


CONDITIONS: tuple[ConditionSpec, ...] = (
    ConditionSpec(key="none", label="0% isobutanol", compound_label=None, dose=None),
    _isobutanol("isobutanol_0.6", SECOND_SENSITIVE.value[1]),
    _isobutanol("isobutanol_1.2", SECOND_SENSITIVE.value[0]),
    _isobutanol("isobutanol_1.4", ISOBUTANOL_PERCENT_V_V.value),
    _isobutanol("isobutanol_1.5", SECOND_TOLERANT.value[0]),
    _isobutanol("isobutanol_1.6", SECOND_TOLERANT.value[1]),
    _ethanol("ethanol_8", ETHANOL_PERCENT.value[0]),
    _ethanol("ethanol_9", ETHANOL_PERCENT.value[1]),
)
CONDITION_BY_KEY: dict[ConditionKey, ConditionSpec] = {c.key: c for c in CONDITIONS}
#: The conditions of Table S3's and Table S4's three factor columns, in column order.
S3_CONDITIONS: tuple[ConditionKey, ...] = (
    "isobutanol_0.6",
    "isobutanol_1.2",
    "ethanol_8",
)
S4_CONDITIONS: tuple[ConditionKey, ...] = (
    "isobutanol_1.5",
    "isobutanol_1.6",
    "ethanol_9",
)
#: The condition of each Table S1 row, by (compound, percent).
S1_CONDITIONS: dict[tuple[str, float], ConditionKey] = {
    ("isobutanol", 0.6): "isobutanol_0.6",
    ("isobutanol", 1.2): "isobutanol_1.2",
    ("isobutanol", 1.4): "isobutanol_1.4",
    ("isobutanol", 1.5): "isobutanol_1.5",
    ("isobutanol", 1.6): "isobutanol_1.6",
    ("ethanol", 8.0): "ethanol_8",
}

#: The two conditions of Table S2's OD600 columns, in column order.
OD_CONDITIONS: tuple[ConditionKey, ConditionKey] = ("none", "isobutanol_1.4")

SCREEN_INITIAL = "initial screen (Table S2)"
SCREEN_WILD_TYPE = "wild type in the screens (Table S1)"
SCREEN_SENSITIVE = "second screen, sensitive strains (Table S3)"
SCREEN_TOLERANT = "second screen, tolerant strains (Table S4)"

#: Table S2's block as the shared call and the release's own word.
GROUP_CALLS: dict[GroupKey, tuple[ResponseCategory, str]] = {
    "sensitive": (ResponseCategory.sensitive, "Sensitive"),
    "normal": (ResponseCategory.no_change, "Normal"),
    "tolerant": (ResponseCategory.resistant, "Tolerant"),
    "not_determined": (ResponseCategory.not_determined, "N.D."),
}


class Measurement(BaseModel):
    """One released cell: the strain as named, the condition, where it was released,
    and the number. ``orf`` is None for the wild type.
    """

    model_config = ConfigDict(frozen=True)

    orf: str | None
    common_name: str | None
    condition: ConditionKey
    screen_id: str
    replicate_id: str | None
    value: float
    group: GroupKey | None


def tolerance_measurements(
    rows: list[ScreenRow], tables: SupplementTables
) -> list[Measurement]:
    """Every released tolerance factor: Table S2's, then Tables S1, S3 and S4."""
    out = [
        Measurement(
            orf=row.orf,
            common_name=None,
            condition="isobutanol_1.4",
            screen_id=SCREEN_INITIAL,
            replicate_id=row.replicate_id,
            value=row.tolerance_factor,
            group=row.group,
        )
        for row in rows
        if row.tolerance_factor is not None
    ]
    out += [
        Measurement(
            orf=None,
            common_name=None,
            condition=S1_CONDITIONS[(wild.compound, wild.percent)],
            screen_id=SCREEN_WILD_TYPE,
            replicate_id=None,
            value=wild.tolerance_factor,
            group=None,
        )
        for wild in tables.wild_type
    ]
    for strains, conditions, screen in (
        (tables.sensitive, S3_CONDITIONS, SCREEN_SENSITIVE),
        (tables.tolerant, S4_CONDITIONS, SCREEN_TOLERANT),
    ):
        out += [
            Measurement(
                orf=strain.systematic_name,
                common_name=strain.common_name,
                condition=condition,
                screen_id=screen,
                replicate_id=None,
                value=factor,
                group=None,
            )
            for strain in strains
            for condition, factor in zip(conditions, strain.factors, strict=True)
        ]
    return out


def od_measurements(rows: list[ScreenRow]) -> list[Measurement]:
    """Every released OD600 cell of Table S2: each row's 0% and 1.4% readings."""
    return [
        Measurement(
            orf=row.orf,
            common_name=None,
            condition=condition,
            screen_id=SCREEN_INITIAL,
            replicate_id=row.replicate_id,
            value=value,
            group=row.group,
        )
        for row in rows
        for condition, value in zip(OD_CONDITIONS, (row.od_0, row.od_14), strict=True)
    ]


# --------------------------------------------------------------------------- #
# Genotype, environment, phenotype, reference
# --------------------------------------------------------------------------- #
KURODA_SC = restated(SC, MEDIUM, MEDIUM_RECIPE)
BACKGROUND_STRAIN = "BY4741"
GENE_NAMESPACE: Literal["scerevisiae_s288c_sgd_systematic"] = (
    "scerevisiae_s288c_sgd_systematic"
)
#: A systematic nuclear ORF name; any other released cell goes on the released leaf.
SYSTEMATIC_RE = re.compile(r"^Y[A-P][LR]\d{3}[WC](-[A-Z])?$")


def _background_allele(allele: BackgroundAllele) -> BackgroundAllele:
    """The allele with a pending-review gap on its (unpublished) deleted interval."""
    return BackgroundAllele.model_validate(
        {
            **allele.model_dump(),
            "provenance_gaps": [
                pending_source_review(
                    "deleted_span",
                    BRACHMANN_1998,
                    "the designation is quoted from Table S9; the deleted interval is "
                    "the literature-standard reading of Brachmann 1998, not mirrored",
                ).model_dump()
            ],
        }
    )


def kuroda_background() -> EukaryoticStrainBackground:
    """BY4741 with the four alleles and the mating type Table S9 prints."""
    standard = STANDARD_BY_GENOTYPES[BACKGROUND_STRAIN]
    return EukaryoticStrainBackground(
        reference_strain="S288C",
        assembly_set=SGD_S288C_R64,
        name=BACKGROUND_STRAIN,
        parents=list(standard.parents),
        construction=None,
        mating_type=MatingType.a,
        ploidy="haploid",
        alleles=[
            _background_allele(
                standard_allele(name, zygosity, provenance=[BY4741_GENOTYPE])
            )
            for name, zygosity in standard.alleles.items()
        ],
        provenance=[BY4741_GENOTYPE],
    )


BY4741_GENOME = StrainReferenceGenome(
    species="Saccharomyces cerevisiae",
    strain=BACKGROUND_STRAIN,
    ploidy="haploid",
    background=kuroda_background(),
    assembly_set=SGD_S288C_R64,
    assembly_accession=SGD_S288C_R64_GENBANK_ACCESSION,
)


def released_deletion(
    orf: str, common_name: str | None
) -> BarcodedKanMxDeletionPerturbation | ReleasedIdentifierPerturbation:
    """The strain's one kanMX4 deletion under the name the release gives it.

    A systematic ORF name goes on the placed kanMX leaf (with the table's common name
    where it prints one); any other cell goes on the released-identifier leaf verbatim.
    No genome is consulted either way.
    """
    if SYSTEMATIC_RE.match(orf):
        named = common_name is not None and common_name != NO_COMMON_NAME
        return BarcodedKanMxDeletionPerturbation(
            systematic_gene_name=orf,
            perturbed_gene_name=common_name if named and common_name else orf,
            collection=COLLECTION.value,
            cassette=CASSETTE.value,
            provenance_gaps=[
                pending_source_review(
                    "barcode",
                    GIAEVER_2002,
                    "the strains were grown one per well and no barcode was read; "
                    "the YKO barcode table gives the UPTAG by ORF",
                ),
                pending_source_review(
                    "downtag_barcode",
                    GIAEVER_2002,
                    "the YKO barcode table gives the DNTAG by ORF",
                ),
            ],
        )
    return ReleasedIdentifierPerturbation(
        systematic_gene_name=orf,
        gene_namespace=GENE_NAMESPACE,
        perturbed_gene_name=orf,
        identifier_kind="ORF cell of Table S2, as released",
        released_kind=ReleasedKind.deletion,
        cassette=CASSETTE.value,
        collection=COLLECTION.value,
        strain_id=BACKGROUND_STRAIN,
    )


def genotype(measurement: Measurement) -> Genotype:
    """The strain: one deletion as released, or no perturbation for the wild type."""
    if measurement.orf is None:
        return Genotype(perturbations=[])
    return Genotype(
        perturbations=[released_deletion(measurement.orf, measurement.common_name)]
    )


def _alcohol(spec: ConditionSpec) -> list[EnvironmentPerturbationType]:
    if spec.compound_label is None or spec.dose is None:
        return []
    return [
        SmallMoleculePerturbation(
            compound=resolved_compound(spec.compound_label),
            concentration=spec.dose,
            solvent=None,
            provenance_gaps=[
                ProvenanceGap(
                    field="solvent",
                    reason=ProvenanceGapReason.not_reported_by_primary,
                    note="'SC medium containing isobutanol at a final concentration "
                    "of'; how the alcohol was added is not stated",
                )
            ],
        )
    ]


def environment(spec: ConditionSpec) -> CultureEnvironment:
    """The condition's culture: in-house SC, 30 C, a static sealed 200 uL microwell
    culture read after 24 h, with the condition's alcohol (none for 0%).
    """
    return CultureEnvironment(
        media=KURODA_SC,
        temperature=Temperature(value=TEMPERATURE_C.value),
        perturbations=_alcohol(spec),
        aerobicity=None,
        duration_hours=DURATION_HOURS.value,
        culture_format=CultureFormat(
            vessel=VESSEL.value,
            working_volume_ul=WORKING_VOLUME_UL.value,
            shaking_rpm=STATIC_CULTURE.value,
            endpoint=EndpointRule.fixed_duration,
            provenance=[VESSEL, WORKING_VOLUME_UL, STATIC_CULTURE, DURATION_HOURS],
            provenance_gaps=[
                ProvenanceGap(
                    field="inoculum_od600",
                    reason=ProvenanceGapReason.not_reported_by_primary,
                    note="5 uL of a 24 h pre-culture; no OD or cell count is stated "
                    "for the screens",
                )
            ],
        ),
        pre_culture=PreCulture(
            source=PRECULTURE.value,
            medium=KURODA_SC,
            duration_hours=PRECULTURE_HOURS.value,
            provenance=[PRECULTURE],
        ),
        provenance_gaps=[
            ProvenanceGap(
                field="aerobicity",
                reason=ProvenanceGapReason.not_reported_by_primary,
                note="the plates were sealed with aluminum foil tape and not shaken; "
                "the paper does not call the cultures aerobic or anaerobic",
            )
        ],
    )


TOLERANCE_UNITS = (
    "tolerance factor = (OD600 with the alcohol) / (OD600 without it) of the same "
    "strain after 24 h at 30 C in static sealed 96-well cultures of in-house SC "
    "(Kuroda 2019 Methods), dimensionless; 1.0 = grows as without the alcohol. "
    "category = the strain's block in Table S2 (Sensitive TF<0.2, Normal, Tolerant "
    "0.8<TF at 1.4% isobutanol; the wild type scored 0.38)"
)
TOLERANCE_REFERENCE_UNITS = (
    TOLERANCE_UNITS + "; reference = the same strain in SC without the alcohol, the "
    "ratio's denominator, 1.0 by construction"
)
OD_UNITS = (
    "OD600 of one well after 24 h at 30 C in a static sealed 96-well culture of "
    "in-house SC with or without 1.4% (v/v) isobutanol, Tecan Safire 2, as released "
    "in Kuroda 2019 Table S2. category (on the 1.4% reading) = the strain's block in "
    "Table S2; N.D. = no tolerance factor, the strain grew to OD600 < 0.5 without "
    "isobutanol"
)
OD_REFERENCE_UNITS = (
    OD_UNITS + "; reference = the wild type BY4741 in the same condition, Table S2's "
    "BY4741/WT row"
)


def _dispersion_gaps(reason: ProvenanceGapReason, note: str) -> list[ProvenanceGap]:
    return [
        ProvenanceGap(field=name, reason=reason, note=note)
        for name in ("environment_response_uncertainty", "environment_response_se")
    ]


def _call(measurement: Measurement) -> tuple[ResponseCategory | None, str | None]:
    """Table S2's block for a record of the 1.4% isobutanol condition, else nothing."""
    if measurement.group is None or measurement.condition != "isobutanol_1.4":
        return None, None
    return GROUP_CALLS.get(measurement.group, (None, None))


def tolerance_phenotype(measurement: Measurement) -> EnvironmentResponsePhenotype:
    """One released tolerance factor with the replication its table states."""
    category, label = _call(measurement)
    n_samples: int | None
    sample_unit: SampleUnit | None = INDEPENDENT_EXPERIMENTS.value
    if measurement.screen_id == SCREEN_INITIAL:
        n_samples = ONE_WELL_PER_CELL.value
        gaps = _dispersion_gaps(
            ProvenanceGapReason.not_applicable_single_measurement,
            "one well with the alcohol over one well without; a single ratio has no "
            "dispersion",
        )
    elif measurement.screen_id == SCREEN_WILD_TYPE:
        n_samples, sample_unit = None, None
        note = "Table S1 gives one factor per dose with no count and no dispersion"
        gaps = [
            ProvenanceGap(
                field="n_samples",
                reason=ProvenanceGapReason.not_reported_by_primary,
                note=note,
            ),
            *_dispersion_gaps(ProvenanceGapReason.not_reported_by_primary, note),
        ]
    else:
        # Table S3 follows the sensitive strains' repeat, Table S4 the tolerant ones'.
        n_samples = (
            SECOND_SENSITIVE_N
            if measurement.screen_id == SCREEN_SENSITIVE
            else SECOND_TOLERANT_N
        ).value
        gaps = _dispersion_gaps(
            ProvenanceGapReason.not_reported_by_primary,
            "the second screen was repeated (n = 3); the table prints one value per "
            "strain and condition, with no dispersion and no named statistic",
        )
    return EnvironmentResponsePhenotype(
        measurement_type=MeasurementType.condition_growth_ratio,
        assay_type=AssayType.liquid_od_growth,
        environment_response=measurement.value,
        category=category,
        category_label=label,
        n_samples=n_samples,
        sample_unit=sample_unit,
        screen_id=measurement.screen_id,
        replicate_id=measurement.replicate_id,
        units=TOLERANCE_UNITS,
        provenance_gaps=gaps,
    )


def od_phenotype(measurement: Measurement) -> EnvironmentResponsePhenotype:
    """One released OD600 reading of one well."""
    category, label = _call(measurement)
    return EnvironmentResponsePhenotype(
        measurement_type=MeasurementType.optical_density,
        assay_type=AssayType.liquid_od_growth,
        environment_response=measurement.value,
        category=category,
        category_label=label,
        n_samples=ONE_WELL_PER_CELL.value,
        sample_unit=INDEPENDENT_EXPERIMENTS.value,
        screen_id=measurement.screen_id,
        replicate_id=measurement.replicate_id,
        units=OD_UNITS,
        provenance_gaps=_dispersion_gaps(
            ProvenanceGapReason.not_applicable_single_measurement,
            "one reading of one well has no dispersion",
        ),
    )


def tolerance_reference(
    dataset_name: str,
) -> StrainEnvironmentResponseExperimentReference:
    """The ratio's denominator: the same strain in SC without the alcohol, 1.0."""
    return StrainEnvironmentResponseExperimentReference(
        dataset_name=dataset_name,
        genome_reference=BY4741_GENOME,
        environment_reference=environment(CONDITION_BY_KEY["none"]),
        phenotype_reference=EnvironmentResponsePhenotype(
            measurement_type=MeasurementType.condition_growth_ratio,
            assay_type=AssayType.liquid_od_growth,
            environment_response=1.0,
            units=TOLERANCE_REFERENCE_UNITS,
        ),
    )


def wild_type_row(rows: list[ScreenRow]) -> ScreenRow:
    """Table S2's one ``BY4741/WT`` row."""
    wild = [row for row in rows if row.group == "wild_type"]
    if len(wild) != 1:
        raise RuntimeError(f"Table S2 has {len(wild)} BY4741/WT rows, not 1")
    return wild[0]


def od_reference(
    condition: ConditionKey, wild: ScreenRow, dataset_name: str
) -> StrainEnvironmentResponseExperimentReference:
    """The wild type's released OD600 in the same condition (one well)."""
    value = dict(zip(OD_CONDITIONS, (wild.od_0, wild.od_14), strict=True))[condition]
    return StrainEnvironmentResponseExperimentReference(
        dataset_name=dataset_name,
        genome_reference=BY4741_GENOME,
        environment_reference=environment(CONDITION_BY_KEY[condition]),
        phenotype_reference=EnvironmentResponsePhenotype(
            measurement_type=MeasurementType.optical_density,
            assay_type=AssayType.liquid_od_growth,
            environment_response=value,
            n_samples=ONE_WELL_PER_CELL.value,
            sample_unit=INDEPENDENT_EXPERIMENTS.value,
            screen_id=SCREEN_INITIAL,
            units=OD_REFERENCE_UNITS,
            provenance_gaps=_dispersion_gaps(
                ProvenanceGapReason.not_applicable_single_measurement,
                "one reading of one well has no dispersion",
            ),
        ),
    )


def publication() -> Publication:
    """The Cell Systems paper."""
    return Publication(doi=DOI, doi_url=f"https://doi.org/{DOI}")


# --------------------------------------------------------------------------- #
# Mirrors and the ledger
# --------------------------------------------------------------------------- #
def _data_root() -> str:
    """``DATA_ROOT`` from the environment (the mirrors and the build tree live under it)."""
    return os.environ["DATA_ROOT"]


def manifest_sha256(data_root: str, relpath: str) -> str:
    """The sha256 the raw mirror's ``manifest.json`` records for one of its files."""
    path = Path(data_root) / RAW_DIR_REL / "manifest.json"
    for record in json.loads(path.read_text())["files"]:
        if record["path"] == relpath:
            return str(record["sha256"])
    raise KeyError(f"{relpath} is not in the raw-mirror manifest {path}")


def link_sources(raw_dir: str, files: Iterable[RawFile]) -> None:
    """Link each pinned source into ``raw/`` after verifying it against its pin.

    The pin is canonical. Table S2's raw-mirror manifest record must carry the same
    digest, else ``ManifestPinMismatchError`` names both.
    """
    data_root = _data_root()
    os.makedirs(raw_dir, exist_ok=True)
    for raw in files:
        if raw.mirror_rel.startswith(RAW_DIR_REL):
            relpath = raw.mirror_rel[len(RAW_DIR_REL) + 1 :]
            check_manifest_pin(relpath, manifest_sha256(data_root, relpath), raw.sha256)
        src = Path(data_root) / raw.mirror_rel
        if not src.exists():
            raise RuntimeError(f"required source missing from its mirror: {src}")
        link_verified(src, osp.join(raw_dir, raw.filename), raw.sha256)


class Ledger(BaseModel):
    """The accounting of one build: released cells, stored records, and what the
    release carries that the loader does not store.
    """

    dataset: str
    source_records: int
    kept_records: int
    dropped_records: int
    unperturbed_records: int
    wild_type_records: int
    held_out: list[str]


def _write_store(
    dataset: Any,
    measurements: list[Measurement],
    phenotype: Callable[[Measurement], EnvironmentResponsePhenotype],
    reference: Callable[[Measurement], StrainEnvironmentResponseExperimentReference],
) -> None:
    """One record per measurement, in release order; then the ledger."""
    paper = publication()
    environments = {spec.key: environment(spec) for spec in CONDITIONS}
    os.makedirs(dataset.preprocess_dir, exist_ok=True)
    os.makedirs(dataset.processed_dir, exist_ok=True)
    env, interned_env = dataset._open_write_lmdb(
        osp.join(dataset.processed_dir, "lmdb")
    )
    with env.begin(write=True) as txn, interned_env.begin(write=True) as itxn:
        for idx, measurement in enumerate(tqdm(measurements, desc=dataset.name)):
            experiment = StrainEnvironmentResponseExperiment(
                dataset_name=dataset.name,
                genotype=genotype(measurement),
                environment=environments[measurement.condition],
                phenotype=phenotype(measurement),
            )
            txn.put(
                f"{idx}".encode(),
                dataset._intern_record(experiment, reference(measurement), paper, itxn),
            )
    env.close()
    interned_env.close()
    ledger = Ledger(
        dataset=dataset.name,
        source_records=len(measurements),
        kept_records=len(measurements),
        dropped_records=0,
        unperturbed_records=sum(
            m.orf is None and m.condition == "none" for m in measurements
        ),
        wild_type_records=sum(m.orf is None for m in measurements),
        held_out=[HELD_OUT_NOTE],
    )
    with open(osp.join(dataset.preprocess_dir, "dropped_records.json"), "w") as handle:
        handle.write(ledger.model_dump_json(indent=2))
    log.info("%s: wrote %d records", dataset.name, len(measurements))


# --------------------------------------------------------------------------- #
# Datasets
# --------------------------------------------------------------------------- #
@register_dataset
class ToleranceFactorKuroda2019Dataset(ExperimentDataset):
    """Kuroda 2019 tolerance factors: one record per released factor, 4,833 records."""

    organism = Organism.scerevisiae

    def __init__(
        self,
        root: str = TOLERANCE_ROOT_REL,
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
        return StrainEnvironmentResponseExperiment

    @property
    def reference_class(self) -> type[ExperimentReference]:
        """Experiment-reference schema class produced by this dataset."""
        return StrainEnvironmentResponseExperimentReference

    @property
    def raw_file_names(self) -> list[str]:
        """Table S2 and the OCR of the supplemental PDF (Tables S1, S3, S4)."""
        return [TABLE_S2.filename, SI1_OCR.filename]

    def download(self) -> None:
        """Link both pinned sources into ``raw/`` (sha256 verified)."""
        link_sources(self.raw_dir, (TABLE_S2, SI1_OCR))

    def _read_screen(self) -> list[ScreenRow]:
        return read_screen(osp.join(self.raw_dir, TABLE_S2.filename))

    def _read_supplement(self) -> SupplementTables:
        return read_supplement(osp.join(self.raw_dir, SI1_OCR.filename))

    @post_process
    def process(self) -> None:
        """One record per released tolerance factor of Tables S2, S1, S3 and S4."""
        verify_raw_files(
            self.raw_dir,
            {TABLE_S2.filename: TABLE_S2.sha256, SI1_OCR.filename: SI1_OCR.sha256},
        )
        rows = self._read_screen()
        check_screen(rows)
        tables = self._read_supplement()
        check_supplement(tables)
        shared = tolerance_reference(self.name)
        _write_store(
            self,
            tolerance_measurements(rows, tables),
            tolerance_phenotype,
            lambda measurement: shared,
        )

    def preprocess_raw(self, df: Any, preprocess: dict[str, Any] | None = None) -> Any:
        """Preprocessing is handled inside process() for this dataset."""
        return df

    def create_experiment(self) -> None:
        """Experiment construction is handled inline in process() for this dataset."""
        raise NotImplementedError


@register_dataset
class OpticalDensityKuroda2019Dataset(ExperimentDataset):
    """Kuroda 2019 Table S2 OD600 readings: one record per released cell, 8,902."""

    organism = Organism.scerevisiae

    def __init__(
        self,
        root: str = OD_ROOT_REL,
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
        return StrainEnvironmentResponseExperiment

    @property
    def reference_class(self) -> type[ExperimentReference]:
        """Experiment-reference schema class produced by this dataset."""
        return StrainEnvironmentResponseExperimentReference

    @property
    def raw_file_names(self) -> list[str]:
        """Table S2 under its mirror file name."""
        return [TABLE_S2.filename]

    def download(self) -> None:
        """Link Table S2 into ``raw/`` (sha256 verified)."""
        link_sources(self.raw_dir, (TABLE_S2,))

    def _read_screen(self) -> list[ScreenRow]:
        return read_screen(osp.join(self.raw_dir, TABLE_S2.filename))

    @post_process
    def process(self) -> None:
        """One record per released OD600 cell of Table S2 (two per row)."""
        verify_raw_files(self.raw_dir, {TABLE_S2.filename: TABLE_S2.sha256})
        rows = self._read_screen()
        check_screen(rows)
        wild = wild_type_row(rows)
        references = {
            condition: od_reference(condition, wild, self.name)
            for condition in OD_CONDITIONS
        }
        _write_store(
            self,
            od_measurements(rows),
            od_phenotype,
            lambda measurement: references[measurement.condition],
        )

    def preprocess_raw(self, df: Any, preprocess: dict[str, Any] | None = None) -> Any:
        """Preprocessing is handled inside process() for this dataset."""
        return df

    def create_experiment(self) -> None:
        """Experiment construction is handled inline in process() for this dataset."""
        raise NotImplementedError


# --------------------------------------------------------------------------- #
# Verification
# --------------------------------------------------------------------------- #
def _condition_of_edit() -> dict[tuple[str, float] | None, ConditionKey]:
    out: dict[tuple[str, float] | None, ConditionKey] = {}
    for spec in CONDITIONS:
        if spec.compound_label is None or spec.dose is None or spec.dose.value is None:
            out[None] = spec.key
            continue
        name = resolved_compound(spec.compound_label).name
        out[(name, spec.dose.value)] = spec.key
    return out


CONDITION_OF_EDIT = _condition_of_edit()

Cell = tuple[str | None, str, str, str | None, float]


def stored_cell(record: dict[str, Any]) -> Cell:
    """A stored record as the released cell it is: (name, condition, screen,
    replicate, value). The name is the stored ``systematic_gene_name``, None for the
    wild type.
    """
    experiment = record["experiment"]
    perturbations = experiment["genotype"]["perturbations"]
    edits = experiment["environment"]["perturbations"]
    edit = (
        None
        if not edits
        else (edits[0]["compound"]["name"], float(edits[0]["concentration"]["value"]))
    )
    phenotype = experiment["phenotype"]
    return (
        perturbations[0]["systematic_gene_name"] if perturbations else None,
        CONDITION_OF_EDIT[edit],
        str(phenotype["screen_id"]),
        phenotype["replicate_id"],
        float(phenotype["environment_response"]),
    )


def release_fidelity(
    records: list[dict[str, Any]], measurements: list[Measurement]
) -> LevelResult:
    """L2: the stored records are exactly the released cells, each once."""
    want: Counter[Cell] = Counter(
        (m.orf, m.condition, m.screen_id, m.replicate_id, m.value) for m in measurements
    )
    got: Counter[Cell] = Counter(stored_cell(record) for record in records)
    missing = want - got
    extra = got - want
    passed = not missing and not extra
    return LevelResult(
        level=Level.L2,
        name="release_fidelity",
        passed=passed,
        message=(
            f"all {len(records)} stored records equal their released cells, one "
            "record per cell"
            if passed
            else f"{sum(missing.values())} released cells have no record and "
            f"{sum(extra.values())} records no released cell: "
            f"{[*missing][:3]} / {[*extra][:3]}"
        ),
        details={
            "n_records": len(records),
            "n_released": len(measurements),
            "n_missing": sum(missing.values()),
            "n_extra": sum(extra.values()),
        },
    )


def main() -> None:
    """Build/load both datasets for interactive debugging."""
    from dotenv import load_dotenv

    load_dotenv()
    data_root = os.environ["DATA_ROOT"]
    for cls, rel in (
        (ToleranceFactorKuroda2019Dataset, TOLERANCE_ROOT_REL),
        (OpticalDensityKuroda2019Dataset, OD_ROOT_REL),
    ):
        dataset = cls(root=osp.join(data_root, rel))
        print(f"{cls.__name__}: len = {len(dataset)}")
        print(dataset[0])


if __name__ == "__main__":
    main()
