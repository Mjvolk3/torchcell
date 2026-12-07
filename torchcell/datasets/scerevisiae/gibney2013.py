# torchcell/datasets/scerevisiae/gibney2013
# [[torchcell.datasets.scerevisiae.gibney2013]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/datasets/scerevisiae/gibney2013
# Test file: tests/torchcell/datasets/scerevisiae/test_gibney2013.py
"""Gibney 2013: heat-shock death rates of the pooled prototrophic deletion collection.

Gibney PA, Lu C, Caudy AA, Hess DC, Botstein D (2013) "Yeast metabolic and signaling
genes are required for heat-shock survival and have little overlap with the heat-induced
genes", PNAS 110:E4393-E4402, doi:10.1073/pnas.1318100110.

SOURCE. The paper's two tab-separated data files (carriage-return row separator), in the
raw mirror with their retrieval records:

- Dataset S1 (``si/si2.txt``): the 30-50 C experiment, 3,875 strain rows.
- Dataset S2 (``si/si3.txt``): the 37-50 C experiment (a 1-h incubation at 37 C before
  the heat shock, the acquired-thermotolerance screen), 3,910 strain rows.

Both carry the same 15 columns: ``ORF``, ``Name``, ``Barcode Used``, ``Significant``,
``0min-barcode counts``, ``0min-CFU``, six ``<t>min-freq`` columns (t = 0, 3, 6, 9, 12,
15), ``Death Rate``, ``p-value`` and ``R-squared``.

RECORD = one released row that states a ``Death Rate``: a
``StrainEnvironmentResponseExperiment`` of one kanMX deletion strain of the prototrophic
collection, heat-shocked at 50 C in a 1-mL aliquot of a phosphate-limited chemostat
culture, scored by the slope of log2(barcode frequency at t / at 0 min) on time in
hours over the 15-min time course.

PHENOTYPE. ``EnvironmentResponsePhenotype`` with ``MeasurementType.relative_fitness``
(the paper's own word: "To assess relative fitness, we used measurements of each
barcode's fractional frequency within the population over time"): a fitted rate of one
barcode lineage relative to the pool it was measured in, 0 = the strain's share of the
survivors does not change. ``AssayType.pooled_survival_barcode`` states that the rate is
a survival difference (nothing grows during the 50 C exposure), which is what separates
it from the competitive-growth Bar-seq screens. The released bootstrap p-value is stored
verbatim (a released 0 stays 0) on the rows that carry one.

ENVIRONMENT. ``CultureEnvironment``: the phosphate-limited chemostat medium of SI
Table S5 at 50 C for 0.25 h (the last time point of the fitted series), in the 1-mL
microcentrifuge-tube aliquot. The two experiments differ only in the pre-culture step:
steady-state growth at 30 C (S1), or the further 1 h at 37 C (S2), carried on
``PreCulture.temperature``. The chemostat's dilution rate (0.15/h) belongs to the
pre-culture, for which ``PreCulture`` has no field; it is quoted in the pre-culture's
provenance and not written on ``Environment.dilution_rate_per_hour``, because the
heat-shocked aliquot is a closed tube and not a continuous culture.

GENOTYPE. ``BarcodedKanMxDeletionPerturbation`` named exactly as the row names the
strain; no genome or synonym table is consulted. The ``ORF`` cell is upper-cased, the
only change (``YML009c`` -> ``YML009C``), because the S288C systematic-name pattern is
upper case. The release states which tag each strain was read by (``Barcode Used``) and
no barcode sequence, so the sequences are pending-review gaps whose note carries the
released tag.

ACCOUNTING (counted from the files, asserted at build time).

- released rows: 3,875 + 3,910 = 7,785.
- stored records: 3,548 + 3,669 = 7,217, every row whose ``Death Rate`` is a number.
- held out: 327 + 241 = 568 rows whose ``Death Rate`` cell is ``n/a``. The release
  states no phenotype value for them (160 rows per file have no barcode count at
  0 min at all), so there is no measurement to store; each is listed in
  ``preprocess/dropped_records.json`` under ``death_rate_not_released``.
- duplicates the release carries are stored, never collapsed: Dataset S1 lists
  ``YEL027W`` twice (as ``TFP3`` and as ``CUP5``), Dataset S2 repeats seven ORFs with a
  death rate in two identical rows each. Rows that share an ORF within a file carry
  ``replicate_id`` = the file and the row's position in it, so they stay distinct.

NOT STORED (columns): the six barcode frequencies, the 0-min barcode count, the 0-min
theoretical colony count, ``R-squared`` and the ``Significant`` flag (the paper's
filter of at least 40 theoretical colonies at 0 min, not a significance call) have no
field on the phenotype. The death rate is the released estimator over those
frequencies.
"""

from __future__ import annotations

import logging
import os
import os.path as osp
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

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
from torchcell.datamodels.schema import (
    AssayType,
    BarcodedKanMxDeletionPerturbation,
    ComponentDefinition,
    Compound,
    Concentration,
    ConcentrationUnit,
    CultureEnvironment,
    CultureFormat,
    EndpointRule,
    EnvironmentResponsePhenotype,
    EukaryoticStrainBackground,
    Experiment,
    ExperimentReference,
    Genotype,
    MatingType,
    MeasurementType,
    Media,
    MediaComponent,
    MediaComponentRole,
    PreCulture,
    PreCultureSource,
    Publication,
    SampleUnit,
    StrainEnvironmentResponseExperiment,
    StrainEnvironmentResponseExperimentReference,
    StrainReferenceGenome,
    Temperature,
    Zygosity,
)
from torchcell.datamodels.strain_background import (
    GIAEVER_2002,
    pending_source_review,
    standard_allele,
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
CITATION_KEY = "gibneyYeastMetabolicSignaling2013"
DOI = "10.1073/pnas.1318100110"
TITLE = (
    "Yeast metabolic and signaling genes are required for heat-shock survival and "
    "have little overlap with the heat-induced genes"
)
RAW_DIR_REL = f"torchcell-raw/{CITATION_KEY}"
DATASET_ROOT_REL = "data/torchcell/heat_shock_survival_gibney2013"
REGISTRY_NAME = "heat_shock_survival_gibney2013"

PAPER_MD = "paper.md"
PAPER_MD_SHA256 = "2bf50541c616f9f948eb20c7e20aaec653607025888671de2758aa06287f0b58"
SI_MD = "si/si1.md"
SI_MD_SHA256 = "d9892696eefdfe9b4fad712651b0ad5ad1c3a472fa839c81f75f2bb3f75c21e4"


class RawFile(BaseModel):
    """One released data file: where it lives in the mirror, what it must hash to."""

    model_config = ConfigDict(frozen=True)

    filename: str
    sha256: str
    bytes: int

    @property
    def raw_rel(self) -> str:
        """Path inside the raw mirror."""
        return f"si/{self.filename}"


#: Dataset S1 (the publisher's ``sd01.txt``): the 30-50 C experiment.
DATASET_S1 = RawFile(
    filename="si2.txt",
    sha256="1444a5f0ff8cf3eea00c7d2a410e7ae30e152d103e9e887fac0cf06765fe0f27",
    bytes=394856,
)
#: Dataset S2 (the publisher's ``sd02.txt``): the 37-50 C experiment.
DATASET_S2 = RawFile(
    filename="si3.txt",
    sha256="b1984e30aaaf1f5ef16b854a13e8d8047c2d893862064749744107533f0477e9",
    bytes=423244,
)


def _sourced(
    value: Any, quote: str, uri: str, sha256: str, page: str, note: str | None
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
            page=page,
        ),
    )


def _paper(value: Any, quote: str, *, note: str | None = None) -> SourcedValue:
    """Bind a value to a verbatim quote in the sha256-pinned paper OCR."""
    return _sourced(
        value, quote, PAPER_MD, PAPER_MD_SHA256, "Results / Materials and Methods", note
    )


def _si(value: Any, quote: str, *, note: str | None = None) -> SourcedValue:
    """Bind a value to a verbatim quote in the sha256-pinned SI Appendix OCR."""
    return _sourced(value, quote, SI_MD, SI_MD_SHA256, "SI Appendix tables", note)


# --------------------------------------------------------------------------- #
# Sourced constants: strains
# --------------------------------------------------------------------------- #
COLLECTION_CROSS = _paper(
    "MATa deletion collection x ACY742",
    "The strains in the deletion collection (MATa yfgΔ0::kanMX his3Δ1 leu2Δ0 met15Δ0 "
    "ura3Δ0) were mated to strain ACY742 (MATα can1Δ::STE2pr-SpHIS5 his3Δ1 lyp1Δ0) "
    "creating diploids",
    note="both parents carry his3Δ1; ACY742 brings can1Δ::STE2pr-SpHIS5 and lyp1Δ0; "
    "the deletion is marked 'kanMX'",
)
HAPLOID_SELECTION = _paper(
    MatingType.a,
    "This process selects for MATa haploids that inherited the kanMXmarked deletion "
    "(the magic marker) and lyp1Δ0.",
)
PROTOTROPH_SELECTION = _paper(
    "leu2Δ0 met15Δ0 ura3Δ0 selected against",
    "This round selects for strains that did not inherit the auxotrophic markers "
    "(leu2Δ0 met15Δ0 ura3Δ0) from the original deletion collection.",
)
SCREENED_GENOTYPE = _paper(
    "MATa can1Δ::STE2pr-SpHIS5 lyp1 his3 ho−",
    "The prototrophic yeast deletion collection strains described above were used for "
    "both mutant screens conducted as part of this study (MATa can1Δ::STE2pr-SpHIS5 "
    "lyp1 his3 ho−).",
)
HO_ALLELE = _paper(
    "S288C ho allele in every strain",
    "As a surrogate for wild-type behavior, the hoΔ::kanMX strain from the deletion "
    "collection was used, although all strains have nonfunctional HO alleles containing "
    "the standard amino acid replacements found in S288C-derived strains (T189A, G223S, "
    "L405S, H475L) (44, 45).",
    note="the ho allele is the S288C reference's own, so it is no background edit; the "
    "hoΔ::kanMX row (YDL227C) is stored like every other row",
)
COLLECTION = _paper(
    "prototrophic deletion collection",
    "we generated a prototrophic deletion collection consisting of 4,783 viable "
    "deletion strains",
)

# --------------------------------------------------------------------------- #
# Sourced constants: culture and heat shock
# --------------------------------------------------------------------------- #
MEDIUM_STATEMENT = _paper(
    "phosphate-limited chemostat medium",
    "Continuous cultures were grown in 500-mL chemostat vessels at a final volume of "
    "300 mL in phosphate-limited medium (10 mg/L potassium phosphate).",
)
MEDIUM_DEFERRAL = _paper(
    "SI Appendix Table S5",
    "essentially as described in Brauer et al. (40).",
    note="the sentence points at SI Appendix Table S5, which lists the recipe in full",
)
DILUTION_RATE_PER_HOUR = _paper(
    0.15,
    "The dilution rate, which is equivalent to the population growth rate at steady "
    "state, was set at 0.15/h (4.6 h per doubling).",
    note="the chemostat pre-culture's dilution rate; PreCulture has no field for it",
)
CHEMOSTAT_AIR = _paper(
    "aerobic (chemostat)",
    "Cultures were stirred at 400 rpm and sparged with 5 L/min of humidified, filtered "
    "air.",
    note="states the chemostat's aeration, not the heat-shocked tube's",
)
ONE_CULTURE = _paper(
    1,
    "an aliquot of the pooled, prototrophic deletion collection",
    note="each experiment is one chemostat culture of the pool",
)
BATCH_PHASE = _paper(
    30.0,
    "This culture was grown in batch-growth mode (no fresh medium was pumped into the "
    "system) at 30 °C for 8 h.",
)
STEADY_STATE = _paper(
    15.0,
    "Next, the pumps were turned on, and the culture was allowed to grow for 15 h "
    "(approximately three doublings) to achieve steady-state growth.",
    note="15 h of continuous growth at 30 C, about three doublings",
)
ALIQUOT = _paper(
    1000.0,
    "After achieving steady state, 1-mL aliquots were removed from the culture into "
    "microcentrifuge tubes",
)
ALIQUOT_CELLS = _paper(2e8, "(each containing $\\sim 2\\times 10^{8}$ cells)")
HEAT_SHOCK = _paper(
    50.0,
    "For the heat shock, tubes were immersed in a 50 °C water bath for 0, 3, 6, 9, "
    "12, or 15 min and then were chilled on ice for the remaining duration of the "
    "time-course.",
)
HEAT_RAMP = _paper(
    "about 2 min to reach 50 C",
    "(We found that ∼2 min are required for 1 mL of 30 °C culture to reach 50 °C in "
    "the water bath.)",
)
PLATING = _paper(
    "survivors recovered as colonies on YPD",
    "To identify viable strains, cells were plated on rich medium (YPD) so that "
    "colonies were not confluent.",
)
COLONIES_PER_TIME_POINT = _paper(
    1e6,
    "Enough plates were prepared to ensure collection of at least 1 million separate "
    "colonies from each time point",
)
PRETREATMENT_37C = _paper(
    37.0,
    "To screen for mutants with acquired defective thermotolerance, all steps were "
    "performed exactly as described as above, with the addition of a 1-h incubation at "
    "37 °C in the chemostat vessel before the 50 °C heat shock.",
)
DATASETS_RELEASED = _paper(
    "Datasets S1 and S2", "Datasets for both experiments are available for download"
)

# --------------------------------------------------------------------------- #
# Sourced constants: readout and statistic
# --------------------------------------------------------------------------- #
SEQUENCING = _paper(
    "Illumina Genome Analyzer II barcode sequencing",
    "We sequenced uptag and downtag barcodes from each sample in one flow cell lane in "
    "an Illumina Genome Analyzer II according to the manufacturer’s instructions "
    "(Illumina).",
)
BARCODE_CHOICE = _paper(
    "the tag with the higher 0-min frequency",
    "For each mutant strain, either the upstream or downstream barcode was used to "
    "assess strain abundance within the population, based on which barcode had the "
    "higher relative frequency within the population at time zero.",
    note="what the released 'Barcode Used' column records",
)
CFU_FILTER = _paper(
    40,
    "We required that strains have at least 40 theoretical colonies on the plate at "
    "time 0 (strain barcode frequency multiplied by the number of colonies sampled).",
    note="what the released 'Significant' column records (YES = at least 40)",
)
RELATIVE_FITNESS = _paper(
    MeasurementType.relative_fitness,
    "To assess relative fitness, we used measurements of each barcode’s fractional "
    "frequency within the population over time",
)
FREQUENCY = _paper(
    "share of all barcode counts at the time point",
    "barcode counts first were transformed into frequency within the population by "
    "comparing each strain’s barcode counts with the total number of barcode counts at "
    "that time point.",
)
LOG2_RATIO = _paper(
    "log2(frequency at t / frequency at 0 min)",
    "Next, the abundance of each strain was represented relative to its frequency "
    "within the population at time zero by the log<sub>2</sub>-transformed ratio of "
    "strain (barcode) frequency at t = n min to strain (barcode) frequency at t = 0 "
    "min.",
)
REGRESSION = _paper(
    "per hour",
    "Linear regression was performed for each gene on the log<sub>2</sub>-transformed "
    "ratio of relative frequencies at each time point (the denominator in this "
    "regression was hours).",
)
DEATH_RATE = _paper(
    "Death Rate",
    "The slope of the linear regression was used to approximate the change in each "
    "strain’s abundance in the population, which we refer to as “death rate.”",
)
BOOTSTRAP_START = _paper(
    "bootstrap p-value",
    "Significance values were calculated for death rates using a bootstrap technique "
    "in which many theoretical replicates",
)
BOOTSTRAP_END = _paper(
    10000,
    "were generated, each consisting of a random draw (with replacement) from each "
    "time point in the data series (10,000 replicates).",
    note="the sentence continues across a page break in the OCR text",
)
CENTERED_NEAR_ZERO = _paper(
    0.0,
    "The distribution of all death rates centers near zero, suggesting that most "
    "genes do not play a role in modulating sensitivity to lethal heat stress",
)
TABLE_S7_MAPPED = _si(
    (3875, 3910),
    "<td>3875</td><td>81.1</td><td>61.4</td><td>3910</td>",
    note="'Mapped Barcodes' row: the row counts of Datasets S1 and S2",
)
TABLE_S7_FILTERED = _si(
    (2954, 3160),
    "<td>≥ 40 CFU at t = 0</td><td>2954</td><td>61.8</td><td>46.8</td><td>3160</td>",
    note="the 'Significant' = YES counts of Datasets S1 and S2",
)

# --------------------------------------------------------------------------- #
# Sourced constants: SI Table S5, the chemostat medium
# --------------------------------------------------------------------------- #
TABLE_S5_TITLE = _si(
    "PHOSPHATE-LIMITED CHEMOSTAT MEDIA",
    '<td colspan="2">PHOSPHATE-LIMITED CHEMOSTAT MEDIA</td>',
)
TABLE_S5_BASIS = _si("per liter", "<td>Compound</td><td>Amount per Liter of water</td>")


class Ingredient(BaseModel):
    """One weighed row of SI Table S5's first block."""

    model_config = ConfigDict(frozen=True)

    compound: str
    role: MediaComponentRole
    grams_per_liter: float
    source: SourcedValue


def _ingredient(
    compound: str, role: MediaComponentRole, grams: float, quote: str
) -> Ingredient:
    return Ingredient(
        compound=compound,
        role=role,
        grams_per_liter=grams,
        source=_si(grams, quote, note="g per liter of water, as weighed"),
    )


#: SI Table S5, first block, in table order. Compound names are the resolver's names
#: for the salts the table writes as formulas.
INGREDIENTS: tuple[Ingredient, ...] = (
    _ingredient(
        "potassium dihydrogen phosphate",
        MediaComponentRole.bulk_salt,
        0.01,
        "<td> $KH_2PO_4$ </td><td>10 mg (75 μM)</td>",
    ),
    _ingredient(
        "calcium chloride dihydrate",
        MediaComponentRole.bulk_salt,
        0.1,
        "<td> $CaCl_2 \\times 2H_2O$ </td><td>100 mg</td>",
    ),
    _ingredient(
        "magnesium sulfate heptahydrate",
        MediaComponentRole.bulk_salt,
        0.5,
        "<td> $MgSO_4 \\times 7H_2O$ </td><td>500 mg</td>",
    ),
    _ingredient(
        "potassium chloride",
        MediaComponentRole.bulk_salt,
        0.1,
        "<td>KCl</td><td>100 mg</td>",
    ),
    _ingredient(
        "ammonium sulfate",
        MediaComponentRole.nitrogen_source,
        5.0,
        "<td> $(NH_4)_2SO_4$ </td><td>5 g</td>",
    ),
    _ingredient(
        "sodium chloride",
        MediaComponentRole.bulk_salt,
        0.1,
        "<td>NaCl</td><td>100 mg</td>",
    ),
    _ingredient(
        "glucose",
        MediaComponentRole.carbon_source,
        5.0,
        "<td>Dextrose</td><td>5 g (0.5%)</td>",
    ),
)
VITAMIN_STOCK = _si(
    "1 mL of 1000X vitamins per liter", "<td>1000X vitamins</td><td>1 mL</td>"
)
METAL_STOCK = _si(
    "1 mL of 1000X metals per liter", "<td>1000X metals</td><td>1 mL</td>"
)
VITAMIN_STOCK_RECIPE = _si(
    "biotin, calcium pantothenate, folic acid, myo-inositol, nicotinic acid, "
    "p-aminobenzoic acid, pyridoxine HCl, riboflavin, thiamine HCl",
    '<td colspan="2">1000X VITAMINS</td></tr><tr><td>Biotin</td><td>1 mg</td>',
    note="the stock's nine constituents and their amounts follow in the same table",
)
METAL_STOCK_RECIPE = _si(
    "boric acid, copper sulfate, potassium iodide, ferric chloride, manganese "
    "sulfate, sodium molybdate, zinc sulfate",
    '<td colspan="2">1000X METALS</td></tr><tr><td>Boric acid</td><td>500 mg</td>',
    note="the stock's seven constituents and their amounts follow in the same table",
)

SOURCED_VALUES: tuple[SourcedValue, ...] = (
    COLLECTION_CROSS,
    HAPLOID_SELECTION,
    PROTOTROPH_SELECTION,
    SCREENED_GENOTYPE,
    HO_ALLELE,
    COLLECTION,
    MEDIUM_STATEMENT,
    MEDIUM_DEFERRAL,
    DILUTION_RATE_PER_HOUR,
    CHEMOSTAT_AIR,
    ONE_CULTURE,
    BATCH_PHASE,
    STEADY_STATE,
    ALIQUOT,
    ALIQUOT_CELLS,
    HEAT_SHOCK,
    HEAT_RAMP,
    PLATING,
    COLONIES_PER_TIME_POINT,
    PRETREATMENT_37C,
    DATASETS_RELEASED,
    SEQUENCING,
    BARCODE_CHOICE,
    CFU_FILTER,
    RELATIVE_FITNESS,
    FREQUENCY,
    LOG2_RATIO,
    REGRESSION,
    DEATH_RATE,
    BOOTSTRAP_START,
    BOOTSTRAP_END,
    CENTERED_NEAR_ZERO,
    TABLE_S7_MAPPED,
    TABLE_S7_FILTERED,
    TABLE_S5_TITLE,
    TABLE_S5_BASIS,
    *(ingredient.source for ingredient in INGREDIENTS),
    VITAMIN_STOCK,
    METAL_STOCK,
    VITAMIN_STOCK_RECIPE,
    METAL_STOCK_RECIPE,
)

# --------------------------------------------------------------------------- #
# The release
# --------------------------------------------------------------------------- #
HEADER: tuple[str, ...] = (
    "ORF",
    "Name",
    "Barcode Used",
    "Significant",
    "0min-barcode counts",
    "0min-CFU",
    "0min-freq",
    "3min-freq",
    "6min-freq",
    "9min-freq",
    "12min-freq",
    "15min-freq",
    "Death Rate",
    "p-value",
    "R-squared",
)
NOT_AVAILABLE = "n/a"
SIGNIFICANT_VALUES = frozenset({"YES", "NO"})
#: The release's words for the tag a strain was read by (S1 writes DOWN, S2 writes DN).
BARCODE_TAGS = frozenset({"UP", "DOWN", "DN", NOT_AVAILABLE})

ExperimentKey = Literal["30-50", "37-50"]

DROP_NO_DEATH_RATE = "death_rate_not_released"
DROP_RULES: dict[str, str] = {
    DROP_NO_DEATH_RATE: "the row's 'Death Rate' cell is 'n/a': the release states no "
    "phenotype value for the strain in this experiment, so there is no measurement to "
    "store (a ProvenanceGap describes a missing attribute of a measurement, not the "
    "measurement itself)"
}


class ReleaseRow(BaseModel):
    """One strain row of Dataset S1 or S2, every cell verbatim."""

    model_config = ConfigDict(frozen=True)

    row: int  # 1-based position among the file's data rows
    orf: str
    name: str
    barcode_used: str
    significant: str
    death_rate: str
    p_value: str
    cells: tuple[str, ...]  # all 15 released cells, in column order

    @property
    def has_death_rate(self) -> bool:
        """Whether the release states a death rate for this strain."""
        return self.death_rate != NOT_AVAILABLE


def read_release(path: str | Path) -> list[ReleaseRow]:
    """Parse one data file: tab-separated cells, carriage-return row separator.

    Refuses a header other than the 15 released columns, a row of another width, an
    empty cell, an unknown ``Significant`` or ``Barcode Used`` word, and a ``Death
    Rate`` or ``p-value`` that is neither ``n/a`` nor a number.
    """
    text = Path(path).read_bytes().decode("ascii")
    lines = text.split("\r")
    if tuple(lines[0].split("\t")) != HEADER:
        raise ValueError(f"{path}: unexpected header {lines[0]!r}")
    rows: list[ReleaseRow] = []
    for number, line in enumerate(lines[1:], start=1):
        cells = tuple(line.split("\t"))
        if len(cells) != len(HEADER) or any(cell == "" for cell in cells):
            raise ValueError(f"{path}: data row {number} is not 15 non-empty cells")
        if cells[2] not in BARCODE_TAGS or cells[3] not in SIGNIFICANT_VALUES:
            raise ValueError(f"{path}: data row {number} has an unknown flag {cells}")
        for cell in (cells[12], cells[13]):
            if cell != NOT_AVAILABLE:
                float(cell)
        rows.append(
            ReleaseRow(
                row=number,
                orf=cells[0],
                name=cells[1],
                barcode_used=cells[2],
                significant=cells[3],
                death_rate=cells[12],
                p_value=cells[13],
                cells=cells,
            )
        )
    return rows


class ExperimentSpec(BaseModel):
    """One of the paper's two experiments and the counts its file must reproduce."""

    model_config = ConfigDict(frozen=True)

    key: ExperimentKey
    dataset_label: str
    raw: RawFile
    released_rows: int
    death_rates: int
    significant_yes: int
    p_values: int


EXPERIMENTS: tuple[ExperimentSpec, ...] = (
    ExperimentSpec(
        key="30-50",
        dataset_label="Dataset S1",
        raw=DATASET_S1,
        released_rows=3875,
        death_rates=3548,
        significant_yes=2954,
        p_values=2954,
    ),
    ExperimentSpec(
        key="37-50",
        dataset_label="Dataset S2",
        raw=DATASET_S2,
        released_rows=3910,
        death_rates=3669,
        significant_yes=3160,
        p_values=3322,
    ),
)
RELEASED_ROWS = sum(spec.released_rows for spec in EXPERIMENTS)  # 7,785
EXPECTED_RECORDS = sum(spec.death_rates for spec in EXPERIMENTS)  # 7,217
HELD_OUT_ROWS = RELEASED_ROWS - EXPECTED_RECORDS  # 568


def check_release(spec: ExperimentSpec, rows: list[ReleaseRow]) -> None:
    """The file reproduces its counted rows and SI Table S7's two rows."""
    counted = (
        len(rows),
        sum(row.has_death_rate for row in rows),
        sum(row.significant == "YES" for row in rows),
        sum(row.p_value != NOT_AVAILABLE for row in rows),
    )
    expected = (
        spec.released_rows,
        spec.death_rates,
        spec.significant_yes,
        spec.p_values,
    )
    if counted != expected:
        raise RuntimeError(
            f"{spec.dataset_label}: (rows, death rates, Significant=YES, p-values) "
            f"= {counted}, expected {expected}"
        )
    without_rate = [row for row in rows if not row.has_death_rate]
    if any(row.p_value != NOT_AVAILABLE for row in without_rate):
        raise RuntimeError(f"{spec.dataset_label}: a p-value without a death rate")


# --------------------------------------------------------------------------- #
# Medium, environment, reference
# --------------------------------------------------------------------------- #
_ML_PER_L_AS_PERCENT_V_V = 0.1  # 1 mL per liter


def _stock(
    name: str, role: MediaComponentRole, *sources: SourcedValue
) -> MediaComponent:
    """A 1000X stock added at 1 mL per liter, its constituents listed in Table S5."""
    return MediaComponent(
        compound=Compound(name=name),
        role=role,
        concentration=Concentration(
            value=_ML_PER_L_AS_PERCENT_V_V, unit=ConcentrationUnit.percent_v_v
        ),
        definition=ComponentDefinition.composition_deferred,
        provenance=list(sources),
        note="1 mL of the 1000X stock per liter (0.1% v/v). SI Table S5 lists the "
        "stock's constituents and amounts but not the volume those amounts are "
        "dissolved in, so they are not converted to final concentrations here",
    )


def chemostat_medium() -> Media:
    """SI Table S5: the phosphate-limited chemostat medium (glucose 5 g/L)."""
    components = [
        MediaComponent(
            compound=resolved_compound(ingredient.compound),
            role=ingredient.role,
            concentration=Concentration(
                value=ingredient.grams_per_liter, unit=ConcentrationUnit.g_per_l
            ),
            provenance=[ingredient.source, TABLE_S5_BASIS],
        )
        for ingredient in INGREDIENTS
    ]
    components.append(
        _stock(
            "1000X vitamins (Gibney 2013 SI Table S5)",
            MediaComponentRole.vitamin,
            VITAMIN_STOCK,
            VITAMIN_STOCK_RECIPE,
        )
    )
    components.append(
        _stock(
            "1000X metals (Gibney 2013 SI Table S5)",
            MediaComponentRole.trace_element,
            METAL_STOCK,
            METAL_STOCK_RECIPE,
        )
    )
    return Media(
        name="phosphate-limited chemostat medium (Gibney 2013 SI Table S5), liquid",
        state="liquid",
        is_synthetic=True,
        components=components,
        provenance=[MEDIUM_STATEMENT, MEDIUM_DEFERRAL, TABLE_S5_TITLE],
    )


#: The paper's own label of each experiment, written with its en dash.
EXPERIMENT_LABELS: dict[ExperimentKey, str] = {"30-50": "30–50 °C", "37-50": "37–50 °C"}
HEAT_SHOCK_HOURS = 0.25  # the 15-min last point of the fitted time course


def pre_culture(key: ExperimentKey) -> PreCulture:
    """The step that sets the cells' state before the heat shock.

    30-50: 15 h of continuous growth at 30 C (about three doublings, dilution rate
    0.15/h). 37-50: the same culture held a further 1 h at 37 C in the chemostat
    vessel, which is the step stated here.
    """
    medium = chemostat_medium()
    if key == "30-50":
        return PreCulture(
            source=PreCultureSource.timed_culture,
            medium=medium,
            duration_hours=STEADY_STATE.value,
            temperature=Temperature(value=BATCH_PHASE.value),
            source_label=EXPERIMENT_LABELS[key],
            provenance=[BATCH_PHASE, STEADY_STATE, DILUTION_RATE_PER_HOUR],
        )
    return PreCulture(
        source=PreCultureSource.timed_culture,
        medium=medium,
        duration_hours=1.0,
        temperature=Temperature(value=PRETREATMENT_37C.value),
        source_label=EXPERIMENT_LABELS[key],
        provenance=[
            PRETREATMENT_37C,
            BATCH_PHASE,
            STEADY_STATE,
            DILUTION_RATE_PER_HOUR,
        ],
    )


def environment(key: ExperimentKey) -> CultureEnvironment:
    """The 50 C heat shock of a 1-mL aliquot, over the 15-min time course."""
    return CultureEnvironment(
        media=chemostat_medium(),
        temperature=Temperature(value=HEAT_SHOCK.value),
        perturbations=[],
        aerobicity=None,
        duration_hours=HEAT_SHOCK_HOURS,
        culture_format=CultureFormat(
            vessel="microcentrifuge tube",
            working_volume_ul=ALIQUOT.value,
            inoculum_cells=ALIQUOT_CELLS.value,
            endpoint=EndpointRule.fixed_duration,
            provenance=[ALIQUOT, ALIQUOT_CELLS, HEAT_SHOCK, HEAT_RAMP],
        ),
        pre_culture=pre_culture(key),
        provenance_gaps=[
            ProvenanceGap(
                field="aerobicity",
                reason=ProvenanceGapReason.not_reported_by_primary,
                note="the chemostat was sparged with air; the oxygen regime of the "
                "closed 1-mL tube in the 50 C water bath is not stated",
            )
        ],
    )


BACKGROUND_NAME = "prototrophic deletion collection (Gibney 2013)"


def collection_background() -> EukaryoticStrainBackground:
    """What every screened strain carries beyond R64: MATa, the two SGA reporters, his3Δ1."""
    sources = [SCREENED_GENOTYPE, COLLECTION_CROSS]
    alleles = [
        standard_allele("can1Δ::STE2pr-Sp_his5", Zygosity.haploid, provenance=sources),
        standard_allele(
            "lyp1Δ", Zygosity.haploid, provenance=[*sources, HAPLOID_SELECTION]
        ),
        standard_allele("his3Δ1", Zygosity.haploid, provenance=sources),
    ]
    return EukaryoticStrainBackground(
        reference_strain="S288C",
        assembly_set=SGD_S288C_R64,
        name=BACKGROUND_NAME,
        parents=["MATa yfgΔ0::kanMX deletion collection", "ACY742"],
        construction=(
            "MATa deletion collection strains mated to ACY742; diploids sporulated; "
            "MATa haploids selected on -His -Arg -Lys +canavanine +thialysine +G418, "
            "then also without uracil, methionine, cysteine and leucine, then on "
            "minimal medium with G418 (Materials and Methods)"
        ),
        mating_type=HAPLOID_SELECTION.value,
        ploidy="haploid",
        alleles=alleles,
        provenance=[
            SCREENED_GENOTYPE,
            COLLECTION_CROSS,
            HAPLOID_SELECTION,
            PROTOTROPH_SELECTION,
            HO_ALLELE,
        ],
    )


def genome_reference() -> StrainReferenceGenome:
    """The collection's typed background on the S288C R64 assembly set."""
    return StrainReferenceGenome(
        species="Saccharomyces cerevisiae",
        strain=BACKGROUND_NAME,
        ploidy="haploid",
        background=collection_background(),
        assembly_set=SGD_S288C_R64,
        assembly_accession=SGD_S288C_R64_GENBANK_ACCESSION,
    )


UNITS = (
    "released 'Death Rate': slope of the linear regression of log2(barcode frequency "
    "at t min / barcode frequency at 0 min) on time in hours, t = 0, 3, 6, 9, 12, 15 "
    "min at 50 C; frequency = the strain's share of all barcode counts among the "
    "colonies recovered at that time point, so 0 = the strain dies at the pool's rate "
    "and negative = heat sensitive. p-value = bootstrap over the time points (10,000 "
    "resamples), released for the rows it was computed for"
)
UNITS_REFERENCE = (
    "0 = a strain whose share of the surviving pool does not change over the 50 C "
    "time course; the rate is relative to the pooled population by construction (a "
    "frequency), and the paper reports the distribution of death rates centered near 0"
)


def reference(
    key: ExperimentKey, dataset_name: str
) -> StrainEnvironmentResponseExperimentReference:
    """The pooled population in the same heat shock: death rate 0 by construction."""
    return StrainEnvironmentResponseExperimentReference(
        dataset_name=dataset_name,
        genome_reference=genome_reference(),
        environment_reference=environment(key),
        phenotype_reference=EnvironmentResponsePhenotype(
            measurement_type=RELATIVE_FITNESS.value,
            assay_type=AssayType.pooled_survival_barcode,
            environment_response=CENTERED_NEAR_ZERO.value,
            units=UNITS_REFERENCE,
        ),
    )


# --------------------------------------------------------------------------- #
# Per-row builders
# --------------------------------------------------------------------------- #
def stored_orf(released: str) -> str:
    """The release's ORF cell as stored: upper-cased (``YML009c`` -> ``YML009C``)."""
    return released.upper()


def replicate_id(spec: ExperimentSpec, row: ReleaseRow, shared: bool) -> str | None:
    """The row's position in its file, for rows that share an ORF within the file."""
    return f"{spec.dataset_label} row {row.row}" if shared else None


def phenotype(row: ReleaseRow, replicate: str | None) -> EnvironmentResponsePhenotype:
    """The released death rate, with the released p-value where the row has one."""
    p_value = None if row.p_value == NOT_AVAILABLE else float(row.p_value)
    return EnvironmentResponsePhenotype(
        measurement_type=RELATIVE_FITNESS.value,
        assay_type=AssayType.pooled_survival_barcode,
        environment_response=float(row.death_rate),
        environment_response_p_value=p_value,
        n_samples=ONE_CULTURE.value,
        sample_unit=SampleUnit.biological_replicate,
        replicate_id=replicate,
        units=UNITS,
        provenance_gaps=[
            ProvenanceGap(
                field=field,
                reason=ProvenanceGapReason.not_released_by_primary,
                note="one regression slope per strain per experiment; the release "
                "gives a bootstrap p-value and an R-squared, no error of the slope",
            )
            for field in ("environment_response_uncertainty", "environment_response_se")
        ],
    )


def genotype(row: ReleaseRow) -> Genotype:
    """One kanMX deletion of the prototrophic collection, named as the row names it."""
    tag_note = (
        f"the release names the tag this strain was read by ('Barcode Used' = "
        f"{row.barcode_used}) and no barcode sequence"
    )
    return Genotype(
        perturbations=[
            BarcodedKanMxDeletionPerturbation(
                systematic_gene_name=stored_orf(row.orf),
                perturbed_gene_name=row.name,
                collection=COLLECTION.value,
                cassette="kanMX",
                provenance_gaps=[
                    pending_source_review("barcode", GIAEVER_2002, tag_note),
                    pending_source_review("downtag_barcode", GIAEVER_2002, tag_note),
                ],
            )
        ]
    )


# --------------------------------------------------------------------------- #
# Raw mirror
# --------------------------------------------------------------------------- #
def _data_root() -> str:
    """``DATA_ROOT`` from the environment (the mirrors and the build tree live under it)."""
    return os.environ["DATA_ROOT"]


def raw_mirror_dir(data_root: str | None = None) -> Path:
    """``$DATA_ROOT/torchcell-raw/gibneyYeastMetabolicSignaling2013``."""
    return Path(data_root or _data_root()) / RAW_DIR_REL


def load_manifest(data_root: str | None = None) -> Manifest:
    """Read the raw mirror's ``manifest.json`` (the retrieval records)."""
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
class DropRule(BaseModel):
    """One retention rule, the rows it held out, and why."""

    rule: str
    scope: Literal["strain"]
    description: str
    n_records: int
    items: list[str] = []


class DropLog(BaseModel):
    """Released rows, stored records and every held-out row, per build."""

    dataset: str
    source_records: int
    kept_records: int
    dropped_records: int
    unperturbed_records: int
    rules: list[DropRule]


@register_dataset
class HeatShockSurvivalGibney2013Dataset(ExperimentDataset):
    """Gibney 2013: geno x 50 C heat shock -> one strain's released death rate."""

    organism = Organism.scerevisiae

    def __init__(
        self,
        root: str = "data/torchcell/heat_shock_survival_gibney2013",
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
        """Datasets S1 and S2 under their mirror file names."""
        return [spec.raw.filename for spec in EXPERIMENTS]

    def download(self) -> None:
        """Link both data files into ``raw/`` after verifying each against its pin.

        The pin is canonical; the manifest is the retrieval record and must carry the
        same digest, else ``ManifestPinMismatchError`` names both.
        """
        data_root = _data_root()
        manifest = load_manifest(data_root)
        os.makedirs(self.raw_dir, exist_ok=True)
        for spec in EXPERIMENTS:
            raw = spec.raw
            check_manifest_pin(
                raw.raw_rel, manifest_sha256(manifest, raw.raw_rel), raw.sha256
            )
            src = raw_mirror_dir(data_root) / raw.raw_rel
            if not src.exists():
                raise RuntimeError(f"required raw artifact missing from mirror: {src}")
            link_verified(src, osp.join(self.raw_dir, raw.filename), raw.sha256)
        log.info("Gibney 2013 Datasets S1 and S2 linked into %s", self.raw_dir)

    # ---- the file boundary (tests stub these) ------------------------------------ #
    def _read_release(self, spec: ExperimentSpec) -> list[ReleaseRow]:
        return read_release(osp.join(self.raw_dir, spec.raw.filename))

    # ---- build ------------------------------------------------------------------- #
    @post_process
    def process(self) -> None:
        """One record per released row that states a death rate; LMDB + ledger."""
        verify_raw_files(
            self.raw_dir, {spec.raw.filename: spec.raw.sha256 for spec in EXPERIMENTS}
        )
        publication = Publication(doi=DOI, doi_url=f"https://doi.org/{DOI}")

        os.makedirs(self.preprocess_dir, exist_ok=True)
        os.makedirs(self.processed_dir, exist_ok=True)
        env, interned_env = self._open_write_lmdb(osp.join(self.processed_dir, "lmdb"))
        idx = 0
        released = 0
        held_out: list[str] = []
        with env.begin(write=True) as txn, interned_env.begin(write=True) as itxn:
            for spec in EXPERIMENTS:
                rows = self._read_release(spec)
                check_release(spec, rows)
                released += len(rows)
                occurrences = Counter(stored_orf(row.orf) for row in rows)
                experiment_reference = reference(spec.key, self.name)
                experiment_environment = environment(spec.key)
                for row in tqdm(rows, desc=f"gibney2013 {spec.key}"):
                    if not row.has_death_rate:
                        held_out.append(
                            f"{spec.dataset_label} row {row.row}: {row.orf} {row.name}"
                        )
                        continue
                    shared = occurrences[stored_orf(row.orf)] > 1
                    experiment = StrainEnvironmentResponseExperiment(
                        dataset_name=self.name,
                        genotype=genotype(row),
                        environment=experiment_environment,
                        phenotype=phenotype(row, replicate_id(spec, row, shared)),
                    )
                    txn.put(
                        f"{idx}".encode(),
                        self._intern_record(
                            experiment, experiment_reference, publication, itxn
                        ),
                    )
                    idx += 1
        env.close()
        interned_env.close()

        drop_log = self._drop_log(released, idx, held_out)
        with open(osp.join(self.preprocess_dir, "dropped_records.json"), "w") as handle:
            handle.write(drop_log.model_dump_json(indent=2))
        log.info(
            "Gibney2013: %d released rows, %d records, %d rows with no death rate",
            released,
            idx,
            len(held_out),
        )

    def _drop_log(self, released: int, kept: int, held_out: list[str]) -> DropLog:
        """The accounting: released rows = stored records + rows with no death rate."""
        if released != kept + len(held_out):
            raise RuntimeError(
                f"{released} released rows != {kept} records + {len(held_out)} held out"
            )
        return DropLog(
            dataset=self.name,
            source_records=released,
            kept_records=kept,
            dropped_records=len(held_out),
            unperturbed_records=0,
            rules=[
                DropRule(
                    rule=DROP_NO_DEATH_RATE,
                    scope="strain",
                    description=DROP_RULES[DROP_NO_DEATH_RATE],
                    n_records=len(held_out),
                    items=held_out,
                )
            ],
        )

    def preprocess_raw(self, df: Any, preprocess: dict[str, Any] | None = None) -> Any:
        """Preprocessing is handled inside process() for this dataset."""
        return df

    def create_experiment(self) -> None:
        """Experiment construction is handled inline in process() for this dataset."""
        raise NotImplementedError
