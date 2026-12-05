# torchcell/datasets/scerevisiae/lahtvee2017.py
# [[torchcell.datasets.scerevisiae.lahtvee2017]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/datasets/scerevisiae/lahtvee2017.py
# Test file: tests/torchcell/datasets/scerevisiae/test_lahtvee2017.py
r"""Lahtvee 2017 absolute proteome over ten chemostat conditions, and protein turnover.

Lahtvee et al. 2017 (Cell Syst 4:495-504, doi 10.1016/j.cels.2017.03.003) grew
*S. cerevisiae* CEN.PK113-7D in glucose-limited chemostats at a dilution rate of
0.1 h^-1 under a reference condition and nine stress conditions (ethanol at 20, 40 and
60 g/L; NaCl at 0.2, 0.4 and 0.6 M; 33, 36 and 38 C), and quantified absolute protein
abundance with a heavy-lysine spike-in standard calibrated by iBAQ against the UPS2
mix. A second experiment followed heavy lysine into the proteome of the lysine
auxotroph CEN.PK113-7D lys1 deletion strain in the reference chemostat and fitted a
degradation rate per protein.

Two stores, both read from the publisher's supplementary workbooks in the raw mirror
(``$DATA_ROOT/torchcell-raw/lahtveeAbsoluteQuantificationProtein2017/si/``):

``ProteomeLahtvee2017Dataset`` (Table S3, ``si3.xlsx``)
    RECORD = one condition: the wild type in that chemostat, a
    ``ProteinAbundanceExperiment`` whose phenotype maps each released ``Gene ID`` to the
    released "Protein molecules in pgDW" value. Ten columns, ten records, the ``REF``
    column included as a record and also carried as every record's reference.

``ProteinTurnoverLahtvee2017Dataset`` (Table S5, ``si5.xlsx``)
    RECORD = the one turnover experiment: the lys1 deletion strain in the reference
    chemostat with lysine, a ``ProteinTurnoverExperiment`` whose phenotype maps each
    released ``Protein ID`` (a UniProtKB accession, the only identifier every row
    carries) to ``Protein turnover (Kd), 1/h`` with the released 2.5% and 97.5% bounds.

WHAT THE RELEASE CARRIES AND WHAT IS STORED (counts measured on the pinned files).

Table S3 has 2,141 data rows under 2,139 distinct ``Gene ID`` values and 21,410
abundance cells, of which 17,802 are numbers and 3,608 are the string ``NA``.

- ``NA`` is "not quantified in this condition" and is stored as KEY ABSENCE, never a 0.
  292 rows are ``NA`` in all ten conditions and so appear in no record.
- Two rows are released twice, cell for cell identical (``YKR059W`` at sheet rows 1262
  and 1263, ``YPR080W`` at 2101 and 2102). A phenotype is a map keyed by gene, so the
  repeat cannot be a second key; the value is stored once and the repeat is listed in
  the ledger. A repeated ``Gene ID`` whose cells differ stops the build. That leaves
  17,782 stored (gene, condition) values from 17,802 numeric cells, the 20 others being
  the two repeated rows' ten cells each.
- The "log2 Fold Change" block (9 contrasts, 15,693 numeric cells) is NOT stored. Every
  one of those cells equals ``-log10(condition / REF)`` of the abundance columns of the
  same row to within 5e-10, so the block is a function of what is stored, and its header
  ("log2", "X vs REF") states a scale and a direction its values do not have. The
  "adjusted p-value" block (9 contrasts, 14,376 numeric cells) is NOT stored either:
  it belongs to that contrast, and the paper names neither the test nor the correction
  used for the proteome. Both are counted in the ledger and left for an owner decision.

Table S5 has 1,384 rows under 1,384 distinct ``Protein ID`` values; all are stored in
the one record. ``Associated Gene Name`` and ``Associated Gene ID`` read ``XXX`` on 210
rows, which is why the record is keyed by ``Protein ID``. The adjusted p-value, gene
name, gene id and category columns have no field on ``ProteinTurnoverPhenotype``; they
are written verbatim to ``preprocess/lahtvee2017_table_s5_annotations.json`` so the
released accession-to-ORF pairs stay beside the store.

NOT LOADED FROM THIS PAPER, each for a stated reason:

- Table S2 (5,354 transcripts x 10 conditions, mRNA molecules per pgDW): absolute
  molecule counts calibrated by QuantiGene, which ``RNASeqExpressionPhenotype`` cannot
  state (its value field is TPM). It needs a new leaf, which is a schema change.
- Table S4 (protein-mRNA ratio) and Table S6 (translation efficiency): computed from
  Tables S2, S3 and S5 (Equation 11), not measured.
- Table S7 (2,342 reactions x 10 conditions): flux balance analysis output of the
  Yeast 7.6 model, a model estimate.
- Table S11 (1,555 genes, three ``REF`` replicates of mRNA and protein): headed
  ``log10`` but not a constant offset from the Table S2 or S3 ``REF`` values on any
  log scale (the difference from ``log10`` of Table S3 ranges over 0.19 to 6.43), and
  the paper states no unit for it.
- Table S12 (35 chemostats: exchange fluxes and biomass composition): physiology of
  the cultures; no per-culture link to a proteome is released.

IDENTIFIERS AND THE GENOME. The host is CEN.PK113-7D and the reference genome pins the
deposited CEN.PK113-7D assembly. The release writes proteins under S288C systematic
names (Table S3) and UniProtKB accessions (Table S5), because the search database was
the UniProt *S. cerevisiae* reference proteome; they are stored as released and no
annotation is consulted. The turnover strain's deletion is stated only as the gene
symbol ``LYS1``, stored as ``YIR034C`` with a ``gene_symbol`` derived mapping.

REPLICATES. The paper states "ten environmental conditions in triplicate steady-state
experiments" and Table S3 releases one value per protein and condition, with no
dispersion and no per-protein replicate count, so ``n_replicates`` is 3 for every key
and ``protein_abundance_se`` is a typed gap. A protein quantified in fewer than three
of a condition's cultures cannot be told apart in the release; that is flagged here
for review rather than guessed per protein. Turnover was fitted over the samples of two
parallel bioreactors, so ``n_replicates`` is 2 for every protein.
"""

from __future__ import annotations

import json
import logging
import math
import os
import os.path as osp
from collections.abc import Callable, Sequence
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
from torchcell.datamodels.schema import (
    Concentration,
    ConcentrationUnit,
    DeletionPerturbation,
    DerivedIdentifierMapping,
    Environment,
    EnvironmentPerturbationType,
    Experiment,
    ExperimentReference,
    Genotype,
    Media,
    MediaComponent,
    MediaComponentRole,
    ProteinAbundanceExperiment,
    ProteinAbundanceExperimentReference,
    ProteinAbundancePhenotype,
    ProteinTurnoverExperiment,
    ProteinTurnoverExperimentReference,
    ProteinTurnoverPhenotype,
    Publication,
    ReferenceGenome,
    SmallMoleculePerturbation,
    Temperature,
)
from torchcell.datasets.dataset_registry import register_dataset
from torchcell.literature.manifest import Manifest
from torchcell.sequence.genome.registry import (
    SCEREVISIAE_CENPK113_7D,
    SCEREVISIAE_CENPK113_7D_GENBANK_ACCESSION,
)
from torchcell.verification.levels import (
    l0_structural,
    l1_count,
    l2_value_fidelity,
    l3_convention,
    validate_by_type_tag,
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
CITATION_KEY = "lahtveeAbsoluteQuantificationProtein2017"
DOI = "10.1016/j.cels.2017.03.003"
#: PubMed id: NCBI esearch on ``10.1016/j.cels.2017.03.003[doi]`` returns the single id
#: 28365149 (2026-12-05).
PMID = "28365149"
TITLE = (
    "Absolute Quantification of Protein and mRNA Abundances Demonstrate Variability "
    "in Gene-Specific Translation Efficiency in Yeast"
)
RAW_DIR_REL = f"torchcell-raw/{CITATION_KEY}"
PROTEOME_ROOT_REL = "data/torchcell/proteome_lahtvee2017"
TURNOVER_ROOT_REL = "data/torchcell/protein_turnover_lahtvee2017"

PAPER_MD = "paper.md"
#: sha256 of the MinerU OCR of the publisher PDF in the torchcell-library mirror.
PAPER_MD_SHA256 = "04c0affc30091689cf897a07fd2515b6da4eedc0591cb897881c6e87ed306527"


class RawFile(BaseModel):
    """One supplementary workbook: its name in the mirror and what it must hash to."""

    model_config = ConfigDict(frozen=True)

    filename: str
    sha256: str
    bytes: int
    publisher_name: str

    @property
    def raw_rel(self) -> str:
        """Path inside the raw mirror."""
        return f"si/{self.filename}"


#: Table S3 (the publisher's ``mmc3.xlsx``): absolute protein abundance, ten conditions.
TABLE_S3 = RawFile(
    filename="si3.xlsx",
    sha256="cc0d6c0ed6134d6687bb7c19f8c75558dca3a20854607fafc6bff75bd834cf4f",
    bytes=653893,
    publisher_name="mmc3.xlsx",
)
#: Table S5 (the publisher's ``mmc5.xlsx``): fitted protein turnover.
TABLE_S5 = RawFile(
    filename="si5.xlsx",
    sha256="8d65a92ebd4ffb167a2dbc275cdc0c3f289e678a8980a5b902602dec7fd1d361",
    bytes=123328,
    publisher_name="mmc5.xlsx",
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
        ),
    )


# --------------------------------------------------------------------------- #
# Sourced constants (every quote is a verbatim span of paper.md, OCR glyphs kept)
# --------------------------------------------------------------------------- #
HOST_STRAIN = _paper(
    "CEN.PK113-7D",
    "The yeast Saccharomyces cerevisiae CEN.PK113-7D (MATa, MAL2–8c, SUC2) was used "
    "if not stated otherwise.",
)
LYS1_STRAIN = _paper(
    "LYS1",
    "First, a lysine auxotrophic strain was created by deleting the LYS1 gene.",
    note="the deletion is named by gene symbol only; neither the cassette nor a "
    "systematic name is stated",
)
TURNOVER_STRAIN = _paper(
    "CEN.PK113-7D lys1 deletion",
    "Two chemostat experiments were carried out under the previously described "
    "reference conditions with two exceptions: the S. cerevisiae CEN.PK113-7D lysine "
    "auxotrophic strain Dlys1 was used; and the cultivation medium was supplemented "
    "with L-lysine (Sigma-Aldrich, St.",
    note="the OCR prints the Greek capital delta of the strain name as 'D'",
)
DILUTION_RATE_PER_HOUR = _paper(
    0.1,
    "Briefly, ten different environmental conditions were studied at the constant "
    "specific growth rate of $0.1\\mathrm{h}^{-1}$ .",
)
REFERENCE_CONDITION = _paper(
    30.0,
    "In addition to the reference conditions (optimal environmental conditions: "
    "temperature $30^{\\circ}\\mathrm{C},\\mathrm{pH}5.5,\\mathrm{pO}_{2}>30\\%$ "
    "agitation 600 rpm), three stress conditions (ethanol, osmotic pressure and heat) "
    "were applied in three gradual steps until the highest level of stress was reached "
    "while maintaining the chosen specific growth rate.",
    note="30 C, pH 5.5, dissolved oxygen above 30%, 600 rpm; the dissolved oxygen is "
    "stated as a lower bound, not a setpoint, and is the source of 'aerobic'",
)
AEROBICITY = "aerobic"
STRESS_LEVELS = _paper(
    "ethanol 20, 40, 60 g/L; NaCl 0.2, 0.4, 0.6 M; 33, 36, 38 C",
    "Selected stress conditions were the following: Ethanol: 20, 40 and "
    "$60\\mathrm{gL}^{-1}$ osmolarity: 0.2, 0.4, 0.6 M NaCl; temperature: 33, 36, "
    "$38^{\\circ}\\mathrm{C}$ .",
)
BASE_MEDIUM = _paper(
    "10 g glucose, 5 g (NH4)2SO4, 3 g KH2PO4, 0.5 g MgSO4 per litre, 1 mL trace "
    "elements solution, 1 mL vitamin solution",
    "Base medium used contained 10 g glucose, $5\\mathrm{g}\\left(\\mathrm{NH}_{4}"
    "\\right)_{2}\\mathrm{SO}_{4},$ 3 g $\\mathrm{KH_{2}PO_{4}}$ and 0.5 g "
    "$\\mathrm{MgSO_{4}}$ per litre, in addition to 1 mL of trace elements solution "
    "and 1 mL of vitamin solution.",
)
TRACE_ELEMENTS = _paper(
    "trace element stock, per litre",
    "The trace element solution contained, per litre (pH=4): EDTA (sodium salt), 15.0 "
    "g; $\\mathrm{ZnSO_{4}\\cdot7H_{2}O}$ 4.5 g; $\\mathrm{MnCl_{2}\\cdot 2H_{2}O}$ , "
    "0.84 g; $\\mathrm{CoCl_2\\cdot 6H_2O}$ , 0.3 g ; $\\mathrm{CuSO_{4}\\cdot5H_{2}O,"
    "0.3}$ g; $\\mathrm{Na_{2}MoO_{4}\\cdot 2H_{2}O}$ 0.4 g; CaCl2,2H<sub>2</sub>O, "
    "4.5 g; FeSO4,7H2O, 3.0 g; $H_{3}BO_{3}$ , 1.0 g; and KI, 0.10 g.)",
)
VITAMINS = _paper(
    "vitamin stock, per liter",
    "The vitamin solution contained, per liter (pH=6.5): biotin, 0.05 g; p-amino "
    "benzoic acid, 0.2 g; nicotinic acid, 1 g; Ca-pantothenate, 1 g; pyridoxine-HCl, "
    "1 g; thiamine-HCl, 1 g and myo-inositol, 25 g.",
)
LYSINE_LIMITATION = _paper(
    0.22,
    "By using pulse experiments and metabolite measurements, it was determined that "
    "the combination of $10\\mathrm{gL}^{-1}$ glucose and 0.22 g L $^{-1}$ of Lysine "
    "resulted in double substrate limitation under the studied chemostat conditions.",
)
HEAVY_LYSINE_SWITCH = _paper(
    "heavy 13C, 15N lysine replaces unlabelled lysine at steady state",
    "When the culture was in a steady state, media containing unlabelled Lysine was "
    "replaced with the media containing heavy 13<sub>C</sub>, 15<sub>N</sub>-<sub>L"
    "</sub>ysine (Cambridge Laboratories).",
)
HEAVY_LYSINE_REAGENT = _paper(
    "L-lysine-13C6,15N2",
    "| L-LYSINE:2HCL (13C6, 99%; 15N2, 99%) | Cambridge Isotope Laboratories | "
    "CNLM-291-H-PK |",
    note="the Key Resources Table row that names the isotopologue the Methods call "
    "'heavy 13C, 15N-Lysine'; the reagent is the dihydrochloride salt, and the paper "
    "does not say whether 0.22 g/L is the mass of the salt or of lysine",
)
TURNOVER_SAMPLING = _paper(
    2,
    "Sampling from two parallel bioreactors was carried out sequentially in which "
    "samples from the first bioreactor were collected at 0.5, 1.5, 2.5, 4, 6, 8, 10 "
    "and 12 hours and at 1, 2, 3, 5, 7, 9, 11 and 13 hours after the light medium was "
    "sampled and the medium from the second bioreactor was changed.",
    note="two bioreactors, the independent cultures behind each fitted rate; the "
    "Results count 18 time points and this sentence lists 16",
)
TRIPLICATE = _paper(
    3,
    "we measured the absolute levels of individual transcripts and proteins in S. "
    "cerevisiae grown under ten environmental conditions in triplicate steady-state "
    "experiments at a constant specific growth rate.",
    note="the design count; Table S3 releases no per-protein replicate count",
)
IBAQ = _paper(
    "iBAQ",
    "The peak intensity-based absolute quantification method iBAQ was chosen for "
    "protein quantification(Schwanhausser et al.",
)
SPIKE_IN_CALIBRATION = _paper(
    "UPS2-calibrated iBAQ of the heavy standard, then H/L ratios",
    "This regression was then used to derive all other protein absolute quantities "
    "using their iBAQ intensities.",
)
PER_PG_DRY_WEIGHT = _paper(
    "molecules per pg dry weight",
    "We quantified the total amounts of mRNA and proteins per picogram of dry cellular "
    "weight (DW) to allow for a cell-size-independent comparison under different "
    "environmental conditions.",
)
TURNOVER_MODEL = _paper(
    "k_deg fitted with the lysine pool's labelling rate",
    "Parameter a is common for all the proteins and is calculated based on fitting "
    "time-dependent intracellular lysine labelling pattern to the Equation 2.",
)
TURNOVER_INTERVAL = _paper(
    0.95,
    "For every fitted line 95% confidence intervals were calculated (2.5%–97.5% "
    "confidence interval) and lower bounds (LB) and upper bounds (UB) were determined "
    "with a median value of 36% (Table S5 and Figure S3).",
)

SOURCED_VALUES: tuple[SourcedValue, ...] = (
    HOST_STRAIN,
    LYS1_STRAIN,
    TURNOVER_STRAIN,
    DILUTION_RATE_PER_HOUR,
    REFERENCE_CONDITION,
    STRESS_LEVELS,
    BASE_MEDIUM,
    TRACE_ELEMENTS,
    VITAMINS,
    LYSINE_LIMITATION,
    HEAVY_LYSINE_SWITCH,
    HEAVY_LYSINE_REAGENT,
    TURNOVER_SAMPLING,
    TRIPLICATE,
    IBAQ,
    SPIKE_IN_CALIBRATION,
    PER_PG_DRY_WEIGHT,
    TURNOVER_MODEL,
    TURNOVER_INTERVAL,
)
"""Every sourced value of this module, for the quote check against the mirror."""

PROTEOME_MEASUREMENT_TYPE = (
    "silac_spike_in_ibaq_ups2_calibrated_protein_molecules_per_pg_dry_weight"
)
TURNOVER_MEASUREMENT_TYPE = (
    "pulse_silac_lys8_chemostat_degradation_rate_per_hour_lysine_pool_corrected"
)
TURNOVER_INTERVAL_METHOD = "curve_fit_confidence_interval_2.5_to_97.5_percent"

# --------------------------------------------------------------------------- #
# Medium
# --------------------------------------------------------------------------- #
_GL = ConcentrationUnit.g_per_l
_UGML = ConcentrationUnit.ug_per_ml

#: The four salts and the carbon source the paper gives per litre of medium.
_BASE_COMPONENTS: tuple[tuple[str, MediaComponentRole, float], ...] = (
    ("D-glucose", MediaComponentRole.carbon_source, 10.0),
    ("ammonium sulfate", MediaComponentRole.nitrogen_source, 5.0),
    ("potassium dihydrogen phosphate", MediaComponentRole.bulk_salt, 3.0),
    ("magnesium sulfate", MediaComponentRole.bulk_salt, 0.5),
)
#: Trace element stock, g per litre of STOCK, as the paper lists it.
_TRACE_STOCK: tuple[tuple[str, float], ...] = (
    ("EDTA (sodium salt)", 15.0),
    ("zinc sulfate heptahydrate", 4.5),
    ("manganese(II) chloride dihydrate", 0.84),
    ("cobalt(II) chloride hexahydrate", 0.3),
    ("copper(II) sulfate pentahydrate", 0.3),
    ("sodium molybdate dihydrate", 0.4),
    ("calcium chloride dihydrate", 4.5),
    ("iron(II) sulfate heptahydrate", 3.0),
    ("boric acid", 1.0),
    ("potassium iodide", 0.10),
)
#: Vitamin stock, g per liter of STOCK, as the paper lists it.
_VITAMIN_STOCK: tuple[tuple[str, float], ...] = (
    ("biotin", 0.05),
    ("4-aminobenzoic acid", 0.2),
    ("nicotinic acid", 1.0),
    ("calcium pantothenate", 1.0),
    ("pyridoxine hydrochloride", 1.0),
    ("thiamine hydrochloride", 1.0),
    ("myo-inositol", 25.0),
)
_STOCK_NOTE = (
    "the stock holds {grams} g per litre and 1 mL of stock goes into 1 L of medium, "
    "so the medium holds {grams} mg/L, written here as ug/mL"
)


def _stock_component(
    name: str, grams: float, role: MediaComponentRole, source: SourcedValue
) -> MediaComponent:
    """One stock ingredient at its concentration in the medium (stock diluted 1:1000)."""
    return MediaComponent(
        compound=resolved_compound(name),
        role=role,
        concentration=Concentration(value=grams, unit=_UGML),
        provenance=[BASE_MEDIUM, source],
        note=_STOCK_NOTE.format(grams=grams),
    )


def _mineral_components() -> list[MediaComponent]:
    """The base medium: four per-litre ingredients and the two expanded stocks."""
    base = [
        MediaComponent(
            compound=resolved_compound(name),
            role=role,
            concentration=Concentration(value=grams, unit=_GL),
            provenance=[BASE_MEDIUM],
        )
        for name, role, grams in _BASE_COMPONENTS
    ]
    trace = [
        _stock_component(name, grams, MediaComponentRole.trace_element, TRACE_ELEMENTS)
        for name, grams in _TRACE_STOCK
    ]
    vitamins = [
        _stock_component(name, grams, MediaComponentRole.vitamin, VITAMINS)
        for name, grams in _VITAMIN_STOCK
    ]
    return [*base, *trace, *vitamins]


LAHTVEE_MINERAL = Media(
    name="glucose-limited minimal mineral chemostat medium (Lahtvee 2017), liquid",
    state="liquid",
    is_synthetic=True,
    components=_mineral_components(),
    provenance=[BASE_MEDIUM, TRACE_ELEMENTS, VITAMINS, REFERENCE_CONDITION],
)
"""The chemostat feed of all ten proteome conditions, every ingredient as stated."""

HEAVY_LYSINE = str(HEAVY_LYSINE_REAGENT.value)

LAHTVEE_MINERAL_LYS8 = Media(
    name="glucose- and lysine-limited minimal mineral chemostat medium with 0.22 g/L "
    "heavy lysine (Lahtvee 2017), liquid",
    state="liquid",
    is_synthetic=True,
    components=[
        *_mineral_components(),
        MediaComponent(
            compound=resolved_compound(HEAVY_LYSINE),
            role=MediaComponentRole.amino_acid,
            concentration=Concentration(value=0.22, unit=_GL),
            provenance=[LYSINE_LIMITATION, HEAVY_LYSINE_SWITCH, HEAVY_LYSINE_REAGENT],
            note="the steady state was reached on unlabelled L-lysine at the same "
            "0.22 g/L; the feed was switched to the heavy isotopologue at t = 0 of "
            "the 13 h sampling window",
        ),
    ],
    provenance=[
        BASE_MEDIUM,
        LYSINE_LIMITATION,
        HEAVY_LYSINE_SWITCH,
        HEAVY_LYSINE_REAGENT,
    ],
)
"""The turnover chemostat's feed after the switch to heavy lysine."""


# --------------------------------------------------------------------------- #
# Conditions
# --------------------------------------------------------------------------- #
class ConditionSpec(BaseModel):
    """One Table S3 abundance column and the chemostat it names."""

    model_config = ConfigDict(frozen=True)

    column: str
    temperature_c: float
    compound: str | None = None
    dose: float | None = None
    unit: ConcentrationUnit | None = None


REFERENCE_COLUMN = "REF"
#: The ten abundance columns in sheet order, headers verbatim (two spaces after EtOH).
CONDITIONS: tuple[ConditionSpec, ...] = (
    ConditionSpec(column=REFERENCE_COLUMN, temperature_c=30.0),
    ConditionSpec(
        column="EtOH  20g/L", temperature_c=30.0, compound="ethanol", dose=20, unit=_GL
    ),
    ConditionSpec(
        column="EtOH  40g/L", temperature_c=30.0, compound="ethanol", dose=40, unit=_GL
    ),
    ConditionSpec(
        column="EtOH  60g/L", temperature_c=30.0, compound="ethanol", dose=60, unit=_GL
    ),
    ConditionSpec(
        column="Osmo 0.2 M (NaCl)",
        temperature_c=30.0,
        compound="sodium chloride",
        dose=0.2,
        unit=ConcentrationUnit.molar,
    ),
    ConditionSpec(
        column="Osmo 0.4 M (NaCl)",
        temperature_c=30.0,
        compound="sodium chloride",
        dose=0.4,
        unit=ConcentrationUnit.molar,
    ),
    ConditionSpec(
        column="Osmo 0.6 M (NaCl)",
        temperature_c=30.0,
        compound="sodium chloride",
        dose=0.6,
        unit=ConcentrationUnit.molar,
    ),
    ConditionSpec(column="Temp 33C", temperature_c=33.0),
    ConditionSpec(column="Temp 36C", temperature_c=36.0),
    ConditionSpec(column="Temp 38C", temperature_c=38.0),
)
CONDITION_COLUMNS: tuple[str, ...] = tuple(spec.column for spec in CONDITIONS)


def environment(spec: ConditionSpec) -> Environment:
    """The chemostat of one Table S3 column: medium, temperature, the added stressor."""
    perturbations: list[EnvironmentPerturbationType] = []
    if spec.compound is not None:
        perturbations.append(
            SmallMoleculePerturbation(
                compound=resolved_compound(spec.compound),
                concentration=Concentration(value=spec.dose, unit=spec.unit),
            )
        )
    return Environment(
        media=LAHTVEE_MINERAL,
        temperature=Temperature(value=spec.temperature_c),
        perturbations=perturbations,
        aerobicity=AEROBICITY,
        dilution_rate_per_hour=DILUTION_RATE_PER_HOUR.value,
    )


def check_environments_distinct(environments: dict[str, Environment]) -> None:
    """Refuse two columns whose environments serialize to the same bytes."""
    seen: dict[str, str] = {}
    for column, env in environments.items():
        key = env.model_dump_json()
        if key in seen:
            raise RuntimeError(
                f"{column!r} and {seen[key]!r} serialize to one environment, so their "
                "records would not be distinguishable"
            )
        seen[key] = column


def turnover_environment() -> Environment:
    """The reference chemostat with heavy lysine, the turnover experiment's culture."""
    return Environment(
        media=LAHTVEE_MINERAL_LYS8,
        temperature=Temperature(value=REFERENCE_CONDITION.value),
        aerobicity=AEROBICITY,
        dilution_rate_per_hour=DILUTION_RATE_PER_HOUR.value,
    )


# --------------------------------------------------------------------------- #
# Strains
# --------------------------------------------------------------------------- #
GENOME_REFERENCE = ReferenceGenome(
    species="Saccharomyces cerevisiae",
    strain=HOST_STRAIN.value,
    ploidy="haploid",
    assembly_set=SCEREVISIAE_CENPK113_7D,
    assembly_accession=SCEREVISIAE_CENPK113_7D_GENBANK_ACCESSION,
)
"""CEN.PK113-7D on its own deposited assembly (ASM257140v2)."""

LYS1_SYSTEMATIC_NAME = "YIR034C"


def lys1_deletion() -> DeletionPerturbation:
    """The lysine auxotroph's deletion, named by the paper as the symbol ``LYS1``."""
    return DeletionPerturbation(
        systematic_gene_name=LYS1_SYSTEMATIC_NAME,
        perturbed_gene_name=str(LYS1_STRAIN.value),
        identifier_mapping=DerivedIdentifierMapping(
            source_identifier=str(LYS1_STRAIN.value), route="gene_symbol"
        ),
        description="Deletion of LYS1; the paper names no cassette or marker",
    )


# --------------------------------------------------------------------------- #
# Reading the workbooks
# --------------------------------------------------------------------------- #
class SheetLayoutError(ValueError):
    """A workbook does not have the layout this loader was written against."""


RELEASE_MISSING = "NA"
S3_SHEET = "SI_Table3"
S3_TITLE_PREFIX = "Table S3. Quantitative proteome abundances in yeast"
S3_ID_HEADER = "Gene ID"
S3_UNIT = "Protein molecules in pgDW"
S3_FOLD_CHANGE_LABEL = "log2 Fold Change"
S3_P_VALUE_LABEL = "adjusted p-value"
S3_N_CONTRASTS = 9
S3_FIRST_DATA_ROW = 5
S3_FOLD_CHANGE_START = 1 + len(CONDITIONS)
S3_P_VALUE_START = S3_FOLD_CHANGE_START + S3_N_CONTRASTS
S3_N_COLUMNS = S3_P_VALUE_START + S3_N_CONTRASTS

S5_SHEET = "SI_Table5"
S5_TITLE_PREFIX = "Table S5. Calculated protein turnover (Kd)"
S5_HEADER: tuple[str, ...] = (
    "Protein ID",
    "Protein turnover (Kd), 1/h",
    "adjusted p-value",
    "Associated Gene Name",
    "Category",
    "Associated Gene ID",
    "Kd LB,  1/h (2.5% CI)",
    "Kd UB, 1/h (97.5% CI)",
)
S5_FIRST_DATA_ROW = 4


class AbundanceRow(BaseModel):
    """One Table S3 data row: the gene id and its ten abundance cells."""

    model_config = ConfigDict(frozen=True)

    sheet_row: int
    gene_id: str
    abundance: dict[str, float | None]
    n_fold_change_cells: int
    n_p_value_cells: int


class TurnoverRow(BaseModel):
    """One Table S5 data row, every released column."""

    model_config = ConfigDict(frozen=True)

    sheet_row: int
    protein_id: str
    kd_per_hour: float
    adjusted_p_value: float
    gene_name: str
    category: str
    gene_id: str
    kd_lower: float
    kd_upper: float


def _sheet_rows(path: str | Path, sheet: str) -> list[tuple[Any, ...]]:
    """Every row of one worksheet as cell values."""
    book = openpyxl.load_workbook(path, read_only=True, data_only=True)
    if sheet not in book.sheetnames:
        raise SheetLayoutError(f"{path} has no sheet {sheet!r}: {book.sheetnames}")
    rows = [tuple(row) for row in book[sheet].iter_rows(values_only=True)]
    book.close()
    return rows


def _number_or_missing(cell: Any, where: str) -> float | None:
    """A numeric cell as a float, ``NA`` as ``None``; anything else is refused."""
    if isinstance(cell, bool) or cell is None:
        raise SheetLayoutError(f"{where}: unexpected cell {cell!r}")
    if isinstance(cell, (int, float)):
        return float(cell)
    if cell == RELEASE_MISSING:
        return None
    raise SheetLayoutError(f"{where}: unexpected cell {cell!r}")


def _number(cell: Any, where: str) -> float:
    """A numeric cell as a finite float; anything else is refused."""
    if isinstance(cell, bool) or not isinstance(cell, (int, float)):
        raise SheetLayoutError(f"{where}: expected a number, got {cell!r}")
    if not math.isfinite(cell):
        raise SheetLayoutError(f"{where}: expected a finite number, got {cell!r}")
    return float(cell)


def read_table_s3(path: str | Path) -> list[AbundanceRow]:
    """Table S3 as released: one row per data row, ``NA`` cells as ``None``."""
    rows = _sheet_rows(path, S3_SHEET)
    title, header, units = rows[0], rows[2], rows[3]
    if not str(title[0]).startswith(S3_TITLE_PREFIX):
        raise SheetLayoutError(f"Table S3 title reads {title[0]!r}")
    if header[0] != S3_ID_HEADER or header[1:S3_FOLD_CHANGE_START] != CONDITION_COLUMNS:
        raise SheetLayoutError(f"Table S3 header reads {header[:S3_FOLD_CHANGE_START]}")
    blocks = (units[1], units[S3_FOLD_CHANGE_START], units[S3_P_VALUE_START])
    if blocks != (S3_UNIT, S3_FOLD_CHANGE_LABEL, S3_P_VALUE_LABEL):
        raise SheetLayoutError(f"Table S3 block labels read {blocks}")
    out: list[AbundanceRow] = []
    for offset, row in enumerate(rows[S3_FIRST_DATA_ROW - 1 :]):
        sheet_row = S3_FIRST_DATA_ROW + offset
        if len(row) != S3_N_COLUMNS or not isinstance(row[0], str):
            raise SheetLayoutError(f"Table S3 row {sheet_row}: {row[:2]}")
        where = f"Table S3 row {sheet_row}"
        cells = [_number_or_missing(cell, where) for cell in row[1:]]
        abundance = cells[: len(CONDITIONS)]
        fold_change = cells[len(CONDITIONS) : len(CONDITIONS) + S3_N_CONTRASTS]
        p_value = cells[len(CONDITIONS) + S3_N_CONTRASTS :]
        out.append(
            AbundanceRow(
                sheet_row=sheet_row,
                gene_id=row[0],
                abundance=dict(zip(CONDITION_COLUMNS, abundance, strict=True)),
                n_fold_change_cells=sum(v is not None for v in fold_change),
                n_p_value_cells=sum(v is not None for v in p_value),
            )
        )
    return out


def read_table_s5(path: str | Path) -> list[TurnoverRow]:
    """Table S5 as released: one row per protein, every column."""
    rows = _sheet_rows(path, S5_SHEET)
    title, header = rows[0], rows[2]
    if not str(title[0]).startswith(S5_TITLE_PREFIX):
        raise SheetLayoutError(f"Table S5 title reads {title[0]!r}")
    if header[: len(S5_HEADER)] != S5_HEADER:
        raise SheetLayoutError(f"Table S5 header reads {header}")
    out: list[TurnoverRow] = []
    for offset, row in enumerate(rows[S5_FIRST_DATA_ROW - 1 :]):
        sheet_row = S5_FIRST_DATA_ROW + offset
        where = f"Table S5 row {sheet_row}"
        text = [row[0], row[3], row[4], row[5]]
        if not all(isinstance(cell, str) and cell for cell in text):
            raise SheetLayoutError(f"{where}: {row[:6]}")
        out.append(
            TurnoverRow(
                sheet_row=sheet_row,
                protein_id=row[0],
                kd_per_hour=_number(row[1], where),
                adjusted_p_value=_number(row[2], where),
                gene_name=row[3],
                category=row[4],
                gene_id=row[5],
                kd_lower=_number(row[6], where),
                kd_upper=_number(row[7], where),
            )
        )
    return out


# --------------------------------------------------------------------------- #
# Release accounting
# --------------------------------------------------------------------------- #
EXPECTED_S3_ROWS = 2141
EXPECTED_S3_GENE_IDS = 2139
EXPECTED_S3_NUMERIC_CELLS = 17802
EXPECTED_S3_STORED_VALUES = 17782
EXPECTED_S3_FOLD_CHANGE_CELLS = 15693
EXPECTED_S3_P_VALUE_CELLS = 14376
EXPECTED_PROTEOME_RECORDS = 10
EXPECTED_S5_ROWS = 1384
EXPECTED_TURNOVER_RECORDS = 1


class RepeatedRow(BaseModel):
    """A ``Gene ID`` Table S3 releases on more than one row, cell for cell identical."""

    gene_id: str
    sheet_rows: list[int]


class ColumnsNotStored(BaseModel):
    """A released block of columns the store does not carry, with its count and why."""

    block: str
    n_numeric_cells: int
    reason: str


class ProteomeLedger(BaseModel):
    """What Table S3 released and what the store holds."""

    n_release_rows: int
    n_gene_ids: int
    repeated_rows: list[RepeatedRow]
    n_rows_without_abundance: int
    n_numeric_abundance_cells: int
    n_missing_abundance_cells: int
    n_stored_values: int
    n_values_per_condition: dict[str, int]
    n_records: int
    columns_not_stored: list[ColumnsNotStored]


class TurnoverLedger(BaseModel):
    """What Table S5 released and what the store holds."""

    n_release_rows: int
    n_protein_ids: int
    n_rows_without_gene_id: int
    n_stored_values: int
    n_records: int
    columns_not_in_record: list[str]


FOLD_CHANGE_REASON = (
    "every cell equals -log10(condition / REF) of the stored abundance columns to "
    "within 5e-10, under a header that reads 'log2 Fold Change' and 'X vs REF'; a "
    "function of stored values whose released label states another scale and direction"
)
P_VALUE_REASON = (
    "the adjusted p-value of the fold-change contrast; the paper names neither the "
    "test nor the multiple-testing correction used for the proteome, and no class "
    "carries a p-value without its fold change"
)
MISSING_GENE_ID = "XXX"


def unique_rows(
    rows: Sequence[AbundanceRow],
) -> tuple[list[AbundanceRow], list[RepeatedRow]]:
    """The first row of each ``Gene ID``, and the ids released on more than one row.

    A repeat is kept out of the profile only when it is identical in every abundance
    cell; a repeated id with different cells is two measurements under one key, which a
    map cannot hold, so the build stops.
    """
    first: dict[str, AbundanceRow] = {}
    repeats: dict[str, list[int]] = {}
    for row in rows:
        seen = first.get(row.gene_id)
        if seen is None:
            first[row.gene_id] = row
            continue
        if seen.abundance != row.abundance:
            raise RuntimeError(
                f"Table S3 releases {row.gene_id!r} on rows {seen.sheet_row} and "
                f"{row.sheet_row} with different abundance cells"
            )
        repeats.setdefault(row.gene_id, [seen.sheet_row]).append(row.sheet_row)
    repeated = [RepeatedRow(gene_id=g, sheet_rows=r) for g, r in repeats.items()]
    return list(first.values()), repeated


def proteome_ledger(rows: Sequence[AbundanceRow]) -> ProteomeLedger:
    """Count Table S3 against what the ten records hold."""
    kept, repeated = unique_rows(rows)
    numeric = sum(v is not None for row in rows for v in row.abundance.values())
    per_condition = {
        column: sum(row.abundance[column] is not None for row in kept)
        for column in CONDITION_COLUMNS
    }
    return ProteomeLedger(
        n_release_rows=len(rows),
        n_gene_ids=len(kept),
        repeated_rows=repeated,
        n_rows_without_abundance=sum(
            all(v is None for v in row.abundance.values()) for row in rows
        ),
        n_numeric_abundance_cells=numeric,
        n_missing_abundance_cells=len(rows) * len(CONDITIONS) - numeric,
        n_stored_values=sum(per_condition.values()),
        n_values_per_condition=per_condition,
        n_records=len(CONDITIONS),
        columns_not_stored=[
            ColumnsNotStored(
                block=S3_FOLD_CHANGE_LABEL,
                n_numeric_cells=sum(row.n_fold_change_cells for row in rows),
                reason=FOLD_CHANGE_REASON,
            ),
            ColumnsNotStored(
                block=S3_P_VALUE_LABEL,
                n_numeric_cells=sum(row.n_p_value_cells for row in rows),
                reason=P_VALUE_REASON,
            ),
        ],
    )


def check_table_s3(ledger: ProteomeLedger) -> None:
    """Hold the pinned Table S3 to the counts this module states."""
    found = (
        ledger.n_release_rows,
        ledger.n_gene_ids,
        ledger.n_numeric_abundance_cells,
        ledger.n_stored_values,
        ledger.columns_not_stored[0].n_numeric_cells,
        ledger.columns_not_stored[1].n_numeric_cells,
    )
    expected = (
        EXPECTED_S3_ROWS,
        EXPECTED_S3_GENE_IDS,
        EXPECTED_S3_NUMERIC_CELLS,
        EXPECTED_S3_STORED_VALUES,
        EXPECTED_S3_FOLD_CHANGE_CELLS,
        EXPECTED_S3_P_VALUE_CELLS,
    )
    if found != expected:
        raise RuntimeError(f"Table S3 counts {found}, the module states {expected}")


def check_table_s5(rows: Sequence[TurnoverRow]) -> None:
    """Hold the pinned Table S5 to the row count this module states."""
    if len(rows) != EXPECTED_S5_ROWS:
        raise RuntimeError(
            f"Table S5 has {len(rows)} rows, the module states {EXPECTED_S5_ROWS}"
        )


def check_turnover_rows(rows: Sequence[TurnoverRow]) -> None:
    """Refuse a repeated ``Protein ID`` or a rate outside its own released bounds."""
    ids = [row.protein_id for row in rows]
    if len(set(ids)) != len(ids):
        repeated = sorted({i for i in ids if ids.count(i) > 1})
        raise RuntimeError(f"Table S5 repeats Protein ID(s) {repeated[:5]}")
    for row in rows:
        if not row.kd_lower <= row.kd_per_hour <= row.kd_upper:
            raise RuntimeError(
                f"Table S5 row {row.sheet_row}: Kd {row.kd_per_hour} is outside its "
                f"bounds [{row.kd_lower}, {row.kd_upper}]"
            )


# --------------------------------------------------------------------------- #
# Phenotypes
# --------------------------------------------------------------------------- #
SE_GAP = ProvenanceGap(
    field="protein_abundance_se",
    reason=ProvenanceGapReason.not_released_by_primary,
    looked_in=Provenance(
        source_uri=TABLE_S3.raw_rel, citation_key=CITATION_KEY, sha256=TABLE_S3.sha256
    ),
    note="Table S3 releases one value per protein and condition and no dispersion; "
    "the paper reports only a proteome-wide figure ('the average SD of the residuals "
    "was 87.4%')",
)


def abundance_phenotype(
    rows: Sequence[AbundanceRow], column: str
) -> ProteinAbundancePhenotype:
    """One condition's profile over the genes Table S3 quantifies in that column."""
    abundance = {
        row.gene_id: value
        for row in rows
        if (value := row.abundance[column]) is not None
    }
    return ProteinAbundancePhenotype(
        protein_abundance=abundance,
        protein_abundance_se=None,
        n_replicates=dict.fromkeys(abundance, int(TRIPLICATE.value)),
        measurement_type=PROTEOME_MEASUREMENT_TYPE,
        provenance_gaps=[SE_GAP],
    )


def turnover_phenotype(rows: Sequence[TurnoverRow]) -> ProteinTurnoverPhenotype:
    """The fitted degradation rates with their released 2.5% and 97.5% bounds."""
    keys = [row.protein_id for row in rows]
    return ProteinTurnoverPhenotype(
        degradation_rate={row.protein_id: row.kd_per_hour for row in rows},
        degradation_rate_lower={row.protein_id: row.kd_lower for row in rows},
        degradation_rate_upper={row.protein_id: row.kd_upper for row in rows},
        confidence_level=float(TURNOVER_INTERVAL.value),
        interval_method=TURNOVER_INTERVAL_METHOD,
        n_replicates=dict.fromkeys(keys, int(TURNOVER_SAMPLING.value)),
        measurement_type=TURNOVER_MEASUREMENT_TYPE,
    )


def publication() -> Publication:
    """The paper."""
    return Publication(
        pubmed_id=PMID,
        pubmed_url=f"https://pubmed.ncbi.nlm.nih.gov/{PMID}/",
        doi=DOI,
        doi_url=f"https://doi.org/{DOI}",
    )


# --------------------------------------------------------------------------- #
# Raw mirror
# --------------------------------------------------------------------------- #
def _data_root() -> str:
    """``DATA_ROOT`` from the environment (the mirrors and the build tree live there)."""
    return os.environ["DATA_ROOT"]


def raw_mirror_dir(data_root: str | None = None) -> Path:
    """``$DATA_ROOT/torchcell-raw/lahtveeAbsoluteQuantificationProtein2017``."""
    return Path(data_root or _data_root()) / RAW_DIR_REL


def load_manifest(data_root: str | None = None) -> Manifest:
    """Read the raw mirror's ``manifest.json`` (the retrieval record of each file)."""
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


class _LahtveeDataset(ExperimentDataset):
    """What the two stores share: one pinned workbook linked from the raw mirror."""

    raw_file: RawFile

    def __init__(
        self,
        root: str,
        io_workers: int = 0,
        transform: Callable[..., Any] | None = None,
        pre_transform: Callable[..., Any] | None = None,
        **kwargs: Any,
    ) -> None:
        """Initialize the dataset (no genome: every identifier is stored as released)."""
        super().__init__(root, io_workers, transform, pre_transform, **kwargs)

    @property
    def raw_file_names(self) -> list[str]:
        """The one supplementary workbook the store reads."""
        return [self.raw_file.filename]

    def download(self) -> None:
        """Link the workbook into ``raw/`` after verifying it against its pin.

        The pin is canonical; the manifest is the retrieval record and must carry the
        same digest, else ``ManifestPinMismatchError`` names both.
        """
        data_root = _data_root()
        raw = self.raw_file
        check_manifest_pin(
            raw.raw_rel,
            manifest_sha256(load_manifest(data_root), raw.raw_rel),
            raw.sha256,
        )
        src = raw_mirror_dir(data_root) / raw.raw_rel
        if not src.exists():
            raise RuntimeError(f"required raw artifact missing from mirror: {src}")
        os.makedirs(self.raw_dir, exist_ok=True)
        link_verified(src, osp.join(self.raw_dir, raw.filename), raw.sha256)
        log.info("Lahtvee 2017 %s linked into %s", raw.filename, self.raw_dir)

    def preprocess_raw(self, df: Any, preprocess: dict[str, Any] | None = None) -> Any:
        """Preprocessing is handled inside process() for this dataset."""
        return df

    def create_experiment(self) -> None:
        """Experiment construction is handled inline in process() for this dataset."""
        raise NotImplementedError


@register_dataset
class ProteomeLahtvee2017Dataset(_LahtveeDataset):
    """Lahtvee 2017 Table S3: wild type x chemostat condition -> absolute proteome."""

    organism = Organism.scerevisiae
    raw_file = TABLE_S3
    #: Every record is the unperturbed wild type, so the store has no gene set.
    has_gene_perturbations = False

    def __init__(
        self,
        root: str = PROTEOME_ROOT_REL,
        io_workers: int = 0,
        transform: Callable[..., Any] | None = None,
        pre_transform: Callable[..., Any] | None = None,
        **kwargs: Any,
    ) -> None:
        """Initialize the proteome store."""
        super().__init__(root, io_workers, transform, pre_transform, **kwargs)

    @property
    def experiment_class(self) -> type[Experiment]:
        """Experiment schema class produced by this dataset."""
        return ProteinAbundanceExperiment

    @property
    def reference_class(self) -> type[ExperimentReference]:
        """Experiment-reference schema class produced by this dataset."""
        return ProteinAbundanceExperimentReference

    @post_process
    def process(self) -> None:
        """One record per Table S3 abundance column; LMDB plus the ledger."""
        verify_raw_files(self.raw_dir, {TABLE_S3.filename: TABLE_S3.sha256})
        rows = read_table_s3(osp.join(self.raw_dir, TABLE_S3.filename))
        ledger = proteome_ledger(rows)
        check_table_s3(ledger)
        kept, _ = unique_rows(rows)
        environments = {spec.column: environment(spec) for spec in CONDITIONS}
        check_environments_distinct(environments)
        reference = ProteinAbundanceExperimentReference(
            dataset_name=self.name,
            genome_reference=GENOME_REFERENCE,
            environment_reference=environments[REFERENCE_COLUMN],
            phenotype_reference=abundance_phenotype(kept, REFERENCE_COLUMN),
        )
        pub = publication()

        os.makedirs(self.preprocess_dir, exist_ok=True)
        os.makedirs(self.processed_dir, exist_ok=True)
        with open(
            osp.join(self.preprocess_dir, "lahtvee2017_proteome_ledger.json"), "w"
        ) as handle:
            handle.write(ledger.model_dump_json(indent=2))
        env, interned_env = self._open_write_lmdb(osp.join(self.processed_dir, "lmdb"))
        with env.begin(write=True) as txn, interned_env.begin(write=True) as itxn:
            for idx, spec in enumerate(tqdm(CONDITIONS, desc="lahtvee2017 proteome")):
                experiment = ProteinAbundanceExperiment(
                    dataset_name=self.name,
                    genotype=Genotype(perturbations=[]),
                    environment=environments[spec.column],
                    phenotype=abundance_phenotype(kept, spec.column),
                )
                txn.put(
                    f"{idx}".encode(),
                    self._intern_record(experiment, reference, pub, itxn),
                )
        env.close()
        interned_env.close()
        log.info(
            "Lahtvee 2017 proteome: %d records, %d values from %d released rows",
            ledger.n_records,
            ledger.n_stored_values,
            ledger.n_release_rows,
        )


@register_dataset
class ProteinTurnoverLahtvee2017Dataset(_LahtveeDataset):
    """Lahtvee 2017 Table S5: lys1 deletion in the reference chemostat -> turnover."""

    organism = Organism.scerevisiae
    raw_file = TABLE_S5

    def __init__(
        self,
        root: str = TURNOVER_ROOT_REL,
        io_workers: int = 0,
        transform: Callable[..., Any] | None = None,
        pre_transform: Callable[..., Any] | None = None,
        **kwargs: Any,
    ) -> None:
        """Initialize the turnover store."""
        super().__init__(root, io_workers, transform, pre_transform, **kwargs)

    @property
    def experiment_class(self) -> type[Experiment]:
        """Experiment schema class produced by this dataset."""
        return ProteinTurnoverExperiment

    @property
    def reference_class(self) -> type[ExperimentReference]:
        """Experiment-reference schema class produced by this dataset."""
        return ProteinTurnoverExperimentReference

    @post_process
    def process(self) -> None:
        """The one turnover record; LMDB, the ledger and the unstored columns."""
        verify_raw_files(self.raw_dir, {TABLE_S5.filename: TABLE_S5.sha256})
        rows = read_table_s5(osp.join(self.raw_dir, TABLE_S5.filename))
        check_table_s5(rows)
        check_turnover_rows(rows)
        phenotype = turnover_phenotype(rows)
        culture = turnover_environment()
        experiment = ProteinTurnoverExperiment(
            dataset_name=self.name,
            genotype=Genotype(perturbations=[lys1_deletion()]),
            environment=culture,
            phenotype=phenotype,
        )
        # No wild-type turnover was measured: the lysine auxotroph in the reference
        # chemostat is the paper's only turnover measurement, so the reference states
        # the same profile on the host's genome.
        reference = ProteinTurnoverExperimentReference(
            dataset_name=self.name,
            genome_reference=GENOME_REFERENCE,
            environment_reference=culture.model_copy(),
            phenotype_reference=phenotype.model_copy(),
        )
        ledger = TurnoverLedger(
            n_release_rows=len(rows),
            n_protein_ids=len(phenotype.degradation_rate),
            n_rows_without_gene_id=sum(row.gene_id == MISSING_GENE_ID for row in rows),
            n_stored_values=len(phenotype.degradation_rate),
            n_records=EXPECTED_TURNOVER_RECORDS,
            columns_not_in_record=[
                S5_HEADER[2],
                S5_HEADER[3],
                S5_HEADER[4],
                S5_HEADER[5],
            ],
        )

        os.makedirs(self.preprocess_dir, exist_ok=True)
        os.makedirs(self.processed_dir, exist_ok=True)
        with open(
            osp.join(self.preprocess_dir, "lahtvee2017_turnover_ledger.json"), "w"
        ) as handle:
            handle.write(ledger.model_dump_json(indent=2))
        annotations = {
            row.protein_id: {
                S5_HEADER[2]: row.adjusted_p_value,
                S5_HEADER[3]: row.gene_name,
                S5_HEADER[4]: row.category,
                S5_HEADER[5]: row.gene_id,
            }
            for row in rows
        }
        with open(
            osp.join(self.preprocess_dir, "lahtvee2017_table_s5_annotations.json"), "w"
        ) as handle:
            json.dump(annotations, handle, indent=1)
        env, interned_env = self._open_write_lmdb(osp.join(self.processed_dir, "lmdb"))
        with env.begin(write=True) as txn, interned_env.begin(write=True) as itxn:
            txn.put(
                b"0", self._intern_record(experiment, reference, publication(), itxn)
            )
        env.close()
        interned_env.close()
        log.info(
            "Lahtvee 2017 turnover: 1 record, %d proteins from %d released rows",
            ledger.n_stored_values,
            ledger.n_release_rows,
        )


# --------------------------------------------------------------------------- #
# Verification (L0-L4), what ``build_dataset_lmdb --verify`` and the family runner call
# --------------------------------------------------------------------------- #
PROTEOME_STORE = "proteome_lahtvee2017"
TURNOVER_STORE = "protein_turnover_lahtvee2017"
PUBLISHER_URL = "https://ars.els-cdn.com/content/image/1-s2.0-S2405471217300881-{name}"


def _provenance(raw: RawFile, method: str, page: str) -> Provenance:
    """The verification report's provenance for one pinned workbook."""
    return Provenance(
        source_uri=PUBLISHER_URL.format(name=raw.publisher_name),
        citation_key=CITATION_KEY,
        sha256=raw.sha256,
        method=method,
        page=page,
    )


def verify_proteome(
    records: Sequence[dict[str, Any]], rows: Sequence[AbundanceRow], sgd_genes: set[str]
) -> VerificationReport:
    """L0-L4 for the proteome store against the Table S3 rows it was built from.

    L1: ten records, ten distinct environments. L2: every stored value is the released
    cell (exact), finite and non-negative, and the stored cells number what the ledger
    pins. L3: one measurement type, no SE map with its typed gap, an empty genotype, and
    the reference is the ``REF`` column's profile. L4 (a finding, never a gate): the
    share of released gene ids that are S288C systematic names.
    """
    report = VerificationReport(
        dataset_name=PROTEOME_STORE,
        provenance=_provenance(
            TABLE_S3,
            f"{SPIKE_IN_CALIBRATION.value}, {PER_PG_DRY_WEIGHT.value}; one record per "
            "chemostat condition, one released value per protein; reference = the "
            f"{REFERENCE_COLUMN} column",
            "Cell Syst 4:495; Table S3",
        ),
    )
    experiments = [rec["experiment"] for rec in records]
    report.add(l0_structural(experiments, validate_by_type_tag))
    report.add(l1_count(len(records), EXPECTED_PROTEOME_RECORDS))
    environments = {
        json.dumps(exp["environment"], sort_keys=True) for exp in experiments
    }
    report.add(
        LevelResult(
            level=Level.L1,
            name="one_record_per_condition",
            passed=len(environments) == len(records),
            message=f"{len(environments)} distinct environments in {len(records)} records",
            details={"n_environments": len(environments)},
        )
    )
    kept, _ = unique_rows(rows)
    stored = [exp["phenotype"]["protein_abundance"] for exp in experiments]
    report.add(
        l2_value_fidelity(
            (v for profile in stored for v in profile.values()), minimum=0.0
        )
    )
    released = [
        {
            row.gene_id: value
            for row in kept
            if (value := row.abundance[spec.column]) is not None
        }
        for spec in CONDITIONS
    ]
    n_stored = sum(len(profile) for profile in stored)
    report.add(
        LevelResult(
            level=Level.L2,
            name="stored_values_are_the_released_cells",
            passed=stored == released and n_stored == EXPECTED_S3_STORED_VALUES,
            message=(
                f"{n_stored} stored values (pin {EXPECTED_S3_STORED_VALUES}); each of "
                f"the {len(CONDITIONS)} profiles compared exactly with its Table S3 column"
            ),
            details={"n_stored_values": n_stored},
        )
    )
    types = {exp["phenotype"]["measurement_type"] for exp in experiments}
    report.add(
        l3_convention(
            "measurement_type_consistent",
            types == {PROTEOME_MEASUREMENT_TYPE},
            detail=f"measurement types: {sorted(types)}",
        )
    )
    gapped = all(
        exp["phenotype"]["protein_abundance_se"] is None
        and [gap["field"] for gap in exp["phenotype"]["provenance_gaps"]]
        == [SE_GAP.field]
        for exp in experiments
    )
    report.add(
        l3_convention(
            "absent_se_is_a_typed_gap",
            gapped,
            detail="no record carries an SE map; each states the protein_abundance_se gap",
        )
    )
    unperturbed = all(exp["genotype"]["perturbations"] == [] for exp in experiments)
    report.add(
        l3_convention(
            "genotype_is_the_unperturbed_host",
            unperturbed,
            detail=f"every genotype is empty on {HOST_STRAIN.value}",
        )
    )
    reference_index = CONDITION_COLUMNS.index(REFERENCE_COLUMN)
    shared = all(
        rec["reference"]["phenotype_reference"]["protein_abundance"]
        == released[reference_index]
        for rec in records
    )
    report.add(
        l3_convention(
            "reference_is_the_ref_column",
            shared,
            detail=(
                f"every record's reference is the {REFERENCE_COLUMN} profile "
                f"({len(released[reference_index])} proteins)"
            ),
        )
    )
    keys = {key for profile in stored for key in profile}
    inside = keys & sgd_genes
    report.add(
        LevelResult(
            level=Level.L4,
            name="gene_containment_sgd",
            passed=True,
            message=(
                f"{len(inside)} of {len(keys)} released gene ids are S288C systematic "
                f"names; outside: {sorted(keys - sgd_genes)[:10]}"
            ),
            details={"n_keys": len(keys), "outside": sorted(keys - sgd_genes)},
        )
    )
    return report


def verify_turnover(
    records: Sequence[dict[str, Any]], rows: Sequence[TurnoverRow]
) -> VerificationReport:
    """L0-L3 for the turnover store against the Table S5 rows it was built from.

    L1: one record over one key per released row. L2: rate and both bounds are the
    released cells (exact) and finite; that the bounds bracket the rate is the schema's
    own rule, so L0 holds it. L3: the genotype is the one LYS1 deletion and the
    reference restates the same profile (no wild-type turnover was measured). The keys
    are the released UniProt accessions, so no annotation containment is computed.
    """
    report = VerificationReport(
        dataset_name=TURNOVER_STORE,
        provenance=_provenance(
            TABLE_S5,
            f"{HEAVY_LYSINE_SWITCH.value}, in the lys1 deletion strain; fitted "
            "degradation rate per protein with the released 2.5% and 97.5% bounds; "
            "one record over all proteins",
            "Cell Syst 4:495; Table S5",
        ),
    )
    experiments = [rec["experiment"] for rec in records]
    report.add(l0_structural(experiments, validate_by_type_tag))
    report.add(l1_count(len(records), EXPECTED_TURNOVER_RECORDS))
    expected = turnover_phenotype(rows)
    fields = ("degradation_rate", "degradation_rate_lower", "degradation_rate_upper")
    values = [
        v
        for exp in experiments
        for name in fields
        for v in exp["phenotype"][name].values()
    ]
    report.add(l2_value_fidelity(values))
    matches = all(
        exp["phenotype"][name] == getattr(expected, name)
        for exp in experiments
        for name in fields
    )
    n_keys = sum(len(exp["phenotype"]["degradation_rate"]) for exp in experiments)
    report.add(
        LevelResult(
            level=Level.L2,
            name="stored_values_are_the_released_cells",
            passed=matches and n_keys == EXPECTED_S5_ROWS,
            message=(
                f"{n_keys} proteins (pin {EXPECTED_S5_ROWS} Table S5 rows); rate, lower "
                "and upper bound compared exactly with the workbook"
            ),
            details={"n_proteins": n_keys},
        )
    )
    deletion = lys1_deletion().model_dump()
    genotypes = all(
        [p["systematic_gene_name"] for p in exp["genotype"]["perturbations"]]
        == [deletion["systematic_gene_name"]]
        for exp in experiments
    )
    report.add(
        l3_convention(
            "genotype_is_the_lys1_deletion",
            genotypes,
            detail=f"every genotype is one deletion of {deletion['systematic_gene_name']}",
        )
    )
    same = all(
        rec["reference"]["phenotype_reference"]["degradation_rate"]
        == rec["experiment"]["phenotype"]["degradation_rate"]
        for rec in records
    )
    report.add(
        l3_convention(
            "reference_restates_the_measured_profile",
            same,
            detail="no wild-type turnover was released; the reference is the same profile",
        )
    )
    return report


def verify_build(
    dataset_root: str, *, data_root: str | None = None
) -> VerificationReport:
    """L0-L4 report for a built Lahtvee 2017 store, picked by the root's basename."""
    from torchcell.verification.runners import _sgd_gene_set, load_records

    name = osp.basename(osp.normpath(dataset_root))
    if name == PROTEOME_STORE:
        return verify_proteome(
            load_records(dataset_root),
            read_table_s3(osp.join(dataset_root, "raw", TABLE_S3.filename)),
            _sgd_gene_set(data_root or _data_root()),
        )
    if name == TURNOVER_STORE:
        return verify_turnover(
            load_records(dataset_root),
            read_table_s5(osp.join(dataset_root, "raw", TABLE_S5.filename)),
        )
    raise ValueError(f"{dataset_root} is neither {PROTEOME_STORE} nor {TURNOVER_STORE}")


def main() -> None:
    """Build/load both stores for interactive debugging."""
    from dotenv import load_dotenv

    load_dotenv()
    data_root = os.environ["DATA_ROOT"]
    proteome = ProteomeLahtvee2017Dataset(root=osp.join(data_root, PROTEOME_ROOT_REL))
    print(f"len = {len(proteome)}")
    print(proteome[0])
    turnover = ProteinTurnoverLahtvee2017Dataset(
        root=osp.join(data_root, TURNOVER_ROOT_REL)
    )
    print(f"len = {len(turnover)}")
    print(turnover[0])


if __name__ == "__main__":
    main()
