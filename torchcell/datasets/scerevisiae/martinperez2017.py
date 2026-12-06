# torchcell/datasets/scerevisiae/martinperez2017
# [[torchcell.datasets.scerevisiae.martinperez2017]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/datasets/scerevisiae/martinperez2017
# Test file: tests/torchcell/datasets/scerevisiae/test_martinperez2017.py
r"""Martin-Perez and Villen 2017: protein half-lives and abundances of wild-type yeast.

Martin-Perez and Villen 2017 (Cell Syst 5:283-294.e5, doi:10.1016/j.cels.2017.08.008)
followed heavy lysine (``13C6,15N2``) into the proteome of the wild-type diploid
DBY10144 (FY, S288C background) and released, as Data S1-S6, a per-protein half-life
and a per-protein abundance for every culture they measured. One strain, nine culture
conditions: the genotype never changes, the environment does.

THREE STORES, ONE RECORD PER RELEASED SAMPLE COLUMN. A record is one culture's vector
over proteins, and a replicate the release prints as its own column is its own record
(``replicate_id`` is the number the header prints, every ``n_replicates`` value is 1,
the standard error is ``None`` with a ``not_applicable_single_measurement`` gap):

- ``ProteinTurnoverMartinPerez2017Dataset``, 24 ``ProteinTurnoverExperiment`` records:
  Data S1A (2 replicates of the six-point time course), Data S2 (2 x direct dilution
  ``Op``, 2 x centrifugation protocol ``Cp``), Data S4 (3 x ``+Arg``, 3 x ``-Arg``),
  Data S5 (3 x raffinose, 3 x galactose), Data S6 (3 x control, 3 x 500 mM NaCl).
- ``ProteomeTimecourseMartinPerez2017Dataset``, 12 ``ProteinAbundanceExperiment``
  records: Data S1B, copies per cell at 1, 1.5, 2, 3, 4 and 6 h in each of the two
  replicate cultures.
- ``ProteomeMartinPerez2017Dataset``, 22 ``ProteinAbundanceExperiment`` records: the
  relative intensity (ppm) columns of Data S2, S4, S5 and S6, one per culture.

WHAT THE SOURCE RELEASES, AND WHAT THE RECORD STORES. The released number is a half-life
in hours. ``half_life`` holds that cell verbatim. ``degradation_rate`` is
``ln(2) / half_life`` per hour, through the paper's own identity ("we calculated the
turnover rate constant (k) and use it to obtain half-lives"), so the record is
internally consistent. That rate is the TOTAL turnover rate constant of label
incorporation: the paper does not subtract the growth rate ("whether subtracting or not
the growth rate"), so it is synthesis-plus-dilution turnover, not active degradation,
and ``measurement_type`` says so. The released half-lives were also normalized by each
replicate's doubling time and rescaled by the condition's mean doubling time before
release; the doubling times themselves are not released per replicate.

KEYS ARE THE RELEASED ``Protein IDs`` CELLS, VERBATIM. Most are one SGD systematic name
(``YAL003W``, ``Q0045``, ``R0020C``); 68 of the 3,318 Data S1 rows are MaxQuant protein
groups joined with ``;`` and are stored as the group, never split and never resolved
against an annotation.

MISSING CELLS ARE NOT KEYS. Data S1 prints ``NA`` and Data S2-S6 print ``NaN`` where a
protein was not quantified in that culture; such a cell is no key in that record. Any
other non-numeric cell stops the build.

REFERENCES ARE THE AUTHORS' OWN RELEASED AGGREGATES. The turnover reference is Data
S1A's ``avg`` column (the build asserts it equals the mean of the replicate cells
present), the time-course reference is Data S1B's ``avg`` column, and the relative
intensity reference is Data S2's ``average_rel.Intensity Op`` column, each with
``replicate_id=None`` and ``n_replicates`` counted per protein.

RELEASED AND NOT STORED (columns, counted by the ledger and the tests, never rows):

- the authors' aggregates and dispersions over the stored replicate cells (``avg``,
  ``sd``, ``cv``, ``median_*``, ``CV_*``): recomputable from the stored records, and
  the three aggregate columns named above are held as the references;
- ``rel.half-life`` columns (each half-life over its sample's median) and Data S6's
  ``log2_*_NAvsCT`` columns: ratios of stored cells;
- ``Ratio H/L`` (the SILAC ratio the single-point half-life was computed from),
  ``method`` (``exp`` / ``sig`` / ``sgpt``), ``reduced chi2`` and ``adj. R2`` of Data
  S1A: fit inputs and fit quality, for which ``ProteinTurnoverPhenotype`` has no field;
- Data S3 (``mmc4.xlsx``): the Data S1 values re-listed by protein complex (Pu et al.
  2009). Every one of its 1,391 numeric half-lives equals the Data S1A ``avg`` of that
  protein (to a relative 1e-9) and every one of its 1,438 abundances is the log10 geometric mean of that
  protein's Data S1B time points, so it carries no measurement of its own and the
  loader does not consume the file.
"""

from __future__ import annotations

import argparse
import logging
import math
import os
import os.path as osp
import pickle
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any, ClassVar

import lmdb
import openpyxl
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field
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
from torchcell.datamodels.media import SM
from torchcell.datamodels.schema import (
    ComponentDefinition,
    Compound,
    Concentration,
    ConcentrationUnit,
    Environment,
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

CITATION_KEY = "martin-perezDeterminantsRegulationProtein2017"
DOI = "10.1016/j.cels.2017.08.008"
TITLE = "Determinants and Regulation of Protein Turnover in Yeast"

# The library mirror's MinerU OCR of the paper (Methods are the STAR Methods section).
PAPER_MD = "paper.md"
PAPER_MD_SHA256 = "ee6e6968fa8360a17fbab212489d2322388e285f87eba5a16f576870e3072e59"

# The five workbooks the loaders consume, fetched from the publisher's supplement host
# (``torchcell.literature.retrieve.elsevier_mmc``) into the raw mirror's ``data/``.
# Canonical = these bytes + sha256, not the URL.
RAW_DIR_REL = f"torchcell-raw/{CITATION_KEY}"
DATA_S1_FILENAME = "mmc2.xlsx"
DATA_S2_FILENAME = "mmc3.xlsx"
DATA_S4_FILENAME = "mmc5.xlsx"
DATA_S5_FILENAME = "mmc6.xlsx"
DATA_S6_FILENAME = "mmc7.xlsx"
DATA_S1_SHA256 = "6d16362656767878b445c1e05b998069ea329ed51f317bcdc1248c9897055f47"
DATA_S2_SHA256 = "70a9cd3d62cd9869762511c1beca4dc333537225b4d2c0c99dd9a9e1ac8560e4"
DATA_S4_SHA256 = "5a44ec55b098bceba69cff728bbb54b0006fef45a702259aeba9bab3abf55fa1"
DATA_S5_SHA256 = "1aca3ca3fea0996269f79cb6e9962c05684e429467627b492c0f42467b0f6210"
DATA_S6_SHA256 = "ceec1ffd9274a7e05c5538adce19cd11039ae07f6ffec57ff0db33b3f32df6e8"
#: Data S3, the per-complex re-listing of Data S1. Not consumed by any loader (module
#: docstring); pinned so the test that proves it carries no measurement of its own
#: reads the same bytes.
DATA_S3_FILENAME = "mmc4.xlsx"
DATA_S3_SHA256 = "eb6513dcb9b5ecf8905d20a1c566f569bec1a7838381a57a7164f35064070b46"

RAW_PINS: dict[str, str] = {
    DATA_S1_FILENAME: DATA_S1_SHA256,
    DATA_S2_FILENAME: DATA_S2_SHA256,
    DATA_S4_FILENAME: DATA_S4_SHA256,
    DATA_S5_FILENAME: DATA_S5_SHA256,
    DATA_S6_FILENAME: DATA_S6_SHA256,
}
#: Data S2, S4, S5 and S6: the single-point experiments.
SINGLE_POINT_FILES = [
    DATA_S2_FILENAME,
    DATA_S4_FILENAME,
    DATA_S5_FILENAME,
    DATA_S6_FILENAME,
]
TURNOVER_FILES = [DATA_S1_FILENAME, *SINGLE_POINT_FILES]
TIMECOURSE_FILES = [DATA_S1_FILENAME]
INTENSITY_FILES = list(SINGLE_POINT_FILES)

TURNOVER_MEASUREMENT_TYPE = (
    "pulsed_silac_lys8_total_turnover_rate_per_hour_no_growth_subtraction"
)
TIMECOURSE_MEASUREMENT_TYPE = "maxquant_proteomic_ruler_copies_per_cell"
INTENSITY_MEASUREMENT_TYPE = "maxquant_relative_intensity_ppm"

EXPECTED_TURNOVER_RECORDS = 24
EXPECTED_TIMECOURSE_RECORDS = 12
EXPECTED_INTENSITY_RECORDS = 22

LN2 = math.log(2.0)
#: The released mean must equal the mean of the replicate cells to this relative error.
AGGREGATE_RELATIVE_TOLERANCE = 1e-9


def mirror_relpath(filename: str) -> str:
    """The raw-mirror path of one workbook (``data/mmc<N>.xlsx``)."""
    return f"data/{filename}"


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


_LOOKED_IN_PAPER = Provenance(
    source_uri=PAPER_MD,
    citation_key=CITATION_KEY,
    sha256=PAPER_MD_SHA256,
    method="MinerU OCR of the article PDF (mirror), STAR Methods read in full",
)

STRAIN_QUOTE = (
    "The wild-type Saccharomyces cerevisiae diploid strain DBY10144 (MATa/a) from the "
    "FY (S288C) background (parental strains FY4H and FY3G) and prototroph for lysine, "
    "was used in all experiments"
)
MEDIUM_QUOTE = (
    "synthetic complete medium containing 6.7 g/l yeast nitrogen base, 2 g/l of "
    "drop-out mix with all amino acids except lysine, 2% glucose, and supplemented "
    "with 0.436 mM of L-lysine"
)
#: The OCR renders the degree sign of "30 C" as the control character U+0004; the quote
#: keeps that byte, because a quote is a verbatim substring of the pinned file.
TEMPERATURE_QUOTE = (
    "were cultured overnight at 30\x04C in 5 ml of synthetic complete medium"
)
CONSTANT_TEMPERATURE_QUOTE = (
    "keeping the culture at constant temperature throughout the experiment"
)
TIMECOURSE_QUOTE = (
    "-lysine and grown for 6h, collecting samples at 1, 1.5, 2, 3, 4 and 6 h into the "
    "labeling phase (Figure 1A)."
)
DUPLICATE_QUOTE = (
    "A duplicate experiment was conducted a week after and samples were similarly "
    "collected before analytical processing."
)
PULSE_QUOTE = (
    "For additional turnover experiments cells were initially grown in media with no "
    "lysine before being pulsed with heavy lysine (final concentration of 0.436 mM) "
    "and chased at a single time point"
)
PROTOCOL_QUOTE = (
    "we conducted an experiment in duplicate comparing side by side our protocol, "
    "where unlabeled cells were directly diluted into heavy media, and the protocol "
    "used by Christiano et al. (2014), where pre-labeled cells were washed three times "
    "by centrifugation at"
)
PROTOCOL_SWITCH_QUOTE = "before switching to light media (Data S2)."
ARGININE_MEDIA_QUOTE = (
    "For arginine availability experiments, two cell cultures were grown overnight in "
    "either arginine containing (0.436 mM L-arginine) or deficient media."
)
ARGININE_PULSE_QUOTE = (
    "in the same media and after two hours, cells were pulsed with heavy lysine and "
    "grown for two more hours before harvesting."
)
CARBON_MEDIA_QUOTE = (
    "For energy-yielding carbon source experiments, cells were grown overnight in "
    "media containing 2% raffinose instead of glucose and then inoculated per "
    "triplicate at"
)
CARBON_PULSE_QUOTE = (
    "in media containing either 2% raffinose or 2% galactose. After four hours, cells "
    "were pulsed with heavy lysine and grown for two more hours before harvesting."
)
SALT_QUOTE = (
    "into heavy lysine media containing 500 mM NaCl. Cells were grown for 3h and "
    "harvested at this point. A control experiment with no salt addition was "
    "performed in parallel."
)
YNB_PRODUCT_QUOTE = (
    "| Yeast Nitrogen Base (YNB), without | VWR Scientific | Cat# 90004-146 |"
)
DROPOUT_LYS_QUOTE = "| Drop-out SCM-Lys (Synthetic Complete | Bufferad | Cat# S0065 |"
DROPOUT_LYS_ARG_QUOTE = (
    "| Drop-out SCM-Lys-Arg (Synthetic Complete | Bufferad | Cat# S0151 |"
)
HEAVY_LYSINE_QUOTE = "| L-Lysine 13C615N2 (Lys8) | Silantes GmbH | Cat# 211604102 |"
RATE_IDENTITY_QUOTE = (
    "From this formula, we calculated the turnover rate constant (k) and use it to "
    "obtain half-lives"
)
HALF_LIFE_DEFINITION_QUOTE = (
    "Thus, the half-life for each protein is defined as the time when the protein is "
    "half labeled and corresponds to the time it takes for half of the protein to turn "
    "over (Eden et al., 2011)."
)
NO_GROWTH_SUBTRACTION_QUOTE = (
    "Using different definition of protein half-lives (whether subtracting or not the "
    "growth rate) affects the absolute half-live values, but not their relative "
    "ranking."
)
DOUBLING_NORMALIZATION_QUOTE = (
    "Then, to get absolute time values, normalized half-life values were multiplied by "
    "the averaged doubling time in each experiment/condition."
)
SINGLE_POINT_QUOTE = (
    "For the additional experiments, protein half-lives were calculated by the "
    "single-point method using heavy to light intensity ratios."
)
SINGLE_POINT_MEDIAN_QUOTE = (
    "If more than one single point measurement were calculated for a protein, the "
    "median of all of them was used as the final estimated"
)
SEARCH_DATABASE_QUOTE = (
    "against the SGD Saccharomyces cerevisiae protein sequence database (downloaded "
    "January 2015, 6713 entries) with common contaminants added."
)
COPIES_PER_CELL_QUOTE = (
    "Absolute protein abundances as copies per cell were calculated by applying the"
)
COPIES_INTENSITY_QUOTE = (
    "using the aggregated intensities of both heavy and light versions for each "
    "protein group excluding contaminants and reverse hits."
)

SOURCED_VALUES: dict[str, SourcedValue] = {
    "strain": _paper_sv(
        "DBY10144, wild-type diploid, FY (S288C) background, lysine prototroph",
        STRAIN_QUOTE,
    ),
    "medium": _paper_sv(
        "6.7 g/L YNB + 2 g/L drop-out mix minus lysine + 2% glucose + 0.436 mM lysine",
        MEDIUM_QUOTE,
    ),
    "temperature": _paper_sv(
        30,
        TEMPERATURE_QUOTE,
        note="the Methods state a temperature once, for the overnight culture of the "
        "time course, and name no temperature for any other culture (the overnight "
        "cultures of the single-point experiments included); every culture carries "
        "30 C because the Discussion states the culture was kept at constant "
        "temperature throughout the experiment (constant_temperature) and 30 C is the "
        "only temperature the paper gives for any culture",
    ),
    "constant_temperature": _paper_sv(
        "one temperature throughout each experiment",
        CONSTANT_TEMPERATURE_QUOTE,
        note="Discussion, on how the half-lives compare with other studies; the "
        "sentence speaks of the study as a whole, not of one culture",
    ),
    "timecourse": _paper_sv(
        "heavy lysine medium for 6 h, sampled at 1, 1.5, 2, 3, 4 and 6 h",
        TIMECOURSE_QUOTE,
    ),
    "duplicate": _paper_sv(
        "two replicate time courses, run a week apart", DUPLICATE_QUOTE
    ),
    "pulse": _paper_sv(
        "0.436 mM heavy lysine, one harvest time, for every additional experiment",
        PULSE_QUOTE,
    ),
    "protocol": _paper_sv(
        "Op: unlabeled cells diluted into heavy medium; Cp: pre-labeled cells washed "
        "three times by centrifugation, then light medium",
        PROTOCOL_QUOTE,
    ),
    "protocol_switch": _paper_sv(
        "the centrifuged, pre-labeled cells were switched to light medium",
        PROTOCOL_SWITCH_QUOTE,
    ),
    "arginine_media": _paper_sv(
        "+Arg: 0.436 mM L-arginine; -Arg: no arginine", ARGININE_MEDIA_QUOTE
    ),
    "arginine_pulse": _paper_sv(
        "2 h growth, heavy lysine pulse, 2 h more: 4 h in the medium",
        ARGININE_PULSE_QUOTE,
    ),
    "carbon_media": _paper_sv("overnight culture in 2% raffinose", CARBON_MEDIA_QUOTE),
    "carbon_pulse": _paper_sv(
        "2% raffinose or 2% galactose; 4 h growth, heavy lysine pulse, 2 h more: 6 h "
        "in the medium",
        CARBON_PULSE_QUOTE,
    ),
    "salt": _paper_sv(
        "heavy lysine medium with 500 mM NaCl for 3 h; control without salt", SALT_QUOTE
    ),
    "ynb_product": _paper_sv("VWR 90004-146", YNB_PRODUCT_QUOTE),
    "dropout_lys_product": _paper_sv("Bufferad S0065", DROPOUT_LYS_QUOTE),
    "dropout_lys_arg_product": _paper_sv("Bufferad S0151", DROPOUT_LYS_ARG_QUOTE),
    "heavy_lysine_product": _paper_sv("Silantes 211604102", HEAVY_LYSINE_QUOTE),
    "rate_identity": _paper_sv("t1/2 = ln(2) / k", RATE_IDENTITY_QUOTE),
    "half_life_definition": _paper_sv(
        "the time for half of the protein to turn over", HALF_LIFE_DEFINITION_QUOTE
    ),
    "no_growth_subtraction": _paper_sv(
        "k is the turnover rate constant; the growth rate is not subtracted",
        NO_GROWTH_SUBTRACTION_QUOTE,
    ),
    "doubling_normalization": _paper_sv(
        "half-lives are normalized by each replicate's doubling time, then multiplied "
        "by the condition's mean doubling time",
        DOUBLING_NORMALIZATION_QUOTE,
    ),
    "single_point": _paper_sv(
        "Data S2, S4, S5 and S6 half-lives are single-point estimates",
        SINGLE_POINT_QUOTE,
    ),
    "single_point_median": _paper_sv(
        "a time-course protein with no accepted fit takes the median of its "
        "single-point estimates",
        SINGLE_POINT_MEDIAN_QUOTE,
    ),
    "search_database": _paper_sv(
        "protein ids are SGD systematic names (January 2015 download)",
        SEARCH_DATABASE_QUOTE,
    ),
    "copies_per_cell": _paper_sv(
        "Perseus proteomic ruler, copies per cell", COPIES_PER_CELL_QUOTE
    ),
    "copies_intensity": _paper_sv(
        "summed heavy and light intensity per protein group", COPIES_INTENSITY_QUOTE
    ),
}


# --------------------------------------------------------------------------- #
# Media
# --------------------------------------------------------------------------- #
HEAVY_LYSINE = "L-lysine-13C6,15N2"
_PERCENT_BASIS_NOTE = (
    "the source writes '%' with no w/v or v/v basis; recorded as w/v, which is the "
    "basis for every other percentage in the media library"
)
DROPOUT_LYS = "synthetic complete drop-out mix minus lysine (Bufferad SCM-Lys)"
DROPOUT_LYS_ARG = (
    "synthetic complete drop-out mix minus arginine and lysine (Bufferad SCM-Lys-Arg)"
)

_YNB: MediaComponent = SM.components[0].model_copy(
    update={
        "provenance": [SOURCED_VALUES["medium"], SOURCED_VALUES["ynb_product"]],
        "note": "6.7 g/L of the full-strength commercial YNB-without-amino-acids line "
        "(VWR 90004-146); the vitamins, trace metals and salts sit inside it",
        "defers_to": [],
    }
)
#: The library SM's ammonium sulfate identity: present inside the 6.7 g/L YNB line and
#: given no amount of its own, so the medium's mass is not counted twice.
_AMMONIUM_SULFATE: MediaComponent = SM.components[1]


def _dropout_mix(name: str, product: str, note: str) -> MediaComponent:
    """The commercial drop-out powder at the 2 g/L the Methods print."""
    return MediaComponent(
        compound=Compound(name=name),
        role=MediaComponentRole.other,
        concentration=Concentration(value=2.0, unit=ConcentrationUnit.g_per_l),
        definition=ComponentDefinition.composition_deferred,
        provenance=[SOURCED_VALUES["medium"], SOURCED_VALUES[product]],
        note=note,
    )


def _carbon(name: str, provenance: list[SourcedValue]) -> MediaComponent:
    """The 2% carbon source of one medium."""
    return MediaComponent(
        compound=resolved_compound(name),
        role=MediaComponentRole.carbon_source,
        concentration=Concentration(value=2.0, unit=ConcentrationUnit.percent_w_v),
        provenance=provenance,
        note=_PERCENT_BASIS_NOTE,
    )


def _lysine(
    name: str, millimolar: float | None, provenance: list[SourcedValue], note: str
) -> MediaComponent:
    """The lysine of one medium: the heavy isotopologue or the unlabeled amino acid."""
    return MediaComponent(
        compound=resolved_compound(name),
        role=MediaComponentRole.amino_acid,
        concentration=(
            None
            if millimolar is None
            else Concentration(value=millimolar, unit=ConcentrationUnit.millimolar)
        ),
        provenance=provenance,
        note=note,
    )


_MIX_LYS = _dropout_mix(
    DROPOUT_LYS,
    "dropout_lys_product",
    "all amino acids except lysine; the powder's composition is the manufacturer's",
)
_MIX_LYS_ARG_NOTE = (
    "the Methods name no powder for the arginine cultures; the Key Resources Table "
    "lists exactly one powder without arginine (SCM-Lys-Arg), which a medium described "
    "as arginine-deficient needs, so both arms are recorded on it and the +Arg arm "
    "carries its stated 0.436 mM L-arginine as its own component. Flagged for review"
)
_MIX_LYS_ARG = _dropout_mix(
    DROPOUT_LYS_ARG, "dropout_lys_arg_product", _MIX_LYS_ARG_NOTE
)
_GLUCOSE = _carbon("D-glucose", [SOURCED_VALUES["medium"]])
_HEAVY_LYSINE_PULSE = _lysine(
    HEAVY_LYSINE,
    0.436,
    [SOURCED_VALUES["pulse"], SOURCED_VALUES["heavy_lysine_product"]],
    "the SILAC label, at the final concentration the Methods give for every "
    "single-time-point experiment",
)
_HEAVY_LYSINE_TIMECOURSE = _lysine(
    HEAVY_LYSINE,
    None,
    [SOURCED_VALUES["timecourse"], SOURCED_VALUES["heavy_lysine_product"]],
    "the SILAC label of the six-point time course; the Methods give no concentration "
    "for this culture's heavy lysine (the unlabeled overnight culture carried 0.436 mM "
    "L-lysine), so the amount is left unstated",
)
_LIGHT_LYSINE_CHASE = _lysine(
    "L-lysine",
    None,
    [SOURCED_VALUES["protocol"], SOURCED_VALUES["protocol_switch"]],
    "the unlabeled lysine of the light medium the pre-labeled cells were switched to; "
    "the paper gives no concentration for it",
)
_ARGININE = MediaComponent(
    compound=resolved_compound("L-arginine"),
    role=MediaComponentRole.amino_acid,
    concentration=Concentration(value=0.436, unit=ConcentrationUnit.millimolar),
    provenance=[SOURCED_VALUES["arginine_media"]],
)


def _medium(
    name: str,
    mix: MediaComponent,
    carbon: MediaComponent,
    supplements: list[MediaComponent],
    provenance: list[SourcedValue],
    dropouts: list[Compound] | None = None,
) -> Media:
    """A synthetic complete medium of this paper: YNB, a drop-out powder, a carbon
    source and the supplements that complete it.
    """
    return Media(
        name=name,
        state="liquid",
        is_synthetic=True,
        base_medium="SC",
        components=[_YNB, _AMMONIUM_SULFATE, mix, carbon, *supplements],
        dropouts=dropouts or [],
        provenance=provenance,
    )


SC_HEAVY_TIMECOURSE: Media = _medium(
    "SC minus lysine + heavy [13C6,15N2] lysine (time course), 2% glucose, liquid",
    _MIX_LYS,
    _GLUCOSE,
    [_HEAVY_LYSINE_TIMECOURSE],
    [SOURCED_VALUES["medium"], SOURCED_VALUES["timecourse"]],
)
"""The six-point time course's heavy medium (Data S1)."""

SC_HEAVY: Media = _medium(
    "SC minus lysine + 0.436 mM heavy [13C6,15N2] lysine, 2% glucose, liquid",
    _MIX_LYS,
    _GLUCOSE,
    [_HEAVY_LYSINE_PULSE],
    [SOURCED_VALUES["medium"], SOURCED_VALUES["pulse"]],
)
"""The single-point heavy medium: Data S2 ``Op``, Data S6 control and salt base."""

SC_LIGHT_CHASE: Media = _medium(
    "SC minus lysine + unlabeled L-lysine (light chase of pre-labeled cells), 2% "
    "glucose, liquid",
    _MIX_LYS,
    _GLUCOSE,
    [_LIGHT_LYSINE_CHASE],
    [SOURCED_VALUES["medium"], SOURCED_VALUES["protocol"]],
)
"""Data S2 ``Cp``: the light medium pre-labeled, centrifuged cells were switched to."""

SC_ARG_PLUS: Media = _medium(
    "SC minus lysine + 0.436 mM L-arginine + 0.436 mM heavy [13C6,15N2] lysine, 2% "
    "glucose, liquid",
    _MIX_LYS_ARG,
    _GLUCOSE,
    [_ARGININE, _HEAVY_LYSINE_PULSE],
    [SOURCED_VALUES["arginine_media"], SOURCED_VALUES["arginine_pulse"]],
)
"""Data S4 ``+Arg``."""

SC_ARG_MINUS: Media = _medium(
    "SC minus lysine minus arginine + 0.436 mM heavy [13C6,15N2] lysine, 2% glucose, "
    "liquid",
    _MIX_LYS_ARG,
    _GLUCOSE,
    [_HEAVY_LYSINE_PULSE],
    [SOURCED_VALUES["arginine_media"], SOURCED_VALUES["arginine_pulse"]],
    dropouts=[resolved_compound("L-arginine")],
)
"""Data S4 ``-Arg``: the only medium of the paper that lacks an amino acid."""

_CARBON_PROVENANCE = [SOURCED_VALUES["carbon_media"], SOURCED_VALUES["carbon_pulse"]]
SC_RAFFINOSE: Media = _medium(
    "SC minus lysine + 0.436 mM heavy [13C6,15N2] lysine, 2% raffinose, liquid",
    _MIX_LYS,
    _carbon("raffinose", _CARBON_PROVENANCE),
    [_HEAVY_LYSINE_PULSE],
    _CARBON_PROVENANCE,
)
"""Data S5 ``RF``."""

SC_GALACTOSE: Media = _medium(
    "SC minus lysine + 0.436 mM heavy [13C6,15N2] lysine, 2% galactose, liquid",
    _MIX_LYS,
    _carbon("D-galactose", _CARBON_PROVENANCE),
    [_HEAVY_LYSINE_PULSE],
    _CARBON_PROVENANCE,
)
"""Data S5 ``GAL``."""

SALT_PERTURBATION = SmallMoleculePerturbation(
    compound=resolved_compound("sodium chloride"),
    concentration=Concentration(value=500.0, unit=ConcentrationUnit.millimolar),
)
"""Data S6 ``NA``: 500 mM NaCl added to the heavy medium for the 3 h of growth."""


class Condition(BaseModel):
    """One culture condition of the paper: a medium, an optional stress, a duration."""

    model_config = ConfigDict(frozen=True)

    key: str
    release_label: str = Field(description="the token the release's headers print")
    data_table: str
    media: Media
    salt: bool = False
    hours: float = Field(
        description="hours in the stated medium from inoculation (or switch) to harvest"
    )
    statements: tuple[str, ...] = Field(
        description="SOURCED_VALUES keys that state this condition"
    )

    def environment(self, hours: float | None = None) -> Environment:
        """The environment of one culture; ``hours`` overrides the harvest time."""
        return Environment(
            media=self.media,
            temperature=Temperature(value=float(SOURCED_VALUES["temperature"].value)),
            perturbations=[SALT_PERTURBATION] if self.salt else [],
            duration_hours=self.hours if hours is None else hours,
        )


#: Hours a culture spent in its medium. Data S2's 2.5 h and the three other single-point
#: tables' pulse times are printed in each sheet's caption, which ``read_table`` checks.
CONDITIONS: dict[str, Condition] = {
    c.key: c
    for c in [
        Condition(
            key="timecourse",
            release_label="REPLICATE",
            data_table="S1",
            media=SC_HEAVY_TIMECOURSE,
            hours=6.0,
            statements=("medium", "timecourse", "duplicate"),
        ),
        Condition(
            key="direct_dilution",
            release_label="Op",
            data_table="S2",
            media=SC_HEAVY,
            hours=2.5,
            statements=("protocol", "pulse"),
        ),
        Condition(
            key="centrifugation",
            release_label="Cp",
            data_table="S2",
            media=SC_LIGHT_CHASE,
            hours=2.5,
            statements=("protocol",),
        ),
        Condition(
            key="arginine_plus",
            release_label="+Arg",
            data_table="S4",
            media=SC_ARG_PLUS,
            hours=4.0,
            statements=("arginine_media", "arginine_pulse"),
        ),
        Condition(
            key="arginine_minus",
            release_label="-Arg",
            data_table="S4",
            media=SC_ARG_MINUS,
            hours=4.0,
            statements=("arginine_media", "arginine_pulse"),
        ),
        Condition(
            key="raffinose",
            release_label="RF",
            data_table="S5",
            media=SC_RAFFINOSE,
            hours=6.0,
            statements=("carbon_media", "carbon_pulse"),
        ),
        Condition(
            key="galactose",
            release_label="GAL",
            data_table="S5",
            media=SC_GALACTOSE,
            hours=6.0,
            statements=("carbon_media", "carbon_pulse"),
        ),
        Condition(
            key="salt_control",
            release_label="CT",
            data_table="S6",
            media=SC_HEAVY,
            hours=3.0,
            statements=("salt",),
        ),
        Condition(
            key="salt",
            release_label="NA",
            data_table="S6",
            media=SC_HEAVY,
            salt=True,
            hours=3.0,
            statements=("salt",),
        ),
    ]
}


# --------------------------------------------------------------------------- #
# The released workbooks
# --------------------------------------------------------------------------- #
class SheetLayoutError(ValueError):
    """A released sheet is not laid out the way this loader was written for."""


class SheetSpec(BaseModel):
    """Where one released sheet lives and how its header and missing cells read."""

    model_config = ConfigDict(frozen=True)

    name: str = Field(description="the paper's name for the table, e.g. 'S1A'")
    filename: str
    sheet: str
    caption_prefix: str = Field(description="how cell A1 starts")
    caption_phrases: tuple[str, ...] = Field(
        default=(), description="phrases cell A1 must contain (the pulse time)"
    )
    header_row: int = Field(description="0-based row of the (first) header line")
    header_rows: int = Field(
        description="1, or 2 when a group line sits over the names"
    )
    missing: str = Field(description="the token an unquantified cell prints")


S1A = SheetSpec(
    name="S1A",
    filename=DATA_S1_FILENAME,
    sheet="DataS1A_protein half-life",
    caption_prefix="Data S1A: List of protein half-lives (h) calculated in S. cerevisiae.",
    header_row=2,
    header_rows=2,
    missing="NA",
)
S1B = SheetSpec(
    name="S1B",
    filename=DATA_S1_FILENAME,
    sheet="DataS1B_protein abundance",
    caption_prefix="Data S1B: List of protein abundances (copies/cell) calculated in "
    "S. cerevisiae.",
    header_row=2,
    header_rows=2,
    missing="NA",
)
S2 = SheetSpec(
    name="S2",
    filename=DATA_S2_FILENAME,
    sheet="DataS2",
    caption_prefix="Data S2: List of relative protein intensities (in ppm) and "
    "half-lives (in hours) calculated by single-point method using our protocol (Op)",
    caption_phrases=("at 2.5h after heavy pulse", "(n = 2 replicates)"),
    header_row=2,
    header_rows=1,
    missing="NaN",
)
S4 = SheetSpec(
    name="S4",
    filename=DATA_S4_FILENAME,
    sheet="DataS4",
    caption_prefix="Data S4: List of relative protein intensities (in ppm) and "
    "half-lives (in hours) calculated by single-point method in S. cerevisiae growing "
    "with (+Arg) or without (-Arg) arginine",
    caption_phrases=("at 2h after heavy pulse", "(n = 3 replicates)"),
    header_row=2,
    header_rows=1,
    missing="NaN",
)
S5 = SheetSpec(
    name="S5",
    filename=DATA_S5_FILENAME,
    sheet="DataS5",
    caption_prefix="Data S5: List of relative protein intensities (in ppm) and "
    "half-lives (in hours) calculated by single-point method in S. cerevisiae growing "
    "in raffinose (RF) and galactose (GAL)",
    caption_phrases=("at 2h after heavy pulse", "(n = 3 replicates)"),
    header_row=2,
    header_rows=1,
    missing="NaN",
)
S6 = SheetSpec(
    name="S6",
    filename=DATA_S6_FILENAME,
    sheet="DataS6",
    caption_prefix="Data S6: List of relative protein intensities (in ppm) and protein "
    "half-lives (in hours) calculated by single-point method in S. cerevisiae under "
    "salt osmotic stress.",
    caption_phrases=(
        "at 3h after salt treatment (NA) and in the control group (CT)",
        "(n = 3 replicates)",
    ),
    header_row=2,
    header_rows=1,
    missing="NaN",
)
SHEETS: dict[str, SheetSpec] = {s.name: s for s in (S1A, S1B, S2, S4, S5, S6)}
ID_HEADER = "Protein IDs"


class Table(BaseModel):
    """The consumed columns of one released sheet, in released row order."""

    name: str
    ids: list[str]
    columns: dict[str, list[float | None]]

    def measured(self, label: str) -> dict[str, float]:
        """``Protein IDs`` cell -> value for the rows ``label`` quantified."""
        return {
            key: value
            for key, value in zip(self.ids, self.columns[label], strict=True)
            if value is not None
        }


def _trim(row: Sequence[Any]) -> list[Any]:
    """A row without its trailing empty cells."""
    cells = list(row)
    while cells and cells[-1] is None:
        cells.pop()
    return cells


def header_labels(rows: list[list[Any]], spec: SheetSpec) -> list[str]:
    """One label per column: the header cell, or ``group|name`` under a group line.

    Data S1's sheets print a group line (``REPLICATE-1_protein half-life (h)``, merged
    over its columns) above the column names (``half-life (h)``, ``method``, ...), so
    a name alone is ambiguous there; the group is carried forward over the cells its
    merge leaves empty.
    """
    top = rows[spec.header_row]
    if spec.header_rows == 1:
        return ["" if cell is None else str(cell) for cell in top]
    names = rows[spec.header_row + 1]
    width = max(len(top), len(names))
    labels: list[str] = []
    group = ""
    for j in range(width):
        cell = top[j] if j < len(top) else None
        if cell is not None:
            group = str(cell)
        name = names[j] if j < len(names) else None
        labels.append(group if name is None else f"{group}|{name}")
    return labels


def cell_value(cell: object, spec: SheetSpec, where: str) -> float | None:
    """A numeric cell as a float, the sheet's missing token as ``None``."""
    if isinstance(cell, bool):
        raise SheetLayoutError(f"{where}: boolean cell {cell!r}")
    if isinstance(cell, (int, float)):
        value = float(cell)
        if not math.isfinite(value):
            raise SheetLayoutError(f"{where}: non-finite cell {cell!r}")
        return value
    if cell == spec.missing:
        return None
    raise SheetLayoutError(
        f"{where}: cell {cell!r} is neither a number nor the sheet's missing token "
        f"{spec.missing!r}"
    )


def table_from_rows(
    rows: list[list[Any]], spec: SheetSpec, labels: Sequence[str]
) -> Table:
    """Check the release layout of one sheet's rows and take the named columns."""
    if len(rows) <= spec.header_row + spec.header_rows:
        raise SheetLayoutError(f"Data {spec.name}: no data row under the header")
    caption = rows[0][0] if rows[0] else None
    if not isinstance(caption, str) or not caption.startswith(spec.caption_prefix):
        raise SheetLayoutError(
            f"Data {spec.name}: cell A1 is {caption!r}, expected it to start with "
            f"{spec.caption_prefix!r}"
        )
    for phrase in spec.caption_phrases:
        if phrase not in caption:
            raise SheetLayoutError(
                f"Data {spec.name}: the caption no longer states {phrase!r}"
            )
    header = header_labels(rows, spec)
    if not header or not header[0].startswith(ID_HEADER):
        raise SheetLayoutError(
            f"Data {spec.name}: the first header cell is "
            f"{header[0] if header else None!r}, expected {ID_HEADER!r}"
        )
    index: dict[str, int] = {}
    for label in labels:
        hits = [j for j, name in enumerate(header) if name == label]
        if len(hits) != 1:
            raise SheetLayoutError(
                f"Data {spec.name}: column {label!r} occurs {len(hits)} times in the "
                "header, expected exactly once"
            )
        index[label] = hits[0]
    data = rows[spec.header_row + spec.header_rows :]
    ids: list[str] = []
    columns: dict[str, list[float | None]] = {label: [] for label in labels}
    for offset, row in enumerate(data):
        number = spec.header_row + spec.header_rows + offset + 1
        key = row[0] if row else None
        if not isinstance(key, str) or not key.strip():
            raise SheetLayoutError(
                f"Data {spec.name} row {number}: {ID_HEADER} cell is {key!r}"
            )
        ids.append(key)
        for label, j in index.items():
            cell = row[j] if j < len(row) else None
            columns[label].append(
                cell_value(cell, spec, f"Data {spec.name} row {number} {label!r}")
            )
    if len(set(ids)) != len(ids):
        raise SheetLayoutError(f"Data {spec.name}: a {ID_HEADER} cell repeats")
    return Table(name=spec.name, ids=ids, columns=columns)


def sheet_rows(path: str, spec: SheetSpec) -> list[list[Any]]:
    """Every row of one released sheet, trailing empty cells removed."""
    workbook = openpyxl.load_workbook(path, read_only=True, data_only=True)
    if spec.sheet not in workbook.sheetnames:
        raise SheetLayoutError(
            f"{osp.basename(path)} has no sheet {spec.sheet!r}: {workbook.sheetnames}"
        )
    rows = [_trim(row) for row in workbook[spec.sheet].iter_rows(values_only=True)]
    workbook.close()
    return rows


def read_table(raw_dir: str, spec: SheetSpec, labels: Sequence[str]) -> Table:
    """Read the named columns of one released sheet from ``raw_dir``."""
    return table_from_rows(
        sheet_rows(osp.join(raw_dir, spec.filename), spec), spec, labels
    )


# --------------------------------------------------------------------------- #
# The released sample columns
# --------------------------------------------------------------------------- #
class Sample(BaseModel):
    """One released sample column: one culture, one record."""

    model_config = ConfigDict(frozen=True)

    table: str
    condition: str
    replicate_id: str
    column: str
    hours: float


S1A_AVERAGE = "protein half-life (h)|avg"
S1B_AVERAGE = "protein abundance (copies /cell)|avg"
S2_OP_INTENSITY_AVERAGE = "average_rel.Intensity Op"
TIMECOURSE_HOURS: dict[str, float] = {
    "1 h": 1.0,
    "1.5 h": 1.5,
    "2 h": 2.0,
    "3 h": 3.0,
    "4 h": 4.0,
    "6 h": 6.0,
}
#: Per single-point table: (condition key, half-life header, intensity header), with
#: ``{r}`` the replicate number. The spellings are the release's own, sheet by sheet.
_SINGLE_POINT_COLUMNS: dict[str, tuple[int, list[tuple[str, str, str]]]] = {
    "S2": (
        2,
        [
            ("direct_dilution", "half-life Op_R{r}", "rel.Intensity Op_R{r}"),
            ("centrifugation", "half-life Cp_R{r}", "rel.Intensity Cp_R{r}"),
        ],
    ),
    "S4": (
        3,
        [
            ("arginine_plus", "half-life +Arg_R{r}", "rel.Intensity +Arg_R{r}"),
            ("arginine_minus", "half-life -Arg_R{r}", "rel.Intensity -Arg_R{r}"),
        ],
    ),
    "S5": (
        3,
        [
            ("raffinose", "half-life RF_R{r}", "rel. Intensity RF_R{r}"),
            ("galactose", "half-life GAL_R{r}", "rel. Intensity GAL_R{r}"),
        ],
    ),
    "S6": (
        3,
        [
            ("salt_control", "half-life_CT{r}", "rel.Intensity_CT{r}"),
            ("salt", "half-life_NA{r}", "rel.Intensity_NA{r}"),
        ],
    ),
}


def _single_point_samples(kind: int) -> list[Sample]:
    """The single-point sample columns; ``kind`` 1 is half-life, 2 is intensity."""
    samples: list[Sample] = []
    for table, (replicates, blocks) in _SINGLE_POINT_COLUMNS.items():
        for block in blocks:
            for r in range(1, replicates + 1):
                samples.append(
                    Sample(
                        table=table,
                        condition=block[0],
                        replicate_id=str(r),
                        column=block[kind].format(r=r),
                        hours=CONDITIONS[block[0]].hours,
                    )
                )
    return samples


TURNOVER_SAMPLES: list[Sample] = [
    *[
        Sample(
            table="S1A",
            condition="timecourse",
            replicate_id=str(r),
            column=f"REPLICATE-{r}_protein half-life (h)|half-life (h)",
            hours=CONDITIONS["timecourse"].hours,
        )
        for r in (1, 2)
    ],
    *_single_point_samples(1),
]
TIMECOURSE_SAMPLES: list[Sample] = [
    Sample(
        table="S1B",
        condition="timecourse",
        replicate_id=str(r),
        column=f"REPLICATE-{r}_protein abundance (copies /cell)|{label}",
        hours=hours,
    )
    for r in (1, 2)
    for label, hours in TIMECOURSE_HOURS.items()
]
INTENSITY_SAMPLES: list[Sample] = _single_point_samples(2)


def read_samples(
    raw_dir: str, samples: Sequence[Sample], extra: dict[str, list[str]]
) -> dict[str, Table]:
    """Read every sheet ``samples`` name, with the ``extra`` (reference) columns."""
    wanted: dict[str, list[str]] = {}
    for sample in samples:
        wanted.setdefault(sample.table, []).append(sample.column)
    for table, labels in extra.items():
        wanted.setdefault(table, []).extend(labels)
    return {
        table: read_table(raw_dir, SHEETS[table], labels)
        for table, labels in wanted.items()
    }


def replicate_mean(
    table: Table, columns: Sequence[str]
) -> tuple[dict[str, float], dict[str, int]]:
    """Per protein, the mean and the count of the replicate cells that are present."""
    mean: dict[str, float] = {}
    count: dict[str, int] = {}
    for i, key in enumerate(table.ids):
        present = [
            value
            for value in (table.columns[label][i] for label in columns)
            if value is not None
        ]
        if present:
            mean[key] = sum(present) / len(present)
            count[key] = len(present)
    return mean, count


def checked_aggregate(
    table: Table, aggregate: str, columns: Sequence[str]
) -> tuple[dict[str, float], dict[str, int]]:
    """The released aggregate column, proven to be the mean of ``columns``.

    Returns the RELEASED aggregate cells and the per-protein count of replicate cells
    behind each. A protein with an aggregate and no replicate cell, a protein with
    replicate cells and no aggregate, or an aggregate off the replicate mean stops the
    build: the reference would not be the summary of the stored records.
    """
    released = table.measured(aggregate)
    mean, count = replicate_mean(table, columns)
    if set(released) != set(mean):
        raise RuntimeError(
            f"Data {table.name} {aggregate!r}: {len(set(released) ^ set(mean))} "
            "proteins have an aggregate without replicate cells or the reverse"
        )
    for key, value in released.items():
        if not math.isclose(
            value, mean[key], rel_tol=AGGREGATE_RELATIVE_TOLERANCE, abs_tol=0.0
        ):
            raise RuntimeError(
                f"Data {table.name} {aggregate!r} {key}: released {value} is not the "
                f"mean {mean[key]} of its {count[key]} replicate cell(s)"
            )
    return released, count


def total_turnover_rate(half_life_hours: float, where: str) -> float:
    """``ln 2 / t_half``: the turnover rate constant behind a released half-life."""
    if half_life_hours <= 0.0:
        raise ValueError(f"{where}: half-life {half_life_hours} h is not positive")
    return LN2 / half_life_hours


# --------------------------------------------------------------------------- #
# Phenotypes
# --------------------------------------------------------------------------- #
SINGLE_CULTURE_SE_NOTE = (
    "one replicate culture is one measurement, so a standard error over replicates "
    "does not apply to the record; the other cultures of the condition are their own "
    "records"
)
SYNTHESIS_RATE_GAP = ProvenanceGap(
    field="synthesis_rate",
    reason=ProvenanceGapReason.not_reported_by_primary,
    looked_in=_LOOKED_IN_PAPER,
    note="the fit has one parameter per protein, the turnover rate constant of label "
    "incorporation; the paper releases no separate synthesis rate",
)
REFERENCE_RATE_SE_GAP = ProvenanceGap(
    field="degradation_rate_se",
    reason=ProvenanceGapReason.not_reported_by_primary,
    looked_in=_LOOKED_IN_PAPER,
    note="Data S1A releases the standard deviation and CV of the two replicate "
    "HALF-LIVES in hours, not a standard error of the rate; the two replicate records "
    "carry the cells that dispersion was computed from",
)
REFERENCE_ABUNDANCE_SE_GAP = ProvenanceGap(
    field="protein_abundance_se",
    reason=ProvenanceGapReason.not_reported_by_primary,
    looked_in=_LOOKED_IN_PAPER,
    note="the release prints a standard deviation or CV beside its aggregate, not a "
    "standard error; the replicate records carry the cells it was computed from",
)


def _single_se_gap(field: str) -> ProvenanceGap:
    return ProvenanceGap(
        field=field,
        reason=ProvenanceGapReason.not_applicable_single_measurement,
        note=SINGLE_CULTURE_SE_NOTE,
    )


def replicate_turnover(
    half_life: dict[str, float], replicate_id: str, where: str
) -> ProteinTurnoverPhenotype:
    """The turnover phenotype of ONE culture: its released half-lives and their rates."""
    return ProteinTurnoverPhenotype(
        degradation_rate={
            key: total_turnover_rate(value, f"{where} {key}")
            for key, value in half_life.items()
        },
        degradation_rate_se=None,
        half_life=half_life,
        n_replicates=dict.fromkeys(half_life, 1),
        measurement_type=TURNOVER_MEASUREMENT_TYPE,
        replicate_id=replicate_id,
        provenance_gaps=[SYNTHESIS_RATE_GAP, _single_se_gap("degradation_rate_se")],
    )


def reference_turnover(
    half_life: dict[str, float], count: dict[str, int]
) -> ProteinTurnoverPhenotype:
    """The AGGREGATE turnover phenotype: Data S1A's released mean half-life.

    ``degradation_rate`` is ``ln 2`` over the released MEAN half-life, the rate
    equivalent of the cell the authors print, not the mean of the replicate rates.
    """
    return ProteinTurnoverPhenotype(
        degradation_rate={
            key: total_turnover_rate(value, f"Data S1A avg {key}")
            for key, value in half_life.items()
        },
        degradation_rate_se=None,
        half_life=half_life,
        n_replicates=count,
        measurement_type=TURNOVER_MEASUREMENT_TYPE,
        replicate_id=None,
        provenance_gaps=[SYNTHESIS_RATE_GAP, REFERENCE_RATE_SE_GAP],
    )


def replicate_abundance(
    abundance: dict[str, float], replicate_id: str, measurement_type: str
) -> ProteinAbundancePhenotype:
    """The abundance phenotype of ONE culture at one harvest."""
    return ProteinAbundancePhenotype(
        protein_abundance=abundance,
        protein_abundance_se=None,
        n_replicates=dict.fromkeys(abundance, 1),
        measurement_type=measurement_type,
        replicate_id=replicate_id,
        provenance_gaps=[_single_se_gap("protein_abundance_se")],
    )


def reference_abundance(
    abundance: dict[str, float], count: dict[str, int], measurement_type: str
) -> ProteinAbundancePhenotype:
    """The AGGREGATE abundance phenotype: a released mean over replicates."""
    return ProteinAbundancePhenotype(
        protein_abundance=abundance,
        protein_abundance_se=None,
        n_replicates=count,
        measurement_type=measurement_type,
        replicate_id=None,
        provenance_gaps=[REFERENCE_ABUNDANCE_SE_GAP],
    )


# --------------------------------------------------------------------------- #
# Ledger
# --------------------------------------------------------------------------- #
class SampleCount(BaseModel):
    """What one released sample column holds."""

    table: str
    condition: str
    replicate_id: str
    column: str
    hours: float
    n_measured: int
    n_missing: int


class ReleaseLedger(BaseModel):
    """Released rows, stored records and stored cells of one store, counted."""

    dataset: str
    release_rows: dict[str, int] = Field(description="data rows per released sheet")
    samples: list[SampleCount]
    n_records: int
    n_measured_cells: int
    n_missing_cells: int
    reference_column: str
    n_reference_proteins: int


def ledger_of(
    dataset: str,
    tables: dict[str, Table],
    samples: Sequence[Sample],
    reference_column: str,
    n_reference_proteins: int,
) -> ReleaseLedger:
    """Count every consumed sample column of ``tables``."""
    counts = []
    for sample in samples:
        column = tables[sample.table].columns[sample.column]
        measured = sum(value is not None for value in column)
        counts.append(
            SampleCount(
                **sample.model_dump(),
                n_measured=measured,
                n_missing=len(column) - measured,
            )
        )
    return ReleaseLedger(
        dataset=dataset,
        release_rows={name: len(table.ids) for name, table in tables.items()},
        samples=counts,
        n_records=len(counts),
        n_measured_cells=sum(c.n_measured for c in counts),
        n_missing_cells=sum(c.n_missing for c in counts),
        reference_column=reference_column,
        n_reference_proteins=n_reference_proteins,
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
    """``$DATA_ROOT/torchcell-raw/martin-perezDeterminantsRegulationProtein2017``."""
    return Path(data_root or _data_root()) / RAW_DIR_REL


def load_manifest(data_root: str | None = None) -> Manifest:
    """Read the raw mirror's ``manifest.json``."""
    path = raw_mirror_dir(data_root) / "manifest.json"
    return Manifest.model_validate_json(path.read_text())


def manifest_sha256(manifest: Manifest, relpath: str) -> str:
    """The recorded sha256 of one mirror file."""
    for record in manifest.files:
        if record.path == relpath:
            return record.sha256
    raise KeyError(f"{relpath} is not in the raw-mirror manifest")


# --------------------------------------------------------------------------- #
# Shared dataset machinery
# --------------------------------------------------------------------------- #
GENOME_REFERENCE = ReferenceGenome(
    species="Saccharomyces cerevisiae",
    strain="S288C",
    ploidy="diploid",
    assembly_set=SGD_S288C_R64,
    assembly_accession=SGD_S288C_R64_GENBANK_ACCESSION,
)
"""DBY10144 is a diploid of the FY (S288C) background, written against the S288C set."""

PUBLICATION = Publication(doi=DOI, doi_url=f"https://doi.org/{DOI}")
"""This paper, by DOI; the mirror's manifest records no PubMed id."""


def wild_type() -> Genotype:
    """The unperturbed strain: every record of the paper is DBY10144 itself."""
    return Genotype(perturbations=[])


class _MartinPerezDataset(ExperimentDataset):
    """Raw files, download and record writing shared by the three loaders."""

    FILES: list[str] = []
    #: Every record is the unperturbed strain, so the store's gene set is empty.
    has_gene_perturbations: ClassVar[bool] = False

    @property
    def raw_file_names(self) -> list[str]:
        """The released workbooks this store consumes."""
        return list(self.FILES)

    def _pins(self) -> dict[str, str]:
        """``{file: sha256}`` for exactly the files this store consumes."""
        return {name: RAW_PINS[name] for name in self.FILES}

    def download(self) -> None:
        """Link the pinned workbooks from the raw mirror into ``raw/``.

        Each manifest record must equal the module pin; ``process`` re-verifies them.
        """
        data_root = _data_root()
        os.makedirs(self.raw_dir, exist_ok=True)
        manifest = load_manifest(data_root)
        for name, pin in self._pins().items():
            rel = mirror_relpath(name)
            check_manifest_pin(rel, manifest_sha256(manifest, rel), pin)
            link_verified(
                raw_mirror_dir(data_root) / rel, osp.join(self.raw_dir, name), pin
            )
        log.info("Martin-Perez 2017 raw files linked into %s", self.raw_dir)

    def _write_ledger(self, ledger: ReleaseLedger) -> None:
        """Write the release accounting next to the build."""
        os.makedirs(self.preprocess_dir, exist_ok=True)
        with open(osp.join(self.preprocess_dir, "release_ledger.json"), "w") as f:
            f.write(ledger.model_dump_json(indent=2))
        pd.DataFrame([s.model_dump() for s in ledger.samples]).to_csv(
            osp.join(self.preprocess_dir, "data.csv"), index=False
        )

    def _write_records(
        self,
        records: Iterator[tuple[Experiment, ExperimentReference]],
        n: int,
        desc: str,
    ) -> int:
        """Write ``(experiment, reference)`` pairs to ``processed/lmdb``."""
        env = lmdb.open(osp.join(self.processed_dir, "lmdb"), map_size=int(2e11))
        idx = 0
        with env.begin(write=True) as txn:
            for experiment, reference in tqdm(records, total=n, desc=desc):
                txn.put(
                    f"{idx}".encode(),
                    pickle.dumps(
                        {
                            "experiment": experiment.model_dump(),
                            "reference": reference.model_dump(),
                            "publication": PUBLICATION.model_dump(),
                        }
                    ),
                )
                idx += 1
        env.close()
        return idx

    def preprocess_raw(
        self, df: pd.DataFrame, preprocess: dict[str, Any] | None = None
    ) -> pd.DataFrame:
        """Preprocessing happens inside ``process()``."""
        return df

    def create_experiment(self) -> None:
        """Records are built inside ``process()``."""
        raise NotImplementedError("records are built inside process()")


def _check_record_count(n: int, expected: int, what: str) -> None:
    if n != expected:
        raise RuntimeError(f"{what}: wrote {n} records, the release holds {expected}")


@register_dataset
class ProteinTurnoverMartinPerez2017Dataset(_MartinPerezDataset):
    """Protein half-lives of wild-type DBY10144, one record per released culture."""

    organism = Organism.scerevisiae
    FILES = TURNOVER_FILES

    def __init__(
        self,
        root: str = "data/torchcell/protein_turnover_martinperez2017",
        io_workers: int = 0,
        transform: Any | None = None,
        pre_transform: Any | None = None,
        **kwargs: Any,
    ) -> None:
        """Initialize the dataset (24 cultures over 9 conditions)."""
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
        """Build one turnover record per released half-life column."""
        verify_raw_files(self.raw_dir, self._pins())
        tables = read_samples(self.raw_dir, TURNOVER_SAMPLES, {"S1A": [S1A_AVERAGE]})
        s1a_columns = [s.column for s in TURNOVER_SAMPLES if s.table == "S1A"]
        average, count = checked_aggregate(tables["S1A"], S1A_AVERAGE, s1a_columns)
        ledger = ledger_of(
            self.name, tables, TURNOVER_SAMPLES, f"S1A {S1A_AVERAGE}", len(average)
        )
        self._write_ledger(ledger)
        reference = ProteinTurnoverExperimentReference(
            dataset_name=self.name,
            genome_reference=GENOME_REFERENCE,
            environment_reference=CONDITIONS["timecourse"].environment(),
            phenotype_reference=reference_turnover(average, count),
        )

        def records() -> Iterator[tuple[Experiment, ExperimentReference]]:
            for sample in TURNOVER_SAMPLES:
                half_life = tables[sample.table].measured(sample.column)
                yield (
                    ProteinTurnoverExperiment(
                        dataset_name=self.name,
                        genotype=wild_type(),
                        environment=CONDITIONS[sample.condition].environment(
                            sample.hours
                        ),
                        phenotype=replicate_turnover(
                            half_life,
                            sample.replicate_id,
                            f"Data {sample.table} {sample.column!r}",
                        ),
                    ),
                    reference,
                )

        n = self._write_records(records(), len(TURNOVER_SAMPLES), "turnover cultures")
        _check_record_count(n, EXPECTED_TURNOVER_RECORDS, "turnover")
        log.info("Wrote %d turnover records, %d half-lives", n, ledger.n_measured_cells)


class _AbundanceDataset(_MartinPerezDataset):
    """The two abundance stores: same record shape, different sheets and unit."""

    SAMPLES: list[Sample] = []
    MEASUREMENT_TYPE = ""
    REFERENCE_TABLE = ""
    REFERENCE_COLUMN = ""
    REFERENCE_CONDITION = ""
    EXPECTED_RECORDS = 0

    @property
    def experiment_class(self) -> type[Experiment]:
        """Experiment schema class produced by this dataset."""
        return ProteinAbundanceExperiment

    @property
    def reference_class(self) -> type[ExperimentReference]:
        """Experiment-reference schema class produced by this dataset."""
        return ProteinAbundanceExperimentReference

    def _reference_columns(self, table: Table) -> list[str]:
        """The replicate columns the released aggregate is the mean of."""
        raise NotImplementedError

    def _build_records(self) -> None:
        """Build one abundance record per released sample column."""
        verify_raw_files(self.raw_dir, self._pins())
        tables = read_samples(
            self.raw_dir, self.SAMPLES, {self.REFERENCE_TABLE: self._extra_columns()}
        )
        reference_table = tables[self.REFERENCE_TABLE]
        average, count = checked_aggregate(
            reference_table,
            self.REFERENCE_COLUMN,
            self._reference_columns(reference_table),
        )
        ledger = ledger_of(
            self.name,
            tables,
            self.SAMPLES,
            f"{self.REFERENCE_TABLE} {self.REFERENCE_COLUMN}",
            len(average),
        )
        self._write_ledger(ledger)
        reference = ProteinAbundanceExperimentReference(
            dataset_name=self.name,
            genome_reference=GENOME_REFERENCE,
            environment_reference=CONDITIONS[self.REFERENCE_CONDITION].environment(),
            phenotype_reference=reference_abundance(
                average, count, self.MEASUREMENT_TYPE
            ),
        )

        def records() -> Iterator[tuple[Experiment, ExperimentReference]]:
            for sample in self.SAMPLES:
                yield (
                    ProteinAbundanceExperiment(
                        dataset_name=self.name,
                        genotype=wild_type(),
                        environment=CONDITIONS[sample.condition].environment(
                            sample.hours
                        ),
                        phenotype=replicate_abundance(
                            tables[sample.table].measured(sample.column),
                            sample.replicate_id,
                            self.MEASUREMENT_TYPE,
                        ),
                    ),
                    reference,
                )

        n = self._write_records(records(), len(self.SAMPLES), "abundance cultures")
        _check_record_count(n, self.EXPECTED_RECORDS, self.name)
        log.info("Wrote %d abundance records, %d cells", n, ledger.n_measured_cells)

    def _extra_columns(self) -> list[str]:
        """Columns read beside the sample columns: the aggregate and its inputs."""
        return [self.REFERENCE_COLUMN]


S1B_REPLICATE_AVERAGES = [
    f"REPLICATE-{r}_protein abundance (copies /cell)|avg" for r in (1, 2)
]


@register_dataset
class ProteomeTimecourseMartinPerez2017Dataset(_AbundanceDataset):
    """Copies per cell at six time points in two replicate cultures (Data S1B)."""

    organism = Organism.scerevisiae
    FILES = TIMECOURSE_FILES
    SAMPLES = TIMECOURSE_SAMPLES
    MEASUREMENT_TYPE = TIMECOURSE_MEASUREMENT_TYPE
    REFERENCE_TABLE = "S1B"
    REFERENCE_COLUMN = S1B_AVERAGE
    REFERENCE_CONDITION = "timecourse"
    EXPECTED_RECORDS = EXPECTED_TIMECOURSE_RECORDS

    def __init__(
        self,
        root: str = "data/torchcell/proteome_timecourse_martinperez2017",
        io_workers: int = 0,
        transform: Any | None = None,
        pre_transform: Any | None = None,
        **kwargs: Any,
    ) -> None:
        """Initialize the dataset (2 cultures x 6 time points)."""
        super().__init__(root, io_workers, transform, pre_transform, **kwargs)

    def _extra_columns(self) -> list[str]:
        """Data S1B's overall mean is the mean of the two per-replicate means."""
        return [S1B_AVERAGE, *S1B_REPLICATE_AVERAGES]

    def _reference_columns(self, table: Table) -> list[str]:
        """The two per-replicate ``avg`` columns, each proven over its time points."""
        for r, average in zip((1, 2), S1B_REPLICATE_AVERAGES, strict=True):
            checked_aggregate(
                table,
                average,
                [s.column for s in TIMECOURSE_SAMPLES if s.replicate_id == str(r)],
            )
        return S1B_REPLICATE_AVERAGES

    @post_process
    def process(self) -> None:
        """Build one abundance record per culture and time point."""
        self._build_records()


@register_dataset
class ProteomeMartinPerez2017Dataset(_AbundanceDataset):
    """Relative protein intensity (ppm) per culture of Data S2, S4, S5 and S6."""

    organism = Organism.scerevisiae
    FILES = INTENSITY_FILES
    SAMPLES = INTENSITY_SAMPLES
    MEASUREMENT_TYPE = INTENSITY_MEASUREMENT_TYPE
    REFERENCE_TABLE = "S2"
    REFERENCE_COLUMN = S2_OP_INTENSITY_AVERAGE
    REFERENCE_CONDITION = "direct_dilution"
    EXPECTED_RECORDS = EXPECTED_INTENSITY_RECORDS

    def __init__(
        self,
        root: str = "data/torchcell/proteome_martinperez2017",
        io_workers: int = 0,
        transform: Any | None = None,
        pre_transform: Any | None = None,
        **kwargs: Any,
    ) -> None:
        """Initialize the dataset (22 cultures over 8 single-point conditions)."""
        super().__init__(root, io_workers, transform, pre_transform, **kwargs)

    def _reference_columns(self, table: Table) -> list[str]:
        """The two ``Op`` replicate intensity columns."""
        return [
            s.column
            for s in INTENSITY_SAMPLES
            if s.table == "S2" and s.condition == "direct_dilution"
        ]

    @post_process
    def process(self) -> None:
        """Build one relative-intensity record per single-point culture."""
        self._build_records()


# --------------------------------------------------------------------------- #
# Verification (``build_dataset_lmdb --verify`` and the protein family runner)
# --------------------------------------------------------------------------- #
TURNOVER_STORE = "protein_turnover_martinperez2017"
TIMECOURSE_STORE = "proteome_timecourse_martinperez2017"
INTENSITY_STORE = "proteome_martinperez2017"

#: ``ln 2 / (ln 2 / t)`` returns ``t`` to a few ulp; anything near this bound is a
#: transcription error, not rounding.
HALF_LIFE_IDENTITY_RTOL = 1e-12


class StoreSpec(BaseModel):
    """What one built store must hold, for :func:`verify_build`."""

    model_config = ConfigDict(frozen=True)

    name: str
    files: tuple[str, ...]
    samples: tuple[Sample, ...]
    released_key: str = Field(
        description="the phenotype map that holds the released cells"
    )
    label_key: str = Field(description="the phenotype's value map")
    se_key: str
    reference_table: str
    reference_column: str
    expected_records: int
    method: str
    page: str


STORES: dict[str, StoreSpec] = {
    s.name: s
    for s in [
        StoreSpec(
            name=TURNOVER_STORE,
            files=tuple(TURNOVER_FILES),
            samples=tuple(TURNOVER_SAMPLES),
            released_key="half_life",
            label_key="degradation_rate",
            se_key="degradation_rate_se",
            reference_table="S1A",
            reference_column=S1A_AVERAGE,
            expected_records=EXPECTED_TURNOVER_RECORDS,
            method=(
                "pulsed SILAC (heavy lysine), MaxQuant; one record per released "
                "half-life column (a replicate culture), rate = ln 2 / half-life, vs "
                "Data S1A's released mean half-life"
            ),
            page="Cell Syst 5:283; Data S1A, S2, S4, S5, S6",
        ),
        StoreSpec(
            name=TIMECOURSE_STORE,
            files=tuple(TIMECOURSE_FILES),
            samples=tuple(TIMECOURSE_SAMPLES),
            released_key="protein_abundance",
            label_key="protein_abundance",
            se_key="protein_abundance_se",
            reference_table="S1B",
            reference_column=S1B_AVERAGE,
            expected_records=EXPECTED_TIMECOURSE_RECORDS,
            method=(
                "MaxQuant proteomic-ruler copies per cell; one record per replicate "
                "culture and time point, vs Data S1B's released overall mean"
            ),
            page="Cell Syst 5:283; Data S1B",
        ),
        StoreSpec(
            name=INTENSITY_STORE,
            files=tuple(INTENSITY_FILES),
            samples=tuple(INTENSITY_SAMPLES),
            released_key="protein_abundance",
            label_key="protein_abundance",
            se_key="protein_abundance_se",
            reference_table="S2",
            reference_column=S2_OP_INTENSITY_AVERAGE,
            expected_records=EXPECTED_INTENSITY_RECORDS,
            method=(
                "MaxQuant relative intensity (ppm); one record per single-point "
                "culture, vs Data S2's released mean over the two Op cultures"
            ),
            page="Cell Syst 5:283; Data S2, S4, S5, S6",
        ),
    ]
}


def read_store(dataset_root: str) -> list[dict[str, Any]]:
    """Every record of a built store in index order (keys ``"0"``..``"n-1"``)."""
    env = lmdb.open(
        osp.join(dataset_root, "processed", "lmdb"), readonly=True, lock=False
    )
    with env.begin() as txn:
        n = txn.stat()["entries"]
        records = []
        for i in range(n):
            stored = txn.get(f"{i}".encode())
            if stored is None:
                raise KeyError(f"record {i} of {n} missing from {dataset_root}")
            records.append(pickle.loads(stored))
    env.close()
    return records


def _result(
    level: Level, name: str, passed: bool, message: str, **details: Any
) -> LevelResult:
    return LevelResult(
        level=level, name=name, passed=passed, message=message, details=details
    )


def check_samples(
    records: Sequence[Mapping[str, Any]], spec: StoreSpec, ledger: ReleaseLedger
) -> LevelResult:
    """L1: record ``i`` is released sample column ``i``, and the ledger counts them all.

    A record is its culture's replicate label, its hours in the medium and whether the
    salt stress is present; the ledger written at build time holds one row per column.
    """
    wrong = []
    for i, (record, sample) in enumerate(zip(records, spec.samples, strict=False)):
        experiment = record["experiment"]
        environment = experiment["environment"]
        stated = (
            experiment["phenotype"]["replicate_id"],
            environment["duration_hours"],
            bool(environment["perturbations"]),
            experiment["genotype"]["perturbations"],
        )
        expected: tuple[str, float, bool, list[Any]] = (
            sample.replicate_id,
            sample.hours,
            CONDITIONS[sample.condition].salt,
            [],
        )
        if stated != expected:
            wrong.append(i)
    ledger_columns = [s.column for s in ledger.samples]
    columns = [s.column for s in spec.samples]
    passed = (
        not wrong
        and len(records) == len(spec.samples) == ledger.n_records
        and ledger_columns == columns
    )
    return _result(
        Level.L1,
        "one_record_per_released_sample_column",
        passed,
        f"{len(records)} records over {len(spec.samples)} released sample columns "
        f"(ledger {ledger.n_records}); {len(wrong)} records off their column",
        wrong=wrong,
    )


def check_values_match_release(
    records: Sequence[Mapping[str, Any]],
    spec: StoreSpec,
    ledger: ReleaseLedger,
    tables: Mapping[str, Table],
) -> list[LevelResult]:
    """L2: every stored cell is the released cell, and the reference is the aggregate.

    ``tables`` is the release re-read from the store's own ``raw/``. A record's map must
    equal its column's quantified rows exactly (same keys, same floats), the stored
    cells must number what the ledger counted, and every record's reference must be the
    released aggregate column.
    """
    off = []
    n_cells = 0
    for i, (record, sample) in enumerate(zip(records, spec.samples, strict=False)):
        stored = record["experiment"]["phenotype"][spec.released_key]
        n_cells += len(stored)
        if stored != tables[sample.table].measured(sample.column):
            off.append(i)
    aggregate = tables[spec.reference_table].measured(spec.reference_column)
    off_reference = [
        i
        for i, record in enumerate(records)
        if record["reference"]["phenotype_reference"][spec.released_key] != aggregate
    ]
    return [
        _result(
            Level.L2,
            "stored_cells_are_the_released_cells",
            not off and n_cells == ledger.n_measured_cells,
            f"{n_cells} stored cells (ledger {ledger.n_measured_cells}); "
            f"{len(off)} records differ from their released column",
            off=off,
            n_cells=n_cells,
        ),
        _result(
            Level.L2,
            "reference_is_the_released_aggregate",
            not off_reference
            and len(aggregate) == ledger.n_reference_proteins
            and bool(aggregate),
            f"reference of {len(aggregate)} proteins is Data "
            f"{spec.reference_table} {spec.reference_column!r} "
            f"(ledger {ledger.n_reference_proteins}); "
            f"{len(off_reference)} records carry another",
            off=off_reference,
        ),
    ]


def check_half_life_identity(records: Sequence[Mapping[str, Any]]) -> LevelResult:
    """L3: every stored rate is ``ln 2`` over the released half-life of the same key."""
    worst = 0.0
    n_pairs = 0
    unmatched = 0
    for record in records:
        phenotype = record["experiment"]["phenotype"]
        if set(phenotype["degradation_rate"]) != set(phenotype["half_life"]):
            unmatched += 1
            continue
        for key, rate in phenotype["degradation_rate"].items():
            half_life = float(phenotype["half_life"][key])
            worst = max(worst, abs(LN2 / float(rate) - half_life) / half_life)
            n_pairs += 1
    return _result(
        Level.L3,
        "half_life_is_ln2_over_rate",
        unmatched == 0 and worst <= HALF_LIFE_IDENTITY_RTOL,
        f"max relative error {worst:.3g} over {n_pairs} (rate, half-life) pairs; "
        f"{unmatched} records with unmatched keys",
        worst=worst,
        n_pairs=n_pairs,
    )


def check_sourced(library_root: str) -> LevelResult:
    """L3: every quote is still a verbatim substring of its sha256-pinned mirror file."""
    from torchcell.verification.sourced import audit_sourced_value

    results = [audit_sourced_value(sv, library_root) for sv in SOURCED_VALUES.values()]
    failed = [r.details for r in results if not r.passed]
    return _result(
        Level.L3,
        "sourced_quotes_verbatim",
        not failed,
        f"{len(results) - len(failed)}/{len(results)} quotes verbatim in the mirror",
        failed=failed,
    )


def verify_records(
    records: Sequence[dict[str, Any]],
    spec: StoreSpec,
    ledger: ReleaseLedger,
    tables: Mapping[str, Table],
) -> VerificationReport:
    """L0-L3 of one store against the release re-read from its own ``raw/``.

    No L4 row: the records are the unperturbed strain keyed by the released ``Protein
    IDs`` cells, so there is no perturbed gene set to hold against another store, and a
    comparison with the genome annotation would be a ``report``-class finding, which no
    rule here is.
    """
    from torchcell.verification.levels import (
        l0_structural,
        l1_count,
        l2_value_fidelity,
        validate_by_type_tag,
    )
    from torchcell.verification.protein import (
        _l3_measurement_type_consistent,
        _l3_replicate_id_names_one_replicate,
    )

    report = VerificationReport(
        dataset_name=spec.name,
        provenance=Provenance(
            source_uri=f"$DATA_ROOT/{RAW_DIR_REL}/{mirror_relpath(spec.files[0])}",
            citation_key=CITATION_KEY,
            sha256=RAW_PINS[spec.files[0]],
            method=spec.method,
            page=spec.page,
        ),
    )
    report.add(
        l0_structural((rec["experiment"] for rec in records), validate_by_type_tag)
    )
    report.add(l1_count(len(records), spec.expected_records))
    report.add(check_samples(records, spec, ledger))
    values = [
        float(v)
        for rec in records
        for v in rec["experiment"]["phenotype"][spec.label_key].values()
    ]
    report.add(l2_value_fidelity(values, allow_nan=False, minimum=0.0))
    for result in check_values_match_release(records, spec, ledger, tables):
        report.add(result)
    if spec.released_key == "half_life":
        report.add(check_half_life_identity(records))
    report.add(_l3_measurement_type_consistent(list(records)))
    report.add(
        _l3_replicate_id_names_one_replicate(list(records), spec.label_key, spec.se_key)
    )
    return report


def verify_build(
    dataset_root: str, *, data_root: str | None = None
) -> VerificationReport:
    """L0-L3 report for one built Martin-Perez 2017 store, chosen by the root's name.

    The three stores share this entry point, so the gate is picked from the basename
    of ``dataset_root`` and a root that is none of them is refused before any read.
    """
    name = osp.basename(osp.normpath(dataset_root))
    if name not in STORES:
        raise ValueError(
            f"{name!r} is not a Martin-Perez 2017 store; expected one of "
            f"{sorted(STORES)}"
        )
    spec = STORES[name]
    root = data_root or _data_root()
    raw_dir = osp.join(dataset_root, "raw")
    verify_raw_files(raw_dir, {f: RAW_PINS[f] for f in spec.files})
    records = read_store(dataset_root)
    ledger = ReleaseLedger.model_validate_json(
        Path(dataset_root, "preprocess", "release_ledger.json").read_text()
    )
    tables = read_samples(
        raw_dir, spec.samples, {spec.reference_table: [spec.reference_column]}
    )
    report = verify_records(records, spec, ledger, tables)
    report.add(check_sourced(osp.join(root, "torchcell-library")))
    return report


def main() -> None:
    """Build or load the three stores under ``$DATA_ROOT``."""
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.parse_args()
    data_root = _data_root()
    turnover = ProteinTurnoverMartinPerez2017Dataset(
        root=osp.join(data_root, "data/torchcell/protein_turnover_martinperez2017")
    )
    timecourse = ProteomeTimecourseMartinPerez2017Dataset(
        root=osp.join(data_root, "data/torchcell/proteome_timecourse_martinperez2017")
    )
    intensity = ProteomeMartinPerez2017Dataset(
        root=osp.join(data_root, "data/torchcell/proteome_martinperez2017")
    )
    print(
        f"turnover {len(turnover)} records, time course {len(timecourse)} records, "
        f"relative intensity {len(intensity)} records"
    )


if __name__ == "__main__":
    main()
