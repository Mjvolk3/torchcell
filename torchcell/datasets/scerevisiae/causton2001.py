# torchcell/datasets/scerevisiae/causton2001
# [[torchcell.datasets.scerevisiae.causton2001]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/datasets/scerevisiae/causton2001
# Test file: tests/torchcell/datasets/scerevisiae/test_causton2001.py
"""Causton 2001 environmental-change transcriptomes: 45 Affymetrix GeneChip arrays.

Causton, Ren, Koh, Harbison, Kanin, Jennings, Lee, True, Lander & Young 2001 (Mol Biol
Cell 12:323, doi:10.1091/mbc.12.2.323) followed genome-wide mRNA levels of yeast
cultures in YPD before and at times after six changes of environment (heat, acid,
alkali, hydrogen peroxide, sodium chloride, sorbitol), plus the acid change in an
``msn2 msn4`` double mutant. Each sample was hybridized alone to an Affymetrix
oligonucleotide array, so the release is an ABSOLUTE per-gene signal with the GeneChip
software's present/absent call, not a ratio: the Young-lab table ``environ.txt``
(``si/si1.txt``), 6,191 ORF rows by 45 sample columns, a value and a call per sample.

RECORD = one released sample column (one array) as a
``SingleChannelMicroarrayExpressionExperiment``: 45 records.

- PHENOTYPE (``SingleChannelMicroarrayExpressionPhenotype``, #1608):
  ``expression_intensity`` is the column's value per ORF, verbatim, keyed by the
  released ``ORF`` cell; ``detection_call`` is the column's ``Call:1=P, 0=A`` cell
  (1 = present, 0 = absent). An ORF whose cell is empty in a column has no key in that
  record (the release prints no value and no call there: see COUNTS). The values are
  the control-scaled signals "floored at 20" (``intensity_floor`` = 20; the file's
  minimum is exactly 20.0), so a stored 20 is a signal at or below the floor.
  ``array_platform`` is YE6100 for the heat, acid, alkali, peroxide and msn2/4 columns
  and S98 for the NaCl and sorbitol columns, as the Methods state. ``replicate_id`` is
  the released column label, verbatim (``Heat 0' (A)``), the array's own identity.
- GENOTYPE and reference genome, as the Methods' Strains list states them, no genome
  or synonym table consulted:
  ``ATCC-201388`` (acid, alkali, peroxide, NaCl, sorbitol) carries no perturbation; its
  four S288c marker alleles are a typed ``EukaryoticStrainBackground`` on a
  ``StrainReferenceGenome``. ``Z985 (1097)`` (the msn2/4 columns) is ``msn2D::HIS3
  msn4D::TRP1`` in W303: two released deletions with their markers. ``wt-P82a`` (heat)
  is ``hsc82D::LEU2 hsp82D::LEU2 his3::HSP82`` in W303: two released deletions and the
  HSP82 copy integrated at ``his3``. The paper calls it "functionally wild type"; its
  edits are stored because they are what the strain is. W303 is not a
  ``ReferenceStrain`` of the schema, so the W303 records carry a plain
  ``ReferenceGenome`` (strain ``W303``) pinned to the S288C release the ORF names are
  written in (the Xiao 2014 form), and the W303 marker alleles stay in the quoted
  genotype strings (``Z985_GENOTYPE``, ``WT_P82A_GENOTYPE``) rather than as typed
  background alleles.
- ENVIRONMENT: liquid YPD at the series' temperature (25 C before and 37 C after the
  heat shift; 30 C otherwise), the added agent as ``SmallMoleculePerturbation``
  (succinic acid 0.05 M, Tris 0.1 M, hydrogen peroxide 0.4 mM, NaCl 1.0 M, sorbitol
  1.5 M), the resulting pH of the acid and alkali cultures as an
  ``EnvironmentPhysicalPerturbation`` (pH 4.0, pH 7.9), and the minutes of the column
  label as ``duration_hours``. A ``0'`` column is the culture "immediately before" the
  change: the base medium, no agent, no duration. The paper states no shaking or
  aeration, so ``aerobicity`` is a typed gap.
- REFERENCE: each series' own time-0 profile, the denominator of the paper's fold
  change (``fc = a_ti / a_t0``). Where the release carries two ``0'`` arrays (A, B) it
  is their per-ORF mean and carries a typed gap on ``detection_call`` (a call is made
  per array); where it carries one it is that array. The time-0 arrays are themselves
  stored as records. The msn2/4 reference is the mutant's own time 0, so it is the
  environmental baseline of that series, not a wild-type genotype baseline.

AS RELEASED, not reconciled with the Methods' prose: the release labels the last
peroxide column ``Peroxide 120'`` (Methods: "10, 20, 40, 60, and 100 min"); it carries
NaCl columns at 15, 30, 45, 60, 120 and sorbitol columns at 15, 30, 45, 90, 120
(Methods: "15, 30, 45, 60, 90, and 120 min" for both) and one ``0'`` column each
(Methods: "duplicate cultures"). The column label is what is stored. Three ``0'``
columns are released twice under two labels with identical values and calls
(``Acid 0' (A)`` = ``Alkali 0' (A)``, ``Acid 0' (B)`` = ``Alkali 0' (B)``,
``NaCl 0'`` = ``Sorbitol 0'``): each label is a record, nothing is deduplicated.

COUNTS. Released: 6,191 ORF rows x 45 sample columns = 278,595 cells, of which 275,419
carry a value and a call and 3,176 are empty in both (176 ORFs in each of the 12 S98
columns, 56 ORFs in each of the 19 later YE6100 columns; an empty cell is the release
printing nothing, not a measurement). Stored: 45 records holding 275,419 values and
275,419 calls. Nothing is dropped, filtered or collapsed.

``si/si2.txt`` is the ExpressDB copy of the same table (``EDS64data.txt``): the build
checks that every value and call in it equals ``si1.txt`` and stores nothing from it,
because it is the same release a second time. The two copies' ``Gene`` symbol columns
differ in 284 rows; the symbol is an alias column and no record is keyed by it.

Sources (sha256-pinned, raw mirror ``$DATA_ROOT/torchcell-raw/
caustonRemodelingYeastGenome2001/``):
  - ``si/si1.txt`` the Young-lab ``environ.txt``, Wayback capture 20101210050841
    (sha256 45384dd50d0839ce38d7384dbde0cfb6916bea188d98db51b20b6af01864ed26).
  - ``si/si2.txt`` ExpressDB ``EDS64data.txt``
    (sha256 0540fdd41248f92d85cf0a3cfcfaafce988b188343c372433519e3b096228592).
  - every quoted value: the paper OCR ``paper.md`` of the torchcell-library mirror
    (sha256 6b2fa07b78f0f7a67119b0b6fc40605a8059b1d6af694ccdb91f8ae64c98a2b2).
"""

from __future__ import annotations

import csv
import json
import logging
import os
import os.path as osp
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from pydantic import BaseModel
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
from torchcell.datamodels.media import YPD_LIQUID, restated
from torchcell.datamodels.schema import (
    SGD_S288C_NAMESPACE,
    Compound,
    Concentration,
    ConcentrationUnit,
    Environment,
    EnvironmentPerturbationType,
    EnvironmentPhysicalPerturbation,
    EukaryoticStrainBackground,
    Experiment,
    ExperimentReference,
    GeneAdditionPerturbation,
    Genotype,
    Localization,
    MatingType,
    Media,
    MicroarrayDetectionCall,
    PhysicalFactor,
    Publication,
    ReferenceGenome,
    ReleasedIdentifierPerturbation,
    ReleasedKind,
    SingleChannelMicroarrayExpressionExperiment,
    SingleChannelMicroarrayExpressionExperimentReference,
    SingleChannelMicroarrayExpressionPhenotype,
    SmallMoleculePerturbation,
    StrainReferenceGenome,
    Temperature,
    Zygosity,
)
from torchcell.datamodels.strain_background import standard_allele
from torchcell.datasets.dataset_registry import register_dataset
from torchcell.literature.manifest import Manifest
from torchcell.sequence.genome.registry import (
    SGD_S288C_R64,
    SGD_S288C_R64_GENBANK_ACCESSION,
)
from torchcell.verification.levels import l0_structural, l1_count, l3_convention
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
    audit_sourced_value,
    library_available,
)

logging.basicConfig(level=logging.INFO)
log = logging.getLogger(__name__)

DOI = "10.1091/mbc.12.2.323"
CITATION_KEY = "caustonRemodelingYeastGenome2001"
RAW_DIR_REL = f"torchcell-raw/{CITATION_KEY}"

#: The paper OCR the quotes are taken from (torchcell-library mirror, not a raw file).
PAPER_MD = "paper.md"
PAPER_MD_SHA256 = "6b2fa07b78f0f7a67119b0b6fc40605a8059b1d6af694ccdb91f8ae64c98a2b2"
OCR_METHOD = "MinerU OCR of the publisher PDF (torchcell-library mirror)"

SI1_FILENAME = "si1.txt"
SI1_REL = "si/si1.txt"
SI1_SHA256 = "45384dd50d0839ce38d7384dbde0cfb6916bea188d98db51b20b6af01864ed26"
SI2_FILENAME = "si2.txt"
SI2_REL = "si/si2.txt"
SI2_SHA256 = "0540fdd41248f92d85cf0a3cfcfaafce988b188343c372433519e3b096228592"

#: Both released copies are ASCII; latin-1 reads every byte without a decode error.
RAW_ENCODING = "latin-1"
ORF_COLUMN = "ORF"
GENE_COLUMN = "Gene"
#: The header of every call column of ``si1.txt`` (the last one carries a trailing
#: control byte, so the header is matched by prefix).
CALL_HEADER = "Call:1=P, 0=A"
#: ``si2.txt`` names each call column ``<sample> Call`` and prints the letter.
SI2_CALL_SUFFIX = " Call"

#: Released ORF rows and sample columns of ``si1.txt``.
N_RELEASED_ORFS = 6191
N_RELEASED_SAMPLES = 45
#: Cells of the 6,191 x 45 grid that carry a value and a call; the rest are empty.
N_RELEASED_VALUES = 275_419
N_EMPTY_CELLS = 3_176

MEASUREMENT_TYPE = "affymetrix_genechip_intensity_control_scaled_floored_at_20"
PLATFORM_YE6100 = "Affymetrix YE6100"
PLATFORM_S98 = "Affymetrix S98"
SPECIES = "Saccharomyces cerevisiae"

#: The release's own call codes (``si1.txt``: 1 / 0; ``si2.txt``: P / A).
CALL_OF_CODE: dict[str, MicroarrayDetectionCall] = {
    "1": MicroarrayDetectionCall.present,
    "0": MicroarrayDetectionCall.absent,
}
CALL_OF_LETTER: dict[str, MicroarrayDetectionCall] = {
    "P": MicroarrayDetectionCall.present,
    "A": MicroarrayDetectionCall.absent,
}


def _paper(
    value: Any, quote: str, *, page: str, note: str | None = None
) -> SourcedValue:
    """Bind a value to a verbatim quote in the sha256-pinned paper OCR mirror."""
    return SourcedValue(
        value=value,
        quote=quote,
        note=note,
        provenance=Provenance(
            source_uri=PAPER_MD,
            citation_key=CITATION_KEY,
            sha256=PAPER_MD_SHA256,
            method=OCR_METHOD,
            page=page,
        ),
    )


# --------------------------------------------------------------------------- #
# Sourced values: strains
# --------------------------------------------------------------------------- #
_STRAINS = "MATERIALS AND METHODS, Strains"

ATCC_GENOTYPE = _paper(
    "ATCC-201388",
    "American Type Culture Collection (ATCC)-201388, Mata his3D1 leu2D0 met15D0 "
    "ura3D0 (S288c).",
    page=_STRAINS,
    note="the OCR prints the Greek delta of each allele as 'D' (his3D1 = his3-delta1) "
    "and the mating-type letter in 'Mata' unitalicized; the four alleles are the "
    "designer deletions STANDARD_ALLELES types",
)
Z985_GENOTYPE = _paper(
    "Z985 (1097)",
    "Z985 (1097), Mata ade2-1 can1–100 GAL<sup>1</sup> his3-11,15 leu2-3,112 "
    "psi<sup>1</sup> trp1-1 ura3 msn2D::HIS3 msn4D::TRP1 (W303).",
    page=_STRAINS,
    note="the msn2 msn4 double mutant: msn2-delta::HIS3 and msn4-delta::TRP1 are "
    "stored as released deletions with their markers; the remaining alleles are the "
    "W303 markers and stay in this verbatim string (W303 is not a schema "
    "ReferenceStrain, so they are not typed background alleles)",
)
WT_P82A_GENOTYPE = _paper(
    "wt-P82a",
    "wt-P82a, Mata ade2-1 can1-100 leu2-3112 trp1-1 ura3-1 hsc82D::LEU2 "
    "hsp82D::LEU2 his3::HSP82 (W303).",
    page=_STRAINS,
    note="hsc82-delta::LEU2 and hsp82-delta::LEU2 are stored as released deletions "
    "and his3::HSP82 as the HSP82 copy integrated at his3; the remaining alleles are "
    "the W303 markers and stay in this verbatim string",
)
WT_P82A_FUNCTIONALLY_WILD_TYPE = _paper(
    "functionally wild type",
    "Although this strain harbors a null mutation in the HSC82 gene, it is "
    "functionally wild type, because it constitutively expresses the HSP82 gene.",
    page="MATERIALS AND METHODS, Heat Shock",
    note="the paper's own reading of the strain; the record still states the three "
    "edits, because they are the material",
)

# --------------------------------------------------------------------------- #
# Sourced values: cultures and environmental changes
# --------------------------------------------------------------------------- #
YPD_RECIPE = _paper(
    "YPD (1% yeast extract/2% peptone/2% glucose)",
    "An overnight culture of strain wt-P82a was grown in YPD (1% yeast extract/2% "
    "peptone/2% glucose) and used to inoculate two (4 l) flasks containing 1500 ml of "
    "YPD.",
    page="MATERIALS AND METHODS, Heat Shock",
    note="the same three ingredients and percentages as the library YPD_LIQUID "
    "object, restated by this paper; a flask culture, so liquid",
)
YPD_ALL_CONDITIONS = _paper(
    "YPD",
    "For each of the conditions cells were grown in YPD and subjected to the new "
    "environment when cultures reached OD<sub>600</sub> 0.5– 0.8.",
    page="RESULTS, first paragraph",
)
HEAT_STRAIN_AND_BASE_TEMPERATURE = _paper(
    25.0,
    "An overnight culture of strain wt-P82a was grown in YPD (1% yeast extract/2% "
    "peptone/2% glucose) and used to inoculate two (4 l) flasks containing 1500 ml of "
    "YPD. These were grown to $\\mathrm{OD}_{600} = 0.5$ (;1.5 3 10<sup>7</sup> "
    "cell/ml) at 25°C.",
    page="MATERIALS AND METHODS, Heat Shock",
    note="the heat series is strain wt-P82a, grown at 25 C before the shift",
)
HEAT_SHIFT_TEMPERATURE = _paper(
    37.0,
    "The temperature shift to 37°C was carried out by the addition of an equal "
    "volume of YPD prewarmed to 49°C.",
    page="MATERIALS AND METHODS, Heat Shock",
)
HEAT_TIMES = _paper(
    "15, 30, 45, 60, 120 min; duplicate time 0",
    "Cells were harvested by centrifugation 15, 30, 45, 60, and 120 min after the "
    "temperature shift and from duplicate cultures immediately before the "
    "temperature shift (time 0 min).",
    page="MATERIALS AND METHODS, Heat Shock",
)
ACID_STRAIN_AND_TEMPERATURE = _paper(
    30.0,
    "An overnight culture of strain ATCC-201388 was grown in YPD and used to "
    "inoculate two (2 l) flasks containing 200 ml of YPD. These were grown to "
    "$\\mathrm{OD}_{600}=0.5(\\sim1.5\\times10^{7}$ cell/ml) at 30°C.",
    page="MATERIALS AND METHODS, Acid",
    note="the acid series is strain ATCC-201388 at 30 C; the alkali series is "
    "'carried out as described for acid'",
)
ACID_AGENT = _paper(
    0.05,
    "To a final concentration of 0.05 M, 20 ml of succinic acid (0.5 M, titrated to "
    "pH 3.0 with Tris base) was added.",
    page="MATERIALS AND METHODS, Acid",
    note="succinic acid at 0.05 M final; the stock's Tris titrant is stated without "
    "an amount and is not a second dosed agent",
)
ACID_PH = _paper(
    4.0,
    "This brought the pH from 6.0 to 4.0. The media remained at pH 4.0 throughout "
    "the experiment.",
    page="MATERIALS AND METHODS, Acid",
)
ACID_TIMES = _paper(
    "10, 20, 40, 60, 80, 100 min; duplicate time 0",
    "Cells were harvested by centrifugation 10, 20, 40, 60, 80, and 100 min after "
    "the addition of acid and from duplicate cultures immediately before the "
    "addition of acid (time 0 min).",
    page="MATERIALS AND METHODS, Acid",
)
MSN_CULTURE = _paper(
    "Z985 (1097), acid, 0, 10 and 20 min",
    "Z985 (1097) was grown under the same conditions and cells were harvested 0, 10, "
    "and 20 min after the addition of acid.",
    page="MATERIALS AND METHODS, Acid",
    note="the msn2/4 columns: the mutant under the acid protocol (YPD, 30 C, succinic "
    "acid to 0.05 M, pH 4.0)",
)
ALKALI_AGENT = _paper(
    0.1,
    "The experiment was carried out as described for acid except that 20 ml of "
    "Tris-HCl (1 M, pH 8.25) was added to a final concentration of 0.1 M.",
    page="MATERIALS AND METHODS, Alkali",
    note="Tris (as Tris-HCl, pH 8.25) at 0.1 M final; strain, medium, temperature "
    "and time points are the acid protocol's",
)
ALKALI_PH = _paper(
    7.9,
    "This brought the pH from 6.0 to 7.9. The media remained at pH 7.9 throughout "
    "the experiment.",
    page="MATERIALS AND METHODS, Alkali",
)
PEROXIDE_STRAIN_AND_TEMPERATURE = _paper(
    30.0,
    "An overnight culture of strain ATCC-201388 was grown in YPD and used to "
    "inoculate two (2 l) flasks containing 200 ml of YPD. These were grown to "
    "$\\mathrm{OD}_{600}=0.7(\\sim2.1\\times10^{7}\\mathrm{cell}/$ ml) at 30°C.",
    page="MATERIALS AND METHODS, Hydrogen Peroxide",
)
PEROXIDE_AGENT = _paper(
    0.4,
    "Hydrogen peroxide was added to a final concentration of 0.4 mM.",
    page="MATERIALS AND METHODS, Hydrogen Peroxide",
)
PEROXIDE_TIMES = _paper(
    "10, 20, 40, 60, 100 min; duplicate time 0",
    "Cells were harvested by centrifugation 10, 20, 40, 60, and 100 min after the "
    "addition of hydrogen peroxide and from duplicate cultures immediately before "
    "the addition of hydrogen peroxide (time 0 min).",
    page="MATERIALS AND METHODS, Hydrogen Peroxide",
    note='the release labels its last peroxide column "Peroxide 120\'", not 100; '
    "the record stores the released label's 120 min and this sentence is kept so "
    "the disagreement is on the record",
)
SALT_STRAIN_AND_TEMPERATURE = _paper(
    30.0,
    "An overnight culture of strain ATCC-201388 was grown in YPD and used to "
    "inoculate seven (2 l) flasks containing 200 ml of YPD. These were grown to "
    "$\\mathrm{OD}_{600} = 0.6 - 0.8 (\\sim 1.8 - 2.4 \\times 10^{7}$ cell/ml) at "
    "30°C.",
    page="MATERIALS AND METHODS, Salt",
    note="the NaCl series is strain ATCC-201388 at 30 C; the sorbitol series is "
    "'carried out as described for salt'",
)
SALT_AGENT = _paper(
    1.0,
    "Sodium chloride was added to a final concentration of 1.0 M.",
    page="MATERIALS AND METHODS, Salt",
)
SALT_TIMES = _paper(
    "15, 30, 45, 60, 90, 120 min; duplicate time 0",
    "Cells were harvested by centrifugation 15, 30, 45, 60, 90, and 120 min after "
    "the addition of sodium chloride and from duplicate cultures immediately before "
    "the addition of sodium chloride (time 0 min).",
    page="MATERIALS AND METHODS, Salt",
    note="the release carries NaCl columns at 0, 15, 30, 45, 60 and 120 and sorbitol "
    "columns at 0, 15, 30, 45, 90 and 120, one time-0 column each; the records store "
    "the released labels",
)
SORBITOL_AGENT = _paper(
    1.5,
    "The experiment was carried out as described for salt except that sorbitol was "
    "added to a concentration of 1.5 M.",
    page="MATERIALS AND METHODS, Sorbitol",
)

# --------------------------------------------------------------------------- #
# Sourced values: arrays and the released signal
# --------------------------------------------------------------------------- #
_CHIPS = "MATERIALS AND METHODS, RNA Preparation, Probe Preparation, and DNA Chip"
_PROCESSING = "MATERIALS AND METHODS, Clustering Analysis of Gene Expression Profiles"

YE6100_SERIES = _paper(
    PLATFORM_YE6100,
    "For heat shock, acid, alkali, and hydrogen peroxide experiments, Affymetrix "
    "(Santa Clara, CA) YE6100 gene chips were used.",
    page=_CHIPS,
    note="the msn2/4 columns are an acid experiment, and their 56 empty ORF cells are "
    "the same 56 the later YE6100 columns leave empty",
)
S98_SERIES = _paper(
    PLATFORM_S98,
    "For salt and sorbitol experiments, the Affymetrix S98 yeast genome chips were "
    "used because of discontinuation of YE6100 Gene-Chip by the manufacturer.",
    page=_CHIPS,
)
SINGLE_SAMPLE_LABELING = _paper(
    "biotin-labeled cRNA, one sample per array",
    "mRNA isolation, cDNA preparation, biotin-labeled cRNA generation, and DNA "
    "microarray analysis were performed as described previously (Holstege et al., "
    "1998)",
    page=_CHIPS,
    note="one biotin-labeled sample per array, stained with streptavidin-"
    "phycoerythrin: a single-channel measurement with no co-hybridized reference",
)
CONTROL_SCALING = _paper(
    "scaled to a common reference profile by five spiked DNA controls",
    "scaled to a common reference profile based on fluorescent intensities of five "
    "DNA controls that were added after the preparation of total RNA.",
    page=_PROCESSING,
)
INTENSITY_FLOOR = _paper(
    20.0,
    "The normalized data were floored at 20 and downloaded from ChipDB as a text file.",
    page=_PROCESSING,
    note="the released table's minimum value is exactly 20.0 (32,099 cells), so the "
    "release is this floored, control-scaled table",
)
FOLD_CHANGE_BASELINE = _paper(
    "fc = a_ti / a_t0",
    "The SAS software package was used to calculate the fold changes for each gene "
    "as follows:",
    page=_PROCESSING,
    note="equation 3 of the Methods, fc = a_ti / a_t0: the paper's comparator of a "
    "time point is its own series' time 0, which is why each record's reference is "
    "that series' time-0 profile",
)
PRESENT_CALL = _paper(
    "present (P)",
    "was scored as “present” (P) according to the GeneChip software (Affymetrix)",
    page=_PROCESSING,
)
CALL_CODES = SourcedValue(
    value="1 = P (present), 0 = A (absent)",
    quote=CALL_HEADER,
    provenance=Provenance(
        source_uri=SI1_REL,
        citation_key=CITATION_KEY,
        sha256=SI1_SHA256,
        method="header row of the released table",
        page="every call column's header cell",
    ),
)
DATA_SITE = _paper(
    "web.wi.mit.edu/young/environment/",
    "Additional detailed information and interactive databases supporting this "
    "study can be found on the World Wide Web at web.wi.mit.edu/young/environment/.",
    page="RESULTS, first paragraph",
    note="the Young-lab site the released table environ.txt was served from; "
    "si/si1.txt is its Wayback capture",
)


# --------------------------------------------------------------------------- #
# The released sample columns
# --------------------------------------------------------------------------- #
class SeriesSpec(BaseModel):
    """One time course of the release: its strain, array and environmental change."""

    name: str
    strain: str
    array_platform: str
    base_temperature_c: float
    treated_temperature_c: float
    agent: str | None
    time_zero_columns: tuple[str, ...]


class SampleSpec(BaseModel):
    """One released sample column: its series and the minutes its label states."""

    column: str
    series: str
    minutes: int


SERIES: dict[str, SeriesSpec] = {
    spec.name: spec
    for spec in (
        SeriesSpec(
            name="Heat",
            strain="wt-P82a",
            array_platform=PLATFORM_YE6100,
            base_temperature_c=HEAT_STRAIN_AND_BASE_TEMPERATURE.value,
            treated_temperature_c=HEAT_SHIFT_TEMPERATURE.value,
            agent=None,
            time_zero_columns=("Heat 0' (A)", "Heat 0' (B)"),
        ),
        SeriesSpec(
            name="Acid",
            strain="ATCC-201388",
            array_platform=PLATFORM_YE6100,
            base_temperature_c=ACID_STRAIN_AND_TEMPERATURE.value,
            treated_temperature_c=ACID_STRAIN_AND_TEMPERATURE.value,
            agent="acid",
            time_zero_columns=("Acid 0' (A)", "Acid 0' (B)"),
        ),
        SeriesSpec(
            name="Alkali",
            strain="ATCC-201388",
            array_platform=PLATFORM_YE6100,
            base_temperature_c=ACID_STRAIN_AND_TEMPERATURE.value,
            treated_temperature_c=ACID_STRAIN_AND_TEMPERATURE.value,
            agent="alkali",
            time_zero_columns=("Alkali 0' (A)", "Alkali 0' (B)"),
        ),
        SeriesSpec(
            name="msn2/4 acid",
            strain="Z985 (1097)",
            array_platform=PLATFORM_YE6100,
            base_temperature_c=ACID_STRAIN_AND_TEMPERATURE.value,
            treated_temperature_c=ACID_STRAIN_AND_TEMPERATURE.value,
            agent="acid",
            time_zero_columns=("msn2/4 acid 0'",),
        ),
        SeriesSpec(
            name="Peroxide",
            strain="ATCC-201388",
            array_platform=PLATFORM_YE6100,
            base_temperature_c=PEROXIDE_STRAIN_AND_TEMPERATURE.value,
            treated_temperature_c=PEROXIDE_STRAIN_AND_TEMPERATURE.value,
            agent="peroxide",
            time_zero_columns=("Peroxide 0' (A)", "Peroxide 0' (B)"),
        ),
        SeriesSpec(
            name="NaCl",
            strain="ATCC-201388",
            array_platform=PLATFORM_S98,
            base_temperature_c=SALT_STRAIN_AND_TEMPERATURE.value,
            treated_temperature_c=SALT_STRAIN_AND_TEMPERATURE.value,
            agent="nacl",
            time_zero_columns=("NaCl 0'",),
        ),
        SeriesSpec(
            name="Sorbitol",
            strain="ATCC-201388",
            array_platform=PLATFORM_S98,
            base_temperature_c=SALT_STRAIN_AND_TEMPERATURE.value,
            treated_temperature_c=SALT_STRAIN_AND_TEMPERATURE.value,
            agent="sorbitol",
            time_zero_columns=("Sorbitol 0'",),
        ),
    )
}

#: Minutes of each series' columns, in the release's column order. A repeated 0 is the
#: (A) and (B) time-0 pair.
_SERIES_MINUTES: tuple[tuple[str, tuple[int, ...]], ...] = (
    ("Heat", (0, 0, 15, 30, 45, 60, 120)),
    ("Acid", (0, 0, 10, 20, 40, 60, 80, 100)),
    ("Alkali", (0, 0, 10, 20, 40, 60, 80, 100)),
    ("msn2/4 acid", (0, 10, 20)),
    ("Peroxide", (0, 0, 10, 20, 40, 60, 120)),
    ("NaCl", (0, 15, 30, 45, 60, 120)),
    ("Sorbitol", (0, 15, 30, 45, 90, 120)),
)


def _series_samples(series: str, minutes: tuple[int, ...]) -> list[SampleSpec]:
    """The released column labels of one series: ``<series> <minutes>'[ (A|B)]``."""
    paired = minutes.count(0) == 2
    samples: list[SampleSpec] = []
    for position, minute in enumerate(minutes):
        suffix = f" ({'AB'[position]})" if paired and minute == 0 else ""
        samples.append(
            SampleSpec(
                column=f"{series} {minute}'{suffix}", series=series, minutes=minute
            )
        )
    return samples


#: The 45 released sample columns, in the release's order.
SAMPLES: list[SampleSpec] = [
    sample
    for series, minutes in _SERIES_MINUTES
    for sample in _series_samples(series, minutes)
]
SAMPLE_COLUMNS: list[str] = [sample.column for sample in SAMPLES]


# --------------------------------------------------------------------------- #
# Typed gaps
# --------------------------------------------------------------------------- #
def _looked_in_paper(page: str) -> Provenance:
    """The paper OCR as the place a gap was looked for."""
    return Provenance(
        source_uri=PAPER_MD,
        citation_key=CITATION_KEY,
        sha256=PAPER_MD_SHA256,
        method=OCR_METHOD,
        page=page,
    )


def aerobicity_gap() -> ProvenanceGap:
    """The typed absence of an oxygen regime: the paper states none for its cultures."""
    return ProvenanceGap(
        field="aerobicity",
        reason=ProvenanceGapReason.not_reported_by_primary,
        looked_in=_looked_in_paper(
            "MATERIALS AND METHODS: Heat Shock, Acid, Alkali, Hydrogen Peroxide, Salt, "
            "Sorbitol"
        ),
        note="the Methods state the flask and culture volumes (1500 ml in 4 l flasks; "
        "200 ml in 2 l flasks) and no shaking, aeration or oxygen regime; the paper "
        "was searched for rpm, shak, aerat, oxygen and aerobic (the one rpm hit is "
        "the hybridization rotisserie), so the regime is a gap rather than a guessed "
        "'aerobic'",
    )


def placement_gap() -> ProvenanceGap:
    """The typed absence of construct bytes for the HSP82 copy integrated at his3."""
    return ProvenanceGap(
        field="placement",
        reason=ProvenanceGapReason.not_released_by_primary,
        looked_in=_looked_in_paper(_STRAINS),
        note="the Strains list writes the integration as 'his3::HSP82' and cites "
        "Borkovich et al. 1989 for the HSP82 / HSC82 equivalence; no construct map, "
        "accession or coordinate is deposited",
    )


def reference_call_gap() -> ProvenanceGap:
    """``detection_call`` of a two-array time-0 mean: a call is made per array."""
    return ProvenanceGap(
        field="detection_call",
        reason=ProvenanceGapReason.not_reported_by_primary,
        looked_in=Provenance(
            source_uri=SI1_REL,
            citation_key=CITATION_KEY,
            sha256=SI1_SHA256,
            page="the (A) and (B) time-0 columns and their call columns",
        ),
        note="the reference is the per-ORF mean of the series' two time-0 arrays; the "
        "release prints one call per array and the paper states no rule that turns "
        "two arrays' calls into one, so the mean carries none. Each time-0 array is "
        "stored as its own record with its own calls",
    )


# --------------------------------------------------------------------------- #
# Genotype and reference genome
# --------------------------------------------------------------------------- #
def released_deletion(
    gene: str, marker: str, strain: str, written: str
) -> ReleasedIdentifierPerturbation:
    """A deletion the Strains list writes, with its marker and strain, verbatim."""
    return ReleasedIdentifierPerturbation(
        systematic_gene_name=gene,
        gene_namespace=SGD_S288C_NAMESPACE,
        perturbed_gene_name=gene,
        identifier_kind=f"Strains list genotype entry, verbatim ('{written}')",
        strain_label=strain,
        released_kind=ReleasedKind.deletion,
        cassette=marker,
        strain_id="W303",
    )


def hsp82_integration() -> GeneAdditionPerturbation:
    """The HSP82 copy of wt-P82a, written ``his3::HSP82`` in the Strains list."""
    return GeneAdditionPerturbation(
        systematic_gene_name="HSP82",
        gene_namespace=SGD_S288C_NAMESPACE,
        perturbed_gene_name="HSP82",
        source_organism=SPECIES,
        is_heterologous=False,
        localization=Localization.chromosomal_integration,
        construct_name="his3::HSP82",
        integration_locus="his3",
        placement=None,
        provenance_gaps=[placement_gap()],
    )


def genotype_for(strain: str) -> Genotype:
    """The strain of one series, as the Strains list writes it; no genome consulted."""
    if strain == "ATCC-201388":
        return Genotype(perturbations=[])
    if strain == "Z985 (1097)":
        return Genotype(
            perturbations=[
                released_deletion("MSN2", "HIS3", strain, "msn2D::HIS3"),
                released_deletion("MSN4", "TRP1", strain, "msn4D::TRP1"),
            ]
        )
    if strain == "wt-P82a":
        return Genotype(
            perturbations=[
                released_deletion("HSC82", "LEU2", strain, "hsc82D::LEU2"),
                released_deletion("HSP82", "LEU2", strain, "hsp82D::LEU2"),
                hsp82_integration(),
            ]
        )
    raise KeyError(f"no genotype mapping for strain {strain!r}")


def atcc_background() -> EukaryoticStrainBackground:
    """ATCC-201388: ``Mata his3D1 leu2D0 met15D0 ura3D0 (S288c)``, typed."""
    quoted = [ATCC_GENOTYPE]
    return EukaryoticStrainBackground(
        name=ATCC_GENOTYPE.value,
        reference_strain="S288C",
        assembly_set=SGD_S288C_R64,
        parents=["S288c"],
        genotype_statement="Mata his3D1 leu2D0 met15D0 ura3D0 (S288c)",
        mating_type=MatingType.a,
        ploidy="haploid",
        alleles=[
            standard_allele(allele, Zygosity.haploid, provenance=quoted)
            for allele in ("his3Δ1", "leu2Δ0", "met15Δ0", "ura3Δ0")
        ],
        provenance=quoted,
    )


def genome_reference_for(strain: str) -> ReferenceGenome | StrainReferenceGenome:
    """The reference a series' ORF names and strain edits are written against.

    ATCC-201388 is an S288c strain whose four marker alleles the paper states, so it
    carries the typed background. The two W303 strains pin the same S288C release
    (the ORF names of the arrays are S288C names) under the strain name ``W303``.
    """
    if strain == "ATCC-201388":
        return StrainReferenceGenome(
            species=SPECIES,
            strain=ATCC_GENOTYPE.value,
            ploidy="haploid",
            background=atcc_background(),
            assembly_set=SGD_S288C_R64,
            assembly_accession=SGD_S288C_R64_GENBANK_ACCESSION,
        )
    if strain in ("Z985 (1097)", "wt-P82a"):
        return ReferenceGenome(
            species=SPECIES,
            strain="W303",
            ploidy="haploid",
            assembly_set=SGD_S288C_R64,
            assembly_accession=SGD_S288C_R64_GENBANK_ACCESSION,
        )
    raise KeyError(f"no reference genome for strain {strain!r}")


# --------------------------------------------------------------------------- #
# Environment
# --------------------------------------------------------------------------- #
def ypd_medium() -> Media:
    """The library liquid YPD with this paper's own recipe sentence appended."""
    return restated(YPD_LIQUID, YPD_RECIPE, YPD_ALL_CONDITIONS)


def succinic_acid() -> Compound:
    """Succinic acid, keyed by the InChIKey of its structure."""
    return resolved_compound(
        "succinic acid", smiles="OC(=O)CCC(O)=O", derive_from_smiles=True
    )


def tris() -> Compound:
    """Tris base, 2-amino-2-(hydroxymethyl)propane-1,3-diol, keyed by its structure."""
    return resolved_compound("Tris", smiles="NC(CO)(CO)CO", derive_from_smiles=True)


def _molar(value: float, unit: ConcentrationUnit) -> Concentration:
    """A stated final concentration."""
    return Concentration(value=value, unit=unit)


def _ph(value: float) -> EnvironmentPhysicalPerturbation:
    """The pH the culture was brought to and held at."""
    return EnvironmentPhysicalPerturbation(
        factor=PhysicalFactor.ph,
        magnitude=Concentration(value=value, unit=ConcentrationUnit.ph),
    )


def agent_perturbations(agent: str | None) -> list[EnvironmentPerturbationType]:
    """The environmental change of a series, as the Methods state its agent and dose."""
    if agent is None:
        return []
    if agent == "acid":
        return [
            SmallMoleculePerturbation(
                compound=succinic_acid(),
                concentration=_molar(ACID_AGENT.value, ConcentrationUnit.molar),
            ),
            _ph(ACID_PH.value),
        ]
    if agent == "alkali":
        return [
            SmallMoleculePerturbation(
                compound=tris(),
                concentration=_molar(ALKALI_AGENT.value, ConcentrationUnit.molar),
            ),
            _ph(ALKALI_PH.value),
        ]
    if agent == "peroxide":
        return [
            SmallMoleculePerturbation(
                compound=resolved_compound("hydrogen peroxide"),
                concentration=_molar(
                    PEROXIDE_AGENT.value, ConcentrationUnit.millimolar
                ),
            )
        ]
    if agent == "nacl":
        return [
            SmallMoleculePerturbation(
                compound=resolved_compound("sodium chloride"),
                concentration=_molar(SALT_AGENT.value, ConcentrationUnit.molar),
            )
        ]
    if agent == "sorbitol":
        return [
            SmallMoleculePerturbation(
                compound=resolved_compound("sorbitol"),
                concentration=_molar(SORBITOL_AGENT.value, ConcentrationUnit.molar),
            )
        ]
    raise KeyError(f"no environmental change named {agent!r}")


def environment_for(series: SeriesSpec, minutes: int) -> Environment:
    """The culture of one sample: the base medium at time 0, the change after it.

    A ``0'`` column was harvested "immediately before" the change, so it is the base
    culture with no agent and no duration; a later column is the changed culture
    ``minutes`` after the change.
    """
    if minutes < 0:
        raise ValueError(f"a sample time cannot be negative: {minutes}")
    if minutes == 0:
        return Environment(
            media=ypd_medium(),
            temperature=Temperature(value=series.base_temperature_c),
            perturbations=[],
            aerobicity=None,
            provenance_gaps=[aerobicity_gap()],
        )
    return Environment(
        media=ypd_medium(),
        temperature=Temperature(value=series.treated_temperature_c),
        perturbations=agent_perturbations(series.agent),
        aerobicity=None,
        duration_hours=minutes / 60.0,
        provenance_gaps=[aerobicity_gap()],
    )


# --------------------------------------------------------------------------- #
# The released table
# --------------------------------------------------------------------------- #
class ReleasedTable(BaseModel):
    """The released grid: per sample column, the ORFs that carry a value and a call."""

    orfs: list[str]
    genes: list[str]
    columns: list[str]
    values: dict[str, dict[str, float]]
    calls: dict[str, dict[str, MicroarrayDetectionCall]]

    @property
    def n_values(self) -> int:
        """Cells that carry a value (and so a call)."""
        return sum(len(column) for column in self.values.values())


def _read_rows(path: str | Path) -> list[list[str]]:
    """The tab-separated rows of a released copy, header first."""
    with open(path, newline="", encoding=RAW_ENCODING) as handle:
        rows = list(csv.reader(handle, delimiter="\t"))
    if not rows:
        raise RuntimeError(f"{path} is empty")
    return rows


def _parse(
    path: str | Path,
    call_codes: dict[str, MicroarrayDetectionCall],
    is_call_header: Callable[[str, str], bool],
) -> ReleasedTable:
    """Read one released copy: ``ORF, Gene`` then a value and a call cell per sample."""
    rows = _read_rows(path)
    header, body = rows[0], rows[1:]
    if header[:2] != [ORF_COLUMN, GENE_COLUMN] or len(header) % 2 != 0:
        raise RuntimeError(f"{path}: unexpected header {header[:4]}")
    columns = header[2::2]
    for column, call_header in zip(columns, header[3::2], strict=True):
        if not is_call_header(column, call_header):
            raise RuntimeError(
                f"{path}: column after {column!r} is {call_header!r}, not its call"
            )
    values: dict[str, dict[str, float]] = {column: {} for column in columns}
    calls: dict[str, dict[str, MicroarrayDetectionCall]] = {c: {} for c in columns}
    orfs: list[str] = []
    genes: list[str] = []
    for row in body:
        if len(row) != len(header):
            raise RuntimeError(
                f"{path}: row {row[:1]} has {len(row)} cells, not {len(header)}"
            )
        orf = row[0]
        orfs.append(orf)
        genes.append(row[1])
        for position, column in enumerate(columns):
            value, call = row[2 + 2 * position], row[3 + 2 * position]
            if value == "" and call == "":
                continue
            if value == "" or call not in call_codes:
                raise RuntimeError(
                    f"{path}: {orf} / {column} pairs value {value!r} with call {call!r}"
                )
            values[column][orf] = float(value)
            calls[column][orf] = call_codes[call]
    return ReleasedTable(
        orfs=orfs, genes=genes, columns=columns, values=values, calls=calls
    )


def parse_release(path: str | Path) -> ReleasedTable:
    """``si1.txt``: every call column is headed ``Call:1=P, 0=A`` and prints 1 or 0."""
    return _parse(path, CALL_OF_CODE, lambda _, call: call.startswith(CALL_HEADER))


def parse_second_copy(path: str | Path) -> ReleasedTable:
    """``si2.txt``: each call column is headed ``<sample> Call`` and prints P or A."""
    return _parse(
        path, CALL_OF_LETTER, lambda column, call: call == column + SI2_CALL_SUFFIX
    )


def check_released_shape(table: ReleasedTable) -> None:
    """The released table still carries the rows, columns and cell counts pinned here."""
    if table.columns != SAMPLE_COLUMNS:
        raise RuntimeError(
            f"released sample columns are not the {len(SAMPLE_COLUMNS)} pinned labels: "
            f"{[c for c in table.columns if c not in SAMPLE_COLUMNS][:5]}"
        )
    if len(table.orfs) != N_RELEASED_ORFS:
        raise RuntimeError(
            f"the release holds {len(table.orfs)} ORF rows, not {N_RELEASED_ORFS}"
        )
    if len(set(table.orfs)) != len(table.orfs):
        raise RuntimeError("the release repeats an ORF")
    if table.n_values != N_RELEASED_VALUES:
        raise RuntimeError(
            f"the release holds {table.n_values} values, not {N_RELEASED_VALUES}"
        )


def audit_second_copy(table: ReleasedTable, second: ReleasedTable) -> None:
    """Assert the ExpressDB copy states the same ORFs, values and calls.

    The second copy is the same release served by another site; it is checked, and
    nothing is stored from it. A copy that disagrees raises rather than being ignored.
    """
    if second.orfs != table.orfs or second.columns != table.columns:
        raise RuntimeError("the second released copy lists other ORFs or samples")
    for column in table.columns:
        if second.values[column] != table.values[column]:
            raise RuntimeError(f"the second released copy differs in values: {column}")
        if second.calls[column] != table.calls[column]:
            raise RuntimeError(f"the second released copy differs in calls: {column}")


# --------------------------------------------------------------------------- #
# Phenotypes
# --------------------------------------------------------------------------- #
def sample_phenotype(
    table: ReleasedTable, column: str, array_platform: str
) -> SingleChannelMicroarrayExpressionPhenotype:
    """One released array: its values and calls, verbatim, under its column label."""
    return SingleChannelMicroarrayExpressionPhenotype(
        expression_intensity=table.values[column],
        detection_call=table.calls[column],
        measurement_type=MEASUREMENT_TYPE,
        array_platform=array_platform,
        intensity_floor=INTENSITY_FLOOR.value,
        replicate_id=column,
    )


def reference_phenotype(
    table: ReleasedTable, series: SeriesSpec
) -> SingleChannelMicroarrayExpressionPhenotype:
    """The series' time-0 profile: its one array, or the per-ORF mean of its two.

    A two-array mean is taken over the ORFs both arrays carry a value for (the same
    set in this release) and has no detection call; a one-array reference is that
    array's values and calls with no ``replicate_id``, since it stands for the
    series' baseline rather than for one of several arrays.
    """
    columns = series.time_zero_columns
    if len(columns) == 1:
        return SingleChannelMicroarrayExpressionPhenotype(
            expression_intensity=table.values[columns[0]],
            detection_call=table.calls[columns[0]],
            measurement_type=MEASUREMENT_TYPE,
            array_platform=series.array_platform,
            intensity_floor=INTENSITY_FLOOR.value,
            replicate_id=None,
        )
    first, second = (table.values[column] for column in columns)
    if set(first) != set(second):
        raise RuntimeError(
            f"the two time-0 arrays of {series.name} carry values for different ORFs"
        )
    return SingleChannelMicroarrayExpressionPhenotype(
        expression_intensity={orf: (first[orf] + second[orf]) / 2.0 for orf in first},
        detection_call=None,
        measurement_type=MEASUREMENT_TYPE,
        array_platform=series.array_platform,
        intensity_floor=INTENSITY_FLOOR.value,
        replicate_id=None,
        provenance_gaps=[reference_call_gap()],
    )


# --------------------------------------------------------------------------- #
# Raw mirror
# --------------------------------------------------------------------------- #
def _data_root() -> str:
    """``DATA_ROOT`` from the environment (the mirror + build tree live under it)."""
    return os.environ["DATA_ROOT"]


def raw_mirror_dir(data_root: str | None = None) -> Path:
    """``$DATA_ROOT/torchcell-raw/caustonRemodelingYeastGenome2001``."""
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


class DropLog(BaseModel):
    """The build's retention accounting (no rule drops a Causton record)."""

    dataset: str
    source_records: int
    kept_records: int
    dropped_records: int
    source_values: int
    kept_values: int
    rules: list[dict[str, Any]]


@register_dataset
class SingleChannelMicroarrayCauston2001Dataset(ExperimentDataset):
    """Causton 2001 environmental-change time courses (45 Affymetrix arrays)."""

    organism = Organism.scerevisiae

    def __init__(
        self,
        root: str = "data/torchcell/single_channel_microarray_causton2001",
        io_workers: int = 0,
        transform: Callable[..., Any] | None = None,
        pre_transform: Callable[..., Any] | None = None,
        **kwargs: Any,
    ) -> None:
        """Initialize; every gene is stored under the ``ORF`` cell the release writes."""
        super().__init__(root, io_workers, transform, pre_transform, **kwargs)

    @property
    def experiment_class(self) -> type[Experiment]:
        """Experiment schema class produced by this dataset."""
        return SingleChannelMicroarrayExpressionExperiment

    @property
    def reference_class(self) -> type[ExperimentReference]:
        """Experiment-reference schema class produced by this dataset."""
        return SingleChannelMicroarrayExpressionExperimentReference

    @property
    def raw_file_names(self) -> list[str]:
        """The released table and its second public copy."""
        return [SI1_FILENAME, SI2_FILENAME]

    def download(self) -> None:
        """Link the mirror files into ``raw/`` after verifying each against its pin."""
        data_root = _data_root()
        manifest = load_manifest(data_root)
        os.makedirs(self.raw_dir, exist_ok=True)
        for relpath, expected in ((SI1_REL, SI1_SHA256), (SI2_REL, SI2_SHA256)):
            check_manifest_pin(relpath, manifest_sha256(manifest, relpath), expected)
            src = raw_mirror_dir(data_root) / relpath
            if not src.exists():
                raise RuntimeError(f"required raw artifact missing from mirror: {src}")
            link_verified(src, osp.join(self.raw_dir, osp.basename(relpath)), expected)
        log.info(
            "Causton 2001 artifacts linked into %s (sha256 verified)", self.raw_dir
        )

    def _reference(
        self, table: ReleasedTable, series: SeriesSpec
    ) -> SingleChannelMicroarrayExpressionExperimentReference:
        """The series' baseline: its strain's reference, base culture, time-0 profile."""
        return SingleChannelMicroarrayExpressionExperimentReference(
            dataset_name=self.name,
            genome_reference=genome_reference_for(series.strain),
            environment_reference=environment_for(series, 0),
            phenotype_reference=reference_phenotype(table, series),
        )

    @post_process
    def process(self) -> None:
        """One record per released sample column (45); write LMDB."""
        verify_raw_files(
            self.raw_dir, {SI1_FILENAME: SI1_SHA256, SI2_FILENAME: SI2_SHA256}
        )
        table = parse_release(osp.join(self.raw_dir, SI1_FILENAME))
        check_released_shape(table)
        audit_second_copy(
            table, parse_second_copy(osp.join(self.raw_dir, SI2_FILENAME))
        )

        references = {
            name: self._reference(table, series) for name, series in SERIES.items()
        }
        publication = Publication(doi=DOI, doi_url=f"https://doi.org/{DOI}")

        os.makedirs(self.preprocess_dir, exist_ok=True)
        os.makedirs(self.processed_dir, exist_ok=True)
        env, interned_env = self._open_write_lmdb(osp.join(self.processed_dir, "lmdb"))
        idx = 0
        kept_values = 0
        with env.begin(write=True) as txn, interned_env.begin(write=True) as itxn:
            for sample in tqdm(SAMPLES, desc="causton2001"):
                series = SERIES[sample.series]
                phenotype = sample_phenotype(
                    table, sample.column, series.array_platform
                )
                experiment = SingleChannelMicroarrayExpressionExperiment(
                    dataset_name=self.name,
                    genotype=genotype_for(series.strain),
                    environment=environment_for(series, sample.minutes),
                    phenotype=phenotype,
                )
                txn.put(
                    f"{idx}".encode(),
                    self._intern_record(
                        experiment, references[sample.series], publication, itxn
                    ),
                )
                idx += 1
                kept_values += len(phenotype.expression_intensity)
        env.close()
        interned_env.close()

        n_samples = len(table.columns)
        drop_log = DropLog(
            dataset=self.name,
            source_records=n_samples,
            kept_records=idx,
            dropped_records=n_samples - idx,
            source_values=table.n_values,
            kept_values=kept_values,
            rules=[
                {
                    "rule": "none",
                    "scope": "sample column",
                    "description": (
                        "every released sample column is a record and every cell "
                        "that carries a value is a key with its call; an empty cell "
                        "(no value and no call printed) is not a measurement and is "
                        "not a key. The second released copy (si2.txt) is checked "
                        "equal and contributes no record"
                    ),
                    "n_records": 0,
                    "items": [],
                }
            ],
        )
        with open(osp.join(self.preprocess_dir, "dropped_records.json"), "w") as handle:
            handle.write(drop_log.model_dump_json(indent=2))
        log.info("Wrote %d Causton2001 records (%d values) to LMDB", idx, kept_values)

    def preprocess_raw(self, df: Any, preprocess: dict[str, Any] | None = None) -> Any:
        """Preprocessing is handled inside process() for this dataset."""
        return df

    def create_experiment(self) -> None:
        """Experiment construction is handled inline in process() for this dataset."""
        raise NotImplementedError


# --------------------------------------------------------------------------- #
# Verification (L0-L4)
# --------------------------------------------------------------------------- #
DATASET_NAME = "single_channel_microarray_causton2001"
DATASET_ROOT = f"data/torchcell/{DATASET_NAME}"

VERIFICATION_PROVENANCE = Provenance(
    source_uri=f"$DATA_ROOT/{RAW_DIR_REL}/{SI1_REL}",
    citation_key=CITATION_KEY,
    sha256=SI1_SHA256,
    method=(
        "the Young-lab table environ.txt: one record per released sample column (one "
        "Affymetrix GeneChip), the column's control-scaled signal floored at 20 and "
        "its present/absent call per released ORF, against the series' own time-0 "
        "profile"
    ),
    page="Mol Biol Cell 12:323, Materials and Methods",
)


def sourced_values() -> list[SourcedValue]:
    """Every sourced value this module binds to a verbatim quote."""
    return [value for value in globals().values() if isinstance(value, SourcedValue)]


def _l1_released_value_count(
    records: Sequence[dict[str, Any]], table: ReleasedTable
) -> LevelResult:
    """L1: the stored signals number the release's non-empty cells, and so do the calls."""
    n_values = 0
    n_calls = 0
    for record in records:
        phenotype = record["experiment"]["phenotype"]
        n_values += len(phenotype["expression_intensity"])
        n_calls += len(phenotype["detection_call"] or {})
    passed = n_values == n_calls == table.n_values
    return LevelResult(
        level=Level.L1,
        name="released_value_count",
        passed=passed,
        message=f"{n_values} stored signals and {n_calls} stored calls against "
        f"{table.n_values} released cells that carry a value",
        details={
            "n_stored_values": n_values,
            "n_stored_calls": n_calls,
            "n_released_values": table.n_values,
        },
    )


def _l2_released_fidelity(
    records: Sequence[dict[str, Any]], table: ReleasedTable
) -> LevelResult:
    """L2: each record is its released column verbatim, and each column is stored once.

    A record names its array by the released column label (``replicate_id``), so the
    comparison is by label: the stored signal and call maps equal the column's own, a
    record under a label the release does not print fails, and so does a released
    column with no record or with more than one.
    """
    seen: list[str] = []
    not_released: list[str] = []
    drifted: list[str] = []
    for record in records:
        phenotype = record["experiment"]["phenotype"]
        column = phenotype["replicate_id"]
        if column not in table.values:
            not_released.append(str(column))
            continue
        seen.append(column)
        if (
            phenotype["expression_intensity"] != table.values[column]
            or phenotype["detection_call"] != table.calls[column]
        ):
            drifted.append(column)
    repeated = sorted({column for column in seen if seen.count(column) > 1})
    not_stored = [column for column in table.columns if column not in seen]
    passed = not (not_released or drifted or repeated or not_stored)
    return LevelResult(
        level=Level.L2,
        name="released_value_fidelity",
        passed=passed,
        message=(
            f"{len(records)} stored records equal the {len(table.columns)} released "
            "sample columns exactly"
            if passed
            else f"{len(not_released)} records are not released columns, "
            f"{len(drifted)} differ from their column, {len(repeated)} columns are "
            f"stored more than once and {len(not_stored)} are not stored"
        ),
        details={
            "n_stored": len(records),
            "n_released": len(table.columns),
            "not_released": not_released,
            "drifted": drifted,
            "repeated": repeated,
            "not_stored": not_stored,
        },
    )


def _l3_reference_is_series_time_zero(
    records: Sequence[dict[str, Any]], table: ReleasedTable
) -> LevelResult:
    """L3: each record's reference profile is its own series' time-0 profile.

    The paper's fold change divides by the series' time 0 (``FOLD_CHANGE_BASELINE``),
    and a ratio is only meaningful within one array platform, so the reference also
    names the record's own ``array_platform``.
    """
    series_of = {sample.column: SERIES[sample.series] for sample in SAMPLES}
    wrong: list[str] = []
    for record in records:
        phenotype = record["experiment"]["phenotype"]
        column = str(phenotype["replicate_id"])
        reference = record["reference"]["phenotype_reference"]
        if column not in series_of:
            wrong.append(column)
            continue
        expected = reference_phenotype(table, series_of[column])
        if (
            reference["expression_intensity"] != expected.expression_intensity
            or reference["array_platform"] != phenotype["array_platform"]
        ):
            wrong.append(column)
    return l3_convention(
        "reference_is_series_time_zero",
        not wrong,
        detail=f"{len(wrong)} of {len(records)} records carry a reference that is "
        f"not their series' time-0 profile on their own array: {wrong[:10]}",
    )


def _l3_provenance_audit(library_root: str) -> LevelResult:
    """L3: every sourced quote is still verbatim in its sha256-pinned mirror file."""
    results = [audit_sourced_value(value, library_root) for value in sourced_values()]
    failed = [result.details for result in results if not result.passed]
    return LevelResult(
        level=Level.L3,
        name="sourced_value_audit",
        passed=not failed,
        message=(
            f"{len(results)} sourced values backed by verbatim quotes"
            if not failed
            else f"{len(failed)}/{len(results)} sourced values failed the audit"
        ),
        details={"n_sourced": len(results), "failed": failed},
    )


def _l4_sgd_containment(
    records: Sequence[dict[str, Any]], sgd_genes: set[str]
) -> LevelResult:
    """L4 finding: how many released ORF names are S288C gene ids.

    A FINDING, never a gate (the genome is a separate layer and does not fail a
    store): the arrays predate the current annotation and every released name is
    stored as released, so the row always passes and the message carries the count.
    """
    names: set[str] = set()
    for record in records:
        names.update(record["experiment"]["phenotype"]["expression_intensity"])
    absent = sorted(names - sgd_genes)
    return LevelResult(
        level=Level.L4,
        name="released_name_containment_sgd",
        passed=True,
        message=f"finding: {len(names) - len(absent)} of {len(names)} released ORF "
        "names are S288C gene ids",
        details={
            "n_names": len(names),
            "n_absent": len(absent),
            "absent_head": absent[:20],
        },
    )


def verify_build(dataset_root: str, data_root: str | None = None) -> VerificationReport:
    """L0-L4 for a built store, re-reading the released table the build consumed.

    The table is the store's own ``raw/si1.txt``, held to the module's pin before it
    is parsed. The quote audit runs when the library mirror is mounted under
    ``data_root``.
    """
    from pydantic import TypeAdapter

    from torchcell.datamodels.schema import ExperimentType
    from torchcell.verification import runners

    data_root = data_root or _data_root()
    records = runners.load_records(dataset_root)
    report = VerificationReport(
        dataset_name=DATASET_NAME, provenance=VERIFICATION_PROVENANCE
    )
    report.add(
        l0_structural(
            (record["experiment"] for record in records),
            TypeAdapter(ExperimentType).validate_python,
        )
    )
    report.add(l1_count(len(records), N_RELEASED_SAMPLES))
    raw_dir = osp.join(dataset_root, "raw")
    verify_raw_files(raw_dir, {SI1_FILENAME: SI1_SHA256})
    table = parse_release(osp.join(raw_dir, SI1_FILENAME))
    report.add(_l1_released_value_count(records, table))
    report.add(_l2_released_fidelity(records, table))
    report.add(_l3_reference_is_series_time_zero(records, table))
    library_root = osp.join(data_root, "torchcell-library")
    if library_available(library_root):
        report.add(_l3_provenance_audit(library_root))
    report.add(_l4_sgd_containment(records, runners._sgd_gene_set(data_root)))
    return report


def main() -> None:
    """Build/load the dataset for interactive debugging."""
    from dotenv import load_dotenv

    load_dotenv()
    data_root = os.environ["DATA_ROOT"]
    root = osp.join(data_root, "data/torchcell/single_channel_microarray_causton2001")
    dataset = SingleChannelMicroarrayCauston2001Dataset(root=root)
    print(f"len = {len(dataset)}")
    print(json.dumps(dataset[0]["experiment"], indent=2, default=str)[:2000])


if __name__ == "__main__":
    main()
