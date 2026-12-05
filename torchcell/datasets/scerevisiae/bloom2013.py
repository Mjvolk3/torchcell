# torchcell/datasets/scerevisiae/bloom2013
# [[torchcell.datasets.scerevisiae.bloom2013]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/datasets/scerevisiae/bloom2013
# Test file: tests/torchcell/datasets/scerevisiae/test_bloom2013.py
"""Bloom 2013 BYxRM segregant panel: 1,008 haploid segregants, 46 growth traits, one
record per released replicate measurement (Nature 494:234, doi:10.1038/nature11867;
citation key ``bloomFindingSourcesMissing2013``).

RELEASE. The paper's SI points at ``http://genomics-pubs.princeton.edu/YeastCross_BYxRM/``
(``si/si1.md``), whose data page (``data/data.shtml`` in the raw mirror) lists three
per-segregant files. ``pheno_raw.Rdata`` is an R list of 46 traits, each a named list of
segregants, each a numeric vector of replicate measurements: 96,745 slots, of which
87,456 hold a value and 9,289 are ``NA`` (a colony removed in image processing, which is
missing data and not a measurement). ``BYxRM_PhenoData.txt`` is the 1,008 x 46 table of
per-segregant means (43,946 values, 2,422 ``NA``); ``BYxRM_GenoData.txt`` is the
11,623 marker x 1,008 segregant call matrix.

RECORD. One record per non-``NA`` replicate slot (87,456), with ``replicate_id`` the
1-based position of the slot in the released vector, ``n_samples=1`` and no dispersion.
The mean table is not stored a second time: every one of its 43,946 values is the mean
of that segregant's stored replicates (largest absolute difference 5.3e-14) and every
one of its 2,422 ``NA`` cells is a segregant with no replicate value, which
``check_release`` re-proves on every build. The same check ties the trait order to
Supplementary Table 1 through its two per-trait segregant counts (at least one and at
least two replicate measurements), which match the replicate file on all 46 rows.

GENOTYPE. ``SegregantGenotype`` (the Bloom 2019 class): the released calls are ``B`` (BY,
parent 1) and ``R`` (RM, parent 2), hard calls from the authors' hidden Markov model with
missing calls Viterbi-imputed, so every block carries ``posterior=1.0``. Marker names are
``<genome-wide position>_<chromosome>_<position>_<ref>_<alt>`` and arrive in chromosome
and position order (asserted, not sorted). Chromosome names are stored as released
(``chr01`` ... ``chr16``). BY is pinned to the SGD S288C reference sequence and RM to
the RM11-1a assembly of the 1011-collection tarball (Peter id ``AAA``, the same pin Bloom
2019 uses for its RM parent); both parents are "derived from" those strains per the
paper, and the engineered background is the paper's sentence verbatim.

PHENOTYPE. ``YPD`` and ``YNB`` are the two control media and carry the absolute colony
size (radius in image pixels after the within-plate spatial correction,
``MeasurementType.colony_size``; the authors' ``plateGrowthFx.R`` copies the
unregressed column for control plates). The other 44 traits are the residual of colony
size regressed on growth on control media
(``MeasurementType.control_regression_residual``). The reference is 0 for every trait,
as in Bloom 2019: exact by construction for a residual, and the scale's physical zero
with a ``ProvenanceGap`` for the two absolute traits (parental sizes are not released).

ENVIRONMENT. Doses come from Supplementary Table 1 (``si/si3.xls``), joined by row
position. Compounds ride as ``SmallMoleculePerturbation`` on YPD, temperature on
``Environment.temperature``, pH as an ``EnvironmentPhysicalPerturbation`` on YNB.

FLAGGED FOR REVIEW (each is also in the dataset note):

* The data files and Supplementary Table 2 name trait 22 ``Magnesium_Sulfate``;
  Supplementary Tables 1 and 3 name the same row ``Manganese_Sulfate`` (10 mM). The
  compound is typed as manganese sulfate, the name in the only table that states a
  dose; the released column name is kept verbatim in ``units``.
* The ``SDS`` dose cell holds 0.1 under a percent number format, so it reads 10%. It is
  stored as displayed (10 percent).
* The nine carbon-source traits (``Ethanol`` ... ``Xylose``, each 2%) are typed as YP
  plus that carbon source. The paper says only "media (YPD or YNB)"; the YP base is a
  documented representative, supported by ``plateGrowth.R`` normalizing every non-YNB
  plate against the YPD control plates. The carbon source of the YNB plates is not
  stated and is left out of the composition.
* Which control medium a residual was regressed on is not a released column: ``YNB``
  for the two ``YNB:`` traits and ``YPD`` for the rest, from the same code line.
"""

from __future__ import annotations

import logging
import os
import os.path as osp
import pickle
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from pydantic import BaseModel
from tqdm import tqdm

from torchcell.data import (
    ExperimentDataset,
    Organism,
    link_verified,
    post_process,
    verify_raw_files,
)
from torchcell.datamodels.compound_identity import resolved_compound
from torchcell.datamodels.media import YNB, YPD
from torchcell.datamodels.schema import (
    ArtifactRef,
    AssayType,
    Concentration,
    ConcentrationUnit,
    Environment,
    EnvironmentPhysicalPerturbation,
    EnvironmentResponsePhenotype,
    Experiment,
    ExperimentReference,
    MeasurementType,
    Media,
    MediaComponent,
    MediaComponentRole,
    PhysicalFactor,
    Publication,
    ReferenceGenome,
    SampleUnit,
    SegregantGenotype,
    SegregantGrowthExperiment,
    SegregantGrowthExperimentReference,
    SegregantParent,
    SmallMoleculePerturbation,
    Temperature,
)
from torchcell.datasets.dataset_registry import register_dataset
from torchcell.datasets.scerevisiae.bloom2019 import (
    CHROM_TO_GENOME_INDEX,
    Marker,
    ParentAssemblyRefs,
    encode_blocks,
    expand_blocks,
)
from torchcell.sequence import GeneSet
from torchcell.sequence.genome.registry import (
    SGD_S288C_R64,
    SGD_S288C_R64_GENBANK_ACCESSION,
)
from torchcell.sequence.genome.scerevisiae import SCerevisiaeGenome
from torchcell.verification.report import Provenance
from torchcell.verification.sourced import (
    ProvenanceGap,
    ProvenanceGapReason,
    SourcedValue,
)

log = logging.getLogger(__name__)

# --------------------------------------------------------------------------- #
# Provenance anchors
# --------------------------------------------------------------------------- #
CITATION_KEY = "bloomFindingSourcesMissing2013"
PAPER_DOI = "10.1038/nature11867"
RAW_DIR_REL = f"torchcell-raw/{CITATION_KEY}"
DATA_PAGE_URL = "http://genomics-pubs.princeton.edu/YeastCross_BYxRM/data.shtml"

GENO_NAME = "BYxRM_GenoData.txt"
REPLICATES_NAME = "pheno_raw.Rdata"
MEANS_NAME = "BYxRM_PhenoData.txt"
TABLE_S1_NAME = "si3.xls"
GENO_SHA256 = "b1bd3528c9e4c9d9d5a0371ca2b96d0a68cb0e944233661b6acdc510d54f878c"
REPLICATES_SHA256 = "8dd1f28f6467a0a3e9fa9817ad81f1d8a53efa225928cc28f7eb0b83b6b7a63a"
MEANS_SHA256 = "f2147bdabf1c2009e0e5c21584fd74184a267ad306fb6522a51bc81b24497f3b"
TABLE_S1_SHA256 = "3ceb7fd362a94fb2d8a0700447398345cafceb1bd359dd899fbf2970358c9dac"
#: The raw files ``process()`` reads, file name -> sha256.
RAW_FILES: dict[str, str] = {
    GENO_NAME: GENO_SHA256,
    REPLICATES_NAME: REPLICATES_SHA256,
    MEANS_NAME: MEANS_SHA256,
    TABLE_S1_NAME: TABLE_S1_SHA256,
}
#: File name -> path inside the raw mirror.
RAW_RELPATHS: dict[str, str] = {
    GENO_NAME: f"data/{GENO_NAME}",
    REPLICATES_NAME: f"data/{REPLICATES_NAME}",
    MEANS_NAME: f"data/{MEANS_NAME}",
    TABLE_S1_NAME: f"si/{TABLE_S1_NAME}",
}
# Quoted, not parsed: the paper OCR (literature mirror), the data page and the authors'
# R code (raw mirror, ``data/data.shtml`` and ``code/R_code.zip``).
PAPER_MD_SHA256 = "31dd415aeb44f0d4ea98057c8859352d11aea34c81952e99ea430b6d60f8fe19"
DATA_PAGE_REL = "data/data.shtml"
DATA_PAGE_SHA256 = "2dbb1dfdd17635e9d67b46dc4a654c7a17edc08dd672abc350c0926fba81e257"
CODE_ZIP_REL = "code/R_code.zip"
CODE_ZIP_SHA256 = "df223bb186418594a1ce41ffe8a69d97b8b3d2a422f95e752cb74eff0d601430"


class ReleaseShape(BaseModel):
    """The counts of the pinned release, re-counted on every build."""

    segregants: int
    markers: int
    traits: int
    replicate_slots: int
    records: int
    mean_values: int


RELEASE = ReleaseShape(
    segregants=1008,
    markers=11623,
    traits=46,
    replicate_slots=96745,
    records=87456,
    mean_values=43946,
)


def _sv(
    value: object, quote: str, uri: str, sha: str, note: str | None = None
) -> SourcedValue:
    return SourcedValue(
        value=value,
        provenance=Provenance(source_uri=uri, citation_key=CITATION_KEY, sha256=sha),
        quote=quote,
        note=note,
    )


def _paper(value: object, quote: str, note: str | None = None) -> SourcedValue:
    return _sv(value, quote, "paper.md", PAPER_MD_SHA256, note)


def _table_s1(value: object, quote: str, note: str | None = None) -> SourcedValue:
    """Supplementary Table 1 is a binary xls: the quote is the row's first three cells
    as displayed, and ``check_release`` re-reads the sheet against it.
    """
    return _sv(value, quote, f"si/{TABLE_S1_NAME}", TABLE_S1_SHA256, note)


CROSS_QUOTE = (
    "We crossed a prototrophic BY parent (a laboratory strain derived from a cross of "
    "BY4716 and BY4700) that is MATa with a prototrophic RM parent (a vineyard strain "
    "derived from RM11-1a) that is MATa hoD::hphMX4 flo8D::natMX4 AMN1-BY."
)
MEDIA_QUOTE = (
    "Each target agar plate was made with 50 ml of media (YPD or YNB) and with drug "
    "or condition of choice (Supplementary Table 1)."
)
INCUBATION_QUOTE = (
    "After pinning, the plates were incubated at $30^{\\circ}\\mathrm{C},$ or the "
    "specified condition temperature (Supplementary Table 1), for approximately 48 h."
)
YPD_GROUP_CODE_QUOTE = "R.e.YPD = Results.exp[!grepl('YNB|ynb', R.e.a$condition)]"

#: Every schema value that is not a released column, with its verbatim quote.
SOURCED: dict[str, SourcedValue] = {
    "cross": _paper(
        "BY x RM",
        CROSS_QUOTE,
        note="the OCR drops the alpha of the RM parent's MATalpha and the deltas of "
        "ho-delta and flo8-delta ('MATa hoD::hphMX4 flo8D::natMX4')",
    ),
    "reference_genome": _paper(
        "S288C",
        "Reads were aligned to the S288C reference genome using the Burrows–Wheeler "
        "Aligner33 with the '-q 30' parameter.",
    ),
    "call_method": _paper(
        "hidden Markov model hard call",
        "Genotypes were called the BY variant if the log<sub>10</sub> ratio of the BY "
        "posterior likelihood and the RM posterior likelihood was greater than 2, the "
        "RM variant if this ratio was less than -2, and missing data if between 22 "
        "and 2.",
    ),
    "imputation": _paper(
        "Viterbi",
        "Markers with missing data were imputed using the Viterbi algorithm as "
        "implemented in the R/qtl package<sup>35</sup>.",
    ),
    "markers": _paper(
        11623,
        "Adjacent markers with the same genotypes in all segregants were collapsed to "
        "one unique marker, resulting in a final set of 11,623 unique genotypic "
        "markers.",
    ),
    "media": _paper("YPD or YNB", MEDIA_QUOTE),
    "temperature_c": _paper(30.0, INCUBATION_QUOTE),
    "duration_hours": _paper(48.0, INCUBATION_QUOTE),
    "sample_unit": _paper(
        SampleUnit.biological_replicate.value,
        "Replicates here consisted of strains that were grown in independent 384-well "
        "plates and in different plate configurations.",
    ),
    "normalization": _paper(
        MeasurementType.control_regression_residual.value,
        "End-point growth measurements were normalized for growth on control media by "
        "fitting a regression for effect of growth on control media and using the "
        "residuals for downstream analysis.",
    ),
    "replicates_file": _sv(
        "one value per replicate",
        "Colony sizes have been normalized for growth on control media. This file "
        "contains replicate the measurements for each segregant and phenotype",
        DATA_PAGE_REL,
        DATA_PAGE_SHA256,
    ),
    "means_file": _sv(
        "mean of replicates",
        "Phenotype per segregant is the average of replicate measurements.",
        DATA_PAGE_REL,
        DATA_PAGE_SHA256,
    ),
    "control_medium": _sv(
        "YPD for every non-YNB plate",
        YPD_GROUP_CODE_QUOTE,
        CODE_ZIP_REL,
        CODE_ZIP_SHA256,
        note="plate_growth/plateGrowth.R line 240; the released script shows the YPD "
        "branch only, so YNB as the control of the two YNB: traits is a documented "
        "representative",
    ),
    "control_unregressed": _sv(
        MeasurementType.colony_size.value,
        "r=cbind(x,x[,'g.effr.norm'])",
        CODE_ZIP_REL,
        CODE_ZIP_SHA256,
        note="plate_growth/plateGrowthFx.R makedtf_include_control_data: a control "
        "plate's normalized colony size is copied unregressed into the released column",
    ),
}

N_SAMPLES = 1
INCUBATION_HOURS = 48.0
DEFAULT_TEMPERATURE_C = 30.0
CROSS_NAME = "BYxRM"
#: Released call letter -> ``HaplotypeBlock.parent``.
CALL_CODES = {"B": 1, "R": 2}
#: Peter 2018 strain id of RM11-1a in the 1011-collection assemblies.
RM_PETER_ID = "AAA"
CALL_METHOD = (
    "hidden Markov model hard call per segregant and chromosome (log10 posterior "
    "ratio above 2 = BY, below -2 = RM), missing calls imputed with the R/qtl Viterbi "
    "algorithm, adjacent identical markers collapsed; released as BYxRM_GenoData.txt "
    "(B = BY = parent 1, R = RM = parent 2)"
)

_PCT_WV = ConcentrationUnit.percent_w_v
_MM = ConcentrationUnit.millimolar
_UM = ConcentrationUnit.micromolar
_M = ConcentrationUnit.molar
_UGML = ConcentrationUnit.ug_per_ml
_GL = ConcentrationUnit.g_per_l
_PERCENT = ConcentrationUnit.percent

# --------------------------------------------------------------------------- #
# Media
# --------------------------------------------------------------------------- #
_YP_COMPONENTS = [c for c in YPD.components if c.compound.name != "D-glucose"]

YPD_PLATE = Media(
    name="YPD agar plate (Bloom 2013)",
    state="solid",
    is_synthetic=False,
    base_medium="YPD",
    components=list(YPD.components),
    provenance=[_paper("YPD", MEDIA_QUOTE, note="the agar amount is not stated")],
)
YNB_PLATE = Media(
    name="YNB agar plate (Bloom 2013)",
    state="solid",
    is_synthetic=True,
    base_medium="YNB",
    components=list(YNB.components),
    provenance=[
        _paper(
            "YNB",
            MEDIA_QUOTE,
            note="the carbon source, nitrogen source and agar amount of the YNB "
            "plates are not stated, so none is entered",
        )
    ],
)


def carbon_source_plate(sugar: str, quote: str) -> Media:
    """YP + 2% of one carbon source: the dose is Supplementary Table 1's, the YP base a
    documented representative (see the module docstring).
    """
    return Media(
        name=f"YP + 2% {sugar} agar plate (Bloom 2013; base not stated)",
        state="solid",
        is_synthetic=False,
        base_medium="YP",
        components=[
            *_YP_COMPONENTS,
            MediaComponent(
                compound=resolved_compound(sugar),
                role=MediaComponentRole.carbon_source,
                concentration=Concentration(value=2.0, unit=_PCT_WV),
                provenance=[_table_s1("2%", quote)],
                note="the table writes a bare percent; recorded as w/v, the basis of "
                "every other percentage in the media library",
            ),
        ],
        provenance=[
            _paper(
                "base medium not stated",
                MEDIA_QUOTE,
                note="YP (YPD without glucose) is a documented representative, not a "
                "sourced value: the paper names only YPD and YNB as plate media",
            ),
            SOURCED["control_medium"],
        ],
    )


# --------------------------------------------------------------------------- #
# The 46 traits
# --------------------------------------------------------------------------- #
class TraitSpec(BaseModel):
    """One released trait: its column, its Supplementary Table 1 row, its environment."""

    column: str
    table_s1_trait: str
    dose: str
    batch: int
    media: Media
    temperature_c: float
    perturbations: list[SmallMoleculePerturbation | EnvironmentPhysicalPerturbation]
    measurement_type: MeasurementType
    control_column: str

    @property
    def table_s1_quote(self) -> str:
        """The row's first three cells as Supplementary Table 1 displays them."""
        return f"{self.table_s1_trait} | {self.dose} | {self.batch}"


def _smp(name: str, value: float, unit: ConcentrationUnit) -> SmallMoleculePerturbation:
    return SmallMoleculePerturbation(
        compound=resolved_compound(name),
        concentration=Concentration(value=value, unit=unit),
    )


def _ph(value: float) -> EnvironmentPhysicalPerturbation:
    return EnvironmentPhysicalPerturbation(
        factor=PhysicalFactor.ph,
        magnitude=Concentration(value=value, unit=ConcentrationUnit.ph),
    )


#: column, Table S1 trait, Table S1 dose as displayed, batch, compound, value, unit.
#: ng/ml and mg/ml doses are entered in ug/mL (exact conversions).
_COMPOUND_ROWS: list[tuple[str, str, str, int, str, float, ConcentrationUnit]] = [
    ("Cadmium_Chloride", "Cadmium_Chloride", "125 ng/ml", 1, "cadmium chloride", 0.125, _UGML),
    ("Caffeine", "Caffeine", "500 ug/ml", 3, "caffeine", 500.0, _UGML),
    ("Calcium_Chloride", "Calcium_Chloride", "100 mM", 1, "calcium chloride", 100.0, _MM),
    ("Cisplatin", "Cisplatin", "2 mM", 8, "cisplatin", 2.0, _MM),
    ("Cobalt_Chloride", "Cobalt_Chloride", "1.875 mM", 2, "cobalt chloride", 1.875, _MM),
    ("Congo_red", "Congo_red", "75 ug/ml", 3, "Congo red", 75.0, _UGML),
    ("Copper", "Copper", "6 mM", 6, "copper", 6.0, _MM),
    ("Cycloheximide", "Cycloheximide", "50 ng/ml", 2, "cycloheximide", 0.05, _UGML),
    ("Diamide", "Diamide", "1.5 mM", 2, "diamide", 1.5, _MM),
    ("E6_Berbamine", "E6_Berbamine", "100 uM", 3, "E6 berbamine", 100.0, _UM),
    ("Formamide", "Formamide", "2%", 2, "formamide", 2.0, _PERCENT),
    ("Hydrogen_Peroxide", "Hydrogen_Peroxide", "375 uM", 1, "hydrogen peroxide", 375.0, _UM),
    ("Hydroquinone", "Hydroquinone", "6 g/L", 5, "hydroquinone", 6.0, _GL),
    ("Hydroxyurea", "Hydroxyurea", "200 mM", 8, "hydroxyurea", 200.0, _MM),
    ("Indoleacetic_Acid", "Indoleacetic_Acid", "100 uM", 3, "indoleacetic acid", 100.0, _UM),
    ("Lithium_Chloride", "Lithium_Chloride", "100 mM", 1, "lithium chloride", 100.0, _MM),
    ("Magnesium_Chloride", "Magnesium_Chloride", "100 mM", 3, "magnesium chloride", 100.0, _MM),
    ("Magnesium_Sulfate", "Manganese_Sulfate", "10 mM", 3, "manganese sulfate", 10.0, _MM),
    ("Menadione", "Menadione", "100 uM", 3, "menadione", 100.0, _UM),
    ("Neomycin", "Neomycin", "5 mg/ml", 3, "neomycin", 5000.0, _UGML),
    ("Paraquat", "Paraquat", "3 mM", 3, "paraquat", 3.0, _MM),
    ("SDS", "SDS", "10%", 1, "sodium dodecyl sulfate", 10.0, _PERCENT),
    ("Sorbitol", "Sorbitol", "1 M", 4, "sorbitol", 1.0, _M),
    ("Tunicamycin", "Tunicamycin", "0.75 uM", 2, "tunicamycin", 0.75, _UM),
    ("x4-Hydroxybenzaldehyde", "4-Hydroxybenzaldehyde", "0.75 g/L", 5, "4-hydroxybenzaldehyde", 0.75, _GL),
    ("x4NQO", "4NQO", "0.125 ug/ml", 2, "4-nitroquinoline 1-oxide", 0.125, _UGML),
    ("x5-Fluorocytosine", "5-Fluorocytosine", "1 mM", 7, "5-fluorocytosine", 1.0, _MM),
    ("x5-Fluorouracil", "5-Fluorouracil", "0.5 mM", 7, "5-fluorouracil", 0.5, _MM),
    ("x6-Azauracil", "6-Azauracil", "50 ug/ml", 2, "6-azauracil", 50.0, _UGML),
    ("Zeocin", "Zeocin", "25 ug/ml", 3, "zeocin", 25.0, _UGML),
]  # fmt: skip
#: column (= Table S1 trait), batch, carbon source; every dose cell displays 2%.
_CARBON_ROWS: list[tuple[str, int, str]] = [
    ("Ethanol", 1, "ethanol"),
    ("Galactose", 4, "galactose"),
    ("Lactate", 4, "lactate"),
    ("Lactose", 4, "lactose"),
    ("Maltose", 4, "maltose"),
    ("Mannose", 4, "mannose"),
    ("Raffinose", 5, "raffinose"),
    ("Trehalose", 4, "trehalose"),
    ("Xylose", 4, "xylose"),
]
#: column (= Table S1 trait), batch, control column, temperature, pH; no dose cell.
_PLAIN_ROWS: list[tuple[str, int, str, float, float | None]] = [
    ("YNB", 4, "YNB", DEFAULT_TEMPERATURE_C, None),
    ("YNB:ph3", 4, "YNB", DEFAULT_TEMPERATURE_C, 3.0),
    ("YNB:ph8", 4, "YNB", DEFAULT_TEMPERATURE_C, 8.0),
    ("YPD", 3, "YPD", DEFAULT_TEMPERATURE_C, None),
    ("YPD:15C", 4, "YPD", 15.0, None),
    ("YPD:37C", 4, "YPD", 37.0, None),
    ("YPD:4C", 6, "YPD", 4.0, None),
]
#: The two control media, whose released value is the unregressed colony size.
CONTROL_COLUMNS = ("YPD", "YNB")


def build_traits() -> dict[str, TraitSpec]:
    """The 46 traits keyed by released column, in the release's (alphabetical) order."""
    residual = MeasurementType.control_regression_residual
    specs: list[TraitSpec] = []
    for column, trait, dose, batch, compound, value, unit in _COMPOUND_ROWS:
        specs.append(
            TraitSpec(
                column=column,
                table_s1_trait=trait,
                dose=dose,
                batch=batch,
                media=YPD_PLATE,
                temperature_c=DEFAULT_TEMPERATURE_C,
                perturbations=[_smp(compound, value, unit)],
                measurement_type=residual,
                control_column="YPD",
            )
        )
    for column, batch, sugar in _CARBON_ROWS:
        specs.append(
            TraitSpec(
                column=column,
                table_s1_trait=column,
                dose="2%",
                batch=batch,
                media=carbon_source_plate(sugar, f"{column} | 2% | {batch}"),
                temperature_c=DEFAULT_TEMPERATURE_C,
                perturbations=[],
                measurement_type=residual,
                control_column="YPD",
            )
        )
    for column, batch, control, temperature_c, ph in _PLAIN_ROWS:
        specs.append(
            TraitSpec(
                column=column,
                table_s1_trait=column,
                dose="",
                batch=batch,
                media=YNB_PLATE if control == "YNB" else YPD_PLATE,
                temperature_c=temperature_c,
                perturbations=[] if ph is None else [_ph(ph)],
                measurement_type=(
                    MeasurementType.colony_size
                    if column in CONTROL_COLUMNS
                    else residual
                ),
                control_column=control,
            )
        )
    # The release orders its columns alphabetically ignoring case, with R's "x" prefix
    # on the four names that start with a digit sorting as a letter.
    specs.sort(key=lambda s: s.column.lower())
    traits = {s.column: s for s in specs}
    if len(traits) != RELEASE.traits:
        raise ValueError(f"expected {RELEASE.traits} traits, built {len(traits)}")
    return traits


# --------------------------------------------------------------------------- #
# Release readers
# --------------------------------------------------------------------------- #
def parse_marker(name: str, column: int) -> Marker:
    """``<genome-wide position>_<chromosome>_<position>_<ref>_<alt>`` as a ``Marker``
    (``index`` holds the genome-wide position, ``column`` the row in the file).
    """
    parts = name.split("_")
    if len(parts) != 5:
        raise ValueError(f"marker name {name!r} does not have five '_' fields")
    cumulative, chrom, pos, ref, alt = parts
    return Marker(
        chromosome=chrom,
        position=int(pos),
        ref=ref,
        alt=alt,
        index=int(cumulative),
        column=column,
    )


def read_genotypes(
    path: str | Path,
) -> tuple[list[Marker], list[str], np.ndarray[Any, Any]]:
    """Markers (file order), segregant ids (file order) and the int8 call matrix
    (segregant x marker; 1 = BY, 2 = RM).
    """
    frame = pd.read_csv(path, sep="\t", index_col=0, dtype=str)
    markers = [parse_marker(str(name), i) for i, name in enumerate(frame.index)]
    for prev, cur in zip(markers, markers[1:]):
        if cur.chromosome < prev.chromosome or (
            cur.chromosome == prev.chromosome and cur.position <= prev.position
        ):
            raise ValueError(
                f"markers out of order: {prev.chromosome}:{prev.position} then "
                f"{cur.chromosome}:{cur.position}"
            )
    letters = frame.to_numpy()
    unknown = set(np.unique(letters)) - set(CALL_CODES)
    if unknown:
        raise ValueError(
            f"genotype calls outside {sorted(CALL_CODES)}: {sorted(unknown)}"
        )
    calls = np.where(letters == "B", 1, 2).astype(np.int8).T
    return markers, [str(c) for c in frame.columns], calls


def read_replicates(path: str | Path) -> dict[str, dict[str, list[float]]]:
    """``pheno_raw.Rdata``: trait -> segregant -> the released replicate vector."""
    import rdata

    released = rdata.read_rda(str(path))["pheno_raw"]
    return {
        str(trait): {
            str(segregant): [float(v) for v in np.atleast_1d(values)]
            for segregant, values in by_segregant.items()
        }
        for trait, by_segregant in released.items()
    }


def read_means(path: str | Path) -> pd.DataFrame:
    """``BYxRM_PhenoData.txt``: segregant x trait means, ``NA`` as NaN."""
    return pd.read_csv(path, sep="\t", index_col=0, float_precision="round_trip")


def read_table_s1(path: str | Path) -> list[tuple[str, str, int, int, int]]:
    """Supplementary Table 1 rows: trait, dose as displayed, batch and the two
    per-trait segregant counts (at least one, at least two replicate measurements).

    A numeric dose cell carries a percent number format in the workbook (0.02 reads
    2%), so a float is rendered as a percentage; a blank cell is the empty string.
    """
    frame = pd.read_excel(path, sheet_name=0, engine="xlrd")
    rows: list[tuple[str, str, int, int, int]] = []
    for trait, dose, batch, n_one, n_two in frame.iloc[:, :5].itertuples(index=False):
        if isinstance(dose, str):
            shown = dose
        elif pd.isna(dose):
            shown = ""
        else:
            shown = f"{float(dose) * 100:g}%"
        rows.append((str(trait), shown, int(batch), int(n_one), int(n_two)))
    return rows


def check_release(
    traits: dict[str, TraitSpec],
    segregants: list[str],
    replicates: dict[str, dict[str, list[float]]],
    means: pd.DataFrame,
    table_s1: list[tuple[str, str, int, int, int]],
) -> int:
    """Prove the join and the counts; return the number of replicate values.

    The three trait lists agree in order; every replicate segregant is genotyped; each
    Supplementary Table 1 row matches the condition table and its two segregant counts
    match the replicate file; every mean is the mean of that segregant's replicates and
    is missing exactly when no replicate value exists.
    """
    columns = list(traits)
    if list(replicates) != columns or [str(c) for c in means.columns] != columns:
        raise ValueError("trait order differs between the release and the trait table")
    if [str(i) for i in means.index] != segregants:
        raise ValueError("segregant order differs between the mean and genotype files")
    if len(table_s1) != len(columns):
        raise ValueError(f"Supplementary Table 1 has {len(table_s1)} rows")
    genotyped = set(segregants)
    slots = values = mean_values = 0
    for spec, (trait, dose, batch, n_one, n_two) in zip(traits.values(), table_s1):
        if spec.table_s1_quote != f"{trait} | {dose} | {batch}":
            raise ValueError(
                f"{spec.column}: Supplementary Table 1 row reads "
                f"{trait} | {dose} | {batch}, expected {spec.table_s1_quote}"
            )
        by_segregant = replicates[spec.column]
        ungenotyped = set(by_segregant) - genotyped
        if ungenotyped:
            raise ValueError(f"{spec.column}: no genotype for {sorted(ungenotyped)}")
        counts = {
            seg: sum(1 for v in vals if not np.isnan(v))
            for seg, vals in by_segregant.items()
        }
        slots += sum(len(vals) for vals in by_segregant.values())
        values += sum(counts.values())
        at_least = (
            sum(1 for c in counts.values() if c >= 1),
            sum(1 for c in counts.values() if c >= 2),
        )
        if at_least != (n_one, n_two):
            raise ValueError(
                f"{spec.column}: {at_least} segregants with >=1 and >=2 replicates, "
                f"Supplementary Table 1 says {(n_one, n_two)}"
            )
        column: pd.Series[float] = means[spec.column].astype("float64")
        for seg in segregants:
            mean = float(column[seg])
            if counts.get(seg, 0) == 0:
                if not np.isnan(mean):
                    raise ValueError(f"{spec.column}/{seg}: a mean with no replicate")
                continue
            mean_values += 1
            if not np.isclose(mean, np.nanmean(by_segregant[seg]), rtol=0, atol=1e-9):
                raise ValueError(f"{spec.column}/{seg}: mean is not the replicate mean")
    found = (slots, values, mean_values)
    expected = (RELEASE.replicate_slots, RELEASE.records, RELEASE.mean_values)
    if found != expected:
        raise ValueError(
            f"release holds (slots, values, means) = {found}, expected {expected}"
        )
    return values


# --------------------------------------------------------------------------- #
# Raw mirror
# --------------------------------------------------------------------------- #
def _data_root() -> str:
    from dotenv import load_dotenv

    load_dotenv()
    return os.environ["DATA_ROOT"]


def raw_mirror_dir(data_root: str | None = None) -> Path:
    """``$DATA_ROOT/torchcell-raw/bloomFindingSourcesMissing2013``."""
    return Path(data_root or _data_root()) / RAW_DIR_REL


def build_parents(
    assemblies: ParentAssemblyRefs,
) -> tuple[SegregantParent, SegregantParent]:
    """BY pinned to the S288C reference sequence, RM to the RM11-1a tarball member."""
    if RM_PETER_ID not in assemblies.index:
        raise RuntimeError(
            f"RM parent: Peter id {RM_PETER_ID} is not in the assembly member index"
        )
    tarball = assemblies.tarball
    by = SegregantParent(
        name="BY",
        peter_strain_id=None,
        assembly_ref=assemblies.s288c,
        engineered_background=CROSS_QUOTE,
    )
    rm = SegregantParent(
        name="RM",
        peter_strain_id=RM_PETER_ID,
        assembly_ref=ArtifactRef(
            tier=tarball.tier,
            key=tarball.key,
            path=tarball.path,
            member=assemblies.index[RM_PETER_ID],
            sha256=tarball.sha256,
            bytes=tarball.bytes,
            media_type=tarball.media_type,
        ),
        engineered_background=CROSS_QUOTE,
    )
    return by, rm


# --------------------------------------------------------------------------- #
# Verification
# --------------------------------------------------------------------------- #
VERIFICATION_NAME = "segregant_growth_bloom2013"


def verify_build(dataset_root: str, *, data_root: str | None = None) -> Any:
    """L0-L4 report for a built store (``segregant_growth_replicates``)."""
    import json

    from torchcell.datasets.scerevisiae.bloom2019 import read_assembly_index
    from torchcell.sequence.genome.registry import PETER2018_1011, resolve
    from torchcell.verification import runners
    from torchcell.verification.segregant_growth_replicates import (
        verify_segregant_growth_replicates_streaming,
    )

    root = data_root or _data_root()
    spec = runners.SEGREGANT_GROWTH_DATASETS[VERIFICATION_NAME]
    genome = SCerevisiaeGenome(
        genome_root=osp.join(root, "data/sgd/genome"),
        go_root=osp.join(root, "data/go"),
        overwrite=False,
    )
    with open(osp.join(dataset_root, "preprocess", "gene_set.json")) as handle:
        gene_set = set(json.load(handle))
    return verify_segregant_growth_replicates_streaming(
        runners.stream_records(dataset_root),
        dataset_name=VERIFICATION_NAME,
        provenance=spec["provenance"],
        expected_count=spec["expected_count"],
        raw_dir=osp.join(dataset_root, "raw"),
        library_root=osp.join(root, spec["library"]),
        raw_root=osp.join(root, "torchcell-raw"),
        assembly_index=read_assembly_index(
            resolve(PETER2018_1011, spec["assembly_index"], data_root=root)
        ),
        genome=genome,
        sgd_genes=runners._sgd_gene_set(root),
        gene_set=gene_set,
    )


# --------------------------------------------------------------------------- #
# Dataset
# --------------------------------------------------------------------------- #
@register_dataset
class SegregantGrowthBloom2013Dataset(ExperimentDataset):
    """Bloom 2013: one record per (segregant, trait, replicate), 87,456 records."""

    organism = Organism.scerevisiae

    def __init__(
        self,
        root: str = "data/torchcell/segregant_growth_bloom2013",
        io_workers: int = 0,
        genome: SCerevisiaeGenome | None = None,
        transform: Any | None = None,
        pre_transform: Any | None = None,
        **kwargs: Any,
    ) -> None:
        """A genome is REQUIRED (the gene set is the genes the marker map spans)."""
        self.genome = genome
        super().__init__(root, io_workers, transform, pre_transform, **kwargs)

    @property
    def experiment_class(self) -> type[Experiment]:
        """Experiment schema class produced by this dataset."""
        return SegregantGrowthExperiment

    @property
    def reference_class(self) -> type[ExperimentReference]:
        """Experiment-reference schema class produced by this dataset."""
        return SegregantGrowthExperimentReference

    @property
    def raw_file_names(self) -> list[str]:
        """The genotype matrix, the replicate file, the mean table, Table S1."""
        return list(RAW_FILES)

    def download(self) -> None:
        """Symlink the four mirror files into ``raw/`` after verifying each sha256."""
        mirror = raw_mirror_dir()
        os.makedirs(self.raw_dir, exist_ok=True)
        for name, sha in RAW_FILES.items():
            src = mirror / RAW_RELPATHS[name]
            if not src.exists():
                raise RuntimeError(f"required raw artifact missing from mirror: {src}")
            link_verified(src, osp.join(self.raw_dir, name), sha)
        log.info("Bloom 2013 raw files linked into %s (sha256 verified)", self.raw_dir)

    # ---- environment / phenotype builders -------------------------------------
    @staticmethod
    def _environment(spec: TraitSpec) -> Environment:
        return Environment(
            media=spec.media,
            temperature=Temperature(value=spec.temperature_c),
            perturbations=list(spec.perturbations),
            aerobicity="aerobic",
            duration_hours=INCUBATION_HOURS,
        )

    @staticmethod
    def _units(spec: TraitSpec) -> str:
        column = f"released trait column {spec.column!r}, one replicate measurement"
        if spec.measurement_type is MeasurementType.colony_size:
            return (
                "end-point colony radius in image pixels, sqrt(pixel count / pi), "
                "after the within-plate locally weighted spatial correction; a "
                f"control-medium plate, not regressed; {column}"
            )
        return (
            "residual of end-point colony size regressed on the same strain's growth "
            f"on control media ({spec.control_column}); {column}"
        )

    def _phenotype(
        self, spec: TraitSpec, value: float, replicate_id: str
    ) -> EnvironmentResponsePhenotype:
        return EnvironmentResponsePhenotype(
            measurement_type=spec.measurement_type,
            assay_type=AssayType.colony_size_array,
            environment_response=value,
            n_samples=N_SAMPLES,
            sample_unit=SampleUnit.biological_replicate,
            units=self._units(spec),
            screen_id=str(spec.batch),
            replicate_id=replicate_id,
            provenance_gaps=[
                ProvenanceGap(
                    field="environment_response_se",
                    reason=ProvenanceGapReason.not_applicable_single_measurement,
                    note="one released replicate measurement per record",
                )
            ],
        )

    def _reference(
        self, spec: TraitSpec, control: TraitSpec
    ) -> SegregantGrowthExperimentReference:
        gaps: list[ProvenanceGap] = []
        note = (
            "residual reference: a segregant growing exactly as predicted from its "
            "control-media growth has residual 0"
        )
        if spec.measurement_type is MeasurementType.colony_size:
            note = (
                "absolute colony size: the parents' sizes are not released; 0 is the "
                "scale's physical zero (no colony), flagged for review"
            )
            gaps.append(
                ProvenanceGap(
                    field="environment_response_se",
                    reason=ProvenanceGapReason.not_reported_by_primary,
                    note=note,
                )
            )
        return SegregantGrowthExperimentReference(
            dataset_name=self.name,
            genome_reference=ReferenceGenome(
                species="Saccharomyces cerevisiae",
                strain="S288C",
                ploidy="haploid",
                assembly_set=SGD_S288C_R64,
                assembly_accession=SGD_S288C_R64_GENBANK_ACCESSION,
            ),
            environment_reference=self._environment(control),
            phenotype_reference=EnvironmentResponsePhenotype(
                measurement_type=spec.measurement_type,
                assay_type=AssayType.colony_size_array,
                environment_response=0.0,
                units=note,
                provenance_gaps=gaps,
            ),
        )

    # ---- build ----------------------------------------------------------------
    @post_process
    def process(self) -> None:
        """Build one record per released replicate value, segregant by segregant."""
        verify_raw_files(self.raw_dir, RAW_FILES)
        os.makedirs(self.preprocess_dir, exist_ok=True)
        traits = build_traits()
        markers, segregants, calls = read_genotypes(osp.join(self.raw_dir, GENO_NAME))
        if (len(segregants), len(markers)) != (RELEASE.segregants, RELEASE.markers):
            raise ValueError(
                f"genotype matrix is {len(segregants)} segregants x {len(markers)} "
                f"markers, expected {RELEASE.segregants} x {RELEASE.markers}"
            )
        replicates = read_replicates(osp.join(self.raw_dir, REPLICATES_NAME))
        expected = check_release(
            traits,
            segregants,
            replicates,
            read_means(osp.join(self.raw_dir, MEANS_NAME)),
            read_table_s1(osp.join(self.raw_dir, TABLE_S1_NAME)),
        )
        by, rm = build_parents(ParentAssemblyRefs.from_tier())
        references = {
            col: self._reference(spec, traits[spec.control_column])
            for col, spec in traits.items()
        }
        environments = {col: self._environment(spec) for col, spec in traits.items()}
        publication = Publication(doi=PAPER_DOI, doi_url=f"https://doi.org/{PAPER_DOI}")

        env, interned_env = self._open_write_lmdb(osp.join(self.processed_dir, "lmdb"))
        idx = 0
        block_counts: dict[str, int] = {}
        with env.begin(write=True) as txn, interned_env.begin(write=True) as itxn:
            for seg_id, seg_calls in tqdm(
                zip(segregants, calls), total=len(segregants), desc="segregants"
            ):
                blocks = encode_blocks(seg_calls, markers)
                if not np.array_equal(expand_blocks(blocks, markers), seg_calls):
                    raise ValueError(f"{seg_id}: block round trip failed")
                genotype = SegregantGenotype(
                    cross=CROSS_NAME,
                    segregant_id=seg_id,
                    parent_1=by,
                    parent_2=rm,
                    blocks=blocks,
                    call_method=CALL_METHOD,
                    marker_matrix_sha256=GENO_SHA256,
                )
                block_counts[seg_id] = genotype.n_blocks
                for col, spec in traits.items():
                    for slot, value in enumerate(replicates[col].get(seg_id, []), 1):
                        if np.isnan(value):
                            continue
                        experiment = SegregantGrowthExperiment(
                            dataset_name=self.name,
                            genotype=genotype,
                            environment=environments[col],
                            phenotype=self._phenotype(spec, value, str(slot)),
                        )
                        txn.put(
                            f"{idx}".encode(),
                            self._intern_record(
                                experiment, references[col], publication, itxn
                            ),
                        )
                        idx += 1
        env.close()
        interned_env.close()
        if idx != expected:
            raise ValueError(f"wrote {idx} records, expected {expected}")
        pd.DataFrame(
            {"segregant_id": segregants, "n_blocks": list(block_counts.values())}
        ).to_csv(osp.join(self.preprocess_dir, "data.csv"), index=False)
        log.info("Wrote %d Bloom 2013 records", idx)

    def _intern_record(
        self,
        experiment: Experiment,
        reference: ExperimentReference,
        publication: Publication,
        itxn: Any,
    ) -> bytes:
        """Intern the genotype too: one mosaic per segregant, not one per record."""
        rec: dict[str, Any] = {
            "experiment": experiment.model_dump(),
            "reference": reference.model_dump(),
            "publication": publication.model_dump(),
        }
        genotype = experiment.genotype
        hint = getattr(genotype, "segregant_id", "genotype")
        self._maybe_intern(rec["experiment"], "genotype", genotype, hint, itxn)
        self._maybe_intern(
            rec["experiment"],
            "environment",
            experiment.environment,
            experiment.environment.media.name,
            itxn,
        )
        self._maybe_intern(rec, "reference", reference, reference.dataset_name, itxn)
        self._maybe_intern(
            rec, "publication", publication, publication.doi or "publication", itxn
        )
        return pickle.dumps(rec)

    # ---- gene set --------------------------------------------------------------
    @staticmethod
    def extract_systematic_gene_names(genotype: dict[str, Any]) -> list[str]:
        """Not applicable: a mosaic genotype has no gene-keyed perturbations."""
        raise NotImplementedError(
            "a SegregantGenotype carries no gene perturbations; compute_gene_set "
            "returns the S288C genes the marker map spans"
        )

    def compute_gene_set(self) -> GeneSet:
        """S288C genes overlapping the first-to-last marker span of their chromosome.

        The release writes ``chr01`` ... ``chr16``; the genome's ``chrI`` ... ``chrXVI``
        are matched to them by chromosome number here, downstream of the stored records.
        """
        if self.genome is None:
            raise RuntimeError(
                "SegregantGrowthBloom2013Dataset requires a genome to compute its gene set"
            )
        names = pd.read_csv(
            osp.join(self.raw_dir, GENO_NAME), sep="\t", usecols=[0], dtype=str
        ).iloc[:, 0]
        spans: dict[int, tuple[int, int]] = {}
        for marker in (parse_marker(str(name), i) for i, name in enumerate(names)):
            number = int(marker.chromosome.removeprefix("chr"))
            low, high = spans.get(number, (marker.position, marker.position))
            spans[number] = (min(low, marker.position), max(high, marker.position))
        gene_set = GeneSet()
        db = self.genome.db
        for gene_id in self.genome.gene_set:
            feature = db[gene_id]
            span = spans.get(CHROM_TO_GENOME_INDEX.get(str(feature.chrom), 0))
            if span and feature.start <= span[1] and feature.end >= span[0]:
                gene_set.add(gene_id)
        if not gene_set:
            raise ValueError("no S288C gene overlaps the marker map")
        return gene_set

    def preprocess_raw(
        self, df: pd.DataFrame, preprocess: dict[str, Any] | None = None
    ) -> pd.DataFrame:
        """Preprocessing happens inside process() for this dataset."""
        return df

    def create_experiment(self) -> None:
        """Records are assembled inside process()."""
        raise NotImplementedError(
            "SegregantGrowthBloom2013Dataset builds its records in process()"
        )
