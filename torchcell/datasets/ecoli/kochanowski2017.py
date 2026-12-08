# torchcell/datasets/ecoli/kochanowski2017
# [[torchcell.datasets.ecoli.kochanowski2017]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/datasets/ecoli/kochanowski2017
# Test file: tests/torchcell/datasets/ecoli/test_kochanowski2017.py
"""Kochanowski 2017: promoter activity, metabolite levels and growth of E. coli BW25113.

Kochanowski, Gerosa, Brunner, Christodoulou, Nikolaev and Sauer 2017 (Molecular Systems
Biology 13:903, doi:10.15252/msb.20167402; citation_key
``kochanowskiFewRegulatoryMetabolites2017``) read 64 active promoter-GFP reporter
plasmids in BW25113 at steady state in 26 conditions, quantified 47 central metabolites
by LC-MS/MS in 23 of them, and followed the same reporters through a glucose to
succinate diauxic shift. The release is the Expanded View workbooks (Tables EV1 to EV8).

FOUR STORES, one per physical measurement:

- :class:`PromoterActivityKochanowski2017Dataset`, ``PromoterActivityExperiment``, one
  record per (promoter, strain, condition or time point): Table EV3-1 (64 promoters x 26
  conditions), EV3-4 (64 x 6 stress conditions), EV3-5 (talA, pck, acs x 12 cyclic AMP
  doses x wild type and Crp deletion), EV3-6 (the same three promoters x 12 carbon
  sources in the Crp deletion) and EV5-1 (64 promoters x 54 time points of the shift).
- :class:`MetaboliteKochanowski2017Dataset`, ``MetaboliteExperiment``, one record per
  condition of Table EV6-1: the absolute intracellular concentrations in mM.
- :class:`MetaboliteRelativeKochanowski2017Dataset`, ``MetaboliteExperiment``, one
  record per condition of Table EV6-2, holding the 12 metabolites the release quantifies
  only relative to M9 glucose.
- :class:`GrowthRateKochanowski2017Dataset`, ``EnvironmentResponseExperiment``, one
  record per released growth rate (Tables EV2, EV3-4, EV3-5, EV3-6, EV5-1, EV6-1) and
  per released OD600 of the shift (EV5-1).

WHAT IS NOT STORED, AND WHY. Every item below is a function of stored values, and the
build re-derives each one and stops when it does not reproduce:

- EV3-2 (z-score) and EV3-3 (log, then z-score) of EV3-1 (:func:`check_normalizations`).
- the wild-type columns of EV3-6, which the sheet itself calls "as in EV table 3 - 1",
  and its wild-type growth rates, which are Table EV2's (:func:`check_wild_type_reprint`).
- EV6-2 for the 35 metabolites with an absolute concentration, where it is the EV6-1
  value over the M9 glucose column, and EV6-3, the log normalization of both
  (:func:`check_relative_levels`).
- EV4, EV5-2 and EV7 are model outputs (singular value decomposition, predictions,
  correlations) and EV8 is a literature network; none is a measurement.
- Table EV1 lists 96 reporter plasmids; the 32 the paper discarded as inactive in every
  condition have no released value in any table.

CELLS MARKED ``-1`` in Table EV6 ("present in the medium" or "no clearly discernable
peak") are values the authors withheld; the metabolite is absent from that record's
dict and named in a typed gap. A ``0`` row in EV6-1 is the release's own mark for "no
absolute quantification", not a concentration.

IDENTIFIERS are stored as released: promoter labels, ``Crp::`` and the metabolite names
are the sheets' own strings, and no annotation is read. ``promoter_gene`` is the
promoter label except for the seven labels Table EV1 itself describes with a "full
promoter sequence", which are synthetic or modified promoters and name no single gene.

STEADY-STATE SDs. The ``standard deviation`` blocks of EV3-1 and EV3-4 are stored as
each record's ``sample_sd``. Every cell is ``PA * CV(log10 PA)`` with the four
polynomial parameters of Table EV3-7 (:func:`check_error_model` re-derives all 2048),
and the CV is the day-to-day standard deviation over mean of replicate observations
(Appendix Figure S3), so the value is the SD of one observation. EV3-1 states two
replicate experiments for conditions 1 to 9; for its other 17 conditions and the six of
EV3-4 the release states no count, and ``n = 1``, the conservative lower end, is stored,
so the derived SE is the SD itself and never overstates precision.

REPLICATE COUNTS. EV3-1 states two replicate experiments for conditions 1 to 9 and
nothing for the rest; EV5-1 and the Figure 2 legend state three biological replicates;
EV6 states four. Growth-rate standard deviations are "across all promoter strains": the
count is stated only for EV5-1 (64), and 64, the number of reporters the release
carries, is the conservative lower end used for EV2 and EV3-4 (the plates held 96). The
Crp sheets state no count; every one of their means is a multiple of one third to nine
decimals, so ``n = 3`` is back-solved (:func:`check_three_strain_means`) and matches the
three reporter strains on those sheets.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import os.path as osp
import statistics
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any, ClassVar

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
    AssayType,
    ComponentDefinition,
    Compound,
    Concentration,
    ConcentrationUnit,
    CultureGrowthPhase,
    DoseBasis,
    Environment,
    EnvironmentPerturbationType,
    EnvironmentPhysicalPerturbation,
    EnvironmentResponseExperiment,
    EnvironmentResponseExperimentReference,
    EnvironmentResponsePhenotype,
    Experiment,
    ExperimentReference,
    Genotype,
    HeterologousPathwayPerturbation,
    Localization,
    MeasurementType,
    Media,
    MediaComponent,
    MediaComponentRole,
    MetaboliteExperiment,
    MetaboliteExperimentReference,
    MetabolitePhenotype,
    PhysicalFactor,
    PromoterActivityExperiment,
    PromoterActivityExperimentReference,
    PromoterActivityPhenotype,
    Publication,
    ReleasedIdentifierPerturbation,
    ReleasedKind,
    ReporterReadout,
    SampleUnit,
    SmallMoleculePerturbation,
    Temperature,
    UncertaintyType,
)
from torchcell.datasets.bacteria_common import (
    STRAIN_GENE_NAMESPACES,
    assembly_reference,
)
from torchcell.datasets.dataset_registry import register_dataset
from torchcell.literature.manifest import Manifest
from torchcell.sequence.genome.ecoli.k12 import EcoliK12StrainName
from torchcell.verification.report import Provenance, VerificationReport
from torchcell.verification.sourced import (
    ProvenanceGap,
    ProvenanceGapReason,
    SourcedValue,
)

log = logging.getLogger(__name__)

CITATION_KEY = "kochanowskiFewRegulatoryMetabolites2017"
PAPER_DOI = "10.15252/msb.20167402"
RAW_DIR_REL = f"torchcell-raw/{CITATION_KEY}"
REFERENCE_STRAIN: EcoliK12StrainName = "BW25113"
GENE_NAMESPACE = STRAIN_GENE_NAMESPACES[REFERENCE_STRAIN]

PROMOTER_ROOT_REL = "data/torchcell/promoter_activity_kochanowski2017"
METABOLITE_ROOT_REL = "data/torchcell/metabolite_kochanowski2017"
METABOLITE_RELATIVE_ROOT_REL = "data/torchcell/metabolite_relative_kochanowski2017"
GROWTH_ROOT_REL = "data/torchcell/growth_rate_kochanowski2017"

# --------------------------------------------------------------------------- #
# Pinned artifacts (raw mirror, PMC Article Datasets bucket PMC5293157.1)
# --------------------------------------------------------------------------- #
EV1 = "si2.xlsx"
EV2 = "si3.xlsx"
EV3 = "si4.xlsx"
EV5 = "si6.xlsx"
EV6 = "si7.xlsx"
#: ``{raw file name: sha256}`` of every workbook a store reads.
DATA_SHA256: dict[str, str] = {
    EV1: "84fbe7f9a5db067e78a5fb000b35b222b719683fc491d58b11a9b7c1de729383",
    EV2: "07c091f360d75b7a5ee961c7ab7ad52086e375d251d0f5a6a49d18b72853f983",
    EV3: "23e984676fb94a986b4ff24e190725dca057b6b010e5adfc674f72761845f68c",
    EV5: "9bc7da3893e2383946960f6c414bbbaab34874f7a170065f087a042907fbc018",
    EV6: "b1332411641b7b24cd3531b7d620f3bb99ee0cd513f0fae2f56a4924b3c65149",
}
#: The OCR text of the article and of the Appendix in the literature mirror.
PAPER_MD = "paper.md"
PAPER_MD_SHA256 = "6fc9f1d84db0a93d93cc71bfd890d84078c381b9355e28b729d95f505ac2dbb4"
SI1_MD = "si/si1.md"
SI1_MD_SHA256 = "18557613a09846724df6ebd56b2c5ca81c946ecd8c1108d84a814f14eccd49a7"

SHEET_EV1 = "EV table 1 - promoters"
SHEET_EV2 = "EV table 2 - conditions"
SHEET_STEADY = "EV table 3 - 1"
SHEET_ZSCORE = "EV table 3 - 2"
SHEET_LOG_ZSCORE = "EV table 3 - 3"
SHEET_STRESS = "EV table 3 - 4"
SHEET_CAMP = "EV table 3 - 5"
SHEET_CRP_CARBON = "EV table 3 - 6"
SHEET_ERROR_MODEL = "EV table 3 - 7"
SHEET_DIAUXIC = "EV table 5 - 1"
SHEET_ABSOLUTE = "EV table 6 - 1"
SHEET_RELATIVE = "EV table 6 - 2"

#: Relative tolerance of every identity the build re-derives from the released bytes.
IDENTITY_RTOL = 1e-9

EXPECTED_PROMOTERS = 64
EXPECTED_CONDITIONS = 26
EXPECTED_PROMOTER_RECORDS = 5612  # 1664 + 384 + 72 + 36 + 3456
EXPECTED_METABOLITE_RECORDS = 23
EXPECTED_ABSOLUTE_VALUES = 795  # 35 metabolites x 23 conditions - 10 withheld
EXPECTED_RELATIVE_VALUES = 274  # 12 metabolites x 23 conditions - 2 withheld
EXPECTED_GROWTH_RECORDS = 199  # 26 + 6 + 24 + 12 + 23 + 54 + 54


def _source(name: str) -> Provenance:
    """The provenance of one pinned workbook, by its raw file name."""
    return Provenance(
        source_uri=f"si/{name}", citation_key=CITATION_KEY, sha256=DATA_SHA256[name]
    )


PAPER = Provenance(
    source_uri=PAPER_MD, citation_key=CITATION_KEY, sha256=PAPER_MD_SHA256
)
SI1 = Provenance(source_uri=SI1_MD, citation_key=CITATION_KEY, sha256=SI1_MD_SHA256)

# --------------------------------------------------------------------------- #
# Verbatim quotes. The tests assert each is a substring of its pinned artifact.
# --------------------------------------------------------------------------- #
_Q_HOST = (
    "subsequently transformed into the E. coli wild-type strain BW25113 (Baba et al, "
    "2006)"
)
_Q_CRP_PAPER = (
    "The Crp deletion strain was obtained from Baba et al (2006) and cured from its "
    "antibiotic resistance as described previously (Datsenko & Wanner, 2000)."
)
_Q_MEDIUM = (
    "All experiments were performed using M9 minimal medium (see Table EV2 for full "
    "list of conditions)."
)
_Q_TEMPERATURE = (
    "performed at $37^{\\circ}\\mathrm{C}$ with shaking using a plate reader"
)
_Q_ACTIVITY = (
    "promoter activity and growth rate were quantified as $d\\mathrm{GFP}/(dt \\times "
    "\\mathrm{OD})$ and dln(OD)/dt by two-point finite difference numerical "
    "approximation"
)
_Q_BACKGROUND = (
    "Promoter activity was corrected for fluorescence background by subtracting the "
    "corresponding signal of the promoter-less plasmid reporter strain p139 (Zaslaver "
    "et al, 2006)."
)
_Q_STEADY = (
    "Promoter activity and growth rate values for steady-state growth were calculated "
    "as the average value in the time range visually identified as exponential phase."
)
_Q_DIAUXIC_MEDIUM = (
    "Diauxic shift experiments were performed as above, using M9 medium with 0.5 g/l "
    "glucose and 2 g/l succinate that was inoculated from M9 glucose precultures."
)
_Q_DIAUXIC_REPLICATES = "Data show the mean of three biological replicates"
_Q_METABOLOMICS_PHASE = (
    "Metabolomics samples were taken during mid-exponential phase at ODs between 0.5 "
    "and 0.7 by fast filtration"
)
_Q_METABOLITE_OMITTED = (
    "Conditions in which a metabolite was secreted or used as a carbon source were "
    "omitted in the analysis."
)
_Q_REPORTERS = (
    "Fluorescent transcriptional reporter plasmids were directly obtained from "
    "Zaslaver et al (2006); Gerosa et al (2013) or constructed as described in the "
    "original study (Zaslaver et al, 2006)"
)
_Q_PLATE_READER = (
    "Online measurements of optical density at 600 nm $(\\mathrm{OD}_{600})$ and "
    "fluorescence (excitation wavelength: 500 nm, emission wavelength: 530 nm)"
)
_Q_CAMP_GLUCOSE = (
    "M9\t glucose\t 2g/L\t with\t varying\t concentrations\t of\t externally "
    "supplemented\tcyclic\tAMP"
)
_Q_SD_IS_STANDARD_DEVIATION = (
    "Error\tdenote standard\t deviation\t and\t were\t estimated\t based\t on\t "
    "day-to-day\t reproducibility\t measurements"
)
_Q_CV_OF_REPLICATES = (
    "Coefficient\tof variation\t (standard\t deviation\t divided\t by\t mean)\t in\t "
    "9\t conditions"
)
_Q_EV2_GROWTH = "Growth rates were calculated across all promoter strains."
_Q_EV2_MEDIUM = (
    "M9 minimal medium was prepared as described previously (Kochanowski et al, 2013, "
    "PNAS, Pubmed ID 23277571)."
)
_Q_EV2_AMINO_ACIDS = (
    "all 20 amino acids added as described in Zaslaver et al., Pubmed ID 16862137"
)
_Q_EV3_TWO_REPLICATES = (
    "For conditions 1-9, promoter activities are reported as average of two replicate "
    "experiments."
)
_Q_EV3_DETECTION = "Promoter activities below detection level were set to 10."
_Q_EV3_ERROR = (
    "Standard deviations were estimated based on day-to-day reproducibility (appendix "
    "figure S3) following the approach by Keren et al, 2013."
)
_Q_EV3_ERROR_FORMULA = "CV = p1*(log10(PA))^3 + p2*(log10(PA))^2 + p3*(log10(PA)) + p4"
_Q_EV3_STRESS_SD = "standard deviation across all strains"
_Q_EV3_CRP = (
    "a Crp deletion strain (Crp::, obtained from Keio collection and cured from its "
    "Kanamycin resistance)"
)
_Q_EV3_CRP_CARBON = (
    "12 different carbon sources (same as included in original promoter activity data "
    "set)"
)
_Q_EV3_WT_REPRINT = "Wild-type promoter activities as in EV table 3 - 1"
_Q_EV5_REPLICATES = (
    "Data shown are the mean of three replicate measurements with corresponding "
    "standard devation."
)
_Q_EV5_STRAINS = (
    "OD600: mean OD600 across all 64 strains, with corresponding standard deviation"
)
_Q_EV6_UNITS = (
    "Intracellular metabolite concentrations [mM], assuming a cell volume of 2.7 "
    "microL/mgCDW"
)
_Q_EV6_NO_ABSOLUTE = "metabolites without absolute quantification are labeled with 0"
_Q_EV6_WITHHELD = (
    "Metabolites that were present in the medium in a given condition, or did not show "
    "a clearly discernable peak, were omitted (marked with -1 in red)"
)
_Q_EV6_REPLICATES = (
    "Data shown are the mean of four biological replicates with corresponding standard "
    "deviation"
)
_Q_EV6_RELATIVE = (
    "Intracellular metabolite concentrations relative to M9 glucose condition"
)

PAPER_QUOTES: dict[str, str] = {
    "host": _Q_HOST,
    "crp": _Q_CRP_PAPER,
    "medium": _Q_MEDIUM,
    "temperature": _Q_TEMPERATURE,
    "activity": _Q_ACTIVITY,
    "background": _Q_BACKGROUND,
    "steady": _Q_STEADY,
    "diauxic_medium": _Q_DIAUXIC_MEDIUM,
    "diauxic_replicates": _Q_DIAUXIC_REPLICATES,
    "metabolomics_phase": _Q_METABOLOMICS_PHASE,
    "metabolite_omitted": _Q_METABOLITE_OMITTED,
    "reporters": _Q_REPORTERS,
    "plate_reader": _Q_PLATE_READER,
}
SI1_QUOTES: dict[str, str] = {
    "camp_glucose": _Q_CAMP_GLUCOSE,
    "sd_is_standard_deviation": _Q_SD_IS_STANDARD_DEVIATION,
    "cv_of_replicates": _Q_CV_OF_REPLICATES,
}
#: ``{raw file name: {quote name: quote}}`` for the quotes that are workbook cells.
WORKBOOK_QUOTES: dict[str, dict[str, str]] = {
    EV2: {
        "growth": _Q_EV2_GROWTH,
        "medium": _Q_EV2_MEDIUM,
        "amino_acids": _Q_EV2_AMINO_ACIDS,
    },
    EV3: {
        "two_replicates": _Q_EV3_TWO_REPLICATES,
        "detection": _Q_EV3_DETECTION,
        "error": _Q_EV3_ERROR,
        "error_formula": _Q_EV3_ERROR_FORMULA,
        "stress_sd": _Q_EV3_STRESS_SD,
        "crp": _Q_EV3_CRP,
        "crp_carbon": _Q_EV3_CRP_CARBON,
        "wt_reprint": _Q_EV3_WT_REPRINT,
    },
    EV5: {"replicates": _Q_EV5_REPLICATES, "strains": _Q_EV5_STRAINS},
    EV6: {
        "units": _Q_EV6_UNITS,
        "no_absolute": _Q_EV6_NO_ABSOLUTE,
        "withheld": _Q_EV6_WITHHELD,
        "replicates": _Q_EV6_REPLICATES,
        "relative": _Q_EV6_RELATIVE,
    },
}

SOURCED_VALUES: dict[str, SourcedValue] = {
    "host_strain": SourcedValue(value="BW25113", provenance=PAPER, quote=_Q_HOST),
    "crp_strain": SourcedValue(
        value="Crp::", provenance=_source(EV3), quote=_Q_EV3_CRP, note=_Q_CRP_PAPER
    ),
    "medium": SourcedValue(
        value="M9 minimal medium", provenance=PAPER, quote=_Q_MEDIUM
    ),
    "medium_recipe": SourcedValue(
        value="deferred to Kochanowski et al. 2013 (PMID 23277571)",
        provenance=_source(EV2),
        quote=_Q_EV2_MEDIUM,
    ),
    "amino_acid_dose": SourcedValue(
        value="fixed dose, amounts deferred to Zaslaver et al. 2006",
        provenance=_source(EV2),
        quote=_Q_EV2_AMINO_ACIDS,
        note="Table EV2 prints no amount for the twenty amino acids, so the "
        "perturbation carries DoseBasis.fixed and no number",
    ),
    "temperature_c": SourcedValue(value=37.0, provenance=PAPER, quote=_Q_TEMPERATURE),
    "reporter": SourcedValue(
        value="GFP",
        provenance=PAPER,
        quote=_Q_ACTIVITY,
        note="the reporter plasmids are the Zaslaver 2006 GFP fusions: " + _Q_REPORTERS,
    ),
    "readout": SourcedValue(
        value=ReporterReadout.plate_reader_fluorescence.value,
        provenance=PAPER,
        quote=_Q_PLATE_READER,
    ),
    "activity_definition": SourcedValue(
        value="dGFP/(dt x OD), background-subtracted, mean over exponential phase",
        provenance=PAPER,
        quote=_Q_ACTIVITY,
        note=_Q_BACKGROUND + " " + _Q_STEADY,
    ),
    "detection_floor": SourcedValue(
        value=10.0, provenance=_source(EV3), quote=_Q_EV3_DETECTION
    ),
    "steady_n_conditions_1_to_9": SourcedValue(
        value=2, provenance=_source(EV3), quote=_Q_EV3_TWO_REPLICATES
    ),
    "steady_error_model": SourcedValue(
        value="released SD = PA * CV(log10 PA), a cubic in Table EV3-7",
        provenance=_source(EV3),
        quote=_Q_EV3_ERROR_FORMULA,
        note=_Q_EV3_ERROR,
    ),
    "steady_sd_type": SourcedValue(
        value=UncertaintyType.sample_sd.value,
        provenance=SI1,
        quote=_Q_SD_IS_STANDARD_DEVIATION,
        note="the CV the error model fits is the SD over the mean of replicate "
        "observations, so each printed SD is that of one observation: "
        + _Q_CV_OF_REPLICATES,
    ),
    "steady_n_unstated": SourcedValue(
        value=1,
        provenance=_source(EV3),
        quote=_Q_EV3_TWO_REPLICATES,
        note="no count is stated for conditions 10-26 of Table EV3-1 or the six of "
        "Table EV3-4; 1 is the conservative lower end, under which the derived SE is "
        "the printed SD",
    ),
    "diauxic_medium": SourcedValue(
        value="0.5 g/L glucose and 2 g/L succinate",
        provenance=PAPER,
        quote=_Q_DIAUXIC_MEDIUM,
    ),
    "diauxic_n": SourcedValue(
        value=3,
        provenance=_source(EV5),
        quote=_Q_EV5_REPLICATES,
        note="biological, by the Figure 2 legend: " + _Q_DIAUXIC_REPLICATES,
    ),
    "diauxic_growth_n": SourcedValue(
        value=64, provenance=_source(EV5), quote=_Q_EV5_STRAINS
    ),
    "growth_n_across_promoter_strains": SourcedValue(
        value=64,
        provenance=_source(EV2),
        quote=_Q_EV2_GROWTH,
        note="the count is not printed; 64 is the number of reporter strains the "
        "release carries and the conservative lower end (the plates held 96). The "
        "stress sheet says the same: " + _Q_EV3_STRESS_SD,
    ),
    "camp_glucose_g_per_l": SourcedValue(
        value=2.0, provenance=SI1, quote=_Q_CAMP_GLUCOSE
    ),
    "crp_carbon_conditions": SourcedValue(
        value="the Table EV2 conditions of the same label",
        provenance=_source(EV3),
        quote=_Q_EV3_CRP_CARBON,
        note=_Q_EV3_WT_REPRINT,
    ),
    "metabolite_units": SourcedValue(
        value="mM", provenance=_source(EV6), quote=_Q_EV6_UNITS
    ),
    "metabolite_n": SourcedValue(
        value=4, provenance=_source(EV6), quote=_Q_EV6_REPLICATES
    ),
    "metabolite_withheld_mark": SourcedValue(
        value=-1, provenance=_source(EV6), quote=_Q_EV6_WITHHELD
    ),
    "metabolite_no_absolute_mark": SourcedValue(
        value=0, provenance=_source(EV6), quote=_Q_EV6_NO_ABSOLUTE
    ),
    "metabolite_relative_to": SourcedValue(
        value="M9 glucose", provenance=_source(EV6), quote=_Q_EV6_RELATIVE
    ),
    "metabolite_growth_phase": SourcedValue(
        value=CultureGrowthPhase.exponential.value,
        provenance=PAPER,
        quote=_Q_METABOLOMICS_PHASE,
    ),
}

TEMPERATURE_C = 37.0
REPORTER_GENE = "gfp"
READOUT = ReporterReadout.plate_reader_fluorescence
ACTIVITY_UNITS = (
    "OD-normalized GFP production rate dGFP/(dt x OD), plate-reader units, corrected by "
    "the promoter-less p139 strain; steady-state values are the mean over exponential "
    "phase and are set to 10 below the detection level"
)
PATHWAY_NAME = "promoter-GFP transcriptional reporter fusion on a plasmid"
REPLICON_STATEMENT = "Fluorescent transcriptional reporter plasmids"
CRP_LABEL = "Crp::"
WILD_TYPE_LABEL = "WT"
KEIO_COLLECTION = "Keio collection"
GROWTH_UNITS = "growth rate in h^-1, dln(OD600)/dt from plate-reader OD600"
METABOLOMICS_GROWTH_UNITS = "growth rate in h^-1, as printed in Table EV6"
OD_UNITS = "OD600, plate reader, blank-corrected"
ABSOLUTE_MEASUREMENT = "absolute_intracellular_concentration_mM_lc_msms"
RELATIVE_MEASUREMENT = "intracellular_concentration_relative_to_m9_glucose_lc_msms"
#: Table EV6 column of the M9 glucose culture the relative table divides by.
METABOLITE_REFERENCE_CONDITION = "M9 glucose 2g per L first experiment"
#: Table EV3-1 column every promoter reference and growth reference is read from.
REFERENCE_CONDITION = "glucose"
WITHHELD_MARK = -1.0
N_METABOLITE_REPLICATES = 4
N_REPORTER_STRAINS = 64
N_CRP_SHEET_STRAINS = 3
N_DIAUXIC_REPLICATES = 3
N_STEADY_REPLICATES = 2
#: Conservative lower end for a steady-state SD whose replicate count is not stated
#: (``SOURCED_VALUES["steady_n_unstated"]``).
N_UNSTATED_REPLICATES = 1
#: EV3-1 condition numbers the sheet states two replicate experiments for.
TWO_REPLICATE_CONDITIONS = 9

_GL = ConcentrationUnit.g_per_l
_MM = ConcentrationUnit.millimolar
_UM = ConcentrationUnit.micromolar

PUBLICATION = Publication(doi=PAPER_DOI, doi_url=f"https://doi.org/{PAPER_DOI}")

# --------------------------------------------------------------------------- #
# Medium
# --------------------------------------------------------------------------- #
M9_KOCHANOWSKI2017 = Media(
    name="M9 minimal medium, no carbon source, composition deferred to Kochanowski et "
    "al. 2013 (Kochanowski 2017)",
    state="liquid",
    is_synthetic=None,
    components=[
        MediaComponent(
            compound=Compound(
                name="M9 minimal medium (amounts deferred to Kochanowski et al. 2013)"
            ),
            role=MediaComponentRole.other,
            definition=ComponentDefinition.composition_deferred,
            provenance=[SOURCED_VALUES["medium_recipe"]],
            note="neither the article nor Table EV2 prints an amount for any salt, so "
            "none is copied in from another paper's M9; the carbon source, the "
            "supplements and the replaced nitrogen source are environment "
            "perturbations",
            defers_to=[
                "Kochanowski et al. 2013, PNAS (Pubmed ID 23277571); not mirrored"
            ],
        )
    ],
    provenance=[SOURCED_VALUES["medium"]],
    provenance_gaps=[
        ProvenanceGap(
            field="is_synthetic",
            reason=ProvenanceGapReason.not_reported_by_primary,
            note="the paper names M9 minimal medium and states no recipe, and no "
            "shared-library medium carries that label, so the medium is stored as "
            "released and joins nothing",
        )
    ],
)


# --------------------------------------------------------------------------- #
# Conditions
# --------------------------------------------------------------------------- #
class Condition(BaseModel):
    """One growth condition as the release words it."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    label: str
    #: ``(compound as released, g/L)``; ``None`` where the release prints no amount.
    carbon: tuple[tuple[str, float | None], ...]
    #: ``(compound as released, value, unit)``; a ``None`` value is a dose the release
    #: defers (``SOURCED_VALUES["amino_acid_dose"]``), stored as ``DoseBasis.fixed``.
    molecules: tuple[tuple[str, float | None, ConcentrationUnit | None], ...] = ()
    #: ``(compound, mM)`` of the nitrogen source that replaces ammonium.
    nitrogen: tuple[str, float] | None = None
    temperature_c: float = TEMPERATURE_C
    aerobicity: str = "aerobic"
    #: Table EV2's own description cell, verbatim, checked at build.
    description: str | None = None


def _carbon(label: str, compound: str, description: str) -> Condition:
    return Condition(
        label=label,
        carbon=((compound, 5.0),),
        description=f"M9 minimal medium with 5g/L {description}",
    )


def _chloramphenicol(micromolar: float, label: str, description: str) -> Condition:
    return Condition(
        label=label,
        carbon=(("glucose", 2.0),),
        molecules=((("chloramphenicol", micromolar, _UM),) if micromolar > 0 else ()),
        description=f"M9 minimal medium with 2g/L glucose {description}",
    )


#: Table EV2, in sheet order: the 26 steady-state conditions of Table EV3-1.
CONDITIONS: tuple[Condition, ...] = (
    _carbon("glucose", "glucose", "glucose"),
    _carbon("pyruvate", "pyruvate", "pyruvate"),
    _carbon("gluconate", "gluconate", "gluconate"),
    _carbon("acetate", "acetate", "acetate"),
    _carbon("glycerol", "glycerol", "glycerol"),
    _carbon("fructose", "fructose", "fructose"),
    _carbon("succinate", "succinate", "succinate"),
    _carbon("galactose", "galactose", "galactose"),
    Condition(
        label="glucose+CAA",
        carbon=(("glucose", 5.0),),
        molecules=(("casamino acids", 2.0, _GL),),
        description="M9 minimal medium with 5g/L glucose and 2g/L casamino acids",
    ),
    _carbon("mannose", "mannose", "mannose"),
    _carbon("G6P", "glucose-6-phosphate", "glucose-6-phosphate (G6P)"),
    _carbon("lactate", "lactate", "lactate"),
    _carbon("glcNAc", "N-acetylglucosamine", "N-acetyl-glucosamin (glcNAc)"),
    Condition(
        label="gluconate+AA",
        carbon=(("gluconate", 5.0),),
        molecules=(("amino acids", None, None),),
        description="M9 minimal medium with 5g/L gluconate and " + _Q_EV2_AMINO_ACIDS,
    ),
    Condition(
        label="fructose+AA",
        carbon=(("fructose", 5.0),),
        molecules=(("amino acids", None, None),),
        description="M9 minimal medium with 5g/L fructose and " + _Q_EV2_AMINO_ACIDS,
    ),
    _carbon("sorbitol", "sorbitol", "sorbitol"),
    _carbon("mannitol", "mannitol", "mannitol"),
    _chloramphenicol(0.0, "Cmp 0 mueM", "without chloramphenicol"),
    _chloramphenicol(0.75, "Cmp 0.75 mueM", "with 0.75 microM chloramphenicol"),
    _chloramphenicol(1.0, "Cmp 1 mueM", "and 1  microM chloramphenicol"),
    _chloramphenicol(2.0, "Cmp 2 mueM", "and 2  microM chloramphenicol"),
    _chloramphenicol(4.0, "Cmp 4 mueM", "and 4  microM chloramphenicol"),
    _chloramphenicol(6.0, "Cmp 6 mueM", "and 6  microM chloramphenicol"),
    _chloramphenicol(8.0, "Cmp 8 mueM", "and 8  microM chloramphenicol"),
    _chloramphenicol(10.0, "Cmp 10 mueM", "and 10  microM chloramphenicol"),
    Condition(
        label="5 mM cAMP",
        carbon=(("glucose", 5.0),),
        molecules=(("cAMP", 5.0, _MM),),
        description="M9 minimal medium with 5g/L glucose and 5 mM cyclic AMP",
    ),
)
CONDITIONS_BY_LABEL: dict[str, Condition] = {c.label: c for c in CONDITIONS}

_STRESS_GLUCOSE: tuple[tuple[str, float | None], ...] = (("glucose", None),)
#: Table EV3-4, in sheet order. Each is "M9 glucose" plus one change; the sheet prints
#: no glucose amount, so the carbon source carries a typed gap instead of a number.
STRESS_CONDITIONS: tuple[Condition, ...] = (
    Condition(
        label="N-source serine", carbon=_STRESS_GLUCOSE, nitrogen=("serine", 20.0)
    ),
    Condition(
        label="N-source glutamine", carbon=_STRESS_GLUCOSE, nitrogen=("glutamine", 10.0)
    ),
    Condition(
        label="10 microM paraquat",
        carbon=_STRESS_GLUCOSE,
        molecules=(("paraquat", 10.0, _UM),),
    ),
    Condition(label="32°C", carbon=_STRESS_GLUCOSE, temperature_c=32.0),
    Condition(label="42°C", carbon=_STRESS_GLUCOSE, temperature_c=42.0),
    Condition(label="microaerobic", carbon=_STRESS_GLUCOSE, aerobicity="microaerobic"),
)
STRESS_BY_LABEL: dict[str, Condition] = {c.label: c for c in STRESS_CONDITIONS}
#: Table EV3-4's own description cell of each stress condition, verbatim.
STRESS_DESCRIPTIONS: dict[str, str] = {
    "N-source serine": "M9 glucose without ammonium, but with 20 mM serine",
    "N-source glutamine": "M9 glucose without ammonium, but with 10 mM glutamine",
    "10 microM paraquat": "M9 glucose with 10 micromolar paraquat (inducer of "
    "oxidative stress)",
    "32°C": "M9 glucose, incubated at 32°C",
    "42°C": "M9 glucose, incubated at 42°C",
    "microaerobic": "M9 glucose, incubation without shaking (barring brief and mild "
    "orbital shaking every 6 minutes immediately before OD and GFP measurements to "
    "prevent bacterial sedimentation)",
}

#: The diauxic-shift medium (Methods, 'Cultivation').
DIAUXIC_CONDITION = Condition(
    label="diauxic shift", carbon=(("glucose", 0.5), ("succinate", 2.0))
)


def camp_condition(millimolar: float) -> Condition:
    """One dose of the cyclic AMP series of Table EV3-5: 2 g/L glucose plus the dose."""
    return Condition(
        label=f"cAMP {millimolar!r} mM",
        carbon=(("glucose", 2.0),),
        molecules=(("cAMP", millimolar, _MM),),
    )


def _metabolomics(
    label: str,
    compound: str,
    g_per_l: float,
    *molecules: tuple[str, float | None, ConcentrationUnit | None],
) -> Condition:
    return Condition(label=label, carbon=((compound, g_per_l),), molecules=molecules)


def _metabolomics_cmp(micromolar: float, text: str) -> Condition:
    return _metabolomics(
        f"M9 glucose {text} mueM Chloramphenicol",
        "glucose",
        2.0,
        *((("chloramphenicol", micromolar, _UM),) if micromolar > 0 else ()),
    )


#: Table EV6's 23 condition columns, by their stripped header. The headers print each
#: carbon amount; the chloramphenicol columns print none and take Table EV2's 2 g/L.
METABOLOMICS_CONDITIONS: tuple[Condition, ...] = (
    _metabolomics("M9 galactose 2g per L", "galactose", 2.0),
    _metabolomics("M9 acetate 3.6g per L", "acetate", 3.6),
    _metabolomics("M9 mannose 2g per L", "mannose", 2.0),
    _metabolomics("M9 pyruvate 5g per L", "pyruvate", 5.0),
    _metabolomics("M9 lactate 5g per L", "lactate", 5.0),
    _metabolomics("M9 glycerol 2g per L", "glycerol", 2.0),
    _metabolomics("M9 sorbitol 2g per L", "sorbitol", 2.0),
    _metabolomics("M9 fructose 2g per L", "fructose", 2.0),
    _metabolomics("M9 succinate 2g per L", "succinate", 2.0),
    _metabolomics("M9 glcNAc 2g per L", "N-acetylglucosamine", 2.0),
    _metabolomics("M9 mannitol 2g per L", "mannitol", 2.0),
    _metabolomics("M9 gluconate 2g per L", "gluconate", 2.0),
    _metabolomics(METABOLITE_REFERENCE_CONDITION, "glucose", 2.0),
    _metabolomics("M9 G6P 2g per L", "glucose-6-phosphate", 2.0),
    _metabolomics(
        "M9 glucose 2g per L plus CAA 2g per L",
        "glucose",
        2.0,
        ("casamino acids", 2.0, _GL),
    ),
    _metabolomics_cmp(0.0, "0"),
    _metabolomics_cmp(0.75, "0.75"),
    _metabolomics_cmp(1.0, "1"),
    _metabolomics_cmp(2.0, "2"),
    _metabolomics_cmp(4.0, "4"),
    _metabolomics_cmp(6.0, "6"),
    _metabolomics_cmp(8.0, "8"),
    _metabolomics_cmp(10.0, "10"),
)
METABOLOMICS_BY_LABEL: dict[str, Condition] = {
    c.label: c for c in METABOLOMICS_CONDITIONS
}
#: The two Table EV6 columns that are one environment measured in two experiments; the
#: column header is each record's ``replicate_id``, which keeps them distinct.
REPEATED_GLUCOSE_COLUMNS: frozenset[str] = frozenset(
    {METABOLITE_REFERENCE_CONDITION, "M9 glucose 0 mueM Chloramphenicol"}
)

_CARBON_AMOUNT_GAP = ProvenanceGap(
    field="magnitude",
    reason=ProvenanceGapReason.not_reported_by_primary,
    looked_in=_source(EV3),
    note="Table EV3-4 describes the condition as 'M9 glucose' and prints no glucose "
    "amount; Table EV2 uses both 5 g/L and 2 g/L, so neither is assumed",
)


def build_environment(
    condition: Condition,
    *,
    growth_phase: CultureGrowthPhase | None = CultureGrowthPhase.exponential,
    duration_hours: float | None = None,
) -> Environment:
    """The environment of one condition: the deferred M9 base plus what the release adds."""
    perturbations: list[EnvironmentPerturbationType] = []
    for compound, g_per_l in condition.carbon:
        perturbations.append(
            EnvironmentPhysicalPerturbation(
                factor=PhysicalFactor.carbon_source,
                magnitude=(
                    None if g_per_l is None else Concentration(value=g_per_l, unit=_GL)
                ),
                agent=resolved_compound(compound),
                provenance_gaps=[] if g_per_l is not None else [_CARBON_AMOUNT_GAP],
            )
        )
    if condition.nitrogen is not None:
        name, millimolar = condition.nitrogen
        perturbations.append(
            EnvironmentPhysicalPerturbation(
                factor=PhysicalFactor.nitrogen_source,
                magnitude=Concentration(value=millimolar, unit=_MM),
                agent=resolved_compound(name),
            )
        )
    for compound, value, unit in condition.molecules:
        perturbations.append(
            SmallMoleculePerturbation(
                compound=resolved_compound(compound),
                concentration=(
                    Concentration(basis=DoseBasis.fixed)
                    if value is None
                    else Concentration(value=value, unit=unit)
                ),
            )
        )
    return Environment(
        media=M9_KOCHANOWSKI2017,
        temperature=Temperature(value=condition.temperature_c),
        perturbations=perturbations,
        aerobicity=condition.aerobicity,
        growth_phase=growth_phase,
        duration_hours=duration_hours,
    )


def diauxic_environment(hours: float) -> Environment:
    """The shift culture at one read time; no growth phase is asserted for a time point."""
    return build_environment(DIAUXIC_CONDITION, growth_phase=None, duration_hours=hours)


# --------------------------------------------------------------------------- #
# Reading the workbooks
# --------------------------------------------------------------------------- #
class SheetLayoutError(ValueError):
    """A sheet is not laid out the way the reader was written against."""


Row = tuple[Any, ...]


def read_sheet(path: str | Path, sheet: str) -> list[Row]:
    """Every row of one sheet, values only, each padded to the sheet's width."""
    book = openpyxl.load_workbook(path, read_only=True, data_only=True)
    try:
        rows = [tuple(row) for row in book[sheet].iter_rows(values_only=True)]
    finally:
        book.close()
    width = max((len(row) for row in rows), default=0)
    return [row + (None,) * (width - len(row)) for row in rows]


def workbook_text(path: str | Path) -> str:
    """Every string cell of a workbook, newline-joined: what a cell quote is found in."""
    book = openpyxl.load_workbook(path, read_only=True, data_only=True)
    try:
        cells = [
            cell
            for sheet in book.worksheets
            for row in sheet.iter_rows(values_only=True)
            for cell in row
            if isinstance(cell, str)
        ]
    finally:
        book.close()
    return "\n".join(cells)


def _number(cell: Any, where: str) -> float:
    if isinstance(cell, bool) or not isinstance(cell, (int, float)):
        raise SheetLayoutError(f"{where}: {cell!r} is not a number")
    value = float(cell)
    if not math.isfinite(value):
        raise SheetLayoutError(f"{where}: {cell!r} is not finite")
    return value


def _find_row(rows: Sequence[Row], column: int, value: str, sheet: str) -> int:
    for index, row in enumerate(rows):
        if len(row) > column and row[column] == value:
            return index
    raise SheetLayoutError(f"{sheet}: no row with {value!r} in column {column}")


def _label(cell: Any) -> str:
    return str(cell).strip()


class PromoterInfo(BaseModel):
    """One Table EV1 row."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    label: str
    protein_name: str | None
    source: str | None
    backbone: str | None
    additional: str | None

    @property
    def is_synthetic(self) -> bool:
        """Table EV1 prints a full promoter sequence only for a non-native promoter."""
        return self.additional is not None and self.additional.startswith(
            "full promoter sequence"
        )


def read_promoter_list(path: str | Path) -> dict[str, PromoterInfo]:
    """Table EV1 by promoter label."""
    rows = read_sheet(path, SHEET_EV1)
    header = _find_row(rows, 0, "Promoter name", SHEET_EV1)
    out: dict[str, PromoterInfo] = {}
    for row in rows[header + 1 :]:
        if row[0] is None:
            continue
        label = _label(row[0])
        if label in out:
            raise SheetLayoutError(f"{SHEET_EV1}: {label!r} is listed twice")
        out[label] = PromoterInfo(
            label=label,
            protein_name=None if row[1] is None else str(row[1]),
            source=None if row[4] is None else str(row[4]),
            backbone=None if row[5] is None else str(row[5]),
            additional=None if row[6] is None else str(row[6]),
        )
    return out


class ConditionRow(BaseModel):
    """One Table EV2 row."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    description: str
    label: str
    growth_rate: float
    growth_rate_sd: float


def read_conditions(path: str | Path) -> list[ConditionRow]:
    """Table EV2 in sheet order."""
    rows = read_sheet(path, SHEET_EV2)
    header = _find_row(rows, 1, "Condition abbreviated", SHEET_EV2)
    out = [
        ConditionRow(
            description=str(row[0]),
            label=_label(row[1]),
            growth_rate=_number(row[2], f"{SHEET_EV2} {row[1]} growth rate"),
            growth_rate_sd=_number(row[3], f"{SHEET_EV2} {row[1]} standard deviation"),
        )
        for row in rows[header + 1 :]
        if row[1] is not None and row[0] is not None
    ]
    return out


def check_conditions(rows: Sequence[ConditionRow]) -> None:
    """Table EV2 is the declared condition table, label and description, in order."""
    released = [(row.label, row.description) for row in rows]
    declared = [(c.label, c.description) for c in CONDITIONS]
    if released != declared:
        raise SheetLayoutError(
            f"{SHEET_EV2} is not the declared condition table: "
            f"{[r for r in released if r not in declared][:3]}"
        )


class ActivityMatrix(BaseModel):
    """A promoters x conditions block, with the estimated-SD block when one is printed."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    sheet: str
    promoters: tuple[str, ...]
    conditions: tuple[str, ...]
    mean: tuple[tuple[float, ...], ...]
    sd: tuple[tuple[float, ...], ...] | None

    def value(self, promoter: str, condition: str) -> float:
        """The released value of one promoter in one condition."""
        return self.mean[self.promoters.index(promoter)][
            self.conditions.index(condition)
        ]

    def sd_of(self, promoter: str, condition: str) -> float:
        """The SD the sheet prints beside one value."""
        if self.sd is None:
            raise SheetLayoutError(f"{self.sheet}: no SD block")
        return self.sd[self.promoters.index(promoter)][self.conditions.index(condition)]


def read_activity_matrix(path: str | Path, sheet: str, marker: str) -> ActivityMatrix:
    """A promoter-activity block located by the ``marker`` cell that closes its header.

    The header row lists the condition labels from column 1 up to ``marker``; a second
    ``marker`` on the same row closes the estimated-SD block of the same width. Data
    rows follow the ``Promoter name`` row.
    """
    rows = read_sheet(path, sheet)
    header_index = next(
        (i for i, row in enumerate(rows) if marker in row and i > 0), None
    )
    if header_index is None:
        raise SheetLayoutError(f"{sheet}: no header row closed by {marker!r}")
    header = rows[header_index]
    closes = [j for j, cell in enumerate(header) if cell == marker]
    width = closes[0] - 1
    conditions = tuple(_label(cell) for cell in header[1 : closes[0]])
    sd_start: int | None = None
    if len(closes) > 1:
        sd_start = closes[1] - width
        if tuple(_label(c) for c in header[sd_start : closes[1]]) != conditions:
            raise SheetLayoutError(f"{sheet}: the SD block names other conditions")
    first = _find_row(rows[header_index:], 0, "Promoter name", sheet) + header_index + 1
    promoters: list[str] = []
    mean: list[tuple[float, ...]] = []
    sd: list[tuple[float, ...]] = []
    for row in rows[first:]:
        if row[0] is None:
            continue
        name = _label(row[0])
        promoters.append(name)
        mean.append(
            tuple(
                _number(row[1 + k], f"{sheet} {name} {conditions[k]}")
                for k in range(width)
            )
        )
        if sd_start is not None:
            if _label(row[sd_start - 1]) != name:
                raise SheetLayoutError(f"{sheet}: SD row of {name} names another")
            sd.append(
                tuple(
                    _number(row[sd_start + k], f"{sheet} {name} SD {conditions[k]}")
                    for k in range(width)
                )
            )
    if len(set(promoters)) != len(promoters):
        raise SheetLayoutError(f"{sheet}: a promoter label repeats")
    return ActivityMatrix(
        sheet=sheet,
        promoters=tuple(promoters),
        conditions=conditions,
        mean=tuple(mean),
        sd=tuple(sd) if sd_start is not None else None,
    )


class StressRow(BaseModel):
    """One row of the condition table at the top of Table EV3-4."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    label: str
    growth_rate: float
    growth_rate_sd: float
    description: str


def read_stress_conditions(path: str | Path) -> list[StressRow]:
    """The six stress conditions of Table EV3-4 with their growth rates."""
    rows = read_sheet(path, SHEET_STRESS)
    header = _find_row(rows, 0, "Condition Name", SHEET_STRESS)
    out: list[StressRow] = []
    for row in rows[header + 1 :]:
        if row[0] is None:
            break
        label = _label(row[0])
        out.append(
            StressRow(
                label=label,
                growth_rate=_number(row[1], f"{SHEET_STRESS} {label} growth rate"),
                growth_rate_sd=_number(row[2], f"{SHEET_STRESS} {label} SD"),
                description=str(row[3]),
            )
        )
    released = {row.label: row.description for row in out}
    if released != STRESS_DESCRIPTIONS:
        raise SheetLayoutError(f"{SHEET_STRESS} is not the declared stress table")
    return out


class StrainSeriesRow(BaseModel):
    """One row of a Crp sheet: a dose or a carbon source, read in both strains."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    key: str
    growth: dict[str, tuple[float, float]]
    activity: dict[str, dict[str, float]]


def _strain_columns(header: Row, sheet: str) -> dict[str, dict[str, int]]:
    """``{strain label: {promoter: column}}`` from cells like ``Crp:: talA``."""
    out: dict[str, dict[str, int]] = {CRP_LABEL: {}, WILD_TYPE_LABEL: {}}
    for column, cell in enumerate(header):
        if not isinstance(cell, str):
            continue
        strain, _, promoter = cell.strip().partition(" ")
        if strain in out and promoter and "(" not in promoter:
            out[strain][promoter] = column
    if not out[CRP_LABEL] or set(out[CRP_LABEL]) != set(out[WILD_TYPE_LABEL]):
        raise SheetLayoutError(f"{sheet}: the two strains' promoter columns differ")
    return out


def read_strain_series(
    path: str | Path, sheet: str, key_header: str
) -> list[StrainSeriesRow]:
    """Table EV3-5 or EV3-6: growth mean and SD and three promoters, per strain.

    The growth block is located by the two ``mean`` cells of the row that carries
    ``key_header`` in column 0 (Crp deletion first, wild type second, as the row above
    labels them), the activity block by the ``Crp:: <promoter>`` and ``WT <promoter>``
    cells.
    """
    rows = read_sheet(path, sheet)
    key_row = _find_row(rows, 0, key_header, sheet)
    means = [j for j, cell in enumerate(rows[key_row]) if cell == "mean"]
    strains = rows[key_row - 1]
    if (
        len(means) != 2
        or not str(strains[means[0]]).startswith("Crp deletion")
        or not str(strains[means[1]]).startswith("wild-type")
    ):
        raise SheetLayoutError(f"{sheet}: growth block is not Crp deletion, wild type")
    columns = _strain_columns(strains, sheet)
    growth_columns = {CRP_LABEL: means[0], WILD_TYPE_LABEL: means[1]}
    out: list[StrainSeriesRow] = []
    for row in rows[key_row + 1 :]:
        if row[0] is None:
            continue
        key = row[0] if isinstance(row[0], str) else repr(float(row[0]))
        where = f"{sheet} {key}"
        out.append(
            StrainSeriesRow(
                key=_label(key),
                growth={
                    strain: (
                        _number(row[column], f"{where} {strain} growth"),
                        _number(row[column + 1], f"{where} {strain} growth SD"),
                    )
                    for strain, column in growth_columns.items()
                },
                activity={
                    strain: {
                        promoter: _number(row[column], f"{where} {strain} {promoter}")
                        for promoter, column in by_promoter.items()
                    }
                    for strain, by_promoter in columns.items()
                },
            )
        )
    return out


class ErrorModel(BaseModel):
    """Table EV3-7's cubic: ``CV = p1 L^3 + p2 L^2 + p3 L + p4`` with ``L = log10 PA``."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    p1: float
    p2: float
    p3: float
    p4: float

    def sd(self, activity: float) -> float:
        """The SD the release prints beside one activity."""
        log = math.log10(activity)
        return activity * (
            self.p1 * log**3 + self.p2 * log**2 + self.p3 * log + self.p4
        )


def read_error_model(path: str | Path) -> ErrorModel:
    """The four polynomial parameters of Table EV3-7."""
    values: dict[str, float] = {}
    for row in read_sheet(path, SHEET_ERROR_MODEL):
        for column, cell in enumerate(row[:-1]):
            if cell in ("p1", "p2", "p3", "p4"):
                values[str(cell)] = _number(
                    row[column + 1], f"{SHEET_ERROR_MODEL} {cell}"
                )
    if set(values) != {"p1", "p2", "p3", "p4"}:
        raise SheetLayoutError(f"{SHEET_ERROR_MODEL}: parameters {sorted(values)}")
    return ErrorModel(**values)


class DiauxicSeries(BaseModel):
    """Table EV5-1: OD600, growth rate and every promoter over the shift."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    hours: tuple[float, ...]
    od: tuple[tuple[float, float], ...]
    growth: tuple[tuple[float, float], ...]
    promoters: tuple[str, ...]
    mean: tuple[tuple[float, ...], ...]
    sd: tuple[tuple[float, ...], ...]


def read_diauxic(path: str | Path) -> DiauxicSeries:
    """Table EV5-1, located by its ``time [h]`` header and ``MEAN`` / SD block marks."""
    rows = read_sheet(path, SHEET_DIAUXIC)
    header_index = _find_row(rows, 0, "time [h]", SHEET_DIAUXIC)
    header, blocks = rows[header_index], rows[header_index - 1]
    od = header.index("OD600")
    growth = header.index("growth rate [h-1]")
    mean_start = blocks.index("MEAN")
    sd_start = blocks.index("STANDARD DEVIATION")
    promoters: list[str] = []
    for cell in header[mean_start:sd_start]:
        if cell is None:
            break
        promoters.append(_label(cell))
    width = len(promoters)
    if [_label(c) for c in header[sd_start : sd_start + width]] != promoters:
        raise SheetLayoutError(f"{SHEET_DIAUXIC}: the SD block names other promoters")
    hours: list[float] = []
    ods: list[tuple[float, float]] = []
    rates: list[tuple[float, float]] = []
    mean: list[tuple[float, ...]] = []
    sd: list[tuple[float, ...]] = []
    for row in rows[header_index + 1 :]:
        if row[0] is None:
            continue
        hour = _number(row[0], f"{SHEET_DIAUXIC} time")
        where = f"{SHEET_DIAUXIC} t={hour!r}"
        hours.append(hour)
        ods.append((_number(row[od], where), _number(row[od + 1], where)))
        rates.append((_number(row[growth], where), _number(row[growth + 1], where)))
        mean.append(tuple(_number(row[mean_start + k], where) for k in range(width)))
        sd.append(tuple(_number(row[sd_start + k], where) for k in range(width)))
    if len(set(hours)) != len(hours):
        raise SheetLayoutError(f"{SHEET_DIAUXIC}: a time point repeats")
    return DiauxicSeries(
        hours=tuple(hours),
        od=tuple(ods),
        growth=tuple(rates),
        promoters=tuple(promoters),
        mean=tuple(mean),
        sd=tuple(sd),
    )


class MetaboliteTable(BaseModel):
    """One Table EV6 sheet: metabolites x conditions, mean block and SD block."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    sheet: str
    conditions: tuple[str, ...]
    growth_rates: tuple[float, ...]
    metabolites: tuple[str, ...]
    mean: tuple[tuple[float, ...], ...]
    sd: tuple[tuple[float, ...], ...]


def read_metabolites(path: str | Path, sheet: str) -> MetaboliteTable:
    """A Table EV6 sheet, located by its ``Condition`` and ``Standard deviation`` cells."""
    rows = read_sheet(path, sheet)
    header_index = next((i for i, row in enumerate(rows) if "Condition" in row), None)
    if header_index is None:
        raise SheetLayoutError(f"{sheet}: no condition header")
    header = rows[header_index]
    close = header.index("Condition")
    conditions = tuple(_label(cell) for cell in header[1:close])
    rates = rows[header_index + 1]
    if rates[close] != "growth rate [h-1]":
        raise SheetLayoutError(f"{sheet}: no growth-rate row under the header")
    first = _find_row(rows, 0, "Metabolite name", sheet) + 1
    split = _find_row(rows, 0, "Standard deviation", sheet)

    def block(body: Sequence[Row], what: str) -> dict[str, tuple[float, ...]]:
        out: dict[str, tuple[float, ...]] = {}
        for row in body:
            if row[0] is None:
                continue
            name = _label(row[0])
            if name in out:
                raise SheetLayoutError(f"{sheet}: {name!r} repeats in the {what} block")
            out[name] = tuple(
                _number(row[1 + k], f"{sheet} {what} {name} {conditions[k]}")
                for k in range(len(conditions))
            )
        return out

    mean = block(rows[first:split], "mean")
    sd = block(rows[split + 1 :], "SD")
    if list(mean) != list(sd):
        raise SheetLayoutError(f"{sheet}: the SD block lists other metabolites")
    return MetaboliteTable(
        sheet=sheet,
        conditions=conditions,
        growth_rates=tuple(
            _number(rates[1 + k], f"{sheet} growth rate {conditions[k]}")
            for k in range(len(conditions))
        ),
        metabolites=tuple(mean),
        mean=tuple(mean.values()),
        sd=tuple(sd.values()),
    )


# --------------------------------------------------------------------------- #
# Identities re-derived from the released bytes (each stops the build)
# --------------------------------------------------------------------------- #
def _close(a: float, b: float) -> bool:
    return math.isclose(a, b, rel_tol=IDENTITY_RTOL, abs_tol=IDENTITY_RTOL)


def check_error_model(matrix: ActivityMatrix, model: ErrorModel) -> int:
    """Every printed SD is ``PA * CV(log10 PA)``; returns the number of cells checked."""
    if matrix.sd is None:
        raise SheetLayoutError(f"{matrix.sheet}: no SD block to check")
    checked = 0
    for promoter, means, sds in zip(matrix.promoters, matrix.mean, matrix.sd):
        for condition, mean, sd in zip(matrix.conditions, means, sds):
            if not _close(model.sd(mean), sd):
                raise RuntimeError(
                    f"{matrix.sheet} {promoter} {condition}: SD {sd} is not the "
                    f"error model's {model.sd(mean)}"
                )
            checked += 1
    return checked


def check_normalizations(
    steady: ActivityMatrix, zscore: ActivityMatrix, log_zscore: ActivityMatrix
) -> int:
    """EV3-2 and EV3-3 are the row z-scores of EV3-1 and of its natural logarithm."""
    checked = 0
    for derived, transform in ((zscore, float), (log_zscore, math.log)):
        if (derived.promoters, derived.conditions) != (
            steady.promoters,
            steady.conditions,
        ):
            raise SheetLayoutError(f"{derived.sheet} is not laid out as {steady.sheet}")
        for promoter, means, released in zip(
            steady.promoters, steady.mean, derived.mean
        ):
            values = [transform(v) for v in means]
            center, spread = statistics.fmean(values), statistics.stdev(values)
            for value, cell in zip(values, released):
                if not _close((value - center) / spread, cell):
                    raise RuntimeError(
                        f"{derived.sheet} {promoter}: {cell} is not derived from "
                        f"{steady.sheet}"
                    )
                checked += 1
    return checked


def check_wild_type_reprint(
    rows: Sequence[StrainSeriesRow],
    steady: ActivityMatrix,
    conditions: Sequence[ConditionRow],
) -> int:
    """EV3-6's wild-type cells are EV3-1's activities and EV2's growth rates, verbatim."""
    growth = {row.label: (row.growth_rate, row.growth_rate_sd) for row in conditions}
    checked = 0
    for row in rows:
        if row.growth[WILD_TYPE_LABEL] != growth[row.key]:
            raise RuntimeError(
                f"{SHEET_CRP_CARBON} {row.key}: wild-type growth differs"
            )
        for promoter, value in row.activity[WILD_TYPE_LABEL].items():
            if value != steady.value(promoter, row.key):
                raise RuntimeError(
                    f"{SHEET_CRP_CARBON} {row.key} {promoter}: the wild-type cell is "
                    f"not {SHEET_STEADY}'s"
                )
            checked += 1
    return checked


def check_three_strain_means(rows: Sequence[StrainSeriesRow], sheet: str) -> int:
    """Every growth mean a Crp sheet computes is a multiple of 1/3 to nine decimals."""
    checked = 0
    for row in rows:
        for strain, (mean, _) in row.growth.items():
            if sheet == SHEET_CRP_CARBON and strain == WILD_TYPE_LABEL:
                continue
            total = mean * N_CRP_SHEET_STRAINS
            if abs(total - round(total, 9)) > 1e-12:
                raise RuntimeError(
                    f"{sheet} {row.key} {strain}: growth mean {mean!r} is not a mean "
                    f"of {N_CRP_SHEET_STRAINS} nine-decimal rates"
                )
            checked += 1
    return checked


def absolute_metabolites(table: MetaboliteTable) -> tuple[str, ...]:
    """The metabolites Table EV6-1 quantifies: every row that is not all ``0``."""
    return tuple(
        name
        for name, row in zip(table.metabolites, table.mean)
        if any(value != 0.0 for value in row)
    )


def check_relative_levels(absolute: MetaboliteTable, relative: MetaboliteTable) -> int:
    """EV6-2 is EV6-1 over its M9 glucose column wherever EV6-1 has a concentration."""
    if (absolute.conditions, absolute.metabolites) != (
        relative.conditions,
        relative.metabolites,
    ):
        raise SheetLayoutError(f"{relative.sheet} is not laid out as {absolute.sheet}")
    reference = absolute.conditions.index(METABOLITE_REFERENCE_CONDITION)
    quantified = set(absolute_metabolites(absolute))
    checked = 0
    for name, a_mean, a_sd, r_mean, r_sd in zip(
        absolute.metabolites, absolute.mean, absolute.sd, relative.mean, relative.sd
    ):
        if name not in quantified:
            continue
        base = a_mean[reference]
        for k, condition in enumerate(absolute.conditions):
            if a_mean[k] == WITHHELD_MARK:
                if r_mean[k] != WITHHELD_MARK:
                    raise RuntimeError(
                        f"{name} {condition}: withheld in one sheet only"
                    )
                continue
            if not _close(a_mean[k] / base, r_mean[k]) or not _close(
                a_sd[k] / base, r_sd[k]
            ):
                raise RuntimeError(
                    f"{relative.sheet} {name} {condition} is not {absolute.sheet} over "
                    "its M9 glucose column"
                )
            checked += 1
    return checked


# --------------------------------------------------------------------------- #
# Genotypes
# --------------------------------------------------------------------------- #
_PLACEMENT_GAP = ProvenanceGap(
    field="placement",
    reason=ProvenanceGapReason.deferred_pending_source_review,
    looked_in=_source(EV1),
    note="Table EV1 prints the two cloning primers and, for the constructs of this "
    "study, the backbone (pUA66 or pUA139); the plasmid sequence itself is deferred to "
    "Zaslaver et al. 2006 (Pubmed ID 16862137), which is not mirrored",
)
_POOLED_PROMOTER_GAP = ProvenanceGap(
    field="promoter_name",
    reason=ProvenanceGapReason.not_reported_by_primary,
    looked_in=_source(EV2),
    note="the value is a mean across reporter strains that differ only in the promoter "
    "their plasmid carries, so no one promoter is the strain's: " + _Q_EV2_GROWTH,
)


def reporter_perturbation(
    promoter: str | None, info: PromoterInfo | None
) -> HeterologousPathwayPerturbation:
    """The reporter plasmid a culture carries; ``promoter`` None for a mean over strains."""
    gaps = [_PLACEMENT_GAP]
    if promoter is None:
        gaps.append(_POOLED_PROMOTER_GAP)
    return HeterologousPathwayPerturbation(
        systematic_gene_name=REPORTER_GENE,
        perturbed_gene_name=REPORTER_GENE,
        gene_namespace=GENE_NAMESPACE,
        pathway_name=PATHWAY_NAME,
        source_organism="unreported",
        is_heterologous=True,
        localization=Localization.episomal_replicon,
        replicon_statement=REPLICON_STATEMENT,
        construct_name=None if info is None else info.backbone,
        promoter_name=promoter,
        copy_number=1.0,
        placement=None,
        provenance_gaps=gaps,
    )


def crp_deletion() -> ReleasedIdentifierPerturbation:
    """The Keio Crp deletion, keyed by the release's own label."""
    return ReleasedIdentifierPerturbation(
        systematic_gene_name="Crp",
        perturbed_gene_name="Crp",
        gene_namespace=GENE_NAMESPACE,
        strain_label=CRP_LABEL,
        identifier_kind="gene symbol",
        released_kind=ReleasedKind.deletion,
        collection=KEIO_COLLECTION,
    )


def build_genotype(
    strain: str,
    *,
    promoter: str | None = None,
    info: PromoterInfo | None = None,
    reporter: bool = True,
) -> Genotype:
    """BW25113 with its reporter plasmid, and the Crp deletion in the ``Crp::`` strain."""
    if strain not in (WILD_TYPE_LABEL, CRP_LABEL):
        raise ValueError(f"unknown strain label {strain!r}")
    perturbations: list[Any] = []
    if strain == CRP_LABEL:
        perturbations.append(crp_deletion())
    if reporter:
        perturbations.append(reporter_perturbation(promoter, info))
    return Genotype(perturbations=perturbations)


# --------------------------------------------------------------------------- #
# Phenotypes
# --------------------------------------------------------------------------- #
def _gap(field: str, note: str, source: Provenance) -> ProvenanceGap:
    return ProvenanceGap(
        field=field,
        reason=ProvenanceGapReason.not_reported_by_primary,
        looked_in=source,
        note=note,
    )


_NO_SD_NOTE = "the sheet prints the promoter activity only, with no dispersion"
_N_NOT_STATED_NOTE = (
    "the release states a replicate count for conditions 1-9 of Table EV3-1 only"
)


def activity_phenotype(
    value: float,
    promoter: str,
    info: PromoterInfo | None,
    well_id: str,
    *,
    n_samples: int | None = None,
    sd: float | None = None,
    uncertainty_note: str = _NO_SD_NOTE,
) -> PromoterActivityPhenotype:
    """One released promoter activity, verbatim."""
    gaps: list[ProvenanceGap] = []
    if sd is None:
        gaps.append(
            _gap("promoter_activity_uncertainty", uncertainty_note, _source(EV3))
        )
    if n_samples is None:
        gaps.append(_gap("n_samples", _N_NOT_STATED_NOTE, _source(EV3)))
    return PromoterActivityPhenotype(
        promoter_activity=value,
        promoter_activity_uncertainty=sd,
        promoter_activity_uncertainty_type=(
            None if sd is None else UncertaintyType.sample_sd
        ),
        n_samples=n_samples,
        sample_unit=None if n_samples is None else SampleUnit.biological_replicate,
        promoter_name=promoter,
        promoter_gene=None if info is None or info.is_synthetic else promoter,
        readout=READOUT,
        reporter_gene=REPORTER_GENE,
        activity_units=ACTIVITY_UNITS,
        well_id=well_id,
        provenance_gaps=gaps,
    )


def growth_phenotype(
    value: float,
    sd: float | None,
    screen_id: str,
    *,
    n_samples: int | None,
    measurement_type: MeasurementType = MeasurementType.growth_rate,
    units: str = GROWTH_UNITS,
    source: str = EV3,
) -> EnvironmentResponsePhenotype:
    """One released growth rate or OD600 with the SD the sheet prints beside it."""
    gaps: list[ProvenanceGap] = []
    if sd is None:
        gaps = [
            _gap(
                "environment_response_uncertainty",
                "the sheet prints the growth rate only, with no dispersion and no "
                "replicate count",
                _source(source),
            )
        ]
    return EnvironmentResponsePhenotype(
        measurement_type=measurement_type,
        assay_type=AssayType.liquid_od_growth,
        environment_response=value,
        environment_response_uncertainty=sd,
        environment_response_uncertainty_type=(
            None if sd is None else UncertaintyType.sample_sd
        ),
        n_samples=n_samples,
        sample_unit=None if n_samples is None else SampleUnit.biological_replicate,
        units=units,
        screen_id=screen_id,
        provenance_gaps=gaps,
    )


def metabolite_phenotype(
    table: MetaboliteTable,
    condition: str,
    metabolites: Sequence[str],
    measurement_type: str,
) -> MetabolitePhenotype:
    """One condition's released levels of ``metabolites``; a ``-1`` cell is withheld."""
    column = table.conditions.index(condition)
    level: dict[str, float] = {}
    se: dict[str, float] = {}
    withheld: list[str] = []
    for name in metabolites:
        row = table.metabolites.index(name)
        value = table.mean[row][column]
        if value == WITHHELD_MARK:
            withheld.append(name)
            continue
        level[name] = value
        se[name] = table.sd[row][column] / math.sqrt(N_METABOLITE_REPLICATES)
    gaps: list[ProvenanceGap] = []
    if withheld:
        gaps.append(
            ProvenanceGap(
                field="metabolite_level",
                reason=ProvenanceGapReason.not_reported_by_primary,
                looked_in=_source(EV6),
                keys=withheld,
                note="marked -1 in the sheet: " + _Q_EV6_WITHHELD,
            )
        )
    return MetabolitePhenotype(
        metabolite_level=level,
        metabolite_level_se=se,
        n_replicates=dict.fromkeys(level, N_METABOLITE_REPLICATES),
        measurement_type=measurement_type,
        replicate_id=condition if condition in REPEATED_GLUCOSE_COLUMNS else None,
        provenance_gaps=gaps,
    )


# --------------------------------------------------------------------------- #
# Records
# --------------------------------------------------------------------------- #
class Release(BaseModel):
    """Every table the stores read, parsed once."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    promoters: dict[str, PromoterInfo]
    conditions: tuple[ConditionRow, ...]
    steady: ActivityMatrix
    stress: ActivityMatrix
    stress_conditions: tuple[StressRow, ...]
    camp: tuple[StrainSeriesRow, ...]
    crp_carbon: tuple[StrainSeriesRow, ...]
    error_model: ErrorModel
    diauxic: DiauxicSeries
    checks: dict[str, int]


def read_release(raw_dir: str | Path) -> Release:
    """Parse the plate-reader tables (EV1, EV2, EV3, EV5) and run every identity check."""
    raw = Path(raw_dir)
    conditions = read_conditions(raw / EV2)
    check_conditions(conditions)
    steady = read_activity_matrix(raw / EV3, SHEET_STEADY, "Condition abbreviated")
    if steady.conditions != tuple(c.label for c in CONDITIONS):
        raise SheetLayoutError(
            f"{SHEET_STEADY}: columns are not Table EV2's conditions"
        )
    stress = read_activity_matrix(raw / EV3, SHEET_STRESS, "Condition name")
    stress_conditions = read_stress_conditions(raw / EV3)
    if stress.conditions != tuple(c.label for c in STRESS_CONDITIONS):
        raise SheetLayoutError(f"{SHEET_STRESS}: columns are not the declared six")
    camp = read_strain_series(raw / EV3, SHEET_CAMP, "extracellular cyclic AMP [mM]")
    crp_carbon = read_strain_series(raw / EV3, SHEET_CRP_CARBON, "Condition")
    model = read_error_model(raw / EV3)
    diauxic = read_diauxic(raw / EV5)
    promoters = read_promoter_list(raw / EV1)
    released = {*steady.promoters, *stress.promoters, *diauxic.promoters}
    if stress.promoters != steady.promoters or diauxic.promoters != steady.promoters:
        raise SheetLayoutError("the three promoter tables list different promoters")
    if not released <= set(promoters):
        raise SheetLayoutError(
            f"promoters not in Table EV1: {sorted(released - set(promoters))}"
        )
    checks = {
        "error_model_cells_steady": check_error_model(steady, model),
        "error_model_cells_stress": check_error_model(stress, model),
        "normalization_cells": check_normalizations(
            steady,
            read_activity_matrix(raw / EV3, SHEET_ZSCORE, "Condition abbreviated"),
            read_activity_matrix(raw / EV3, SHEET_LOG_ZSCORE, "Condition abbreviated"),
        ),
        "wild_type_reprint_cells": check_wild_type_reprint(
            crp_carbon, steady, conditions
        ),
        "three_strain_means": check_three_strain_means(camp, SHEET_CAMP)
        + check_three_strain_means(crp_carbon, SHEET_CRP_CARBON),
    }
    return Release(
        promoters=promoters,
        conditions=tuple(conditions),
        steady=steady,
        stress=stress,
        stress_conditions=tuple(stress_conditions),
        camp=tuple(camp),
        crp_carbon=tuple(crp_carbon),
        error_model=model,
        diauxic=diauxic,
        checks=checks,
    )


Record = tuple[Experiment, ExperimentReference, dict[str, Any]]


def promoter_records(release: Release, dataset_name: str) -> list[Record]:
    """Every promoter-activity record, in table order."""
    genome = assembly_reference(REFERENCE_STRAIN)
    reference_environment = build_environment(CONDITIONS_BY_LABEL[REFERENCE_CONDITION])
    steady = release.steady
    references: dict[str, PromoterActivityExperimentReference] = {}
    for promoter in steady.promoters:
        references[promoter] = PromoterActivityExperimentReference(
            dataset_name=dataset_name,
            genome_reference=genome,
            environment_reference=reference_environment,
            phenotype_reference=activity_phenotype(
                steady.value(promoter, REFERENCE_CONDITION),
                promoter,
                release.promoters[promoter],
                f"{SHEET_STEADY}|{promoter}|{REFERENCE_CONDITION}",
                n_samples=N_STEADY_REPLICATES,
                sd=steady.sd_of(promoter, REFERENCE_CONDITION),
            ),
        )
    out: list[Record] = []

    def add(
        promoter: str,
        strain: str,
        environment: Environment,
        phenotype: PromoterActivityPhenotype,
        table: str,
        reference: PromoterActivityExperimentReference | None = None,
    ) -> None:
        info = release.promoters[promoter]
        experiment = PromoterActivityExperiment(
            dataset_name=dataset_name,
            genotype=build_genotype(strain, promoter=promoter, info=info),
            environment=environment,
            phenotype=phenotype,
        )
        out.append(
            (
                experiment,
                references[promoter] if reference is None else reference,
                {
                    "table": table,
                    "promoter": promoter,
                    "strain": strain,
                    "well_id": phenotype.well_id,
                    "promoter_activity": phenotype.promoter_activity,
                },
            )
        )

    for number, label in enumerate(steady.conditions, start=1):
        environment = build_environment(CONDITIONS_BY_LABEL[label])
        for promoter in steady.promoters:
            add(
                promoter,
                WILD_TYPE_LABEL,
                environment,
                activity_phenotype(
                    steady.value(promoter, label),
                    promoter,
                    release.promoters[promoter],
                    f"{SHEET_STEADY}|{promoter}|{label}",
                    n_samples=(
                        N_STEADY_REPLICATES
                        if number <= TWO_REPLICATE_CONDITIONS
                        else N_UNSTATED_REPLICATES
                    ),
                    sd=steady.sd_of(promoter, label),
                ),
                SHEET_STEADY,
            )
    for label in release.stress.conditions:
        environment = build_environment(STRESS_BY_LABEL[label])
        for promoter in release.stress.promoters:
            add(
                promoter,
                WILD_TYPE_LABEL,
                environment,
                activity_phenotype(
                    release.stress.value(promoter, label),
                    promoter,
                    release.promoters[promoter],
                    f"{SHEET_STRESS}|{promoter}|{label}",
                    n_samples=N_UNSTATED_REPLICATES,
                    sd=release.stress.sd_of(promoter, label),
                ),
                SHEET_STRESS,
            )
    for row in release.camp:
        environment = build_environment(camp_condition(float(row.key)))
        for strain, by_promoter in row.activity.items():
            for promoter, value in by_promoter.items():
                add(
                    promoter,
                    strain,
                    environment,
                    activity_phenotype(
                        value,
                        promoter,
                        release.promoters[promoter],
                        f"{SHEET_CAMP}|{strain} {promoter}|{row.key}",
                        uncertainty_note=_NO_SD_NOTE,
                    ),
                    SHEET_CAMP,
                )
    for row in release.crp_carbon:
        environment = build_environment(CONDITIONS_BY_LABEL[row.key])
        for promoter, value in row.activity[CRP_LABEL].items():
            add(
                promoter,
                CRP_LABEL,
                environment,
                activity_phenotype(
                    value,
                    promoter,
                    release.promoters[promoter],
                    f"{SHEET_CRP_CARBON}|{CRP_LABEL} {promoter}|{row.key}",
                    uncertainty_note=_NO_SD_NOTE,
                ),
                SHEET_CRP_CARBON,
            )
    series = release.diauxic
    # A time course is read against its own first time point, the same promoter at the
    # first hour, as the growth records of the same shift are.
    first_hour = diauxic_environment(series.hours[0])
    diauxic_references = {
        promoter: PromoterActivityExperimentReference(
            dataset_name=dataset_name,
            genome_reference=genome,
            environment_reference=first_hour,
            phenotype_reference=activity_phenotype(
                value,
                promoter,
                release.promoters[promoter],
                f"{SHEET_DIAUXIC}|{promoter}|t={series.hours[0]!r}",
                n_samples=N_DIAUXIC_REPLICATES,
                sd=sd,
            ),
        )
        for promoter, value, sd in zip(series.promoters, series.mean[0], series.sd[0])
    }
    for hour, means, sds in zip(series.hours, series.mean, series.sd):
        environment = diauxic_environment(hour)
        for promoter, value, sd in zip(series.promoters, means, sds):
            add(
                promoter,
                WILD_TYPE_LABEL,
                environment,
                activity_phenotype(
                    value,
                    promoter,
                    release.promoters[promoter],
                    f"{SHEET_DIAUXIC}|{promoter}|t={hour!r}",
                    n_samples=N_DIAUXIC_REPLICATES,
                    sd=sd,
                ),
                SHEET_DIAUXIC,
                diauxic_references[promoter],
            )
    return out


def metabolite_records(
    table: MetaboliteTable,
    metabolites: Sequence[str],
    measurement_type: str,
    dataset_name: str,
) -> list[Record]:
    """One record per Table EV6 condition holding ``metabolites``."""
    if table.conditions != tuple(c.label for c in METABOLOMICS_CONDITIONS):
        raise SheetLayoutError(f"{table.sheet}: columns are not the declared 23")
    reference = MetaboliteExperimentReference(
        dataset_name=dataset_name,
        genome_reference=assembly_reference(REFERENCE_STRAIN),
        environment_reference=build_environment(
            METABOLOMICS_BY_LABEL[METABOLITE_REFERENCE_CONDITION]
        ),
        phenotype_reference=metabolite_phenotype(
            table, METABOLITE_REFERENCE_CONDITION, metabolites, measurement_type
        ),
    )
    out: list[Record] = []
    for condition in table.conditions:
        phenotype = metabolite_phenotype(
            table, condition, metabolites, measurement_type
        )
        experiment = MetaboliteExperiment(
            dataset_name=dataset_name,
            genotype=build_genotype(WILD_TYPE_LABEL, reporter=False),
            environment=build_environment(METABOLOMICS_BY_LABEL[condition]),
            phenotype=phenotype,
        )
        out.append(
            (
                experiment,
                reference,
                {
                    "table": table.sheet,
                    "condition": condition,
                    "n_metabolites": len(phenotype.metabolite_level),
                    "withheld": ";".join(
                        key for gap in phenotype.provenance_gaps for key in gap.keys
                    ),
                },
            )
        )
    return out


def growth_records(
    release: Release, metabolites: MetaboliteTable, dataset_name: str
) -> list[Record]:
    """Every released growth rate, and the OD600 of the shift, in table order."""
    genome = assembly_reference(REFERENCE_STRAIN)
    glucose = next(r for r in release.conditions if r.label == REFERENCE_CONDITION)
    rate_reference = EnvironmentResponseExperimentReference(
        dataset_name=dataset_name,
        genome_reference=genome,
        environment_reference=build_environment(
            CONDITIONS_BY_LABEL[REFERENCE_CONDITION]
        ),
        phenotype_reference=growth_phenotype(
            glucose.growth_rate,
            glucose.growth_rate_sd,
            SHEET_EV2,
            n_samples=N_REPORTER_STRAINS,
            source=EV2,
        ),
    )
    series = release.diauxic
    od_reference = EnvironmentResponseExperimentReference(
        dataset_name=dataset_name,
        genome_reference=genome,
        environment_reference=diauxic_environment(series.hours[0]),
        phenotype_reference=growth_phenotype(
            series.od[0][0],
            series.od[0][1],
            SHEET_DIAUXIC,
            n_samples=N_REPORTER_STRAINS,
            measurement_type=MeasurementType.optical_density,
            units=OD_UNITS,
            source=EV5,
        ),
    )
    out: list[Record] = []

    def add(
        genotype: Genotype,
        environment: Environment,
        phenotype: EnvironmentResponsePhenotype,
        key: str,
        strain: str,
    ) -> None:
        experiment = EnvironmentResponseExperiment(
            dataset_name=dataset_name,
            genotype=genotype,
            environment=environment,
            phenotype=phenotype,
        )
        is_od = phenotype.measurement_type is MeasurementType.optical_density
        out.append(
            (
                experiment,
                od_reference if is_od else rate_reference,
                {
                    "table": phenotype.screen_id,
                    "key": key,
                    "strain": strain,
                    "measurement_type": phenotype.measurement_type.value,
                    "value": phenotype.environment_response,
                    "sd": phenotype.environment_response_uncertainty,
                },
            )
        )

    pooled = build_genotype(WILD_TYPE_LABEL)
    for row in release.conditions:
        add(
            pooled,
            build_environment(CONDITIONS_BY_LABEL[row.label]),
            growth_phenotype(
                row.growth_rate,
                row.growth_rate_sd,
                SHEET_EV2,
                n_samples=N_REPORTER_STRAINS,
                source=EV2,
            ),
            row.label,
            WILD_TYPE_LABEL,
        )
    for stress in release.stress_conditions:
        add(
            pooled,
            build_environment(STRESS_BY_LABEL[stress.label]),
            growth_phenotype(
                stress.growth_rate,
                stress.growth_rate_sd,
                SHEET_STRESS,
                n_samples=N_REPORTER_STRAINS,
            ),
            stress.label,
            WILD_TYPE_LABEL,
        )
    for series_row in release.camp:
        environment = build_environment(camp_condition(float(series_row.key)))
        for strain, (mean, sd) in series_row.growth.items():
            add(
                build_genotype(strain),
                environment,
                growth_phenotype(mean, sd, SHEET_CAMP, n_samples=N_CRP_SHEET_STRAINS),
                series_row.key,
                strain,
            )
    for series_row in release.crp_carbon:
        mean, sd = series_row.growth[CRP_LABEL]
        add(
            build_genotype(CRP_LABEL),
            build_environment(CONDITIONS_BY_LABEL[series_row.key]),
            growth_phenotype(mean, sd, SHEET_CRP_CARBON, n_samples=N_CRP_SHEET_STRAINS),
            series_row.key,
            CRP_LABEL,
        )
    plain = build_genotype(WILD_TYPE_LABEL, reporter=False)
    for condition, rate in zip(metabolites.conditions, metabolites.growth_rates):
        add(
            plain,
            build_environment(METABOLOMICS_BY_LABEL[condition]),
            growth_phenotype(
                rate,
                None,
                f"{SHEET_ABSOLUTE}|{condition}",
                n_samples=None,
                units=METABOLOMICS_GROWTH_UNITS,
                source=EV6,
            ),
            condition,
            WILD_TYPE_LABEL,
        )
    for hour, (od, od_sd), (rate, rate_sd) in zip(
        series.hours, series.od, series.growth
    ):
        environment = diauxic_environment(hour)
        add(
            pooled,
            environment,
            growth_phenotype(
                rate, rate_sd, SHEET_DIAUXIC, n_samples=N_REPORTER_STRAINS, source=EV5
            ),
            repr(hour),
            WILD_TYPE_LABEL,
        )
        add(
            pooled,
            environment,
            growth_phenotype(
                od,
                od_sd,
                SHEET_DIAUXIC,
                n_samples=N_REPORTER_STRAINS,
                measurement_type=MeasurementType.optical_density,
                units=OD_UNITS,
                source=EV5,
            ),
            repr(hour),
            WILD_TYPE_LABEL,
        )
    return out


# --------------------------------------------------------------------------- #
# Raw mirror
# --------------------------------------------------------------------------- #
def raw_mirror_dir(data_root: str | None = None) -> Path:
    """``$DATA_ROOT/torchcell-raw/<citation key>``."""
    return Path(data_root or os.environ["DATA_ROOT"]) / RAW_DIR_REL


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


def link_raw_files(raw_dir: str, names: Sequence[str]) -> None:
    """Link ``names`` from the raw mirror into ``raw_dir`` after checking each pin."""
    data_root = os.environ["DATA_ROOT"]
    manifest = load_manifest(data_root)
    os.makedirs(raw_dir, exist_ok=True)
    for name in names:
        relpath = f"si/{name}"
        check_manifest_pin(
            relpath, manifest_sha256(manifest, relpath), DATA_SHA256[name]
        )
        source = raw_mirror_dir(data_root) / relpath
        if not source.exists():
            raise RuntimeError(f"required raw artifact missing from mirror: {source}")
        link_verified(source, osp.join(raw_dir, name), DATA_SHA256[name])


def _pins(names: Sequence[str]) -> dict[str, str]:
    return {name: DATA_SHA256[name] for name in names}


def write_store(dataset: ExperimentDataset, records: Iterable[Record]) -> int:
    """Write ``records`` to the dataset's LMDB and its ``records.csv`` ledger."""
    import pandas as pd

    os.makedirs(dataset.preprocess_dir, exist_ok=True)
    os.makedirs(dataset.processed_dir, exist_ok=True)
    env, interned = dataset._open_write_lmdb(osp.join(dataset.processed_dir, "lmdb"))
    ledger: list[dict[str, Any]] = []
    index = 0
    with env.begin(write=True) as txn, interned.begin(write=True) as itxn:
        for experiment, reference, row in records:
            txn.put(
                f"{index}".encode(),
                dataset._intern_record(experiment, reference, PUBLICATION, itxn),
            )
            ledger.append(row)
            index += 1
    env.close()
    interned.close()
    out = Path(dataset.preprocess_dir)
    pd.DataFrame(ledger).to_csv(out / "records.csv", index=False)
    (out / "sourced_values.json").write_text(
        json.dumps(
            {k: v.model_dump(mode="json") for k, v in SOURCED_VALUES.items()}, indent=2
        )
    )
    return index


def _write_ledger(dataset: ExperimentDataset, ledger: Mapping[str, Any]) -> None:
    path = Path(dataset.preprocess_dir) / "dropped_records.json"
    path.write_text(json.dumps({"dataset": dataset.name, **ledger}, indent=2))


def _expect(what: str, found: int, expected: int) -> None:
    if found != expected:
        raise RuntimeError(f"{what}: {found}, the module states {expected}")


class _Common:
    """What the four stores share: no annotation is read and records are built inline."""

    REFERENCE_STRAIN: ClassVar[EcoliK12StrainName] = REFERENCE_STRAIN
    RAW_FILES: ClassVar[tuple[str, ...]] = ()

    @property
    def raw_file_names(self) -> list[str]:
        """The consumed workbooks, linked from the raw mirror."""
        return list(self.RAW_FILES)

    def preprocess_raw(self, df: Any, preprocess: dict[str, Any] | None = None) -> Any:
        """Preprocessing is handled inside process() for this dataset."""
        return df

    def create_experiment(self) -> None:
        """Experiment construction is handled inline in process() for this dataset."""
        raise NotImplementedError


# --------------------------------------------------------------------------- #
# The datasets
# --------------------------------------------------------------------------- #
@register_dataset
class PromoterActivityKochanowski2017Dataset(_Common, ExperimentDataset):
    """Promoter activity of 64 reporters: steady state, stress, Crp and diauxic shift."""

    organism = Organism.ecoli

    RAW_FILES: ClassVar[tuple[str, ...]] = (EV1, EV2, EV3, EV5)

    def __init__(
        self,
        root: str = PROMOTER_ROOT_REL,
        io_workers: int = 0,
        transform: Callable[..., Any] | None = None,
        pre_transform: Callable[..., Any] | None = None,
        **kwargs: Any,
    ) -> None:
        """Initialize; the loader reads no annotation."""
        super().__init__(root, io_workers, transform, pre_transform, **kwargs)

    @property
    def experiment_class(self) -> type[Experiment]:
        """Experiment schema class produced by this dataset."""
        return PromoterActivityExperiment

    @property
    def reference_class(self) -> type[ExperimentReference]:
        """Experiment-reference schema class produced by this dataset."""
        return PromoterActivityExperimentReference

    def download(self) -> None:
        """Link the mirrored workbooks into ``raw/`` after checking manifest and sha256."""
        link_raw_files(self.raw_dir, self.RAW_FILES)

    @post_process
    def process(self) -> None:
        """Build one record per released promoter activity."""
        verify_raw_files(self.raw_dir, _pins(self.RAW_FILES))
        release = read_release(self.raw_dir)
        records = promoter_records(release, self.name)
        count = write_store(self, records)
        by_table: dict[str, int] = {}
        for _, _, row in records:
            by_table[row["table"]] = by_table.get(row["table"], 0) + 1
        _expect("promoters", len(release.steady.promoters), EXPECTED_PROMOTERS)
        _expect("promoter-activity records", count, EXPECTED_PROMOTER_RECORDS)
        _write_ledger(
            self,
            {
                "released_activity_values": count,
                "kept_records": count,
                "records_by_table": by_table,
                "identity_checks": release.checks,
                "error_model": release.error_model.model_dump(),
                "stored_error_model_sd_cells": release.checks[
                    "error_model_cells_steady"
                ]
                + release.checks["error_model_cells_stress"],
                "not_stored": {
                    "normalized_cells": release.checks["normalization_cells"],
                    "wild_type_reprint_cells": release.checks[
                        "wild_type_reprint_cells"
                    ],
                    "rule": "exactly derivable from stored values, re-derived at build",
                },
                "table_ev1_promoters": len(release.promoters),
                "table_ev1_promoters_without_a_released_value": len(release.promoters)
                - len(release.steady.promoters),
            },
        )
        log.info("Kochanowski 2017 promoter activity: %d records", count)


class _MetaboliteBase(_Common):
    """The two Table EV6 stores differ in the sheet and the metabolites they hold."""

    RAW_FILES: ClassVar[tuple[str, ...]] = (EV6,)
    #: Every record is the unedited wild type.
    has_gene_perturbations: ClassVar[bool] = False

    @property
    def experiment_class(self) -> type[Experiment]:
        """Experiment schema class produced by this dataset."""
        return MetaboliteExperiment

    @property
    def reference_class(self) -> type[ExperimentReference]:
        """Experiment-reference schema class produced by this dataset."""
        return MetaboliteExperimentReference


@register_dataset
class MetaboliteKochanowski2017Dataset(_MetaboliteBase, ExperimentDataset):
    """Absolute intracellular concentrations (mM) of 35 metabolites in 23 conditions."""

    organism = Organism.ecoli

    def __init__(
        self,
        root: str = METABOLITE_ROOT_REL,
        io_workers: int = 0,
        transform: Callable[..., Any] | None = None,
        pre_transform: Callable[..., Any] | None = None,
        **kwargs: Any,
    ) -> None:
        """Initialize; the loader reads no annotation."""
        super().__init__(root, io_workers, transform, pre_transform, **kwargs)

    def download(self) -> None:
        """Link the mirrored workbook into ``raw/`` after checking manifest and sha256."""
        link_raw_files(self.raw_dir, self.RAW_FILES)

    @post_process
    def process(self) -> None:
        """Build one record per condition from Table EV6-1."""
        verify_raw_files(self.raw_dir, _pins(self.RAW_FILES))
        path = osp.join(self.raw_dir, EV6)
        absolute = read_metabolites(path, SHEET_ABSOLUTE)
        relative = read_metabolites(path, SHEET_RELATIVE)
        derived = check_relative_levels(absolute, relative)
        quantified = absolute_metabolites(absolute)
        records = metabolite_records(
            absolute, quantified, ABSOLUTE_MEASUREMENT, self.name
        )
        count = write_store(self, records)
        values = sum(row["n_metabolites"] for _, _, row in records)
        _expect("metabolite records", count, EXPECTED_METABOLITE_RECORDS)
        _expect("absolute concentrations", values, EXPECTED_ABSOLUTE_VALUES)
        _write_ledger(
            self,
            {
                "kept_records": count,
                "kept_values": values,
                "metabolites": list(quantified),
                "withheld_cells": len(quantified) * count - values,
                "not_stored": {
                    "relative_cells_derivable": derived,
                    "rule": "Table EV6-2 is Table EV6-1 over its M9 glucose column",
                },
            },
        )
        log.info("Kochanowski 2017 absolute metabolites: %d records", count)


@register_dataset
class MetaboliteRelativeKochanowski2017Dataset(_MetaboliteBase, ExperimentDataset):
    """Levels relative to M9 glucose of the 12 metabolites with no absolute value."""

    organism = Organism.ecoli

    def __init__(
        self,
        root: str = METABOLITE_RELATIVE_ROOT_REL,
        io_workers: int = 0,
        transform: Callable[..., Any] | None = None,
        pre_transform: Callable[..., Any] | None = None,
        **kwargs: Any,
    ) -> None:
        """Initialize; the loader reads no annotation."""
        super().__init__(root, io_workers, transform, pre_transform, **kwargs)

    def download(self) -> None:
        """Link the mirrored workbook into ``raw/`` after checking manifest and sha256."""
        link_raw_files(self.raw_dir, self.RAW_FILES)

    @post_process
    def process(self) -> None:
        """Build one record per condition from Table EV6-2."""
        verify_raw_files(self.raw_dir, _pins(self.RAW_FILES))
        path = osp.join(self.raw_dir, EV6)
        absolute = read_metabolites(path, SHEET_ABSOLUTE)
        relative = read_metabolites(path, SHEET_RELATIVE)
        check_relative_levels(absolute, relative)
        quantified = set(absolute_metabolites(absolute))
        only_relative = tuple(m for m in relative.metabolites if m not in quantified)
        records = metabolite_records(
            relative, only_relative, RELATIVE_MEASUREMENT, self.name
        )
        count = write_store(self, records)
        values = sum(row["n_metabolites"] for _, _, row in records)
        _expect("metabolite records", count, EXPECTED_METABOLITE_RECORDS)
        _expect("relative levels", values, EXPECTED_RELATIVE_VALUES)
        _write_ledger(
            self,
            {
                "kept_records": count,
                "kept_values": values,
                "metabolites": list(only_relative),
                "withheld_cells": len(only_relative) * count - values,
            },
        )
        log.info("Kochanowski 2017 relative metabolites: %d records", count)


@register_dataset
class GrowthRateKochanowski2017Dataset(_Common, ExperimentDataset):
    """Every released growth rate, and the OD600 of the diauxic shift."""

    organism = Organism.ecoli

    RAW_FILES: ClassVar[tuple[str, ...]] = (EV1, EV2, EV3, EV5, EV6)

    def __init__(
        self,
        root: str = GROWTH_ROOT_REL,
        io_workers: int = 0,
        transform: Callable[..., Any] | None = None,
        pre_transform: Callable[..., Any] | None = None,
        **kwargs: Any,
    ) -> None:
        """Initialize; the loader reads no annotation."""
        super().__init__(root, io_workers, transform, pre_transform, **kwargs)

    @property
    def experiment_class(self) -> type[Experiment]:
        """Experiment schema class produced by this dataset."""
        return EnvironmentResponseExperiment

    @property
    def reference_class(self) -> type[ExperimentReference]:
        """Experiment-reference schema class produced by this dataset."""
        return EnvironmentResponseExperimentReference

    def download(self) -> None:
        """Link the mirrored workbooks into ``raw/`` after checking manifest and sha256."""
        link_raw_files(self.raw_dir, self.RAW_FILES)

    @post_process
    def process(self) -> None:
        """Build one record per released growth rate or OD600."""
        verify_raw_files(self.raw_dir, _pins(self.RAW_FILES))
        release = read_release(self.raw_dir)
        metabolites = read_metabolites(osp.join(self.raw_dir, EV6), SHEET_ABSOLUTE)
        records = growth_records(release, metabolites, self.name)
        count = write_store(self, records)
        by_table: dict[str, int] = {}
        for _, _, row in records:
            table = str(row["table"]).split("|")[0]
            by_table[table] = by_table.get(table, 0) + 1
        _expect("growth records", count, EXPECTED_GROWTH_RECORDS)
        _write_ledger(
            self,
            {
                "kept_records": count,
                "records_by_table": by_table,
                "identity_checks": release.checks,
                "not_stored": {
                    "wild_type_growth_reprint_cells": len(release.crp_carbon),
                    "rule": "Table EV3-6's wild-type growth rates are Table EV2's",
                },
            },
        )
        log.info("Kochanowski 2017 growth: %d records", count)


def verify_build(
    dataset_root: str, *, data_root: str | None = None
) -> VerificationReport:
    """L0-L4 for whichever Kochanowski 2017 store ``dataset_root`` is, by its basename.

    ``build_dataset_lmdb --verify`` resolves all four stores to this entry point by
    module. The promoter-activity store runs the streaming promoter-activity gate with
    the host's own gene universe; the two metabolite stores and the growth-rate store
    run their registered family entries in :mod:`torchcell.verification.runners`. A
    root that is none of the four is refused before any record is read.
    """
    from torchcell.verification import runners
    from torchcell.verification.promoter_activity import (
        verify_promoter_activity_dataset_streaming,
    )

    name = osp.basename(osp.normpath(dataset_root))
    base = data_root or os.environ["DATA_ROOT"]
    if name == osp.basename(PROMOTER_ROOT_REL):
        abs_root = osp.join(base, PROMOTER_ROOT_REL)
        first = next(iter(runners.stream_records(abs_root)))
        genome = runners._genome_for_reference(
            first["reference"]["genome_reference"], base
        )
        return verify_promoter_activity_dataset_streaming(
            lambda: runners.stream_records(abs_root),
            dataset_name=PromoterActivityKochanowski2017Dataset.__name__,
            provenance=_source(EV2),
            expected_count=EXPECTED_PROMOTER_RECORDS,
            resolve_gene_name=genome.resolve_gene_name,
            # The release is background-subtracted: negative activities are released.
            minimum=None,
            # The diauxic time course is read against its own first time point.
            reference_at_same_time=False,
        )
    if name in (
        osp.basename(METABOLITE_ROOT_REL),
        osp.basename(METABOLITE_RELATIVE_ROOT_REL),
    ):
        return runners.verify_metabolite_entry(name, base)
    if name == osp.basename(GROWTH_ROOT_REL):
        return runners.verify_environment_response_entry(name, base)
    raise ValueError(f"{dataset_root}: not a Kochanowski 2017 store")


DATASETS: dict[str, type[ExperimentDataset]] = {
    "promoter_activity": PromoterActivityKochanowski2017Dataset,
    "metabolite": MetaboliteKochanowski2017Dataset,
    "metabolite_relative": MetaboliteRelativeKochanowski2017Dataset,
    "growth_rate": GrowthRateKochanowski2017Dataset,
}
ROOTS: dict[str, str] = {
    "promoter_activity": PROMOTER_ROOT_REL,
    "metabolite": METABOLITE_ROOT_REL,
    "metabolite_relative": METABOLITE_RELATIVE_ROOT_REL,
    "growth_rate": GROWTH_ROOT_REL,
}


def main(argv: list[str] | None = None) -> int:
    """CLI: build one of the four dev-tree stores."""
    from dotenv import load_dotenv

    parser = argparse.ArgumentParser(
        prog="python -m torchcell.datasets.ecoli.kochanowski2017"
    )
    parser.add_argument("store", choices=sorted(DATASETS))
    parser.add_argument("--root", default=None, help="relative to DATA_ROOT")
    args = parser.parse_args(argv)
    load_dotenv()
    root = osp.join(os.environ["DATA_ROOT"], args.root or ROOTS[args.store])
    dataset = DATASETS[args.store](root=root)
    print(f"len = {len(dataset)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
