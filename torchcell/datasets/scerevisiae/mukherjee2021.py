# torchcell/datasets/scerevisiae/mukherjee2021
# [[torchcell.datasets.scerevisiae.mukherjee2021]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/datasets/scerevisiae/mukherjee2021
# Test file: tests/torchcell/datasets/scerevisiae/test_mukherjee2021.py
"""Mukherjee 2021: a CRISPRi screen of essential genes on acetic acid, per colony.

Mukherjee V, Lind U, St. Onge RP, Blomberg A, Nygard Y. 2021. "A CRISPR Interference
Screen of Essential Genes Reveals that Proteasome Regulation Dictates Acetic Acid
Tolerance in Saccharomyces cerevisiae". mSystems 6:e00418-21,
doi:10.1128/msystems.00418-21 (citation key ``mukherjeeCRISPRInterferenceScreen2021``).

THE SCREEN. The 9,078-strain CRISPRi library of Smith et al. 2017 (integrated dCas9-Mxi1,
one ATc-inducible gRNA per strain, 20 strains carrying a gRNA nonhomologous to the
genome) was pinned 384 strains x 3 adjacent replicates per 1,536 array, every fourth
position filled with the spatial control strain Ctrl_CC23, onto solid YNB (basal) and
solid YNB + 150 mM acetic acid, both with 7.5 ug/mL ATc, 0.03% DMSO, pH 4.5, at 30 C,
imaged every 20 min for 96 h by Scan-o-matic. The whole process was run twice (two
rounds), so a strain has 6 colonies per condition.

SOURCE. The authors' GitHub repository (``BIG_DATA/Data1.xlsx`` to ``Data5.xlsx``),
mirrored with retrieval records under ``$DATA_ROOT/torchcell-raw/<citation key>/data/``.
``Data1.xlsx`` (sheet ``Raw_data_scan_o_matic``) is the per-colony release: 73,728 rows =
24 source plates x 2 rounds x 1,536 positions, each row one array position carrying the
colony pinned there on the basal plate and the colony pinned there on the acetic acid
plate, each with an absolute generation time (h), an absolute yield (cells) and their
spatially normalized log2 values (LSC GT, LSC Yield).

RECORD = one colony in one condition (``replicate_id`` =
``<gRNA_name>/<Round_ID>/<SOURCEPLATEID>/<Location_1536>``, ``screen_id`` = the
released ``Round_ID``). The basal and the acetic acid colony of one position share the
``replicate_id`` and differ in environment, so the authors' pairing survives. Four
stores, one released quantity each (De Chiara 2022's one-trait-per-store shape):

- ``GenerationTimeMukherjee2021Dataset``: ``CTRL_GT_ABS`` / ``AA_GT_ABS``,
  ``MeasurementType.growth_rate`` in h.
- ``CellYieldMukherjee2021Dataset``: ``CTRL_Y_ABS`` / ``AA_Y_ABS``,
  ``MeasurementType.cell_yield`` in cells.
- ``LscGenerationTimeMukherjee2021Dataset``: ``CTRL_GT_NORM`` / ``AA_GT_NORM``,
  ``MeasurementType.log2_ratio`` against the spatial control.
- ``LscCellYieldMukherjee2021Dataset``: ``CTRL_Y_NORM`` / ``AA_Y_NORM``, the same for
  the yield.

Three more stores hold the liquid validation of ``Data5.xlsx``: 183 strains (176
CRISPRi + 7 controls) in 190 Bioscreen wells, every independent culture (basal R1-R6,
150 mM R1-R3, 125 mM R4-R6), one store per quantity PRECOG extracted from the
culture's calibrated OD600 curve:

- ``BioscreenGenerationTimeMukherjee2021Dataset``: ``*_GT_R*``,
  ``MeasurementType.growth_rate`` in h.
- ``BioscreenLagTimeMukherjee2021Dataset``: ``*_Lag_R*``, ``MeasurementType.lag_time``
  (the release prints no time unit for the lag: a typed gap on ``units``).
- ``BioscreenYieldMukherjee2021Dataset``: ``*_Yield_R*``,
  ``MeasurementType.optical_density_yield`` on the calibrated OD600 scale.

``lag_time`` and ``optical_density_yield`` are additive ``MeasurementType`` members
(SchemaChangeRecord ``mukherjee2021-lag-time-and-optical-density-yield``): a lag is a
time, not a rate, and a PRECOG yield is a curve parameter in OD units, which neither
``cell_yield`` (cells) nor ``optical_density`` (one end-point absorbance) names. A
culture's three records share ``<gRNA_name>/<Container Name>/`` and differ in the
released column name that ends the ``replicate_id``.

GENOTYPE, AS RELEASED. A targeting strain is one guide on its released ``GENE`` cell. The
placed leaf ``CrisprInterferencePerturbation`` is used only when the release's three
identifiers of the strain agree: the ``GENE`` cell has the S288C systematic form, the
gRNA name's target prefix (``<target>-<TRg|NRg>-<n>``) is that cell, and the ``Seq`` cell
is a 20-nt ACGT spacer. Every other strain (gene symbols, the 55 guides whose ``GENE``
cell drops the ``-A``/``-B`` suffix their gRNA name carries, e.g. ``YHR050W`` for
``YHR050W-A-TRg-15``, and the 28 guides whose released ``Seq`` cell is one letter) goes
on ``ReleasedIdentifierPerturbation`` with ``strain_label`` = the gRNA name, so two
guides the spacer cannot tell apart stay two strains. No genome is consulted and no cell
is renamed. The construct is ``dCas9-Mxi1`` with the released spacer, ``n_guides=1``.

CONTROLS ARE RECORDS. The 20 nonhomologous-guide strains (``Control.gRNA`` = 1, GENE
``Ctrl_<n>``) and the 18,432 spatial-control colonies (``SP_Ctrl_CC23``) perturb no gene,
so their genotype is empty (the Rapp 2026 precedent for a guide with no genomic target);
the guide name stays in the ``replicate_id``.

REFERENCE. The spatial control strain Ctrl_CC23 in the record's own environment. For the
LSC stores its value is 0 by construction (the colony relative to the spatial control
on a log2 scale; the released LSC of the 18,432 spatial-control colonies is exactly 0
in all but 21, 16, 58 and 15 cells of CTRL_GT, AA_GT, CTRL_Y and AA_Y_NORM, measured
2026.11.30). For the absolute stores the release states no summary of the control, so ``environment_response`` is a
typed gap; the control's colonies are themselves records.

NOT STORED, WITH THE REASON (``preprocess/dropped_records.json``):

- the 822 positions whose ``gRNA_name`` is blank (no strain named, 137 source wells x 6),
  1,644 cells per store, with the values the few of them carry listed;
- blank value cells of named positions (a colony that gave no curve);
- ``LPI_GT`` / ``LPI_Y``: exactly ``AA_*_NORM - CTRL_*_NORM`` of the same row (checked
  on every build), so the pair of LSC records sharing a ``replicate_id`` carries it;
- ``Data2.xlsx`` replicate columns: the Data1 LSC values less the median over all 1,536
  positions of their plate, round and condition (the paper's plate-wise batch
  correction), identical for every strain but IMP2-TRg-6, whose two library positions
  Data2 merges into one row; its means, SDs, medians and test statistics summarize the
  stored replicates;
- ``Data3.xlsx`` / ``Data4.xlsx``: the authors' gene-level tolerant / sensitive lists;
- ``Data5.xlsx`` ``CTRL_GT_Mean_all`` / ``LPI_GT_Mean_all``: Data2 columns repeated.

ENVIRONMENT. ``MUKHERJEE_YNB_AGAR`` (the paper's recipe, a loader-local medium on base
``SC`` as De Chiara's identical Formedium CSM recipe is) for the screen, its liquid form
for the Bioscreen; ATc with its DMSO vehicle fraction; pH 4.5 as a ``PhysicalFactor``
edit; acetic acid at 150 mM (or 125 mM in the Bioscreen). Background strain BY4742 is
not stated by Mukherjee (it defers to Smith 2017, not mirrored); it is sourced from
Mormino 2022, which screened the same 9,078-strain library.
"""

from __future__ import annotations

import logging
import math
import os
import os.path as osp
import re
from collections import Counter
from collections.abc import Callable, Iterator
from enum import StrEnum
from pathlib import Path
from typing import Any, ClassVar, NamedTuple

import pandas as pd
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
from torchcell.datamodels.schema import (
    AssayType,
    ComponentDefinition,
    Compound,
    Concentration,
    ConcentrationUnit,
    CrisprConstruct,
    CrisprInterferencePerturbation,
    Environment,
    EnvironmentPerturbationType,
    EnvironmentPhysicalPerturbation,
    EnvironmentResponseExperiment,
    EnvironmentResponseExperimentReference,
    EnvironmentResponsePhenotype,
    Experiment,
    ExperimentReference,
    Genotype,
    MeasurementType,
    Media,
    MediaComponent,
    MediaComponentRole,
    PhysicalFactor,
    Publication,
    ReferenceGenome,
    ReleasedIdentifierPerturbation,
    ReleasedKind,
    SampleUnit,
    SmallMoleculePerturbation,
    Solvent,
    Temperature,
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

DOI = "10.1128/msystems.00418-21"
CITATION_KEY = "mukherjeeCRISPRInterferenceScreen2021"
RAW_DIR_REL = f"torchcell-raw/{CITATION_KEY}"
REPOSITORY_URL = "https://github.com/mukherjeevaskar267/CRISPRi_Screening_AceticAcid/tree/main/BIG_DATA"

#: The per-colony Scan-o-matic release (73,728 rows).
DATA1_FILENAME = "Data1.xlsx"
DATA1_REL = f"data/{DATA1_FILENAME}"
DATA1_SHA256 = "429218b695f3c4c718b6738f540a369c5d9930c97d0f0dc354b138d88a7090a9"
DATA1_SHEET = "Raw_data_scan_o_matic"
#: The Bioscreen liquid validation (200 wells).
DATA5_FILENAME = "Data5.xlsx"
DATA5_REL = f"data/{DATA5_FILENAME}"
DATA5_SHA256 = "6c5486e90932c2239df2dcb3ee66b7835351775bed99b81affdfde59d4b4bbf7"
DATA5_SHEET = "Raw data_validation"

#: The paper in the literature mirror: the publisher PDF (its pdftotext text layer is
#: what the PDF quotes below are verbatim substrings of) and the MinerU OCR.
PAPER_PDF = "paper.pdf"
PAPER_PDF_SHA256 = "014618a3ea4470d24698fa0e3ab2ee9a54f493e250392c626502efcfe68db686"
PAPER_MD = "paper.md"
PAPER_MD_SHA256 = "a1b8fcc13a6182844dac8ea7a6d259018fd90aa438d2b6ff57a21372db8a5e48"
#: Mormino 2022 screened the same 9,078-strain library and names its background.
MORMINO_KEY = "morminoIdentificationAceticAcid2022"
MORMINO_MD_SHA256 = "f5d38e486148527bfba9dc9e40a9eb06ba051766aeca3e8ff67663551bf043c3"
#: Zackrisson 2016 (Mukherjee ref. 20) is the Scan-o-matic method paper.
ZACKRISSON_KEY = "zackrissonScanomaticHighResolutionMicrobial2016"
ZACKRISSON_MD_SHA256 = (
    "4dc6fecc7e422221b95772827e47ade65b055dfb8c4bc9e690945cdd77feac12"
)

_PDF = Provenance(
    source_uri=PAPER_PDF,
    citation_key=CITATION_KEY,
    sha256=PAPER_PDF_SHA256,
    method="pdftotext (poppler 21.01) text layer of the publisher PDF, no -layout",
    page="Materials and Methods",
)
_OCR = Provenance(
    source_uri=PAPER_MD,
    citation_key=CITATION_KEY,
    sha256=PAPER_MD_SHA256,
    method="MinerU OCR of the publisher PDF (torchcell-library mirror)",
    page="Results, 'CRISPRi-based gene repression' (paper.md line 62)",
)
_DATA1_README = Provenance(
    source_uri=DATA1_REL,
    citation_key=CITATION_KEY,
    sha256=DATA1_SHA256,
    method="openpyxl cell text",
    page="Data1.xlsx, sheet 'README'",
)
_DATA5_README = Provenance(
    source_uri=DATA5_REL,
    citation_key=CITATION_KEY,
    sha256=DATA5_SHA256,
    method="openpyxl cell text",
    page="Data5.xlsx, sheet 'README'",
)
_MORMINO = Provenance(
    source_uri=PAPER_MD,
    citation_key=MORMINO_KEY,
    sha256=MORMINO_MD_SHA256,
    method="MinerU OCR of the publisher PDF (torchcell-library mirror)",
    page="Methods, 'Strains and plasmids'",
)
_ZACKRISSON = Provenance(
    source_uri=PAPER_MD,
    citation_key=ZACKRISSON_KEY,
    sha256=ZACKRISSON_MD_SHA256,
    method="MinerU OCR of the publisher PDF (torchcell-library mirror)",
    page="Results, colony population size calibration",
)


def _sv(
    value: Any, provenance: Provenance, quote: str, note: str | None = None
) -> SourcedValue:
    """Bind a value to a verbatim quote of a sha256-pinned source."""
    return SourcedValue(value=value, provenance=provenance, quote=quote, note=note)


SOURCED_VALUES: dict[str, SourcedValue] = {
    "library": _sv(
        "9,078 CRISPRi strains",
        _PDF,
        "used in this study contains 9,078 strains, each of",
    ),
    "effector": _sv(
        "dCas9-Mxi1", _PDF, "which has an integrated dCas9-Mxi1 repressor (14)."
    ),
    "one_guide_per_strain": _sv(
        1,
        _PDF,
        "Each strain in this library expresses a unique gRNA that, in",
        note="CrisprConstruct.n_guides: one strain carries one guide",
    ),
    "control_guides": _sv(
        "20 strains with a nonhomologous gRNA, stored with an empty genotype",
        _PDF,
        "strains in the CRISPRi library have gRNAs that are nonhomologous to the S. "
        "cerevisiae genome and function as control strains (Fig. S6B).",
    ),
    "control_flag": _sv(
        "Control.gRNA = 1 marks a nonhomologous guide",
        _DATA1_README,
        "1 when the gRNA is non-homologous to S. cerevisiae genome. Else, 0",
    ),
    "spatial_control": _sv(
        "SP_Ctrl_CC23 = the spatial control strain Ctrl_CC23 on every fourth position",
        _PDF,
        "the control strain Ctrl_CC23 was used as the spatial control strain.",
    ),
    "spatial_control_readme": _sv(
        "the spatial control normalizes the other strains",
        _DATA1_README,
        "A control strain (in this case one of the CRISPRi strains with a sgRNA "
        "nonhomologous to S. cerevisiae i.e. CC23 or Ctrl_23) was printed on rest of "
        "the 384 locations throughout the plate.",
    ),
    "background_strain": _sv(
        "BY4742",
        _MORMINO,
        "Te CRISPRi strain library (derived from BY4742) screened originally contained "
        "9,078",
        note="Mukherjee states no background and defers to Smith et al. 2017 (ref. 12, "
        "not mirrored); Mormino 2022 screened the same 9,078-strain library",
    ),
    "inducer": _sv(
        "anhydrotetracycline", _PDF, "inducing agent anhydrotetracycline (ATc)."
    ),
    "screen_media": _sv(
        "solid YNB (basal) and solid YNB + 150 mM acetic acid, ATc 7.5 ug/mL",
        _PDF,
        "strains in the library were evaluated under basal conditions, i.e., solid YNB "
        "medium and solid YNB medium supplemented with 150 mM acetic acid. ATc (7.5 m "
        "g/ml, as determined by the qualitative spot",
        note="'m g/ml' is the text layer's rendering of ug/mL",
    ),
    "atc_both_media": _sv(
        "ATc in both media",
        _PDF,
        "assay) was added to both media to induce gRNA expression.",
    ),
    "atc_stock": _sv(
        "ATc stock 25 mg/mL in DMSO",
        _PDF,
        "A stock solution (25 mg/ml in dimethyl sulfoxide [DMSO]) was used",
        note="7.5 ug/mL from a 25 mg/mL stock is 0.03% DMSO and 2 ug/mL is 0.008%, "
        "the two fractions the paper states, so DMSO is the ATc vehicle",
    ),
    "screen_dmso_ph": _sv(
        "DMSO 0.03% (v/v); pH 4.5",
        _PDF,
        "concentration of DMSO in the growth medium was 0.03% (vol/vol), and the pH "
        "was\nadjusted to 4.5.",
        note="stated once after both media are described, so both the basal and the "
        "acetic acid medium carry it",
    ),
    "recipe_ynb": _sv(
        "YNB w/o amino acids and ammonium sulfate 1.7 g/L",
        _PDF,
        "YNB agar medium (1.7 g/liter yeast nitrogen",
    ),
    "recipe": _sv(
        "ammonium sulfate 5 g/L, CSM 0.79 g/L, glucose 20 g/L, agar 20 g/L",
        _PDF,
        "base without amino acids and ammonium sulfate [BD Difco], 5 g/liter ammonium "
        "sulfate, 0.79 g/liter complete supplement mixture with all amino acids and "
        "nucleotides [Formedium], 20 g/liter glucose, 20 g/liter",
    ),
    "recipe_buffer": _sv(
        "agar; succinic acid 10 g/L and sodium hydroxide 6 g/L",
        _PDF,
        "agar, and succinate buffer, i.e., succinic acid at 10 g/liter and sodium "
        "hydroxide at 6 g/liter) in the presence",
        note="the recipe is printed once, for the YNB agar of the ATc titration; the "
        "screen and the Bioscreen name the same 'YNB medium'",
    ),
    "screen_temperature": _sv(
        30.0, _PDF, "orientation and incubated at 30°C. The plates were imaged"
    ),
    "screen_duration": _sv(
        96.0,
        _PDF,
        "every 20 min for 96 h. Subsequently, image analysis by Scan-o-matic was "
        "performed, and a growth curve",
    ),
    "triplicate": _sv(
        "384 strains x 3 adjacent replicates per 1,536 array",
        _PDF,
        "purpose, 384 strains were pinned three times so that each had 3 adjacent "
        "replicates.",
    ),
    "replicates": _sv(
        "2 rounds x 3 colonies = 6 colonies per strain and condition",
        _PDF,
        "The whole experimental process was repeated twice to generate 6 experimental "
        "replicate measurements for each strain in both the medium with 150 mM acetic "
        "acid",
        note="one record per colony: n_samples = 1, screen_id = the released Round_ID",
    ),
    "absolute_and_normalized": _sv(
        "absolute and spatially normalized generation time per colony",
        _PDF,
        "was generated for each colony. Finally, absolute and spatially normalized "
        "generation times were",
    ),
    "generation_time_hours": _sv(
        "h",
        _OCR,
        "with a generation time of ${ > } 4 8 \\mathrm { ~ h ~ }$",
        note="the only unit the paper prints for a generation time; the Data1 README "
        "column text gives none",
    ),
    "yield_cells": _sv(
        "cells",
        _ZACKRISSON,
        "converted into actual cell number estimates based on a cell calibration "
        "function",
        note="Scan-o-matic (Mukherjee ref. 20) calibrates colony images to cell counts",
    ),
    "lsc": _sv(
        "LSC = log2 of the colony's value relative to the spatial control",
        _PDF,
        "after the spatial bias correction gives the population doubling time of a "
        "strain colony relative to the spatial control strain on a log2 scale (20).",
    ),
    "lpi": _sv(
        "LPI = LSC(acetic acid) - LSC(basal)",
        _PDF,
        "medium lacking acetic acid (basal.condition). The relative performance of a "
        "strain in the presence of acetic acid compared to the basal conditions was "
        "determined by subtracting LSC GT_basal.condition from",
    ),
    "batch_correction": _sv(
        "the corrected LSC subtracts the plate median",
        _PDF,
        "plate from the individual LSC GT values of the colonies growing on that plate;",
    ),
    "readme_gt_abs": _sv(
        "CTRL_GT_ABS", _DATA1_README, "Absolute Generation Time at Basal Condition"
    ),
    "readme_y_abs": _sv(
        "CTRL_Y_ABS", _DATA1_README, "Absolute Yield at Basal Condition"
    ),
    "readme_gt_norm": _sv(
        "CTRL_GT_NORM",
        _DATA1_README,
        "Normalized Generation Time (LSC GT) at Basal condition",
    ),
    "readme_y_norm": _sv(
        "CTRL_Y_NORM", _DATA1_README, "Normalized Yield (LSC Yield) at Basal condition"
    ),
    "bioscreen_strains": _sv(
        "176 CRISPRi strains + 7 control strains",
        _PDF,
        "VMA3, SEC62, and COG1 were included, making a total of 176 strains that were "
        "grown together with 7 control strains in liquid medium",
    ),
    "bioscreen_media": _sv(
        "liquid YNB, and liquid YNB + 125 or 150 mM acetic acid",
        _PDF,
        "liquid YNB medium supplemented with 125 or 150 mM acetic acid. For each "
        "strain, 3 independent",
    ),
    "bioscreen_independent": _sv(
        "one record per independent culture",
        _PDF,
        "for 40 h at 220 rpm. This plate was used as the preculture, and separate "
        "precultures were prepared",
    ),
    "bioscreen_atc": _sv(
        2.0,
        _PDF,
        "replicates were included for each growth condition. Two micrograms per "
        "milliliter of ATc was added",
    ),
    "bioscreen_dmso_ph": _sv(
        "DMSO 0.008% (v/v); pH 4.5",
        _PDF,
        "was 0.008% (vol/vol), and the pH was adjusted to 4.5. The experimental method "
        "and subsequent phenotype extraction were the same as those for the ATc "
        "titration experiment, except that the strains",
    ),
    "bioscreen_duration": _sv(
        96.0,
        _PDF,
        "were grown for 96 h. Similar to the Scan-o-matic analysis, all downstream "
        "analysis was performed",
    ),
    "bioscreen_temperature": _sv(
        30.0,
        _PDF,
        "were estimated using PRECOG software (65). All growth experiments were "
        "performed at 30°C.",
    ),
    "bioscreen_aerobic": _sv(
        "aerobic",
        _PDF,
        "approximately 0.1. In order to avoid an uneven oxygen distribution, the "
        "plastic cover of the Bioscreen",
        note="the next line: the cover was replaced by a membrane 'permeable to "
        "oxygen', and the strains 'were grown with continuous shaking'; the Bioscreen "
        "validation repeats this method",
    ),
    "readme_bioscreen_gt": _sv(
        "Ctrl_GT_R1",
        _DATA5_README,
        "Absolute Generation time at Basal condition Replica 1",
    ),
    "readme_bioscreen_lag": _sv(
        "Ctrl_Lag_R1", _DATA5_README, "Absolute Lag at Basal condition Replica 1"
    ),
    "bioscreen_extraction": _sv(
        "PRECOG growth lag, generation time and growth yield from calibrated OD600",
        _PDF,
        "actual OD600 values and smoothed before the growth lag, generation time, and "
        "growth yield were estimated using PRECOG software (65).",
        note="printed for the ATc titration; the Bioscreen validation states its "
        "'phenotype extraction' was the same (bioscreen_dmso_ph quote). The yield is "
        "therefore on the calibrated OD600 scale; no unit is printed for the lag",
    ),
    "readme_bioscreen_yield": _sv(
        "Ctrl_Yield_R1", _DATA5_README, "Absolute Yield at Basal condition Replica 1"
    ),
}


# --------------------------------------------------------------------------- #
# Media: the paper's YNB recipe, solid (screen) and liquid (Bioscreen)
# --------------------------------------------------------------------------- #
_GL = ConcentrationUnit.g_per_l


def _ingredient(
    name: str,
    role: MediaComponentRole,
    grams_per_liter: float,
    sourced: SourcedValue,
    *,
    mixture: bool = False,
) -> MediaComponent:
    """One stated ingredient: a resolved compound, or a deferred-composition mixture."""
    concentration = Concentration(value=grams_per_liter, unit=_GL)
    if mixture:
        return MediaComponent(
            compound=Compound(name=name),
            role=role,
            concentration=concentration,
            definition=ComponentDefinition.composition_deferred,
            provenance=[sourced],
        )
    return MediaComponent(
        compound=resolved_compound(name),
        role=role,
        concentration=concentration,
        provenance=[sourced],
    )


def _ynb_components() -> list[MediaComponent]:
    """The non-gelling ingredients of the paper's YNB, each at its printed g/L."""
    recipe = SOURCED_VALUES["recipe"]
    buffer = SOURCED_VALUES["recipe_buffer"]
    return [
        _ingredient(
            "yeast nitrogen base (w/o amino acids and ammonium sulfate)",
            MediaComponentRole.other,
            1.7,
            SOURCED_VALUES["recipe_ynb"],
            mixture=True,
        ),
        _ingredient(
            "ammonium sulfate", MediaComponentRole.nitrogen_source, 5.0, recipe
        ),
        _ingredient(
            "complete supplement mixture (CSM, Formedium)",
            MediaComponentRole.amino_acid,
            0.79,
            recipe,
            mixture=True,
        ),
        _ingredient("D-glucose", MediaComponentRole.carbon_source, 20.0, recipe),
        _ingredient("succinic acid", MediaComponentRole.buffer, 10.0, buffer),
        _ingredient("sodium hydroxide", MediaComponentRole.buffer, 6.0, buffer),
    ]


MUKHERJEE_YNB_AGAR = Media(
    name="Mukherjee 2021 YNB agar (YNB w/o AA and AS, ammonium sulfate, CSM, glucose, "
    "succinate buffer)",
    state="solid",
    is_synthetic=True,
    base_medium="SC",
    components=[
        *_ynb_components(),
        _ingredient(
            "agar",
            MediaComponentRole.gelling_agent,
            20.0,
            SOURCED_VALUES["recipe_buffer"],
        ),
    ],
    provenance=[
        SOURCED_VALUES["recipe_ynb"],
        SOURCED_VALUES["recipe"],
        SOURCED_VALUES["recipe_buffer"],
        SOURCED_VALUES["screen_media"],
    ],
)
"""The Scan-o-matic plates. The paper calls it 'YNB'; with the complete supplement
mixture it is a synthetic complete medium, so its library base is ``SC`` (as De Chiara
2022's recipe of the same Formedium CSM is). Loader-local: ``media.py`` is a value
surface of the served graph."""

MUKHERJEE_YNB_LIQUID = Media(
    name="Mukherjee 2021 YNB, liquid (YNB w/o AA and AS, ammonium sulfate, CSM, "
    "glucose, succinate buffer)",
    state="liquid",
    is_synthetic=True,
    base_medium="SC",
    components=_ynb_components(),
    provenance=[
        SOURCED_VALUES["recipe_ynb"],
        SOURCED_VALUES["recipe"],
        SOURCED_VALUES["recipe_buffer"],
        SOURCED_VALUES["bioscreen_media"],
    ],
)
"""The Bioscreen medium: the printed YNB recipe without its agar ('liquid YNB
medium')."""


# --------------------------------------------------------------------------- #
# Environments
# --------------------------------------------------------------------------- #
#: The screen's inducer dose (ug/mL) and its DMSO vehicle fraction (% v/v).
SCREEN_ATC_UG_PER_ML = 7.5
SCREEN_DMSO_PERCENT = 0.03
#: The Bioscreen validation's inducer dose and vehicle fraction.
BIOSCREEN_ATC_UG_PER_ML = 2.0
BIOSCREEN_DMSO_PERCENT = 0.008
MEDIUM_PH = 4.5
#: The acetic acid dose of the screen; the Bioscreen also ran 125 mM.
SCREEN_ACETIC_ACID_MM = 150.0

_SCREEN_AEROBICITY_GAP = ProvenanceGap(
    field="aerobicity",
    reason=ProvenanceGapReason.not_reported_by_primary,
    looked_in=_PDF,
    note="colonies on agar plates in flatbed scanners; the Methods state no oxygen "
    "regime for the Scan-o-matic screen",
)


def _atc(ug_per_ml: float, dmso_percent: float) -> SmallMoleculePerturbation:
    """The gRNA inducer at its dose, dissolved in DMSO at the stated fraction."""
    return SmallMoleculePerturbation(
        compound=resolved_compound("anhydrotetracycline"),
        concentration=Concentration(value=ug_per_ml, unit=ConcentrationUnit.ug_per_ml),
        solvent=Solvent(
            name="DMSO", percent=dmso_percent, compound=resolved_compound("DMSO")
        ),
    )


def _ph() -> EnvironmentPhysicalPerturbation:
    """The medium pH, adjusted to 4.5 in every condition."""
    return EnvironmentPhysicalPerturbation(
        factor=PhysicalFactor.ph,
        magnitude=Concentration(value=MEDIUM_PH, unit=ConcentrationUnit.ph),
    )


def _acetic_acid(millimolar: float) -> SmallMoleculePerturbation:
    """Acetic acid at the condition's dose."""
    return SmallMoleculePerturbation(
        compound=resolved_compound("acetic acid"),
        concentration=Concentration(
            value=millimolar, unit=ConcentrationUnit.millimolar
        ),
    )


def scanomatic_environment(acetic_acid_mm: float | None) -> Environment:
    """A Scan-o-matic plate: YNB agar, ATc 7.5 ug/mL, pH 4.5, 30 C, 96 h."""
    perturbations: list[EnvironmentPerturbationType] = [
        _atc(SCREEN_ATC_UG_PER_ML, SCREEN_DMSO_PERCENT),
        _ph(),
    ]
    if acetic_acid_mm is not None:
        perturbations.append(_acetic_acid(acetic_acid_mm))
    return Environment(
        media=MUKHERJEE_YNB_AGAR,
        temperature=Temperature(value=SOURCED_VALUES["screen_temperature"].value),
        perturbations=perturbations,
        aerobicity=None,
        duration_hours=SOURCED_VALUES["screen_duration"].value,
        provenance_gaps=[_SCREEN_AEROBICITY_GAP],
    )


def bioscreen_environment(acetic_acid_mm: float | None) -> Environment:
    """A Bioscreen well: liquid YNB, ATc 2 ug/mL, pH 4.5, 30 C, shaken, 96 h."""
    perturbations: list[EnvironmentPerturbationType] = [
        _atc(BIOSCREEN_ATC_UG_PER_ML, BIOSCREEN_DMSO_PERCENT),
        _ph(),
    ]
    if acetic_acid_mm is not None:
        perturbations.append(_acetic_acid(acetic_acid_mm))
    return Environment(
        media=MUKHERJEE_YNB_LIQUID,
        temperature=Temperature(value=SOURCED_VALUES["bioscreen_temperature"].value),
        perturbations=perturbations,
        aerobicity=SOURCED_VALUES["bioscreen_aerobic"].value,
        duration_hours=SOURCED_VALUES["bioscreen_duration"].value,
    )


# --------------------------------------------------------------------------- #
# Genotype, as released
# --------------------------------------------------------------------------- #
EFFECTOR = "dCas9-Mxi1"
#: An S288C systematic name, the form the placed CRISPRi leaf requires.
_SYSTEMATIC_RE = re.compile(
    r"^(Y[A-P][LR]\d{3}[WC](-[A-Z])?|Q\d{4}|YNC[A-Q]\d{4}[WC])$"
)
#: A full-length spacer as the library designs it.
_SPACER_RE = re.compile(r"^[ACGT]{20}$")
#: ``<target>-<TRg|NRg>-<n>``: the library's guide name.
_GUIDE_NAME_RE = re.compile(r"^(?P<target>.+)-(?:TRg|NRg)-\d+$")
#: The spatial-control colonies' released gRNA label.
SPATIAL_CONTROL_LABEL = "SP_Ctrl_CC23"


def guide_target(grna: str) -> str | None:
    """The target prefix of a library guide name, or None for another label."""
    match = _GUIDE_NAME_RE.match(grna)
    return None if match is None else match.group("target")


def placed_on_systematic_leaf(gene: str, grna: str, seq: str) -> bool:
    """True when the release's three identifiers of the strain agree (module doc)."""
    return bool(
        _SYSTEMATIC_RE.match(gene)
        and guide_target(grna) == gene
        and _SPACER_RE.match(seq)
    )


def released_target(
    gene: str, grna: str, seq: str
) -> CrisprInterferencePerturbation | ReleasedIdentifierPerturbation:
    """The CRISPRi strain under its released GENE cell, guide name and spacer."""
    construct = CrisprConstruct(
        effector=EFFECTOR,
        guide_sequence=seq,
        n_guides=SOURCED_VALUES["one_guide_per_strain"].value,
    )
    if placed_on_systematic_leaf(gene, grna, seq):
        return CrisprInterferencePerturbation(
            systematic_gene_name=gene, perturbed_gene_name=gene, crispr=construct
        )
    return ReleasedIdentifierPerturbation(
        systematic_gene_name=gene,
        gene_namespace="scerevisiae_s288c_sgd_systematic",
        perturbed_gene_name=gene,
        identifier_kind="GENE column entry, as released",
        strain_label=grna,
        released_kind=ReleasedKind.crispr_interference,
        crispr=construct,
    )


class StrainKind(StrEnum):
    """What a released position names."""

    targeting = "targeting"
    control_guide = "control_guide"
    spatial_control = "spatial_control"


class Strain(NamedTuple):
    """One released strain: its kind, guide name, GENE cell and spacer."""

    kind: StrainKind
    grna: str
    gene: str | None
    seq: str | None


def genotype(strain: Strain) -> Genotype:
    """A targeting strain's guide; a control's empty genotype (no genomic target)."""
    if strain.kind is StrainKind.targeting:
        assert strain.gene is not None and strain.seq is not None
        return Genotype(
            perturbations=[released_target(strain.gene, strain.grna, strain.seq)]
        )
    return Genotype(perturbations=[])


def genome_reference() -> ReferenceGenome:
    """BY4742 on the S288C R64 assembly set (sourced from Mormino 2022)."""
    return ReferenceGenome(
        species="Saccharomyces cerevisiae",
        strain=SOURCED_VALUES["background_strain"].value,
        assembly_set=SGD_S288C_R64,
        assembly_accession=SGD_S288C_R64_GENBANK_ACCESSION,
    )


def publication() -> Publication:
    """The mSystems article (no PubMed id was checked; the DOI is the key)."""
    return Publication(doi=DOI, doi_url=f"https://doi.org/{DOI}")


# --------------------------------------------------------------------------- #
# Raw mirror
# --------------------------------------------------------------------------- #
def _data_root() -> str:
    """``DATA_ROOT`` from the environment (the mirror and build tree live under it)."""
    return os.environ["DATA_ROOT"]


def raw_mirror_dir(data_root: str | None = None) -> Path:
    """``$DATA_ROOT/torchcell-raw/mukherjeeCRISPRInterferenceScreen2021``."""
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


def _link_from_mirror(raw_dir: str, files: tuple[tuple[str, str], ...]) -> None:
    """Link each mirror file into ``raw_dir`` after checking the manifest and the pin.

    The module constant is the pin; the manifest is the retrieval record and must carry
    the same digest, else ``ManifestPinMismatchError`` names both.
    """
    data_root = _data_root()
    manifest = load_manifest(data_root)
    os.makedirs(raw_dir, exist_ok=True)
    for relpath, expected in files:
        check_manifest_pin(relpath, manifest_sha256(manifest, relpath), expected)
        src = raw_mirror_dir(data_root) / relpath
        if not src.exists():
            raise RuntimeError(f"required raw artifact missing from mirror: {src}")
        link_verified(src, osp.join(raw_dir, osp.basename(relpath)), expected)


# --------------------------------------------------------------------------- #
# Reading Data1
# --------------------------------------------------------------------------- #
#: Data1's two conditions: column prefix -> acetic acid dose (None = basal).
SCANOMATIC_CONDITIONS: dict[str, float | None] = {
    "CTRL": None,
    "AA": SCREEN_ACETIC_ACID_MM,
}
_KEY_COLUMNS = ("Round_ID", "SOURCEPLATEID", "Location_1536")


class RepeatedPositionError(ValueError):
    """Two released rows carry one (round, plate, position); one colony is one row."""


class UnnamedTargetError(ValueError):
    """A targeting guide row lacks its GENE or Seq cell."""


class LpiNotADifferenceError(ValueError):
    """A released LPI is not AA_NORM - CTRL_NORM of its row, so it carries news."""


def _cell(value: Any) -> str | None:
    """A text cell verbatim, or None when blank."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return None
    return str(value)


def classify(row: dict[str, Any]) -> Strain | None:
    """The strain a Data1 row names, or None for a position naming no strain."""
    grna = _cell(row["gRNA_name"])
    if grna is None:
        return None
    if grna == SPATIAL_CONTROL_LABEL:
        return Strain(StrainKind.spatial_control, grna, None, None)
    if int(row["Control.gRNA"]) == 1:
        return Strain(StrainKind.control_guide, grna, _cell(row["GENE"]), None)
    gene, seq = _cell(row["GENE"]), _cell(row["Seq"])
    if gene is None or seq is None:
        raise UnnamedTargetError(f"guide {grna!r} has GENE {gene!r} and Seq {seq!r}")
    return Strain(StrainKind.targeting, grna, gene, seq)


def scanomatic_replicate_id(grna: str, row: dict[str, Any]) -> str:
    """``<gRNA_name>/<Round_ID>/<SOURCEPLATEID>/<Location_1536>``, as released."""
    return "/".join([grna, *(str(row[name]) for name in _KEY_COLUMNS)])


def read_data1(path: str) -> list[dict[str, Any]]:
    """Data1's rows in release order, as dicts of their released cells."""
    frame = pd.read_excel(path, sheet_name=DATA1_SHEET, dtype={"Seq": object})
    return [dict(zip(frame.columns, values, strict=True)) for values in frame.values]


def lpi_max_deviation(rows: list[dict[str, Any]], trait: str) -> float:
    """Max |LPI - (AA_NORM - CTRL_NORM)| over Data1; raises if LPI carries news."""
    worst = 0.0
    for row in rows:
        lpi, aa, ctrl = (
            row[f"LPI_{trait}"],
            row[f"AA_{trait}_NORM"],
            row[f"CTRL_{trait}_NORM"],
        )
        blank = [math.isnan(float(v)) for v in (lpi, aa, ctrl)]
        if blank[0] != (blank[1] or blank[2]):
            raise LpiNotADifferenceError(f"LPI_{trait} blank pattern differs: {row}")
        if not blank[0]:
            worst = max(worst, abs(float(lpi) - (float(aa) - float(ctrl))))
    if worst > 1e-9:
        raise LpiNotADifferenceError(f"LPI_{trait} deviates by {worst}")
    return worst


# --------------------------------------------------------------------------- #
# Ledger
# --------------------------------------------------------------------------- #
class HeldOut(BaseModel):
    """Released cells without a record under one rule."""

    rule: str
    description: str
    n_cells: int
    n_cells_with_value: int
    items: list[str]


class NotStored(BaseModel):
    """A released block another store or the records already carry, and why."""

    block: str
    n_cells: int | None
    reason: str


class Ledger(BaseModel):
    """The build's accounting: every released cell of the trait is a record or listed."""

    dataset: str
    source_file: str
    source_rows: int
    released_cells: int
    records: int
    records_by_kind: dict[str, int]
    records_by_condition: dict[str, int]
    records_on_placed_leaf: int
    records_on_released_leaf: int
    held_out: list[HeldOut]
    not_stored: list[NotStored]
    identity_notes: dict[str, list[str]]


# --------------------------------------------------------------------------- #
# Phenotypes
# --------------------------------------------------------------------------- #
_SINGLE_NOTE = (
    "a record is ONE colony or ONE culture and one measurement has no dispersion of its "
    "own; a strain's mean and spread over its records is a modeling-time derivation"
)
_ABSOLUTE_REFERENCE_NOTE = (
    "the reference is the spatial control strain Ctrl_CC23 in the record's own "
    "environment; the release states no summary of its {what}, and each of its "
    "colonies (or wells) is stored as a record with an empty genotype"
)


def _single_measurement_gaps() -> list[ProvenanceGap]:
    """Typed absences of the dispersion fields of a one-measurement record."""
    return [
        ProvenanceGap(
            field=field,
            reason=ProvenanceGapReason.not_applicable_single_measurement,
            note=_SINGLE_NOTE,
        )
        for field in (
            "environment_response_uncertainty",
            "environment_response_uncertainty_type",
            "environment_response_se",
        )
    ]


class _Mukherjee2021Dataset(ExperimentDataset):
    """Shared shape of the seven Mukherjee 2021 stores (not registered itself)."""

    organism = Organism.scerevisiae

    measurement_type: ClassVar[MeasurementType]
    assay_type: ClassVar[AssayType]
    sample_unit: ClassVar[SampleUnit]
    units: ClassVar[str | None]
    reference_value: ClassVar[float | None]
    reference_what: ClassVar[str]
    default_root: ClassVar[str]
    #: Typed absences of the store's own readout beyond the one-measurement ones.
    readout_gaps: ClassVar[tuple[ProvenanceGap, ...]] = ()

    def __init__(
        self,
        root: str | None = None,
        io_workers: int = 0,
        transform: Callable[..., Any] | None = None,
        pre_transform: Callable[..., Any] | None = None,
        **kwargs: Any,
    ) -> None:
        """Initialize; every record is stored under its released strain identity."""
        super().__init__(
            root or self.default_root, io_workers, transform, pre_transform, **kwargs
        )

    @property
    def experiment_class(self) -> type[Experiment]:
        """Experiment schema class produced by this dataset."""
        return EnvironmentResponseExperiment

    @property
    def reference_class(self) -> type[ExperimentReference]:
        """Experiment-reference schema class produced by this dataset."""
        return EnvironmentResponseExperimentReference

    def phenotype(
        self, value: float, replicate_id: str, screen_id: str | None
    ) -> EnvironmentResponsePhenotype:
        """One colony's (or culture's) released value, n = 1."""
        return EnvironmentResponsePhenotype(
            measurement_type=self.measurement_type,
            assay_type=self.assay_type,
            environment_response=value,
            n_samples=1,
            sample_unit=self.sample_unit,
            units=self.units,
            screen_id=screen_id,
            replicate_id=replicate_id,
            provenance_gaps=[*_single_measurement_gaps(), *self.readout_gaps],
        )

    def reference_phenotype(self) -> EnvironmentResponsePhenotype:
        """The spatial control's value: 0 for an LSC store, a typed gap otherwise."""
        if self.reference_value is not None:
            return EnvironmentResponsePhenotype(
                measurement_type=self.measurement_type,
                assay_type=self.assay_type,
                environment_response=self.reference_value,
                units=self.units,
            )
        return EnvironmentResponsePhenotype(
            measurement_type=self.measurement_type,
            assay_type=self.assay_type,
            environment_response=None,
            units=self.units,
            provenance_gaps=[
                ProvenanceGap(
                    field="environment_response",
                    reason=ProvenanceGapReason.not_reported_by_primary,
                    looked_in=_PDF,
                    note=_ABSOLUTE_REFERENCE_NOTE.format(what=self.reference_what),
                ),
                *self.readout_gaps,
            ],
        )

    def reference(
        self, environment: Environment
    ) -> EnvironmentResponseExperimentReference:
        """The spatial control strain in the record's own environment."""
        return EnvironmentResponseExperimentReference(
            dataset_name=self.name,
            genome_reference=genome_reference(),
            environment_reference=environment.model_copy(),
            phenotype_reference=self.reference_phenotype(),
        )

    def _write_records(
        self, records: Iterator[tuple[EnvironmentResponseExperiment, Environment]]
    ) -> int:
        """Write the records to LMDB, interning the shared sub-objects."""
        os.makedirs(self.processed_dir, exist_ok=True)
        pub = publication()
        references: dict[str, EnvironmentResponseExperimentReference] = {}
        env, interned_env = self._open_write_lmdb(osp.join(self.processed_dir, "lmdb"))
        idx = 0
        with env.begin(write=True) as txn, interned_env.begin(write=True) as itxn:
            for experiment, environment in records:
                key = environment.model_dump_json()
                if key not in references:
                    references[key] = self.reference(environment)
                txn.put(
                    f"{idx}".encode(),
                    self._intern_record(experiment, references[key], pub, itxn),
                )
                idx += 1
        env.close()
        interned_env.close()
        return idx

    def _write_ledger(self, ledger: Ledger, kept: list[dict[str, Any]]) -> None:
        """Write the ledger and the kept-record table to ``preprocess/``."""
        os.makedirs(self.preprocess_dir, exist_ok=True)
        with open(osp.join(self.preprocess_dir, "dropped_records.json"), "w") as fh:
            fh.write(ledger.model_dump_json(indent=2))
        pd.DataFrame(kept).to_csv(
            osp.join(self.preprocess_dir, "data.csv"), index=False
        )

    def preprocess_raw(
        self, df: pd.DataFrame, preprocess: dict[str, Any] | None = None
    ) -> pd.DataFrame:
        """Preprocessing is handled inside process() for this dataset."""
        return df

    def create_experiment(self) -> None:
        """Records are built inside ``process()``."""


# --------------------------------------------------------------------------- #
# The four Scan-o-matic stores
# --------------------------------------------------------------------------- #
#: The sibling store of each released (trait, block) of Data1.
SCANOMATIC_STORES: dict[tuple[str, str], str] = {
    ("GT", "ABS"): "GenerationTimeMukherjee2021Dataset",
    ("Y", "ABS"): "CellYieldMukherjee2021Dataset",
    ("GT", "NORM"): "LscGenerationTimeMukherjee2021Dataset",
    ("Y", "NORM"): "LscCellYieldMukherjee2021Dataset",
}

RULE_NO_STRAIN = "no_strain_named"
RULE_BLANK = "blank_value_cell"
_RULE_DESCRIPTIONS = {
    RULE_NO_STRAIN: (
        "the position's gRNA_name (and GENE and Seq) cells are blank: an empty source "
        "well, so the colony names no strain and its genotype cannot be stated "
        "(constitution principle 2); items list only the cells that carry a value"
    ),
    RULE_BLANK: (
        "the strain is named but the value cell is blank: no growth curve was "
        "extracted for that colony (or culture)"
    ),
}

_DATA2_REASON = (
    "not read: its 24 CTRL/AA replicate columns are the Data1 LSC values less the "
    "median over all 1,536 positions of their plate, round and condition (the paper's "
    "plate-wise batch correction; equal for every strain but IMP2-TRg-6, whose two "
    "library positions Data2 merges into one row), its 12 LPI replicate columns their "
    "differences, and its means, SDs, medians, P values and "
    "guide annotations summarize or annotate the stored replicates"
)
_DATA34_REASON = (
    "not read: the authors' gene-level acetic acid tolerant (Data3) and sensitive "
    "(Data4) lists, calls derived from the Data2 statistics over the stored colonies"
)
_DATA5_REASON = (
    "the Bioscreen validation, stored by BioscreenGenerationTimeMukherjee2021Dataset, "
    "BioscreenLagTimeMukherjee2021Dataset and BioscreenYieldMukherjee2021Dataset"
)


class _ScanomaticMukherjee2021Dataset(_Mukherjee2021Dataset):
    """One record per (Data1 colony, condition) of one released trait and block."""

    trait: ClassVar[str]
    block: ClassVar[str]
    assay_type = AssayType.colony_size_array
    sample_unit = SampleUnit.colony

    @property
    def raw_file_names(self) -> list[str]:
        """The per-colony Scan-o-matic workbook."""
        return [DATA1_FILENAME]

    def download(self) -> None:
        """Link ``Data1.xlsx`` from the raw mirror after checking manifest and pin."""
        _link_from_mirror(self.raw_dir, ((DATA1_REL, DATA1_SHA256),))

    @post_process
    def process(self) -> None:
        """Build one record per named colony and condition with a released value."""
        verify_raw_files(self.raw_dir, {DATA1_FILENAME: DATA1_SHA256})
        rows = read_data1(osp.join(self.raw_dir, DATA1_FILENAME))
        lpi_deviation = lpi_max_deviation(rows, self.trait)
        environments = {
            prefix: scanomatic_environment(dose)
            for prefix, dose in SCANOMATIC_CONDITIONS.items()
        }
        seen: set[tuple[str, ...]] = set()
        kept: list[dict[str, Any]] = []
        no_strain: list[str] = []
        n_no_strain = 0
        blank: list[str] = []
        by_kind: Counter[str] = Counter()
        by_condition: Counter[str] = Counter()
        placed = 0
        one_letter: set[str] = set()
        gene_differs: set[str] = set()
        positions_per_guide: dict[str, set[tuple[str, str]]] = {}

        def records() -> Iterator[tuple[EnvironmentResponseExperiment, Environment]]:
            nonlocal n_no_strain, placed
            for row in tqdm(rows, desc=self.name):
                key = tuple(str(row[name]) for name in _KEY_COLUMNS)
                if key in seen:
                    raise RepeatedPositionError(f"{DATA1_FILENAME} repeats {key}")
                seen.add(key)
                strain = classify(row)
                if strain is None:
                    n_no_strain += len(SCANOMATIC_CONDITIONS)
                    for prefix in SCANOMATIC_CONDITIONS:
                        value = row[f"{prefix}_{self.trait}_{self.block}"]
                        if not math.isnan(float(value)):
                            no_strain.append(f"{'/'.join(key)}/{prefix}={value!r}")
                    continue
                rid = scanomatic_replicate_id(strain.grna, row)
                if strain.kind is StrainKind.targeting:
                    assert strain.gene is not None and strain.seq is not None
                    positions_per_guide.setdefault(strain.grna, set()).add(
                        (str(row["SOURCEPLATEID"]), str(row["Location_1536"]))
                    )
                    if not _SPACER_RE.match(strain.seq):
                        one_letter.add(f"{strain.grna}: Seq {strain.seq!r}")
                    if guide_target(strain.grna) != strain.gene:
                        gene_differs.add(f"{strain.grna}: GENE {strain.gene!r}")
                strain_genotype = genotype(strain)
                on_placed = isinstance(
                    next(iter(strain_genotype.perturbations), None),
                    CrisprInterferencePerturbation,
                )
                for prefix in SCANOMATIC_CONDITIONS:
                    column = f"{prefix}_{self.trait}_{self.block}"
                    value = float(row[column])
                    if math.isnan(value):
                        blank.append(f"{rid}/{prefix}")
                        continue
                    by_kind[strain.kind.value] += 1
                    by_condition[prefix] += 1
                    placed += int(on_placed)
                    kept.append(
                        {
                            "replicate_id": rid,
                            "screen_id": row["Round_ID"],
                            "condition": prefix,
                            "kind": strain.kind.value,
                            "gene": strain.gene,
                            "value": value,
                        }
                    )
                    environment = environments[prefix]
                    yield (
                        EnvironmentResponseExperiment(
                            dataset_name=self.name,
                            genotype=strain_genotype,
                            environment=environment,
                            phenotype=self.phenotype(value, rid, str(row["Round_ID"])),
                        ),
                        environment,
                    )

        n = self._write_records(records())
        other_block = "NORM" if self.block == "ABS" else "ABS"
        other_trait = "Y" if self.trait == "GT" else "GT"
        n_cells = len(rows) * len(SCANOMATIC_CONDITIONS)
        ledger = Ledger(
            dataset=self.name,
            source_file=f"{DATA1_REL} sheet {DATA1_SHEET}",
            source_rows=len(rows),
            released_cells=n_cells,
            records=n,
            records_by_kind=dict(sorted(by_kind.items())),
            records_by_condition=dict(sorted(by_condition.items())),
            records_on_placed_leaf=placed,
            records_on_released_leaf=by_kind[StrainKind.targeting.value] - placed,
            held_out=[
                HeldOut(
                    rule=RULE_NO_STRAIN,
                    description=_RULE_DESCRIPTIONS[RULE_NO_STRAIN],
                    n_cells=n_no_strain,
                    n_cells_with_value=len(no_strain),
                    items=no_strain,
                ),
                HeldOut(
                    rule=RULE_BLANK,
                    description=_RULE_DESCRIPTIONS[RULE_BLANK],
                    n_cells=len(blank),
                    n_cells_with_value=0,
                    items=blank,
                ),
            ],
            not_stored=[
                NotStored(
                    block=f"Data1 LPI_{self.trait}",
                    n_cells=sum(
                        not math.isnan(float(r[f"LPI_{self.trait}"])) for r in rows
                    ),
                    reason=f"exactly AA_{self.trait}_NORM - CTRL_{self.trait}_NORM of "
                    f"its row (max deviation {lpi_deviation:.3g}, checked on every "
                    "build), so the two LSC records sharing a replicate_id carry it",
                ),
                NotStored(
                    block=f"Data1 *_{self.trait}_{other_block}",
                    n_cells=n_cells,
                    reason=f"stored by {SCANOMATIC_STORES[(self.trait, other_block)]}",
                ),
                *(
                    NotStored(
                        block=f"Data1 *_{other_trait}_{blk}",
                        n_cells=n_cells,
                        reason=f"stored by {SCANOMATIC_STORES[(other_trait, blk)]}",
                    )
                    for blk in ("ABS", "NORM")
                ),
                NotStored(block="Data2.xlsx", n_cells=None, reason=_DATA2_REASON),
                NotStored(
                    block="Data3.xlsx, Data4.xlsx", n_cells=None, reason=_DATA34_REASON
                ),
                NotStored(block="Data5.xlsx", n_cells=None, reason=_DATA5_REASON),
            ],
            identity_notes={
                "guides_whose_seq_cell_is_not_a_20nt_spacer": sorted(one_letter),
                "guides_whose_gene_cell_differs_from_the_guide_name_target": sorted(
                    gene_differs
                ),
                "guides_on_more_than_one_library_position": sorted(
                    g for g, p in positions_per_guide.items() if len(p) > 3
                ),
            },
        )
        if n + n_no_strain + len(blank) != n_cells:
            raise AssertionError(
                f"{self.name}: {n} records + {n_no_strain} unnamed + {len(blank)} "
                f"blank != {n_cells} released cells"
            )
        self._write_ledger(ledger, kept)
        log.info(
            "%s: %d records (%s) from %d released cells; %d unnamed, %d blank",
            self.name,
            n,
            dict(by_kind),
            n_cells,
            n_no_strain,
            len(blank),
        )


@register_dataset
class GenerationTimeMukherjee2021Dataset(_ScanomaticMukherjee2021Dataset):
    """Absolute generation time (h) of every Scan-o-matic colony, basal and 150 mM."""

    organism = Organism.scerevisiae
    trait = "GT"
    block = "ABS"
    measurement_type = MeasurementType.growth_rate
    units = (
        "h; generation time of one colony from its Scan-o-matic growth curve (Data1 "
        "'Absolute Generation Time')"
    )
    reference_value = None
    reference_what = "generation time"
    default_root = "data/torchcell/generation_time_mukherjee2021"

    def __init__(
        self,
        root: str = "data/torchcell/generation_time_mukherjee2021",
        io_workers: int = 0,
        transform: Callable[..., Any] | None = None,
        pre_transform: Callable[..., Any] | None = None,
        **kwargs: Any,
    ) -> None:
        """Initialize at ``root`` (relative to ``DATA_ROOT`` by default)."""
        super().__init__(root, io_workers, transform, pre_transform, **kwargs)


@register_dataset
class CellYieldMukherjee2021Dataset(_ScanomaticMukherjee2021Dataset):
    """Absolute yield (cells) of every Scan-o-matic colony, basal and 150 mM."""

    organism = Organism.scerevisiae
    trait = "Y"
    block = "ABS"
    measurement_type = MeasurementType.cell_yield
    units = (
        "cells; yield of one colony from Scan-o-matic calibrated cell counts (Data1 "
        "'Absolute Yield')"
    )
    reference_value = None
    reference_what = "yield"
    default_root = "data/torchcell/cell_yield_mukherjee2021"

    def __init__(
        self,
        root: str = "data/torchcell/cell_yield_mukherjee2021",
        io_workers: int = 0,
        transform: Callable[..., Any] | None = None,
        pre_transform: Callable[..., Any] | None = None,
        **kwargs: Any,
    ) -> None:
        """Initialize at ``root`` (relative to ``DATA_ROOT`` by default)."""
        super().__init__(root, io_workers, transform, pre_transform, **kwargs)


@register_dataset
class LscGenerationTimeMukherjee2021Dataset(_ScanomaticMukherjee2021Dataset):
    """LSC GT of every Scan-o-matic colony: log2 generation time vs spatial control."""

    organism = Organism.scerevisiae
    trait = "GT"
    block = "NORM"
    measurement_type = MeasurementType.log2_ratio
    units = (
        "log2(colony generation time / spatial control Ctrl_CC23), Scan-o-matic "
        "spatially normalized LSC GT (Data1 'Normalized Generation Time (LSC GT)'), "
        "before the paper's plate-median batch correction; 0 = the spatial control"
    )
    reference_value = 0.0
    reference_what = "LSC generation time"
    default_root = "data/torchcell/lsc_generation_time_mukherjee2021"

    def __init__(
        self,
        root: str = "data/torchcell/lsc_generation_time_mukherjee2021",
        io_workers: int = 0,
        transform: Callable[..., Any] | None = None,
        pre_transform: Callable[..., Any] | None = None,
        **kwargs: Any,
    ) -> None:
        """Initialize at ``root`` (relative to ``DATA_ROOT`` by default)."""
        super().__init__(root, io_workers, transform, pre_transform, **kwargs)


@register_dataset
class LscCellYieldMukherjee2021Dataset(_ScanomaticMukherjee2021Dataset):
    """LSC Yield of every Scan-o-matic colony: log2 yield vs spatial control."""

    organism = Organism.scerevisiae
    trait = "Y"
    block = "NORM"
    measurement_type = MeasurementType.log2_ratio
    units = (
        "log2(colony yield / spatial control Ctrl_CC23), Scan-o-matic spatially "
        "normalized LSC Yield (Data1 'Normalized Yield (LSC Yield)'), before any "
        "plate-median correction; 0 = the spatial control"
    )
    reference_value = 0.0
    reference_what = "LSC yield"
    default_root = "data/torchcell/lsc_cell_yield_mukherjee2021"

    def __init__(
        self,
        root: str = "data/torchcell/lsc_cell_yield_mukherjee2021",
        io_workers: int = 0,
        transform: Callable[..., Any] | None = None,
        pre_transform: Callable[..., Any] | None = None,
        **kwargs: Any,
    ) -> None:
        """Initialize at ``root`` (relative to ``DATA_ROOT`` by default)."""
        super().__init__(root, io_workers, transform, pre_transform, **kwargs)


# --------------------------------------------------------------------------- #
# The Bioscreen validation store
# --------------------------------------------------------------------------- #
#: Data5's condition prefixes -> acetic acid dose (None = basal).
BIOSCREEN_CONDITIONS: dict[str, float | None] = {
    "Ctrl": None,
    "AA150": 150.0,
    "AA125": 125.0,
}
#: The sibling store of each released Data5 quantity (the column's trait token).
BIOSCREEN_STORES: dict[str, str] = {
    "GT": "BioscreenGenerationTimeMukherjee2021Dataset",
    "Lag": "BioscreenLagTimeMukherjee2021Dataset",
    "Yield": "BioscreenYieldMukherjee2021Dataset",
}


def bioscreen_column_re(trait: str) -> re.Pattern[str]:
    """``<Ctrl|AA150|AA125>_<trait>_R<k>``: one culture column of one Data5 quantity."""
    return re.compile(rf"^(?P<prefix>Ctrl|AA150|AA125)_{re.escape(trait)}_R(?P<k>\d+)$")


#: The empty Bioscreen wells' released label.
BLANK_WELL_LABEL = "BLANK"
_MEANS_REASON = (
    "the Scan-o-matic CTRL_GT_Mean_all / LPI_GT_Mean_all of Data2 repeated beside each "
    "well, summaries of the stored colonies"
)


class InconsistentGuideError(ValueError):
    """One guide name carries two strain identities in Data1."""


def strains_by_guide(rows: list[dict[str, Any]]) -> dict[str, Strain]:
    """Each Data1 guide name's strain; a name on two positions must agree."""
    strains: dict[str, Strain] = {}
    for row in rows:
        strain = classify(row)
        if strain is None:
            continue
        first = strains.setdefault(strain.grna, strain)
        if first != strain:
            raise InconsistentGuideError(f"{strain.grna}: {first} != {strain}")
    return strains


class _BioscreenMukherjee2021Dataset(_Mukherjee2021Dataset):
    """One record per (Data5 well, culture column) of one released quantity."""

    trait: ClassVar[str]
    assay_type = AssayType.liquid_od_growth
    sample_unit = SampleUnit.biological_replicate
    reference_value = None

    @property
    def raw_file_names(self) -> list[str]:
        """The Bioscreen workbook and Data1, whose guide table names each strain."""
        return [DATA5_FILENAME, DATA1_FILENAME]

    def download(self) -> None:
        """Link ``Data5.xlsx`` and ``Data1.xlsx`` from the raw mirror."""
        _link_from_mirror(
            self.raw_dir, ((DATA5_REL, DATA5_SHA256), (DATA1_REL, DATA1_SHA256))
        )

    @post_process
    def process(self) -> None:
        """Build one record per named well and culture column with a released value."""
        verify_raw_files(
            self.raw_dir, {DATA5_FILENAME: DATA5_SHA256, DATA1_FILENAME: DATA1_SHA256}
        )
        wells = pd.read_excel(
            osp.join(self.raw_dir, DATA5_FILENAME), sheet_name=DATA5_SHEET
        )
        strains = strains_by_guide(read_data1(osp.join(self.raw_dir, DATA1_FILENAME)))
        column_re = bioscreen_column_re(self.trait)
        columns = [str(c) for c in wells.columns if column_re.match(str(c))]
        environments = {
            prefix: bioscreen_environment(dose)
            for prefix, dose in BIOSCREEN_CONDITIONS.items()
        }
        kept: list[dict[str, Any]] = []
        blank: list[str] = []
        no_strain: list[str] = []
        n_no_strain = 0
        by_kind: Counter[str] = Counter()
        by_condition: Counter[str] = Counter()
        placed = 0

        def records() -> Iterator[tuple[EnvironmentResponseExperiment, Environment]]:
            nonlocal n_no_strain, placed
            for row in wells.to_dict("records"):
                grna, well = str(row["gRNA_name"]), str(row["Container Name"])
                if grna == BLANK_WELL_LABEL:
                    n_no_strain += len(columns)
                    no_strain.extend(
                        f"{well}/{c}={row[c]!r}"
                        for c in columns
                        if not math.isnan(float(row[c]))
                    )
                    continue
                strain = strains[grna]
                strain_genotype = genotype(strain)
                on_placed = isinstance(
                    next(iter(strain_genotype.perturbations), None),
                    CrisprInterferencePerturbation,
                )
                for column in columns:
                    match = column_re.match(column)
                    assert match is not None
                    prefix = match.group("prefix")
                    rid = f"{grna}/{well}/{column}"
                    value = float(row[column])
                    if math.isnan(value):
                        blank.append(rid)
                        continue
                    by_kind[strain.kind.value] += 1
                    by_condition[prefix] += 1
                    placed += int(on_placed)
                    kept.append(
                        {
                            "replicate_id": rid,
                            "condition": prefix,
                            "kind": strain.kind.value,
                            "gene": strain.gene,
                            "value": value,
                        }
                    )
                    yield (
                        EnvironmentResponseExperiment(
                            dataset_name=self.name,
                            genotype=strain_genotype,
                            environment=environments[prefix],
                            phenotype=self.phenotype(value, rid, None),
                        ),
                        environments[prefix],
                    )

        n = self._write_records(records())
        n_cells = len(wells) * len(columns)
        siblings: list[NotStored] = []
        for other, store in BIOSCREEN_STORES.items():
            if other == self.trait:
                continue
            other_re = bioscreen_column_re(other)
            other_columns = [str(c) for c in wells.columns if other_re.match(str(c))]
            siblings.append(
                NotStored(
                    block=f"Data5 {', '.join(other_columns)}",
                    n_cells=int(wells[other_columns].notna().sum().sum()),
                    reason=f"stored by {store}",
                )
            )
        means = ["CTRL_GT_Mean_all", "LPI_GT_Mean_all"]
        ledger = Ledger(
            dataset=self.name,
            source_file=f"{DATA5_REL} sheet {DATA5_SHEET}",
            source_rows=len(wells),
            released_cells=n_cells,
            records=n,
            records_by_kind=dict(sorted(by_kind.items())),
            records_by_condition=dict(sorted(by_condition.items())),
            records_on_placed_leaf=placed,
            records_on_released_leaf=by_kind[StrainKind.targeting.value] - placed,
            held_out=[
                HeldOut(
                    rule=RULE_NO_STRAIN,
                    description=_RULE_DESCRIPTIONS[RULE_NO_STRAIN],
                    n_cells=n_no_strain,
                    n_cells_with_value=len(no_strain),
                    items=no_strain,
                ),
                HeldOut(
                    rule=RULE_BLANK,
                    description=_RULE_DESCRIPTIONS[RULE_BLANK],
                    n_cells=len(blank),
                    n_cells_with_value=0,
                    items=blank,
                ),
            ],
            not_stored=[
                *siblings,
                NotStored(
                    block=f"Data5 {', '.join(means)}",
                    n_cells=int(
                        wells[means]
                        .apply(pd.to_numeric, errors="coerce")
                        .notna()
                        .sum()
                        .sum()
                    ),
                    reason=_MEANS_REASON,
                ),
            ],
            identity_notes={},
        )
        if n + n_no_strain + len(blank) != n_cells:
            raise AssertionError(
                f"{self.name}: {n} records + {n_no_strain} unnamed + {len(blank)} "
                f"blank != {n_cells} released cells"
            )
        self._write_ledger(ledger, kept)
        log.info(
            "%s: %d records from %d released cells; %d unnamed, %d blank",
            self.name,
            n,
            n_cells,
            n_no_strain,
            len(blank),
        )


@register_dataset
class BioscreenGenerationTimeMukherjee2021Dataset(_BioscreenMukherjee2021Dataset):
    """Absolute generation time (h) of every Bioscreen validation culture."""

    organism = Organism.scerevisiae
    trait = "GT"
    measurement_type = MeasurementType.growth_rate
    units = (
        "h; generation time of one Bioscreen culture estimated by PRECOG from "
        "calibrated OD600 (Data5 'Absolute Generation time')"
    )
    reference_what = "generation time"
    default_root = "data/torchcell/bioscreen_generation_time_mukherjee2021"

    def __init__(
        self,
        root: str = "data/torchcell/bioscreen_generation_time_mukherjee2021",
        io_workers: int = 0,
        transform: Callable[..., Any] | None = None,
        pre_transform: Callable[..., Any] | None = None,
        **kwargs: Any,
    ) -> None:
        """Initialize at ``root`` (relative to ``DATA_ROOT`` by default)."""
        super().__init__(root, io_workers, transform, pre_transform, **kwargs)


@register_dataset
class BioscreenLagTimeMukherjee2021Dataset(_BioscreenMukherjee2021Dataset):
    """Absolute growth lag of every Bioscreen validation culture, as released."""

    organism = Organism.scerevisiae
    trait = "Lag"
    measurement_type = MeasurementType.lag_time
    #: The release prints no time unit for the lag, so ``units`` is a typed gap.
    units = None
    reference_what = "growth lag"
    default_root = "data/torchcell/bioscreen_lag_time_mukherjee2021"
    readout_gaps = (
        ProvenanceGap(
            field="units",
            reason=ProvenanceGapReason.not_reported_by_primary,
            looked_in=_PDF,
            note="the value is the growth lag of one Bioscreen culture estimated by "
            "PRECOG from calibrated OD600 (Data5 'Absolute Lag'), stored as released. "
            "Neither the article nor the Data5 README prints its time unit; the "
            "generation time of the same extraction is printed in h, and the cultures "
            "ran 96 h",
        ),
    )

    def __init__(
        self,
        root: str = "data/torchcell/bioscreen_lag_time_mukherjee2021",
        io_workers: int = 0,
        transform: Callable[..., Any] | None = None,
        pre_transform: Callable[..., Any] | None = None,
        **kwargs: Any,
    ) -> None:
        """Initialize at ``root`` (relative to ``DATA_ROOT`` by default)."""
        super().__init__(root, io_workers, transform, pre_transform, **kwargs)


@register_dataset
class BioscreenYieldMukherjee2021Dataset(_BioscreenMukherjee2021Dataset):
    """Absolute growth yield (calibrated OD600) of every Bioscreen validation culture."""

    organism = Organism.scerevisiae
    trait = "Yield"
    measurement_type = MeasurementType.optical_density_yield
    units = (
        "calibrated OD600; growth yield of one Bioscreen culture estimated by PRECOG "
        "(Data5 'Absolute Yield')"
    )
    reference_what = "growth yield"
    default_root = "data/torchcell/bioscreen_yield_mukherjee2021"

    def __init__(
        self,
        root: str = "data/torchcell/bioscreen_yield_mukherjee2021",
        io_workers: int = 0,
        transform: Callable[..., Any] | None = None,
        pre_transform: Callable[..., Any] | None = None,
        **kwargs: Any,
    ) -> None:
        """Initialize at ``root`` (relative to ``DATA_ROOT`` by default)."""
        super().__init__(root, io_workers, transform, pre_transform, **kwargs)


def main() -> None:
    """Build every Mukherjee 2021 store under ``$DATA_ROOT`` and print its length."""
    from dotenv import load_dotenv

    load_dotenv()
    data_root = os.environ["DATA_ROOT"]
    for cls in (
        GenerationTimeMukherjee2021Dataset,
        CellYieldMukherjee2021Dataset,
        LscGenerationTimeMukherjee2021Dataset,
        LscCellYieldMukherjee2021Dataset,
        BioscreenGenerationTimeMukherjee2021Dataset,
        BioscreenLagTimeMukherjee2021Dataset,
        BioscreenYieldMukherjee2021Dataset,
    ):
        dataset = cls(root=osp.join(data_root, cls.default_root))
        print(f"{cls.__name__}: len = {len(dataset)}")


if __name__ == "__main__":
    main()
