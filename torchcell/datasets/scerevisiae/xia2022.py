# torchcell/datasets/scerevisiae/xia2022
# [[torchcell.datasets.scerevisiae.xia2022]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/datasets/scerevisiae/xia2022
# Test file: tests/torchcell/datasets/scerevisiae/test_xia2022.py
r"""Xia 2022 Supplementary Data 1: the absolute proteome of 27 chemostat samples.

Xia et al. 2022 (Nat Commun 13:2819, doi:10.1038/s41467-022-30513-2) grew
*S. cerevisiae* CEN.PK113-7D in glucose-limited chemostats at nine dilution rates "in
biological triplicate" and released, in Supplementary Data 1, the abundance of every
quantified protein in every one of the 27 samples in molecules per cell.
:class:`ProteomeXia2022Dataset` serves that workbook as **one
``ProteinAbundanceExperiment`` per sample: 27 records = 9 specific growth rates x 3
samples**.

WHAT A RECORD IS. One sample column (``S1`` .. ``S27``): the wild-type strain (an empty
genotype on the CEN.PK113-7D reference), the chemostat environment of that column's
specific growth rate, and ``protein_abundance`` = every protein the column carries a
value for, verbatim. ``n_replicates`` is 1 for every key, ``protein_abundance_se`` is
``None`` beside a ``not_applicable_single_measurement`` gap, and ``replicate_id`` is the
source's own column label (``S1``). The Methods state "all other samples were analyzed
with a single technical replicate", so nothing technical is combined inside a column.

AN EMPTY CELL IS A KEY ABSENCE, NEVER A ZERO. 17,616 of the 76,167 cells (2,821 rows x
27 samples) are empty: the protein was not quantified in that sample. The record of a
sample carries only the proteins its column quantifies (between 1,812 and 2,303 keys),
58,551 values in all. No released value is 0 and none is dropped.

THE PROTEIN KEY IS THE RELEASED ``Majority protein IDs`` CELL, VERBATIM. Supplementary
Data 1 names each protein by a UniProt accession ("Protein names are given in column
"Majority protein IDs"") and its coding gene by a symbol (``Gene Name``). The accession
is unique on all 2,821 rows and is the key. The symbol is not: one ``Gene Name`` cell
(row 1905, ``P35999``) is not text but the date 2020-10-01, the spreadsheet's own
conversion of a gene symbol, so the symbol column cannot key every row and is not
repaired here. The loader reads no annotation and no synonym table; the released symbol
and the released ``Categories`` cell of every row are written verbatim to
``preprocess/protein_identifiers.csv``, and a join from an accession to a gene node is a
modeling-time act.

THE ENVIRONMENT. Every sample is a steady-state glucose-limited chemostat at 30 C and
pH 4.5, aerobic, fed the Methods' minimal mineral medium with 7.5 g/l glucose. The nine
conditions differ in one variable, ``Environment.dilution_rate_per_hour``, which is the
specific growth rate the workbook prints over each sample triple (``μ = 0.027h-1`` ..
``μ = 0.379h-1``): at steady state the dilution rate is the specific growth rate. The
trace-metal and vitamin stocks are expanded to their final concentrations (1 ml of
stock per liter of medium), each component quoting the stock recipe. The Methods give
the dissolved oxygen only as a lower bound ("DO $>40\%$"), which is not a setpoint, so
it is stated by ``aerobicity`` and not as a magnitude.

THE REFERENCE IS THE SAME CONDITION'S TRIPLICATE, AND IT SAYS SO. Every record is the
unperturbed strain, so its reference is that strain in the same environment: the mean of
the three samples of the record's own specific growth rate, over the samples that
quantify the protein (``n_replicates`` 1 to 3 per key), projected onto the record's own
keys, with ``replicate_id`` ``None``. The release prints no aggregate and no dispersion,
so the mean is computed here from the released values and ``protein_abundance_se`` is
``None`` beside a ``not_reported_by_primary`` gap; the three samples a reference
summarizes are themselves records. A reference in one fixed condition (the Methods'
"reference conditions ($D = 0.1 h^{-1}$)") cannot be key-matched: between 25 and 84
proteins of every other sample are quantified in none of the three ``μ = 0.102h-1``
samples.

NOT STORED, AND WHY.

- Supplementary Data 3 (``si6.xlsx``, 5,401 mRNAs x 9 specific growth rates, molecules
  per cell): absolute mRNA levels extrapolated from a QuantiGene calibration of 18
  mRNAs. The served RNA-seq leaf stores transcripts per million with read counts, and
  molecules per cell is neither, so these nine profiles need a new leaf and wait for an
  owner decision. They are counted as released and not stored.
- Supplementary Data 2 (``si5.xlsx``): the functional category gene lists, an annotation
  and not a measurement. Supplementary Data 4 (``si7.xlsx``): amino-acid totals computed
  from Supplementary Data 1 and protein sequences, a derived quantity.
- Supplementary Software (``si8.zip``, the authors' analysis inputs, not in the raw
  mirror): ``TotalProteinMeasured.csv`` holds 59 total-protein fractions, ``S1`` ..
  ``S59``; the triples of ``S1`` .. ``S27`` average to the nine means of Supplementary
  Table 6, so 27 of them are the per-sample total protein content of these records and
  32 (``S28`` .. ``S59``) name no condition. No served leaf states a protein mass
  fraction of dry weight, so the 27 wait for an owner decision. The archive also carries
  the MaxQuant protein groups Supplementary Data 1 was computed from, model-derived
  fluxes (3,493 reactions x 9 rates) and a copy of the Supplementary Data 3 mRNA table.
- Supplementary Table 6 (``si1.pdf``): nine condition means and SDs of total protein
  content and specific growth rate, aggregates of the per-sample values above.
- Deposits outside the SI, not mirrored: RNA-seq reads (SRA PRJNA523289), proteome and
  phosphoproteome raw spectra (PRIDE PXD012891), metabolome (MetaboLights MTBLS697 and
  the authors' GitHub). The phosphoproteome and metabolome values live in those
  deposits and are follow-ups, not this class.

DATA. The one consumed file is ``si/si4.xlsx`` of the raw mirror, pinned by sha256; the
column descriptions quoted here are ``si/si3.docx`` of the same mirror.
"""

from __future__ import annotations

import datetime
import html
import json
import logging
import math
import os
import os.path as osp
import pickle
import re
import statistics
import zipfile
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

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
from torchcell.datamodels.schema import (
    Concentration,
    ConcentrationUnit,
    Environment,
    EnvironmentPhysicalPerturbation,
    Experiment,
    ExperimentReference,
    Genotype,
    Media,
    MediaComponent,
    MediaComponentRole,
    PhysicalFactor,
    ProteinAbundanceExperiment,
    ProteinAbundanceExperimentReference,
    ProteinAbundancePhenotype,
    Publication,
    ReferenceGenome,
    Temperature,
)
from torchcell.datasets.dataset_registry import register_dataset
from torchcell.literature.manifest import Manifest
from torchcell.sequence import GeneSet
from torchcell.sequence.genome.registry import (
    SCEREVISIAE_CENPK113_7D,
    SCEREVISIAE_CENPK113_7D_GENBANK_ACCESSION,
)
from torchcell.verification.report import Provenance
from torchcell.verification.sourced import (
    ProvenanceGap,
    ProvenanceGapReason,
    SourcedValue,
)

log = logging.getLogger(__name__)

#: The paper's citation key; its gate verdict is ``database/candidates/<key>.json``.
CITATION_KEY = "xiaProteomeAllocationsChange2022"
PAPER_DOI = "10.1038/s41467-022-30513-2"
DATASET_ROOT_REL = "data/torchcell/proteome_xia2022"
RAW_DIR_REL = f"torchcell-raw/{CITATION_KEY}"
LIBRARY_DIR_REL = f"torchcell-library/{CITATION_KEY}"

#: Supplementary Data 1, the one consumed file.
DATA_FILENAME = "si4.xlsx"
DATA_MIRROR_RELPATH = "si/si4.xlsx"
DATA_SHA256 = "4e6e2eb748f1274894abaf7894855c93151685bf9c3d50b79f0f1d97e898e1d3"
#: The "Description of Additional Supplementary Files" document (column descriptions).
DESCRIPTION_MIRROR_RELPATH = "si/si3.docx"
DESCRIPTION_SHA256 = "5007135f5eea78c84ee49db061a3c8fad44029f2f4b4fe2fe04c71a4c18b54e1"
#: The article's OCR markdown in the literature mirror.
PAPER_MD = "paper.md"
PAPER_MD_SHA256 = "b880cb659ad719f9388dc663489e3f2f76fd5025d0ad62b506bc731c386ea42c"

MEASUREMENT_TYPE = "absolute_protein_molecules_per_cell_silac_spike_in_ibaq_ups2"

SHEET = "proteome_data_20201007"
COL_ACCESSION = "Majority protein IDs"
COL_GENE = "Gene Name"
COL_CATEGORY = "Categories"
N_SAMPLES = 27
N_REPLICATES_PER_CONDITION = 3
SAMPLES: tuple[str, ...] = tuple(f"S{i}" for i in range(1, N_SAMPLES + 1))
#: The specific growth rates the workbook prints over each sample triple, in h^-1.
GROWTH_RATES_PER_HOUR: tuple[float, ...] = (
    0.027,
    0.044,
    0.102,
    0.152,
    0.214,
    0.254,
    0.284,
    0.334,
    0.379,
)
GROWTH_RATE_LABEL = re.compile(r"^μ = (0\.\d{3})h-1$")

EXPECTED_RECORDS = 27
EXPECTED_PROTEIN_ROWS = 2821
EXPECTED_VALUES = 58551
EXPECTED_EMPTY_CELLS = 17616

#: What the release carries that this loader does not store (Supplementary Data 3).
UNSTORED_TRANSCRIPTOME_FILE = "si/si6.xlsx"
UNSTORED_TRANSCRIPTOME_PROFILES = 9
UNSTORED_TRANSCRIPTOME_MRNAS = 5401
#: The rest of the release this class does not store, each with its count.
ALSO_NOT_STORED: tuple[dict[str, Any], ...] = (
    {
        "file": "si/si8.zip (Supplementary Software) TotalProteinMeasured.csv",
        "values": 59,
        "of_which_these_samples": 27,
        "rule": "no_served_leaf_for_total_protein_fraction",
        "description": "per-sample total protein fraction; S1..S27 triples average to "
        "Supplementary Table 6, S28..S59 name no condition",
    },
    {
        "file": "si/si1.pdf Supplementary Table 6",
        "values": 36,
        "rule": "aggregate_of_unstored_per_sample_values",
        "description": "nine condition means and SDs of total protein content and of "
        "the specific growth rate",
    },
    {
        "file": "si/si5.xlsx (Supplementary Data 2)",
        "values": 3556,
        "rule": "annotation_not_measurement",
        "description": "functional category gene lists, 3,556 gene rows over 12 sheets",
    },
    {
        "file": "si/si7.xlsx (Supplementary Data 4)",
        "values": None,
        "rule": "derived_from_stored_values",
        "description": "amino-acid totals computed from Supplementary Data 1",
    },
    {
        "file": "PRJNA523289, PXD012891, MTBLS697 (not mirrored)",
        "values": None,
        "rule": "outside_the_si_follow_up",
        "description": "RNA-seq reads, proteome and phosphoproteome spectra, metabolome",
    },
)

TEMPERATURE_C = 30.0
PH = 4.5
FEED_GLUCOSE_G_PER_L = 7.5

# --------------------------------------------------------------------------- #
# Quotes, verbatim from the pinned artifacts (the tests assert each is a substring)
# --------------------------------------------------------------------------- #
_Q_STRAIN = (
    "Unless otherwise stated, the yeast Saccharomyces cerevisiae CEN.PK113-7D "
    "(MATα, MAL2-8c, SUC2) was used."
)
_Q_MEDIUM = (
    "Minimal mineral medium was used, which contained 10 g of glucose, 5 g of  "
    "$(\\mathrm{NH}_{4})_{2}\\mathrm{SO}_{4}$ , 3 g of  $KH_{2}PO_{4}$  and 0.5 g of  "
    "$MgSO_{4}$  per liter, with 1 ml of trace metal solution and 1 ml of vitamin "
    "solution."
)
_Q_TRACE = (
    "The trace metal solution contained the following per liter:  "
    "$FeSO_{4}\\cdot7H_{2}O$ , 3 g;  $ZnSO_{4}\\cdot7H_{2}O$ , 4.5 g;  "
    "$CaCl_{2}\\cdot2H_{2}O$ , 4.5 g;  $MnCl_{2}\\cdot4H_{2}O$ , 1 g;  "
    "$CoCl_{2}\\cdot6H_{2}O$ , 300 mg;  $CuSO_{4}\\cdot5H_{2}O$ , 300 mg;  "
    "$Na_{2}MoO_{4}\\cdot2H_{2}O$ , 400 mg;  $H_{3}BO_{3}$ , 1 g; KI, 100 mg; and  "
    "$Na_{2}EDTA\\cdot2H_{2}O$ , 19 g (pH = 4)."
)
_Q_VITAMIN = (
    "The vitamin solution contained the following per liter: d-biotin, 50 mg; "
    "4-aminobenzoic acid, 0.2 g; Ca pantothenate, 1 g; pyridoxine-HCl, 1 g; "
    "thiamine-HCl, 1 g; nicotinic acid, 1 g; and myoinositol, 25 g (pH = 6.5)."
)
_Q_FEED = (
    "The chemostat feeding medium was the same as the minimal mineral medium except "
    "for the use of 7.5 g/l glucose was used instead of 10 g/l glucose."
)
_Q_CHEMOSTAT = (
    "All remaining cultures were carried out under glucose-limited chemostat "
    "conditions with nine different dilution rates, ranging from 0.025 to "
    "$\\sim 0.4\\mathrm{h}^{-1}$"
)
_Q_CULTURE = (
    "The chemostat cultures were performed in 1 l bioreactors with a working volume "
    "of 0.5 l under aerobic conditions (DO $>40\\%$) at $30^{\\circ}\\mathrm{C}$ and "
    "pH 4.5."
)
_Q_STEADY_STATE = (
    "To ensure that cells were growing at a steady state, chemostat cultures were run "
    "for at least five residence times before sampling."
)
_Q_TRIPLICATE = (
    "S. cerevisiae was cultured at nine different specific growth rates (from 0.025 "
    "to  $0.4\\ h^{-1}$ , Fig. 1A) in biological triplicate"
)
_Q_SINGLE_TECHNICAL = (
    "The heavy standard was analyzed with three technical replicates, and all other "
    "samples were analyzed with a single technical replicate."
)
_Q_SPIKE = "samples were spiked at a 1:1 ratio with the heavy lysine-labeled standard."
_Q_IBAQ = (
    "The heavy spike-in standard used for deriving the copy numbers was quantified "
    "using the iBAQ method as described by ref. $^{48}$ ."
)
_Q_PER_CELL = (
    "The relative ratios of individual proteins to total protein were then converted "
    "to protein concentration in the cell by multiplying the total protein content in "
    "the cell for each condition."
)
_Q_CELL_WEIGHT = (
    "The same assumption of a constant cell weight was applied for proteome absolute "
    "quantification."
)
_Q_REFERENCE_CONDITION = "a cell weight of 13 pg measured under reference conditions"
_Q_DATA_1 = (
    "Main absolute proteome data generated in this study. There are 27 samples in the "
    "whole study and corresponding to S1-S27 column."
)
_Q_DATA_1_TRIPLICATE = (
    "We carried out nine dilution rates chemostat experiments and triplicate samples "
    "were gathered for each dilution rate"
)
_Q_DATA_1_COLUMNS = (
    "Protein names are given in column “Majority protein IDs” corresponding coding "
    "gene is given in column “Gene Name”, with their belonging functional categories "
    "given in column “Categories”."
)
_Q_DATA_1_UNIT = "Protein abundance values are given with unit of molecules per cell."
_Q_DATA_3_UNIT = (
    "mRNA absolute concentrations are given with unit of molecules per cell."
)

PAPER = Provenance(
    source_uri=PAPER_MD, citation_key=CITATION_KEY, sha256=PAPER_MD_SHA256
)
DESCRIPTION = Provenance(
    source_uri=DESCRIPTION_MIRROR_RELPATH,
    citation_key=CITATION_KEY,
    sha256=DESCRIPTION_SHA256,
)
DATA_SOURCE = Provenance(
    source_uri=DATA_MIRROR_RELPATH, citation_key=CITATION_KEY, sha256=DATA_SHA256
)

#: Quotes by provenance; the tests assert each is a substring of its pinned artifact.
PAPER_QUOTES: dict[str, str] = {
    "strain": _Q_STRAIN,
    "medium": _Q_MEDIUM,
    "trace": _Q_TRACE,
    "vitamin": _Q_VITAMIN,
    "feed": _Q_FEED,
    "chemostat": _Q_CHEMOSTAT,
    "culture": _Q_CULTURE,
    "steady_state": _Q_STEADY_STATE,
    "triplicate": _Q_TRIPLICATE,
    "single_technical": _Q_SINGLE_TECHNICAL,
    "spike": _Q_SPIKE,
    "ibaq": _Q_IBAQ,
    "per_cell": _Q_PER_CELL,
    "cell_weight": _Q_CELL_WEIGHT,
    "reference_condition": _Q_REFERENCE_CONDITION,
}
DESCRIPTION_QUOTES: dict[str, str] = {
    "data_1": _Q_DATA_1,
    "data_1_triplicate": _Q_DATA_1_TRIPLICATE,
    "data_1_columns": _Q_DATA_1_COLUMNS,
    "data_1_unit": _Q_DATA_1_UNIT,
    "data_3_unit": _Q_DATA_3_UNIT,
}


def _paper(value: object, quote: str, note: str | None = None) -> SourcedValue:
    return SourcedValue(value=value, provenance=PAPER, quote=quote, note=note)


def _described(value: object, quote: str, note: str | None = None) -> SourcedValue:
    return SourcedValue(value=value, provenance=DESCRIPTION, quote=quote, note=note)


SOURCED_VALUES: dict[str, SourcedValue] = {
    "strain": _paper("CEN.PK113-7D", _Q_STRAIN),
    "temperature_c": _paper(TEMPERATURE_C, _Q_CULTURE),
    "ph": _paper(PH, _Q_CULTURE),
    "aerobicity": _paper(
        "aerobic",
        _Q_CULTURE,
        note="the dissolved oxygen is given as a lower bound, not a setpoint, so no "
        "magnitude is stored",
    ),
    "culture_mode": _paper("glucose-limited chemostat", _Q_CHEMOSTAT),
    "steady_state": _paper(
        "sampled at steady state",
        _Q_STEADY_STATE,
        note="at steady state the dilution rate equals the specific growth rate the "
        "workbook prints, which is what Environment.dilution_rate_per_hour stores",
    ),
    "growth_rates_per_hour": _described(
        list(GROWTH_RATES_PER_HOUR),
        _Q_DATA_1_TRIPLICATE,
        note="the nine values are the workbook's own second header row ('μ = 0.027h-1' "
        f".. 'μ = 0.379h-1' in {DATA_MIRROR_RELPATH}, sha256 {DATA_SHA256}), each "
        "printed over its three sample columns; they are the measured specific growth "
        "rates (Supplementary Table 6 prints each as AVG +/- SD of the triplicate), and "
        "the paper states no per-condition dilution-rate setpoint beyond 'from 0.025 to "
        "~0.4' and the reference D = 0.1, so the measured rate is the stated value",
    ),
    "feed_glucose_g_per_l": _paper(FEED_GLUCOSE_G_PER_L, _Q_FEED),
    "replicate_kind": _paper("biological", _Q_TRIPLICATE),
    "n_samples": _described(N_SAMPLES, _Q_DATA_1),
    "replicates_per_condition": _described(
        N_REPLICATES_PER_CONDITION, _Q_DATA_1_TRIPLICATE
    ),
    "technical_replicates_per_sample": _paper(1, _Q_SINGLE_TECHNICAL),
    "protein_key_column": _described(COL_ACCESSION, _Q_DATA_1_COLUMNS),
    "unit": _described("molecules per cell", _Q_DATA_1_UNIT),
    "quantification_spike_in": _paper(
        "heavy lysine-labeled internal standard, 1:1", _Q_SPIKE
    ),
    "quantification_ibaq": _paper("iBAQ against the UPS2 protein mix", _Q_IBAQ),
    "per_cell_conversion": _paper(
        "protein fraction times total protein content per cell", _Q_PER_CELL
    ),
    "constant_cell_weight": _paper(
        "13 pg per cell assumed at every specific growth rate",
        _Q_CELL_WEIGHT,
        note=f"the Methods state the value in the preceding sentences: "
        f"'{_Q_REFERENCE_CONDITION}'",
    ),
    "transcriptome_unit_not_stored": _described(
        "molecules per cell",
        _Q_DATA_3_UNIT,
        note=f"{UNSTORED_TRANSCRIPTOME_FILE}: {UNSTORED_TRANSCRIPTOME_PROFILES} "
        f"profiles of {UNSTORED_TRANSCRIPTOME_MRNAS} mRNAs, not transcripts per "
        "million, so the served RNA-seq leaf does not state them",
    ),
}

#: The typed absence on a record's SE map: one sample has no dispersion.
RECORD_SE_GAP = ProvenanceGap(
    field="protein_abundance_se",
    reason=ProvenanceGapReason.not_applicable_single_measurement,
    note="one sample's one value per protein: a single measurement has no standard "
    "error",
)
#: The typed absence on a reference's SE map: the release prints no dispersion.
REFERENCE_SE_GAP = ProvenanceGap(
    field="protein_abundance_se",
    reason=ProvenanceGapReason.not_reported_by_primary,
    looked_in=DATA_SOURCE,
    note="Supplementary Data 1 prints the 27 sample columns and no aggregate or "
    "dispersion column; the reference is the mean of the condition's samples computed "
    "from those columns, and the samples it summarizes are records",
)


# --------------------------------------------------------------------------- #
# The medium
# --------------------------------------------------------------------------- #
_GL = ConcentrationUnit.g_per_l
_SALT = MediaComponentRole.bulk_salt
_TRACE = MediaComponentRole.trace_element
_VITAMIN = MediaComponentRole.vitamin

#: (compound label, role, g/l in the medium, the source's own token).
_BASE_COMPONENTS: tuple[tuple[str, MediaComponentRole, float, str], ...] = (
    ("ammonium sulfate", MediaComponentRole.nitrogen_source, 5.0, "(NH4)2SO4, 5 g"),
    ("potassium dihydrogen phosphate", _SALT, 3.0, "KH2PO4, 3 g"),
    ("magnesium sulfate", _SALT, 0.5, "MgSO4, 0.5 g"),
)
#: (compound label, role, g per liter of STOCK, the source's own token).
_TRACE_STOCK: tuple[tuple[str, MediaComponentRole, float, str], ...] = (
    ("iron(II) sulfate heptahydrate", _TRACE, 3.0, "FeSO4.7H2O, 3 g"),
    ("zinc sulfate heptahydrate", _TRACE, 4.5, "ZnSO4.7H2O, 4.5 g"),
    ("calcium chloride dihydrate", _TRACE, 4.5, "CaCl2.2H2O, 4.5 g"),
    ("manganese(II) chloride tetrahydrate", _TRACE, 1.0, "MnCl2.4H2O, 1 g"),
    ("cobalt(II) chloride hexahydrate", _TRACE, 0.3, "CoCl2.6H2O, 300 mg"),
    ("copper(II) sulfate pentahydrate", _TRACE, 0.3, "CuSO4.5H2O, 300 mg"),
    ("sodium molybdate dihydrate", _TRACE, 0.4, "Na2MoO4.2H2O, 400 mg"),
    ("boric acid", _TRACE, 1.0, "H3BO3, 1 g"),
    ("potassium iodide", _TRACE, 0.1, "KI, 100 mg"),
    ("disodium EDTA dihydrate", MediaComponentRole.other, 19.0, "Na2EDTA.2H2O, 19 g"),
)
_VITAMIN_STOCK: tuple[tuple[str, MediaComponentRole, float, str], ...] = (
    ("biotin", _VITAMIN, 0.05, "d-biotin, 50 mg"),
    ("4-aminobenzoic acid", _VITAMIN, 0.2, "4-aminobenzoic acid, 0.2 g"),
    ("calcium pantothenate", _VITAMIN, 1.0, "Ca pantothenate, 1 g"),
    ("pyridoxine hydrochloride", _VITAMIN, 1.0, "pyridoxine-HCl, 1 g"),
    ("thiamine hydrochloride", _VITAMIN, 1.0, "thiamine-HCl, 1 g"),
    ("nicotinic acid", _VITAMIN, 1.0, "nicotinic acid, 1 g"),
    ("myo-inositol", _VITAMIN, 25.0, "myoinositol, 25 g"),
)
#: Liters of each stock per liter of medium ("1 ml of ... solution" per liter).
STOCK_L_PER_L = 0.001


def _component(
    label: str,
    role: MediaComponentRole,
    g_per_l: float,
    statements: list[SourcedValue],
    note: str,
) -> MediaComponent:
    return MediaComponent(
        compound=resolved_compound(label),
        role=role,
        concentration=Concentration(value=g_per_l, unit=_GL),
        provenance=statements,
        note=note,
    )


def _stock_components(
    stock: Sequence[tuple[str, MediaComponentRole, float, str]],
    quote: str,
    stock_name: str,
) -> list[MediaComponent]:
    """A stock's ingredients at their final concentration, 1 ml of stock per liter."""
    out: list[MediaComponent] = []
    for label, role, stock_g_per_l, token in stock:
        final = round(stock_g_per_l * STOCK_L_PER_L, 9)
        out.append(
            _component(
                label,
                role,
                final,
                [_paper(stock_g_per_l, quote), _paper(STOCK_L_PER_L, _Q_MEDIUM)],
                f"source: '{token}' per liter of {stock_name}, 1 ml of which goes "
                f"into a liter of medium ({stock_g_per_l} g/l x 0.001 = {final} g/l)",
            )
        )
    return out


def chemostat_feed_medium() -> Media:
    """The chemostat feed: the minimal mineral medium with 7.5 g/l glucose."""
    components = [
        _component(
            "D-glucose",
            MediaComponentRole.carbon_source,
            FEED_GLUCOSE_G_PER_L,
            [_paper(FEED_GLUCOSE_G_PER_L, _Q_FEED)],
            "the growth-limiting nutrient; the batch medium's 10 g/l is replaced by "
            "7.5 g/l in the feed",
        ),
        *(
            _component(label, role, value, [_paper(value, _Q_MEDIUM)], token)
            for label, role, value, token in _BASE_COMPONENTS
        ),
        *_stock_components(_TRACE_STOCK, _Q_TRACE, "trace metal solution"),
        *_stock_components(_VITAMIN_STOCK, _Q_VITAMIN, "vitamin solution"),
    ]
    return Media(
        name="chemostat feeding medium (minimal mineral medium, 7.5 g/l glucose)",
        state="liquid",
        is_synthetic=True,
        components=components,
        provenance=[
            _paper("minimal mineral medium", _Q_MEDIUM),
            _paper("chemostat feeding medium", _Q_FEED),
        ],
    )


def build_environment(growth_rate_per_hour: float, media: Media) -> Environment:
    """The steady-state chemostat of one specific growth rate."""
    return Environment(
        media=media,
        temperature=Temperature(value=TEMPERATURE_C),
        perturbations=[
            EnvironmentPhysicalPerturbation(
                factor=PhysicalFactor.ph,
                magnitude=Concentration(value=PH, unit=ConcentrationUnit.ph),
            )
        ],
        aerobicity=str(SOURCED_VALUES["aerobicity"].value),
        dilution_rate_per_hour=growth_rate_per_hour,
    )


def reference_genome() -> ReferenceGenome:
    """CEN.PK113-7D, the strain the deposited assembly set is the sequence of."""
    return ReferenceGenome(
        species="Saccharomyces cerevisiae",
        strain=str(SOURCED_VALUES["strain"].value),
        ploidy="haploid",
        assembly_set=SCEREVISIAE_CENPK113_7D,
        assembly_accession=SCEREVISIAE_CENPK113_7D_GENBANK_ACCESSION,
    )


def publication() -> Publication:
    """The article, by its DOI."""
    return Publication(doi=PAPER_DOI, doi_url=f"https://doi.org/{PAPER_DOI}")


# --------------------------------------------------------------------------- #
# Reading Supplementary Data 1
# --------------------------------------------------------------------------- #
class ReleaseShapeError(ValueError):
    """The workbook is not laid out the way this loader reads it."""


class SampleSpec(BaseModel):
    """One sample column and the specific growth rate printed over its triple."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    sample: str = Field(description="the column header, verbatim (S1 .. S27)")
    growth_rate_label: str = Field(description="the second header row's cell, verbatim")
    growth_rate_per_hour: float
    position: int = Field(description="1-based position inside the triple")


class ProteinRow(BaseModel):
    """One Supplementary Data 1 row: its identifiers and every quantified sample."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    row_number: int = Field(description="the release's own first-column row index")
    accession: str = Field(description="the Majority protein IDs cell, verbatim")
    released_gene: str = Field(
        description="the Gene Name cell as text; a date cell as its ISO date"
    )
    gene_cell_is_date: bool = Field(
        description="True where the Gene Name cell holds a date, not text"
    )
    category: str | None = Field(description="the Categories cell, verbatim")
    abundance: dict[str, float] = Field(
        description="sample -> molecules per cell; a sample with an empty cell is "
        "not a key"
    )


class ProteomeTable(BaseModel):
    """Supplementary Data 1 as read: the 27 sample columns and every protein row."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    samples: tuple[SampleSpec, ...]
    rows: tuple[ProteinRow, ...]
    empty_cells: int

    def samples_by_growth_rate(self) -> dict[float, tuple[str, ...]]:
        """``{specific growth rate: its sample columns}``, in sheet order."""
        out: dict[float, list[str]] = {}
        for spec in self.samples:
            out.setdefault(spec.growth_rate_per_hour, []).append(spec.sample)
        return {rate: tuple(names) for rate, names in out.items()}


def _sample_specs(header: Sequence[Any], labels: Sequence[Any]) -> list[SampleSpec]:
    """The sample columns from the two header rows, checked against the declaration."""
    expected = [None, COL_ACCESSION, COL_GENE, *SAMPLES, COL_CATEGORY]
    if list(header) != expected:
        raise ReleaseShapeError(f"header row is {list(header)}, expected {expected}")
    specs: list[SampleSpec] = []
    label = ""
    for offset, sample in enumerate(SAMPLES):
        position = offset % N_REPLICATES_PER_CONDITION + 1
        cell = labels[3 + offset]
        if position == 1:
            # the label sits in the first cell of a merged triple
            match = GROWTH_RATE_LABEL.match(str(cell))
            if match is None:
                raise ReleaseShapeError(
                    f"no specific growth rate over {sample}: {cell!r}"
                )
            label = str(cell)
        elif cell is not None:
            raise ReleaseShapeError(f"unexpected label over {sample}: {cell!r}")
        rate = float(label.removeprefix("μ = ").removesuffix("h-1"))
        specs.append(
            SampleSpec(
                sample=sample,
                growth_rate_label=label,
                growth_rate_per_hour=rate,
                position=position,
            )
        )
    rates = tuple(dict.fromkeys(spec.growth_rate_per_hour for spec in specs))
    if rates != GROWTH_RATES_PER_HOUR:
        raise ReleaseShapeError(
            f"specific growth rates {rates}, the module states {GROWTH_RATES_PER_HOUR}"
        )
    return specs


def _protein_row(cells: Sequence[Any]) -> tuple[ProteinRow, int]:
    """One data row and its count of empty sample cells."""
    index, accession, gene = cells[0], cells[1], cells[2]
    if not isinstance(index, int) or not isinstance(accession, str):
        raise ReleaseShapeError(f"row without an index or an accession: {cells[:3]}")
    is_date = isinstance(gene, datetime.datetime)
    if not is_date and not isinstance(gene, str):
        raise ReleaseShapeError(f"row {index}: Gene Name cell is {gene!r}")
    abundance: dict[str, float] = {}
    empty = 0
    for sample, cell in zip(SAMPLES, cells[3 : 3 + N_SAMPLES], strict=True):
        if cell is None:
            empty += 1
            continue
        if isinstance(cell, bool) or not isinstance(cell, (int, float)):
            raise ReleaseShapeError(f"row {index}, {sample}: non-numeric cell {cell!r}")
        if not math.isfinite(cell):
            raise ReleaseShapeError(f"row {index}, {sample}: non-finite cell {cell!r}")
        abundance[sample] = float(cell)
    category = cells[3 + N_SAMPLES]
    return (
        ProteinRow(
            row_number=index,
            accession=accession,
            released_gene=gene.date().isoformat() if is_date else gene,
            gene_cell_is_date=is_date,
            category=None if category is None else str(category),
            abundance=abundance,
        ),
        empty,
    )


def read_proteome(path: str | Path) -> ProteomeTable:
    """Read Supplementary Data 1: every row, every sample cell, nothing filtered."""
    book = openpyxl.load_workbook(path, read_only=True, data_only=True)
    try:
        if book.sheetnames != [SHEET]:
            raise ReleaseShapeError(f"sheets {book.sheetnames}, expected [{SHEET!r}]")
        width = 4 + N_SAMPLES
        raw = [
            tuple(row[:width]) + (None,) * (width - len(row))
            for row in book[SHEET].iter_rows(values_only=True)
        ]
    finally:
        book.close()
    specs = _sample_specs(raw[0], raw[1])
    rows: list[ProteinRow] = []
    empty_cells = 0
    for cells in raw[2:]:
        row, empty = _protein_row(cells)
        rows.append(row)
        empty_cells += empty
    accessions = [row.accession for row in rows]
    if len(set(accessions)) != len(accessions):
        raise ReleaseShapeError("Majority protein IDs repeats an accession")
    return ProteomeTable(
        samples=tuple(specs), rows=tuple(rows), empty_cells=empty_cells
    )


def description_text(path: str | Path) -> str:
    """The text of the description document, one line per paragraph.

    A ``.docx`` is a zip of XML; the text is the ``w:t`` runs of each ``w:p``, joined.
    """
    with zipfile.ZipFile(path) as archive:
        xml = archive.read("word/document.xml").decode("utf-8")
    paragraphs = re.findall(r"<w:p[ >].*?</w:p>", xml, flags=re.S)
    return "\n".join(
        "".join(
            html.unescape(run)
            for run in re.findall(r"<w:t(?: [^>]*)?>(.*?)</w:t>", paragraph, flags=re.S)
        )
        for paragraph in paragraphs
    )


# --------------------------------------------------------------------------- #
# Phenotypes
# --------------------------------------------------------------------------- #
def sample_phenotype(table: ProteomeTable, sample: str) -> ProteinAbundancePhenotype:
    """One sample's released column: every protein it quantifies, verbatim."""
    abundance = {
        row.accession: row.abundance[sample]
        for row in table.rows
        if sample in row.abundance
    }
    return ProteinAbundancePhenotype(
        protein_abundance=abundance,
        protein_abundance_se=None,
        n_replicates=dict.fromkeys(abundance, 1),
        measurement_type=MEASUREMENT_TYPE,
        replicate_id=sample,
        provenance_gaps=[RECORD_SE_GAP],
    )


def condition_reference_phenotype(
    table: ProteomeTable, samples: Sequence[str], keys: Sequence[str]
) -> ProteinAbundancePhenotype:
    """The mean of one condition's samples over ``keys``, each over the samples that
    quantify the protein.

    ``keys`` is one record's own key set and ``samples`` holds that record's sample, so
    every key has at least one value; a key with none stops the build.
    """
    wanted = set(keys)
    abundance: dict[str, float] = {}
    counts: dict[str, int] = {}
    for row in table.rows:
        if row.accession not in wanted:
            continue
        values = [row.abundance[s] for s in samples if s in row.abundance]
        if not values:
            raise RuntimeError(
                f"{row.accession}: no sample of {list(samples)} quantifies it"
            )
        abundance[row.accession] = statistics.fmean(values)
        counts[row.accession] = len(values)
    missing = wanted - set(abundance)
    if missing:
        raise RuntimeError(f"keys not in Supplementary Data 1: {sorted(missing)[:5]}")
    return ProteinAbundancePhenotype(
        protein_abundance=abundance,
        protein_abundance_se=None,
        n_replicates=counts,
        measurement_type=MEASUREMENT_TYPE,
        replicate_id=None,
        provenance_gaps=[REFERENCE_SE_GAP],
    )


# --------------------------------------------------------------------------- #
# Mirror access
# --------------------------------------------------------------------------- #
def _data_root() -> str:
    return os.environ["DATA_ROOT"]


def raw_mirror_dir(data_root: str | None = None) -> Path:
    """``$DATA_ROOT/torchcell-raw/xiaProteomeAllocationsChange2022``."""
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
# The dataset
# --------------------------------------------------------------------------- #
@register_dataset
class ProteomeXia2022Dataset(ExperimentDataset):
    """CEN.PK113-7D absolute proteome, one record per chemostat sample."""

    organism = Organism.scerevisiae

    def __init__(
        self,
        root: str = DATASET_ROOT_REL,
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
        return ProteinAbundanceExperiment

    @property
    def reference_class(self) -> type[ExperimentReference]:
        """Experiment-reference schema class produced by this dataset."""
        return ProteinAbundanceExperimentReference

    @property
    def raw_file_names(self) -> list[str]:
        """The one consumed file, linked from the raw mirror."""
        return [DATA_FILENAME]

    def download(self) -> None:
        """Link the mirrored workbook into ``raw/`` after checking manifest and sha256."""
        data_root = _data_root()
        manifest = load_manifest(data_root)
        check_manifest_pin(
            DATA_MIRROR_RELPATH,
            manifest_sha256(manifest, DATA_MIRROR_RELPATH),
            DATA_SHA256,
        )
        src = raw_mirror_dir(data_root) / DATA_MIRROR_RELPATH
        if not src.exists():
            raise RuntimeError(f"required raw artifact missing from mirror: {src}")
        os.makedirs(self.raw_dir, exist_ok=True)
        link_verified(src, osp.join(self.raw_dir, DATA_FILENAME), DATA_SHA256)

    def compute_gene_set(self) -> GeneSet:
        """The protein keys the stored profiles carry (every record is wild type)."""
        if self.env is None:
            self._init_db()
        genes = GeneSet()
        with self.env.begin() as txn:
            for _, value in txn.cursor():
                record = pickle.loads(value)
                genes.update(record["experiment"]["phenotype"]["protein_abundance"])
        self.close_lmdb()
        return genes

    @post_process
    def process(self) -> None:
        """Build one record per sample column and write the LMDB."""
        verify_raw_files(self.raw_dir, {DATA_FILENAME: DATA_SHA256})
        table = read_proteome(osp.join(self.raw_dir, DATA_FILENAME))
        by_rate = table.samples_by_growth_rate()
        media = chemostat_feed_medium()
        environments = {rate: build_environment(rate, media) for rate in by_rate}
        genome = reference_genome()
        pub = publication()

        os.makedirs(self.preprocess_dir, exist_ok=True)
        os.makedirs(self.processed_dir, exist_ok=True)
        env, interned_env = self._open_write_lmdb(osp.join(self.processed_dir, "lmdb"))
        records: list[dict[str, Any]] = []
        index = 0
        with env.begin(write=True) as txn, interned_env.begin(write=True) as itxn:
            for spec in tqdm(table.samples, desc="xia2022 samples"):
                rate = spec.growth_rate_per_hour
                phenotype = sample_phenotype(table, spec.sample)
                experiment = ProteinAbundanceExperiment(
                    dataset_name=self.name,
                    genotype=Genotype(perturbations=[]),
                    environment=environments[rate],
                    phenotype=phenotype,
                )
                reference = ProteinAbundanceExperimentReference(
                    dataset_name=self.name,
                    genome_reference=genome,
                    environment_reference=environments[rate],
                    phenotype_reference=condition_reference_phenotype(
                        table, by_rate[rate], list(phenotype.protein_abundance)
                    ),
                )
                txn.put(
                    f"{index}".encode(),
                    self._intern_record(experiment, reference, pub, itxn),
                )
                index += 1
                records.append(
                    {
                        "sample": spec.sample,
                        "growth_rate_label": spec.growth_rate_label,
                        "dilution_rate_per_hour": rate,
                        "position_in_triple": spec.position,
                        "n_protein_keys": len(phenotype.protein_abundance),
                    }
                )
        env.close()
        interned_env.close()
        self._write_ledgers(table, records)
        log.info(
            "Xia 2022 Supplementary Data 1: %d sample records over %d protein rows",
            index,
            len(table.rows),
        )

    def _write_ledgers(
        self, table: ProteomeTable, records: Sequence[Mapping[str, Any]]
    ) -> None:
        """The retention ledger, the sourcing table and the identifier table."""
        out = Path(self.preprocess_dir)
        stored_values = sum(int(r["n_protein_keys"]) for r in records)
        (out / "dropped_records.json").write_text(
            json.dumps(
                {
                    "dataset": self.name,
                    "source_sample_columns": len(table.samples),
                    "kept_records": len(records),
                    "source_protein_rows": len(table.rows),
                    "kept_protein_rows": len(table.rows),
                    "source_values": stored_values,
                    "source_empty_cells": table.empty_cells,
                    "kept_values": stored_values,
                    "dropped_values": 0,
                    "not_stored": {
                        "file": UNSTORED_TRANSCRIPTOME_FILE,
                        "profiles": UNSTORED_TRANSCRIPTOME_PROFILES,
                        "mrnas": UNSTORED_TRANSCRIPTOME_MRNAS,
                        "rule": "no_served_leaf_for_mrna_molecules_per_cell",
                        "description": (
                            "Supplementary Data 3 releases absolute mRNA levels in "
                            "molecules per cell, one profile per specific growth "
                            "rate; RNASeqExpressionPhenotype stores transcripts per "
                            "million with read counts, so the nine profiles need a "
                            "new leaf and wait for an owner decision"
                        ),
                    },
                    "also_not_stored": list(ALSO_NOT_STORED),
                    "notes": [
                        "an empty sample cell is a key absence in that sample's "
                        "record, never a stored zero",
                        "every record's reference is the mean of its own "
                        "condition's samples, projected onto the record's keys",
                    ],
                },
                indent=2,
            )
        )
        (out / "sourced_values.json").write_text(
            json.dumps(
                {
                    name: value.model_dump(mode="json")
                    for name, value in SOURCED_VALUES.items()
                },
                indent=2,
            )
        )
        pd.DataFrame(list(records)).to_csv(out / "records.csv", index=False)
        pd.DataFrame(
            [
                {
                    "row_number": row.row_number,
                    "stored_key": row.accession,
                    "released_gene_name": row.released_gene,
                    "gene_cell_is_date": row.gene_cell_is_date,
                    "released_category": row.category,
                    "n_samples_quantified": len(row.abundance),
                }
                for row in table.rows
            ]
        ).to_csv(out / "protein_identifiers.csv", index=False)

    def preprocess_raw(self, df: Any, preprocess: dict[str, Any] | None = None) -> Any:
        """Preprocessing is handled inside process() for this dataset."""
        return df

    def create_experiment(self) -> None:
        """Experiment construction is handled inline in process() for this dataset."""
        raise NotImplementedError


def main() -> None:
    """Build or load the dataset under ``$DATA_ROOT``."""
    from dotenv import load_dotenv

    load_dotenv()
    dataset = ProteomeXia2022Dataset(root=osp.join(_data_root(), DATASET_ROOT_REL))
    print(f"proteome_xia2022 len = {len(dataset)}")


if __name__ == "__main__":
    main()
