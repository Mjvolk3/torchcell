# torchcell/datasets/scerevisiae/tengolics2024
# [[torchcell.datasets.scerevisiae.tengolics2024]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/datasets/scerevisiae/tengolics2024
# Test file: tests/torchcell/datasets/scerevisiae/test_tengolics2024.py
"""Tengolics 2024 metabolomes of wild and domesticated S. cerevisiae isolates.

Tengolics et al. 2024 (PNAS 121:e2313354121, doi:10.1073/pnas.2313354121) measured the
intracellular metabolome of natural yeast isolates grown in liquid SD medium at 25 C to
mid-exponential phase, with three assays, each released as one workbook:

- Dataset S1 (``si2.xlsx``): 19 amino acids by targeted LC-MS
  (``AminoAcidTengolics2024Dataset``).
- Dataset S2 (``si3.xlsx``): 78 putative metabolites by non-targeted flow-injection
  high-resolution MS (``UntargetedMetabolomeTengolics2024Dataset``). The key of a level
  is the released ``Putative metabolites`` string (candidates joined by ``|``).
- Dataset S3 (``si4.xlsx``): 7 TCA cycle intermediates and pyruvate by targeted
  LC-MS/MS (``TcaMetaboliteTengolics2024Dataset``).

WHAT A RECORD IS. Every workbook has a ``Strain-level data`` sheet ("Average of
replicates") and a ``Replicate-level data`` sheet ("Data of individual replicates"), and
each sheet has one row per (strain, metabolite) or (strain, metabolite, replicate) with
one or two value columns. A record is one PROFILE: the values of every metabolite of the
workbook in one value column, for one strain (a strain-level record, ``replicate_id``
None) or for one replicate culture of one strain (a replicate record, ``replicate_id``
set, ``n_replicates`` 1 per metabolite). Each value column is its own
``measurement_type`` and is never converted into another (``WORKBOOKS``). No value is
averaged, filtered or deduplicated: the 57 byte-identical replicate rows of Dataset S1
are 57 stored values.

The strain-level values are stored as released and are NOT recomputed from the replicate
rows. Measured on the pinned bytes, Dataset S3's strain-level value is the median of the
strain's replicate rows (to 1e-14), while the strain-level values of Datasets S1 and S2
are neither the mean nor the median of the released replicate rows (largest difference
0.64 and 0.68 on the log-scale column), so they are a separate released statistic.

WHICH ROWS ARE ONE CULTURE (``assign_cultures``). The replicate sheets print no
replicate label, so ``replicate_id`` is the culture's 1-based position among the
strain's cultures, and the release supports the grouping differently per workbook:

- Dataset S2: the k-th row of every (strain, metabolite) block carries the same released
  ``OD`` and ``Batch`` (629 of 629 cultures), which ``process`` asserts.
- Dataset S3: the rows of a metabolite block are in a different order per metabolite, so
  a culture is the strain's rows sharing one released ``OD`` (cultures ranked by OD); the
  OD multiset is identical across the 8 metabolites for every strain, which ``process``
  asserts. 11 (strain, OD) pairs are shared by TWO cultures (22 of 336 cultures, 14 of
  them S. cerevisiae cultures that are stored). For those the release does not say which
  of the two same-OD cultures a value belongs to; rows are paired in release order, the
  cultures are counted in the ledger (``n_cultures_with_tied_od``), and every released
  value is still stored under its strain and metabolite. FLAGGED for review.
- Dataset S1: the sheet has neither OD nor batch, so the k-th row of every (strain,
  metabolite) block in release order is culture k. The support is measured: the
  OD-normalization offset ``ln(PQN) - OD normalized`` of a culture is set by the
  culture, so the cultures x metabolites matrix of offsets has rank 3 under this
  grouping (19 when rows are permuted within their blocks), and ``process`` refuses a
  higher rank (``od_offset_rank``). The same check runs on Datasets S2 and S3 (rank 3
  and 1; 78 and 8 when permuted). It cannot separate two cultures of one strain that
  share an OD, which is why the Dataset S3 ties stay flagged.

GENOTYPE. Each stored strain is a Peter 2018 isolate, named by the release itself:
Dataset S6 (``si7.xlsx``) gives each strain's ``Strain id used in Peter et al. 2018``.
The genotype is built by ``torchcell.sequence.natural_isolate`` exactly as in the Caudal
2024, Muenzner 2024 and De Chiara 2022 stores and is interned once per isolate.

HELD OUT, COUNTED, NEVER SILENT (``preprocess/release_ledger.json``). A record needs a
host with a sequence and an annotation. Two groups of released rows have none in the
genomes tier and are not stored; the owner decides whether they enter:

- strains of other species (S. paradoxus, S. kudriavzevii, S. mikatae, S. arboricola,
  S. eubayanus, S. jurei, S. castelli, S. uvarum, Kazachstania saulgeensis): Dataset S6
  gives them no Peter 2018 id, or does not list them (``Suva_PJS_9``);
- six S. cerevisiae strains that Dataset S6 does not list (``Scer_CBS8291``,
  ``Scer_CEY646``, ``Scer_CEY649``, ``Scer_CEY651``, ``Scer_HE007``,
  ``Scer_UWOPS05_227_2``), so the release states no genome for them. No name is looked up
  in another table to find one.

RELEASED COLUMNS THE RECORD HAS NO FIELD FOR. ``MetabolitePhenotype`` holds levels, so
these released columns are written to ``preprocess/data.csv`` (per stored record:
``OD``, ``Batch``) or left in the pinned workbook, and are not on a record: the culture
``OD`` and ``Batch``; the strain-level ``OD``, ``Growth rate`` / ``growth_rate``,
``T0 OD``, ``Stationer OD`` and ``Growth state``; ``domesticated`` and ``Population``;
and Dataset S2's ``KEGG ids of putative metabolites``. ``target_metabolite_ids`` is
None (the Yeast9 mapping is deferred). The release states no concentration unit.

REPLICATE COUNT OF A STRAIN-LEVEL RECORD. ``n_replicates`` is COUNTED: the replicate
rows the same workbook releases for that (strain, metabolite). Dataset S1's replicate
sheet covers only 37 of the 71 strains of its strain-level sheet (34 S. cerevisiae
isolates of the 54), and the paper states no replicate count for the amino-acid assay,
so the 20 S. cerevisiae strains with no replicate rows carry the LOWEST count the sheet
releases for any strain (6; the sheet releases 6 to 16), the conservative end.
``n_replicates`` is required and cannot be a typed gap, so this is a documented
representative, FLAGGED for review and counted in the ledger
(``n_strain_level_profiles_with_unreleased_replicate_count``).

REFERENCE. No S288C control was measured, so each record's ``phenotype_reference`` is
the POPULATION MEAN over the stored profiles of its layer and measurement type (the
Caudal 2024 convention), with the standard error of that mean and the number of profiles
averaged; it is not a centered zero.

Sources (sha256-pinned in the raw mirror ``$DATA_ROOT/torchcell-raw/
tengolicsMetabolicDomesticationSyndrome2024/si/``; retrieved from the PMC open-access
bucket, ``PMC10945815.1``): ``si2.xlsx``, ``si3.xlsx``, ``si4.xlsx`` (Datasets S1 to S3)
and ``si7.xlsx`` (Dataset S6), plus the six Peter 2018 genomes-tier files of
``natural_isolate.GENOTYPE_FILES``.
"""

from __future__ import annotations

import logging
import math
import os
import os.path as osp
import pickle
from collections import Counter
from collections.abc import Callable, Iterator
from enum import StrEnum
from typing import Any, ClassVar, NamedTuple

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict
from tqdm import tqdm

from torchcell.data import (
    ExperimentDataset,
    Organism,
    copy_verified,
    post_process,
    verify_raw_files,
    verify_sha256,
)
from torchcell.data.data import compute_sha256_hash
from torchcell.data.experiment_dataset import canonical_json
from torchcell.datamodels.compound_identity import resolved_compound
from torchcell.datamodels.schema import (
    ComponentDefinition,
    Compound,
    Concentration,
    ConcentrationUnit,
    DeletionPerturbation,
    Environment,
    Experiment,
    ExperimentReference,
    Genotype,
    Media,
    MediaComponent,
    MediaComponentRole,
    MetaboliteExperiment,
    MetaboliteExperimentReference,
    MetabolitePhenotype,
    NaturalGeneAbsencePerturbation,
    NaturalGenePresencePerturbation,
    NaturalIsolateDescriptor,
    NaturalLossOfFunctionPerturbation,
    Publication,
    ReferenceGenome,
    SequenceVariantPerturbation,
    Temperature,
)
from torchcell.datasets.dataset_registry import register_dataset
from torchcell.sequence.genome.registry import (
    PETER2018_1011,
    SGD_S288C_R64,
    SGD_S288C_R64_GENBANK_ACCESSION,
    load_genome_manifest,
)
from torchcell.sequence.natural_isolate import (
    GENOTYPE_FILES,
    NaturalIsolateGenotypes,
    genotype_isolate,
    link_genotype_files,
    panel_isolates,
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

CITATION_KEY = "tengolicsMetabolicDomesticationSyndrome2024"
DOI = "10.1073/pnas.2313354121"
SPECIES = "Saccharomyces cerevisiae"
RAW_MIRROR_REL = f"torchcell-raw/{CITATION_KEY}"

#: MinerU OCR of the article and of the SI appendix in the literature mirror.
PAPER_MD = "paper.md"
PAPER_MD_SHA256 = "e67f0e4e9738c04b86bb67e1d32e03aa72a617d5a5b2ba8a130f379768b494aa"
SI_MD = "si/si1.md"
SI_MD_SHA256 = "80ecdb8ebc8deb9efdf58a25613503750ec7cc939c420373c7420bb447a06717"

#: Dataset S6, the strain list: the release's own strain -> Peter 2018 isolate id.
STRAINS_FILENAME = "si7.xlsx"
STRAINS_SHA256 = "b1b5137941755891dfc86e0e6a74d25e0341f1723898a2099a2516592183d87f"
STRAIN_ID = "Unique strain id used in the study"
PETER_ID = "Strain id used in Peter et al. 2018"

#: The classes an isolate genotype holds, built in ``torchcell.sequence.natural_isolate``.
#: Named here because the schema-impact closure of this loader is read from this file's
#: own imports: a change to any of them must re-stale these stores.
GENOTYPE_CLASSES = (
    SequenceVariantPerturbation,
    NaturalGenePresencePerturbation,
    NaturalGeneAbsencePerturbation,
    DeletionPerturbation,
    NaturalLossOfFunctionPerturbation,
    NaturalIsolateDescriptor,
)
GENOTYPE_LEDGER = "natural_isolate_genotype_ledger.json"
RELEASE_LEDGER = "release_ledger.json"

#: The largest rank of the OD-normalization offsets under the loader's grouping of rows
#: into cultures, measured on the pinned bytes: 3 for Dataset S1 (19 metabolites, 319
#: cultures) and Dataset S2 (78 metabolites, 629 cultures), 1 for Dataset S3 (8
#: metabolites, 336 cultures). Rows permuted within their (strain, metabolite) blocks
#: give 19, 78 and 8.
MAX_OFFSET_RANK = 3
_RANK_TOLERANCE = 1e-6


# --------------------------------------------------------------------------- #
# Sourced values
# --------------------------------------------------------------------------- #
def _paper_sv(value: object, quote: str, line: int, note: str) -> SourcedValue:
    """A SourcedValue pinned to the mirrored main text (``paper.md``)."""
    return SourcedValue(
        value=value,
        provenance=Provenance(
            source_uri=PAPER_MD,
            citation_key=CITATION_KEY,
            sha256=PAPER_MD_SHA256,
            page=f"paper.md line {line}",
        ),
        quote=quote,
        note=note,
    )


def _si_sv(value: object, quote: str, line: int, note: str) -> SourcedValue:
    """A SourcedValue pinned to the mirrored SI appendix (``si/si1.md``)."""
    return SourcedValue(
        value=value,
        provenance=Provenance(
            source_uri=SI_MD,
            citation_key=CITATION_KEY,
            sha256=SI_MD_SHA256,
            page=f"si/si1.md line {line}",
        ),
        quote=quote,
        note=note,
    )


def _sheet_sv(
    value: object, quote: str, filename: str, sha256: str, sheet: str, note: str
) -> SourcedValue:
    """A SourcedValue pinned to a description sheet of a released workbook."""
    return SourcedValue(
        value=value,
        provenance=Provenance(
            source_uri=f"si/{filename}",
            citation_key=CITATION_KEY,
            sha256=sha256,
            page=f"sheet {sheet!r}",
        ),
        quote=quote,
        note=note,
    )


MEDIUM_RECIPE_QUOTE = (
    "synthetic dextrose (SD) medium (0.145%yeast nitrogen base minus amino acids/0.5% "
    "ammonium sulfate, and 2% glucose + 2% agar)"
)
CULTURE_QUOTE = (
    "cultivated for 10 h at 25 °C (until the mid-exponential phase) in a Heidolph "
    "Titramax 1000 vibrating plate shaker incubator at 900 rpm."
)
UNTARGETED_CULTURE_QUOTE = (
    "was cultivated at 25 °C in the same way as for amino acid quantification."
)
TCA_CULTURE_QUOTE = (
    "We cultivated 1100 µl culture/sample as for amino acid quantification."
)
NORMALIZATION_QUOTE = (
    "Metabolic concentration data were normalized using i) probabilistic quotient "
    "normalization (PQN) to control for biomass amount and extraction efficiency "
    "differences between replicates and ii) linear regression between OD at the time "
    "of sampling and metabolite intensities to control for potential intensity "
    "differences stemming from growth differences (32)."
)
UNTARGETED_NORMALIZATION_QUOTE = (
    "Intensities were normalized as in amino acid quantification, i.e., using PQN "
    "normalization and linear regression between OD at the time of sampling and "
    "metabolite intensities (32)."
)
TCA_NORMALIZATION_QUOTE = (
    "Intensities were normalized as in amino acid quantification, i.e. using PQN "
    "normalization and linear regression between optical density at the time of "
    "sampling and metabolite intensities (3)."
)
BATCH_REPLICATES_QUOTE = (
    "In one experimental batch, 4 replicates were cultivated and measured."
)
TCA_BATCH_REPLICATES_QUOTE = (
    "In one experimental batch 4 replicates were cultivated and measured."
)
STRAINS_QUOTE = (
    "S. cerevisiae isolates included in this project were sequenced and analyzed "
    "previously (52) and provided by Gianni Liti."
)
PUTATIVE_QUOTE = (
    "We assigned putative metabolite to the measured ions using a high-quality "
    "genome-scale reconstruction of yeast metabolism (34, 59) based on their exact "
    "masses and only considering deprotonation."
)

SOURCED_VALUES: dict[str, SourcedValue] = {
    "medium_recipe": _paper_sv(
        "SD: 0.145% yeast nitrogen base minus amino acids, 0.5% ammonium sulfate, "
        "2% glucose",
        MEDIUM_RECIPE_QUOTE,
        163,
        note="the recipe is printed for the agar plates the strains were revived on; "
        "the liquid cultures are 'SD media' with no second recipe, so the liquid "
        "medium is this recipe without the 2% agar",
    ),
    "culture": _paper_sv(
        "liquid SD, 10 h at 25 C to mid-exponential phase, deep-well plate, 900 rpm",
        CULTURE_QUOTE,
        167,
        note="the amino-acid cultures; the other two assays defer to this sentence",
    ),
    "untargeted_culture": _paper_sv(
        "as for amino acid quantification, 25 C",
        UNTARGETED_CULTURE_QUOTE,
        171,
        note="the non-targeted cultures",
    ),
    "tca_culture": _si_sv(
        "as for amino acid quantification",
        TCA_CULTURE_QUOTE,
        31,
        note="the TCA cycle cultures",
    ),
    "normalization": _paper_sv(
        "PQN, then linear regression on OD at sampling",
        NORMALIZATION_QUOTE,
        167,
        note="what the 'PQN normalized' and 'OD normalized' columns are",
    ),
    "untargeted_normalization": _paper_sv(
        "as amino acids", UNTARGETED_NORMALIZATION_QUOTE, 173, note="Dataset S2"
    ),
    "tca_normalization": _si_sv(
        "as amino acids", TCA_NORMALIZATION_QUOTE, 33, note="Dataset S3"
    ),
    "untargeted_batch_replicates": _paper_sv(
        4, BATCH_REPLICATES_QUOTE, 171, note="per batch; the release has 2 batches"
    ),
    "tca_batch_replicates": _si_sv(
        4, TCA_BATCH_REPLICATES_QUOTE, 31, note="per experimental batch"
    ),
    "strains": _paper_sv(
        "isolates of the Peter 2018 / Liti collection",
        STRAINS_QUOTE,
        161,
        note="Dataset S6 names each isolate's Peter et al. 2018 id",
    ),
    "putative_metabolites": _paper_sv(
        "exact-mass annotation against the yeast metabolic reconstruction",
        PUTATIVE_QUOTE,
        173,
        note="why a Dataset S2 key is a '|'-joined list of candidates",
    ),
}

#: The paper states no oxygen regime (a shaken deep-well plate is not a stated regime).
AEROBICITY_GAP = ProvenanceGap(
    field="aerobicity",
    reason=ProvenanceGapReason.not_reported_by_primary,
    looked_in=Provenance(
        source_uri=PAPER_MD, citation_key=CITATION_KEY, sha256=PAPER_MD_SHA256
    ),
)

_PERCENT_NOTE = (
    "the source writes '%' with no w/v or v/v basis; recorded as w/v, which is the "
    "basis for every other percentage in the media library"
)


def _percent(value: float) -> Concentration:
    return Concentration(value=value, unit=ConcentrationUnit.percent_w_v)


SD_TENGOLICS = Media(
    name="SD (0.145% YNB w/o amino acids, 0.5% ammonium sulfate, 2% glucose)",
    state="liquid",
    is_synthetic=True,
    base_medium="SD",
    components=[
        MediaComponent(
            compound=resolved_compound("D-glucose"),
            role=MediaComponentRole.carbon_source,
            concentration=_percent(2.0),
            provenance=[SOURCED_VALUES["medium_recipe"]],
            note=_PERCENT_NOTE,
        ),
        MediaComponent(
            compound=resolved_compound("ammonium sulfate"),
            role=MediaComponentRole.nitrogen_source,
            concentration=_percent(0.5),
            provenance=[SOURCED_VALUES["medium_recipe"]],
            note=_PERCENT_NOTE,
        ),
        MediaComponent(
            compound=Compound(name="yeast nitrogen base (w/o amino acids)"),
            role=MediaComponentRole.other,
            concentration=_percent(0.145),
            definition=ComponentDefinition.composition_deferred,
            provenance=[SOURCED_VALUES["medium_recipe"]],
            note=_PERCENT_NOTE,
        ),
    ],
    provenance=[SOURCED_VALUES["medium_recipe"], SOURCED_VALUES["culture"]],
)
"""The liquid culture medium of all three assays, with the paper's own amounts."""


def culture_environment() -> Environment:
    """Liquid SD, 25 C, harvested after 10 h; the oxygen regime is a typed gap."""
    return Environment(
        media=SD_TENGOLICS,
        temperature=Temperature(value=25.0),
        aerobicity=None,
        duration_hours=10.0,
        provenance_gaps=[AEROBICITY_GAP],
    )


# --------------------------------------------------------------------------- #
# The three workbooks
# --------------------------------------------------------------------------- #
class Layer(StrEnum):
    """Which sheet of a workbook a profile comes from."""

    strain = "strain_level"
    replicate = "replicate_level"


class CultureKey(StrEnum):
    """How the rows of a replicate sheet group into cultures (module docstring)."""

    position = "release_position"
    position_od_checked = "release_position_with_matching_od"
    od_rank = "rank_of_released_od"


class WorkbookSpec(BaseModel):
    """One released workbook: its sheets, its value columns and what they are."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    dataset: str
    filename: str
    sha256: str
    strain_sheet: str
    replicate_sheet: str
    metabolite_column: str
    strain_columns: dict[str, str]
    replicate_columns: dict[str, str]
    culture_key: CultureKey
    pqn_column: str
    pqn_is_log: bool
    od_normalized_column: str
    description_sheet: str


AMINO_ACID = WorkbookSpec(
    dataset="Dataset S1",
    filename="si2.xlsx",
    sha256="e7976ea81ed483e4afbc8655ebbe92f503cb9903f3021cea5b7ede7cfbe65ed0",
    strain_sheet="Strain-level data",
    replicate_sheet="Replicate-level data",
    metabolite_column="Metabolite",
    strain_columns={
        "Measured intensity": "lcms_strain_level_measured_intensity",
        "Normalized intensity": "lcms_strain_level_normalized_intensity",
    },
    replicate_columns={
        "PQN normalized concentration": "lcms_pqn_normalized_concentration",
        "OD normalized concentration": "lcms_pqn_od_normalized_ln_concentration",
    },
    culture_key=CultureKey.position,
    pqn_column="PQN normalized concentration",
    pqn_is_log=False,
    od_normalized_column="OD normalized concentration",
    description_sheet="description_sheet",
)
"""Dataset S1. The strain-level sheet's two value headers (``Measured intensity``,
``Normalized intensity``) are not the two its description sheet describes (``PQN
normalized concentration``, ``OD normalized concentration``), so each keeps a
measurement type named after its released header rather than the replicate sheet's."""

UNTARGETED = WorkbookSpec(
    dataset="Dataset S2",
    filename="si3.xlsx",
    sha256="4e54000ff50000355e1c9907a84adef525c39165a1437e30f513f932dff939f3",
    strain_sheet="Strain-level data ",
    replicate_sheet="Replicate-level data",
    metabolite_column="Putative metabolites",
    strain_columns={"OD normalized intensity": "fia_ms_pqn_od_normalized_ln_intensity"},
    replicate_columns={
        "PQN normalized intensity": "fia_ms_pqn_normalized_intensity",
        "OD normalized intensity": "fia_ms_pqn_od_normalized_ln_intensity",
    },
    culture_key=CultureKey.position_od_checked,
    pqn_column="PQN normalized intensity",
    pqn_is_log=False,
    od_normalized_column="OD normalized intensity",
    description_sheet="description_sheet",
)

TCA = WorkbookSpec(
    dataset="Dataset S3",
    filename="si4.xlsx",
    sha256="1673054553a4aea8f08af0d2b25e5d7042e3f79d08e2e9899fbac99fd0987f58",
    strain_sheet="Strain-level data",
    replicate_sheet="Replicate-level data",
    metabolite_column="Metabolite",
    strain_columns={
        "PQN normalized concentration (ln)": "lcmsms_pqn_normalized_ln_concentration",
        "OD normalized concentration": "lcmsms_pqn_od_normalized_ln_concentration",
    },
    replicate_columns={
        "PQN normalized concentration (ln)": "lcmsms_pqn_normalized_ln_concentration",
        "OD normalized concentration": "lcmsms_pqn_od_normalized_ln_concentration",
    },
    culture_key=CultureKey.od_rank,
    pqn_column="PQN normalized concentration (ln)",
    pqn_is_log=True,
    od_normalized_column="OD normalized concentration",
    description_sheet="description sheet",
)

WORKBOOKS: tuple[WorkbookSpec, ...] = (AMINO_ACID, UNTARGETED, TCA)

STRAIN_LEVEL_QUOTE = "Average of replicates"
REPLICATE_LEVEL_QUOTE = "Data of individual replicates"

SHEET_SOURCED_VALUES: dict[str, SourcedValue] = {
    **{
        f"{spec.dataset} strain-level sheet": _sheet_sv(
            "one aggregate per strain and metabolite",
            STRAIN_LEVEL_QUOTE,
            spec.filename,
            spec.sha256,
            spec.description_sheet,
            note="the description sheet's row for the strain-level sheet",
        )
        for spec in WORKBOOKS
    },
    **{
        f"{spec.dataset} replicate-level sheet": _sheet_sv(
            "one row per replicate",
            REPLICATE_LEVEL_QUOTE,
            spec.filename,
            spec.sha256,
            spec.description_sheet,
            note="the description sheet's row for the replicate-level sheet; a "
            "strain-level record's n_replicates is the count of these rows",
        )
        for spec in WORKBOOKS
    },
}


def _se_gap(spec: WorkbookSpec, layer: Layer) -> ProvenanceGap:
    """Why a record has no ``metabolite_level_se``: one value, or none released."""
    return ProvenanceGap(
        field="metabolite_level_se",
        reason=(
            ProvenanceGapReason.not_applicable_single_measurement
            if layer is Layer.replicate
            else ProvenanceGapReason.not_reported_by_primary
        ),
        looked_in=Provenance(
            source_uri=f"si/{spec.filename}",
            citation_key=CITATION_KEY,
            sha256=spec.sha256,
        ),
    )


# --------------------------------------------------------------------------- #
# Reading the release
# --------------------------------------------------------------------------- #
class ReleaseFormatError(ValueError):
    """A sheet that does not have the columns, values or keys the loader reads."""


class ReplicateAlignmentError(ValueError):
    """Replicate rows that do not group into cultures the way the release supports."""


class Release(NamedTuple):
    """The two data sheets of one workbook, every cell as released text."""

    strain: pd.DataFrame
    replicate: pd.DataFrame


def _read_sheet(path: str, sheet: str, columns: list[str]) -> pd.DataFrame:
    """One sheet with every cell as text (``NA`` stays the text the release wrote)."""
    df = pd.read_excel(
        path, sheet_name=sheet, dtype=str, keep_default_na=False, na_values=[]
    )
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise ReleaseFormatError(f"{path} sheet {sheet!r} lacks columns {missing}")
    return df


def _as_float(df: pd.DataFrame, column: str, where: str) -> pd.Series:
    """``column`` as finite floats; a blank or non-numeric cell is refused by name.

    Each cell's text is parsed with Python's correctly rounded ``float``, so a stored
    value is the released double. ``pd.to_numeric`` only finds the bad cells: its
    parser is not correctly rounded and, on the pinned Dataset S1, turns the released
    ``-0.00317719719138408`` into ``-0.003177197191384``.
    """
    text = df[column]
    bad = ~np.isfinite(pd.to_numeric(text, errors="coerce").to_numpy(dtype=float))
    if bad.any():
        raise ReleaseFormatError(
            f"{where} column {column!r}: {int(bad.sum())} cells are not finite numbers "
            f"(first: {text[bad].iloc[0]!r})"
        )
    return text.map(float).astype(float)


def read_release(path: str, spec: WorkbookSpec) -> Release:
    """Read both data sheets of ``spec``; value columns become floats."""
    key = [STRAIN_ID, spec.metabolite_column]
    strain = _read_sheet(path, spec.strain_sheet, [*key, *spec.strain_columns])
    replicate = _read_sheet(path, spec.replicate_sheet, [*key, *spec.replicate_columns])
    for column in spec.strain_columns:
        strain[column] = _as_float(strain, column, f"{spec.dataset} strain-level")
    for column in spec.replicate_columns:
        replicate[column] = _as_float(
            replicate, column, f"{spec.dataset} replicate-level"
        )
    duplicated = strain.duplicated(key)
    if duplicated.any():
        raise ReleaseFormatError(
            f"{spec.dataset} strain-level: {int(duplicated.sum())} (strain, "
            "metabolite) keys appear more than once"
        )
    return Release(strain=strain, replicate=replicate)


def read_peter_ids(path: str) -> dict[str, str]:
    """Dataset S6: ``{unique strain id: Peter 2018 isolate id}``, blank where none."""
    df = _read_sheet(path, "Sheet1", [STRAIN_ID, PETER_ID])
    if df[STRAIN_ID].duplicated().any():
        raise ReleaseFormatError("Dataset S6 lists a strain id more than once")
    return {
        str(strain): "" if str(peter) in {"", "NA", "None"} else str(peter)
        for strain, peter in zip(df[STRAIN_ID], df[PETER_ID], strict=True)
    }


def assign_cultures(replicate: pd.DataFrame, spec: WorkbookSpec) -> pd.DataFrame:
    """The replicate sheet with a 1-based ``culture`` column, in release order.

    A culture is one position in every (strain, metabolite) block of the strain: the
    release position, or for ``od_rank`` the position after ordering each block by
    its released ``OD`` (ties keep release order). Every strain must have the same
    number of rows for each of its metabolites, and where the sheet releases ``OD``
    (and ``Batch``) every row of a culture must carry the same value.
    """
    metabolite = spec.metabolite_column
    df = replicate.copy()
    df["_row"] = np.arange(len(df))
    order = [STRAIN_ID, metabolite, "_row"]
    if spec.culture_key is CultureKey.od_rank:
        df["_od"] = _as_float(df, "OD", f"{spec.dataset} replicate-level")
        order = [STRAIN_ID, metabolite, "_od", "_row"]
    df = df.sort_values(order, kind="stable")
    df["culture"] = df.groupby([STRAIN_ID, metabolite], sort=False).cumcount() + 1
    sizes = df.groupby([STRAIN_ID, metabolite]).size()
    uneven = sizes.groupby(level=0).nunique()
    uneven = uneven[uneven != 1]
    if len(uneven):
        raise ReplicateAlignmentError(
            f"{spec.dataset}: strains {sorted(uneven.index)[:5]} have a different "
            "number of replicate rows for different metabolites"
        )
    if spec.culture_key is not CultureKey.position:
        shared = [c for c in ("OD", "Batch") if c in df.columns]
        distinct = df.groupby([STRAIN_ID, "culture"])[shared].nunique().max(axis=1)
        mixed = distinct[distinct != 1]
        if len(mixed):
            raise ReplicateAlignmentError(
                f"{spec.dataset}: {len(mixed)} cultures carry more than one released "
                f"{' / '.join(shared)} across their metabolites "
                f"(first: {mixed.index[0]})"
            )
    return df.sort_values("_row").drop(columns=["_row", "_od"], errors="ignore")


def od_offset_rank(cultures: pd.DataFrame, spec: WorkbookSpec) -> int:
    """Rank of the cultures x metabolites matrix of ``ln(PQN) - OD normalized``.

    The OD normalization subtracts from each log level a term set by the culture (its
    OD and batch), so under the right grouping of rows into cultures the centered
    offsets span few dimensions (3 on the pinned Dataset S1); rows paired with the
    wrong culture give a full-rank matrix.
    """
    pqn = cultures[spec.pqn_column].to_numpy(dtype=float)
    offset = (pqn if spec.pqn_is_log else np.log(pqn)) - cultures[
        spec.od_normalized_column
    ].to_numpy(dtype=float)
    table = cultures.assign(_offset=offset).pivot(
        index=[STRAIN_ID, "culture"], columns=spec.metabolite_column, values="_offset"
    )
    matrix = table.to_numpy(dtype=float)
    matrix = matrix - matrix.mean(axis=0)
    singular = np.linalg.svd(matrix, compute_uv=False)
    if singular.size == 0 or singular[0] == 0.0:
        return 0
    return int((singular > _RANK_TOLERANCE * singular[0]).sum())


def tied_od_cultures(cultures: pd.DataFrame) -> int:
    """Cultures whose released ``OD`` another culture of the same strain shares."""
    one_per_culture = cultures.drop_duplicates([STRAIN_ID, "culture"])
    return int(one_per_culture.duplicated([STRAIN_ID, "OD"], keep=False).sum())


# --------------------------------------------------------------------------- #
# Profiles: what becomes a record
# --------------------------------------------------------------------------- #
class Profile(BaseModel):
    """Every metabolite of one value column for one strain or one culture."""

    model_config = ConfigDict(extra="forbid")

    strain_id: str
    layer: Layer
    column: str
    measurement_type: str
    replicate_id: str | None
    levels: dict[str, float]
    n_replicates: dict[str, int]
    od: str | None = None
    batch: str | None = None
    replicate_count_released: bool = True


def strain_profiles(
    release: Release, cultures: pd.DataFrame, spec: WorkbookSpec
) -> list[Profile]:
    """One profile per (strain, strain-level value column), in release order.

    ``n_replicates`` is the number of replicate rows the workbook releases for the
    (strain, metabolite); a strain with no replicate rows gets the lowest count the
    replicate sheet releases for any (strain, metabolite), flagged on the profile.
    """
    metabolite = spec.metabolite_column
    counts = cultures.groupby([STRAIN_ID, metabolite]).size()
    floor = int(counts.min()) if len(counts) else 1
    with_rows = set(cultures[STRAIN_ID])
    out: list[Profile] = []
    for strain_id, block in release.strain.groupby(STRAIN_ID, sort=False):
        released = strain_id in with_rows
        names = block[metabolite].astype(str).tolist()
        if released:
            missing = [m for m in names if (strain_id, m) not in counts.index]
            if missing:
                raise ReleaseFormatError(
                    f"{spec.dataset}: {strain_id} has replicate rows but none for "
                    f"{missing}"
                )
        n_rep = {
            m: int(counts.loc[(strain_id, m)]) if released else floor for m in names
        }
        for column, measurement_type in spec.strain_columns.items():
            out.append(
                Profile(
                    strain_id=str(strain_id),
                    layer=Layer.strain,
                    column=column,
                    measurement_type=measurement_type,
                    replicate_id=None,
                    levels=dict(zip(names, block[column].tolist(), strict=True)),
                    n_replicates=n_rep,
                    replicate_count_released=released,
                )
            )
    return out


def replicate_profiles(cultures: pd.DataFrame, spec: WorkbookSpec) -> list[Profile]:
    """One profile per (strain, culture, replicate value column), in release order."""
    metabolite = spec.metabolite_column
    out: list[Profile] = []
    for (strain_id, culture), block in cultures.groupby(
        [STRAIN_ID, "culture"], sort=False
    ):
        names = block[metabolite].astype(str).tolist()
        if len(set(names)) != len(names):
            raise ReplicateAlignmentError(
                f"{spec.dataset}: culture {culture} of {strain_id} repeats a metabolite"
            )
        od = str(block["OD"].iloc[0]) if "OD" in block.columns else None
        batch = str(block["Batch"].iloc[0]) if "Batch" in block.columns else None
        for column, measurement_type in spec.replicate_columns.items():
            out.append(
                Profile(
                    strain_id=str(strain_id),
                    layer=Layer.replicate,
                    column=column,
                    measurement_type=measurement_type,
                    replicate_id=str(culture),
                    levels=dict(zip(names, block[column].tolist(), strict=True)),
                    n_replicates=dict.fromkeys(names, 1),
                    od=od,
                    batch=batch,
                )
            )
    return out


class HostFate(StrEnum):
    """What the release says about a strain's genome, and so what happens to its rows."""

    stored = "stored"
    no_peter_id = "held_out_dataset_s6_gives_no_peter_2018_id"
    not_listed = "held_out_strain_not_listed_in_dataset_s6"
    not_in_panel = "held_out_peter_2018_id_not_in_genomes_tier"


def host_fate(strain_id: str, peter_ids: dict[str, str], panel: set[str]) -> HostFate:
    """The fate of ``strain_id``, from Dataset S6 and the Peter 2018 genome panel."""
    if strain_id not in peter_ids:
        return HostFate.not_listed
    if not peter_ids[strain_id]:
        return HostFate.no_peter_id
    if peter_ids[strain_id] not in panel:
        return HostFate.not_in_panel
    return HostFate.stored


class LedgerRow(BaseModel):
    """Released profiles and values of one (layer, column, fate), counted."""

    layer: Layer
    column: str
    measurement_type: str
    fate: HostFate
    n_strains: int
    n_profiles: int
    n_values: int


class ReleaseLedger(BaseModel):
    """Every released value of one workbook, stored or held out, with the reason."""

    dataset: str
    workbook: str
    n_strain_level_rows: int
    n_replicate_level_rows: int
    n_profiles_released: int
    n_profiles_stored: int
    n_values_released: int
    n_values_stored: int
    culture_key: CultureKey
    od_offset_rank: int
    n_cultures_with_tied_od: int | None
    n_stored_cultures_with_tied_od: int | None
    unreleased_replicate_count_floor: int
    n_strain_level_profiles_with_unreleased_replicate_count: int
    rows: list[LedgerRow]
    held_out_strains: dict[str, list[str]]


def build_ledger(
    spec: WorkbookSpec,
    release: Release,
    cultures: pd.DataFrame,
    profiles: list[Profile],
    fates: dict[str, HostFate],
    offset_rank: int,
) -> ReleaseLedger:
    """Count every profile and value of ``profiles`` by layer, column and fate."""
    groups: dict[tuple[Layer, str, str, HostFate], list[Profile]] = {}
    for profile in profiles:
        key = (
            profile.layer,
            profile.column,
            profile.measurement_type,
            fates[profile.strain_id],
        )
        groups.setdefault(key, []).append(profile)
    rows = [
        LedgerRow(
            layer=layer,
            column=column,
            measurement_type=measurement_type,
            fate=fate,
            n_strains=len({p.strain_id for p in members}),
            n_profiles=len(members),
            n_values=sum(len(p.levels) for p in members),
        )
        for (layer, column, measurement_type, fate), members in groups.items()
    ]
    stored = [r for r in rows if r.fate is HostFate.stored]
    held: dict[str, list[str]] = {}
    for strain_id, fate in fates.items():
        if fate is not HostFate.stored:
            held.setdefault(fate.value, []).append(strain_id)
    tied: int | None = None
    tied_stored: int | None = None
    if spec.culture_key is CultureKey.od_rank:
        tied = tied_od_cultures(cultures)
        kept = cultures[
            cultures[STRAIN_ID].map(lambda s: fates[str(s)] is HostFate.stored)
        ]
        tied_stored = tied_od_cultures(kept)
    counts = cultures.groupby([STRAIN_ID, spec.metabolite_column]).size()
    return ReleaseLedger(
        dataset=spec.dataset,
        workbook=f"si/{spec.filename}",
        n_strain_level_rows=len(release.strain),
        n_replicate_level_rows=len(release.replicate),
        n_profiles_released=sum(r.n_profiles for r in rows),
        n_profiles_stored=sum(r.n_profiles for r in stored),
        n_values_released=sum(r.n_values for r in rows),
        n_values_stored=sum(r.n_values for r in stored),
        culture_key=spec.culture_key,
        od_offset_rank=offset_rank,
        n_cultures_with_tied_od=tied,
        n_stored_cultures_with_tied_od=tied_stored,
        unreleased_replicate_count_floor=int(counts.min()) if len(counts) else 1,
        n_strain_level_profiles_with_unreleased_replicate_count=sum(
            1
            for p in profiles
            if not p.replicate_count_released and fates[p.strain_id] is HostFate.stored
        ),
        rows=rows,
        held_out_strains={k: sorted(v) for k, v in sorted(held.items())},
    )


def reference_phenotype(
    members: list[Profile], measurement_type: str
) -> MetabolitePhenotype:
    """Population mean, its standard error and the profile count, per metabolite."""
    values: dict[str, list[float]] = {}
    for profile in members:
        for name, level in profile.levels.items():
            values.setdefault(name, []).append(level)
    level_mean = {name: float(np.mean(v)) for name, v in values.items()}
    level_se = {
        name: float(np.std(v, ddof=1) / math.sqrt(len(v)))
        for name, v in values.items()
        if len(v) >= 2
    }
    return MetabolitePhenotype(
        metabolite_level=level_mean,
        metabolite_level_se=level_se or None,
        n_replicates={name: len(v) for name, v in values.items()},
        measurement_type=measurement_type,
        target_metabolite_ids=None,
    )


# --------------------------------------------------------------------------- #
# Genotype: interned once per isolate (the De Chiara 2022 layout)
# --------------------------------------------------------------------------- #
class InternedGenotype(NamedTuple):
    """One isolate's genotype with the pointer and payload its records share."""

    genotype: Genotype
    pointer: dict[str, str]
    payload: bytes


def intern_genotype(genotype: Genotype, isolate: str) -> InternedGenotype:
    """The ``{"$ref", "name"}`` pointer and pickled dump of one isolate's genotype.

    The ref is the sha256 of the genotype's canonical JSON, the content hash
    ``ExperimentDataset._maybe_intern`` gives every interned constant.
    """
    digest = compute_sha256_hash(canonical_json(genotype))
    return InternedGenotype(
        genotype=genotype,
        pointer={"$ref": digest, "name": f"genotype {isolate}"},
        payload=pickle.dumps(genotype.model_dump()),
    )


def _publication() -> Publication:
    return Publication(doi=DOI, doi_url=f"https://doi.org/{DOI}")


def _genome_reference() -> ReferenceGenome:
    return ReferenceGenome(
        species=SPECIES,
        strain="S288C",
        assembly_set=SGD_S288C_R64,
        assembly_accession=SGD_S288C_R64_GENBANK_ACCESSION,
    )


# --------------------------------------------------------------------------- #
# Dataset classes
# --------------------------------------------------------------------------- #
class _Tengolics2024Dataset(ExperimentDataset):
    """One workbook's profiles of the Peter 2018 isolates, genotype interned."""

    spec: ClassVar[WorkbookSpec]

    def __init__(
        self,
        root: str,
        io_workers: int = 0,
        transform: Callable[..., Any] | None = None,
        pre_transform: Callable[..., Any] | None = None,
        **kwargs: Any,
    ) -> None:
        """Initialize; records are built by ``process`` on first use."""
        super().__init__(root, io_workers, transform, pre_transform, **kwargs)

    @property
    def experiment_class(self) -> type[Experiment]:
        """Experiment schema class produced by this dataset."""
        return MetaboliteExperiment

    @property
    def reference_class(self) -> type[ExperimentReference]:
        """Experiment-reference schema class produced by this dataset."""
        return MetaboliteExperimentReference

    @property
    def raw_file_names(self) -> list[str]:
        """The workbook, the strain list and the six Peter 2018 genome-tier files."""
        return [self.spec.filename, STRAINS_FILENAME, *GENOTYPE_FILES]

    def _data_root(self) -> str:
        from dotenv import load_dotenv

        load_dotenv()
        return os.environ["DATA_ROOT"]

    def download(self) -> None:
        """Copy the two workbooks from the raw mirror; link the Peter files."""
        data_root = self._data_root()
        os.makedirs(self.raw_dir, exist_ok=True)
        for filename, sha256 in (
            (self.spec.filename, self.spec.sha256),
            (STRAINS_FILENAME, STRAINS_SHA256),
        ):
            dest = osp.join(self.raw_dir, filename)
            if not osp.exists(dest):
                copy_verified(
                    osp.join(data_root, RAW_MIRROR_REL, "si", filename), dest, sha256
                )
        link_genotype_files(self.raw_dir, data_root)

    def preprocess_raw(
        self, df: pd.DataFrame, preprocess: dict[str, Any] | None = None
    ) -> pd.DataFrame:
        """Preprocessing is handled inside ``process``."""
        return df

    def create_experiment(self) -> None:
        """Records are built per profile inside ``process``."""
        raise NotImplementedError("Tengolics 2024 records are built in process()")

    @post_process
    def process(self) -> None:
        """Write one record per released profile of every strain with a Peter genome."""
        spec = self.spec
        data_root = self._data_root()
        peter = load_genome_manifest(PETER2018_1011, data_root)
        verify_raw_files(
            self.raw_dir,
            {
                spec.filename: spec.sha256,
                STRAINS_FILENAME: STRAINS_SHA256,
                **{name: peter.record(name).sha256 for name in GENOTYPE_FILES},
            },
        )
        os.makedirs(self.preprocess_dir, exist_ok=True)
        release = read_release(osp.join(self.raw_dir, spec.filename), spec)
        cultures = assign_cultures(release.replicate, spec)
        offset_rank = od_offset_rank(cultures, spec)
        if offset_rank > MAX_OFFSET_RANK:
            raise ReplicateAlignmentError(
                f"{spec.dataset}: the OD-normalization offsets have rank "
                f"{offset_rank} (> {MAX_OFFSET_RANK}) under the "
                f"{spec.culture_key.value} grouping, so the rows grouped as one "
                "culture are not one culture"
            )
        profiles = [
            *strain_profiles(release, cultures, spec),
            *replicate_profiles(cultures, spec),
        ]
        peter_ids = read_peter_ids(osp.join(self.raw_dir, STRAINS_FILENAME))
        panel = panel_isolates(self.raw_dir)
        strains = list(dict.fromkeys(p.strain_id for p in profiles))
        fates = {s: host_fate(s, peter_ids, panel) for s in strains}
        built = [s for s in strains if fates[s] is HostFate.stored]
        genotypes = NaturalIsolateGenotypes(
            self.raw_dir, self.preprocess_dir, [peter_ids[s] for s in built], data_root
        )
        genotypes.write_ledger(osp.join(self.preprocess_dir, GENOTYPE_LEDGER))

        stored = [p for p in profiles if fates[p.strain_id] is HostFate.stored]
        by_kind: dict[tuple[Layer, str], list[Profile]] = {}
        for profile in stored:
            by_kind.setdefault((profile.layer, profile.measurement_type), []).append(
                profile
            )
        environment = culture_environment()
        references = {
            kind: MetaboliteExperimentReference(
                dataset_name=self.name,
                genome_reference=_genome_reference(),
                environment_reference=environment.model_copy(),
                phenotype_reference=reference_phenotype(members, kind[1]),
            )
            for kind, members in by_kind.items()
        }
        by_strain: dict[str, list[Profile]] = {}
        for profile in stored:
            by_strain.setdefault(profile.strain_id, []).append(profile)

        def records() -> Iterator[
            tuple[Experiment, ExperimentReference, InternedGenotype]
        ]:
            for strain_id in tqdm(built, desc=f"{self.name} isolates"):
                isolate = peter_ids[strain_id]
                interned = intern_genotype(genotypes.genotype(isolate), isolate)
                for profile in by_strain[strain_id]:
                    experiment = MetaboliteExperiment(
                        dataset_name=self.name,
                        genotype=interned.genotype,
                        environment=environment,
                        phenotype=MetabolitePhenotype(
                            metabolite_level=profile.levels,
                            metabolite_level_se=None,
                            n_replicates=profile.n_replicates,
                            measurement_type=profile.measurement_type,
                            target_metabolite_ids=None,
                            replicate_id=profile.replicate_id,
                            provenance_gaps=[_se_gap(spec, profile.layer)],
                        ),
                    )
                    yield (
                        experiment,
                        references[(profile.layer, profile.measurement_type)],
                        interned,
                    )

        n = self._write(records())
        ledger = build_ledger(spec, release, cultures, profiles, fates, offset_rank)
        with open(osp.join(self.preprocess_dir, RELEASE_LEDGER), "w") as handle:
            handle.write(ledger.model_dump_json(indent=2))
        pd.DataFrame(
            [
                {
                    "strain_id": p.strain_id,
                    "peter_2018_id": peter_ids[p.strain_id],
                    "layer": p.layer.value,
                    "column": p.column,
                    "measurement_type": p.measurement_type,
                    "replicate_id": p.replicate_id,
                    "OD": p.od,
                    "Batch": p.batch,
                    "n_metabolites": len(p.levels),
                }
                for strain_id in built
                for p in by_strain[strain_id]
            ]
        ).to_csv(osp.join(self.preprocess_dir, "data.csv"), index=False)
        log.info(
            "%s: wrote %d records (%d of %d released profiles; %d of %d released "
            "values) for %d isolates",
            self.name,
            n,
            ledger.n_profiles_stored,
            ledger.n_profiles_released,
            ledger.n_values_stored,
            ledger.n_values_released,
            len(built),
        )

    def _write(
        self,
        records: Iterator[tuple[Experiment, ExperimentReference, InternedGenotype]],
        batch: int = 500,
    ) -> int:
        """Write records, interning environment, reference, publication and genotype.

        Commits every ``batch`` records, the interned txn first (the context managers
        exit last-in first-out) so a crash never leaves a record pointing at a missing
        constant.
        """
        env, interned_env = self._open_write_lmdb(osp.join(self.processed_dir, "lmdb"))
        publication = _publication()
        n = 0
        pending: list[tuple[Experiment, ExperimentReference, InternedGenotype]] = []

        def flush() -> None:
            nonlocal n
            with env.begin(write=True) as txn, interned_env.begin(write=True) as itxn:
                for experiment, reference, genotype in pending:
                    txn.put(
                        f"{n}".encode(),
                        self._serialize(
                            experiment, reference, publication, genotype, itxn
                        ),
                    )
                    n += 1
            pending.clear()

        for item in records:
            pending.append(item)
            if len(pending) >= batch:
                flush()
        if pending:
            flush()
        env.close()
        interned_env.close()
        return n

    def _serialize(
        self,
        experiment: Experiment,
        reference: ExperimentReference,
        publication: Publication,
        genotype: InternedGenotype,
        itxn: Any,
    ) -> bytes:
        """The record dict with the genotype as an interned pointer, constants interned.

        Same layout and same content hashes as ``ExperimentDataset._intern_record``; the
        genotype is the one addition, since a natural isolate's genotype is a constant
        of all its records.
        """
        dump = experiment.model_dump(exclude={"genotype"})
        exp_dict = {
            name: (dict(genotype.pointer) if name == "genotype" else dump[name])
            for name in type(experiment).model_fields
        }
        key = genotype.pointer["$ref"].encode()
        if itxn.get(key) is None:
            itxn.put(key, genotype.payload)
        rec: dict[str, Any] = {
            "experiment": exp_dict,
            "reference": reference.model_dump(),
            "publication": publication.model_dump(),
        }
        self._maybe_intern(
            rec["experiment"],
            "environment",
            experiment.environment,
            experiment.environment.media.name,
            itxn,
        )
        self._maybe_intern(rec, "reference", reference, reference.dataset_name, itxn)
        self._maybe_intern(rec, "publication", publication, DOI, itxn)
        return pickle.dumps(rec)


@register_dataset
class AminoAcidTengolics2024Dataset(_Tengolics2024Dataset):
    """Dataset S1: 19 amino acids by targeted LC-MS, per strain and per culture."""

    organism = Organism.scerevisiae
    spec = AMINO_ACID

    def __init__(
        self,
        root: str = "data/torchcell/amino_acid_tengolics2024",
        io_workers: int = 0,
        transform: Callable[..., Any] | None = None,
        pre_transform: Callable[..., Any] | None = None,
        **kwargs: Any,
    ) -> None:
        """Initialize the amino-acid store."""
        super().__init__(root, io_workers, transform, pre_transform, **kwargs)


@register_dataset
class UntargetedMetabolomeTengolics2024Dataset(_Tengolics2024Dataset):
    """Dataset S2: 78 putative metabolites by non-targeted flow-injection MS."""

    organism = Organism.scerevisiae
    spec = UNTARGETED

    def __init__(
        self,
        root: str = "data/torchcell/untargeted_metabolome_tengolics2024",
        io_workers: int = 0,
        transform: Callable[..., Any] | None = None,
        pre_transform: Callable[..., Any] | None = None,
        **kwargs: Any,
    ) -> None:
        """Initialize the non-targeted metabolome store."""
        super().__init__(root, io_workers, transform, pre_transform, **kwargs)


@register_dataset
class TcaMetaboliteTengolics2024Dataset(_Tengolics2024Dataset):
    """Dataset S3: TCA cycle intermediates and pyruvate by targeted LC-MS/MS."""

    organism = Organism.scerevisiae
    spec = TCA

    def __init__(
        self,
        root: str = "data/torchcell/tca_metabolite_tengolics2024",
        io_workers: int = 0,
        transform: Callable[..., Any] | None = None,
        pre_transform: Callable[..., Any] | None = None,
        **kwargs: Any,
    ) -> None:
        """Initialize the TCA cycle metabolite store."""
        super().__init__(root, io_workers, transform, pre_transform, **kwargs)


# --------------------------------------------------------------------------- #
# Verification (L0-L4)
# --------------------------------------------------------------------------- #
#: Store root basename -> the dataset class whose workbook that store holds.
STORE_CLASSES: dict[str, type[_Tengolics2024Dataset]] = {
    "amino_acid_tengolics2024": AminoAcidTengolics2024Dataset,
    "untargeted_metabolome_tengolics2024": UntargetedMetabolomeTengolics2024Dataset,
    "tca_metabolite_tengolics2024": TcaMetaboliteTengolics2024Dataset,
}

#: A stored profile's key: (Peter 2018 isolate, layer, measurement type, replicate id).
ProfileKey = tuple[str, str, str, str | None]


def _result(
    level: Level, name: str, passed: bool, message: str, **details: Any
) -> LevelResult:
    return LevelResult(
        level=level, name=name, passed=passed, message=message, details=details
    )


def _sheet_quote_present(raw_dir: str, spec: WorkbookSpec, quote: str) -> bool:
    """Whether ``quote`` is a cell of the pinned workbook's description sheet."""
    sheet = _read_sheet(osp.join(raw_dir, spec.filename), spec.description_sheet, [])
    cells = {str(c) for c in sheet.columns} | {str(c) for c in sheet.to_numpy().ravel()}
    return quote in cells


def verify_build(
    dataset_root: str, *, data_root: str | None = None
) -> VerificationReport:
    """L0-L4 for one Tengolics 2024 store; the store is named by its root's basename.

    - L0: every record validates as its experiment, reference and publication class;
      a genotype shared by an isolate's records is validated once.
    - L1: the record count is the number of released profiles of the strains with a
      Peter 2018 genome, re-derived from the pinned workbook; one record per (isolate,
      layer, measurement type, replicate); every genotype names one panel isolate;
      released profiles = stored + held out, with the held-out strains counted.
    - L2: every stored level and replicate count equals its released profile.
    - L3: the measurement types are the workbook's value columns; each reference is the
      population mean of its layer and measurement type; every sourced quote is
      verbatim in its pinned mirror file or description sheet; the shared media,
      compound and gap rules on the records with their genotype set aside.
    - L4 (a finding, never a gate): the sequence-variant genes against the S288C
      gene set.
    - The four isolate-genotype rules every natural-isolate store shares
      (``natural_isolate_genotype.IsolateGenotypeAudit``), once per distinct genotype.
    """
    from dotenv import load_dotenv
    from pydantic import TypeAdapter

    from torchcell.verification.common import SharedRecordRules
    from torchcell.verification.natural_isolate_genotype import IsolateGenotypeAudit
    from torchcell.verification.runners import _sgd_gene_set, stream_records
    from torchcell.verification.sourced import audit_sourced_value

    name = osp.basename(osp.normpath(dataset_root))
    if name not in STORE_CLASSES:
        raise ValueError(
            f"{dataset_root} is not a Tengolics 2024 store: its basename {name!r} is "
            f"none of {sorted(STORE_CLASSES)}"
        )
    spec = STORE_CLASSES[name].spec
    if data_root is None:
        load_dotenv()
        data_root = os.environ["DATA_ROOT"]
    raw_dir = osp.join(dataset_root, "raw")
    workbook = osp.join(raw_dir, spec.filename)
    verify_sha256(workbook, spec.sha256)
    verify_sha256(osp.join(raw_dir, STRAINS_FILENAME), STRAINS_SHA256)
    release = read_release(workbook, spec)
    cultures = assign_cultures(release.replicate, spec)
    profiles = [
        *strain_profiles(release, cultures, spec),
        *replicate_profiles(cultures, spec),
    ]
    peter_ids = read_peter_ids(osp.join(raw_dir, STRAINS_FILENAME))
    panel = panel_isolates(raw_dir)
    fates = {
        s: host_fate(s, peter_ids, panel)
        for s in dict.fromkeys(p.strain_id for p in profiles)
    }
    stored = [p for p in profiles if fates[p.strain_id] is HostFate.stored]
    expected: dict[ProfileKey, Profile] = {
        (peter_ids[p.strain_id], p.layer.value, p.measurement_type, p.replicate_id): p
        for p in stored
    }
    by_kind: dict[tuple[str, str], list[Profile]] = {}
    for profile in stored:
        by_kind.setdefault((profile.layer.value, profile.measurement_type), []).append(
            profile
        )
    reference_dumps = {
        kind: reference_phenotype(members, kind[1]).model_dump()
        for kind, members in by_kind.items()
    }
    report = VerificationReport(
        dataset_name=name,
        provenance=Provenance(
            source_uri=f"$DATA_ROOT/{RAW_MIRROR_REL}/si/{spec.filename}",
            citation_key=CITATION_KEY,
            sha256=spec.sha256,
            method=f"{spec.dataset} (raw mirror), strain-level and replicate-level "
            "sheets, one record per released profile; genotype per isolate from Peter "
            "2018's gene-keyed stores in the genomes tier, the isolate named by "
            "Dataset S6",
            page="PNAS 121:e2313354121, Datasets S1 to S3 and S6",
        ),
    )

    audit = IsolateGenotypeAudit(
        NaturalIsolateGenotypes(
            raw_dir,
            osp.join(dataset_root, "preprocess"),
            sorted({key[0] for key in expected}),
            data_root,
        ),
        osp.join(data_root, "torchcell-library"),
    )
    validated: dict[int, Any] = {}
    isolates: dict[int, str | None] = {}
    variant_genes: set[str] = set()
    validate_publication = TypeAdapter(Publication).validate_python
    shared = SharedRecordRules()
    n = 0
    l0_failures: list[dict[str, Any]] = []
    seen: Counter[ProfileKey] = Counter()
    off_panel: list[str] = []
    mismatched: list[str] = []
    bad_reference: list[str] = []
    types: set[str] = set()
    for record in stream_records(dataset_root):
        n += 1
        experiment = record["experiment"]
        genotype = experiment["genotype"]
        gid = id(genotype)
        if gid not in validated:
            validated[gid] = Genotype.model_validate(genotype)
            audit.add(genotype)
            isolates[gid] = genotype_isolate(genotype)
            for p in genotype["perturbations"]:
                if p["perturbation_type"] == "sequence_variant":
                    variant_genes.add(p["systematic_gene_name"])
        reference = record["reference"]
        try:
            MetaboliteExperiment.model_validate(
                {**experiment, "genotype": validated[gid]}
            )
            rid = id(reference)
            if rid not in validated:
                validated[rid] = MetaboliteExperimentReference.model_validate(reference)
            validate_publication(record["publication"])
        except (ValueError, TypeError) as err:
            l0_failures.append({"index": n - 1, "error": str(err)[:300]})
        isolate = isolates[gid]
        if isolate is None or isolate not in panel:
            off_panel.append(str(isolate))
            continue
        phenotype = experiment["phenotype"]
        replicate_id = phenotype["replicate_id"]
        layer = Layer.strain if replicate_id is None else Layer.replicate
        measurement_type = str(phenotype["measurement_type"])
        types.add(measurement_type)
        key: ProfileKey = (isolate, layer.value, measurement_type, replicate_id)
        seen[key] += 1
        label = "|".join(str(part) for part in key)
        released = expected.get(key)
        if (
            released is None
            or dict(phenotype["metabolite_level"]) != released.levels
            or dict(phenotype["n_replicates"]) != released.n_replicates
        ):
            mismatched.append(label)
        if reference["phenotype_reference"] != reference_dumps.get(
            (layer.value, measurement_type)
        ):
            bad_reference.append(f"{layer.value}|{measurement_type}")
        shared.add(
            {
                "experiment": {**experiment, "genotype": {"perturbations": []}},
                "reference": reference,
            }
        )

    report.add(
        _result(
            Level.L0,
            "structural",
            not l0_failures,
            f"{n} records validated ({len(validated)} distinct genotypes and references)"
            if not l0_failures
            else f"{len(l0_failures)}/{n} records failed schema validation",
            failures=l0_failures[:20],
        )
    )
    report.add(
        _result(
            Level.L1,
            "count",
            n == len(expected),
            f"observed {n}, expected {len(expected)} released profiles of the strains "
            "with a Peter 2018 genome",
            observed=n,
            expected=len(expected),
        )
    )
    duplicates = {"|".join(map(str, k)): c for k, c in seen.items() if c > 1}
    report.add(
        _result(
            Level.L1,
            "profile_uniqueness",
            not duplicates and len(expected) == len(stored),
            f"{len(seen)} unique (isolate, layer, measurement type, replicate) records",
            duplicates=dict(list(duplicates.items())[:20]),
        )
    )
    report.add(
        _result(
            Level.L1,
            "isolates_in_peter_panel",
            not off_panel,
            f"every record's genotype names one isolate of Peter's {len(panel)}-isolate "
            f"panel ({len({k[0] for k in seen})} isolates)"
            if not off_panel
            else f"{len(off_panel)} records name no single panel isolate",
            examples=off_panel[:20],
        )
    )
    held = [p for p in profiles if fates[p.strain_id] is not HostFate.stored]
    held_by_fate = Counter(fates[p.strain_id].value for p in held)
    report.add(
        _result(
            Level.L1,
            "release_accounting",
            len(profiles) == n + len(held),
            f"{len(profiles)} released profiles = {n} stored + {len(held)} held out "
            "(strains the release gives no Peter 2018 genome for)",
            n_released_profiles=len(profiles),
            n_stored_profiles=n,
            n_held_out_profiles=len(held),
            held_out_profiles_by_reason=dict(sorted(held_by_fate.items())),
            n_released_values=sum(len(p.levels) for p in profiles),
            n_stored_values=sum(len(p.levels) for p in stored),
            n_strain_level_rows=len(release.strain),
            n_replicate_level_rows=len(release.replicate),
        )
    )
    missing = sorted("|".join(map(str, k)) for k in set(expected) - set(seen))
    report.add(
        _result(
            Level.L2,
            "released_value_fidelity",
            not mismatched and not missing,
            f"every stored level and replicate count equals its released {spec.dataset} "
            f"profile ({len(seen)} profiles)"
            if not mismatched and not missing
            else f"{len(mismatched)} stored profiles differ from the release; "
            f"{len(missing)} released profiles are not stored",
            mismatched=mismatched[:20],
            missing=missing[:20],
        )
    )
    declared = sorted({*spec.strain_columns.values(), *spec.replicate_columns.values()})
    report.add(
        _result(
            Level.L3,
            "measurement_type_consistent",
            sorted(types) == declared,
            f"measurement types {sorted(types)}",
            measurement_types=sorted(types),
            declared=declared,
        )
    )
    report.add(
        _result(
            Level.L3,
            "reference_is_population_mean",
            not bad_reference,
            "every reference phenotype is the population mean of its layer and "
            "measurement type"
            if not bad_reference
            else f"{len(bad_reference)} records carry a reference that is not the "
            "population mean of their layer and measurement type",
            examples=sorted(set(bad_reference))[:20],
        )
    )
    library_root = osp.join(data_root, "torchcell-library")
    audits = [audit_sourced_value(sv, library_root) for sv in SOURCED_VALUES.values()]
    failed = [a.details["source"] for a in audits if not a.passed]
    sheet_quotes = [
        sv
        for sv in SHEET_SOURCED_VALUES.values()
        if sv.provenance.source_uri == f"si/{spec.filename}"
    ]
    failed += [
        f"{spec.filename}: {sv.quote}"
        for sv in sheet_quotes
        if not _sheet_quote_present(raw_dir, spec, sv.quote)
    ]
    report.add(
        _result(
            Level.L3,
            "sourced_quotes_are_verbatim",
            not failed,
            f"{len(audits)} quotes re-read against their sha256-pinned mirror files and "
            f"{len(sheet_quotes)} against the pinned workbook's description sheet; "
            f"{len(failed)} failed",
            failed=failed,
        )
    )
    for result in shared.results():
        report.add(result)
    for result in audit.results():
        report.add(result)
    genes = _sgd_gene_set(data_root)
    inside = len(variant_genes & genes)
    share = inside / len(variant_genes) if variant_genes else 0.0
    report.add(
        _result(
            Level.L4,
            "s288c_gene_containment",
            bool(variant_genes),
            f"{share:.3f} of {len(variant_genes)} sequence-variant genes are SGD "
            "R64-4-1 genes (reported, never a gate)",
            n_genes=len(variant_genes),
            n_inside=inside,
            outside_examples=sorted(variant_genes - genes)[:20],
        )
    )
    return report


def main() -> None:
    """Build or load the three stores for interactive debugging."""
    from dotenv import load_dotenv

    load_dotenv()
    data_root = os.environ["DATA_ROOT"]
    for cls, stem in (
        (AminoAcidTengolics2024Dataset, "amino_acid_tengolics2024"),
        (
            UntargetedMetabolomeTengolics2024Dataset,
            "untargeted_metabolome_tengolics2024",
        ),
        (TcaMetaboliteTengolics2024Dataset, "tca_metabolite_tengolics2024"),
    ):
        dataset = cls(root=osp.join(data_root, "data/torchcell", stem))
        print(f"{cls.__name__}: len = {len(dataset)}")


if __name__ == "__main__":
    main()
