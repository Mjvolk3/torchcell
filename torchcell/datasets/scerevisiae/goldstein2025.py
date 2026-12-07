# torchcell/datasets/scerevisiae/goldstein2025
# [[torchcell.datasets.scerevisiae.goldstein2025]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/datasets/scerevisiae/goldstein2025
# Test file: tests/torchcell/datasets/scerevisiae/test_goldstein2025.py
"""Goldstein 2025: the Hale 2024 CRISPRi x BYx3S segregant pool in respiratory media.

Goldstein I, Hale JJ, Ehrenreich IM 2025, "Global epistasis in budding yeast driven by
many natural variants whose effects scale with fitness", Genetics, iyaf136,
doi:10.1093/genetics/iyaf136 (citation key ``goldsteinGlobalEpistasisBudding2025``; the
candidate table lists it as "Bloom 2025 (global epistasis in a yeast cross)"). The paper
re-assays the double-barcoded pool of Hale 2024 (``hale2024.py``: dCas9-Mxi1 guides
integrated into barcoded BY4716 x 322134S segregants) in glycerol plus ethanol and
analyzes it beside the Hale 2024 glucose assays.

WHAT IS STORED. One record per double-barcode lineage per respiratory assay, from the two
lineage tables the deposit releases: Supplemental Information 10 (``R_ATC``, guide
induced with aTc; 3,101,845 rows) and Supplemental Information 11 (``R_CON``, no aTc;
3,039,903 rows). Rows whose ``gene_orf`` names a gene are records: 3,063,933 + 3,003,157
= 6,067,090. The structure is Hale 2024's exactly (``SegregantPerturbationExperiment``,
``PerturbedSegregantGenotype`` = haplotype mosaic + one ``CrisprInterferencePerturbation``,
``EnvironmentResponsePhenotype`` with the released ``fitness`` and PyFitSeq ``error``,
``replicate_id`` = ``<geno_bc>_<guide_bc>``, ``n_samples = 1`` lineage), so no schema
symbol is added.

WHAT THE RELEASE CARRIES THAT IS NOT STORED (each counted; ``dropped_records.json``).

* Control-gRNA lineages, 37,912 (R_ATC) + 36,746 (R_CON) = 74,658 rows over 85 guides
  with ``gene_orf`` ``NA``. They are released per-lineage fitnesses, held out for the
  reason Hale 2024's are (#1171): ``PerturbedSegregantGenotype`` needs a gene-keyed
  perturbation and the schema has no CRISPRi leaf for a guide aimed at a locus with no
  gene. Owner decision pending; not an author withdrawal.
* The pre-QC PyFitSeq tables in ``source_data.zip`` (``R_ATC_normalized_fitness_v1.csv``
  7,149,294 rows, ``R_CON_normalized_fitness_v1.csv`` 6,646,048 rows). Every Supplemental
  Information 10 / 11 row is one of their rows (same double barcode, ``raw_fitness`` equal
  to within 5.2e-15, measured); the other 4,047,449 + 3,606,145 = 7,653,594 rows are the
  lineages the authors removed before analysis (``QC_REMOVAL``: fewer than 5 reads at T0,
  low log likelihood, sparse barcodes, non-essential-library guides). Those rows carry
  barcodes only: no segregant, no guide, no target and no normalized fitness is released
  for them, so they are not records.
* Fermentative lineage tables: not in this deposit ("Processed data for fermentative
  media are reported in Hale et al. (2024)"; the two ``lineagetable_normalized_fitness``
  entries of ``source_data.zip`` are dangling symlinks into the author's cloud storage).
  They are ``CrispriSegregantHale2024Dataset``.
* Supplemental Information 1-9 and 12-15 are statistics derived from the lineage tables
  (per-guide model fits, heritabilities, linkage peaks, per-segregant means, deviation
  values, least-squares means per segregant-gRNA combination); the replicates they
  summarize are the records.

GENOTYPE. The deposit's own ``source_data`` members: the 5,717-marker HMM hard-call matrix
``genotype_array_HMM_rmdup_version3_PanelOnly_SmallFix1.txt`` and the segregant barcode
table ``FitnessAssay1_genotypes_version9.txt``. Both are byte-identical to Hale 2024
Supplemental Data 2 and 1 (same sha256, measured). The Hale 2024 store encodes the same
segregants from the denser 14,395-marker Supplemental Data 12, which this deposit does
not release, so one segregant's mosaic here has the same parent calls at coarser block
boundaries and a different content hash; joining the two is a downstream concern and is
written up in the dataset note. 172 backgrounds carry at least one record (171 segregant
columns plus the BY parent ``x_BY_BYx``; ``BYa_1C_D8`` appears only in R_CON). Parents
are pinned exactly as in Hale 2024 (BY to S288C R64-4-1, 3S to the
``hale2024_322134S_variants`` set). No genome is consulted for any target: ``gene_orf``
and ``gene_name`` are stored as released (335,342 gene rows have ``gene_name`` ``NA`` and
carry the ORF in its place).

PHENOTYPE. ``MeasurementType.relative_fitness``: PyFitSeq lineage fitness over the time
axis 0, 2, 4, 6 generations (four time points T0-T3), minus the assay's control-gRNA
median and the R_CON lineage mean (released ``fitness``; ``fitness - raw_fitness`` is one
constant per table, -0.110562 for R_ATC and -0.122638 for R_CON, and the R_CON mean is
2.0e-15, measured). Uncertainty = the released ``error``, PyFitSeq's observed-information
standard error (sourced through Hale 2024's ``FITSEQ_ERROR``; "Fitness estimation was
performed as previously described").

ENVIRONMENT. SC minus uracil with 2% glycerol and 2% ethanol in place of glucose, 30 C
with shaking, three 24 h transfers (T0 to T3, 72 h, 6 generations); R_ATC carries
anhydrotetracycline at 250 ng/mL, R_CON none.

RAW MIRROR. ``$DATA_ROOT/torchcell-raw/goldsteinGlobalEpistasisBudding2025/``: the
figshare deposit 10.25386/genetics.29150642 as released, plus five small zip members
extracted beside it by ``deposit_zip_members`` (``zip_member`` retrieval over the pinned
containers): the two genotype tables the loader reads and three code files its sourced
values quote.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import logging
import os
import os.path as osp
import pickle
import zipfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import pandas as pd
from pydantic import BaseModel
from tqdm import tqdm

from torchcell.data import (
    ExperimentDataset,
    Organism,
    check_manifest_pin,
    compute_sha256_hash,
    link_verified,
    post_process,
    verify_raw_files,
)
from torchcell.data.data import ExperimentReferenceIndex
from torchcell.data.experiment_dataset import canonical_json
from torchcell.datamodels.compound_identity import resolved_compound
from torchcell.datamodels.media import SC_URA
from torchcell.datamodels.pydant import ModelStrict
from torchcell.datamodels.schema import (
    AssayType,
    Concentration,
    ConcentrationUnit,
    CrisprConstruct,
    CrisprInterferencePerturbation,
    Environment,
    EnvironmentPerturbationType,
    EnvironmentResponsePhenotype,
    Experiment,
    ExperimentReference,
    MeasurementType,
    Media,
    MediaComponent,
    MediaComponentRole,
    PerturbedSegregantGenotype,
    Publication,
    ReferenceGenome,
    SampleUnit,
    SegregantGenotype,
    SegregantParent,
    SegregantPerturbationExperiment,
    SegregantPerturbationExperimentReference,
    SmallMoleculePerturbation,
    Temperature,
    UncertaintyType,
)
from torchcell.datasets.dataset_registry import register_dataset
from torchcell.datasets.scerevisiae import hale2024
from torchcell.literature.manifest import (
    ROLE_RAW_DATA,
    ArtifactRecord,
    Manifest,
    RetrievalMethod,
    RetrievalRecord,
)
from torchcell.sequence import GeneSet
from torchcell.sequence.genome.registry import (
    SGD_S288C_R64,
    SGD_S288C_R64_GENBANK_ACCESSION,
)
from torchcell.sequence.genome.scerevisiae import SCerevisiaeGenome
from torchcell.verification.report import Provenance
from torchcell.verification.sourced import SourcedValue

log = logging.getLogger(__name__)

# --------------------------------------------------------------------------- #
# Provenance anchors
# --------------------------------------------------------------------------- #
CITATION_KEY = "goldsteinGlobalEpistasisBudding2025"
PAPER_DOI = "10.1093/genetics/iyaf136"
FIGSHARE_DOI = "10.25386/genetics.29150642"
RAW_DIR_REL = f"torchcell-raw/{CITATION_KEY}"
LIBRARY_DIR_REL = f"torchcell-library/{CITATION_KEY}"
PAPER_MD_SHA256 = "e1b9c18c1b53cff085ba156f8369dda23e81590774cd87a1f7d3f132791fcbc4"
README_REL = "data/READ_ME.txt"
README_SHA256 = "6a9eda9c5f57a30987495d724176451d23e58e89b9e4367d6ab087458376df4b"

SI10 = "Supplemental_Information_10.csv.zip"
SI11 = "Supplemental_Information_11.csv.zip"
MATRIX = "genotype_array_HMM_rmdup_version3_PanelOnly_SmallFix1.txt"
SEGREGANT_TABLE = "FitnessAssay1_genotypes_version9.txt"

SOURCE_DATA_ZIP_REL = "data/source_data.zip"
DATA_PROCESSING_ZIP_REL = "data/data_processing.zip"
ANALYSIS_SCRIPTS_ZIP_REL = "data/analysis_scripts.zip"
#: sha256 of the three figshare containers the extracted members come from.
CONTAINER_SHA256: dict[str, str] = {
    SOURCE_DATA_ZIP_REL: "c5219b130c25485ccc84304b308693ab97cca4dd2fdc30d8a18fdd7cbd8437cb",
    DATA_PROCESSING_ZIP_REL: "693f61e866e4732fd23b7026b07c88da8ebd7fe2539c50dc77f2337de356fbf8",
    ANALYSIS_SCRIPTS_ZIP_REL: "addde0f59634cf422eef7db2473a4ebca6aa858a2745860c181617d0225bbc98",
}  # fmt: skip


class ZipMember(ModelStrict):
    """One file extracted from a deposited zip into the raw mirror, pinned twice."""

    relpath: str
    container: str
    member: str
    sha256: str


FITSEQ_JOB_REL = "code/EIGHT_fitseq.job"
FLASKNORM_REL = "code/2_R_BAR_flasknorm_V20.R"
CLEAN_REL = "code/1_R_BAR_CLEAN_V20.R"
ZIP_MEMBERS: dict[str, ZipMember] = {
    m.relpath: m
    for m in (
        ZipMember(relpath=f"data/source_data/{MATRIX}", container=SOURCE_DATA_ZIP_REL, member=f"source_data/{MATRIX}", sha256="09c2ba7f4ebbf1b408ecdd3307f12f8293edc4d7644a0b5e67b51c2924fe6a41"),
        ZipMember(relpath=f"data/source_data/{SEGREGANT_TABLE}", container=SOURCE_DATA_ZIP_REL, member=f"source_data/{SEGREGANT_TABLE}", sha256="348b9e0ce2edb864caa09d343e52d9506c9aba5c193832e5bd1db050fb97c2f3"),
        ZipMember(relpath=FITSEQ_JOB_REL, container=DATA_PROCESSING_ZIP_REL, member="data_processing/EIGHT_fitseq.job", sha256="627380d2f68a129474e902b3347d3b72ce1284e20a1d7217c1c7660299a029cb"),
        ZipMember(relpath=FLASKNORM_REL, container=ANALYSIS_SCRIPTS_ZIP_REL, member="analysis_scripts/2_R_BAR_flasknorm_V20.R", sha256="9b97a62b38d30fbe364e8479caf5af2037c2c4d2ce1a4cf7b1e455f83ae88f8c"),
        ZipMember(relpath=CLEAN_REL, container=ANALYSIS_SCRIPTS_ZIP_REL, member="analysis_scripts/1_R_BAR_CLEAN_V20.R", sha256="1227ddf33bf54f9f85dfdf09860c9c960f6feeb5918f006116c267dc5f2949b8"),
    )
}  # fmt: skip


class RawFile(ModelStrict):
    """One file ``process()`` reads: its name in ``raw/``, mirror path and sha256."""

    name: str
    relpath: str
    sha256: str


RAW_FILES: dict[str, RawFile] = {
    f.name: f
    for f in (
        RawFile(name=SI10, relpath=f"data/{SI10}", sha256="36a69b73d0ff4ce58d1515ff4ad745a103d8893da2a25882671587c55bee953c"),
        RawFile(name=SI11, relpath=f"data/{SI11}", sha256="6c3690b6fd53da03ffe6ef4dd2223ac5d1de7cddabd8428c1b8a507a8348871f"),
        RawFile(name=MATRIX, relpath=f"data/source_data/{MATRIX}", sha256=ZIP_MEMBERS[f"data/source_data/{MATRIX}"].sha256),
        RawFile(name=SEGREGANT_TABLE, relpath=f"data/source_data/{SEGREGANT_TABLE}", sha256=ZIP_MEMBERS[f"data/source_data/{SEGREGANT_TABLE}"].sha256),
    )
}  # fmt: skip


# --------------------------------------------------------------------------- #
# The assays and the release shape
# --------------------------------------------------------------------------- #
class AssaySpec(ModelStrict):
    """One released respiratory assay: its lineage table and whether aTc was added."""

    screen_id: Literal["R_ATC", "R_CON"]
    released_file: str
    zip_member: str
    induced: bool
    #: rows of the released table, and rows whose ``gene_orf`` names a gene (measured)
    released_rows: int
    gene_rows: int


ASSAYS: list[AssaySpec] = [
    AssaySpec(screen_id="R_ATC", released_file=SI10, zip_member="Supplemental_Information_10.csv", induced=True, released_rows=3101845, gene_rows=3063933),
    AssaySpec(screen_id="R_CON", released_file=SI11, zip_member="Supplemental_Information_11.csv", induced=False, released_rows=3039903, gene_rows=3003157),
]  # fmt: skip
RELEASED_ROWS = sum(a.released_rows for a in ASSAYS)  # 6,141,748
EXPECTED_RECORDS = sum(a.gene_rows for a in ASSAYS)  # 6,067,090
#: Released control-gRNA lineages kept out of the store (37,912 + 36,746), #1171.
CONTROL_LINEAGES = RELEASED_ROWS - EXPECTED_RECORDS  # 74,658
#: Rows of the two pre-QC ``source_data`` tables that no Supplemental Information row
#: matches (4,047,449 + 3,606,145, measured): barcodes with no released identity.
PRE_QC_ROWS_NOT_RELEASED_AS_LINEAGES = 7_653_594
COMMIT_EVERY = 250_000


# --------------------------------------------------------------------------- #
# Sourced values (verbatim from the mirror bytes)
# --------------------------------------------------------------------------- #
def _paper(value: Any, quote: str, *, note: str | None = None) -> SourcedValue:
    return SourcedValue(
        value=value,
        quote=quote,
        note=note,
        provenance=Provenance(
            source_uri="paper.md",
            citation_key=CITATION_KEY,
            sha256=PAPER_MD_SHA256,
            method="MinerU OCR of the publisher PDF (torchcell-library mirror)",
            page="Materials and methods; Results; Data availability",
        ),
    )


_RAW_SHA256: dict[str, str] = {
    README_REL: README_SHA256,
    **{m.relpath: m.sha256 for m in ZIP_MEMBERS.values()},
}


def _raw(value: Any, path: str, quote: str, *, note: str | None = None) -> SourcedValue:
    """A value anchored to a raw-mirror file (root: ``$DATA_ROOT/torchcell-raw``)."""
    return SourcedValue(
        value=value,
        quote=quote,
        note=note,
        provenance=Provenance(
            source_uri=path,
            citation_key=CITATION_KEY,
            sha256=_RAW_SHA256[path],
            method="figshare deposit 10.25386/genetics.29150642 (raw mirror)",
            page=path,
        ),
    )


TEMPERATURE_C = _paper(
    30.0,
    "The cultures were grown at $3 0 ~ ^ { \\circ } \\mathrm { C }$ with shaking for "
    "$2 4 \\mathrm { { h } }$ to generate the first time point (T1).",
)
AEROBICITY = _paper(
    "aerobic",
    "The cultures were grown at $3 0 ~ ^ { \\circ } \\mathrm { C }$ with shaking for "
    "$2 4 \\mathrm { { h } }$ to generate the first time point (T1).",
    note="shaken cultures on respiratory carbon sources; no anaerobic handling is "
    "described",
)
RESPIRATORY_MEDIUM = _paper(
    "SC-URA + 2% glycerol + 2% ethanol",
    "Respiratory media consisted of SC-URA with $2 \\%$ glycerol and $2 \\%$ ethanol, "
    "while fermentative media used SC-URA with $2 \\%$ glucose.",
    note="the paper prints '2%' with no w/v or v/v basis, so the two carbon sources "
    "carry ConcentrationUnit.percent; every other component is the library SC-Ura",
)
ATC_DOSE_UG_PER_ML = _paper(
    0.25,
    "gRNA expression was induced by adding aTc at a final concentration of $2 5 0 "
    "\\mathrm { n g / m L }$ .",
    note="250 ng/mL stored as 0.25 ug/mL (ConcentrationUnit has no ng/mL member)",
)
ASSAYS_IN_PARALLEL = _paper(
    ("R_ATC", "R_CON"),
    "For each environment, parallel assays were conducted with and without aTc, with "
    "harvesting occurring simultaneously.",
)
DURATION_HOURS = _paper(
    72.0,
    "Subsequently, $2 5 0 \\mathrm { m L }$ of the T1 culture was transferred into "
    "$7 5 0 \\mathrm { m L }$ of fresh media and grown for another $2 4 \\mathrm { { h } "
    "}$ to produce the next time point (T2).",
    note="each transfer is 24 h and the released tables carry T0, T1, T2, T3 (three "
    "transfers), so T0 to T3 is 3 x 24 h = 72 h; the product is ours, each factor is "
    "stated",
)
RELATIVE_TO_POPULATION = _paper(
    MeasurementType.relative_fitness,
    "This software estimates the relative chance of doubling for each lineage relative "
    "to the mean chance of doubling for all lineages in the whole population, based on "
    "variation in the frequencies of individual lineages.",
)
CON_MEAN_ZERO = _paper(
    0.0,
    "To make the interpretation of fitness values more intuitive without affecting any "
    "analysis, all fitness estimates were adjusted such that the mean fitness of all "
    "lineages in the CON assay was zero.",
)
CONTROL_GUIDES = _paper(
    83,
    "83 control gRNAs that target intergenic and noncoding regions were used as a "
    "common reference point between the experimental and control assays.",
    note="the released respiratory tables carry 85 guides with gene_orf NA (measured)",
)
QC_REMOVAL = _paper(
    "lineages removed by the authors before release",
    "any lineages with ${ < } 5$ reads at the first time point (T0) were removed from "
    "the data set",
    note="the sentence continues with the log-likelihood rule and the sparse segregant "
    "and gRNA barcodes; these are the source_data rows with no Supplemental "
    "Information 10 / 11 row",
)
FITNESS_AS_HALE = _paper(
    hale2024.CITATION_KEY,
    "Fitness estimation was performed as previously described (Hale et al. 2024 ).",
    note="the deferral that carries the PyFitSeq error type (hale2024.FITSEQ_ERROR)",
)
POOL_AS_HALE = _paper(
    hale2024.CITATION_KEY,
    "Further details about these transformations, including selection protocols, are "
    "provided in (Hale et al. 2024).",
    note="the deferral that carries the dCas9-Mxi1 effector (hale2024.EFFECTOR) and the "
    "transformed BY parent (hale2024.BY_PARENT_TRANSFORMED)",
)
FERMENTATIVE_IN_HALE = _paper(
    "CrispriSegregantHale2024Dataset",
    "Processed data for fermentative media are reported in Hale et al. (2024).",
)
ALLELE_CODING = _raw(
    {0: hale2024.BY_NAME, 1: hale2024.THREE_S_NAME},
    README_REL,
    "'0' indicates the BY allele, '1' indicates the 3S allele.",
)
SI10_IS_INDUCED = _raw(
    "R_ATC", README_REL, "Fitness assay data for respiratory with aTc induction"
)
SI11_IS_CONTROL = _raw(
    "R_CON",
    README_REL,
    "Control version of Supplementary information 10 lacking aTc induction",
)
FITSEQ_TIME_AXIS = _raw(
    [0.0, 2.0, 4.0, 6.0],
    FITSEQ_JOB_REL,
    "-t 0 2 4 6",
    note="the four fitted time points T0-T3 in generations (the released tables carry "
    "exactly T0, T1, T2, T3); 6 generations from T0 to T3",
)
NORMALIZATION_MEDIAN = _raw(
    "control-gRNA median", FLASKNORM_REL, "atc$fitness = atc$raw_fitness - atc.med"
)
NORMALIZATION_CON_MEAN = _raw(
    "CON mean", FLASKNORM_REL, "con$fitness = con$fitness - mean(con$fitness)"
)
CONTROL_ORF_NA = _raw(
    "NA", FLASKNORM_REL, "atc.cguides = unique(atc$guide_seq[atc$gene_orf == 'NA'])"
)
QC_THRESHOLDS = _raw(
    (100, 2, 5, 5.0916, "NE"),
    CLEAN_REL,
    "third <- list(100, 2, 5, 5.0916, 'NE')",
    note="segregant barcodes with fewer than 100 guides, guide barcodes seen fewer than "
    "2 times, T0 below 5, log likelihood below 5.0916, non-essential-library guides",
)

#: Audited against the literature mirror (``$DATA_ROOT/torchcell-library``).
SOURCED_VALUES: list[SourcedValue] = [
    TEMPERATURE_C, AEROBICITY, RESPIRATORY_MEDIUM, ATC_DOSE_UG_PER_ML,
    ASSAYS_IN_PARALLEL, DURATION_HOURS, RELATIVE_TO_POPULATION, CON_MEAN_ZERO,
    CONTROL_GUIDES, QC_REMOVAL, FITNESS_AS_HALE, POOL_AS_HALE, FERMENTATIVE_IN_HALE,
]  # fmt: skip
#: Audited against the raw mirror (``$DATA_ROOT/torchcell-raw``).
RAW_SOURCED_VALUES: list[SourcedValue] = [
    ALLELE_CODING, SI10_IS_INDUCED, SI11_IS_CONTROL, FITSEQ_TIME_AXIS,
    NORMALIZATION_MEDIAN, NORMALIZATION_CON_MEAN, CONTROL_ORF_NA, QC_THRESHOLDS,
]  # fmt: skip
#: Values the paper defers to Hale 2024; audited there against that paper's mirror.
DEFERRED_TO_HALE: list[SourcedValue] = [
    hale2024.EFFECTOR,
    hale2024.FITSEQ_ERROR,
    hale2024.BY_PARENT_TRANSFORMED,
    hale2024.CROSS_PARENTS,
]

DURATION_GENERATIONS = float(FITSEQ_TIME_AXIS.value[-1])
CALL_METHOD = (
    "HMM-corrected hard calls (R HMM package; Matsui 2022 Methods) from ~10x "
    "whole-genome sequencing, chromosome ends (30 kb) omitted, adjacent non-recombining "
    "SNPs collapsed; released as source_data/genotype_array_HMM_rmdup_version3_"
    "PanelOnly_SmallFix1.txt of the Goldstein 2025 figshare deposit (5,717 markers, "
    "0 = BY, 1 = 3S; byte-identical to Hale 2024 Supplemental Data 2); NA cells uncalled"
)
UNITS = (
    "PyFitSeq Malthusian fitness of one double-barcode lineage relative to its pooled "
    "population (generations 0, 2, 4, 6), minus the assay's control-gRNA median and "
    "the R_CON lineage mean (released 'fitness'); uncertainty = PyFitSeq estimation "
    "error"
)
UNITS_REFERENCE = (
    "0 = the mean relative fitness of all R_CON lineages; both respiratory assays are "
    "first aligned on the median of their retained control gRNAs"
)


def _carbon(name: str) -> MediaComponent:
    return MediaComponent(
        compound=resolved_compound(name),
        role=MediaComponentRole.carbon_source,
        concentration=Concentration(value=2.0, unit=ConcentrationUnit.percent),
        provenance=[RESPIRATORY_MEDIUM],
    )


SC_URA_GLYCEROL_ETHANOL: Media = Media(
    name="SC-Ura + 2% glycerol + 2% ethanol (respiratory; no glucose)",
    state=SC_URA.state,
    is_synthetic=SC_URA.is_synthetic,
    base_medium=SC_URA.base_medium,
    components=[
        *(c for c in SC_URA.components if c.role != MediaComponentRole.carbon_source),
        _carbon("glycerol"),
        _carbon("ethanol"),
    ],
    dropouts=list(SC_URA.dropouts),
    provenance=[*SC_URA.provenance, RESPIRATORY_MEDIUM],
)
"""SC-Ura with its glucose replaced by the paper's two respiratory carbon sources."""


# --------------------------------------------------------------------------- #
# Raw mirror
# --------------------------------------------------------------------------- #
def _data_root() -> str:
    from dotenv import load_dotenv

    load_dotenv()
    return os.environ["DATA_ROOT"]


def raw_mirror_dir(data_root: str | None = None) -> Path:
    """``$DATA_ROOT/torchcell-raw/goldsteinGlobalEpistasisBudding2025``."""
    return Path(data_root or _data_root()) / RAW_DIR_REL


def load_manifest(data_root: str | None = None) -> Manifest:
    """Read the raw mirror's ``manifest.json``."""
    return Manifest.model_validate_json(
        (raw_mirror_dir(data_root) / "manifest.json").read_text()
    )


def manifest_record(manifest: Manifest, relpath: str) -> ArtifactRecord:
    """The manifest's record of one mirror file."""
    for record in manifest.files:
        if record.path == relpath:
            return record
    raise KeyError(f"{relpath} is not in the raw-mirror manifest")


def deposit_zip_members(data_root: str | None = None) -> list[str]:
    """Extract ``ZIP_MEMBERS`` beside their containers and record each in the manifest.

    Each container must be the manifest's pinned figshare file; each member must hash to
    its module pin. An existing identical file is kept, a different one is refused, and
    a member already in the manifest is not recorded twice. Returns the mirror-relative
    paths newly added to the manifest.
    """
    root = raw_mirror_dir(data_root)
    manifest = load_manifest(data_root)
    known = {record.path for record in manifest.files}
    added: list[str] = []
    for member in ZIP_MEMBERS.values():
        container = manifest_record(manifest, member.container)
        check_manifest_pin(
            member.container, container.sha256, CONTAINER_SHA256[member.container]
        )
        with zipfile.ZipFile(root / member.container) as archive:
            data = archive.read(member.member)
        sha = hashlib.sha256(data).hexdigest()
        if sha != member.sha256:
            raise RuntimeError(
                f"{member.member}: sha256 {sha} != pinned {member.sha256}"
            )
        dest = root / member.relpath
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists():
            if hashlib.sha256(dest.read_bytes()).hexdigest() != sha:
                raise RuntimeError(f"{dest} exists with a different sha256; refusing")
        else:
            dest.write_bytes(data)
        if member.relpath in known:
            continue
        manifest.files.append(
            ArtifactRecord(
                path=member.relpath,
                role=ROLE_RAW_DATA,
                bytes=len(data),
                sha256=sha,
                source=container.source,
                original_filename=osp.basename(member.member),
                retrieval=RetrievalRecord(
                    method=RetrievalMethod.direct_url,
                    source_url=container.source,
                    retriever="torchcell.literature.retrieve.zip_member",
                    params={
                        "url": container.source,
                        "member": member.member,
                        "container_sha256": container.sha256,
                    },
                    sha256=sha,
                    retrieved_at=datetime.now(UTC).isoformat(),
                ),
            )
        )
        added.append(member.relpath)
    if added:
        (root / "manifest.json").write_text(manifest.model_dump_json(indent=2))
    return added


class DropRule(BaseModel):
    """One rule that kept released rows out of the store, with its count and items."""

    rule: str
    scope: Literal["guide", "row"]
    description: str
    n_records: int
    per_assay: dict[str, int]
    items: list[str]


# --------------------------------------------------------------------------- #
# Dataset
# --------------------------------------------------------------------------- #
@register_dataset
class CrispriSegregantGoldstein2025Dataset(ExperimentDataset):
    """Goldstein 2025: one record per (double-barcode lineage, respiratory assay)."""

    organism = Organism.scerevisiae

    def __init__(
        self,
        root: str = "data/torchcell/crispri_segregant_goldstein2025",
        io_workers: int = 0,
        genome: SCerevisiaeGenome | None = None,
        transform: Any | None = None,
        pre_transform: Any | None = None,
        **kwargs: Any,
    ) -> None:
        """``genome`` is kept for the verifier's containment row; the build reads none."""
        self.genome = genome
        super().__init__(root, io_workers, transform, pre_transform, **kwargs)

    @property
    def experiment_class(self) -> type[Experiment]:
        """Experiment schema class produced by this dataset."""
        return SegregantPerturbationExperiment

    @property
    def reference_class(self) -> type[ExperimentReference]:
        """Experiment-reference schema class produced by this dataset."""
        return SegregantPerturbationExperimentReference

    @property
    def raw_file_names(self) -> list[str]:
        """The two lineage tables, the genotype matrix and the segregant table."""
        return list(RAW_FILES)

    def download(self) -> None:
        """Symlink the manifest-listed mirror files into ``raw/`` and verify each sha256."""
        data_root = _data_root()
        manifest = load_manifest(data_root)
        os.makedirs(self.raw_dir, exist_ok=True)
        for name, raw in RAW_FILES.items():
            check_manifest_pin(
                raw.relpath, manifest_record(manifest, raw.relpath).sha256, raw.sha256
            )
            src = raw_mirror_dir(data_root) / raw.relpath
            if not src.exists():
                raise RuntimeError(f"required raw artifact missing from mirror: {src}")
            link_verified(src, osp.join(self.raw_dir, name), raw.sha256)
        log.info("Goldstein 2025 raw files linked into %s", self.raw_dir)

    # ---- environment / phenotype / reference ---------------------------------
    @staticmethod
    def environment_for(induced: bool) -> Environment:
        """SC-Ura glycerol + ethanol, 30 C, 72 h; aTc at 250 ng/mL when induced."""
        perturbations: list[EnvironmentPerturbationType] = (
            [
                SmallMoleculePerturbation(
                    compound=resolved_compound("anhydrotetracycline"),
                    concentration=Concentration(
                        value=ATC_DOSE_UG_PER_ML.value, unit=ConcentrationUnit.ug_per_ml
                    ),
                )
            ]
            if induced
            else []
        )
        return Environment(
            media=SC_URA_GLYCEROL_ETHANOL,
            temperature=Temperature(value=TEMPERATURE_C.value),
            perturbations=perturbations,
            aerobicity=AEROBICITY.value,
            duration_hours=DURATION_HOURS.value,
            duration_generations=DURATION_GENERATIONS,
        )

    @staticmethod
    def phenotype_for(
        screen_id: str, fitness: float, error: float, replicate_id: str
    ) -> EnvironmentResponsePhenotype:
        """One lineage's released fitness and PyFitSeq standard error in one assay."""
        return EnvironmentResponsePhenotype(
            measurement_type=MeasurementType.relative_fitness,
            assay_type=AssayType.pooled_competitive_growth_barcode,
            environment_response=fitness,
            environment_response_uncertainty=error,
            environment_response_uncertainty_type=UncertaintyType.standard_error,
            n_samples=1,
            sample_unit=SampleUnit.biological_replicate,
            units=UNITS,
            screen_id=screen_id,
            replicate_id=replicate_id,
        )

    def reference_for(
        self, spec: AssaySpec, environment: Environment
    ) -> SegregantPerturbationExperimentReference:
        """0 = the R_CON lineage mean; the reference environment is the assay's own."""
        return SegregantPerturbationExperimentReference(
            dataset_name=self.name,
            genome_reference=ReferenceGenome(
                species="Saccharomyces cerevisiae",
                strain="S288C",
                ploidy="haploid",
                assembly_set=SGD_S288C_R64,
                assembly_accession=SGD_S288C_R64_GENBANK_ACCESSION,
            ),
            environment_reference=environment,
            phenotype_reference=EnvironmentResponsePhenotype(
                measurement_type=MeasurementType.relative_fitness,
                assay_type=AssayType.pooled_competitive_growth_barcode,
                environment_response=CON_MEAN_ZERO.value,
                units=UNITS_REFERENCE,
                screen_id=spec.screen_id,
            ),
        )

    # ---- genotypes ------------------------------------------------------------
    @staticmethod
    def build_backgrounds(
        names: list[str],
        matrix: pd.DataFrame,
        parents: tuple[SegregantParent, SegregantParent],
    ) -> dict[str, SegregantGenotype]:
        """One mosaic per named column, each asserted to round-trip to its calls."""
        out: dict[str, SegregantGenotype] = {}
        for name in names:
            if name not in matrix.columns:
                raise ValueError(f"{name}: no column in {MATRIX}")
            markers = hale2024.called_markers(matrix, name)
            blocks = hale2024.encode_blocks(markers)
            if hale2024.expand_blocks(blocks, markers) != markers.calls:
                raise ValueError(f"{name}: block round trip failed")
            out[name] = SegregantGenotype(
                cross=hale2024.CROSS,
                segregant_id=name,
                parent_1=parents[0],
                parent_2=parents[1],
                blocks=blocks,
                call_method=CALL_METHOD,
                marker_matrix_sha256=RAW_FILES[MATRIX].sha256,
            )
        return out

    @staticmethod
    def perturbation_for(
        orf: str, gene_name: str, guide_seq: str
    ) -> CrisprInterferencePerturbation:
        """The designed knockdown: released ORF and gene name + dCas9-Mxi1, this guide."""
        return CrisprInterferencePerturbation(
            systematic_gene_name=orf,
            perturbed_gene_name=gene_name,
            crispr=CrisprConstruct(
                effector=hale2024.EFFECTOR.value, guide_sequence=guide_seq, n_guides=1
            ),
        )

    # ---- build ----------------------------------------------------------------
    def _pointer(self, obj: BaseModel, hint: str, itxn: Any) -> Any:
        """``obj``'s dump, replaced by an interned ``$ref`` pointer when large enough."""
        holder: dict[str, Any] = {"x": obj.model_dump()}
        self._maybe_intern(holder, "x", obj, hint, itxn)
        return holder["x"]

    @staticmethod
    def _interned_pointer(obj: BaseModel, hint: str, itxn: Any) -> dict[str, str]:
        """Intern ``obj`` regardless of size and return its ``$ref`` pointer.

        A perturbation and the publication are constant across millions of records, and
        inline they keep each record above LMDB's half-page node limit (Hale 2024).
        """
        digest = compute_sha256_hash(canonical_json(obj))
        if itxn.get(digest.encode()) is None:
            itxn.put(digest.encode(), pickle.dumps(obj.model_dump()))
        return {"$ref": digest, "name": hint}

    def read_assay(self, spec: AssaySpec) -> pd.DataFrame:
        """One assay's released lineage table, checked against its measured shape."""
        frame = hale2024.read_lineage_table(
            osp.join(self.raw_dir, spec.released_file), spec.zip_member
        )
        if len(frame) != spec.released_rows:
            raise ValueError(
                f"{spec.screen_id}: {len(frame)} released rows, expected "
                f"{spec.released_rows}"
            )
        if set(frame["guide_category"].unique()) != {"E"}:
            raise ValueError(f"{spec.screen_id}: non-essential-library rows present")
        if frame[["fitness", "error"]].isna().any().any():
            raise ValueError(f"{spec.screen_id}: NaN fitness or error in the release")
        return frame

    @post_process
    def process(self) -> None:
        """Build one record per (lineage, assay) with gene-targeting guides."""
        verify_raw_files(
            self.raw_dir, {name: RAW_FILES[name].sha256 for name in self.raw_file_names}
        )
        data_root = _data_root()
        os.makedirs(self.preprocess_dir, exist_ok=True)
        os.makedirs(self.processed_dir, exist_ok=True)

        segregant_table = hale2024.read_segregant_table(
            osp.join(self.raw_dir, SEGREGANT_TABLE)
        )
        matrix = hale2024.read_genotype_matrix(osp.join(self.raw_dir, MATRIX))
        backgrounds = self.build_backgrounds(
            sorted(set(segregant_table["genotype"])),
            matrix,
            hale2024.build_parents(data_root),
        )
        seg_to_genotype = dict(
            zip(segregant_table["geno_bc"], segregant_table["genotype"], strict=True)
        )
        environments = {
            True: self.environment_for(True),
            False: self.environment_for(False),
        }
        references = {
            a.screen_id: self.reference_for(a, environments[a.induced]) for a in ASSAYS
        }
        publication = Publication(doi=PAPER_DOI, doi_url=f"https://doi.org/{PAPER_DOI}")

        env, interned_env = self._open_write_lmdb(osp.join(self.processed_dir, "lmdb"))
        with interned_env.begin(write=True) as itxn:
            env_ptr = {
                k: self._pointer(v, str(SC_URA_GLYCEROL_ETHANOL.name), itxn)
                for k, v in environments.items()
            }
            ref_ptr = {
                k: self._pointer(v, self.name, itxn) for k, v in references.items()
            }
            pub_ptr = self._interned_pointer(publication, PAPER_DOI, itxn)
            bg_ptr = {k: self._pointer(v, k, itxn) for k, v in backgrounds.items()}
        role_of = {name: hale2024.background_role(name) for name in backgrounds}
        perturbations: dict[tuple[str, str], CrisprInterferencePerturbation] = {}
        pert_ptr: dict[tuple[str, str], Any] = {}

        idx = 0
        member_ranges: dict[str, tuple[int, int]] = {}
        dropped_control: dict[str, int] = {}
        control_guides: set[str] = set()
        target_genes: set[str] = set()
        served_backgrounds: set[str] = set()
        seen_lineages: dict[str, set[str]] = {}
        checked: set[tuple[str, str]] = set()
        for spec in ASSAYS:
            start = idx
            n_control = 0
            lineages: set[str] = set()
            induced = spec.induced
            frame = self.read_assay(spec)
            rows = tqdm(
                zip(
                    frame["geno_bc"].astype(str),
                    frame["guide_bc"].astype(str),
                    frame["fitness"].astype(float),
                    frame["error"].astype(float),
                    frame["genotype"].astype(str),
                    frame["guide_seq"].astype(str),
                    frame["gene_orf"],
                    frame["gene_name"],
                    strict=True,
                ),
                total=spec.released_rows,
                desc=spec.screen_id,
            )
            while chunk := list(itertools.islice(rows, COMMIT_EVERY)):
                # Interned rows commit before the records that point at them (LIFO).
                with (
                    env.begin(write=True) as txn,
                    interned_env.begin(write=True) as itxn,
                ):
                    for (
                        geno_bc,
                        guide_bc,
                        fitness,
                        error,
                        genotype,
                        guide_seq,
                        orf,
                        gene_name,
                    ) in chunk:
                        if seg_to_genotype.get(geno_bc) != genotype:
                            raise ValueError(
                                f"{spec.screen_id}: segregant barcode {geno_bc} is "
                                f"{seg_to_genotype.get(geno_bc)!r} in the segregant "
                                f"table, {genotype!r} here"
                            )
                        if not isinstance(orf, str):
                            n_control += 1
                            control_guides.add(guide_seq)
                            continue
                        key = (orf, guide_seq)
                        if key not in perturbations:
                            # The released gene name, or the ORF again when the cell
                            # is NA (the release names no gene for those rows).
                            released_name = (
                                gene_name if isinstance(gene_name, str) else orf
                            )
                            perturbations[key] = self.perturbation_for(
                                orf, released_name, guide_seq
                            )
                            pert_ptr[key] = self._interned_pointer(
                                perturbations[key], orf, itxn
                            )
                            target_genes.add(orf)
                        replicate_id = f"{geno_bc}_{guide_bc}"
                        if replicate_id in lineages:
                            raise ValueError(
                                f"{spec.screen_id}: lineage {replicate_id} twice"
                            )
                        lineages.add(replicate_id)
                        served_backgrounds.add(genotype)
                        phenotype = self.phenotype_for(
                            spec.screen_id, fitness, error, replicate_id
                        )
                        role = role_of[genotype]
                        experiment = {
                            "experiment_type": "segregant_perturbation",
                            "dataset_name": self.name,
                            "genotype": {
                                "background": bg_ptr[genotype],
                                "background_role": role,
                                "perturbations": [pert_ptr[key]],
                            },
                            "environment": env_ptr[induced],
                            "phenotype": phenotype.model_dump(),
                        }
                        if (spec.screen_id, genotype) not in checked:
                            # The composed dict must be exactly the pydantic dump with
                            # the constants swapped for their pointers.
                            checked.add((spec.screen_id, genotype))
                            full = SegregantPerturbationExperiment(
                                dataset_name=self.name,
                                genotype=PerturbedSegregantGenotype(
                                    background=backgrounds[genotype],
                                    background_role=role,
                                    perturbations=[perturbations[key]],
                                ),
                                environment=environments[induced],
                                phenotype=phenotype,
                            ).model_dump()
                            full["genotype"]["background"] = bg_ptr[genotype]
                            full["genotype"]["perturbations"] = [pert_ptr[key]]
                            full["environment"] = env_ptr[induced]
                            if full != experiment:
                                raise ValueError(
                                    f"{spec.screen_id}/{genotype}: composed record "
                                    "drifted"
                                )
                        record = {
                            "experiment": experiment,
                            "reference": ref_ptr[spec.screen_id],
                            "publication": pub_ptr,
                        }
                        txn.put(f"{idx}".encode(), pickle.dumps(record))
                        idx += 1
            member_ranges[spec.screen_id] = (start, idx)
            dropped_control[spec.screen_id] = n_control
            seen_lineages[spec.screen_id] = lineages
            if idx - start != spec.gene_rows:
                raise ValueError(
                    f"{spec.screen_id}: wrote {idx - start} records, expected "
                    f"{spec.gene_rows}"
                )
        env.close()
        interned_env.close()
        if idx != EXPECTED_RECORDS:
            raise ValueError(f"wrote {idx} records, expected {EXPECTED_RECORDS}")

        index = [
            ExperimentReferenceIndex(
                reference=references[spec.screen_id],
                member_indices=list(range(*member_ranges[spec.screen_id])),
            )
            for spec in ASSAYS
        ]
        with open(
            osp.join(self.preprocess_dir, "experiment_reference_index.json"), "w"
        ) as fh:
            json.dump([eri.model_dump() for eri in index], fh)
        rules = [
            DropRule(
                rule="control_guide_targets_no_gene",
                scope="guide",
                description=(
                    "the lineage carries a control gRNA (gene_orf NA) that targets an "
                    "intergenic or noncoding region; each lineage is a released "
                    "biological replicate, held out only because the schema has no "
                    "genotype for a CRISPRi guide aimed at a locus with no gene (owner "
                    "decision, #1171, as for Hale 2024)"
                ),
                n_records=sum(dropped_control.values()),
                per_assay=dropped_control,
                items=sorted(control_guides),
            )
        ]
        self._write_preprocess(
            backgrounds=backgrounds,
            served_backgrounds=served_backgrounds,
            target_genes=target_genes,
            member_ranges=member_ranges,
            seen_lineages=seen_lineages,
            rules=rules,
        )
        log.info("Wrote %d Goldstein 2025 records", idx)

    def _write_preprocess(
        self,
        *,
        backgrounds: dict[str, SegregantGenotype],
        served_backgrounds: set[str],
        target_genes: set[str],
        member_ranges: dict[str, tuple[int, int]],
        seen_lineages: dict[str, set[str]],
        rules: list[DropRule],
    ) -> None:
        def dump(name: str, payload: Any) -> None:
            with open(osp.join(self.preprocess_dir, name), "w") as fh:
                json.dump(payload, fh, indent=2)

        dump("target_genes.json", sorted(target_genes))
        dump("dropped_records.json", [r.model_dump() for r in rules])
        dump(
            "block_counts.json", {k: v.n_blocks for k, v in sorted(backgrounds.items())}
        )
        lineage_sets = list(seen_lineages.values())
        dump(
            "summary.json",
            {
                "records": member_ranges[ASSAYS[-1].screen_id][1],
                "member_ranges": member_ranges,
                "target_genes": len(target_genes),
                "backgrounds_with_records": sorted(served_backgrounds),
                "lineages_per_assay": {k: len(v) for k, v in seen_lineages.items()},
                "lineages_in_all_assays": len(set.intersection(*lineage_sets)),
                "lineages_in_any_assay": len(set.union(*lineage_sets)),
            },
        )

    # ---- gene set --------------------------------------------------------------
    def compute_gene_set(self) -> GeneSet:
        """The released target ORFs of the stored guides (written during ``process``)."""
        with open(osp.join(self.preprocess_dir, "target_genes.json")) as fh:
            genes = json.load(fh)
        if not genes:
            raise ValueError("no target gene was served")
        return GeneSet(genes)

    def preprocess_raw(
        self, df: pd.DataFrame, preprocess: dict[str, Any] | None = None
    ) -> pd.DataFrame:
        """Preprocessing happens inside process() for this dataset."""
        return df

    def create_experiment(self) -> None:
        """Records are assembled inside process()."""
        raise NotImplementedError(
            "CrispriSegregantGoldstein2025Dataset builds records in process()"
        )
