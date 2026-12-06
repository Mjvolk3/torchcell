# torchcell/datasets/scerevisiae/teyssonniere2024
# [[torchcell.datasets.scerevisiae.teyssonniere2024]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/datasets/scerevisiae/teyssonniere2024
# Test file: tests/torchcell/datasets/scerevisiae/test_teyssonniere2024.py
"""Teyssonniere 2024 species-wide natural-isolate proteomes (PNAS 121:e2319211121).

Teyssonniere et al. 2024 (doi:10.1073/pnas.2319211121) measured Scanning-SWATH
(DIA-NN 1.8) proteomes of natural *S. cerevisiae* isolates of the 1,011-genomes panel
(Peter 2018) grown in synthetic complete (SC) medium, the medium of the Caudal 2024
transcriptomes of the same panel. The Zenodo deposit (record 10567083,
``data_upload.zip``) ships the protein matrix in four files, one column per strain
(942 strain columns each). Two dataset classes, one per released quantification:

- ``ProteomeTeyssonniere2024Dataset``: ``..._genes_ORF.tsv``, 630 proteins, the
  paper's dataset (precursors detected in at least 80% of the samples).
- ``ProteomeDetection30Teyssonniere2024Dataset``:
  ``..._DetectionThreshold30_genes_ORF.tsv``, 887 proteins, the deposit's second
  quantification with the precursor detection threshold at 30%. Its 630 shared
  proteins are re-quantified from a wider precursor set, so their values differ from
  the first file and neither file is a subset of the other's values.

The value is the released linear MaxLFQ quantity after precursor-level batch-median
correction. A cell the release writes ``NA`` is key-absent, never imputed.

NOT STORED, with the reason. The two ``..._imputed_KNN_ORF.tsv`` and
``..._imputed_minVal_ORF.tsv`` members repeat the 630-protein matrix with its 19,441
``NA`` cells filled by imputation; every measured cell equals the non-imputed file
(checked by the data test), so they add computed fills and no measurement. The other
members of the deposit (the Caudal 2024 RNA-seq matrix, GWAS result tables, LD tables,
annotation and tree files) are not protein-abundance measurements of this paper and no
class here reads them. ``230719_turnover_data_export.txt`` holds the degradation rates the
paper takes from its ref. 45 (Muenzner 2024, served by that loader's turnover store), and
``CV_control.csv`` holds per-precursor CVs, a computed QC statistic.

GENOTYPE. Each isolate is a perturbation set off S288C built by
``torchcell.sequence.natural_isolate`` (``NaturalIsolateGenotypes``), the module every
natural-isolate loader on the Peter panel shares, so an isolate here is the same
``Genotype`` as in the Caudal 2024, Muenzner 2024, Peter 2018 and De Chiara 2022 stores.
The release spells the ``SACE_`` and ``XTRA_`` codes with a dot (``SACE.YAB``);
``peter_code`` maps them back. Of the 942 strain columns:

- 940 are isolates of the Peter panel and are built;
- ``Reference`` is FY4 (the deposit's ``FinalStrainInfo1040.csv`` row
  ``FY4;Reference;Lab strain``), the S288C-derived laboratory strain, built the way
  Muenzner 2024's FY4 is: no perturbation off S288C, no ``natural_isolate`` descriptor,
  and its own ``ReferenceGenome(strain="FY4")`` on the S288C R64 coordinate system.
  That FY4 descends from S288C (Winston 1995) is not mirrored; the ledger says so;
- ``XTRA.DCZ`` (F25, ploidy 3 in ``FinalStrainInfo1040.csv``) has no Peter 2018
  genome, so no genotype can be written and no record is built (constitution
  principle 2, the Muenzner ``XTRA.DGU`` precedent). The ledger counts its column and
  its measured cells.

REFERENCE. The release's own ``Reference`` column: the FY4 sample acquired in the same
experiment, which the paper calls "the reference strain". The phenotype reference is
that column's measured quantities (one sample, ``n_replicates`` 1); a protein FY4 lacks
has no reference key, and the ledger counts the isolate cells left without one. No
population statistic is computed, since the paper states none as a baseline.

Source: ``data_upload.zip`` in the raw mirror
``$DATA_ROOT/torchcell-raw/teyssonniereSpecieswideQuantitativeTranscriptomes2024/``,
pinned whole by sha256, with each member this loader reads pinned again by its own
sha256; Peter's files come from the genomes tier. The mirror records no PubMed ID, so
the publication is identified by DOI alone.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import logging
import math
import os
import os.path as osp
import pickle
import zipfile
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import lmdb
import pandas as pd
from pydantic import BaseModel, Field
from tqdm import tqdm

from torchcell.data import (
    ExperimentDataset,
    Organism,
    check_manifest_pin,
    link_verified,
    post_process,
    verify_raw_files,
)
from torchcell.datamodels.media import SC, restated
from torchcell.datamodels.schema import (
    DeletionPerturbation,
    Environment,
    Experiment,
    ExperimentReference,
    Genotype,
    Media,
    NaturalGeneAbsencePerturbation,
    NaturalGenePresencePerturbation,
    NaturalIsolateDescriptor,
    NaturalLossOfFunctionPerturbation,
    ProteinAbundanceExperiment,
    ProteinAbundanceExperimentReference,
    ProteinAbundancePhenotype,
    Publication,
    ReferenceGenome,
    SequenceVariantPerturbation,
    Temperature,
)
from torchcell.datasets.dataset_registry import register_dataset
from torchcell.literature.manifest import Manifest
from torchcell.sequence.genome.registry import (
    PETER2018_1011,
    SGD_S288C_R64,
    SGD_S288C_R64_GENBANK_ACCESSION,
    load_genome_manifest,
)
from torchcell.sequence.natural_isolate import (
    GENOTYPE_FILES,
    PRESENCE_NAME,
    NaturalIsolateGenotypes,
    link_genotype_files,
    panel_isolates,
)
from torchcell.verification.report import Provenance
from torchcell.verification.sourced import (
    ProvenanceGap,
    ProvenanceGapReason,
    SourcedValue,
)

logging.basicConfig(level=logging.INFO)
log = logging.getLogger(__name__)

CITATION_KEY = "teyssonniereSpecieswideQuantitativeTranscriptomes2024"
DOI = "10.1073/pnas.2319211121"
TITLE = (
    "Species-wide quantitative transcriptomes and proteomes reveal distinct genetic "
    "control of gene expression variation in yeast"
)
ZENODO_RECORD = "10567083"

PAPER_MD = "paper.md"
PAPER_MD_SHA256 = "8c38b3b0b30d14a62c9bc71838aa25b8bc17ee70f5d2d8a205610fc4f5abb11c"

RAW_DIR_REL = f"torchcell-raw/{CITATION_KEY}"
ZIP_NAME = "data_upload.zip"
ZIP_REL = f"data/{ZIP_NAME}"
ZIP_SHA256 = "a44335e5d9174a14bd67687df4f4e86c535d0eb52132b61201b539c0ab6fea38"
ZIP_URL = f"https://zenodo.org/api/records/{ZENODO_RECORD}/files/{ZIP_NAME}/content"

_MATRIX_DIR = "data_upload/DIA-NN_1.8/SCmedia_MBR_CommonPeptide_Approach"
MATRIX_MEMBER = (
    f"{_MATRIX_DIR}/211025_ProteomicsData_SCmediaMBR_DIA-NN-1.8_genes_ORF.tsv"
)
MATRIX_MEMBER_SHA256 = (
    "7bbd0c7e2482b543adc0bf108531d15191a3a3378c0ced16a83fcc0608521e19"
)
DETECTION30_MEMBER = (
    f"{_MATRIX_DIR}/211101_ProteomicsData_SCmediaMBR_DIA-NN-1.8_"
    "DetectionThreshold30_genes_ORF.tsv"
)
DETECTION30_MEMBER_SHA256 = (
    "9cc82e706d82c7ab1866aba1fb7547df8837a6ab7a16645865e0f29dfb908831"
)
KNN_MEMBER = f"{_MATRIX_DIR}/211025_ProteomicsData_SCmediaMBR_DIA-NN-1.8_genes_imputed_KNN_ORF.tsv"
KNN_MEMBER_SHA256 = "c542f47b56337faef03f54970706b4337e0c82244bdf0f72e0cd83da8567604b"
MINVAL_MEMBER = (
    f"{_MATRIX_DIR}/211025_ProteomicsData_SCmediaMBR_DIA-NN-1.8_genes_imputed_"
    "minVal_ORF.tsv"
)
MINVAL_MEMBER_SHA256 = (
    "1b0343d3ba0c479dec89540779f118087cb5e920b2d45f1439ff5729f661cd83"
)
README_MEMBER = f"{_MATRIX_DIR}/211025_README_Methods_SCmedia_DIA-NN_1.8.txt"
README_MEMBER_SHA256 = (
    "23bb018577b7e48c23b91650ed6380934e0319488ef1102750ef74817451dc98"
)
STRAIN_INFO_MEMBER = "data_upload/FinalStrainInfo1040.csv"
STRAIN_INFO_MEMBER_SHA256 = (
    "ac1710dfa33796a75f98b9080c0c6f0d4723ab517e043dab0b954b450f990cc9"
)

#: The released matrix members that are NOT stored, each with its measured reason.
NOT_STORED_MEMBERS: dict[str, str] = {
    KNN_MEMBER: "the 630-protein matrix with its 19,441 'NA' cells filled by KNN "
    "imputation; every measured cell equals the non-imputed member, so the file adds "
    "computed fills and no measurement",
    MINVAL_MEMBER: "the 630-protein matrix with its 19,441 'NA' cells filled by "
    "minimum-value imputation; every measured cell equals the non-imputed member, so "
    "the file adds computed fills and no measurement",
}

RAW_FILES = [ZIP_NAME, *GENOTYPE_FILES]
GENOTYPE_LEDGER = "natural_isolate_genotype_ledger.json"
LEDGER_NAME = "teyssonniere2024_ledger.json"
#: The genotype classes an isolate record carries, named here so the schema-impact
#: closure reads them from this module's imports; ``natural_isolate`` builds them.
GENOTYPE_CLASSES = (
    SequenceVariantPerturbation,
    NaturalGenePresencePerturbation,
    NaturalGeneAbsencePerturbation,
    DeletionPerturbation,
    NaturalLossOfFunctionPerturbation,
    NaturalIsolateDescriptor,
)

MEASUREMENT_TYPE = (
    "scanning_swath_ms_dia_nn_1_8_maxlfq_precursor_batch_corrected_quantity_detection80"
)
DETECTION30_MEASUREMENT_TYPE = (
    "scanning_swath_ms_dia_nn_1_8_maxlfq_precursor_batch_corrected_quantity_detection30"
)

PROTEIN_COLUMN = "Protein.Group"
RELEASE_MISSING = "NA"
REFERENCE_RELEASE_CODE = "Reference"
FY4_STRAIN = "FY4"
#: Release columns that are S288C-derived laboratory strains, with the strain name the
#: deposit's strain table must give them.
S288C_DERIVED: dict[str, str] = {REFERENCE_RELEASE_CODE: FY4_STRAIN}

STORE = "proteome_teyssonniere2024"
DETECTION30_STORE = "proteome_detection30_teyssonniere2024"

SINGLE_SAMPLE_SE_NOTE = (
    "the release holds one column per strain, one acquired sample, so a standard "
    "error over replicates does not exist for the record; the paper's replicate "
    "experiment (seven isolates, synthetic minimal medium, a different instrument) is "
    "not part of the deposited matrices"
)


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


def _readme_sv(value: object, quote: str, note: str | None = None) -> SourcedValue:
    """A SourcedValue pinned to the deposit's README member (its own sha256)."""
    return SourcedValue(
        value=value,
        provenance=Provenance(
            source_uri=f"{ZIP_REL}!{README_MEMBER}",
            citation_key=CITATION_KEY,
            sha256=README_MEMBER_SHA256,
            page=f"member of {ZIP_NAME} (sha256 {ZIP_SHA256})",
        ),
        quote=quote,
        note=note,
    )


MEDIUM_QUOTE = (
    "from cells cultivated in synthetic complete medium with amino acids in order to "
    "match the growth medium used for RNA sequencing (44)"
)
YNB_QUOTE = (
    r"[SC; $6 . 7 { \ : } 9 ^ { / \lfloor { } \mathclose \bgroup \Omega }$ yeast "
    "nitrogen base (MP"
)
RECIPE_QUOTE = (
    r"yeast nitrogen base (MP Biomedicals, Cat#114027512-CF), $2 0 { \mathfrak { g } "
    r"} / \lfloor$ glucose, $2 { \mathfrak { g } } / { \mathfrak { L } }$ synthetic "
    "complete amino acid mixture (MP Biomedicals, Cat#114400022)]"
)
LIQUID_CULTURE_QUOTE = (
    r"diluted $2 0 \times$ by transferring $8 0 \mu \iota$ per culture to deep-well "
    r"plates prefilled with $1 . 5 5 \mathrm { m L S C }$ liquid medium and one "
    "borosilicate glass bead per well."
)
GROWTH_QUOTE = (
    r"Plates were sealed with a permeable membrane and grown for $8 \mathfrak { h }$ "
    r"at 1,000 rpm, $3 0 ^ { \circ } \complement$ to exponential phase."
)
ACQUISITION_QUOTE = (
    "Data were recorded using Scanning SWATH acquisition (46) and the raw data was "
    "processed using DIA-NN software (version 1.8)"
)
DETECTION_QUOTE = (
    "Precursors were filtered according to their detection rate in the samples, with "
    r"a threshold set at $8 0 \%$ of detection rate across all the strains, while "
    "precursors with a coefficient of variation (CV) above 0.3 in the QC samples were "
    "excluded."
)
QUANTIFICATION_QUOTE = (
    "Batch correction was carried out at the precursor level using median batch "
    "correction, which consists in bringing the median value of the precursors in the "
    "different batches to the same level. Proteins were then quantified from the "
    "peptide abundance using the maxLFQ (73) function implemented in the DIA-NN R "
    "package. The resulting dataset consists of 630 proteins for 942 strains."
)
IMPUTATION_QUOTE = (
    "We imputed the missing value for further exploration using the KNN imputation "
    "method from the impute R package (74)."
)
REFERENCE_STRAIN_QUOTE = "the reference strain data was not considered"
DEPOSIT_QUOTE = (
    "The codes and data are now available on zenodo—https:// zenodo.org/records/"
    "10567083 (86)."
)
README_MATRIX_QUOTE = (
    "The resulting dataset consists of 630 proteins for 943 strains "
    "(211025_ProteomicsData_SCmediaMBR_DIA-NN-1.8_genes_ORF.tsv)."
)
README_DETECTION30_QUOTE = (
    "an additional data set with precursors detection rate filtered at 30% was "
    "generated, containing 887 proteins for 943 strains "
    "(211101_ProteomicsData_SCmediaMBR_DIA-NN-1.8_DetectionThreshold30_genes_ORF.tsv)."
)
README_IMPUTED_QUOTE = (
    "When needed, the data set was imputed using KNN or minVal as indicated."
)
README_QUANTIFICATION_QUOTE = (
    "Proteins were then quantified using the maxLFQ (10.1074/mcp.M113.031591) "
    "function implemented in the DIA-NN R package."
)

SOURCED_VALUES: dict[str, SourcedValue] = {
    "medium": _paper_sv(
        "synthetic complete (SC) medium with amino acids, the RNA-seq medium",
        MEDIUM_QUOTE,
        "reference 44 is Caudal 2024, whose records carry the same library SC object",
    ),
    "ynb": _paper_sv(
        "6.7 g/L yeast nitrogen base",
        YNB_QUOTE,
        "the OCR renders the printed '6.7 g/L' as the LaTeX run quoted here; the "
        "figure is recorded at the medium level because the library SC object expands "
        "the YNB powder into its components",
    ),
    "recipe": _paper_sv(
        "20 g/L glucose, 2 g/L synthetic complete amino acid mixture",
        RECIPE_QUOTE,
        "the OCR renders 'g/L' as LaTeX runs; 20 g/L glucose is the library SC "
        "glucose row, and the 2 g/L MP Biomedicals mixture is recorded at the medium "
        "level because the library SC object expands the amino acid powder into its "
        "components",
    ),
    "liquid_culture": _paper_sv(
        "liquid SC, 1.55 mL deep-well main culture", LIQUID_CULTURE_QUOTE
    ),
    "growth": _paper_sv(
        "8 h at 1,000 rpm and 30 C, harvested in exponential phase",
        GROWTH_QUOTE,
        "the OCR renders '8 h' and '30 °C' as the LaTeX runs quoted here",
    ),
    "acquisition": _paper_sv("Scanning SWATH, DIA-NN 1.8", ACQUISITION_QUOTE),
    "detection_threshold": _paper_sv(
        "precursors detected in at least 80% of samples; QC CV at most 0.3",
        DETECTION_QUOTE,
    ),
    "quantification": _paper_sv(
        "MaxLFQ on precursor-level batch-median-corrected quantities; 630 proteins "
        "for 942 strains",
        QUANTIFICATION_QUOTE,
        "the 942 strains are the 942 strain columns of the released matrix, the "
        "Reference (FY4) column among them",
    ),
    "imputation": _paper_sv(
        "missing values were imputed for the paper's analyses, not in the stored file",
        IMPUTATION_QUOTE,
    ),
    "reference_strain": _paper_sv(
        "the matrix holds a reference-strain sample (the 'Reference' column)",
        REFERENCE_STRAIN_QUOTE,
    ),
    "deposit": _paper_sv(f"Zenodo record {ZENODO_RECORD}", DEPOSIT_QUOTE),
}
"""Statements quoted from the mirrored paper OCR (``torchcell-library``)."""

DEPOSIT_SOURCED_VALUES: dict[str, SourcedValue] = {
    "matrix_file": _readme_sv(
        "630 proteins, the 80% detection matrix",
        README_MATRIX_QUOTE,
        "the README counts 943 strains; the file has 943 columns, the protein column "
        "and 942 strain columns",
    ),
    "detection30_file": _readme_sv(
        "887 proteins, precursor detection threshold 30%",
        README_DETECTION30_QUOTE,
        "943 columns again: the protein column and 942 strain columns",
    ),
    "imputed_files": _readme_sv(
        "the KNN and minVal members are imputed copies", README_IMPUTED_QUOTE
    ),
    "quantification": _readme_sv(
        "MaxLFQ (DIA-NN R package)", README_QUANTIFICATION_QUOTE
    ),
}
"""Statements quoted from the README member of the deposit (raw mirror)."""

GROWTH_DURATION_HOURS = 8.0
GROWTH_TEMPERATURE_C = 30.0

TEYSSONNIERE_SC: Media = restated(
    SC,
    SOURCED_VALUES["medium"],
    SOURCED_VALUES["ynb"],
    SOURCED_VALUES["recipe"],
    SOURCED_VALUES["liquid_culture"],
)
"""The proteome culture medium: the library ``SC`` composition plus the paper's own
Methods statements. Same ``media_identity`` as ``SC`` (provenance is not identity)."""


def culture_environment() -> Environment:
    """The main-culture condition: liquid SC, 30 C, 8 h to exponential phase."""
    return Environment(
        media=TEYSSONNIERE_SC,
        temperature=Temperature(value=GROWTH_TEMPERATURE_C),
        duration_hours=GROWTH_DURATION_HOURS,
    )


# --------------------------------------------------------------------------- #
# The deposit: zip members, matrices, strain table
# --------------------------------------------------------------------------- #
class ZipMemberSha256MismatchError(RuntimeError):
    """A zip member's bytes do not match the sha256 pin this loader records."""

    def __init__(self, member: str, expected: str, observed: str) -> None:
        """Record the member and both digests in the message."""
        self.member = member
        self.expected = expected
        self.observed = observed
        super().__init__(
            f"sha256 mismatch for zip member {member}: expected {expected}, "
            f"observed {observed}"
        )


def read_member(zip_path: str | Path, member: str, sha256: str) -> bytes:
    """The bytes of one member of the deposit, verified against its own pin.

    The member is read as data only; nothing inside the archive is executed.
    """
    with zipfile.ZipFile(zip_path) as archive:
        data = archive.read(member)
    observed = hashlib.sha256(data).hexdigest()
    if observed != sha256:
        raise ZipMemberSha256MismatchError(member, sha256, observed)
    return data


def _cell(text: str) -> float:
    """One released cell: ``NA`` is missing, anything else must parse as a float."""
    return math.nan if text == RELEASE_MISSING else float(text)


def abundance_matrix(data: bytes) -> pd.DataFrame:
    """A released matrix member as a float frame, proteins (ORF) x release strain codes.

    The release writes a missing quantity as the text ``NA``; that becomes NaN (a
    key-absent protein on the record). An empty cell, a cell that is not a decimal
    number, a non-finite or non-positive value, a repeated protein or a repeated strain
    column raises: the released quantity is a positive linear MaxLFQ value or ``NA``.
    Each cell is parsed by ``float`` so the stored value is the correctly rounded
    double of the released decimal text.
    """
    frame = pd.read_csv(
        io.BytesIO(data), sep="\t", dtype=str, keep_default_na=False, header=None
    )
    header = [str(c) for c in frame.iloc[0]]
    if header[0] != PROTEIN_COLUMN:
        raise ValueError(f"first column is {header[0]!r}, not {PROTEIN_COLUMN!r}")
    if len(set(header)) != len(header):
        raise ValueError("the matrix repeats a strain column")
    body = frame.iloc[1:]
    proteins = [str(p) for p in body.iloc[:, 0]]
    if len(set(proteins)) != len(proteins):
        raise ValueError("the matrix repeats a protein")
    text = body.iloc[:, 1:]
    if bool((text == "").to_numpy().any()):
        raise ValueError("the matrix holds an empty cell (missing is written 'NA')")
    values = text.map(_cell).astype(float)
    values.index = pd.Index(proteins)
    values.columns = pd.Index(header[1:])
    measured = values.to_numpy()[values.notna().to_numpy()]
    if not bool(((measured > 0) & (measured < math.inf)).all()):
        raise ValueError("the matrix holds a non-finite or non-positive quantity")
    out: pd.DataFrame = values
    return out


STRAIN_INFO_COLUMNS = ("Strain_name", "Standardized_name", "Ploidy", "Aneuploidies")


def strain_info(data: bytes) -> pd.DataFrame:
    """``FinalStrainInfo1040.csv`` as text, indexed by ``Standardized_name``.

    The member is semicolon-separated Latin-1 text. A missing column or a repeated
    standardized name raises.
    """
    frame = pd.read_csv(
        io.BytesIO(data), sep=";", dtype=str, keep_default_na=False, encoding="latin1"
    )
    absent = [c for c in STRAIN_INFO_COLUMNS if c not in frame.columns]
    if absent:
        raise ValueError(f"the strain table lacks columns {absent}")
    if frame["Standardized_name"].duplicated().any():
        raise ValueError("the strain table repeats a standardized name")
    return frame.set_index("Standardized_name")


def peter_code(release_code: str) -> str:
    """The Peter 2018 spelling of a release strain code (``SACE.YAB`` -> ``SACE_YAB``).

    The release writes the ``SACE_`` and ``XTRA_`` prefixes with a dot; three-letter
    codes are unchanged.
    """
    return release_code.replace(".", "_")


class RefusedIsolate(BaseModel):
    """A release column no record is built for, with the measured reason."""

    release_code: str
    strain_name: str | None = Field(
        description="FinalStrainInfo1040.csv 'Strain_name', when the table has the code"
    )
    ploidy: str | None = Field(
        description="FinalStrainInfo1040.csv 'Ploidy', as released"
    )
    n_measured: int = Field(description="measured (non-'NA') cells of the column")
    n_missing: int = Field(description="'NA' cells of the column")
    reason: str


class S288cDerivedIsolate(BaseModel):
    """A release column that is an S288C-derived laboratory strain, built on S288C."""

    release_code: str
    strain: str = Field(description="FinalStrainInfo1040.csv 'Strain_name'")
    ploidy: str = Field(description="FinalStrainInfo1040.csv 'Ploidy', as released")
    basis: str = Field(description="How the strain is resolved, and what is unsourced")


def s288c_derived_isolate(code: str, info: pd.DataFrame) -> S288cDerivedIsolate:
    """The strain-table row of an S288C-derived column, which must name its strain."""
    if code not in info.index:
        raise ValueError(f"the strain table has no row for {code!r}")
    row = info.loc[code]
    strain = str(row["Strain_name"])
    if strain != S288C_DERIVED[code]:
        raise ValueError(
            f"the strain table names {code!r} {strain!r}, not {S288C_DERIVED[code]!r}"
        )
    if str(row["Ploidy"]) != "1":
        raise ValueError(f"the strain table gives {strain} ploidy {row['Ploidy']}")
    return S288cDerivedIsolate(
        release_code=code,
        strain=strain,
        ploidy=str(row["Ploidy"]),
        basis=f"the release's {code!r} column, {strain} in {STRAIN_INFO_MEMBER}: an "
        "S288C-derived laboratory strain stored with no perturbation off S288C and "
        f"its own reference genome ReferenceGenome(strain={strain!r}, haploid); its "
        "descent from S288C (Winston 1995) is not mirrored",
    )


def match_isolates(
    values: pd.DataFrame, peter_isolates: set[str], info: pd.DataFrame
) -> tuple[dict[str, str], list[S288cDerivedIsolate], list[RefusedIsolate]]:
    """``{release code: Peter code}``, the S288C-derived columns, and the refusals.

    A column is matched by its Peter spelling alone; the strain table only describes
    an S288C-derived column and a refused one. Two release codes on one Peter isolate
    raise.
    """
    matched: dict[str, str] = {}
    s288c: list[S288cDerivedIsolate] = []
    refused: list[RefusedIsolate] = []
    for code in (str(c) for c in values.columns):
        if code in S288C_DERIVED:
            s288c.append(s288c_derived_isolate(code, info))
            continue
        peter = peter_code(code)
        if peter in peter_isolates:
            matched[code] = peter
            continue
        known = peter in info.index
        measured = int(values[code].notna().sum())
        refused.append(
            RefusedIsolate(
                release_code=code,
                strain_name=str(info.loc[peter, "Strain_name"]) if known else None,
                ploidy=str(info.loc[peter, "Ploidy"]) if known else None,
                n_measured=measured,
                n_missing=int(len(values.index) - measured),
                reason=(
                    f"no Peter 2018 genome: {peter!r} is not an isolate of "
                    f"{PRESENCE_NAME}, so no genotype can be written"
                ),
            )
        )
    if len(set(matched.values())) != len(matched):
        raise ValueError("two release codes map to one Peter isolate")
    return matched, s288c, refused


def s288c_derived_reference(
    reference: ExperimentReference, isolate: S288cDerivedIsolate
) -> ExperimentReference:
    """The shared reference with the strain's own genome: the S288C-derived background
    on the S288C R64 coordinate system, as the deletion loaders state BY4741.
    """
    return reference.model_copy(
        update={
            "genome_reference": ReferenceGenome(
                species="Saccharomyces cerevisiae",
                strain=isolate.strain,
                ploidy="haploid",
                assembly_set=SGD_S288C_R64,
                assembly_accession=SGD_S288C_R64_GENBANK_ACCESSION,
            )
        }
    )


class ProteomeLedger(BaseModel):
    """Every strain column and cell of one released matrix, accounted for."""

    member: str
    member_sha256: str
    measurement_type: str
    n_release_strain_columns: int
    n_release_proteins: int
    n_release_cells: int
    n_release_measured: int
    n_release_missing: int = Field(description="'NA' cells of the whole matrix")
    refused: list[RefusedIsolate]
    s288c_derived: list[S288cDerivedIsolate] = Field(
        description="release columns built on S288C with no perturbation (FY4)"
    )
    n_built: int = Field(description="records written: matched isolates plus FY4")
    n_measured_built: int = Field(description="abundance values stored on records")
    n_missing_built: int = Field(
        description="'NA' cells of built columns: key-absent, never imputed"
    )
    missing_by_strain: dict[str, int]
    reference_release_code: str
    n_reference_keys: int = Field(
        description="proteins the Reference column measured (the reference's keys)"
    )
    n_measured_without_reference: int = Field(
        description="stored values on proteins the Reference column left 'NA'"
    )
    not_stored_members: dict[str, str]


# --------------------------------------------------------------------------- #
# Raw mirror
# --------------------------------------------------------------------------- #
def _env_data_root() -> str:
    """``DATA_ROOT`` from the environment or the repo ``.env``."""
    from dotenv import load_dotenv

    load_dotenv()
    return os.environ["DATA_ROOT"]


def raw_mirror_dir(data_root: str | None = None) -> Path:
    """``$DATA_ROOT/torchcell-raw/teyssonniereSpecieswideQuantitativeTranscriptomes2024``."""
    return Path(data_root or _env_data_root()) / RAW_DIR_REL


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
# Datasets
# --------------------------------------------------------------------------- #
GENOME_REFERENCE = ReferenceGenome(
    species="Saccharomyces cerevisiae",
    strain="S288C",
    assembly_set=SGD_S288C_R64,
    assembly_accession=SGD_S288C_R64_GENBANK_ACCESSION,
)
PUBLICATION = Publication(doi=DOI, doi_url=f"https://doi.org/{DOI}")


def phenotype_of(column: pd.Series, measurement_type: str) -> ProteinAbundancePhenotype:
    """One strain column as a phenotype: measured proteins only, one sample each."""
    abundance = {str(k): float(v) for k, v in column.dropna().items()}
    return ProteinAbundancePhenotype(
        protein_abundance=abundance,
        protein_abundance_se=None,
        n_replicates={k: 1 for k in abundance},
        measurement_type=measurement_type,
        provenance_gaps=[
            ProvenanceGap(
                field="protein_abundance_se",
                reason=ProvenanceGapReason.not_applicable_single_measurement,
                note=SINGLE_SAMPLE_SE_NOTE,
            )
        ],
    )


class _TeyssonniereProteomeDataset(ExperimentDataset):
    """One released matrix member: raw files, download, genotypes and the build."""

    organism = Organism.scerevisiae
    member: str
    member_sha256: str
    measurement_type: str

    def _data_root(self) -> str:
        """Return ``$DATA_ROOT`` (mirror, genomes tier and build trees live under it)."""
        return _env_data_root()

    @property
    def raw_file_names(self) -> list[str]:
        """The Zenodo archive and Peter's six genotype files."""
        return RAW_FILES

    @property
    def experiment_class(self) -> type[Experiment]:
        """Experiment schema class produced by this dataset."""
        return ProteinAbundanceExperiment

    @property
    def reference_class(self) -> type[ExperimentReference]:
        """Experiment-reference schema class produced by this dataset."""
        return ProteinAbundanceExperimentReference

    def download(self) -> None:
        """Link the archive (raw mirror) and Peter's files (genomes tier) into ``raw/``.

        The archive's manifest record must equal the module pin; each Peter file is
        verified against the genomes tier's manifest. ``process`` re-verifies all seven.
        """
        data_root = self._data_root()
        os.makedirs(self.raw_dir, exist_ok=True)
        manifest = load_manifest(data_root)
        check_manifest_pin(ZIP_REL, manifest_sha256(manifest, ZIP_REL), ZIP_SHA256)
        link_verified(
            raw_mirror_dir(data_root) / ZIP_REL,
            osp.join(self.raw_dir, ZIP_NAME),
            ZIP_SHA256,
        )
        link_genotype_files(self.raw_dir, data_root)
        log.info("Teyssonniere 2024 raw files linked into %s", self.raw_dir)

    def _verify_raw(self, data_root: str) -> None:
        """Verify all seven raw files before any is read."""
        peter = load_genome_manifest(PETER2018_1011, data_root)
        verify_raw_files(
            self.raw_dir,
            {
                ZIP_NAME: ZIP_SHA256,
                **{name: peter.record(name).sha256 for name in GENOTYPE_FILES},
            },
        )

    def preprocess_raw(
        self, df: pd.DataFrame, preprocess: dict[str, Any] | None = None
    ) -> pd.DataFrame:
        """Preprocessing happens inside ``process()``."""
        return df

    def create_experiment(self) -> None:
        """Records are built inside ``process()``."""
        raise NotImplementedError("records are built inside process()")

    @post_process
    def process(self) -> None:
        """Build one proteome record per built strain column and write the ledger."""
        data_root = self._data_root()
        self._verify_raw(data_root)
        os.makedirs(self.preprocess_dir, exist_ok=True)
        zip_path = osp.join(self.raw_dir, ZIP_NAME)
        values = abundance_matrix(
            read_member(zip_path, self.member, self.member_sha256)
        )
        info = strain_info(
            read_member(zip_path, STRAIN_INFO_MEMBER, STRAIN_INFO_MEMBER_SHA256)
        )
        matched, s288c, refused = match_isolates(
            values, panel_isolates(self.raw_dir), info
        )
        if [isolate.release_code for isolate in s288c] != [REFERENCE_RELEASE_CODE]:
            raise ValueError(
                f"the matrix must hold exactly one {REFERENCE_RELEASE_CODE!r} column"
            )
        reference_column = values[REFERENCE_RELEASE_CODE]
        by_peter = {p: c for c, p in matched.items()}
        strains = sorted(by_peter)
        built_name = {
            **{by_peter[p]: p for p in strains},
            **{isolate.release_code: isolate.strain for isolate in s288c},
        }
        built = values[list(built_name)]
        missing = built.isna().sum(axis=0)
        unreferenced = built.loc[reference_column.isna()]
        ledger = ProteomeLedger(
            member=self.member,
            member_sha256=self.member_sha256,
            measurement_type=self.measurement_type,
            n_release_strain_columns=len(values.columns),
            n_release_proteins=len(values.index),
            n_release_cells=int(values.size),
            n_release_measured=int(values.notna().to_numpy().sum()),
            n_release_missing=int(values.isna().to_numpy().sum()),
            refused=refused,
            s288c_derived=s288c,
            n_built=len(built_name),
            n_measured_built=int(built.notna().to_numpy().sum()),
            n_missing_built=int(missing.sum()),
            missing_by_strain={
                built_name[str(c)]: int(n) for c, n in missing.items() if n
            },
            reference_release_code=REFERENCE_RELEASE_CODE,
            n_reference_keys=int(reference_column.notna().sum()),
            n_measured_without_reference=int(unreferenced.notna().to_numpy().sum()),
            not_stored_members=NOT_STORED_MEMBERS,
        )
        with open(osp.join(self.preprocess_dir, LEDGER_NAME), "w") as f:
            f.write(ledger.model_dump_json(indent=2))
        log.info(
            "%s: %d strain columns, %d refused (%s), %d built (%d S288C-derived); "
            "%d of %d released measurements stored",
            osp.basename(self.member),
            len(values.columns),
            len(refused),
            [r.release_code for r in refused],
            ledger.n_built,
            len(s288c),
            ledger.n_measured_built,
            ledger.n_release_measured,
        )

        environment = culture_environment()
        reference = ProteinAbundanceExperimentReference(
            dataset_name=self.name,
            genome_reference=GENOME_REFERENCE,
            environment_reference=environment.model_copy(),
            phenotype_reference=phenotype_of(reference_column, self.measurement_type),
        )
        genotypes = NaturalIsolateGenotypes(
            self.raw_dir, self.preprocess_dir, strains, data_root
        )
        genotypes.write_ledger(osp.join(self.preprocess_dir, GENOTYPE_LEDGER))
        pd.DataFrame(
            {"strain_id": [*strains, *(isolate.strain for isolate in s288c)]}
        ).to_csv(osp.join(self.preprocess_dir, "data.csv"), index=False)

        def records() -> Iterator[tuple[Experiment, ExperimentReference]]:
            for strain in strains:
                experiment = ProteinAbundanceExperiment(
                    dataset_name=self.name,
                    genotype=genotypes.genotype(strain),
                    environment=environment,
                    phenotype=phenotype_of(
                        values[by_peter[strain]], self.measurement_type
                    ),
                )
                yield experiment, reference
            # An S288C-derived column (FY4): no perturbation off S288C, its own genome.
            for isolate in s288c:
                experiment = ProteinAbundanceExperiment(
                    dataset_name=self.name,
                    genotype=Genotype(perturbations=[]),
                    environment=environment,
                    phenotype=phenotype_of(
                        values[isolate.release_code], self.measurement_type
                    ),
                )
                yield experiment, s288c_derived_reference(reference, isolate)

        env = lmdb.open(osp.join(self.processed_dir, "lmdb"), map_size=int(2e11))
        idx = 0
        with env.begin(write=True) as txn:
            for experiment, record_reference in tqdm(
                records(), total=len(built_name), desc="proteome strains"
            ):
                txn.put(
                    f"{idx}".encode(),
                    pickle.dumps(
                        {
                            "experiment": experiment.model_dump(),
                            "reference": record_reference.model_dump(),
                            "publication": PUBLICATION.model_dump(),
                        }
                    ),
                )
                idx += 1
        env.close()
        log.info("Wrote %d proteome records", idx)


@register_dataset
class ProteomeTeyssonniere2024Dataset(_TeyssonniereProteomeDataset):
    """The 630-protein matrix (80% detection): 940 Peter isolates and FY4."""

    organism = Organism.scerevisiae
    member = MATRIX_MEMBER
    member_sha256 = MATRIX_MEMBER_SHA256
    measurement_type = MEASUREMENT_TYPE

    def __init__(
        self,
        root: str = f"data/torchcell/{STORE}",
        io_workers: int = 0,
        transform: Any | None = None,
        pre_transform: Any | None = None,
        **kwargs: Any,
    ) -> None:
        """Initialize the dataset (one record per built strain column)."""
        super().__init__(root, io_workers, transform, pre_transform, **kwargs)


@register_dataset
class ProteomeDetection30Teyssonniere2024Dataset(_TeyssonniereProteomeDataset):
    """The 887-protein matrix (30% detection): 940 Peter isolates and FY4."""

    organism = Organism.scerevisiae
    member = DETECTION30_MEMBER
    member_sha256 = DETECTION30_MEMBER_SHA256
    measurement_type = DETECTION30_MEASUREMENT_TYPE

    def __init__(
        self,
        root: str = f"data/torchcell/{DETECTION30_STORE}",
        io_workers: int = 0,
        transform: Any | None = None,
        pre_transform: Any | None = None,
        **kwargs: Any,
    ) -> None:
        """Initialize the dataset (one record per built strain column)."""
        super().__init__(root, io_workers, transform, pre_transform, **kwargs)


#: Released strain columns, built records and held-out columns of each matrix.
RELEASED_STRAIN_COLUMNS = 942
EXPECTED_RECORDS = 941
EXPECTED_REFUSED = ("XTRA.DCZ",)
#: Built isolates that the built Caudal 2024 transcriptome store also holds (both
#: matrices carry the same strain columns), counted from the two built stores.
EXPECTED_CAUDAL_OVERLAP = 888

#: Store name -> (released member, its sha256, the method line of the report).
_STORE_SOURCES: dict[str, tuple[str, str, str]] = {
    STORE: (
        MATRIX_MEMBER,
        MATRIX_MEMBER_SHA256,
        "Scanning SWATH-MS (DIA-NN 1.8 MaxLFQ, precursor batch corrected), the "
        "630-protein matrix (80% detection); one sample per strain column vs the "
        "release's own Reference (FY4) column; genotype vs S288C from Peter 2018 by "
        "torchcell.sequence.natural_isolate",
    ),
    DETECTION30_STORE: (
        DETECTION30_MEMBER,
        DETECTION30_MEMBER_SHA256,
        "Scanning SWATH-MS (DIA-NN 1.8 MaxLFQ, precursor batch corrected), the "
        "887-protein matrix (30% detection); one sample per strain column vs the "
        "release's own Reference (FY4) column; genotype vs S288C from Peter 2018 by "
        "torchcell.sequence.natural_isolate",
    ),
}


def verify_build(dataset_root: str, *, data_root: str | None = None) -> Any:
    """Run the L0-L4 gate for whichever Teyssonniere 2024 store ``dataset_root`` is.

    The natural-isolate proteome gate (``verify_natural_isolate_proteome``). The
    reference is one measured strain (FY4), not a population statistic, so the stored
    cells without a reference key must number exactly the ledger's
    ``n_measured_without_reference``; the ledger's own counts are checked against the
    module pins before the records are.
    """
    from torchcell.datasets.scerevisiae.muenzner2024 import (
        caudal_genotype_sample,
        caudal_strain_order,
    )
    from torchcell.sequence.natural_isolate import genotype_isolate
    from torchcell.verification.natural_isolate_genotype import IsolateGenotypeAudit
    from torchcell.verification.protein import (
        natural_isolate_of,
        verify_natural_isolate_proteome,
    )
    from torchcell.verification.runners import _sgd_gene_set, load_records

    name = osp.basename(osp.normpath(dataset_root))
    if name not in _STORE_SOURCES:
        raise ValueError(f"{dataset_root} is not a Teyssonniere 2024 store")
    member, member_sha256, method = _STORE_SOURCES[name]
    data_root = data_root or _env_data_root()
    ledger = ProteomeLedger.model_validate_json(
        Path(dataset_root, "preprocess", LEDGER_NAME).read_text()
    )
    if (ledger.member, ledger.member_sha256) != (member, member_sha256):
        raise ValueError(f"the ledger of {name} names another released member")
    if ledger.n_release_strain_columns != RELEASED_STRAIN_COLUMNS:
        raise ValueError(
            f"{name}: {ledger.n_release_strain_columns} released strain columns, "
            f"expected {RELEASED_STRAIN_COLUMNS}"
        )
    refused = tuple(isolate.release_code for isolate in ledger.refused)
    if refused != EXPECTED_REFUSED:
        raise ValueError(f"{name}: refused columns {refused}, pin {EXPECTED_REFUSED}")
    records = load_records(dataset_root)
    isolates = sorted(
        {
            isolate
            for r in records
            if (isolate := genotype_isolate(r["experiment"]["genotype"])) is not None
        }
    )
    audit = IsolateGenotypeAudit(
        NaturalIsolateGenotypes(
            osp.join(dataset_root, "raw"),
            osp.join(dataset_root, "preprocess"),
            isolates,
            data_root,
        ),
        osp.join(data_root, "torchcell-library"),
    )
    caudal_order = caudal_strain_order(data_root)
    built = {strain for r in records if (strain := natural_isolate_of(r)) is not None}
    return verify_natural_isolate_proteome(
        records,
        dataset_name=name,
        provenance=Provenance(
            source_uri=ZIP_URL,
            citation_key=CITATION_KEY,
            sha256=ZIP_SHA256,
            method=method,
            page=f"Zenodo record {ZENODO_RECORD}, {ZIP_NAME} member {member}",
        ),
        expected_count=EXPECTED_RECORDS,
        sgd_genes=_sgd_gene_set(data_root),
        caudal_isolates=set(caudal_order),
        expected_caudal_overlap=EXPECTED_CAUDAL_OVERLAP,
        caudal_genotypes=caudal_genotype_sample(
            data_root, caudal_order, built & set(caudal_order)
        ),
        genotype_audit=audit,
        expected_cells_without_reference=ledger.n_measured_without_reference,
    )


def main() -> None:
    """Build or load both stores under ``$DATA_ROOT/data/torchcell``."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.parse_args()
    data_root = _env_data_root()
    proteome = ProteomeTeyssonniere2024Dataset(
        root=osp.join(data_root, "data/torchcell", STORE)
    )
    detection30 = ProteomeDetection30Teyssonniere2024Dataset(
        root=osp.join(data_root, "data/torchcell", DETECTION30_STORE)
    )
    print(
        f"proteome {len(proteome)} records, detection-30 proteome "
        f"{len(detection30)} records"
    )


if __name__ == "__main__":
    main()
