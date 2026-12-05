# torchcell/datasets/scerevisiae/rossi2021
# [[torchcell.datasets.scerevisiae.rossi2021]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/datasets/scerevisiae/rossi2021
# Test file: tests/torchcell/datasets/scerevisiae/test_rossi2021.py
"""Rossi 2021: per-sample ChExMix binding locations of the yeast epigenome project.

Rossi MJ, Kuntala PK, Lai WKM, et al., Pugh BF. "A high-resolution protein
architecture of the budding yeast genome." Nature 592:309-314 (2021),
doi:10.1038/s41586-021-03314-8. GEO series GSE147927.

WHAT THE RELEASE IS. Supplementary Data 4 of the paper (``data/si7.xlsx``, sheet
``GEO_GPL19756_GSE147927``) lists 1,251 sequenced samples (1,231 ChIP-exo, 20 MNase
ChIP-seq) and points at GEO GSE147927 for the per-sample data. The GEO series carries
one supplementary file per sample in ``GSE147927_RAW.tar``: 1,162 ChExMix peak files
(``*_peaks.bed.gz``, 390,836 one-base-pair locations with a 0-1000 score, on
sacCer3) and 89 bigWig coverage tracks for samples with no peak file. The family
SOFT file states each sample's antibody, medium, assay and treatment.

RECORD = one GEO sample that has a peak file: its target, antibody, assay and the
called locations exactly as the BED file prints them (chromosome name, 0-based start,
exclusive end, score). Replicates are separate records, never merged.

WHY NOT THE SUPPLEMENTARY MATRICES. Supplementary Data 2 holds target-by-feature
"bound" calls (384 targets by 11,112 features) and Supplementary Data 3 a 371-target
colocalization matrix. Both are analyses of replicate-merged peaks against interval
definitions the paper chose (a "Pol II sector", a promoter window), and neither
states which samples or strains a merged column pools: 19 of the 384 targets have
GEO samples made with two different antibodies. They are recomputable from peaks and
are not stored; the per-sample peak files are the physical release with a stated
antibody per record.

GENOTYPE, per sample, from the SOFT ``antibody`` line and the Methods:

- ``TAP-tag: Sigma i5006``: a TAP-tagged strain of the BY4741 collection. The record
  carries a ``ReleasedIdentifierPerturbation`` of kind ``affinity_tag`` named by the
  sample's target token; nothing is resolved against an annotation.
- ``HA-tag: Santa Cruz sc-7392``: an HA-tagged strain of the diploid Y800 collection,
  the same perturbation kind.
- an antibody the Methods name as a specific antibody (the Pol II CTD, histone and
  histone-mark antibodies, Cse4 from C. Wu, Hsf1 from D. Gross): BY4741 with no
  perturbation, because "ChIPs with specific antibodies were performed with BY4741".
- an antibody the Methods do not name (35 samples): the target gene is stored as
  released with ``released_kind`` a typed gap. For ``Weil Lab`` (24 samples of this
  study) the strain is not stated; for ``Abcam ab56``, ``Abcam 18181`` and ``Abcam
  ab61411`` (11 samples of Hsf1, Msn2, Spt15, Ifh1 and Fhl1) the Methods defer to the
  previously published datasets of refs 23 and 36, which are not mirrored, so the
  gap is ``deferred_pending_source_review`` naming those papers.

ENVIRONMENT. YPD at 25 C, as a culture environment. The 22 samples GEO marks ``treatment: 6 min heat shock``
or ``3 min heat shock`` carry the heat-shock
temperature and duration as the treatment, the YPD log-phase growth to OD600 0.8 as
the pre-culture. The paper states 37 C for the 6-minute shock only and defers the
heat-shock protocol to ref 36, so the two 3-minute samples carry a typed temperature
gap deferred to that paper.

NOT STORED, counted in ``preprocess/held_out_samples.json``: the 89 samples whose
only GEO supplementary file is a bigWig coverage track (15 untagged BY4741 negative
controls and 74 others). A coverage track is a tag pile-up, a different quantity
from a called location, and no parser for it is a declared dependency.

DATA SOURCE: ``GSE147927_family.soft.gz`` and ``GSE147927_RAW.tar`` from the GEO FTP
tree, and Supplementary Data 4 (``si7.xlsx``) from the PMC open-access bucket.
"""

from __future__ import annotations

import csv
import gzip
import logging
import os
import os.path as osp
import shutil
import tarfile
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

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
from torchcell.data.experiment_dataset import file_sha256, verify_sha256
from torchcell.datamodels.media import YPD_LIQUID
from torchcell.datamodels.schema import (
    SGD_S288C_NAMESPACE,
    BindingPeak,
    CultureEnvironment,
    Experiment,
    ExperimentReference,
    Genotype,
    PreCulture,
    PreCultureSource,
    ProteinDnaBindingAssay,
    ProteinDnaBindingExperiment,
    ProteinDnaBindingExperimentReference,
    ProteinDnaBindingPhenotype,
    Publication,
    ReferenceGenome,
    ReleasedIdentifierPerturbation,
    ReleasedKind,
    Temperature,
)
from torchcell.datasets.dataset_registry import register_dataset
from torchcell.literature.manifest import (
    ROLE_RAW_DATA,
    ArtifactRecord,
    Manifest,
    RetrievalMethod,
    RetrievalRecord,
)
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

CITATION_KEY = "rossiHighresolutionProteinArchitecture2021"
DOI = "10.1038/s41586-021-03314-8"
TITLE = "A high-resolution protein architecture of the budding yeast genome"
RAW_DIR_REL = f"torchcell-raw/{CITATION_KEY}"
RETRIEVED_AT = "2026-12-05"
DATASET_ROOT = "data/torchcell/protein_dna_binding_rossi2021"

GEO_SERIES = "GSE147927"
GEO_FTP = "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE147nnn/GSE147927"
#: Samples in the series (``^SAMPLE`` blocks) and rows of Supplementary Data 4.
N_GEO_SAMPLES = 1251
#: Samples whose supplementary file is a ChExMix peak file: the stored records.
EXPECTED_RECORDS = 1162
#: Samples whose only supplementary file is a bigWig track: held out, counted.
EXPECTED_HELD_OUT = 89
#: Called locations over the 1,162 peak files.
EXPECTED_PEAKS = 390836

#: The library mirror (MinerU OCR) the paper quotes are cut from.
PAPER_MD = "paper.md"
PAPER_MD_SHA256 = "6458a5c5c7e4e73a2da7790621273b6bef7853d1d7f03755f50dfe11592be159"

SI_SAMPLE_SHEET = "GEO_GPL19756_GSE147927"
SI_SAMPLE_HEADER = (
    "Assay",
    "Accession",
    "SRA Accession",
    "Replicate",
    "Sample ID",
    "Yeast Target Common Name",
)
PEAK_SUFFIX = "_peaks.bed.gz"
PEAK_NAME = "ChExMix"


class RawFile(BaseModel):
    """One file of the raw mirror: its pinned bytes, role and origin."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    relpath: str
    role: str
    sha256: str
    bytes: int
    source_url: str
    method: RetrievalMethod
    retriever: str
    description: str


SOFT = RawFile(
    relpath="data/GSE147927_family.soft.gz",
    role=ROLE_RAW_DATA,
    sha256="91643f518d34273b205d384a1806c151fa41304cce4fd816d10e944d385c44c5",
    bytes=72217,
    source_url=f"{GEO_FTP}/soft/GSE147927_family.soft.gz",
    method=RetrievalMethod.direct_url,
    retriever="torchcell.literature.retrieve.direct_url",
    description="The GSE147927 family SOFT file: per sample, the title, antibody, "
    "growth medium, assay, treatment and the name of its supplementary file",
)
RAW_TAR = RawFile(
    relpath="data/GSE147927_RAW.tar",
    role=ROLE_RAW_DATA,
    sha256="cc53b64a3effd13bdba220d0b5d0cfab1efbfe0bfb56022aa62230be419d2085",
    bytes=443965440,
    source_url=f"{GEO_FTP}/suppl/GSE147927_RAW.tar",
    method=RetrievalMethod.direct_url,
    retriever="torchcell.literature.retrieve.direct_url",
    description="The GSE147927 supplementary archive: one file per sample, 1,162 "
    "ChExMix peak BED files and 89 bigWig tracks. Only the BED members are read",
)
SI_SAMPLES = RawFile(
    relpath="data/si7.xlsx",
    role=ROLE_RAW_DATA,
    sha256="132dc78d1811efaa7a785863f567b4fed570686e564f8aa94b0bc19001220f70",
    bytes=68051,
    source_url=(
        "https://pmc-oa-opendata.s3.amazonaws.com/PMC8035251.1/"
        "NIHMS1668742-supplement-supposed_info_4.xlsx"
    ),
    method=RetrievalMethod.pmc_cloud,
    retriever="torchcell.literature.retrieve.pmc_cloud_object",
    description="Supplementary Data 4: the data-availability table and the list of "
    "the 1,251 GEO samples (assay, accession, replicate, sample ID, target)",
)
#: Every file a build reads, in ``raw_file_names`` order.
RAW_FILES: tuple[RawFile, ...] = (SOFT, RAW_TAR, SI_SAMPLES)
#: The files this loader fetched from GEO itself; ``si7.xlsx`` was mirrored with the
#: paper's supplements and keeps its existing manifest record.
GEO_FILES: tuple[RawFile, ...] = (SOFT, RAW_TAR)
SI_EXPECTED_GEO = [
    "GEO GSE147927 family SOFT (data/GSE147927_family.soft.gz): antibody, medium, "
    "assay, treatment and supplementary-file name per sample",
    "GEO GSE147927_RAW.tar (data/GSE147927_RAW.tar): 1,162 per-sample ChExMix peak "
    "BED files (stored) and 89 bigWig tracks (not read)",
]


# --------------------------------------------------------------------------- #
# Verbatim quotes
# --------------------------------------------------------------------------- #
def _paper(
    value: Any, quote: str, *, page: str, note: str | None = None
) -> SourcedValue:
    """Bind a value to a verbatim quote in the sha256-pinned library mirror."""
    return SourcedValue(
        value=value,
        quote=quote,
        note=note,
        provenance=Provenance(
            source_uri=PAPER_MD,
            citation_key=CITATION_KEY,
            sha256=PAPER_MD_SHA256,
            method="MinerU OCR of the publisher PDF (torchcell-library mirror)",
            page=page,
        ),
    )


def _soft(value: Any, quote: str, *, note: str | None = None) -> SourcedValue:
    """Bind a value to a verbatim line of the sha256-pinned GEO family SOFT file."""
    return SourcedValue(
        value=value,
        quote=quote,
        note=note,
        provenance=Provenance(
            source_uri=SOFT.relpath,
            citation_key=CITATION_KEY,
            sha256=SOFT.sha256,
            method="GEO family SOFT file, gunzipped, read as UTF-8 text",
            page="every ^SAMPLE block",
            retrieved=RETRIEVED_AT,
        ),
    )


_STRAINS_PAGE = "Methods, 'Strains and antibodies'"
_Q_TAP_STRAINS = (
    "The background strain for this collection was BY4741 (a derivative of S288-C; "
    "MATa his3Δ1 leu2Δ0 met15Δ0 ura3Δ0)."
)
_Q_TAP_COLLECTION = (
    "The vast majority of data for this study were collected from tandem affinity "
    "purification (TAP)-tagged S. cerevisiae strains"
)
_Q_SPECIFIC = (
    "Negative control ChIPs and ChIPs with specific antibodies were performed with "
    "BY4741."
)
_Q_HA_STRAINS = (
    "The background strain for the HA-tagged collection was diploid, derived from "
    "BY4741 and designated Y800"
)
_Q_TAP_ANTIBODY = (
    "Rabbit IgG (Sigma, catalogue number I5006, various lot numbers) conjugated to "
    "Dynabeads was used to immunoprecipitate chromatin from TAP-tagged strains."
)
_Q_HA_ANTIBODY = (
    "Santa Cruz Biotechnology sc-7392 antibody was used to immunoprecipitate "
    "chromatin from HA-tagged strains."
)
_Q_CTD = (
    "Millipore antibodies 04-1570-I, 04-1571-I or 04-1572-I were used to "
    "immunoprecipitate Pol II having its carboxy-terminal domain phosphorylated"
)
_Q_H3K9AC = (
    "Millipore antibody 07-352 was used to immunoprecipitate histone H3 with "
    "acetylated lysine 9 (H3K9ac)."
)
_Q_H2BUB = (
    "Cell Signaling antibody 5546S was used to immunoprecipitate histone H2B with "
    "ubiquitinated lysine 123 (H2BK123ub)."
)
_Q_CSE4 = "Cse4 antibody from C. Wu"
_Q_HSF1 = "Heat shock factor 1 (Hsf1) antibody from D. Gross"
_Q_MNASE = (
    "ChIP–seq experiments using micrococcal nuclease (MNase) to identify nucleosomes "
    "were performed for the following histones and histone modifications: H3 "
    "(detected using Abcam antibody ab1971), H3K27ac (ab4729), H3K36me3 (ab9050), "
    "H3K4me3 (ab8580), H3K79me3 (ab2621), H3K12ac (ab46983) and H2B (Active Motif "
    "39237)."
)
_Q_GROWTH_MEDIUM = "of yeast peptone dextrose (YPD) media to an optical density at"
_Q_GROWTH_TEMPERATURE = "of 0.8 at $2 5 ^ { \\circ } \\mathrm { C }$ ."
_Q_HEAT_SHOCK = (
    "was added to raise the temperature of the culture to $3 7 ^ { \\circ } \\mathrm "
    "{ C }$ and incubated at $3 7 ^ { \\circ } \\mathrm { C }$ for 6 min."
)
_Q_GENOME = (
    "Sequence reads were aligned to the yeast (sacCer3) genome using bwa-mem "
    "(version 0.7.17)."
)
_Q_PER_REPLICATE = (
    "All experiments for a given protein target were analysed by ChExMix "
    "individually. The resulting peak calls for each individual replicate experiment "
    "can be found at yeastepigenome.org or the National Center for Biotechnology "
    "Information (NCBI) Gene Expression Omnibus (GEO; "
    "https://www.ncbi.nlm.nih.gov/geo/)."
)
_Q_NEGATIVE_CONTROL = (
    "compared with the scaled ‘masterNoTag_20180928’ negative control count."
)
_Q_SOFT_PEAKS = (
    "!Sample_data_processing = peaks were called using ChExMix version: 0.3 with the "
    "following setting: q-value (0.01) and the rest of the options as recommended "
    "defaults."
)
_Q_SOFT_BUILD = "!Sample_data_processing = Genome_build: sacCer3"
_Q_SOFT_MEDIUM = "!Sample_characteristics_ch1 = growthmedia: YPD"
_Q_SOFT_GROWTH = (
    "!Sample_growth_protocol_ch1 = Yeast cells were grown to an O.D600 of 0.8 - 1.0 "
    "at 25°C."
)

TAP_STRAIN = _paper("BY4741", _Q_TAP_STRAINS, page=_STRAINS_PAGE)
TAP_COLLECTION = _paper(
    "tandem affinity purification (TAP)-tagged S. cerevisiae strains",
    _Q_TAP_COLLECTION,
    page=_STRAINS_PAGE,
)
SPECIFIC_ANTIBODY_STRAIN = _paper("BY4741", _Q_SPECIFIC, page=_STRAINS_PAGE)
HA_STRAIN = _paper("Y800", _Q_HA_STRAINS, page=_STRAINS_PAGE)
HA_PLOIDY = _paper("diploid", _Q_HA_STRAINS, page=_STRAINS_PAGE)
HA_COLLECTION = _paper("HA-tagged collection", _Q_HA_STRAINS, page=_STRAINS_PAGE)
TAP_ANTIBODY = _paper("TAP-tag: Sigma i5006", _Q_TAP_ANTIBODY, page=_STRAINS_PAGE)
HA_ANTIBODY = _paper("HA-tag: Santa Cruz sc-7392", _Q_HA_ANTIBODY, page=_STRAINS_PAGE)
MEDIUM = _paper("YPD", _Q_GROWTH_MEDIUM, page="Methods, 'Cell growth and ChIP-exo'")
TEMPERATURE_C = _paper(
    25.0, _Q_GROWTH_TEMPERATURE, page="Methods, 'Cell growth and ChIP-exo'"
)
OD600_AT_HARVEST = _paper(
    0.8, _Q_GROWTH_TEMPERATURE, page="Methods, 'Cell growth and ChIP-exo'"
)
HEAT_SHOCK_TEMPERATURE_C = _paper(
    37.0, _Q_HEAT_SHOCK, page="Methods, 'Cell growth and ChIP-exo'"
)
HEAT_SHOCK_6_MIN_HOURS = _paper(
    0.1, _Q_HEAT_SHOCK, page="Methods, 'Cell growth and ChIP-exo'", note="6 min = 0.1 h"
)
GENOME_BUILD = _soft("sacCer3", _Q_SOFT_BUILD, note=f"the paper agrees: {_Q_GENOME!r}")
PEAK_CALLER = _soft("ChExMix version: 0.3", _Q_SOFT_PEAKS)
SOFT_MEDIUM = _soft("YPD", _Q_SOFT_MEDIUM)
SOFT_GROWTH = _soft(25.0, _Q_SOFT_GROWTH)
PER_REPLICATE_RELEASE = _paper(
    GEO_SERIES, _Q_PER_REPLICATE, page="Methods, 'ChExMix locations'"
)
NEGATIVE_CONTROL = _paper(
    "masterNoTag_20180928", _Q_NEGATIVE_CONTROL, page="Methods, 'ChExMix locations'"
)

#: GEO antibody strings the Methods name as a specific antibody used with BY4741,
#: each with the sentence that names it. ``Abcam ab1791`` (H3) is printed
#: ``ab1971`` in the paper; the sentence covers the H3 MNase ChIP-seq samples.
SPECIFIC_ANTIBODIES: dict[str, SourcedValue] = {
    antibody: _paper(antibody, quote, page=_STRAINS_PAGE)
    for antibody, quote in (
        ("Millipore 04-1570-I", _Q_CTD),
        ("Millipore 04-1571-I", _Q_CTD),
        ("Millipore 04-1572-I", _Q_CTD),
        ("Milliporte 07-352", _Q_H3K9AC),
        ("Cell signaling 5546S", _Q_H2BUB),
        ("Wu Lab", _Q_CSE4),
        ("Gross Lab", _Q_HSF1),
        ("Abcam ab1791", _Q_MNASE),
        ("Abcam ab4729", _Q_MNASE),
        ("Abcam ab9050", _Q_MNASE),
        ("Abcam ab8580", _Q_MNASE),
        ("Abcam ab2621", _Q_MNASE),
        ("Abcam ab46983", _Q_MNASE),
        ("Active Motif 39237", _Q_MNASE),
    )
}
#: GEO antibody strings the Methods do not name: the strain is not stated. Weil Lab
#: samples are this study's own; the three Abcam reagents are the previously
#: published datasets the Methods defer to refs 23 and 36.
WEIL_ANTIBODIES = frozenset({"Weil Lab"})
PUBLISHED_ANTIBODIES = frozenset({"Abcam ab56", "Abcam 18181", "Abcam ab61411"})
UNNAMED_ANTIBODIES = WEIL_ANTIBODIES | PUBLISHED_ANTIBODIES
#: The untagged parent's label: the GEO target token and the one antibody-less sample.
NO_TAG_TARGET = "NoTag"
NO_ANTIBODY = "-"

SOURCED_VALUES: tuple[SourcedValue, ...] = (
    TAP_STRAIN,
    TAP_COLLECTION,
    SPECIFIC_ANTIBODY_STRAIN,
    HA_STRAIN,
    HA_PLOIDY,
    HA_COLLECTION,
    TAP_ANTIBODY,
    HA_ANTIBODY,
    MEDIUM,
    TEMPERATURE_C,
    OD600_AT_HARVEST,
    HEAT_SHOCK_TEMPERATURE_C,
    HEAT_SHOCK_6_MIN_HOURS,
    GENOME_BUILD,
    PEAK_CALLER,
    SOFT_MEDIUM,
    SOFT_GROWTH,
    PER_REPLICATE_RELEASE,
    NEGATIVE_CONTROL,
    *SPECIFIC_ANTIBODIES.values(),
)

_PAPER_METHODS = Provenance(
    source_uri=PAPER_MD,
    citation_key=CITATION_KEY,
    sha256=PAPER_MD_SHA256,
    page="Methods, 'Strains and antibodies'; 'Cell growth and ChIP-exo'; 'Sequencing "
    "and mapping'",
)
#: The Methods' deferral for the six targets whose ChIP-exo data came from refs 23
#: (Reja 2015) and 36 (Vinayachandran 2018), and for the heat-shock protocol.
_Q_PUBLISHED_DATASETS = (
    "Additional previously published ChIP–exo datasets23,36 for Hsf1, Msn2, Spt15, "
    "Spt16, Ifh1 and Fhl1 were included in data processing and analysis for our study."
)
_Q_HEAT_SHOCK_DEFERRAL = (
    "promoters that became bound by SAGA upon acute heat shock (as described36), we "
    "carried out equivalent heat-shock experiments"
)
#: The targets ``_Q_PUBLISHED_DATASETS`` names.
PUBLISHED_TARGETS = frozenset({"Hsf1", "Msn2", "Spt15", "Spt16", "Ifh1", "Fhl1"})
#: Refs 23 and 36 of the paper, which are not in the library mirror.
REF23_DOI = "10.1101/gad.268896.115"
REF36_DOI = "10.1101/gr.226761.117"
_CITED_REFS = Provenance(
    source_uri=f"https://doi.org/{REF23_DOI} ; https://doi.org/{REF36_DOI}",
    method="mirror refs 23 (Reja et al. 2015, Genes Dev. 29:1942) and 36 "
    "(Vinayachandran et al. 2018, Genome Res. 28:357) and read their strain and "
    "antibody Methods",
    page="Methods, strains and antibodies of the cited ChIP-exo datasets",
)
_REF36 = Provenance(
    source_uri=f"https://doi.org/{REF36_DOI}",
    method="mirror ref 36 (Vinayachandran et al. 2018, Genome Res. 28:357) and read "
    "its heat-shock Methods",
    page="Methods, heat shock",
)
#: Weil Lab: samples of this study (sample IDs 19993-20024) whose antibody the
#: Methods do not name, so the strain is not stated anywhere this paper points to.
STRAIN_NOT_STATED_GAP = ProvenanceGap(
    field="released_kind",
    reason=ProvenanceGapReason.not_reported_by_primary,
    looked_in=_PAPER_METHODS,
    note="the sample's GEO antibody (Weil Lab) is not among the antibodies the "
    "Methods name; whether the target carries an epitope tag in this sample's strain "
    "is not stated",
)
#: Abcam ab56, Abcam 18181, Abcam ab61411: the previously published datasets the
#: Methods defer to refs 23 and 36 for.
STRAIN_DEFERRED_GAP = ProvenanceGap(
    field="released_kind",
    reason=ProvenanceGapReason.deferred_pending_source_review,
    looked_in=_PAPER_METHODS,
    resolve_with=_CITED_REFS,
    note="the sample's GEO antibody (Abcam ab56, Abcam 18181 or Abcam ab61411) is "
    "not among the antibodies the Methods name; the Methods defer these targets to "
    f"the cited papers: {_Q_PUBLISHED_DATASETS!r}. Neither cited paper is mirrored",
)
HEAT_SHOCK_3_MIN_TEMPERATURE_GAP = ProvenanceGap(
    field="temperature",
    reason=ProvenanceGapReason.deferred_pending_source_review,
    looked_in=_PAPER_METHODS,
    resolve_with=_REF36,
    note="GEO marks the sample 'treatment: 3 min heat shock'; the Methods describe "
    "only the 6-minute shock at 37 C and defer the heat-shock protocol to ref 36 "
    f"({_Q_HEAT_SHOCK_DEFERRAL!r}), which is not mirrored",
)
PROVENANCE_GAPS: tuple[ProvenanceGap, ...] = (
    STRAIN_NOT_STATED_GAP,
    STRAIN_DEFERRED_GAP,
    HEAT_SHOCK_3_MIN_TEMPERATURE_GAP,
)

#: GEO ``treatment`` strings and the treatment duration each states, in hours.
TREATMENT_HOURS: dict[str, float] = {"6 min heat shock": 0.1, "3 min heat shock": 0.05}
ASSAYS: dict[str, ProteinDnaBindingAssay] = {
    "ChIP-exo": ProteinDnaBindingAssay.chip_exo,
    "MNase-ChIP-seq": ProteinDnaBindingAssay.mnase_chip_seq,
}

HELD_OUT_BIGWIG = "no_peak_file_released_bigwig_track_only"
HELD_OUT_BIGWIG_DESCRIPTION = (
    "the sample's only GEO supplementary file is a bigWig coverage track, not a "
    "ChExMix peak file. A coverage track is a per-base tag pile-up, a different "
    "quantity from a called location, and no bigWig reader is a declared dependency. "
    "The sample is counted here and not stored; an owner decision is needed to add "
    "a coverage-track leaf"
)


# --------------------------------------------------------------------------- #
# Raw mirror
# --------------------------------------------------------------------------- #
def _data_root() -> str:
    """``DATA_ROOT`` from the environment (the mirror and the build tree live under it)."""
    return os.environ["DATA_ROOT"]


def raw_mirror_dir(data_root: str | None = None) -> Path:
    """``$DATA_ROOT/torchcell-raw/rossiHighresolutionProteinArchitecture2021``."""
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


def _artifact_record(raw: RawFile, dest: Path, retrieved_at: str) -> ArtifactRecord:
    """The manifest record of one file fetched from the GEO FTP tree."""
    return ArtifactRecord(
        path=raw.relpath,
        role=raw.role,
        bytes=dest.stat().st_size,
        sha256=raw.sha256,
        source=raw.source_url,
        original_filename=raw.source_url.rsplit("/", 1)[-1],
        retrieval=RetrievalRecord(
            method=raw.method,
            source_url=raw.source_url,
            retriever=raw.retriever,
            params={"url": raw.source_url},
            sha256=raw.sha256,
            retrieved_at=retrieved_at,
        ),
    )


def deposit_geo_files(
    sources: dict[str, str | Path],
    *,
    retrieved_at: str = RETRIEVED_AT,
    data_root: str | None = None,
) -> Path:
    """Add the two GEO files to the raw mirror and to its existing ``manifest.json``.

    ``sources`` maps each ``GEO_FILES`` relpath to a local copy. The mirror already
    holds the paper's supplements with their own records, which are kept as they are;
    this only adds. Idempotent by sha256: a mirror file whose digest matches is left
    alone and a differing one raises. Every source is verified before anything is
    written.
    """
    for raw in GEO_FILES:
        if raw.relpath not in sources:
            raise RuntimeError(f"no source given for {raw.relpath}")
        verify_sha256(sources[raw.relpath], raw.sha256)
    root = raw_mirror_dir(data_root)
    manifest = load_manifest(data_root)
    records = {record.path: record for record in manifest.files}
    for raw in GEO_FILES:
        dest = root / raw.relpath
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists():
            if file_sha256(dest) != raw.sha256:
                raise RuntimeError(f"{dest} exists with a different sha256; refusing")
        else:
            shutil.copy2(sources[raw.relpath], dest)
        if raw.relpath not in records:
            records[raw.relpath] = _artifact_record(raw, dest, retrieved_at)
    geo_page = f"https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc={GEO_SERIES}"
    added_sources = [geo_page, *(raw.source_url for raw in GEO_FILES)]
    updated = manifest.model_copy(
        update={
            "files": list(records.values()),
            "si_data_sources": [
                *manifest.si_data_sources,
                *(s for s in added_sources if s not in manifest.si_data_sources),
            ],
            "si_expected": [
                *manifest.si_expected,
                *(s for s in SI_EXPECTED_GEO if s not in manifest.si_expected),
            ],
            "created_at": datetime.now(UTC).isoformat(),
        }
    )
    (root / "manifest.json").write_text(updated.model_dump_json(indent=2))
    return root


# --------------------------------------------------------------------------- #
# Readers
# --------------------------------------------------------------------------- #
class GeoSample(BaseModel):
    """One GSE147927 sample as its SOFT block states it."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    gsm: str
    title: str
    sample_id: str
    target: str
    replicate: str
    assay: str
    antibody: str
    treatment: str | None
    supplementary_file: str

    @property
    def has_peak_file(self) -> bool:
        """Whether the sample's supplementary file is a ChExMix peak file."""
        return self.supplementary_file.endswith(PEAK_SUFFIX)


class SiSample(BaseModel):
    """One row of the Supplementary Data 4 sample list."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    assay: str
    accession: str
    sra_accession: str
    replicate: str
    sample_id: str
    target: str


def _one(gsm: str, block: dict[str, list[str]], key: str) -> str:
    """The single value of one SOFT key of a sample block."""
    values = block.get(key, [])
    if len(values) != 1:
        raise ValueError(f"{gsm}: expected one {key} line, found {len(values)}")
    return values[0]


def _sample_of(gsm: str, block: dict[str, list[str]]) -> GeoSample:
    """Read one sample block, refusing anything off the series design."""
    title = _one(gsm, block, "!Sample_title")
    tokens = title.split("_")
    if len(tokens) != 4:
        raise ValueError(f"{gsm}: title {title!r} is not <id>_<target>_<rep>_<assay>")
    characteristics: dict[str, str] = {}
    for line in block.get("!Sample_characteristics_ch1", []):
        key, _, value = line.partition(": ")
        if key in characteristics:
            raise ValueError(f"{gsm}: characteristic {key!r} is stated twice")
        characteristics[key] = value
    if set(characteristics) - {"antibody", "growthmedia", "assaytype", "treatment"}:
        raise ValueError(f"{gsm}: unknown characteristics {sorted(characteristics)}")
    if characteristics.get("growthmedia") != SOFT_MEDIUM.value:
        raise ValueError(f"{gsm}: growthmedia is not {SOFT_MEDIUM.value}")
    if characteristics.get("assaytype") != tokens[3]:
        raise ValueError(f"{gsm}: assaytype disagrees with the title {title!r}")
    processing = [
        f"!Sample_data_processing = {line}"
        for line in block.get("!Sample_data_processing", [])
    ]
    for required in (_Q_SOFT_PEAKS, _Q_SOFT_BUILD):
        if required not in processing:
            raise ValueError(f"{gsm}: missing data-processing line {required!r}")
    growth = _one(gsm, block, "!Sample_growth_protocol_ch1")
    if f"!Sample_growth_protocol_ch1 = {growth}" != _Q_SOFT_GROWTH:
        raise ValueError(f"{gsm}: growth protocol is not the series protocol")
    if "antibody" not in characteristics:
        raise ValueError(f"{gsm}: no antibody characteristic")
    return GeoSample(
        gsm=gsm,
        title=title,
        sample_id=tokens[0],
        target=tokens[1],
        replicate=tokens[2],
        assay=tokens[3],
        antibody=characteristics["antibody"],
        treatment=characteristics.get("treatment"),
        supplementary_file=_one(gsm, block, "!Sample_supplementary_file_1").rsplit(
            "/", 1
        )[-1],
    )


def read_soft(path: str | Path) -> list[GeoSample]:
    """Every sample of the family SOFT file, in file order."""
    samples: list[GeoSample] = []
    gsm: str | None = None
    block: dict[str, list[str]] = {}
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        for raw_line in handle:
            line = raw_line.rstrip("\n")
            if line.startswith("^"):
                if gsm is not None:
                    samples.append(_sample_of(gsm, block))
                gsm, block = None, {}
                if line.startswith("^SAMPLE = "):
                    gsm = line.removeprefix("^SAMPLE = ")
            elif gsm is not None and line.startswith("!Sample_"):
                key, _, value = line.partition(" = ")
                block.setdefault(key, []).append(value)
    if gsm is not None:
        samples.append(_sample_of(gsm, block))
    if len(samples) != N_GEO_SAMPLES:
        raise ValueError(
            f"the SOFT file holds {len(samples)} samples, expected {N_GEO_SAMPLES}"
        )
    return samples


def read_si_samples(path: str | Path) -> list[SiSample]:
    """The Supplementary Data 4 sample list, one row per GEO sample."""
    import openpyxl

    workbook = openpyxl.load_workbook(path, read_only=True, data_only=True)
    rows = list(workbook[SI_SAMPLE_SHEET].iter_rows(values_only=True))
    workbook.close()
    header = tuple(rows[0][: len(SI_SAMPLE_HEADER)])
    if header != SI_SAMPLE_HEADER:
        raise ValueError(f"sheet {SI_SAMPLE_SHEET} has header {header}")
    samples = [
        SiSample(
            assay=str(row[0]),
            accession=str(row[1]),
            sra_accession=str(row[2]),
            replicate=str(row[3]),
            sample_id=str(row[4]),
            target=str(row[5]),
        )
        for row in rows[1:]
        if row[1] is not None
    ]
    if len(samples) != N_GEO_SAMPLES:
        raise ValueError(
            f"Supplementary Data 4 lists {len(samples)} samples, expected "
            f"{N_GEO_SAMPLES}"
        )
    return samples


def check_si_agrees(samples: list[GeoSample], si: list[SiSample]) -> None:
    """The paper's sample list and the GEO series name the same samples."""
    by_gsm = {sample.gsm: sample for sample in samples}
    if len(by_gsm) != len(samples):
        raise ValueError("the SOFT file repeats a sample accession")
    listed = [row.accession for row in si]
    if sorted(listed) != sorted(by_gsm):
        raise ValueError("Supplementary Data 4 and GSE147927 list different samples")
    for row in si:
        sample = by_gsm[row.accession]
        if (row.sample_id, row.target, row.assay) != (
            sample.sample_id,
            sample.target,
            sample.assay,
        ):
            raise ValueError(
                f"{row.accession}: Supplementary Data 4 says ({row.sample_id}, "
                f"{row.target}, {row.assay}), GEO says {sample.title!r}"
            )


def read_peaks(data: bytes, name: str) -> list[BindingPeak]:
    """The locations of one gzipped ChExMix BED file, in file order, as printed."""
    text = gzip.decompress(data).decode("ascii")
    peaks: list[BindingPeak] = []
    for number, line in enumerate(text.splitlines(), start=1):
        fields = line.split("\t")
        if len(fields) != 5 or fields[3] != PEAK_NAME:
            raise ValueError(f"{name} line {number} is not a ChExMix BED row: {line!r}")
        peaks.append(
            BindingPeak(
                chromosome=fields[0],
                start=int(fields[1]),
                end=int(fields[2]),
                score=int(fields[4]),
            )
        )
    return peaks


# --------------------------------------------------------------------------- #
# Record parts
# --------------------------------------------------------------------------- #
class StrainCall(BaseModel):
    """What the sources state about one sample's strain."""

    model_config = ConfigDict(extra="forbid")

    strain: str
    ploidy: Literal["haploid", "diploid"]
    perturbations: list[ReleasedIdentifierPerturbation]
    basis: str


def _tagged(
    target: str, collection: str, gaps: list[ProvenanceGap] | None = None
) -> ReleasedIdentifierPerturbation:
    """The target gene as released, tagged or with the tag state a typed gap."""
    return ReleasedIdentifierPerturbation(
        systematic_gene_name=target,
        perturbed_gene_name=target,
        gene_namespace=SGD_S288C_NAMESPACE,
        identifier_kind="GEO sample title target token",
        released_kind=None if gaps else ReleasedKind.affinity_tag,
        collection=None if gaps else collection,
        provenance_gaps=gaps or [],
    )


def strain_of(sample: GeoSample) -> StrainCall:
    """The strain a sample's antibody line and the Methods state (module docstring)."""
    no_tag = sample.target == NO_TAG_TARGET
    if sample.antibody == NO_ANTIBODY and not no_tag:
        raise ValueError(f"{sample.gsm}: no antibody on a target sample")
    if no_tag:
        return StrainCall(
            strain=SPECIFIC_ANTIBODY_STRAIN.value,
            ploidy="haploid",
            perturbations=[],
            basis="untagged parent negative control",
        )
    if sample.antibody == TAP_ANTIBODY.value:
        return StrainCall(
            strain=TAP_STRAIN.value,
            ploidy="haploid",
            perturbations=[_tagged(sample.target, TAP_COLLECTION.value)],
            basis="TAP-tagged collection",
        )
    if sample.antibody == HA_ANTIBODY.value:
        return StrainCall(
            strain=HA_STRAIN.value,
            ploidy="diploid",
            perturbations=[_tagged(sample.target, HA_COLLECTION.value)],
            basis="HA-tagged collection",
        )
    if sample.antibody in SPECIFIC_ANTIBODIES:
        return StrainCall(
            strain=SPECIFIC_ANTIBODY_STRAIN.value,
            ploidy="haploid",
            perturbations=[],
            basis="specific antibody in BY4741",
        )
    if sample.antibody in WEIL_ANTIBODIES:
        return StrainCall(
            strain="S288C",
            ploidy="haploid",
            perturbations=[_tagged(sample.target, "", [STRAIN_NOT_STATED_GAP])],
            basis="strain not stated",
        )
    if sample.antibody in PUBLISHED_ANTIBODIES:
        if sample.target not in PUBLISHED_TARGETS:
            raise ValueError(
                f"{sample.gsm}: {sample.antibody!r} on {sample.target!r}, a target the "
                "Methods do not name as previously published"
            )
        return StrainCall(
            strain="S288C",
            ploidy="haploid",
            perturbations=[_tagged(sample.target, "", [STRAIN_DEFERRED_GAP])],
            basis="strain deferred to refs 23 and 36",
        )
    raise ValueError(f"{sample.gsm}: unknown antibody {sample.antibody!r}")


def environment_of(sample: GeoSample) -> CultureEnvironment:
    """YPD at 25 C, or the heat-shock treatment after the YPD log-phase growth."""
    if sample.treatment is None:
        return CultureEnvironment(
            media=YPD_LIQUID, temperature=Temperature(value=TEMPERATURE_C.value)
        )
    if sample.treatment not in TREATMENT_HOURS:
        raise ValueError(f"{sample.gsm}: unknown treatment {sample.treatment!r}")
    six_minutes = TREATMENT_HOURS[sample.treatment] == HEAT_SHOCK_6_MIN_HOURS.value
    return CultureEnvironment(
        media=YPD_LIQUID,
        temperature=(
            Temperature(value=HEAT_SHOCK_TEMPERATURE_C.value) if six_minutes else None
        ),
        duration_hours=TREATMENT_HOURS[sample.treatment],
        pre_culture=PreCulture(
            source=PreCultureSource.log_phase_culture,
            medium=YPD_LIQUID,
            od600_at_transfer=OD600_AT_HARVEST.value,
            source_label=sample.treatment,
            provenance=[TEMPERATURE_C, OD600_AT_HARVEST, HEAT_SHOCK_TEMPERATURE_C],
        ),
        provenance_gaps=[] if six_minutes else [HEAT_SHOCK_3_MIN_TEMPERATURE_GAP],
    )


def phenotype_of(
    sample: GeoSample, peaks: list[BindingPeak]
) -> ProteinDnaBindingPhenotype:
    """One sample's called locations with the labels its SOFT block states."""
    return ProteinDnaBindingPhenotype(
        target=sample.target,
        assay=ASSAYS[sample.assay],
        antibody=sample.antibody,
        peak_caller=PEAK_CALLER.value,
        genome_build=GENOME_BUILD.value,
        peaks=peaks,
        sample_id=sample.sample_id,
        sample_accession=sample.gsm,
        replicate_id=sample.replicate,
    )


def reference_phenotype(sample: GeoSample) -> ProteinDnaBindingPhenotype:
    """The negative control the caller scales against: no enriched location."""
    return ProteinDnaBindingPhenotype(
        target=sample.target,
        assay=ASSAYS[sample.assay],
        antibody=sample.antibody,
        peak_caller=PEAK_CALLER.value,
        genome_build=GENOME_BUILD.value,
        peaks=[],
    )


class HeldOutRule(BaseModel):
    """One rule that kept released samples out of the store, and the samples."""

    rule: str
    description: str
    n_samples: int
    items: list[str]


class HeldOutLog(BaseModel):
    """The accounting of released samples against stored records."""

    dataset: str
    released_samples: int
    stored_records: int
    held_out_samples: int
    stored_peaks: int
    rules: list[HeldOutRule]


@register_dataset
class ProteinDnaBindingRossi2021Dataset(ExperimentDataset):
    """Rossi 2021 per-sample ChExMix binding locations, as GEO GSE147927 releases them."""

    organism = Organism.scerevisiae

    def __init__(
        self,
        root: str = DATASET_ROOT,
        io_workers: int = 0,
        transform: Callable[..., Any] | None = None,
        pre_transform: Callable[..., Any] | None = None,
        **kwargs: Any,
    ) -> None:
        """Initialize the dataset; targets are stored as released, so no genome is read."""
        super().__init__(root, io_workers, transform, pre_transform, **kwargs)

    @property
    def experiment_class(self) -> type[Experiment]:
        """Experiment schema class produced by this dataset."""
        return ProteinDnaBindingExperiment

    @property
    def reference_class(self) -> type[ExperimentReference]:
        """Experiment-reference schema class produced by this dataset."""
        return ProteinDnaBindingExperimentReference

    @property
    def raw_file_names(self) -> list[str]:
        """The family SOFT file, the supplementary archive and the SI sample list."""
        return [osp.basename(raw.relpath) for raw in RAW_FILES]

    def download(self) -> None:
        """Link the three mirror files into ``raw/`` after verifying their sha256 pins."""
        data_root = _data_root()
        manifest = load_manifest(data_root)
        os.makedirs(self.raw_dir, exist_ok=True)
        for raw in RAW_FILES:
            check_manifest_pin(
                raw.relpath, manifest_sha256(manifest, raw.relpath), raw.sha256
            )
            src = raw_mirror_dir(data_root) / raw.relpath
            if not src.exists():
                raise RuntimeError(f"required raw artifact missing from mirror: {src}")
            link_verified(
                src, osp.join(self.raw_dir, osp.basename(raw.relpath)), raw.sha256
            )

    @post_process
    def process(self) -> None:
        """Build one record per sample with a peak file; write the LMDB and ledgers."""
        verify_raw_files(
            self.raw_dir, {osp.basename(raw.relpath): raw.sha256 for raw in RAW_FILES}
        )
        samples = read_soft(osp.join(self.raw_dir, osp.basename(SOFT.relpath)))
        si = read_si_samples(osp.join(self.raw_dir, osp.basename(SI_SAMPLES.relpath)))
        check_si_agrees(samples, si)
        publication = Publication(doi=DOI, doi_url=f"https://doi.org/{DOI}")

        os.makedirs(self.preprocess_dir, exist_ok=True)
        os.makedirs(self.processed_dir, exist_ok=True)
        env, interned_env = self._open_write_lmdb(osp.join(self.processed_dir, "lmdb"))
        stored: list[tuple[GeoSample, StrainCall, int]] = []
        held_out: list[GeoSample] = []
        with (
            tarfile.open(osp.join(self.raw_dir, osp.basename(RAW_TAR.relpath))) as tar,
            env.begin(write=True) as txn,
            interned_env.begin(write=True) as itxn,
        ):
            members = set(tar.getnames())
            if members != {sample.supplementary_file for sample in samples}:
                raise RuntimeError(
                    "the archive's members are not the samples' supplementary files"
                )
            for sample in tqdm(samples, desc="rossi2021"):
                if not sample.has_peak_file:
                    held_out.append(sample)
                    continue
                member = tar.extractfile(sample.supplementary_file)
                if member is None:
                    raise RuntimeError(f"{sample.supplementary_file} is not a file")
                peaks = read_peaks(member.read(), sample.supplementary_file)
                call = strain_of(sample)
                environment = environment_of(sample)
                experiment = ProteinDnaBindingExperiment(
                    dataset_name=self.name,
                    genotype=Genotype(perturbations=list(call.perturbations)),
                    environment=environment,
                    phenotype=phenotype_of(sample, peaks),
                )
                reference = ProteinDnaBindingExperimentReference(
                    dataset_name=self.name,
                    genome_reference=ReferenceGenome(
                        species="Saccharomyces cerevisiae",
                        strain=call.strain,
                        ploidy=call.ploidy,
                        assembly_set=SGD_S288C_R64,
                        assembly_accession=SGD_S288C_R64_GENBANK_ACCESSION,
                    ),
                    environment_reference=environment.model_copy(),
                    phenotype_reference=reference_phenotype(sample),
                )
                txn.put(
                    f"{len(stored)}".encode(),
                    self._intern_record(experiment, reference, publication, itxn),
                )
                stored.append((sample, call, len(peaks)))
        env.close()
        interned_env.close()
        self._write_ledgers(samples, stored, held_out)

    def _write_ledgers(
        self,
        samples: list[GeoSample],
        stored: list[tuple[GeoSample, StrainCall, int]],
        held_out: list[GeoSample],
    ) -> None:
        """The held-out accounting and the per-sample table, beside the LMDB."""
        held_out_log = HeldOutLog(
            dataset=self.name,
            released_samples=len(samples),
            stored_records=len(stored),
            held_out_samples=len(held_out),
            stored_peaks=sum(n for _, _, n in stored),
            rules=[
                HeldOutRule(
                    rule=HELD_OUT_BIGWIG,
                    description=HELD_OUT_BIGWIG_DESCRIPTION,
                    n_samples=len(held_out),
                    items=[sample.title for sample in held_out],
                )
            ],
        )
        if len(stored) + len(held_out) != len(samples):
            raise RuntimeError("the accounting does not cover every released sample")
        with open(
            osp.join(self.preprocess_dir, "held_out_samples.json"), "w"
        ) as handle:
            handle.write(held_out_log.model_dump_json(indent=2))
        calls = {sample.gsm: (call, n) for sample, call, n in stored}
        with open(
            osp.join(self.preprocess_dir, "sample_table.csv"), "w", newline=""
        ) as handle:
            writer = csv.writer(handle)
            writer.writerow(
                [
                    "gsm",
                    "title",
                    "antibody",
                    "treatment",
                    "supplementary_file",
                    "stored",
                    "strain_basis",
                    "n_peaks",
                ]
            )
            for sample in samples:
                call, n_peaks = calls.get(sample.gsm, (None, None))
                writer.writerow(
                    [
                        sample.gsm,
                        sample.title,
                        sample.antibody,
                        sample.treatment or "",
                        sample.supplementary_file,
                        call is not None,
                        call.basis if call is not None else "",
                        n_peaks if n_peaks is not None else "",
                    ]
                )
        log.info(
            "Rossi2021: wrote %d records (%d peaks); %d of %d samples held out",
            len(stored),
            held_out_log.stored_peaks,
            len(held_out),
            len(samples),
        )

    def preprocess_raw(self, df: Any, preprocess: dict[str, Any] | None = None) -> Any:
        """Preprocessing is handled inside process() for this dataset."""
        return df

    def create_experiment(self) -> None:
        """Experiment construction is handled inline in process() for this dataset."""
        raise NotImplementedError


def run_verification(data_root: str | None = None) -> Any:
    """Run the protein-DNA binding verifier (L0-L4) on the built dev LMDB."""
    from torchcell.verification.runners import (
        _write_report,
        verify_protein_dna_binding_dataset,
    )

    base = data_root or _data_root()
    root = osp.join(base, DATASET_ROOT)
    report = verify_protein_dna_binding_dataset(
        "protein_dna_binding_rossi2021", base, abs_root=root
    )
    _write_report(report, osp.join(root, "preprocess"))
    return report


def main() -> None:
    """Build the dataset from the raw mirror and report its size."""
    from dotenv import load_dotenv

    load_dotenv()
    dataset = ProteinDnaBindingRossi2021Dataset(
        root=osp.join(_data_root(), DATASET_ROOT)
    )
    log.info("Rossi2021: %d records", len(dataset))


if __name__ == "__main__":
    main()
