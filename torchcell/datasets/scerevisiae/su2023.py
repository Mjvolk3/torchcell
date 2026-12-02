# torchcell/datasets/scerevisiae/su2023
# [[torchcell.datasets.scerevisiae.su2023]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/datasets/scerevisiae/su2023
# Test file: tests/torchcell/datasets/scerevisiae/test_su2023.py
"""Su 2023: full-length RNA-seq of single S288C spheroplasts under four treatments.

Su et al. 2023, BMC Genomics 24:88 (doi 10.1186/s12864-023-09184-w), GEO GSE201387.

WHAT IS STORED. One ``RNASeqExpressionExperiment`` per released library, 176 in all,
in two datasets split by the release's own ``sample type`` column:

* ``ScRnaseqSu2023Dataset``: the 117 ``single-cell`` libraries (AAS 20, GS 47,
  isotonic 38, hypotonic 12), ``measurement_type = scrnaseq_full_length_tpm``.
* ``BulkDilutionRnaseqSu2023Dataset``: the 59 ``bulk`` libraries, prepared with the
  single-cell protocol from diluted bulk RNA of AAS spheroplasts,
  ``measurement_type = rnaseq_tpm``.

Each record carries the library's whole TPM column of ``GSE201387_yeast.tpm.tsv.gz``
(6,512 features, zeros included) as ``expression_tpm`` and the same 6,512 features'
HTSeq read counts from the library's member of ``GSE201387_RAW.tar`` as
``expression_count``. ``replicate_id`` is the released library name (the TPM column
label, e.g. ``A23``). Feature ids are stored as released: 6,420 SGD R64-2-1 feature
ids and 92 ``ERCC-*`` spike-in ids. Nothing is filtered: the libraries the paper's
quality control removes from its own analysis are released and are stored.

WHY THE EXISTING LEAF. The physical measurement is Illumina read counts over
full-length cDNA, quantified as RSEM TPM and HTSeq counts, which is what
``RNASeqExpressionPhenotype`` holds. ``SingleCellExpressionPhenotype`` is the 10x
3' UMI count leaf and does not fit a read-based TPM. Whether the RNA came from one
spheroplast or from picograms of bulk RNA is the sample, stated by the dataset and
its ``measurement_type`` tag; the library protocol is the same for both.

GENOTYPE AND ENVIRONMENT. Every library is wild-type S288C (empty perturbation
list). The environment is the treatment solution the release names per library:
the spheroplast (S) medium complete (``isotonic``), without amino acids (``AAS``),
without glucose (``GS``) or without sorbitol (``hypotonic``). The treatment
temperature and oxygen regime are not stated (typed gaps), and the exposure time is
stated only as a range for all cells, so ``duration_hours`` is a typed gap too.

REFERENCE. Single cells: the isotonic medium and the mean TPM over the 38 isotonic
cells. Bulk: the AAS medium and the mean TPM over the 59 bulk libraries. A mean has
no read count, so the reference ``expression_count`` is a typed gap.

RELEASED AND NOT STORED. Each count file ends with five HTSeq summary rows
(``no_feature``, ``ambiguous``, ``too_low_aQual``, ``not_aligned``,
``alignment_not_unique``), 880 values over the 176 libraries. They are read totals
outside every feature, not per-feature measurements, and no schema field states
them; they are written verbatim to ``preprocess/libraries.json``. The GEO platform
(HiSeq 2000 or 2500) of each library is written there too. The bulk RNA input amount
(5 pg to 10,000 pg) is not a released column; the library names appear to encode
it, which is an inference and is not stored.
"""

from __future__ import annotations

import gzip
import json
import logging
import math
import os
import os.path as osp
import tarfile
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, ClassVar, Final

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
    ComponentDefinition,
    Concentration,
    ConcentrationUnit,
    Environment,
    Experiment,
    ExperimentReference,
    Genotype,
    Media,
    MediaComponent,
    MediaComponentRole,
    Publication,
    ReferenceGenome,
    RNASeqExpressionExperiment,
    RNASeqExpressionExperimentReference,
    RNASeqExpressionPhenotype,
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

log = logging.getLogger(__name__)

CITATION_KEY: Final = "suTranscriptomicChangesSingle2023"
DOI: Final = "10.1186/s12864-023-09184-w"
PMID: Final = "36829151"
GEO_SERIES: Final = "GSE201387"
RAW_DIR_REL: Final = f"torchcell-raw/{CITATION_KEY}"
_GEO: Final = "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE201nnn/GSE201387"

TPM_FILENAME: Final = "GSE201387_yeast.tpm.tsv.gz"
TPM_REL: Final = f"data/{TPM_FILENAME}"
TPM_SHA256: Final = "0cb80a29dadfee378b59b0470fdc19d1f5ef0141506ee8fa42ef111546060cab"
TPM_URL: Final = f"{_GEO}/suppl/{TPM_FILENAME}"

COUNTS_FILENAME: Final = "GSE201387_RAW.tar"
COUNTS_REL: Final = f"data/{COUNTS_FILENAME}"
COUNTS_SHA256: Final = (
    "74c26882441593ef25a34c775becf2381950ae80a49bfb4f6d05a49c789f4cdf"
)
COUNTS_URL: Final = f"{_GEO}/suppl/{COUNTS_FILENAME}"

MATRIX_GPL13821_FILENAME: Final = "GSE201387-GPL13821_series_matrix.txt.gz"
MATRIX_GPL13821_REL: Final = f"data/{MATRIX_GPL13821_FILENAME}"
MATRIX_GPL13821_SHA256: Final = (
    "6cf3f11ac57a00441c951cabcf4ed14c69314741bdb061432d3981ffbc266421"
)
MATRIX_GPL13821_URL: Final = f"{_GEO}/matrix/{MATRIX_GPL13821_FILENAME}"

MATRIX_GPL17342_FILENAME: Final = "GSE201387-GPL17342_series_matrix.txt.gz"
MATRIX_GPL17342_REL: Final = f"data/{MATRIX_GPL17342_FILENAME}"
MATRIX_GPL17342_SHA256: Final = (
    "f57577dc8a32c44eb1256cd039ad84302f8ab624c2a653674cfe3d037843ce47"
)
MATRIX_GPL17342_URL: Final = f"{_GEO}/matrix/{MATRIX_GPL17342_FILENAME}"

#: ``(file name, mirror relpath, sha256)`` of the four files a build reads.
RAW_FILES: Final[tuple[tuple[str, str, str], ...]] = (
    (TPM_FILENAME, TPM_REL, TPM_SHA256),
    (COUNTS_FILENAME, COUNTS_REL, COUNTS_SHA256),
    (MATRIX_GPL13821_FILENAME, MATRIX_GPL13821_REL, MATRIX_GPL13821_SHA256),
    (MATRIX_GPL17342_FILENAME, MATRIX_GPL17342_REL, MATRIX_GPL17342_SHA256),
)
RAW_PINS: Final[dict[str, str]] = {name: sha for name, _, sha in RAW_FILES}

#: MinerU OCR of the publisher PDF in the literature mirror, where every quote sits.
PAPER_MD: Final = "paper.md"
PAPER_MD_SHA256: Final = (
    "526b0056cec843341c2e894ba503aed9e534d44ebb88ab8022e71f3102ec289c"
)

EXPECTED_LIBRARIES: Final = 176
EXPECTED_FEATURES: Final = 6512
#: Libraries per ``(sample type, treatment)`` as the two series matrices state them.
EXPECTED_GROUPS: Final[dict[tuple[str, str], int]] = {
    ("single-cell", "AAS"): 20,
    ("single-cell", "GS"): 47,
    ("single-cell", "isotonic"): 38,
    ("single-cell", "hypotonic"): 12,
    ("bulk", "AAS"): 59,
}
#: The rows HTSeq appends after the features; read totals, not feature counts.
HTSEQ_SUMMARY_ROWS: Final = (
    "no_feature",
    "ambiguous",
    "too_low_aQual",
    "not_aligned",
    "alignment_not_unique",
)
COUNT_MEMBER_SUFFIX: Final = "_QC.geneCounts.formatted.for.DESeq.txt.gz"

SINGLE_CELL: Final = "single-cell"
BULK: Final = "bulk"
SINGLE_CELL_MEASUREMENT_TYPE: Final = "scrnaseq_full_length_tpm"
BULK_MEASUREMENT_TYPE: Final = "rnaseq_tpm"

PAPER: Final = Provenance(
    source_uri=PAPER_MD,
    citation_key=CITATION_KEY,
    sha256=PAPER_MD_SHA256,
    method="MinerU OCR of the publisher PDF (torchcell-library mirror)",
)


def _paper(value: Any, quote: str, note: str | None = None) -> SourcedValue:
    return SourcedValue(value=value, provenance=PAPER, quote=quote, note=note)


SOURCED_VALUES: Final[dict[str, SourcedValue]] = {
    "strain": _paper("S288C", "A monoclone of the yeast strain S288C (ATCC)"),
    "s_medium": _paper(
        {
            "glucose_percent": 2.0,
            "hepes_koh_mM": 50.0,
            "hepes_koh_pH": 7.2,
            "sorbitol_M": 1.0,
        },
        "then resuspended in the Spheroplasts (S) medium (1\xd7 YNB, 2% glucose, 1x "
        "amino acids, 50 mM Hepes-KOH, pH 7.2, and 1\xa0M sorbitol) [80] to a "
        "concentration of 5 ODU/ml.",
        note="the YNB and amino-acid recipes are stated only as 1x and deferred to "
        "the paper's reference 80",
    ),
    "treatments": _paper(
        {
            "AAS": "S medium without amino acids",
            "GS": "S medium without glucose",
            "hypotonic": "S medium without sorbitol",
            "isotonic": "S medium",
        },
        "spheroplasts were re-suspended to 5 ODU/ml in the desired treatment "
        "solution: amino acids starvation (AAS): S medium (with 1.0\xa0 M Sorbitol) "
        "without amino acid; glucose starvation (GS): S medium (with 1.0\xa0 M "
        "Sorbitol) without glucose; hypotonic: S medium without sorbitol; isotonic "
        "condition: S medium with 1\xa0 M sorbitol. Cells were exposed to the "
        "treatment for 0.5 \\~ 2.0\xa0h before manual harvest.",
        note="the exposure time is a range over all cells, so no per-library "
        "duration is stored",
    ),
    "cells": _paper(
        {"AAS": 20, "isotonic": 38, "GS": 47, "hypotonic": 12},
        "Using the scRNA-seq protocol, we sequenced the fulllength transcriptomes of "
        "117 yeast cells from four treatments in two sequencing batches: amino acids "
        "starvation (AAS) (n = 20 in batch 1), isotonic (n = 19 in batch 1; n = 19 "
        "in batch 2), glucose starvation (GS) (n = 47 in batch 2) and hypotonic "
        "conditions (n = 12 in batch 1).",
    ),
    "bulk": _paper(
        59,
        "Moreover, we sequenced a total of 59 RNA-seq libraries prepared using "
        "varying amounts (5pg, 10pg, 20pg, 100pg, 1,000pg and 10,000pg) of bulk RNA "
        "from yeast cells under AAS using the same protocol.",
    ),
    "bulk_source": _paper(
        "AAS",
        "Bulk mRNA was also extracted from population spheroplasts under AAS using "
        "a yeast RiboPure™ RNA Purification Kit (Ambion).",
    ),
    "quantification": _paper(
        {"tpm": "RSEM v1.2.31", "count": "HTSeq"},
        "Gene transcription levels were quantified using uniquely mapped reads in "
        "TPM(transcript per million mapped reads) by RSEM(v1.2.31) [82] and in raw "
        "counts by [83] (default parameters, using the formatted for DESeq2 count "
        "files).",
    ),
    "annotation": _paper(
        "SGD R64-2-1",
        "before being mapped to the S. cerevisiae reference genome (SGD R64-2-1) "
        "using STAR (version 2.5.2) [81].",
    ),
}

TEMPERATURE_GAP: Final = ProvenanceGap(
    field="temperature",
    reason=ProvenanceGapReason.not_reported_by_primary,
    looked_in=PAPER,
    note="the Methods state 30 C for the Zymolyase incubation before the treatment "
    "and room temperature (23 C) for settling cells on the cover slip; no "
    "temperature is stated for the 0.5 to 2 h treatment exposure itself",
)
AEROBICITY_GAP: Final = ProvenanceGap(
    field="aerobicity",
    reason=ProvenanceGapReason.not_reported_by_primary,
    looked_in=PAPER,
    note="no oxygen regime is stated for the spheroplast treatment",
)
DURATION_GAP: Final = ProvenanceGap(
    field="duration_hours",
    reason=ProvenanceGapReason.not_reported_by_primary,
    looked_in=PAPER,
    note="the Methods state one range for every picked cell, 'Cells were exposed to "
    "the treatment for 0.5 \\~ 2.0\xa0h before manual harvest', and release no "
    "per-library exposure time; no exposure time is stated for the population "
    "spheroplasts the bulk RNA was extracted from",
)
REFERENCE_COUNT_GAP: Final = ProvenanceGap(
    field="expression_count",
    reason=ProvenanceGapReason.not_reported_by_primary,
    looked_in=Provenance(
        source_uri=f"$DATA_ROOT/{RAW_DIR_REL}/{COUNTS_REL}",
        citation_key=CITATION_KEY,
        sha256=COUNTS_SHA256,
    ),
    note="the reference is the mean TPM over a group of released libraries; the "
    "release carries one count file per library and no count for a group",
)

GENOME_REFERENCE: Final = ReferenceGenome(
    species="Saccharomyces cerevisiae",
    strain="S288C",
    assembly_set=SGD_S288C_R64,
    assembly_accession=SGD_S288C_R64_GENBANK_ACCESSION,
)
PUBLICATION: Final = Publication(
    pubmed_id=PMID,
    pubmed_url=f"https://pubmed.ncbi.nlm.nih.gov/{PMID}/",
    doi=DOI,
    doi_url=f"https://doi.org/{DOI}",
)


# --------------------------------------------------------------------------- #
# Reading the release
# --------------------------------------------------------------------------- #
class Library(BaseModel):
    """One released library, as its series-matrix column states it."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str
    gsm: str
    treatment: str
    sample_type: str
    platform: str
    instrument: str


def read_tpm(path: str | Path) -> tuple[list[str], dict[str, dict[str, float]]]:
    """``(library names, {library: {feature id: TPM}})``, verbatim.

    The header names the libraries only; every later row is a feature id followed by
    one TPM per library, and a row of any other width is refused.
    """
    with gzip.open(path, "rt") as handle:
        columns = handle.readline().rstrip("\n").split("\t")
        out: dict[str, dict[str, float]] = {c: {} for c in columns}
        if len(out) != len(columns):
            raise ValueError("the TPM header repeats a library name")
        for line in handle:
            feature, *cells = line.rstrip("\n").split("\t")
            if feature in out[columns[0]]:
                raise ValueError(f"the TPM matrix repeats feature {feature}")
            for column, cell in zip(columns, cells, strict=True):
                out[column][feature] = float(cell)
    return columns, out


def read_series_matrix(path: str | Path) -> list[Library]:
    """The libraries of one per-platform series matrix, in its column order.

    A title is ``<library> <treatment> <sample type>``; the treatment and sample type
    must equal the ``treatment:`` and ``sample type:`` characteristics of the column.
    """
    fields: dict[str, list[list[str]]] = {}
    with gzip.open(path, "rt") as handle:
        for line in handle:
            if not line.startswith("!Sample_"):
                continue
            key, *cells = line.rstrip("\n").split("\t")
            fields.setdefault(key, []).append([c.strip('"') for c in cells])
    characteristics: list[dict[str, str]] = [{} for _ in fields["!Sample_title"][0]]
    for row in fields["!Sample_characteristics_ch1"]:
        for column, cell in zip(characteristics, row, strict=True):
            tag, value = cell.split(": ", 1)
            column[tag] = value
    libraries = []
    for title, gsm, platform, instrument, stated in zip(
        fields["!Sample_title"][0],
        fields["!Sample_geo_accession"][0],
        fields["!Sample_platform_id"][0],
        fields["!Sample_instrument_model"][0],
        characteristics,
        strict=True,
    ):
        name, treatment, sample_type = title.split(" ")
        if (treatment, sample_type) != (stated["treatment"], stated["sample type"]):
            raise ValueError(f"title {title!r} disagrees with its characteristics")
        libraries.append(
            Library(
                name=name,
                gsm=gsm,
                treatment=treatment,
                sample_type=sample_type,
                platform=platform,
                instrument=instrument,
            )
        )
    return libraries


def read_counts(
    path: str | Path,
) -> dict[str, tuple[str, dict[str, int], dict[str, str]]]:
    """``{library: (GSM, {feature id: count}, {HTSeq summary row: cell})}``.

    Each archive member is one library's two-column count file,
    ``<GSM>_<library>_QC.geneCounts.formatted.for.DESeq.txt.gz``. The five HTSeq
    summary rows are returned verbatim beside the feature counts (``too_low_aQual``
    is released as ``NA``).
    """
    out: dict[str, tuple[str, dict[str, int], dict[str, str]]] = {}
    with tarfile.open(path) as archive:
        for member in archive.getmembers():
            if not member.name.endswith(COUNT_MEMBER_SUFFIX):
                raise ValueError(f"unexpected archive member {member.name}")
            gsm, name = member.name[: -len(COUNT_MEMBER_SUFFIX)].split("_", 1)
            handle = archive.extractfile(member)
            if handle is None or name in out:
                raise ValueError(f"unreadable or repeated member {member.name}")
            counts: dict[str, int] = {}
            summary: dict[str, str] = {}
            for line in gzip.decompress(handle.read()).decode().splitlines():
                feature, cell = line.split("\t")
                if feature in counts or feature in summary:
                    raise ValueError(f"{member.name} repeats row {feature}")
                if feature in HTSEQ_SUMMARY_ROWS:
                    summary[feature] = cell
                else:
                    counts[feature] = int(cell)
            out[name] = (gsm, counts, summary)
    return out


class Release(BaseModel):
    """The whole release, joined by library name and checked against its pins."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    libraries: tuple[Library, ...]
    tpm: dict[str, dict[str, float]]
    counts: dict[str, dict[str, int]]
    htseq_summary: dict[str, dict[str, str]]


def read_release(raw_dir: str | Path) -> Release:
    """Read the four files and refuse a release that is not the pinned shape.

    Libraries keep the TPM matrix's column order. Every library must sit in the TPM
    matrix, one series matrix and the count archive under one name and one GSM, with
    the same feature ids in the TPM column and the count file.
    """
    raw = Path(raw_dir)
    columns, tpm = read_tpm(raw / TPM_FILENAME)
    stated = {
        lib.name: lib
        for name in (MATRIX_GPL13821_FILENAME, MATRIX_GPL17342_FILENAME)
        for lib in read_series_matrix(raw / name)
    }
    archive = read_counts(raw / COUNTS_FILENAME)
    if not set(columns) == set(stated) == set(archive):
        raise ValueError("the TPM, series-matrix and count libraries differ")
    for name in columns:
        gsm, counts, summary = archive[name]
        if gsm != stated[name].gsm:
            raise ValueError(f"{name}: count file {gsm} is not {stated[name].gsm}")
        if counts.keys() != tpm[name].keys():
            raise ValueError(f"{name}: count and TPM feature ids differ")
        if tuple(summary) != HTSEQ_SUMMARY_ROWS:
            raise ValueError(f"{name}: HTSeq summary rows are {tuple(summary)}")
    return Release(
        libraries=tuple(stated[name] for name in columns),
        tpm=tpm,
        counts={name: archive[name][1] for name in columns},
        htseq_summary={name: archive[name][2] for name in columns},
    )


def check_release_shape(release: Release) -> None:
    """Refuse a release whose library groups or feature count are off the pins."""
    groups: dict[tuple[str, str], int] = {}
    for lib in release.libraries:
        key = (lib.sample_type, lib.treatment)
        groups[key] = groups.get(key, 0) + 1
    if groups != EXPECTED_GROUPS or len(release.libraries) != EXPECTED_LIBRARIES:
        raise RuntimeError(f"library groups {groups} are not the pinned release")
    if {len(v) for v in release.tpm.values()} != {EXPECTED_FEATURES}:
        raise RuntimeError("a library does not carry the pinned feature count")


# --------------------------------------------------------------------------- #
# Records
# --------------------------------------------------------------------------- #
def _component(
    name: str,
    role: MediaComponentRole,
    concentration: Concentration | None,
    *,
    definition: ComponentDefinition = ComponentDefinition.defined,
    note: str | None = None,
) -> MediaComponent:
    return MediaComponent(
        compound=resolved_compound(name),
        role=role,
        concentration=concentration,
        definition=definition,
        provenance=[SOURCED_VALUES["s_medium"]],
        note=note,
    )


def medium(treatment: str) -> Media:
    """The treatment solution: the S medium, or the S medium less one ingredient."""
    amino_acids = treatment != "AAS"
    glucose = treatment != "GS"
    sorbitol = treatment != "hypotonic"
    if treatment not in SOURCED_VALUES["treatments"].value:
        raise ValueError(f"unknown treatment {treatment!r}")
    components = [
        _component(
            "yeast nitrogen base",
            MediaComponentRole.other,
            None,
            definition=ComponentDefinition.composition_deferred,
            note="stated as 1x YNB; recipe deferred to the paper's reference 80",
        ),
        _component(
            "HEPES-KOH",
            MediaComponentRole.buffer,
            Concentration(value=50.0, unit=ConcentrationUnit.millimolar),
            note="pH 7.2",
        ),
    ]
    if glucose:
        components.append(
            _component(
                "D-glucose",
                MediaComponentRole.carbon_source,
                Concentration(value=2.0, unit=ConcentrationUnit.percent),
                note="stated as 2% glucose, basis not stated",
            )
        )
    if amino_acids:
        components.append(
            _component(
                "amino acids",
                MediaComponentRole.amino_acid,
                None,
                definition=ComponentDefinition.composition_deferred,
                note="stated as 1x amino acids; recipe deferred to the paper's "
                "reference 80",
            )
        )
    if sorbitol:
        components.append(
            _component(
                "sorbitol",
                MediaComponentRole.other,
                Concentration(value=1.0, unit=ConcentrationUnit.molar),
                note="osmotic support of the spheroplasts",
            )
        )
    dropouts = [
        resolved_compound(name)
        for name, present in (("D-glucose", glucose), ("sorbitol", sorbitol))
        if not present
    ]
    return Media(
        name=f"Su 2023 spheroplast (S) medium, {treatment} treatment: "
        f"{SOURCED_VALUES['treatments'].value[treatment]}",
        state="liquid",
        is_synthetic=True,
        base_medium="YNB",
        components=components,
        dropouts=dropouts,
        dropout_roles=[] if amino_acids else [MediaComponentRole.amino_acid],
        provenance=[SOURCED_VALUES["s_medium"], SOURCED_VALUES["treatments"]],
    )


def environment(treatment: str) -> Environment:
    """The treatment solution; temperature, oxygen regime and duration are typed gaps."""
    return Environment(
        media=medium(treatment),
        temperature=None,
        aerobicity=None,
        duration_hours=None,
        provenance_gaps=[TEMPERATURE_GAP, AEROBICITY_GAP, DURATION_GAP],
    )


def phenotype(
    tpm: Mapping[str, float],
    counts: Mapping[str, int],
    replicate_id: str,
    measurement_type: str,
) -> RNASeqExpressionPhenotype:
    """One library's released TPM column and count file, under its library name."""
    return RNASeqExpressionPhenotype(
        expression_tpm=dict(tpm),
        expression_count=dict(counts),
        measurement_type=measurement_type,
        replicate_id=replicate_id,
    )


def reference_phenotype(
    group: Sequence[Mapping[str, float]], measurement_type: str
) -> RNASeqExpressionPhenotype:
    """The mean TPM over a group of libraries; a summary, so no ``replicate_id``."""
    features = group[0].keys()
    return RNASeqExpressionPhenotype(
        expression_tpm={
            f: math.fsum(lib[f] for lib in group) / len(group) for f in features
        },
        expression_count=None,
        measurement_type=measurement_type,
        provenance_gaps=[REFERENCE_COUNT_GAP],
        replicate_id=None,
    )


# --------------------------------------------------------------------------- #
# Raw mirror
# --------------------------------------------------------------------------- #
def _data_root() -> str:
    return os.environ["DATA_ROOT"]


def raw_mirror_dir(data_root: str | None = None) -> Path:
    """``$DATA_ROOT/torchcell-raw/suTranscriptomicChangesSingle2023``."""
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
# The datasets
# --------------------------------------------------------------------------- #
class _Su2023Dataset(ExperimentDataset):
    """Shared build: one record per released library of one ``sample type``."""

    organism = Organism.scerevisiae
    #: Every library is wild-type S288C, so no record names a perturbed gene.
    has_gene_perturbations = False

    SAMPLE_TYPE: ClassVar[str]
    MEASUREMENT_TYPE: ClassVar[str]
    REFERENCE_TREATMENT: ClassVar[str]

    def __init__(
        self,
        root: str,
        io_workers: int = 0,
        transform: Callable[..., Any] | None = None,
        pre_transform: Callable[..., Any] | None = None,
        **kwargs: Any,
    ) -> None:
        """Initialize the dataset; the build runs on first construction."""
        super().__init__(root, io_workers, transform, pre_transform, **kwargs)

    @property
    def experiment_class(self) -> type[Experiment]:
        """Experiment schema class produced by this dataset."""
        return RNASeqExpressionExperiment

    @property
    def reference_class(self) -> type[ExperimentReference]:
        """Experiment-reference schema class produced by this dataset."""
        return RNASeqExpressionExperimentReference

    @property
    def raw_file_names(self) -> list[str]:
        """The four release files the records are built from."""
        return [name for name, _, _ in RAW_FILES]

    def download(self) -> None:
        """Link the mirrored files into ``raw/`` after verifying each against its pin.

        The module constants are the pins; the manifest is the retrieval record and
        must carry the same digests, else ``ManifestPinMismatchError`` names both.
        """
        data_root = _data_root()
        manifest = load_manifest(data_root)
        os.makedirs(self.raw_dir, exist_ok=True)
        for name, relpath, expected in RAW_FILES:
            check_manifest_pin(relpath, manifest_sha256(manifest, relpath), expected)
            src = raw_mirror_dir(data_root) / relpath
            if not src.exists():
                raise RuntimeError(f"required raw artifact missing from mirror: {src}")
            link_verified(src, osp.join(self.raw_dir, name), expected)
        log.info("Su 2023 release linked into %s (sha256 verified)", self.raw_dir)

    @post_process
    def process(self) -> None:
        """One record per released library, ``replicate_id`` its library name."""
        verify_raw_files(self.raw_dir, RAW_PINS)
        release = read_release(self.raw_dir)
        check_release_shape(release)
        libraries = [
            lib for lib in release.libraries if lib.sample_type == self.SAMPLE_TYPE
        ]
        reference = RNASeqExpressionExperimentReference(
            dataset_name=self.name,
            genome_reference=GENOME_REFERENCE,
            environment_reference=environment(self.REFERENCE_TREATMENT),
            phenotype_reference=reference_phenotype(
                [
                    release.tpm[lib.name]
                    for lib in libraries
                    if lib.treatment == self.REFERENCE_TREATMENT
                ],
                self.MEASUREMENT_TYPE,
            ),
        )
        environments = {
            treatment: environment(treatment)
            for treatment in sorted({lib.treatment for lib in libraries})
        }
        os.makedirs(self.processed_dir, exist_ok=True)
        env, interned_env = self._open_write_lmdb(osp.join(self.processed_dir, "lmdb"))
        with env.begin(write=True) as txn, interned_env.begin(write=True) as itxn:
            for index, lib in enumerate(libraries):
                experiment = RNASeqExpressionExperiment(
                    dataset_name=self.name,
                    genotype=Genotype(perturbations=[]),
                    environment=environments[lib.treatment],
                    phenotype=phenotype(
                        release.tpm[lib.name],
                        release.counts[lib.name],
                        lib.name,
                        self.MEASUREMENT_TYPE,
                    ),
                )
                txn.put(
                    f"{index}".encode(),
                    self._intern_record(experiment, reference, PUBLICATION, itxn),
                )
        env.close()
        interned_env.close()
        out = Path(self.preprocess_dir)
        out.mkdir(parents=True, exist_ok=True)
        (out / "libraries.json").write_text(
            json.dumps(
                {
                    "released_libraries": len(release.libraries),
                    "stored_libraries": len(libraries),
                    "libraries": [lib.model_dump() for lib in libraries],
                    "htseq_summary_not_stored": {
                        lib.name: release.htseq_summary[lib.name] for lib in libraries
                    },
                },
                indent=2,
            )
        )

    def preprocess_raw(self, df: Any, preprocess: dict[str, Any] | None = None) -> Any:
        """Preprocessing is handled inside process() for this dataset."""
        return df

    def create_experiment(self) -> None:
        """Experiment construction is handled inline in process()."""
        raise NotImplementedError("built in process()")


@register_dataset
class ScRnaseqSu2023Dataset(_Su2023Dataset):
    """Su 2023's 117 single-cell libraries: full-length RNA-seq TPM and read counts."""

    organism = Organism.scerevisiae

    SAMPLE_TYPE: ClassVar[str] = SINGLE_CELL
    MEASUREMENT_TYPE: ClassVar[str] = SINGLE_CELL_MEASUREMENT_TYPE
    REFERENCE_TREATMENT: ClassVar[str] = "isotonic"

    def __init__(
        self,
        root: str = "data/torchcell/scrnaseq_su2023",
        io_workers: int = 0,
        transform: Callable[..., Any] | None = None,
        pre_transform: Callable[..., Any] | None = None,
        **kwargs: Any,
    ) -> None:
        """Initialize the single-cell dataset."""
        super().__init__(root, io_workers, transform, pre_transform, **kwargs)


@register_dataset
class BulkDilutionRnaseqSu2023Dataset(_Su2023Dataset):
    """Su 2023's 59 bulk-RNA dilution libraries, made with the single-cell protocol."""

    organism = Organism.scerevisiae

    SAMPLE_TYPE: ClassVar[str] = BULK
    MEASUREMENT_TYPE: ClassVar[str] = BULK_MEASUREMENT_TYPE
    REFERENCE_TREATMENT: ClassVar[str] = "AAS"

    def __init__(
        self,
        root: str = "data/torchcell/bulk_dilution_rnaseq_su2023",
        io_workers: int = 0,
        transform: Callable[..., Any] | None = None,
        pre_transform: Callable[..., Any] | None = None,
        **kwargs: Any,
    ) -> None:
        """Initialize the bulk dilution dataset."""
        super().__init__(root, io_workers, transform, pre_transform, **kwargs)
