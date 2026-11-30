# torchcell/datasets/scerevisiae/urbonaite2021
# [[torchcell.datasets.scerevisiae.urbonaite2021]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/datasets/scerevisiae/urbonaite2021
# Test file: tests/torchcell/datasets/scerevisiae/test_urbonaite2021.py
"""Urbonaite 2021: yeastDrop-Seq of BY4741 cells under mycophenolic acid and guanine.

Urbonaite et al. 2021 (Commun Biol 4:822, doi:10.1038/s42003-021-02320-w; citation key
``urbonaiteYeastoptimizedSinglecellTranscriptomics2021``) adapt Drop-seq to yeast and
profile one strain, BY4741, grown for 18 h in four media: DMSO, mycophenolic acid (MPA),
guanine, and guanine with MPA.

RELEASE. GEO GSE165686, four supplementary files: a MatrixMarket integer count matrix
(4,777 features x 844 cells, 460,503 nonzero entries summing to 910,561 UMIs), its
feature and barcode lists, and a per-cell metadata table (``sample`` and seven analysis
columns). Measured on the pinned bytes: 233 DMSO, 258 Guanine, 85 MPA and 268
Guanine_MPA cells, the Fig. 2 legend's "D n = 233, G n = 258, M n = 85, MG n = 268";
per-sample mean UMIs per cell of 1335.62, 840.19, 1209.27 and 1044.05, the Results'
"840.19 to 1335.62"; per-sample mean detected features of 619, 443, 554 and 578, the
Results' "443 (G), 554 (M), 578 (MG), and 619 (D)".

RECORD. One ``DropSeqExpressionExperiment`` per released cell, 844 records, in release
column order. Nothing is pooled, filtered or dropped: the 12 cells the paper counts as
conserved doublets ("12 out of 844") are in the release without a flag and are stored as
released. The phenotype is ``DropSeqExpressionPhenotype``, the Drop-seq sibling of the
10x leaf: the cell's nonzero UMI counts keyed by the released feature name, against the
release's 4,777-feature universe, with its bead barcode, its sample as the library and
its UMI total.

FEATURES. Stored under the names ``GSE165686_features.tsv.gz`` gives, verbatim: mostly
ORF systematic names, with gene symbols for non-coding RNAs (``LSR1``, ``TLC1``,
``snR11``) and tRNA names (``tP(UGG)H``). No annotation is consulted. The matrix is the authors' quality
controlled one ("the outliers were filtered"), so the features and cells they removed
are not in the release and ``total_umis`` is the total over the released matrix.

REFERENCE. One: the DMSO sample, its 233 cells summed, in the DMSO culture. The 233 DMSO
cells are also records of their own.

GENOTYPE. Unperturbed BY4741: an empty ``Genotype``, the background (MATa his3Δ1 leu2Δ0
met15Δ0 ura3Δ0, quoted from the Methods) on a ``StrainReferenceGenome``.

ENVIRONMENT. ``CultureEnvironment``: "CSM minimal media containing 2% glucose", read as
the library's SC (a minimal YNB medium with the CSM supplement and 2% glucose), 10 mL,
18 h. The four conditions are stored as the Methods print them: (i) 10 uM DMSO, (ii)
10 uM DMSO and 10 uM MPA, (iii) 10 uM DMSO, 10 uM guanine and 10 uM MPA, (iv) 10 uM
guanine with no DMSO stated. DMSO is a stated constituent at a stated concentration,
so it is a small-molecule perturbation of its own, never an inferred solvent. The growth
temperature, the oxygen regime and the pre-culture are not stated and are typed gaps.

NOT STORED. The seven analysis columns of the metadata table (``sc3_8_clusters``,
``sc3_4_clusters``, ``PC_1`` to ``PC_3``, ``UMAP_1``, ``UMAP_2``; 844 rows each) are
the authors' clustering and embedding of these counts, not measurements; they are
written to ``preprocess/data.csv`` beside each cell and are in no record.

RAW MIRROR. ``$DATA_ROOT/torchcell-raw/urbonaiteYeastoptimizedSinglecellTranscriptomics2021/``:
the four GEO files, fetched from the GEO FTP tree on 2026-11-29 by
``experiments/database/scripts/urbonaite2021_release_inventory.py``.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import logging
import os
import os.path as osp
from collections import Counter
from pathlib import Path
from typing import Any

import pandas as pd
from pydantic import BaseModel, ConfigDict, model_validator

from torchcell.data import (
    ExperimentDataset,
    Organism,
    check_manifest_pin,
    link_verified,
    post_process,
    verify_raw_files,
)
from torchcell.datamodels.compound_identity import resolved_compound
from torchcell.datamodels.media import SC
from torchcell.datamodels.schema import (
    Concentration,
    ConcentrationUnit,
    CultureEnvironment,
    CultureFormat,
    DropSeqExpressionExperiment,
    DropSeqExpressionExperimentReference,
    DropSeqExpressionPhenotype,
    EndpointRule,
    EukaryoticStrainBackground,
    Experiment,
    ExperimentReference,
    Genotype,
    Media,
    Publication,
    SmallMoleculePerturbation,
    StrainReferenceGenome,
)
from torchcell.datamodels.strain_background import standard_background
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

# --------------------------------------------------------------------------- #
# Provenance anchors
# --------------------------------------------------------------------------- #
CITATION_KEY = "urbonaiteYeastoptimizedSinglecellTranscriptomics2021"
PAPER_DOI = "10.1038/s42003-021-02320-w"
PAPER_TITLE = (
    "A yeast-optimized single-cell transcriptomics platform elucidates how "
    "mycophenolic acid and guanine alter global mRNA levels"
)
GEO_ACCESSION = "GSE165686"
GEO_SUPPL_URL = "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE165nnn/GSE165686/suppl/"
RAW_DIR_REL = f"torchcell-raw/{CITATION_KEY}"

#: Library-mirror artifact every quote below is read from (sha256 of the bytes).
PAPER_MD = "paper.md"
PAPER_MD_SHA256 = "dc8c798aefdd986b646b9bb73d91cc6cee797781c616d2ac7083c95c981ca5a7"

#: Raw-mirror files (path relative to the mirror) and their sha256 pins.
MATRIX_NAME = "GSE165686_yeastdropseq_dge.mtx.gz"
MATRIX_SHA256 = "a7c9239d84d148d165b43291fe314ccb964ce582c067f184930043551f3a41e8"
FEATURES_NAME = "GSE165686_features.tsv.gz"
FEATURES_SHA256 = "6ddd640200d0959b05d6d4553152a1b0f193beeb535e05a77ff520616fcbf2e3"
BARCODES_NAME = "GSE165686_barcodes.tsv.gz"
BARCODES_SHA256 = "f9a803cf5b6429d9faac9ae3f4d030b65385f705781688725d49d6bc580d433b"
METADATA_NAME = "GSE165686_metadata.tsv.gz"
METADATA_SHA256 = "fe7b911210e3b6ccc6be78f54aaac90fbd5174a2c1a25069a962a5cbf1eebf5b"

RAW_FILES: dict[str, str] = {
    MATRIX_NAME: MATRIX_SHA256,
    FEATURES_NAME: FEATURES_SHA256,
    BARCODES_NAME: BARCODES_SHA256,
    METADATA_NAME: METADATA_SHA256,
}
RAW_RELPATHS: dict[str, str] = {name: f"data/{name}" for name in RAW_FILES}
MATRIX_REL = RAW_RELPATHS[MATRIX_NAME]

#: The release as the paper and the pinned bytes count it.
PAPER_CELLS = 844
N_RELEASED_FEATURES = 4777
N_NONZERO_ENTRIES = 460503
N_RELEASED_UMIS = 910561
#: sha256 of the 4,777 released feature names, sorted and newline-joined.
FEATURE_UNIVERSE_SHA256 = (
    "db3e7766c30caf061aae1cc4aa7aa7cc2e44f5da4c3e43c81e412c14e9b1c695"
)
#: Cells per release ``sample`` label; the Fig. 2 legend's four counts.
PAPER_CELLS_PER_SAMPLE: dict[str, int] = {
    "DMSO": 233,
    "Guanine": 258,
    "MPA": 85,
    "Guanine_MPA": 268,
}
#: The metadata table's header: an unnamed barcode index, ``sample``, seven analysis
#: columns.
METADATA_COLUMNS = (
    "",
    "sample",
    "sc3_8_clusters",
    "sc3_4_clusters",
    "PC_1",
    "PC_2",
    "PC_3",
    "UMAP_1",
    "UMAP_2",
)
#: The analysis columns: written to ``preprocess/data.csv``, in no record.
ANALYSIS_COLUMNS = METADATA_COLUMNS[2:]
#: The control sample, whose pooled cells are the reference.
CONTROL_SAMPLE = "DMSO"

MEASUREMENT_TYPE = "dropseq_umi_count"
DATASET_ROOT_REL = "data/torchcell/drug_treatment_dropseq_urbonaite2021"


def _sv(
    value: object, quote: str, *, page: str | None = None, note: str | None = None
) -> SourcedValue:
    """A SourcedValue pinned to the mirrored Urbonaite 2021 ``paper.md``."""
    return SourcedValue(
        value=value,
        provenance=Provenance(
            source_uri=PAPER_MD,
            citation_key=CITATION_KEY,
            sha256=PAPER_MD_SHA256,
            page=page,
        ),
        quote=quote,
        note=note,
    )


# --------------------------------------------------------------------------- #
# Verbatim quotes (paper.md is MinerU OCR, so LaTeX markup is kept as written)
# --------------------------------------------------------------------------- #
PLATFORM_QUOTE = (
    "Here we present the yeastDrop-Seq platform, a yeast-optimized table-top scRNA-seq "
    "technology based on the original Drop-Seq platform2."
)
BACKGROUND_QUOTE = (
    "Yeast cells with BY4741 genetic background (MATa his3Δ1 leu2Δ0 met15Δ0 ura3Δ0) "
    "were grown in $1 0 ~ \\mathrm { m L }$ CSM minimal media containing $2 \\%$ glucose."
)
CONDITIONS_QUOTE = (
    "Four different treatment/growth conditions were used: minimal media containing "
    "(i) $1 0 \\mu \\mathrm { M }$ DMSO (American Bio AB00435), (ii) "
    "$1 0 \\mu \\mathrm { M }$ DMSO and $1 0 \\mu \\mathrm { M }$ mycophenolic acid "
    "(Sigma M5255), (iii) $1 0 \\mu \\mathrm { M }$ DMSO and $1 0 \\mu \\mathrm { M }$ "
    "guanine (Sigma–Aldrich G11950) and $1 0 \\mu \\mathrm { M }$ mycophenolic acid, "
    "(iv) $1 0 \\mu \\mathrm { M }$ guanine."
)
DURATION_QUOTE = (
    "Cells were grown for $^ \\mathrm { 1 8 h }$ to a final density "
    "$\\mathrm { \\Gamma ( O D _ { 6 0 0 } ) }$ between 0.1 and 0.25."
)
SAMPLES_QUOTE = (
    "in media containing DMSO (D), MPA (M), Guanine (G), or $\\mathrm { M P A } +$ "
    "Guanine (MG) (Methods), subjected the cells to yeastDrop-Seq"
)
CELL_COUNTS_QUOTE = (
    "a PCA plot illustrating the distribution of the 4 samples (D $n = 2 3 3$ , G "
    "$n = 2 5 8$ , M $n = 8 5$ , MG $n = 2 6 8$ cells)."
)
DOUBLET_QUOTE = "identified by the four methods was 12 out of 844"
MEAN_UMI_QUOTE = (
    "the mean transcript counts per cell ranged from 840.19 to 1335.62 across the four "
    "treatment conditions"
)
MEAN_FEATURES_QUOTE = "were 443 (G), 554 (M), 578 (MG), and 619 (D)"
ALIGNMENT_QUOTE = (
    "Reads were aligned to the S. cerevisiae reference genome (Genome assembly: "
    "R64-1-1 (GCA_000146045.2), ensembl genomes) using STAR (version 2.7.5a)."
)
COUNT_MATRIX_QUOTE = (
    "The expression count matrix was generated using UMI-tools (version 1.0.1) on "
    "Saccharomyces_cerevisiae.R64-1-1.102 transcript annotation."
)
QC_QUOTE = (
    "Number of transcripts counts (UMI) in cells and number of features (genes) of "
    "each sample were fitted to the Gaussian distribution and the outliers were "
    "filtered."
)
GEO_QUOTE = (
    "The accession number for the raw sequencing data corresponding to the four "
    "treatment conditions is GEO: GSE165686."
)

#: Every paper.md quote the loader states, for the verifier's provenance audit.
PAPER_QUOTES: tuple[str, ...] = (
    PLATFORM_QUOTE,
    BACKGROUND_QUOTE,
    CONDITIONS_QUOTE,
    DURATION_QUOTE,
    SAMPLES_QUOTE,
    CELL_COUNTS_QUOTE,
    DOUBLET_QUOTE,
    MEAN_UMI_QUOTE,
    MEAN_FEATURES_QUOTE,
    ALIGNMENT_QUOTE,
    COUNT_MATRIX_QUOTE,
    QC_QUOTE,
    GEO_QUOTE,
)

#: Per-sample means the Results print, checked against the release at build time:
#: mean UMIs per cell (two decimals) for the two samples the range names, and the mean
#: number of detected features (rounded) for all four.
PAPER_MEAN_UMIS_PER_CELL: dict[str, float] = {"Guanine": 840.19, "DMSO": 1335.62}
PAPER_MEAN_FEATURES_PER_CELL: dict[str, int] = {
    "Guanine": 443,
    "MPA": 554,
    "Guanine_MPA": 578,
    "DMSO": 619,
}

_METHODS = "Methods, 'Cell growth conditions'"


# --------------------------------------------------------------------------- #
# Strain background
# --------------------------------------------------------------------------- #
BACKGROUND_NAME = "BY4741"


def by4741_background() -> EukaryoticStrainBackground:
    """BY4741 as the Methods state it, every allele sourced to that sentence."""
    return standard_background(
        BACKGROUND_NAME,
        provenance=[
            _sv("BY4741, MATa his3Δ1 leu2Δ0 met15Δ0 ura3Δ0", BACKGROUND_QUOTE, page=_METHODS)
        ],
    )  # fmt: skip


def reference_genome() -> StrainReferenceGenome:
    """The haploid BY4741 background on the S288C R64 coordinate system."""
    return StrainReferenceGenome(
        species="Saccharomyces cerevisiae",
        strain=BACKGROUND_NAME,
        ploidy="haploid",
        background=by4741_background(),
        assembly_set=SGD_S288C_R64,
        assembly_accession=SGD_S288C_R64_GENBANK_ACCESSION,
    )


# --------------------------------------------------------------------------- #
# Conditions
# --------------------------------------------------------------------------- #
#: The paper's medium token, verbatim (BACKGROUND_QUOTE, LaTeX markup read out).
MEDIUM_NAME = "CSM minimal media containing 2% glucose"
DOSE_UM = 10.0
GROWTH_HOURS = 18.0
CULTURE_VOLUME_UL = 10_000.0


def culture_medium() -> Media:
    """The paper's "CSM minimal media containing 2% glucose", joined to the library SC.

    The Methods name the medium and print no recipe. A minimal medium with the CSM
    (complete supplement mixture) powder and 2% glucose is what the library's ``SC``
    states (its own source: CSM + YNB without amino acids + 20 g/L glucose), so the
    medium keeps SC's composition and identity, takes the paper's token as its name,
    and adds the paper's sentence to the provenance. ``name`` and ``provenance`` are
    not part of ``media_identity``.
    """
    return SC.model_copy(
        update={
            "name": MEDIUM_NAME,
            "provenance": [
                *SC.provenance,
                _sv(
                    MEDIUM_NAME,
                    BACKGROUND_QUOTE,
                    page=_METHODS,
                    note="the Methods print no recipe and do not name the minimal "
                    "base; read as the library SC (YNB minimal medium + CSM + 2% "
                    "glucose), whose composition is the library's expansion of the "
                    "CSM powder, not this paper's statement",
                ),
            ],
        }
    )


class ConditionSpec(BaseModel):
    """One release ``sample``: the Methods' numeral for it and the compounds it names."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    sample: str
    numeral: str
    paper_abbreviation: str
    compounds: tuple[str, ...]


#: The four conditions, keyed by the release's ``sample`` label, each with the
#: compounds the Methods print for it (CONDITIONS_QUOTE), in the printed order. The
#: label-to-numeral map is by compound name: the release's labels are the Results'
#: "DMSO (D), MPA (M), Guanine (G), or MPA + Guanine (MG)" (SAMPLES_QUOTE).
CONDITIONS: dict[str, ConditionSpec] = {
    "DMSO": ConditionSpec(
        sample="DMSO", numeral="i", paper_abbreviation="D", compounds=("DMSO",)
    ),
    "MPA": ConditionSpec(
        sample="MPA",
        numeral="ii",
        paper_abbreviation="M",
        compounds=("DMSO", "mycophenolic acid"),
    ),
    "Guanine_MPA": ConditionSpec(
        sample="Guanine_MPA",
        numeral="iii",
        paper_abbreviation="MG",
        compounds=("DMSO", "guanine", "mycophenolic acid"),
    ),
    "Guanine": ConditionSpec(
        sample="Guanine", numeral="iv", paper_abbreviation="G", compounds=("guanine",)
    ),
}


def compound_perturbation(compound: str, numeral: str) -> SmallMoleculePerturbation:
    """One compound at the 10 uM the Methods print for condition ``numeral``."""
    return SmallMoleculePerturbation(
        description=f"10 uM {compound} in the growth medium (condition {numeral})",
        compound=resolved_compound(compound),
        concentration=Concentration(value=DOSE_UM, unit=ConcentrationUnit.micromolar),
    )


def culture_format() -> CultureFormat:
    """The 10 mL culture, read after a fixed 18 h."""
    return CultureFormat(
        working_volume_ul=CULTURE_VOLUME_UL,
        endpoint=EndpointRule.fixed_duration,
        provenance=[
            _sv("10 mL culture", BACKGROUND_QUOTE, page=_METHODS),
            _sv(
                "grown for 18 h, final OD600 between 0.1 and 0.25",
                DURATION_QUOTE,
                page=_METHODS,
            ),
        ],
    )


def _looked_in_paper() -> Provenance:
    return Provenance(
        source_uri=PAPER_MD, citation_key=CITATION_KEY, sha256=PAPER_MD_SHA256
    )


def environment_gaps() -> list[ProvenanceGap]:
    """What the Methods do not state about the culture: temperature, oxygen, pre-culture."""
    return [
        ProvenanceGap(
            field="temperature",
            reason=ProvenanceGapReason.not_reported_by_primary,
            looked_in=_looked_in_paper(),
            note="'Cell growth conditions' states the medium, the volume, the "
            "compounds and the 18 h; the only temperature in the paper is the 30 C "
            "incubation of the droplets after encapsulation, which is not the growth "
            "temperature",
        ),
        ProvenanceGap(
            field="aerobicity",
            reason=ProvenanceGapReason.not_reported_by_primary,
            looked_in=_looked_in_paper(),
            note="no vessel, shaking or oxygen regime is stated for the 10 mL cultures",
        ),
        ProvenanceGap(
            field="pre_culture",
            reason=ProvenanceGapReason.not_reported_by_primary,
            looked_in=_looked_in_paper(),
            note="the Methods state the 18 h growth and no step before it",
        ),
    ]


def condition_environment(spec: ConditionSpec) -> CultureEnvironment:
    """A condition's culture: the medium, its compounds at 10 uM, 18 h, 10 mL."""
    return CultureEnvironment(
        media=culture_medium(),
        temperature=None,
        perturbations=[compound_perturbation(c, spec.numeral) for c in spec.compounds],
        aerobicity=None,
        duration_hours=GROWTH_HOURS,
        culture_format=culture_format(),
        pre_culture=None,
        auxotroph_supplements=[],
        provenance_gaps=environment_gaps(),
    )


# --------------------------------------------------------------------------- #
# Release reading
# --------------------------------------------------------------------------- #
class ReleaseShapeError(ValueError):
    """The release does not have the shape the paper and this loader state."""


def _gz_lines(path: str | Path) -> list[str]:
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        return handle.read().splitlines()


def read_indexed_list(path: str | Path, expected: int) -> list[str]:
    """The values of an R-written one-column table (a tab then ``x``; rows ``i``, tab, value).

    Refuses a header other than ``("", "x")``, a row index that is not its 1-based
    position, a repeated value and a length other than ``expected``.
    """
    lines = _gz_lines(path)
    if lines[0].split("\t") != ["", "x"]:
        raise ReleaseShapeError(f"{path}: header {lines[0]!r} is not '\\tx'")
    values: list[str] = []
    for position, line in enumerate(lines[1:], start=1):
        index, value = line.split("\t")
        if index != str(position):
            raise ReleaseShapeError(f"{path}: row {position} is indexed {index!r}")
        values.append(value)
    if len(values) != expected or len(set(values)) != expected:
        raise ReleaseShapeError(
            f"{path}: {len(values)} rows, {len(set(values))} distinct, expected "
            f"{expected} distinct"
        )
    return values


def read_metadata(path: str | Path, barcodes: list[str]) -> pd.DataFrame:
    """The per-cell metadata table, rows in barcode order, every cell a string.

    Refuses a header other than ``METADATA_COLUMNS``, a row order other than the
    barcode list's and a ``sample`` outside the four conditions.
    """
    lines = _gz_lines(path)
    if tuple(lines[0].split("\t")) != METADATA_COLUMNS:
        raise ReleaseShapeError(f"{path}: header {lines[0]!r} is not the pinned one")
    rows = [line.split("\t") for line in lines[1:]]
    if [row[0] for row in rows] != barcodes:
        raise ReleaseShapeError(f"{path}: rows are not the barcode list, in order")
    frame = pd.DataFrame(rows, columns=["barcode", *METADATA_COLUMNS[1:]], dtype=str)
    unknown = sorted(set(frame["sample"]) - set(CONDITIONS))
    if unknown:
        raise ReleaseShapeError(f"{path}: samples {unknown} are not a condition")
    return frame


def read_matrix(
    path: str | Path, n_features: int, n_cells: int
) -> list[dict[int, int]]:
    """Per cell (0-based column), ``{0-based feature row: count}`` of the mtx file.

    Refuses a banner other than MatrixMarket coordinate integer general, a size line
    other than the feature and barcode lists', an entry count other than the size
    line's, an index out of range, a repeated (row, column) and a count below 1.
    """
    lines = _gz_lines(path)
    if lines[0] != "%%MatrixMarket matrix coordinate integer general":
        raise ReleaseShapeError(f"{path}: banner {lines[0]!r}")
    body = [line for line in lines[1:] if not line.startswith("%")]
    rows, columns, entries = (int(x) for x in body[0].split())
    if (rows, columns) != (n_features, n_cells):
        raise ReleaseShapeError(
            f"{path}: {rows} x {columns}, the lists give {n_features} x {n_cells}"
        )
    if len(body) - 1 != entries:
        raise ReleaseShapeError(f"{path}: {len(body) - 1} entries, header {entries}")
    cells: list[dict[int, int]] = [{} for _ in range(n_cells)]
    for line in body[1:]:
        row_text, column_text, value_text = line.split()
        row, column, value = int(row_text) - 1, int(column_text) - 1, int(value_text)
        if not (0 <= row < n_features and 0 <= column < n_cells):
            raise ReleaseShapeError(f"{path}: entry {line!r} is out of range")
        if value < 1:
            raise ReleaseShapeError(f"{path}: entry {line!r} is not a positive count")
        if row in cells[column]:
            raise ReleaseShapeError(f"{path}: entry {line!r} repeats a cell")
        cells[column][row] = value
    return cells


class Release(BaseModel):
    """The four files, read and cross-checked."""

    model_config = ConfigDict(extra="forbid", arbitrary_types_allowed=True)

    features: list[str]
    barcodes: list[str]
    metadata: pd.DataFrame
    cells: list[dict[int, int]]

    @property
    def samples(self) -> list[str]:
        """Each cell's release ``sample`` label, in column order."""
        return [str(s) for s in self.metadata["sample"]]

    @property
    def universe_sha256(self) -> str:
        """sha256 of the sorted feature names joined by newlines."""
        text = "\n".join(sorted(self.features))
        return hashlib.sha256(text.encode("utf-8")).hexdigest()

    def cell_total(self, column: int) -> int:
        """UMI total of one cell over the released matrix."""
        return sum(self.cells[column].values())

    def columns_of(self, sample: str) -> list[int]:
        """The columns of one sample, in release order."""
        return [i for i, s in enumerate(self.samples) if s == sample]


def read_release(raw_dir: str | Path) -> Release:
    """Read the release and hold it to the paper's and the pinned counts.

    Refuses a cell count per sample other than the Fig. 2 legend's, a nonzero-entry or
    UMI total other than the pinned ones, a feature universe other than the pinned one,
    a cell with no count, and per-sample means other than the ones the Results print.
    """
    raw = Path(raw_dir)
    features = read_indexed_list(raw / FEATURES_NAME, N_RELEASED_FEATURES)
    barcodes = read_indexed_list(raw / BARCODES_NAME, PAPER_CELLS)
    metadata = read_metadata(raw / METADATA_NAME, barcodes)
    cells = read_matrix(raw / MATRIX_NAME, len(features), len(barcodes))
    release = Release(
        features=features, barcodes=barcodes, metadata=metadata, cells=cells
    )
    per_sample = dict(Counter(release.samples))
    if per_sample != PAPER_CELLS_PER_SAMPLE:
        raise ReleaseShapeError(
            f"cells per sample {per_sample}, the paper states {PAPER_CELLS_PER_SAMPLE}"
        )
    n_entries = sum(len(cell) for cell in cells)
    n_umis = sum(release.cell_total(i) for i in range(len(cells)))
    if (n_entries, n_umis) != (N_NONZERO_ENTRIES, N_RELEASED_UMIS):
        raise ReleaseShapeError(
            f"{n_entries} entries and {n_umis} UMIs, pinned {N_NONZERO_ENTRIES} and "
            f"{N_RELEASED_UMIS}"
        )
    if release.universe_sha256 != FEATURE_UNIVERSE_SHA256:
        raise ReleaseShapeError("the feature list is not the pinned universe")
    if any(not cell for cell in cells):
        raise ReleaseShapeError("a released cell holds no count")
    for sample, mean in PAPER_MEAN_UMIS_PER_CELL.items():
        columns = release.columns_of(sample)
        observed = sum(release.cell_total(i) for i in columns) / len(columns)
        if round(observed, 2) != mean:
            raise ReleaseShapeError(
                f"{sample}: mean UMIs per cell {observed:.2f}, the paper states {mean}"
            )
    for sample, mean_features in PAPER_MEAN_FEATURES_PER_CELL.items():
        columns = release.columns_of(sample)
        observed = sum(len(release.cells[i]) for i in columns) / len(columns)
        if round(observed) != mean_features:
            raise ReleaseShapeError(
                f"{sample}: mean features per cell {observed:.2f}, the paper states "
                f"{mean_features}"
            )
    return release


# --------------------------------------------------------------------------- #
# Records
# --------------------------------------------------------------------------- #
def cells_phenotype(release: Release, columns: list[int]) -> DropSeqExpressionPhenotype:
    """The summed counts of ``columns`` (one cell, or a sample's cells for the reference)."""
    summed: Counter[int] = Counter()
    for column in columns:
        summed.update(release.cells[column])
    totals = [release.cell_total(column) for column in columns]
    libraries = [release.samples[column] for column in columns]
    return DropSeqExpressionPhenotype(
        dropseq_umi_count={release.features[row]: int(n) for row, n in summed.items()},
        total_umis=sum(totals),
        n_features=len(release.features),
        feature_universe_sha256=release.universe_sha256,
        n_cells=len(columns),
        library_cell_counts=dict(Counter(libraries)),
        cell_barcodes=[release.barcodes[column] for column in columns],
        cell_libraries=libraries,
        cell_total_umis=totals,
    )


def wild_type_genotype() -> Genotype:
    """Unperturbed BY4741: no gene-keyed edit; the background is on the reference."""
    return Genotype(perturbations=[])


def publication() -> Publication:
    """The Communications Biology paper."""
    return Publication(doi=PAPER_DOI, doi_url=f"https://doi.org/{PAPER_DOI}")


class ReleaseLedger(BaseModel):
    """Every released cell and count, accounted for (``preprocess/release_ledger.json``)."""

    model_config = ConfigDict(extra="forbid")

    matrix_sha256: str
    n_cells_released: int
    n_cells_stored: int
    paper_cells: int
    n_features_released: int
    n_nonzero_entries_released: int
    n_nonzero_entries_stored: int
    n_umis_released: int
    n_umis_stored: int
    n_records: int
    n_references: int
    n_reference_cells: int
    cells_per_sample: dict[str, int]
    umis_per_sample: dict[str, int]
    conserved_doublets_in_paper: int
    metadata_columns_not_in_records: list[str]
    refused: dict[str, int]

    @model_validator(mode="after")
    def _accounted(self) -> ReleaseLedger:
        if self.n_cells_stored + sum(self.refused.values()) != self.n_cells_released:
            raise ValueError("stored + refused cells must equal released cells")
        if self.n_cells_released != self.paper_cells:
            raise ValueError("the release's cell count is not the paper's")
        if self.n_records != self.n_cells_stored:
            raise ValueError("a record is one cell")
        if self.n_umis_stored != self.n_umis_released:
            raise ValueError("stored UMIs must equal released UMIs")
        if self.n_nonzero_entries_stored != self.n_nonzero_entries_released:
            raise ValueError("stored nonzero entries must equal the released ones")
        return self


# --------------------------------------------------------------------------- #
# Raw mirror
# --------------------------------------------------------------------------- #
def _data_root() -> str:
    from dotenv import load_dotenv

    load_dotenv()
    return os.environ["DATA_ROOT"]


def raw_mirror_dir(data_root: str | None = None) -> Path:
    """``$DATA_ROOT/torchcell-raw/urbonaiteYeastoptimizedSinglecellTranscriptomics2021``."""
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
# Dataset
# --------------------------------------------------------------------------- #
@register_dataset
class DrugTreatmentDropSeqUrbonaite2021Dataset(ExperimentDataset):
    """Urbonaite 2021: one record per released yeastDrop-Seq cell, 844 records."""

    organism = Organism.scerevisiae
    #: Every record is unperturbed BY4741: the treatment is the environment's.
    has_gene_perturbations = False

    def __init__(
        self,
        root: str = DATASET_ROOT_REL,
        io_workers: int = 0,
        transform: Any | None = None,
        pre_transform: Any | None = None,
        **kwargs: Any,
    ) -> None:
        """Build or load the store; features are stored under their released names."""
        super().__init__(root, io_workers, transform, pre_transform, **kwargs)

    @property
    def experiment_class(self) -> type[Experiment]:
        """Experiment schema class produced by this dataset."""
        return DropSeqExpressionExperiment

    @property
    def reference_class(self) -> type[ExperimentReference]:
        """Experiment-reference schema class produced by this dataset."""
        return DropSeqExpressionExperimentReference

    @property
    def raw_file_names(self) -> list[str]:
        """The four raw-mirror files the build reads."""
        return list(RAW_FILES)

    def download(self) -> None:
        """Link the four mirror files, each checked against its pin and the manifest."""
        data_root = _data_root()
        manifest = load_manifest(data_root)
        os.makedirs(self.raw_dir, exist_ok=True)
        for name, relpath in RAW_RELPATHS.items():
            check_manifest_pin(
                relpath, manifest_sha256(manifest, relpath), RAW_FILES[name]
            )
            link_verified(
                raw_mirror_dir(data_root) / relpath,
                osp.join(self.raw_dir, name),
                RAW_FILES[name],
            )
        log.info(
            "Urbonaite 2021 raw files linked into %s (sha256 verified)", self.raw_dir
        )

    @post_process
    def process(self) -> None:
        """Build the 844 single-cell records and the one DMSO reference."""
        verify_raw_files(self.raw_dir, RAW_FILES)
        os.makedirs(self.preprocess_dir, exist_ok=True)
        release = read_release(self.raw_dir)

        environments = {s: condition_environment(c) for s, c in CONDITIONS.items()}
        control_columns = release.columns_of(CONTROL_SAMPLE)
        reference = DropSeqExpressionExperimentReference(
            dataset_name=self.name,
            genome_reference=reference_genome(),
            environment_reference=environments[CONTROL_SAMPLE],
            phenotype_reference=cells_phenotype(release, control_columns),
        )
        pub = publication()
        genotype = wild_type_genotype()
        samples = release.samples

        rows: list[dict[str, str]] = []
        n_entries = 0
        n_umis = 0
        env, interned_env = self._open_write_lmdb(osp.join(self.processed_dir, "lmdb"))
        idx = 0
        with env.begin(write=True) as txn, interned_env.begin(write=True) as itxn:
            for column, barcode in enumerate(release.barcodes):
                phenotype = cells_phenotype(release, [column])
                experiment = DropSeqExpressionExperiment(
                    dataset_name=self.name,
                    genotype=genotype,
                    environment=environments[samples[column]],
                    phenotype=phenotype,
                )
                txn.put(
                    f"{idx}".encode(),
                    self._intern_record(experiment, reference, pub, itxn),
                )
                n_entries += len(phenotype.dropseq_umi_count)
                n_umis += phenotype.total_umis
                rows.append(
                    {
                        "barcode": barcode,
                        "sample": samples[column],
                        "total_umis": str(phenotype.total_umis),
                        "n_detected_features": str(len(phenotype.dropseq_umi_count)),
                        **{
                            name: str(release.metadata[name].iloc[column])
                            for name in ANALYSIS_COLUMNS
                        },
                    }
                )
                idx += 1
        env.close()
        interned_env.close()
        pd.DataFrame(rows).to_csv(
            osp.join(self.preprocess_dir, "data.csv"), index=False
        )
        ledger = ReleaseLedger(
            matrix_sha256=MATRIX_SHA256,
            n_cells_released=len(release.barcodes),
            n_cells_stored=idx,
            paper_cells=PAPER_CELLS,
            n_features_released=len(release.features),
            n_nonzero_entries_released=sum(len(c) for c in release.cells),
            n_nonzero_entries_stored=n_entries,
            n_umis_released=sum(
                release.cell_total(i) for i in range(len(release.cells))
            ),
            n_umis_stored=n_umis,
            n_records=idx,
            n_references=1,
            n_reference_cells=len(control_columns),
            cells_per_sample=dict(Counter(samples)),
            umis_per_sample={
                sample: sum(release.cell_total(i) for i in release.columns_of(sample))
                for sample in CONDITIONS
            },
            conserved_doublets_in_paper=12,
            metadata_columns_not_in_records=list(ANALYSIS_COLUMNS),
            refused={},
        )
        with open(osp.join(self.preprocess_dir, "release_ledger.json"), "w") as handle:
            handle.write(ledger.model_dump_json(indent=2))
        log.info("Wrote %d Urbonaite 2021 single-cell records", idx)

    def preprocess_raw(
        self, df: pd.DataFrame, preprocess: dict[str, Any] | None = None
    ) -> pd.DataFrame:
        """Preprocessing happens inside process() for this dataset."""
        return df

    def create_experiment(self) -> None:
        """Records are assembled inside process()."""
        raise NotImplementedError(
            "DrugTreatmentDropSeqUrbonaite2021Dataset builds its records in process()"
        )


def verify_build(dataset_root: str, data_root: str | None = None) -> Any:
    """L0-L4 report for a built store (``build_dataset_lmdb --verify`` calls this)."""
    from torchcell.verification import runners

    return runners.verify_dropseq_expression_dataset(
        "drug_treatment_dropseq_urbonaite2021",
        data_root or _data_root(),
        abs_root=dataset_root,
    )


def main() -> None:
    """Build/load the dataset and print one record's shape."""
    data_root = _data_root()
    dataset = DrugTreatmentDropSeqUrbonaite2021Dataset(
        root=osp.join(data_root, DATASET_ROOT_REL)
    )
    print(f"len = {len(dataset)}")
    record = dataset[0]
    phenotype = record["experiment"]["phenotype"]
    print(json.dumps({k: phenotype[k] for k in ("cell_barcodes", "total_umis")}))


if __name__ == "__main__":
    main()
