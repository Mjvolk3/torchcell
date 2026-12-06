# torchcell/datasets/scerevisiae/wang2022
# [[torchcell.datasets.scerevisiae.wang2022]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/datasets/scerevisiae/wang2022
# Test file: tests/torchcell/datasets/scerevisiae/test_wang2022.py
"""Wang 2022: Smart-seq2 read counts of single mother cells at three replicative ages.

Wang et al. 2022 (Aging Cell 21:e13712, doi:10.1111/acel.13712; citation key
``wangSinglecellRNAseqReveals2022``) aligned newborn wild-type BY4742 cells on an SD
agar plate, removed their daughters by microdissection, and lifted single mother cells
2, 16 and 36 h after birth into lysis buffer for a Smart-seq2 library each.

RELEASE. Two files carry the per-cell data, and they are one measurement twice.

- Table S1 (``ACEL-21-e13712-s003.xlsx``, PMC Article Datasets bucket). ``Sheet1``,
  "Summary of scRNA-seq Data": 136 sequenced cells, each with its group, its read
  totals (ERCC and cell, ERCC only, cell only), its ERCC ratio, its number of genes
  detected and its generation at the time of isolation; 11 of them are labeled
  ``Filtered``. ``Sheet2``, "Raw Read Counts Matrix_Filtered": integer read counts of
  6,592 genes in the 125 cells that passed the authors' filter.
- GEO GSE210032 (``GSE210032_Log2NormCounts_1W-A37B43C45_H2_NoERCC_CSV.csv.gz``):
  5,997 of those genes in the same 125 cells, as ``log2(count / size factor + 1)``.
  The paper says only "presented in the log space (log NormCounts)"; the plus one and
  the per-cell size factor are measured here, not quoted: with one size factor per
  cell every one of the 749,625 values is reproduced from Table S1 to 1e-6, which the
  build re-checks (a shifted row or column in either file fails it).

RECORD. One ``SingleCellReadCountExperiment`` per released cell, 125 records. The
phenotype stores the cell's 6,592 raw read counts (zeros included), its 5,997 released
log2 normalized values, and its Sheet1 totals. The genotype has no perturbation: the
strain is the wild-type background, stated on the reference genome. The environment is
the SD agar plate, ``duration_hours`` the cell's age at isolation (2, 16 or 36 h after
birth) and ``duration_generations`` its own "Generation at the Time of Isolation". The
one reference is the 2 h group: the 37 young cells' counts summed.

NOT STORED, each stated in the build ledger.

- The 11 ``Filtered`` cells of Sheet1 (A24, B26, B36, B41, B44, B46, B49, C2, C4, C10,
  C31): the authors removed them ("Sequenced single yeast aging cells were removed
  from the analysis if ...") and released no per-gene value for them, so there is no
  expression record to store. They are GEO samples too (the series lists all 136
  sequenced cells, raw reads in SRA); their Sheet1 rows are counted in the ledger.
- Sheet1's "Raw Read Counts_Cell only" and "ERCC_Ratio": both follow exactly from the
  two stored totals (cell = total - ERCC; ratio = ERCC / total), which the build
  checks on every row.
- The slow and fast subgroup label (``16hr/S``, ``16hr/F``, ``36hr/S``, ``36hr/F``):
  the authors' split of a group at its mean generation, an analysis label whose input
  (the generation) is stored; it is kept in ``preprocess/data.csv``.
- The GEO sample accession of each cell is kept in ``preprocess/data.csv``.

SOURCE CONTRADICTION. Every GEO sample title reads "BY4741, WT" while the same
sample's ``strain`` characteristic, its source name, its growth protocol and the paper
say BY4742. The records state BY4742 (four statements against one) and the ledger
counts the 136 titles.

Identifiers are stored as released (``Geneid``); nothing is resolved against an
annotation at load time.
"""

from __future__ import annotations

import csv
import gzip
import logging
import math
import os
import os.path as osp
import re
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd
from openpyxl import load_workbook
from pydantic import BaseModel, ConfigDict, model_validator

from torchcell.data import (
    ExperimentDataset,
    Organism,
    check_manifest_pin,
    link_verified,
    post_process,
    verify_raw_files,
    write_verified,
)
from torchcell.datamodels.schema import (
    Environment,
    EukaryoticStrainBackground,
    Experiment,
    ExperimentReference,
    Genotype,
    Media,
    Publication,
    SingleCellReadCountExperiment,
    SingleCellReadCountExperimentReference,
    SingleCellReadCountPhenotype,
    StrainReferenceGenome,
)
from torchcell.datamodels.strain_background import BRACHMANN_1998, standard_background
from torchcell.datasets.dataset_registry import register_dataset
from torchcell.literature import retrieve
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

# --------------------------------------------------------------------------- #
# Provenance anchors
# --------------------------------------------------------------------------- #
CITATION_KEY = "wangSinglecellRNAseqReveals2022"
PAPER_DOI = "10.1111/acel.13712"
GEO_ACCESSION = "GSE210032"
RAW_DIR_REL = f"torchcell-raw/{CITATION_KEY}"

PAPER_MD = "paper.md"
PAPER_MD_SHA256 = "4f48abac6b64e89fab04acf3d0a8e6a245a8188955127510cd9d9c2ea0418074"

#: Table S1: the per-cell summary and the raw read-count matrix.
TABLE_S1_NAME = "ACEL-21-e13712-s003.xlsx"
TABLE_S1_REL = f"data/{TABLE_S1_NAME}"
TABLE_S1_SHA256 = "472bad3c81856401da848e279905f3cec32a737f642c2e70b3fe3db1bb46393e"
PMC_KEY = f"PMC9649600.1/{TABLE_S1_NAME}"

#: GEO series supplementary file: log2 normalized counts.
GEO_NAME = "GSE210032_Log2NormCounts_1W-A37B43C45_H2_NoERCC_CSV.csv.gz"
GEO_REL = f"data/{GEO_NAME}"
GEO_SHA256 = "4fca62fc90e02eff7012915c62a29aae02be787bb8fb43beef15697319e53651"

#: GEO series matrix: the per-sample characteristics.
SERIES_NAME = "GSE210032_series_matrix.txt.gz"
SERIES_REL = f"data/{SERIES_NAME}"
SERIES_SHA256 = "d0a05e1490ecd59039ff9fd58327904dcf3614c46e1c441a24174a90923f74ba"

RAW_FILES: dict[str, str] = {
    TABLE_S1_NAME: TABLE_S1_SHA256,
    GEO_NAME: GEO_SHA256,
    SERIES_NAME: SERIES_SHA256,
}
RAW_RELPATHS: dict[str, str] = {
    TABLE_S1_NAME: TABLE_S1_REL,
    GEO_NAME: GEO_REL,
    SERIES_NAME: SERIES_REL,
}

STRAIN = "BY4742"
SUMMARY_SHEET = "Sheet1"
COUNTS_SHEET = "Sheet2"
SUMMARY_HEADER = (
    "Sample_ID",
    "Group/Sub-Group",
    "Raw Read Counts_(ERCC&Cell)",
    "Raw Read Counts_ERCC only",
    "Raw Read Counts_Cell only",
    "ERCC_Ratio",
    "Number of Genes Detected",
    "Generation at the Time of Isolation",
)
FILTERED_LABEL = "Filtered"
#: Sheet1 group label -> hours after birth at isolation.
GROUP_HOURS: dict[str, float] = {
    "2hr": 2.0,
    "16hr/F": 16.0,
    "16hr/S": 16.0,
    "36hr/F": 36.0,
    "36hr/S": 36.0,
}
#: The group whose summed cells are the reference: the young (2 h) cells.
REFERENCE_GROUP = "2hr"
#: GEO ``time`` characteristic -> hours.
GEO_TIME_HOURS: dict[str, float] = {"2 hour": 2.0, "16 hour": 16.0, "36 hour": 36.0}
#: |log2(count / size factor + 1) - released value| allowed; the file prints 9 decimals.
NORMALIZATION_TOLERANCE = 1e-6


def _sv(
    value: object,
    quote: str,
    *,
    uri: str = PAPER_MD,
    sha: str = PAPER_MD_SHA256,
    page: str | None = None,
    note: str | None = None,
) -> SourcedValue:
    """A SourcedValue pinned to a mirrored Wang 2022 artifact (quote + sha256)."""
    return SourcedValue(
        value=value,
        provenance=Provenance(
            source_uri=uri, citation_key=CITATION_KEY, sha256=sha, page=page
        ),
        quote=quote,
        note=note,
    )


# --------------------------------------------------------------------------- #
# Verbatim quotes (paper.md is MinerU OCR; the thin space is the OCR's)
# --------------------------------------------------------------------------- #
STRAIN_QUOTE = "WT BY4742 background was used in scRNAseq during aging."
MEDIA_QUOTE = (
    "For scRNA-seq during aging and replicative lifespan assay of FIT3Δ, the cells "
    "were grown on SD solid agar plates."
)
PLATE_QUOTE = (
    "We first inoculated WT yeast cells onto a solid agar plate with SD media for "
    "overnight"
)
AGE_ZERO_QUOTE = (
    "After one and a half hours, we dissected and discarded mother cells, retaining "
    "daughter cells as our initial age 0 cells."
)
TIME_POINTS_QUOTE = (
    "Then at 3 time points (2, 16 and 36 h after birth), single yeast aging cells "
    "from the plate were manually dissected"
)
SMART_SEQ_QUOTE = (
    "After collecting all the single yeast aging cells, we performed scRNA-seq based "
    "on Smart-seq2 (Picelli et al., 2014) with fine optimization."
)
COUNTS_QUOTE = "Final read counts mapped to genes were extracted using FeatureCounts."
MAPPING_QUOTE = (
    "Paired-end reads were mapped to the S288c Saccharomyces cerevisiae genome R64 "
    "version"
)
FILTER_QUOTE = (
    "Sequenced single yeast aging cells were removed from the analysis if they have "
    "<1000 genes detected and 40,000 total mapped reads per cell, or if the "
    "proportion of ERCC spike-ins to total-mapped reads was >0.74."
)
NORMALIZATION_QUOTE = (
    "Then these size factors were applied for normalizing different cells and finally "
    "the gene expression values are presented in the log space (log NormCounts)."
)
GENERATION_QUOTE = (
    "The time points of isolation and number of generations at that time were "
    "precisely recorded for each cell (Table S1)."
)
COLLECTED_QUOTE = (
    "In total, we collected 136 single yeast cells with precise age for sequencing."
)
RETAINED_QUOTE = (
    "we finally retained scRNA-seq data of 125 cells composed of 37, 43, and 45 single "
    "cells in the 2-h (young), 16-h (early age), and 36-h (late age) age groups"
)
SUBGROUP_QUOTE = (
    "the 16- and 36-h age groups were thus split by their respective mean generation "
    "into slow-dividing (16-h/S, 36-h/S) and fast-dividing (16-h/F, 36-h/F) age "
    "subgroups"
)
GEO_QUOTE = (
    "scRNA-seq data generated in this study has been uploaded to Gene Expression "
    "Omnibus under accession number GSE210032."
)
PAPER_QUOTES: tuple[str, ...] = (
    STRAIN_QUOTE,
    MEDIA_QUOTE,
    PLATE_QUOTE,
    AGE_ZERO_QUOTE,
    TIME_POINTS_QUOTE,
    SMART_SEQ_QUOTE,
    COUNTS_QUOTE,
    MAPPING_QUOTE,
    FILTER_QUOTE,
    NORMALIZATION_QUOTE,
    GENERATION_QUOTE,
    COLLECTED_QUOTE,
    RETAINED_QUOTE,
    SUBGROUP_QUOTE,
    GEO_QUOTE,
)
#: Table S1's ``Legend`` sheet names its two sheets with these cells.
SUMMARY_LEGEND = "Summary of scRNA-seq Data"
COUNTS_LEGEND = "Raw Read Counts Matrix_Filtered"


# --------------------------------------------------------------------------- #
# Strain, medium, environment
# --------------------------------------------------------------------------- #
_BACKGROUND_NOTE = (
    f"the paper names the strain ('{STRAIN_QUOTE}') and states no genotype; the "
    "BY4742 alleles are Brachmann 1998's, not yet mirrored"
)


def by4742_background() -> EukaryoticStrainBackground:
    """Wild-type BY4742, its alleles pending a mirrored Brachmann 1998."""
    return standard_background(
        STRAIN, resolve_with=BRACHMANN_1998, note=_BACKGROUND_NOTE
    )


def reference_genome() -> StrainReferenceGenome:
    """BY4742 on the S288C R64 coordinate system the reads were mapped to."""
    return StrainReferenceGenome(
        species="Saccharomyces cerevisiae",
        strain=STRAIN,
        ploidy="haploid",
        background=by4742_background(),
        assembly_set=SGD_S288C_R64,
        assembly_accession=SGD_S288C_R64_GENBANK_ACCESSION,
    )


def sd_agar() -> Media:
    """The SD agar plate as the paper names it; no recipe is printed, so none is set.

    BY4742 is auxotrophic, so the plate carried supplements the paper does not list;
    the library's minimal ``SD`` recipe would therefore be a guess and is not used.
    """
    return Media(
        name="SD solid agar",
        state="solid",
        is_synthetic=True,
        base_medium="SD",
        components=[],
        provenance=[
            _sv("SD solid agar plates", MEDIA_QUOTE, page="4.1 Yeast strains"),
            _sv("solid agar plate with SD media", PLATE_QUOTE, page="4.3"),
        ],
    )


def _environment_gaps() -> list[ProvenanceGap]:
    looked_in = Provenance(
        source_uri=PAPER_MD, citation_key=CITATION_KEY, sha256=PAPER_MD_SHA256
    )
    return [
        ProvenanceGap(
            field="temperature",
            reason=ProvenanceGapReason.not_reported_by_primary,
            looked_in=looked_in,
            note="section 4.3 states no incubation temperature for the dissection "
            "plate; 30°C is stated only for the liquid culture of the imaging "
            "experiment and for a lysis step",
        ),
        ProvenanceGap(
            field="aerobicity",
            reason=ProvenanceGapReason.not_reported_by_primary,
            looked_in=looked_in,
            note="no oxygen regime is stated for the agar plate",
        ),
    ]


def cell_environment(hours: float, generation: int) -> Environment:
    """The SD plate, the cell's age in hours and its generation at isolation."""
    return Environment(
        media=sd_agar(),
        temperature=None,
        aerobicity=None,
        duration_hours=hours,
        duration_generations=float(generation),
        provenance_gaps=_environment_gaps(),
    )


def publication() -> Publication:
    """The Aging Cell paper."""
    return Publication(doi=PAPER_DOI, doi_url=f"https://doi.org/{PAPER_DOI}")


# --------------------------------------------------------------------------- #
# The release
# --------------------------------------------------------------------------- #
class ReleaseShapeError(ValueError):
    """A released file does not have the shape, or the agreement, the loader pins."""


class CellSummary(BaseModel):
    """One row of Table S1 ``Sheet1``."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    cell: str
    group: str
    total_reads: int
    spike_in_reads: int
    n_genes_detected: int
    generation: int

    @property
    def is_filtered(self) -> bool:
        """The authors removed this cell; no per-gene value is released for it."""
        return self.group == FILTERED_LABEL

    @property
    def hours(self) -> float:
        """Hours after birth at isolation."""
        return GROUP_HOURS[self.group]


class GeoSample(BaseModel):
    """One GEO sample of the series matrix."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    cell: str
    accession: str
    title: str
    strain: str
    hours: float


def _sheet_rows(path: str | Path, sheet: str) -> list[tuple[Any, ...]]:
    workbook = load_workbook(path, read_only=True, data_only=True)
    if sheet not in workbook.sheetnames:
        raise ReleaseShapeError(f"Table S1 has no sheet {sheet!r}")
    rows = [tuple(row) for row in workbook[sheet].iter_rows(values_only=True)]
    workbook.close()
    return rows


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def read_cell_summary(path: str | Path) -> list[CellSummary]:
    """Table S1 ``Sheet1``: every sequenced cell, the filtered ones included."""
    rows = _sheet_rows(path, SUMMARY_SHEET)
    if tuple(rows[0]) != SUMMARY_HEADER:
        raise ReleaseShapeError(f"Sheet1 header is {rows[0]}, not {SUMMARY_HEADER}")
    cells: list[CellSummary] = []
    for number, row in enumerate(rows[1:], start=2):
        cell, group, total, spike, cell_only, ratio, detected, generation = row
        if group != FILTERED_LABEL and group not in GROUP_HOURS:
            raise ReleaseShapeError(f"Sheet1 row {number}: unknown group {group!r}")
        if not all(_is_int(v) for v in (total, spike, cell_only, detected, generation)):
            raise ReleaseShapeError(f"Sheet1 row {number}: a count is not an integer")
        if total != spike + cell_only:
            raise ReleaseShapeError(
                f"Sheet1 row {number}: {total} is not ERCC {spike} + cell {cell_only}"
            )
        if not math.isclose(ratio, spike / total, rel_tol=0.0, abs_tol=1e-12):
            raise ReleaseShapeError(
                f"Sheet1 row {number}: ERCC_Ratio {ratio} is not {spike}/{total}"
            )
        cells.append(
            CellSummary(
                cell=str(cell),
                group=group,
                total_reads=total,
                spike_in_reads=spike,
                n_genes_detected=detected,
                generation=generation,
            )
        )
    if len({c.cell for c in cells}) != len(cells):
        raise ReleaseShapeError("Sheet1 repeats a Sample_ID")
    return cells


def read_count_matrix(
    path: str | Path,
) -> tuple[list[str], list[str], npt.NDArray[np.int64]]:
    """Table S1 ``Sheet2``: ``(cells, genes, counts[gene, cell])``, integer counts."""
    rows = _sheet_rows(path, COUNTS_SHEET)
    if rows[0][0] != "Geneid":
        raise ReleaseShapeError(f"Sheet2 first header cell is {rows[0][0]!r}")
    cells = [str(c) for c in rows[0][1:]]
    genes = [str(row[0]) for row in rows[1:]]
    for row in rows[1:]:
        if len(row) != len(cells) + 1 or not all(_is_int(v) for v in row[1:]):
            raise ReleaseShapeError(f"Sheet2 row {row[0]}: not {len(cells)} integers")
        if min(row[1:]) < 0:
            raise ReleaseShapeError(f"Sheet2 row {row[0]}: a negative count")
    if len(set(genes)) != len(genes) or len(set(cells)) != len(cells):
        raise ReleaseShapeError("Sheet2 repeats a gene or a cell")
    counts = np.array([row[1:] for row in rows[1:]], dtype=np.int64)
    return cells, genes, counts


def read_normalized_matrix(
    path: str | Path,
) -> tuple[list[str], list[str], npt.NDArray[np.float64]]:
    """The GEO file: ``(cells, genes, values[gene, cell])``, log2 normalized counts."""
    with gzip.open(path, "rt", newline="") as handle:
        rows = list(csv.reader(handle))
    if rows[0][0] != "Geneid":
        raise ReleaseShapeError(f"GEO matrix first header cell is {rows[0][0]!r}")
    cells = rows[0][1:]
    genes = [row[0] for row in rows[1:]]
    if any(len(row) != len(cells) + 1 for row in rows[1:]):
        raise ReleaseShapeError("GEO matrix has a ragged row")
    if len(set(genes)) != len(genes) or len(set(cells)) != len(cells):
        raise ReleaseShapeError("GEO matrix repeats a gene or a cell")
    values = np.array([row[1:] for row in rows[1:]], dtype=np.float64)
    if not np.isfinite(values).all():
        raise ReleaseShapeError("GEO matrix holds a non-finite value")
    return cells, genes, values


_TITLE = re.compile(
    r"^sc_(?P<cell>[A-C]\d+): (?P<strain>\S+), WT, (?P<hours>\d+)-hour$"
)


def _series_line(lines: list[str], prefix: str) -> list[str]:
    matches = [line for line in lines if line.startswith(prefix + "\t")]
    if len(matches) != 1:
        raise ReleaseShapeError(f"series matrix has {len(matches)} {prefix} lines")
    return [cell.strip('"') for cell in matches[0].rstrip("\n").split("\t")[1:]]


def read_series_matrix(path: str | Path) -> list[GeoSample]:
    """The GEO series matrix: one sample per cell, its accession, strain and time."""
    with gzip.open(path, "rt") as handle:
        lines = handle.readlines()
    titles = _series_line(lines, "!Sample_title")
    accessions = _series_line(lines, "!Sample_geo_accession")
    characteristics = [
        [cell.strip('"') for cell in line.rstrip("\n").split("\t")[1:]]
        for line in lines
        if line.startswith("!Sample_characteristics_ch1\t")
    ]
    fields: dict[str, list[str]] = {}
    for row in characteristics:
        keys = {value.split(": ", 1)[0] for value in row}
        if len(keys) != 1:
            raise ReleaseShapeError(f"a characteristics row mixes keys {sorted(keys)}")
        fields[keys.pop()] = [value.split(": ", 1)[1] for value in row]
    if not {"strain", "time"} <= set(fields):
        raise ReleaseShapeError(
            f"series matrix characteristics are {sorted(fields)}; strain and time "
            "are needed"
        )
    samples: list[GeoSample] = []
    for title, accession, strain, time in zip(
        titles, accessions, fields["strain"], fields["time"], strict=True
    ):
        match = _TITLE.match(title)
        if match is None:
            raise ReleaseShapeError(f"sample title {title!r} is not the sc_<cell> form")
        if time not in GEO_TIME_HOURS:
            raise ReleaseShapeError(f"{accession}: unknown time {time!r}")
        if float(match["hours"]) != GEO_TIME_HOURS[time]:
            raise ReleaseShapeError(f"{accession}: title {title!r} and time {time!r}")
        samples.append(
            GeoSample(
                cell=match["cell"],
                accession=accession,
                title=title,
                strain=strain,
                hours=GEO_TIME_HOURS[time],
            )
        )
    if len({s.cell for s in samples}) != len(samples):
        raise ReleaseShapeError("series matrix repeats a cell")
    return samples


def size_factors(
    counts: npt.NDArray[np.int64],
    values: npt.NDArray[np.float64],
    tolerance: float = NORMALIZATION_TOLERANCE,
) -> list[float]:
    """Per-cell size factor under which ``values == log2(counts / factor + 1)``.

    ``counts`` and ``values`` are aligned ``[gene, cell]``. The factor is the median of
    ``count / (2**value - 1)`` over the cell's nonzero values; every value must then be
    reproduced within ``tolerance`` and a zero count must carry a zero value. A cell
    that fails raises, so a row or column shifted between the two files cannot pass.
    """
    factors: list[float] = []
    for column in range(counts.shape[1]):
        k = counts[:, column].astype(np.float64)
        v = values[:, column]
        nonzero = v > 0
        if not nonzero.any() or (k[nonzero] <= 0).any():
            raise ReleaseShapeError(
                f"cell column {column}: a positive normalized value on a zero count"
            )
        factor = float(np.median(k[nonzero] / (np.exp2(v[nonzero]) - 1.0)))
        worst = float(np.abs(np.log2(k / factor + 1.0) - v).max())
        if worst > tolerance:
            raise ReleaseShapeError(
                f"cell column {column}: the GEO values are not log2(count / "
                f"{factor:.6g} + 1) of Table S1 (worst difference {worst:.3g})"
            )
        factors.append(factor)
    return factors


# --------------------------------------------------------------------------- #
# Phenotypes
# --------------------------------------------------------------------------- #
def _gap(field: str, note: str) -> ProvenanceGap:
    return ProvenanceGap(
        field=field,
        reason=ProvenanceGapReason.not_released_by_primary,
        looked_in=Provenance(
            source_uri=TABLE_S1_REL, citation_key=CITATION_KEY, sha256=TABLE_S1_SHA256
        ),
        note=note,
    )


def cell_phenotype(
    summary: CellSummary,
    genes: list[str],
    counts: npt.NDArray[np.int64],
    normalized_genes: list[str],
    normalized: npt.NDArray[np.float64],
) -> SingleCellReadCountPhenotype:
    """One cell: its raw counts, its released log2 values and its Sheet1 totals."""
    return SingleCellReadCountPhenotype(
        read_count={gene: int(n) for gene, n in zip(genes, counts, strict=True)},
        log2_normalized_count={
            gene: float(v) for gene, v in zip(normalized_genes, normalized, strict=True)
        },
        n_cells=1,
        total_reads=summary.total_reads,
        spike_in_reads=summary.spike_in_reads,
        n_genes_detected=summary.n_genes_detected,
        replicate_id=summary.cell,
    )


def group_phenotype(
    summaries: list[CellSummary], genes: list[str], counts: npt.NDArray[np.int64]
) -> SingleCellReadCountPhenotype:
    """A group of cells summed: the reference. ``counts`` is ``[gene, cell]``."""
    return SingleCellReadCountPhenotype(
        read_count={
            gene: int(n) for gene, n in zip(genes, counts.sum(axis=1), strict=True)
        },
        log2_normalized_count=None,
        n_cells=len(summaries),
        total_reads=sum(s.total_reads for s in summaries),
        spike_in_reads=sum(s.spike_in_reads for s in summaries),
        n_genes_detected=None,
        replicate_id=None,
        provenance_gaps=[
            _gap(
                "log2_normalized_count",
                "the release normalizes each cell; a sum over cells has no released "
                "normalized value",
            ),
            _gap(
                "n_genes_detected",
                "Sheet1 counts detected genes per cell; a sum over cells has no "
                "released count",
            ),
        ],
    )


# --------------------------------------------------------------------------- #
# Accounting
# --------------------------------------------------------------------------- #
class ReleaseLedger(BaseModel):
    """What the release holds and what the store keeps, count by count."""

    model_config = ConfigDict(extra="forbid")

    table_s1_sha256: str
    geo_matrix_sha256: str
    series_matrix_sha256: str
    n_summary_rows: int
    n_filtered_cells: int
    filtered_cells: list[str]
    n_cells_released: int
    n_records: int
    n_references: int
    n_features: int
    n_normalized_features: int
    n_features_without_normalized_value: int
    n_read_count_values: int
    n_normalized_values: int
    n_reads_stored: int
    cells_per_group: dict[str, int]
    records_per_hours: dict[str, int]
    generations_per_group: dict[str, list[int]]
    n_geo_samples: int
    n_geo_titles_naming_another_strain: int
    size_factor_min: float
    size_factor_max: float

    @model_validator(mode="after")
    def _accounted(self) -> ReleaseLedger:
        if self.n_summary_rows != self.n_cells_released + self.n_filtered_cells:
            raise ValueError("summary rows are not released cells plus filtered cells")
        if len(self.filtered_cells) != self.n_filtered_cells:
            raise ValueError("filtered_cells does not list n_filtered_cells cells")
        if self.n_records != self.n_cells_released:
            raise ValueError("a released cell has no record")
        if sum(self.cells_per_group.values()) != self.n_cells_released:
            raise ValueError("cells_per_group does not sum to the released cells")
        if sum(self.records_per_hours.values()) != self.n_records:
            raise ValueError("records_per_hours does not sum to the records")
        if self.n_read_count_values != self.n_features * self.n_records:
            raise ValueError("read-count values are not features times records")
        if self.n_normalized_values != self.n_normalized_features * self.n_records:
            raise ValueError("normalized values are not features times records")
        if (
            self.n_features
            != self.n_normalized_features + self.n_features_without_normalized_value
        ):
            raise ValueError("the features do not partition by normalized value")
        if self.n_geo_samples != self.n_summary_rows:
            raise ValueError("GEO samples are not the sequenced cells")
        return self


# --------------------------------------------------------------------------- #
# Raw mirror
# --------------------------------------------------------------------------- #
def _data_root() -> str:
    from dotenv import load_dotenv

    load_dotenv()
    return os.environ["DATA_ROOT"]


def raw_mirror_dir(data_root: str | None = None) -> Path:
    """``$DATA_ROOT/torchcell-raw/wangSinglecellRNAseqReveals2022``."""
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


def deposit_table_s1(*, retrieved_at: str, data_root: str | None = None) -> Path:
    """Fetch Table S1 from the PMC Article Datasets bucket into the raw mirror.

    The two GEO files were mirrored when the candidate was gated; Table S1 is the
    paper's own supplementary table (the raw counts and each cell's generation) and
    is added here with its retrieval record. The bytes must hash to the loader's pin
    before anything is written, and a manifest that already lists the file is left
    as it is.
    """
    root = raw_mirror_dir(data_root)
    manifest = load_manifest(data_root)
    if any(record.path == TABLE_S1_REL for record in manifest.files):
        return root / TABLE_S1_REL
    url = retrieve.pmc_cloud_url(PMC_KEY)
    data = retrieve.pmc_cloud_object(PMC_KEY)
    dest = root / TABLE_S1_REL
    dest.parent.mkdir(parents=True, exist_ok=True)
    write_verified(data, dest, TABLE_S1_SHA256, url)
    manifest.files.append(
        ArtifactRecord(
            path=TABLE_S1_REL,
            role=ROLE_RAW_DATA,
            bytes=len(data),
            sha256=TABLE_S1_SHA256,
            source=url,
            original_filename=TABLE_S1_NAME,
            retrieval=RetrievalRecord(
                method=RetrievalMethod.pmc_cloud,
                source_url=url,
                retriever="torchcell.literature.retrieve.pmc_cloud_object",
                params={"key": PMC_KEY},
                sha256=TABLE_S1_SHA256,
                retrieved_at=retrieved_at,
            ),
        )
    )
    manifest.si_data_sources.append(url)
    manifest.si_expected.append(
        "Table S1 (per-cell summary and raw read counts matrix)"
    )
    (root / "manifest.json").write_text(manifest.model_dump_json(indent=2))
    return dest


# --------------------------------------------------------------------------- #
# Dataset
# --------------------------------------------------------------------------- #
@register_dataset
class AgingSingleCellWang2022Dataset(ExperimentDataset):
    """Wang 2022: one record per released single cell, 125 records."""

    organism = Organism.scerevisiae
    #: Every record is the unperturbed wild type, so the gene set is empty by design.
    has_gene_perturbations = False

    def __init__(
        self,
        root: str = "data/torchcell/aging_single_cell_wang2022",
        io_workers: int = 0,
        transform: Any | None = None,
        pre_transform: Any | None = None,
        **kwargs: Any,
    ) -> None:
        """Build or load the store."""
        super().__init__(root, io_workers, transform, pre_transform, **kwargs)

    @property
    def experiment_class(self) -> type[Experiment]:
        """Experiment schema class produced by this dataset."""
        return SingleCellReadCountExperiment

    @property
    def reference_class(self) -> type[ExperimentReference]:
        """Experiment-reference schema class produced by this dataset."""
        return SingleCellReadCountExperimentReference

    @property
    def raw_file_names(self) -> list[str]:
        """The three raw-mirror files the build reads."""
        return list(RAW_FILES)

    def download(self) -> None:
        """Link the three mirror files, each checked against its pin and the manifest."""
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
        log.info("Wang 2022 raw files linked into %s (sha256 verified)", self.raw_dir)

    @post_process
    def process(self) -> None:
        """Build the 125 single-cell records and the one 2 h reference."""
        verify_raw_files(self.raw_dir, RAW_FILES)
        os.makedirs(self.preprocess_dir, exist_ok=True)
        raw = Path(self.raw_dir)

        summaries = read_cell_summary(raw / TABLE_S1_NAME)
        cells, genes, counts = read_count_matrix(raw / TABLE_S1_NAME)
        geo_cells, geo_genes, values = read_normalized_matrix(raw / GEO_NAME)
        samples = {s.cell: s for s in read_series_matrix(raw / SERIES_NAME)}

        by_cell = {s.cell: s for s in summaries}
        kept = [s.cell for s in summaries if not s.is_filtered]
        if set(cells) != set(kept):
            raise ReleaseShapeError(
                "Sheet2's cells are not Sheet1's unfiltered cells: "
                f"{sorted(set(cells) ^ set(kept))}"
            )
        if geo_cells != cells:
            raise ReleaseShapeError("the GEO matrix and Sheet2 order cells differently")
        if set(samples) != set(by_cell):
            raise ReleaseShapeError(
                "the series matrix samples are not Sheet1's sequenced cells: "
                f"{sorted(set(samples) ^ set(by_cell))}"
            )
        strains = {s.strain for s in samples.values()}
        if strains != {STRAIN}:
            raise ReleaseShapeError(
                f"the series matrix strain characteristic is {sorted(strains)}, "
                f"not {STRAIN}"
            )
        row_of = {gene: i for i, gene in enumerate(genes)}
        unknown = [gene for gene in geo_genes if gene not in row_of]
        if unknown:
            raise ReleaseShapeError(
                f"{len(unknown)} GEO genes are not in Sheet2, e.g. {unknown[:3]}"
            )
        for cell in cells:
            if samples[cell].hours != by_cell[cell].hours:
                raise ReleaseShapeError(
                    f"{cell}: GEO time {samples[cell].hours} h, Table S1 group "
                    f"{by_cell[cell].group}"
                )
        geo_rows = np.array([row_of[gene] for gene in geo_genes])
        factors = size_factors(counts[geo_rows], values)

        reference_columns = [
            i for i, cell in enumerate(cells) if by_cell[cell].group == REFERENCE_GROUP
        ]
        reference_cells = [by_cell[cells[i]] for i in reference_columns]
        reference_generations = {s.generation for s in reference_cells}
        if len(reference_generations) != 1:
            raise ReleaseShapeError(
                f"the {REFERENCE_GROUP} cells span generations "
                f"{sorted(reference_generations)}; the reference needs one"
            )
        reference = SingleCellReadCountExperimentReference(
            dataset_name=self.name,
            genome_reference=reference_genome(),
            environment_reference=cell_environment(
                GROUP_HOURS[REFERENCE_GROUP], reference_generations.pop()
            ),
            phenotype_reference=group_phenotype(
                reference_cells, genes, counts[:, reference_columns]
            ),
        )

        pub = publication()
        rows: list[dict[str, str]] = []
        env, interned_env = self._open_write_lmdb(osp.join(self.processed_dir, "lmdb"))
        with env.begin(write=True) as txn, interned_env.begin(write=True) as itxn:
            for column, cell in enumerate(cells):
                summary = by_cell[cell]
                experiment = SingleCellReadCountExperiment(
                    dataset_name=self.name,
                    genotype=Genotype(perturbations=[]),
                    environment=cell_environment(summary.hours, summary.generation),
                    phenotype=cell_phenotype(
                        summary, genes, counts[:, column], geo_genes, values[:, column]
                    ),
                )
                txn.put(
                    f"{column}".encode(),
                    self._intern_record(experiment, reference, pub, itxn),
                )
                rows.append(
                    {
                        "cell": cell,
                        "group": summary.group,
                        "hours": str(summary.hours),
                        "generation": str(summary.generation),
                        "geo_accession": samples[cell].accession,
                        "size_factor": repr(factors[column]),
                    }
                )
        env.close()
        interned_env.close()
        pd.DataFrame(rows).to_csv(
            osp.join(self.preprocess_dir, "data.csv"), index=False
        )

        released = [by_cell[cell] for cell in cells]
        generations: dict[str, set[int]] = {}
        for summary in released:
            generations.setdefault(summary.group, set()).add(summary.generation)
        ledger = ReleaseLedger(
            table_s1_sha256=TABLE_S1_SHA256,
            geo_matrix_sha256=GEO_SHA256,
            series_matrix_sha256=SERIES_SHA256,
            n_summary_rows=len(summaries),
            n_filtered_cells=sum(s.is_filtered for s in summaries),
            filtered_cells=[s.cell for s in summaries if s.is_filtered],
            n_cells_released=len(cells),
            n_records=len(rows),
            n_references=1,
            n_features=len(genes),
            n_normalized_features=len(geo_genes),
            n_features_without_normalized_value=len(genes) - len(geo_genes),
            n_read_count_values=int(counts.size),
            n_normalized_values=int(values.size),
            n_reads_stored=int(counts.sum()),
            cells_per_group=dict(Counter(s.group for s in released)),
            records_per_hours=dict(Counter(f"{s.hours:g}" for s in released)),
            generations_per_group={g: sorted(v) for g, v in generations.items()},
            n_geo_samples=len(samples),
            n_geo_titles_naming_another_strain=sum(
                f" {STRAIN}," not in s.title for s in samples.values()
            ),
            size_factor_min=min(factors),
            size_factor_max=max(factors),
        )
        Path(self.preprocess_dir, "release_ledger.json").write_text(
            ledger.model_dump_json(indent=2)
        )
        log.info("Wrote %d Wang 2022 records", len(rows))

    def preprocess_raw(
        self, df: pd.DataFrame, preprocess: dict[str, Any] | None = None
    ) -> pd.DataFrame:
        """Preprocessing happens inside process() for this dataset."""
        return df

    def create_experiment(self) -> None:
        """Records are assembled inside process()."""
        raise NotImplementedError(
            "AgingSingleCellWang2022Dataset builds its records in process()"
        )


def verify_build(dataset_root: str, data_root: str | None = None) -> Any:
    """L0-L4 report for a built store (``build_dataset_lmdb --verify`` calls this)."""
    from torchcell.verification import runners

    return runners.verify_single_cell_read_count_dataset(
        "aging_single_cell_wang2022", data_root or _data_root(), abs_root=dataset_root
    )


if __name__ == "__main__":
    dataset = AgingSingleCellWang2022Dataset()
    print(len(dataset))
