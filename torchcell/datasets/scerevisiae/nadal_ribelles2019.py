# torchcell/datasets/scerevisiae/nadal_ribelles2019
# [[torchcell.datasets.scerevisiae.nadal_ribelles2019]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/datasets/scerevisiae/nadal_ribelles2019
# Test file: tests/torchcell/datasets/scerevisiae/test_nadal_ribelles2019.py
"""Nadal-Ribelles 2019: yscRNA-seq of 175 wild-type single cells of two strains.

Nadal-Ribelles et al. 2019 (Nat. Microbiol. 4:683, doi:10.1038/s41564-018-0346-9;
citation key ``nadal-ribellesSensitiveHighthroughputSinglecell2019``) index-sorted
single cells of BY4741 and of the clinical isolate YJM789 from exponential YPD cultures
into 96-well plates and profiled each with yscRNA-seq (template-switching 5' UMI
libraries with 5,000 ERCC molecules per well).

RELEASE. GEO GSE122392, two supplementary tables ("Table for normalized express value
per gene per cell"): ``GSE122392_normExpression_YPD_NatMicro.tab.gz`` (BY4741: 7,272
feature rows x 127 cell columns, 923,544 values) and
``GSE122392_normExpression_YJM_NatMicro.tab.gz`` (YJM789: 7,272 x 48, 349,056 values).
Both tables list the same 7,272 features in the same order: two name columns
(``geneName``, ``comGeneName``) and one column per cell, headed by the cell's sample
title (``iH12``). The series matrix names the 175 samples, each with its strain, its
medium and the table it is a column of; the loader checks the tables against it.

RECORD. One ``SingleCellNormalizedExpressionExperiment`` per released cell column, 175
records (127 BY4741, then 48 YJM789, in release column order). The phenotype stores the
column verbatim: every one of the 7,272 rows, zeros included, keyed by the released
``geneName``. 25 names are on two rows each (7,247 distinct names), so a name maps to
the LIST of its rows' values in release row order; no row is summed or dropped. 297
rows name more than one ORF (``YIR036W-A, YIR037W``) and are keyed by that string as
released. No annotation is consulted.

VALUE. GEO names no normalization for the tables. The Methods describe a cell-wise
one, DESeq2 median-ratio size factors applied to the raw UMI counts
(``NORMALIZATION_QUOTE``), and the bytes fit it: within each cell every value is an
integer multiple of the cell's smallest positive value (measured, max deviation 5.5e-12
over all 175 cells), and the column sums are near one another (19,486 to 32,027) while
the implied UMI totals span 5,054 to 152,063. The Methods' other normalization, the
ERCC detection efficiency, is described as one average over cells, not a cell-wise
factor. So ``normalization`` is an identification from the bytes, said so in its
SourcedValue note. The integer counts are not released, and dividing by the smallest
value is a modeling-time conversion, not a stored field.

REFERENCE. One per strain: the per-row arithmetic mean over that strain's released
cells (``n_cells`` 127 or 48), a loader-computed reference summary. The release holds
no control sample; every record is a wild-type cell.

GENOTYPE. ``Genotype(perturbations=[])``: no cell carries an engineered edit. The
strain is on the reference. BY4741 is a ``StrainReferenceGenome`` with the Methods'
genotype (``MATa his3-D1 leu2-D0 met15-D0 ura3-D0``). YJM789 is a ``ReferenceGenome``
with ``strain="YJM789"`` and the S288C assembly set pinned, because the pin states the
reference the record's identifiers are written against and GEO says every sample was
aligned to "S288C reference genome R64-1-1"; it is NOT a claim that YJM789 has the
S288C sequence (the paper: "approximately 60,000 single nucleotide polymorphisms and
6,000 indels"). Those variants are not in this release, so no background object lists
them.

ENVIRONMENT. Liquid YPD (the library ``YPD_LIQUID`` restated with the paper's
sentences); the cells were sorted from exponential cultures. The culture temperature
and the oxygen regime are not stated in the paper's main text and Methods or in the GEO
record, so both are typed gaps. The Supplementary Information PDF is not in the mirror
(PMC file downloads are not scriptable) and was not read; each gap note says so.

NOT STORED. 110 of the 285 sorted cells failed the authors' quality filter ("127 cells
for BY4741 out of 190 and 48 out of 95 for YJM789") and are not in the release. The
``comGeneName`` column (a second name per row) is written to the feature ledger
(``preprocess/features.csv``), not onto records. The per-cell GEO accession is in
``preprocess/data.csv``.

RAW MIRROR. ``$DATA_ROOT/torchcell-raw/nadal-ribellesSensitiveHighthroughputSinglecell2019/``:
the two tables and the series matrix, fetched from the GEO FTP tree on 2026-11-30, each
pinned by sha256 here and in the mirror's ``manifest.json``.
"""

from __future__ import annotations

import gzip
import json
import logging
import os
import os.path as osp
from collections import Counter
from pathlib import Path
from typing import Any, Final

import pandas as pd
from pydantic import BaseModel, ConfigDict

from torchcell.data import (
    ExperimentDataset,
    Organism,
    check_manifest_pin,
    link_verified,
    post_process,
    verify_raw_files,
)
from torchcell.datamodels.media import YPD_LIQUID, restated
from torchcell.datamodels.schema import (
    Environment,
    Experiment,
    ExperimentReference,
    Genotype,
    Media,
    Publication,
    ReferenceGenome,
    SingleCellNormalizedExpressionExperiment,
    SingleCellNormalizedExpressionExperimentReference,
    SingleCellNormalizedExpressionPhenotype,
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
CITATION_KEY = "nadal-ribellesSensitiveHighthroughputSinglecell2019"
PAPER_DOI = "10.1038/s41564-018-0346-9"
PUBMED_ID = "30718850"
GEO_ACCESSION = "GSE122392"
RAW_DIR_REL = f"torchcell-raw/{CITATION_KEY}"
DATASET_ROOT_REL = "data/torchcell/single_cell_expression_nadal_ribelles2019"

#: Library-mirror artifact every paper quote below is read from (sha256 of the bytes).
PAPER_MD = "paper.md"
PAPER_MD_SHA256 = "87a53150c8387343b8b577f4d510d97411f06752a8daa36f10b2894bcd408343"

#: Raw-mirror files (path relative to the mirror) and their sha256 pins.
BY4741_TABLE_NAME = "GSE122392_normExpression_YPD_NatMicro.tab.gz"
BY4741_TABLE_SHA256 = "2d64664d20c027bb5659d4caeed76f3470254aeb5ab84c78a775efba0c90a61c"
YJM789_TABLE_NAME = "GSE122392_normExpression_YJM_NatMicro.tab.gz"
YJM789_TABLE_SHA256 = "f7c16697210358abf14d18ee25edd66ff9e0ab39b9e977fc001d90ac28a7b00a"
SERIES_MATRIX_NAME = "GSE122392_series_matrix.txt.gz"
SERIES_MATRIX_SHA256 = (
    "ee2c7b2bb1366d6a708b1277bb92506b1a90048b1197f7167269839d658ba3a0"
)
RAW_FILES: dict[str, str] = {
    BY4741_TABLE_NAME: BY4741_TABLE_SHA256,
    YJM789_TABLE_NAME: YJM789_TABLE_SHA256,
    SERIES_MATRIX_NAME: SERIES_MATRIX_SHA256,
}
RAW_RELPATHS: dict[str, str] = {name: f"data/{name}" for name in RAW_FILES}

#: The two strains, in record order, each with the table that holds its cells and the
#: ``Sample_description`` token the series matrix prints for a cell of that table.
STRAIN_TABLES: dict[str, str] = {
    "BY4741": BY4741_TABLE_NAME,
    "YJM789": YJM789_TABLE_NAME,
}
TABLE_DESCRIPTION: dict[str, str] = {
    BY4741_TABLE_NAME: "normExpression_YPD_NatMicro.tab.gz",
    YJM789_TABLE_NAME: "normExpression_YJM_NatMicro.tab.gz",
}

#: The release as measured on the pinned bytes.
NAME_COLUMNS = ("geneName", "comGeneName")
N_FEATURE_ROWS = 7272
N_DISTINCT_FEATURE_NAMES = 7247
N_REPEATED_FEATURE_NAMES = 25
N_MULTI_ORF_ROWS = 297
N_CELLS: dict[str, int] = {"BY4741": 127, "YJM789": 48}
N_RECORDS = 175
N_RELEASED_VALUES = 1272600
#: Cells sorted and cells kept by the authors' quality filter, as the paper counts them.
PAPER_SORTED_CELLS = 285
PAPER_SORTED_PER_STRAIN: dict[str, int] = {"BY4741": 190, "YJM789": 95}
#: Feature rows with no molecule in any BY4741 cell, as the paper counts them.
PAPER_UNDETECTED_ROWS_BY4741 = 252
#: Largest allowed distance of ``value / smallest positive value`` from an integer.
LATTICE_ATOL = 1e-9

NORMALIZATION: Final = "deseq2_median_ratio_size_factor"
MEASUREMENT_TYPE: Final = "yscrnaseq_normalized_umi_count"


def _sv(
    value: object,
    quote: str,
    *,
    uri: str = PAPER_MD,
    sha: str = PAPER_MD_SHA256,
    page: str | None = None,
    note: str | None = None,
) -> SourcedValue:
    """A SourcedValue pinned to a mirrored artifact of this paper (quote + sha256)."""
    return SourcedValue(
        value=value,
        provenance=Provenance(
            source_uri=uri, citation_key=CITATION_KEY, sha256=sha, page=page
        ),
        quote=quote,
        note=note,
    )


# --------------------------------------------------------------------------- #
# Verbatim quotes (paper.md is MinerU OCR, so LaTeX markup and OCR spellings are kept
# as written; the GEO quotes are fields of the series matrix in the raw mirror)
# --------------------------------------------------------------------------- #
STRAINS_QUOTE = (
    "Wild-type S. cerevisiae BY4741 (S288C) and YJM789 strains were used for "
    "yscRNA-seq libraries. BY4741 (MATa his3-D1 leu2-D0 met15-D0 ura3-D0)"
)
YJM789_QUOTE = (
    "YJM789 is a lesscommonly used haploid S. cerevisiae strain that was isolated "
    "from an HIV patient13. At the genomic level, YJM789 differs from the reference "
    "strain in approximately 60,000 single nucleotide polymorphisms and 6,000 indels13."
)
MEDIUM_QUOTE = (
    "we performed unbiased index sorting of single cells from yeast cultures growing "
    "exponentially in rich media (YPD)"
)
GROWTH_QUOTE = (
    "Cells (BY4741 or YJM789) were pre-inoculated in rich media and grown overnight "
    "until they reached"
)
SORTED_CELLS_QUOTE = (
    "we applied yscRNA-seq to 285 individual yeast cells (two plates for strain BY4741 "
    "and one plate for YJM789; see Methods)"
)
QUALITY_FILTER_QUOTE = (
    "Overall, this resulted in 127 cells for BY4741 out of 190 and 48 out of 95 for "
    "YJM789."
)
UNDETECTED_QUOTE = (
    "only 252 of 7,272 genes (or 8 ORFs) were not detected in any of the 127 cells"
)
ANNOTATION_QUOTE = (
    "The gene feature annotation was conducted based on Xu and colleagues12."
)
NORMALIZATION_QUOTE = (
    "Normalization of raw UMI counts was done using the DESeq2 package (v.1.18.1) in R "
    "(Love and colleagues37). Te estimateSizeFactorsForMatrix() function was used to "
    "compute cell-wise size factors for yeast RNA and for ERCC separately. Tese size "
    "factors were then applied to the raw UMI counts to obtain normalized expression "
    "values."
)
ERCC_QUOTE = (
    "the cells were lysed in a buffer containing zymolyase and 5,000 molecules of "
    "external RNA control consortium (ERCC) transcripts"
)
ALIGNMENT_QUOTE = (
    "These reads were aligned to a reference sequence combining the S. cerevisiae "
    "genome (Saccer3, SGD R64 version; www.yeastgenome.org) and ERCC control sequences"
)
UMI_FILTER_QUOTE = (
    "For each UMI, the total number of reads was counted and UMIs supported with fewer "
    "than three reads were removed."
)
DATA_AVAILABILITY_QUOTE = (
    "All data generated in this study has been uploaded to Gene Expression Omnibus "
    "under accession number GSE122392."
)
GEO_CONTENT_QUOTE = (
    "Supplementary_files_format_and_content: Table for normalized express value per "
    "gene per cell"
)
GEO_GENOME_BUILD_QUOTE = (
    "Genome_build: Saccharomyces cerevisiae S288C reference genome R64-1-1 (sacCer3), "
    "downloaded from SGD(http://www.yeastgenome.org/)."
)

#: Every paper.md quote the loader states, for the verifier's provenance audit.
PAPER_QUOTES: tuple[str, ...] = (
    STRAINS_QUOTE,
    YJM789_QUOTE,
    MEDIUM_QUOTE,
    GROWTH_QUOTE,
    SORTED_CELLS_QUOTE,
    QUALITY_FILTER_QUOTE,
    UNDETECTED_QUOTE,
    ANNOTATION_QUOTE,
    NORMALIZATION_QUOTE,
    ERCC_QUOTE,
    ALIGNMENT_QUOTE,
    UMI_FILTER_QUOTE,
    DATA_AVAILABILITY_QUOTE,
)
#: Every series-matrix quote the loader states (read from the gzip's text).
GEO_QUOTES: tuple[str, ...] = (GEO_CONTENT_QUOTE, GEO_GENOME_BUILD_QUOTE)

SOURCED_VALUES: dict[str, SourcedValue] = {
    "strains": _sv(
        "BY4741 (MATa his3Δ1 leu2Δ0 met15Δ0 ura3Δ0) and YJM789",
        STRAINS_QUOTE,
        page="Methods, 'Strains'",
        note="the paper writes the delta as 'D' (his3-D1); the stored alleles are the "
        "STANDARD_ALLELES spellings his3Δ1, leu2Δ0, met15Δ0, ura3Δ0",
    ),
    "yjm789": _sv(
        "haploid; about 60,000 SNPs and 6,000 indels from the reference strain",
        YJM789_QUOTE,
        page="Results",
        note="states YJM789's ploidy and that its sequence is not the reference's; "
        "the variants are the paper's reference 13, not part of this release",
    ),
    "medium": _sv(
        "YPD, liquid, exponential growth",
        MEDIUM_QUOTE,
        page="Results",
        note="names the medium and prints no recipe, so every ingredient amount on "
        "the record is the library YPD_LIQUID object's, a deferral, not a statement "
        "of this paper; the series matrix repeats 'growth media: YPD' on all 175 "
        "samples",
    ),
    "growth": _sv(
        "overnight pre-culture, diluted to OD660 0.05, at least two divisions",
        GROWTH_QUOTE,
        page="Methods, 'Cell growth and isolation'",
        note="an optical-density-tracked culture, hence liquid; no temperature and no "
        "vessel or shaking is stated in this section or anywhere else",
    ),
    "sorted_cells": _sv(PAPER_SORTED_CELLS, SORTED_CELLS_QUOTE, page="Results"),
    "quality_filter": _sv(
        dict(N_CELLS),
        QUALITY_FILTER_QUOTE,
        page="Results",
        note="the release holds exactly the kept cells: 127 and 48 columns; the 110 "
        "filtered cells are not released",
    ),
    "undetected_rows": _sv(
        PAPER_UNDETECTED_ROWS_BY4741,
        UNDETECTED_QUOTE,
        page="Results",
        note="reproduced on the BY4741 table: 252 of 7,272 rows are 0 in all 127 "
        "columns",
    ),
    "annotation": _sv(
        "Xu et al. transcript annotation (ORF transcripts, SUTs, CUTs)",
        ANNOTATION_QUOTE,
        page="Fig. 2 legend",
        note="why a row is a transcript feature: SUT and CUT names, 297 rows naming "
        "more than one ORF, and 25 names on two rows",
    ),
    "normalization": _sv(
        NORMALIZATION,
        NORMALIZATION_QUOTE,
        page="Methods, 'Normalization'",
        note="the OCR reads 'The' and 'These' as 'Te' and 'Tese'. The release does "
        "not name which of the Methods' two normalizations its table holds; the "
        "median-ratio size factor is the one the bytes fit (each cell's values are "
        "integer multiples of one cell-specific unit and the column sums are near "
        "one another), where the ERCC detection efficiency is one number over cells",
    ),
    "ercc": _sv("5,000 ERCC molecules per cell lysate", ERCC_QUOTE, page="Results"),
    "alignment": _sv(
        "S288C R64 (sacCer3) plus ERCC sequences",
        ALIGNMENT_QUOTE,
        page="Methods, 'Read pre-processing, alignment and filtering'",
    ),
    "umi_filter": _sv(
        "a UMI needs at least three reads",
        UMI_FILTER_QUOTE,
        page="Methods, 'Molecule counting and TSS identification'",
    ),
    "release": _sv(GEO_ACCESSION, DATA_AVAILABILITY_QUOTE, page="Data availability"),
}

_TEMPERATURE_GAP_NOTE = (
    "the culture temperature of the sorted cells is not stated: Methods 'Cell growth "
    "and isolation' gives the optical densities and no temperature, the GEO growth "
    "protocol repeats it, and the paper's only 30 C is the plate-reader growth curve "
    "of the Gal3-GFP strain, a different experiment"
)
#: The Supplementary Information PDF is not in the mirror and was not read; say so on
#: each gap rather than imply it was searched.
_SI_NOT_READ_NOTE = (
    "; the Supplementary Information PDF (NIHMS80827-supplement-1.pdf, "
    "https://pmc.ncbi.nlm.nih.gov/articles/PMC6433287/) was not read: PMC file "
    "downloads are not scriptable and Europe PMC returned HTTP 403 (2026-11-30)"
)
_TEMPERATURE_GAP_NOTE = _TEMPERATURE_GAP_NOTE + _SI_NOT_READ_NOTE
_AEROBICITY_GAP_NOTE = (
    "no vessel, shaking or oxygen regime is stated for the cultures the cells were "
    "sorted from (Methods 'Cell growth and isolation'; GEO growth protocol)"
    + _SI_NOT_READ_NOTE
)
_PAPER_PROVENANCE = Provenance(
    source_uri=PAPER_MD, citation_key=CITATION_KEY, sha256=PAPER_MD_SHA256
)

NADAL_RIBELLES_2019_YPD: Media = restated(
    YPD_LIQUID, SOURCED_VALUES["medium"], SOURCED_VALUES["growth"]
)
"""Liquid YPD the sorted cells grew in: library ``YPD_LIQUID`` plus the paper's own
sentences. Same ``media_identity`` as ``YPD_LIQUID``."""


# --------------------------------------------------------------------------- #
# Release readers
# --------------------------------------------------------------------------- #
class ReleaseShapeError(ValueError):
    """A released table or the series matrix is not the shape the loader pins."""


class ExpressionTable(BaseModel):
    """One released table: its feature rows and its cell columns, as printed."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    feature_names: tuple[str, ...]
    common_names: tuple[str, ...]
    cell_ids: tuple[str, ...]
    #: ``values[column][row]``, the released number of one feature row in one cell.
    values: tuple[tuple[float, ...], ...]


class GeoSample(BaseModel):
    """One sample column of the series matrix."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    title: str
    accession: str
    strain: str
    medium: str
    table: str


def read_expression_table(path: str | Path) -> ExpressionTable:
    """Read one released table verbatim: two name columns, then one column per cell.

    Every cell of the table must parse as a finite non-negative number; nothing is
    filtered, renamed or reordered. A repeated cell title or a ragged row raises.
    """
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        lines = handle.read().splitlines()
    header = lines[0].split("\t")
    if tuple(header[:2]) != NAME_COLUMNS:
        raise ReleaseShapeError(
            f"{osp.basename(str(path))}: expected leading columns {NAME_COLUMNS}, "
            f"found {header[:2]}"
        )
    cell_ids = header[2:]
    if len(set(cell_ids)) != len(cell_ids) or any(not c.strip() for c in cell_ids):
        raise ReleaseShapeError(f"{osp.basename(str(path))}: cell titles repeat")
    feature_names: list[str] = []
    common_names: list[str] = []
    columns: list[list[float]] = [[] for _ in cell_ids]
    for number, line in enumerate(lines[1:], start=2):
        cells = line.split("\t")
        if len(cells) != len(header):
            raise ReleaseShapeError(
                f"{osp.basename(str(path))} line {number}: {len(cells)} cells for "
                f"{len(header)} columns"
            )
        if not cells[0]:
            raise ReleaseShapeError(
                f"{osp.basename(str(path))} line {number}: empty geneName"
            )
        feature_names.append(cells[0])
        common_names.append(cells[1])
        for column, text in zip(columns, cells[2:], strict=True):
            value = float(text)
            if not (0.0 <= value < float("inf")):
                raise ReleaseShapeError(
                    f"{osp.basename(str(path))} line {number}: value {text!r} is not "
                    "a finite non-negative number"
                )
            column.append(value)
    return ExpressionTable(
        feature_names=tuple(feature_names),
        common_names=tuple(common_names),
        cell_ids=tuple(cell_ids),
        values=tuple(tuple(column) for column in columns),
    )


def series_matrix_text(path: str | Path) -> str:
    """The series matrix as text (the gzip's decoded bytes)."""
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        return handle.read()


def read_geo_samples(path: str | Path) -> list[GeoSample]:
    """The series matrix's sample columns: title, accession, strain, medium, table.

    The strain and medium are the ``Sample_characteristics_ch1`` rows whose cells
    start with ``strain: `` and ``growth media: ``; the table is the
    ``Sample_description`` row whose cells end in ``.tab.gz``.
    """
    rows: dict[str, list[list[str]]] = {}
    for line in series_matrix_text(path).splitlines():
        if not line.startswith("!Sample_"):
            continue
        key, *cells = line.split("\t")
        rows.setdefault(key, []).append([c.strip('"') for c in cells])

    def one(key: str) -> list[str]:
        (row,) = rows[key]
        return row

    def tagged(key: str, prefix: str) -> list[str]:
        (row,) = [r for r in rows[key] if all(c.startswith(prefix) for c in r)]
        return [c[len(prefix) :] for c in row]

    (tables,) = [
        r for r in rows["!Sample_description"] if all(c.endswith(".tab.gz") for c in r)
    ]
    titles = one("!Sample_title")
    return [
        GeoSample(title=t, accession=a, strain=s, medium=m, table=d)
        for t, a, s, m, d in zip(
            titles,
            one("!Sample_geo_accession"),
            tagged("!Sample_characteristics_ch1", "strain: "),
            tagged("!Sample_characteristics_ch1", "growth media: "),
            tables,
            strict=True,
        )
    ]


def check_release(
    tables: dict[str, ExpressionTable], samples: list[GeoSample]
) -> dict[str, GeoSample]:
    """Check the two tables against each other and the series matrix.

    Returns ``{cell title: its GEO sample}``. Raises ``ReleaseShapeError`` when the
    tables list different features, a table's columns are not exactly the samples the
    series matrix assigns to it (same titles, same order), a sample's strain is not
    its table's, or a medium is not YPD.
    """
    by_title = {s.title: s for s in samples}
    if len(by_title) != len(samples):
        raise ReleaseShapeError("the series matrix repeats a sample title")
    first = tables["BY4741"]
    for strain, table in tables.items():
        if (table.feature_names, table.common_names) != (
            first.feature_names,
            first.common_names,
        ):
            raise ReleaseShapeError(
                f"the {strain} table lists different features than the BY4741 table"
            )
        description = TABLE_DESCRIPTION[STRAIN_TABLES[strain]]
        expected = [s for s in samples if s.table == description]
        if [s.title for s in expected] != list(table.cell_ids):
            raise ReleaseShapeError(
                f"the {strain} table's columns are not the series matrix's "
                f"{description} samples in order"
            )
        wrong = sorted(
            s.title for s in expected if s.strain != strain or s.medium != "YPD"
        )
        if wrong:
            raise ReleaseShapeError(
                f"{strain} table: samples {wrong[:5]} are not {strain} cells in YPD"
            )
    n_columns = sum(len(t.cell_ids) for t in tables.values())
    if n_columns != len(samples):
        raise ReleaseShapeError(
            f"{n_columns} table columns for {len(samples)} series-matrix samples"
        )
    return by_title


def row_positions(feature_names: tuple[str, ...]) -> dict[str, list[int]]:
    """``{released name: its row positions in release order}`` (a name may repeat)."""
    positions: dict[str, list[int]] = {}
    for index, name in enumerate(feature_names):
        positions.setdefault(name, []).append(index)
    return positions


def column_expression(
    positions: dict[str, list[int]], column: tuple[float, ...]
) -> dict[str, list[float]]:
    """One cell column as ``{released name: [value of each of its rows]}``."""
    return {name: [column[i] for i in rows] for name, rows in positions.items()}


def mean_column(table: ExpressionTable) -> tuple[float, ...]:
    """The per-row arithmetic mean over a table's cell columns (the reference)."""
    n = len(table.cell_ids)
    return tuple(
        sum(column[row] for column in table.values) / n
        for row in range(len(table.feature_names))
    )


def lattice_deviation(column: tuple[float, ...]) -> float:
    """Largest distance of ``value / smallest positive value`` from an integer.

    A column with no positive value is on every lattice, so its deviation is 0.
    """
    positive = [v for v in column if v > 0.0]
    if not positive:
        return 0.0
    unit = min(positive)
    return max(abs(v / unit - round(v / unit)) for v in column)


# --------------------------------------------------------------------------- #
# Record parts
# --------------------------------------------------------------------------- #
def environment() -> Environment:
    """Liquid YPD; the temperature and the oxygen regime are typed gaps."""
    return Environment(
        media=NADAL_RIBELLES_2019_YPD,
        temperature=None,
        aerobicity=None,
        provenance_gaps=[
            ProvenanceGap(
                field="temperature",
                reason=ProvenanceGapReason.not_reported_by_primary,
                looked_in=_PAPER_PROVENANCE,
                note=_TEMPERATURE_GAP_NOTE,
            ),
            ProvenanceGap(
                field="aerobicity",
                reason=ProvenanceGapReason.not_reported_by_primary,
                looked_in=_PAPER_PROVENANCE,
                note=_AEROBICITY_GAP_NOTE,
            ),
        ],
    )


def reference_genome(strain: str) -> ReferenceGenome | StrainReferenceGenome:
    """The reference a strain's records are written against (S288C R64 for both).

    BY4741 carries its typed background, sourced from the Methods' genotype. YJM789
    carries the strain name and its stated ploidy only: the pin is the reference its
    feature names are written against (``GEO_GENOME_BUILD_QUOTE``), and its own
    variants are not released here.
    """
    if strain == "BY4741":
        return StrainReferenceGenome(
            species="Saccharomyces cerevisiae",
            strain="BY4741",
            ploidy="haploid",
            assembly_set=SGD_S288C_R64,
            assembly_accession=SGD_S288C_R64_GENBANK_ACCESSION,
            background=standard_background(
                "BY4741", provenance=[SOURCED_VALUES["strains"]]
            ),
        )
    if strain == "YJM789":
        return ReferenceGenome(
            species="Saccharomyces cerevisiae",
            strain="YJM789",
            ploidy="haploid",
            assembly_set=SGD_S288C_R64,
            assembly_accession=SGD_S288C_R64_GENBANK_ACCESSION,
        )
    raise ReleaseShapeError(f"{strain!r} is not one of the two released strains")


def phenotype(
    expression: dict[str, list[float]], cell_ids: list[str]
) -> SingleCellNormalizedExpressionPhenotype:
    """The leaf for one cell (one id) or a strain's mean (all of its ids)."""
    return SingleCellNormalizedExpressionPhenotype(
        normalized_expression=expression,
        n_cells=len(cell_ids),
        cell_ids=cell_ids,
        normalization=NORMALIZATION,
        measurement_type=MEASUREMENT_TYPE,
    )


def publication() -> Publication:
    """The paper's identifiers."""
    return Publication(
        pubmed_id=PUBMED_ID,
        pubmed_url=f"https://pubmed.ncbi.nlm.nih.gov/{PUBMED_ID}/",
        doi=PAPER_DOI,
        doi_url=f"https://doi.org/{PAPER_DOI}",
    )


# --------------------------------------------------------------------------- #
# Raw mirror
# --------------------------------------------------------------------------- #
def _data_root() -> str:
    from dotenv import load_dotenv

    load_dotenv()
    return os.environ["DATA_ROOT"]


def raw_mirror_dir(data_root: str | None = None) -> Path:
    """``$DATA_ROOT/torchcell-raw/<citation key>``."""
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


class ReleaseLedger(BaseModel):
    """What the release holds and what the store holds, with every difference."""

    model_config = ConfigDict(extra="forbid")

    table_sha256: dict[str, str]
    n_feature_rows: int
    n_distinct_feature_names: int
    repeated_feature_names: list[str]
    n_multi_orf_rows: int
    n_cells_released: dict[str, int]
    n_values_released: int
    n_values_stored: int
    n_records: int
    n_references: int
    paper_sorted_cells: int
    paper_sorted_per_strain: dict[str, int]
    n_cells_not_released: int
    n_undetected_rows: dict[str, int]
    max_lattice_deviation: float
    not_stored: dict[str, str]


# --------------------------------------------------------------------------- #
# Dataset
# --------------------------------------------------------------------------- #
@register_dataset
class SingleCellExpressionNadalRibelles2019Dataset(ExperimentDataset):
    """Nadal-Ribelles 2019: one record per released single cell, 175 records."""

    organism = Organism.scerevisiae
    #: Every record is an unperturbed wild-type cell, so the perturbed-gene set is empty.
    has_gene_perturbations = False

    def __init__(
        self,
        root: str = DATASET_ROOT_REL,
        io_workers: int = 0,
        transform: Any | None = None,
        pre_transform: Any | None = None,
        **kwargs: Any,
    ) -> None:
        """Initialize the dataset (no genome: every name is stored as released)."""
        super().__init__(root, io_workers, transform, pre_transform, **kwargs)

    @property
    def experiment_class(self) -> type[Experiment]:
        """Experiment schema class produced by this dataset."""
        return SingleCellNormalizedExpressionExperiment

    @property
    def reference_class(self) -> type[ExperimentReference]:
        """Experiment-reference schema class produced by this dataset."""
        return SingleCellNormalizedExpressionExperimentReference

    @property
    def raw_file_names(self) -> list[str]:
        """The two released tables and the series matrix."""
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
        log.info(
            "Nadal-Ribelles 2019 raw files linked into %s (sha256 verified)",
            self.raw_dir,
        )

    @post_process
    def process(self) -> None:
        """Build the 175 single-cell records and the two per-strain references."""
        verify_raw_files(self.raw_dir, RAW_FILES)
        os.makedirs(self.preprocess_dir, exist_ok=True)
        raw = Path(self.raw_dir)
        tables = {
            strain: read_expression_table(raw / name)
            for strain, name in STRAIN_TABLES.items()
        }
        samples = check_release(tables, read_geo_samples(raw / SERIES_MATRIX_NAME))
        first = tables["BY4741"]
        positions = row_positions(first.feature_names)
        env_model = environment()
        references = {
            strain: SingleCellNormalizedExpressionExperimentReference(
                dataset_name=self.name,
                genome_reference=reference_genome(strain),
                environment_reference=env_model,
                phenotype_reference=phenotype(
                    column_expression(positions, mean_column(table)),
                    list(table.cell_ids),
                ),
            )
            for strain, table in tables.items()
        }

        pub = publication()
        rows: list[dict[str, Any]] = []
        n_values = 0
        deviation = 0.0
        env, interned_env = self._open_write_lmdb(osp.join(self.processed_dir, "lmdb"))
        idx = 0
        with env.begin(write=True) as txn, interned_env.begin(write=True) as itxn:
            for strain, table in tables.items():
                for cell_id, column in zip(table.cell_ids, table.values, strict=True):
                    expression = column_expression(positions, column)
                    experiment = SingleCellNormalizedExpressionExperiment(
                        dataset_name=self.name,
                        genotype=Genotype(perturbations=[]),
                        environment=env_model,
                        phenotype=phenotype(expression, [cell_id]),
                    )
                    txn.put(
                        f"{idx}".encode(),
                        self._intern_record(experiment, references[strain], pub, itxn),
                    )
                    n_values += sum(len(v) for v in expression.values())
                    deviation = max(deviation, lattice_deviation(column))
                    rows.append(
                        {
                            "index": idx,
                            "cell_id": cell_id,
                            "strain": strain,
                            "geo_accession": samples[cell_id].accession,
                            "table": STRAIN_TABLES[strain],
                            "n_rows_nonzero": sum(1 for v in column if v > 0.0),
                            "sum": sum(column),
                        }
                    )
                    idx += 1
        env.close()
        interned_env.close()

        pd.DataFrame(rows).to_csv(
            osp.join(self.preprocess_dir, "data.csv"), index=False
        )
        pd.DataFrame(
            {"geneName": first.feature_names, "comGeneName": first.common_names}
        ).to_csv(osp.join(self.preprocess_dir, "features.csv"), index=False)
        self._write_ledger(tables, positions, n_values, idx, len(references), deviation)
        log.info("Wrote %d Nadal-Ribelles 2019 single-cell records", idx)

    def _write_ledger(
        self,
        tables: dict[str, ExpressionTable],
        positions: dict[str, list[int]],
        n_values: int,
        n_records: int,
        n_references: int,
        deviation: float,
    ) -> None:
        first = tables["BY4741"]
        n_released = {s: len(t.cell_ids) for s, t in tables.items()}
        counts = Counter(first.feature_names)
        ledger = ReleaseLedger(
            table_sha256={n: RAW_FILES[n] for n in STRAIN_TABLES.values()},
            n_feature_rows=len(first.feature_names),
            n_distinct_feature_names=len(positions),
            repeated_feature_names=sorted(n for n, c in counts.items() if c > 1),
            n_multi_orf_rows=sum(1 for n in first.feature_names if "," in n),
            n_cells_released=n_released,
            n_values_released=sum(
                len(t.cell_ids) * len(t.feature_names) for t in tables.values()
            ),
            n_values_stored=n_values,
            n_records=n_records,
            n_references=n_references,
            paper_sorted_cells=PAPER_SORTED_CELLS,
            paper_sorted_per_strain=dict(PAPER_SORTED_PER_STRAIN),
            n_cells_not_released=PAPER_SORTED_CELLS - sum(n_released.values()),
            n_undetected_rows={
                s: sum(
                    1
                    for row in range(len(t.feature_names))
                    if all(column[row] == 0.0 for column in t.values)
                )
                for s, t in tables.items()
            },
            max_lattice_deviation=deviation,
            not_stored={
                "comGeneName": "the second name column, one string per feature row; "
                "written to preprocess/features.csv, not onto records",
                "geo_accession": "one GSM per cell; written to preprocess/data.csv",
                "cells_failing_quality_filter": "110 of the 285 sorted cells; the "
                "authors did not release them",
                "umi_counts": "the integer counts behind the normalized values are "
                "not in the release",
            },
        )
        with open(osp.join(self.preprocess_dir, "release_ledger.json"), "w") as handle:
            handle.write(ledger.model_dump_json(indent=2))

    def preprocess_raw(
        self, df: pd.DataFrame, preprocess: dict[str, Any] | None = None
    ) -> pd.DataFrame:
        """Preprocessing happens inside process() for this dataset."""
        return df

    def create_experiment(self) -> None:
        """Records are assembled inside process()."""
        raise NotImplementedError(
            "SingleCellExpressionNadalRibelles2019Dataset builds its records in "
            "process()"
        )


def verify_build(dataset_root: str, data_root: str | None = None) -> Any:
    """L0-L4 report for a built store (``build_dataset_lmdb --verify`` calls this)."""
    from torchcell.verification import runners

    return runners.verify_single_cell_normalized_expression_dataset(
        "single_cell_expression_nadal_ribelles2019",
        data_root or _data_root(),
        abs_root=dataset_root,
    )


def main() -> None:
    """Build/load the dataset and print one record's shape."""
    data_root = _data_root()
    dataset = SingleCellExpressionNadalRibelles2019Dataset(
        root=osp.join(data_root, DATASET_ROOT_REL)
    )
    print(f"len = {len(dataset)}")
    record = dataset[0]
    phenotype_dump = record["experiment"]["phenotype"]
    print(
        f"cell {phenotype_dump['cell_ids'][0]}: "
        f"{len(phenotype_dump['normalized_expression'])} feature names"
    )
    print(json.dumps(record["reference"]["genome_reference"], default=str)[:200])


if __name__ == "__main__":
    main()
