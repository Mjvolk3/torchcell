# torchcell/datasets/scerevisiae/nagalakshmi2008
# [[torchcell.datasets.scerevisiae.nagalakshmi2008]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/datasets/scerevisiae/nagalakshmi2008
# Test file: tests/torchcell/datasets/scerevisiae/test_nagalakshmi2008.py
"""Nagalakshmi 2008: RNA-seq transcription levels and transcript ends of BY4741 in YPAD.

Nagalakshmi U, Wang Z, Waern K, Shou C, Raha D, Gerstein M, Snyder M. "The
Transcriptional Landscape of the Yeast Genome Defined by RNA Sequencing." Science
2008;320:1344-1349. doi:10.1126/science.1158441.

WHAT IS RELEASED. The Science Supporting Online Material carries one zip
(``si/si2.zip``, "Tables S2 to S6 as zipped archives") of five ``.xls`` workbooks.
``TableS4.xls`` ("Table S4: All ORF annotations by RNA SEQ") is the RNA-seq result:
6,604 ORF rows, each with the ORF name, chromosome and SGD start and end, and, where
the authors called one, a 5' UTR start, a 3' UTR end, the two UTR lengths and a
transcription level on a log2 scale.

=============================  =====  ==========================================
column                         rows   stored as
=============================  =====  ==========================================
``Transcription_level(log2)``  5,099  one value per ORF, expression record
``5'-UTR_Start``               4,560  ``five_prime_end`` of a boundary call
``3'-UTR_End``                 5,212  ``three_prime_end`` of a boundary call
``5'-UTR_length``, a number    4,419  ``five_prime_utr_length``
``5'-UTR_length``, a flag        141  ``five_prime_utr_flag``, verbatim
``3'-UTR_length``              5,212  ``three_prime_utr_length``
=============================  =====  ==========================================

5,238 rows carry at least one called end (4,534 both, 26 the 5' end only, 678 the 3'
end only) and 1,366 carry none; 1,505 rows carry no transcription level; 740 rows
carry only the ORF's SGD coordinates. A row with no value in a column is a key the
record does not have, never a zero: the authors "removed 1,178 ORFs whose 3' ends lie
within 100 bp of one another" and 237 with non-unique 3' ends from the level analysis.

TWO CLASSES, BY PHYSICAL QUANTITY. Each is ONE record, because every row shares the
strain, the culture and the pooled reads (the Weinberg 2016 and Brogaard 2012
precedents):

- ``RnaSeqLogExpressionNagalakshmi2008Dataset`` (``RNASeqLogExpressionPhenotype``):
  the 5,099 transcription levels, keyed by the released ORF name. The value is the
  log2 of the median tag count over the last 30 bp of the ORF, so it is a per-base
  read depth and neither TPM, RPKM nor a read count; 2**value is a half-integer for
  every row. The phenotype leaf is the one pull request #1303 adds (this branch
  depends on #1303 and carries the identical definition).
- ``TranscriptBoundaryNagalakshmi2008Dataset`` (``TranscriptBoundaryPhenotype``): the
  5,238 rows with a called transcript end, in release order.

COORDINATES ARE STORED AS RELEASED. The table prints no strand column; it prints
``SGD_Start`` (the start codon's coordinate) before ``SGD_End``, so a Crick-strand
ORF has ``SGD_Start > SGD_End``. A boundary call's locus is the annotated ORF with the
lower coordinate first and the strand carrying the printed order, which recovers the
printed pair exactly. For all 6,604 rows that direction agrees with the W or C in the
ORF name where the name has one. The UTR lengths are the released columns; for every
row they equal the distance between the called end and the ORF's own end, which the
tests assert and the loader does not rely on.

THE 5' ENDS ARE NOT RNA-SEQ ALONE FOR EVERY GENE. The paper says "We then combined the
5' RACE results with the RNA-Seq results and defined 5' boundaries of 4835 yeast
genes" and gives 4,665 for RNA-seq alone; Table S4 carries 4,560 5' ends and does not
say which rows drew on RACE. The count is stored as released and the disagreement
with both numbers in the text is recorded here, not reconciled. The 3' count (5,212)
and the level count (5,099) match the text.

THE PAPER'S TABLE NUMBERS ARE SHIFTED AGAINST THE FILES. The text cites
"Supplementary Table S4" for the 5' RACE ends (the file is ``TableS3.xls``) and the
SOM cites "Table S3" for the validation primers (``TableS5.xls``). The files' own
titles are what this loader pins.

WHAT IS NOT STORED, WITH COUNTS (``HELD_OUT_TABLES``; nothing is silent):

- ``TableS3.xls``, 1,414 rows: 5' UTRs of 1,184 genes from 5' RACE products read by
  Sanger sequencing. A measurement of transcript 5' ends by another technology, with
  several products per gene and a sequence column; it needs its own leaf (constitution
  principle 9) and is a follow-up, not a withdrawal.
- ``TableS5.xls``, 22 rows: qPCR fold enrichment of (+)RT over (-)RT for 18 novel
  transcribed regions the authors name by their own region ids, on RNA that was not
  poly(A) enriched. A different technology and a different sample preparation; a
  follow-up for the same reason.
- ``TableS6.xls``, 321 rows: genes with an upstream ORF in the called 5' UTR. A
  sequence scan of the stored 5' ends against the reference sequence, not a
  measurement of the culture.
- ``TableS2.xls``, 697 Gene Ontology term rows over four sheets: an enrichment
  analysis of the level classes against an annotation, not a measurement.

The reads themselves (GEO GSE11209) are not a per-gene release and are not read.

HOST AND ENVIRONMENT. "Yeast strain BY4741(leu2D0 ura3D0 met15D0 his3D1) was grown at
30 C to mid exponential phase (OD 600=1.0) in YPAD rich medium." Every record is the
unperturbed strain (``Genotype(perturbations=[])``) in liquid YPAD at 30 C, harvested
in exponential phase. The SOM prints no YPAD recipe, so the record carries the library
``YPAD`` composition in the liquid state with the SOM's sentence appended. The oxygen
regime is not stated and is a typed gap.

REFERENCE. A wild-type-only release has no perturbation to contrast. The expression
record is its own reference (the Weinberg 2016 precedent, since the leaf has no
gapped label). The boundary reference carries a typed gap on ``boundaries``: no
separate reference map exists.

WHAT THE SOURCE DOES NOT STATE. Table S4 prints one value per ORF: no replicate, no
uncertainty and no read count. The paper sequenced "Two technical and two biological
replicates ... for each sample of random hexamer and oligo(dT) primed cDNA" and does
not say which libraries Table S4 pools, so ``replicate_id`` is None and nothing is
guessed. The SOM gives the level window as "the last 30 bp of each ORF" and the paper
as "a 30 bp window located immediately upstream of the 3' ends of the annotated stop
codon"; the legend of fig. S2 uses 100 bp for a different comparison.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import os.path as osp
import zipfile
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal, Protocol

import xlrd
from pydantic import BaseModel, ConfigDict, model_validator

from torchcell.data import (
    ExperimentDataset,
    Organism,
    check_manifest_pin,
    link_verified,
    post_process,
    verify_raw_files,
)
from torchcell.datamodels.media import YPAD
from torchcell.datamodels.schema import (
    ArtifactRef,
    CoordinateConvention,
    CultureGrowthPhase,
    Environment,
    EukaryoticStrainBackground,
    Experiment,
    ExperimentReference,
    Genotype,
    Media,
    Publication,
    ReleasedGenomeBuild,
    RNASeqLogExpressionExperiment,
    RNASeqLogExpressionExperimentReference,
    RNASeqLogExpressionPhenotype,
    StrainReferenceGenome,
    Temperature,
    TranscriptBoundaryCall,
    TranscriptBoundaryExperiment,
    TranscriptBoundaryExperimentReference,
    TranscriptBoundaryPhenotype,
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
    audit_sourced_value,
)

log = logging.getLogger(__name__)

__all__ = [
    "CITATION_KEY",
    "HELD_OUT_TABLES",
    "RAW_PINS",
    "SOURCED_VALUES",
    "ReleaseLedger",
    "ReleaseShapeError",
    "ReleasedOrfRow",
    "RnaSeqLogExpressionNagalakshmi2008Dataset",
    "TranscriptBoundaryNagalakshmi2008Dataset",
    "audit_quotes",
    "boundary_calls",
    "load_manifest",
    "raw_mirror_dir",
    "read_table_s4",
    "release_ledger",
    "table_s4_rows",
    "transcription_levels",
]

# --------------------------------------------------------------------------- #
# Paper, mirror and raw-file pins
# --------------------------------------------------------------------------- #
CITATION_KEY = "nagalakshmiTranscriptionalLandscapeYeast2008"
PAPER_DOI = "10.1126/science.1158441"
PAPER_TITLE = (
    "The Transcriptional Landscape of the Yeast Genome Defined by RNA Sequencing"
)
RAW_DIR_REL = f"torchcell-raw/{CITATION_KEY}"
LIBRARY_DIR_REL = "torchcell-library"
GEO_SERIES = "GSE11209"

#: The zip of Tables S2 to S6, in the raw mirror (a manual browser deposit).
ZIP_RELPATH = "si/si2.zip"
ZIP_FILENAME = "si2.zip"
ZIP_SHA256 = "3f4fbe1db9fdf88997183a710e0d9023f47826c22dc4bb0811027ad131437260"
ZIP_BYTES = 478137
#: ``{raw file: sha256}`` for the one file both classes read.
RAW_PINS: dict[str, str] = {ZIP_FILENAME: ZIP_SHA256}

#: The workbook both classes read, a member of the zip, and its own digest.
TABLE_S4_MEMBER = "TableS4.xls"
TABLE_S4_SHA256 = "6b059f833e992cea24e519c26106433d91d965dfade9d762a8fd459a896541a7"
TABLE_S4_TITLE = "Table S4: All ORF annotations by RNA SEQ"
TABLE_S4_HEADER: tuple[str, ...] = (
    "Name",
    "Chrom",
    "SGD_Start",
    "SGD_End",
    "5'-UTR_Start",
    "3'-UTR_End",
    "5'-UTR_length",
    "3'-UTR_length",
    "Transcription_level(log2)",
)
#: 0-based sheet rows of the title, the header and the first ORF.
TITLE_ROW = 0
HEADER_ROW = 2
FIRST_DATA_ROW = 3

N_RELEASED_ROWS = 6604
N_LEVELS = 5099
N_BOUNDARY_ROWS = 5238
N_FIVE_PRIME_ENDS = 4560
N_THREE_PRIME_ENDS = 5212
N_FIVE_PRIME_FLAGS = 141

#: MinerU OCR of the publisher PDF and of the Supporting Online Material PDF, in the
#: literature mirror.
PAPER_MD = "paper.md"
PAPER_MD_SHA256 = "94ecaa1dea54933fa02e45866da90f88547c3be015adfefad29d9478c0500028"
SI_MD = "si/si1.md"
SI_MD_SHA256 = "a659734507558f83643e21cd3f3aa3c817890d32681380c69feb69e1d1653924"
_OCR_SHA256 = {PAPER_MD: PAPER_MD_SHA256, SI_MD: SI_MD_SHA256}
_OCR_METHOD = {
    PAPER_MD: "MinerU OCR of the publisher PDF (torchcell-library mirror)",
    SI_MD: "MinerU OCR of the Supporting Online Material PDF (torchcell-library "
    "mirror)",
}

BACKGROUND_STRAIN = "BY4741"
TEMPERATURE_C = 30.0
GENOME_BUILD = "SGD reference yeast genome assembly, downloaded January 2008"
#: What the released level is: the chain from reads to the printed number.
MEASUREMENT_TYPE = "rnaseq_poly_a_median_tag_count_last_30bp_of_orf_log2"


class HeldOutTable(BaseModel):
    """A released workbook this loader does not store, with its count and reason."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    member: str
    sha256: str
    title: str
    n_rows: int
    reason: str


HELD_OUT_TABLES: tuple[HeldOutTable, ...] = (
    HeldOutTable(
        member="TableS2.xls",
        sha256="9544319ac86e214524f18973c2262318a16c5b5632bc3a3988023fbec911e007",
        title="Table S2. GO analysis of genes expressed at different levels",
        n_rows=697,
        reason="a Gene Ontology enrichment analysis of the level classes (228, 198, "
        "230 and 41 term rows on the High, Meidum, Low and None sheets), not a "
        "measurement of the culture",
    ),
    HeldOutTable(
        member="TableS3.xls",
        sha256="3819b69689f1a2f184887fdb47ba6abd17a745964d02bc39fa4a1be3c65b7ee5",
        title="Table S3. A complete list of 5' untranslated regions defined by 5'-RACE",
        n_rows=1414,
        reason="transcript 5' ends from 5' RACE products read by Sanger sequencing: "
        "another technology than the RNA-seq calls, with several products per gene, "
        "which needs its own phenotype leaf (a follow-up)",
    ),
    HeldOutTable(
        member="TableS5.xls",
        sha256="c196b057fd47e92707525c36041bc500af335dc447e31519bc928bbd6f6e0eff",
        title="Table S5. Quantitive RT-PCR validation of novel trancribed regions by "
        "RNA SEQ",
        n_rows=22,
        reason="qPCR fold enrichment of (+)RT over (-)RT for novel transcribed "
        "regions on RNA that was not poly(A) enriched: another technology and sample "
        "preparation, which needs its own phenotype leaf (a follow-up)",
    ),
    HeldOutTable(
        member="TableS6.xls",
        sha256="6fc2d0c39ae1f54a47aeb4c3b9af0e639c3e480ed37cd56e1648fd7d9e96d695",
        title="Table S6. A complete list of genes with upstream open reading frames "
        "(uORFs).",
        n_rows=321,
        reason="a sequence scan of the called 5' UTRs for upstream ORFs, derived "
        "from the stored 5' ends and the reference sequence, not a measurement of "
        "the culture",
    ),
)


# --------------------------------------------------------------------------- #
# Provenance anchors
# --------------------------------------------------------------------------- #
def _sv(
    value: object,
    quote: str,
    *,
    uri: str = SI_MD,
    page: str | None = None,
    note: str | None = None,
) -> SourcedValue:
    """A SourcedValue pinned to a mirrored Nagalakshmi 2008 OCR artifact."""
    return SourcedValue(
        value=value,
        provenance=Provenance(
            source_uri=uri,
            citation_key=CITATION_KEY,
            sha256=_OCR_SHA256[uri],
            method=_OCR_METHOD[uri],
            page=page,
        ),
        quote=quote,
        note=note,
    )


CULTURE_QUOTE = (
    "Yeast strain BY4741(leu2Δ0 ura3Δ0 met15Δ0 his3Δ1) was grown at "
    "$30^{0}\\mathrm{C}$ to mid exponential phase (OD 600=1.0) in YPAD rich medium."
)
POLY_A_QUOTE = (
    "Poly(A) RNA was purified with the Micro Poly(A) purist Kit according to the "
    "manufacturer’s instructions (Ambion)."
)
GENOME_BUILD_QUOTE = (
    "We applied this algorithm to all the datasets to a recent reference yeast genome "
    "assembly (downloaded from SGD in January, 2008)."
)
LEVEL_QUOTE = (
    "The transcription level of each gene was deduced by determining the median "
    "transcription level of the last 30 bp of each ORF to represent their expression "
    "level."
)
LEVEL_EXCLUSION_QUOTE = (
    "ORFs whose ends either overlap with others or are not unique were excluded from "
    "analyses."
)
NO_EXTENSION_QUOTE = (
    "in order to accurately map the exon/intron boundaries as well as the transcript "
    "boundaries, we did not extend the mapped tags."
)
THREE_PRIME_QUOTE = (
    "For those without End Tags, we assumed positions where transcription level is "
    "sharply reduced as their ends."
)
FIVE_PRIME_QUOTE = (
    "To annotate the 5’ ends, we considered sharp transcription reduction as well as "
    "experimentally determined ends (5’-RACE)."
)
LOW_EXPRESSION_QUOTE = (
    "Protein coding genes that have very low expression were excluded from analysis."
)
REPLICATES_QUOTE = (
    "Two technical and two biological replicates were performed for each sample of "
    "random hexamer and oligo(dT) primed cDNA for a total of 14,125,182 and "
    "15,787,335 reads, respectively."
)
THREE_PRIME_COUNT_QUOTE = (
    "boundaries of 5212 transcribed yeast genes and deduced the transcribed strand "
    "(Supplementary Table S4)."
)
FIVE_PRIME_COMBINED_QUOTE = (
    "RACE results with the RNA-Seq results and defined $5 ^ { \\prime }$ boundaries "
    "of 4835 yeast genes."
)
GEO_QUOTE = "The GEO accession number for sequences is GSE11209."

_METHODS = "Materials and Methods"

SOURCED_VALUES: dict[str, SourcedValue] = {
    "culture": _sv(
        "BY4741 leu2Δ0 ura3Δ0 met15Δ0 his3Δ1; YPAD; 30 C; mid exponential phase",
        CULTURE_QUOTE,
        page=f"{_METHODS}, 'Media and growth conditions'",
        note="the sentence states the four auxotrophic deletions and not the mating "
        "type; BY4741 is MATa by its construction. The medium is named and no recipe "
        "is printed, so the library YPAD composition is carried in the liquid state: "
        "a culture grown to OD600 1.0 is a liquid culture. The harvest density has "
        "no schema field and stays in this quote",
    ),
    "temperature": _sv(
        TEMPERATURE_C, CULTURE_QUOTE, page=f"{_METHODS}, 'Media and growth conditions'"
    ),
    "growth_phase": _sv(
        CultureGrowthPhase.exponential.value,
        CULTURE_QUOTE,
        page=f"{_METHODS}, 'Media and growth conditions'",
    ),
    "rna_selection": _sv(
        "poly_a_selected", POLY_A_QUOTE, page=f"{_METHODS}, 'RNA preparation'"
    ),
    "genome_build": _sv(
        GENOME_BUILD,
        GENOME_BUILD_QUOTE,
        page=f"{_METHODS}, 'Mapping Illumina short sequence reads'",
        note="the SOM names no release number; the build is stored under the SOM's "
        "own words",
    ),
    "coordinate_convention": _sv(
        CoordinateConvention.one_based_closed.value,
        GENOME_BUILD_QUOTE,
        page=f"{_METHODS}, 'Mapping Illumina short sequence reads'",
        note="Table S4 heads its ORF coordinate columns 'SGD_Start' and 'SGD_End': "
        "they are SGD's own feature coordinates, which count from 1 and include "
        "both ends (YAL069W is printed 335 to 649, its SGD coordinates). The called "
        "ends count the same way: each printed UTR length is the difference between "
        "the called end and the ORF's own end",
    ),
    "level": _sv(
        MEASUREMENT_TYPE,
        LEVEL_QUOTE,
        page=f"{_METHODS}, 'Transcription levels'",
        note="the log2 is stated by the column header 'Transcription_level(log2)' "
        "of Table S4; the transcription level is the per-base tag count ('High (tag "
        "count > 64)' in the same paragraph)",
    ),
    "level_exclusion": _sv(
        N_LEVELS,
        LEVEL_EXCLUSION_QUOTE,
        page=f"{_METHODS}, 'Transcription levels'",
        note="why 1,505 of the 6,604 rows print no level; the count is the table's",
    ),
    "no_tag_extension": _sv(
        "mapped tags not extended",
        NO_EXTENSION_QUOTE,
        page=f"{_METHODS}, 'Transcription levels'",
    ),
    "three_prime_end": _sv(
        "poly(A) end tags, else a sharp reduction of the transcription level",
        THREE_PRIME_QUOTE,
        page=f"{_METHODS}, 'Reannotation of the canonical ends and introns of "
        "protein coding genes'",
    ),
    "five_prime_end": _sv(
        "a sharp reduction of the transcription level, with 5' RACE ends",
        FIVE_PRIME_QUOTE,
        page=f"{_METHODS}, 'Reannotation of the canonical ends and introns of "
        "protein coding genes'",
    ),
    "low_expression_excluded": _sv(
        "very low expression excluded from end calling",
        LOW_EXPRESSION_QUOTE,
        page=f"{_METHODS}, 'Reannotation of the canonical ends and introns of "
        "protein coding genes'",
    ),
    "replicates": _sv(
        "two technical and two biological replicates per priming",
        REPLICATES_QUOTE,
        uri=PAPER_MD,
        note="the paper does not say which libraries Table S4 pools, so no record "
        "carries a replicate id or a library count",
    ),
    "three_prime_count": _sv(
        N_THREE_PRIME_ENDS,
        THREE_PRIME_COUNT_QUOTE,
        uri=PAPER_MD,
        note="the count Table S4 carries in its 3'-UTR_End column",
    ),
    "five_prime_combined": _sv(
        4835,
        FIVE_PRIME_COMBINED_QUOTE,
        uri=PAPER_MD,
        note="Table S4 carries 4,560 5' ends, neither this number nor the 4,665 the "
        "paper gives for RNA-seq alone; the table is stored as released and the "
        "disagreement is recorded, not reconciled",
    ),
    "geo": _sv(
        GEO_SERIES,
        GEO_QUOTE,
        page="'Data submission'",
        note="the reads; not a per-gene release and not read by this loader",
    ),
}

_LOOKED_IN = Provenance(
    source_uri=SI_MD,
    citation_key=CITATION_KEY,
    sha256=SI_MD_SHA256,
    method="full read of the main text and the Supporting Online Material OCR",
)

AEROBICITY_GAP = ProvenanceGap(
    field="aerobicity",
    reason=ProvenanceGapReason.not_reported_by_primary,
    looked_in=_LOOKED_IN,
    note="the culture vessel and aeration are not described",
)
REFERENCE_BOUNDARIES_GAP = ProvenanceGap(
    field="boundaries",
    reason=ProvenanceGapReason.not_reported_by_primary,
    looked_in=_LOOKED_IN,
    note="the release is one map of the unperturbed strain in one condition; no "
    "separate reference map exists, and the record itself is the wild type",
)


# --------------------------------------------------------------------------- #
# Mirror
# --------------------------------------------------------------------------- #
def _data_root() -> str:
    from dotenv import load_dotenv

    load_dotenv()
    return os.environ["DATA_ROOT"]


def raw_mirror_dir(data_root: str | None = None) -> Path:
    """``$DATA_ROOT/torchcell-raw/nagalakshmiTranscriptionalLandscapeYeast2008``."""
    return Path(data_root or _data_root()) / RAW_DIR_REL


def load_manifest(data_root: str | None = None) -> Manifest:
    """Read the raw mirror's ``manifest.json``."""
    return Manifest.model_validate_json(
        (raw_mirror_dir(data_root) / "manifest.json").read_text()
    )


def manifest_sha256(manifest: Manifest, relpath: str) -> str:
    """The recorded sha256 of one mirror file."""
    for record in manifest.files:
        if record.path == relpath:
            return record.sha256
    raise KeyError(f"{relpath} is not in the raw-mirror manifest")


def audit_quotes(data_root: str | None = None) -> list[str]:
    """Names of sourced values whose quote is NOT in its sha256-pinned OCR file."""
    library_root = Path(data_root or _data_root()) / LIBRARY_DIR_REL
    return [
        name
        for name, sv in SOURCED_VALUES.items()
        if not audit_sourced_value(sv, library_root).passed
    ]


# --------------------------------------------------------------------------- #
# Reading Table S4
# --------------------------------------------------------------------------- #
class ReleaseShapeError(ValueError):
    """Table S4 does not have the shape this loader pins."""


class _Sheet(Protocol):
    """The part of an ``xlrd`` sheet the reader uses."""

    nrows: int
    ncols: int

    def cell_type(self, rowx: int, colx: int) -> int:
        """The xlrd cell type code."""
        ...

    def cell_value(self, rowx: int, colx: int) -> Any:
        """The cell's value."""
        ...


class ReleasedOrfRow(BaseModel):
    """One ORF row of Table S4, every column as printed; an empty cell is ``None``."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str
    chromosome: str
    sgd_start: int
    sgd_end: int
    five_prime_utr_start: int | None
    three_prime_utr_end: int | None
    five_prime_utr_length: int | None
    five_prime_utr_flag: str | None
    three_prime_utr_length: int | None
    transcription_level_log2: float | None

    @property
    def has_boundary(self) -> bool:
        """Whether the row prints a called 5' end, a called 3' end or both."""
        return (
            self.five_prime_utr_start is not None
            or self.three_prime_utr_end is not None
        )


def _text(sheet: _Sheet, row: int, col: int) -> str:
    """A text cell, verbatim; anything else is a shape error."""
    if sheet.cell_type(row, col) != xlrd.XL_CELL_TEXT:
        raise ReleaseShapeError(
            f"Table S4 row {row + 1} column {TABLE_S4_HEADER[col]!r}: expected text"
        )
    value = str(sheet.cell_value(row, col))
    if not value or value != value.strip():
        raise ReleaseShapeError(
            f"Table S4 row {row + 1} column {TABLE_S4_HEADER[col]!r}: blank or "
            f"padded text {value!r}"
        )
    return value


def _number(sheet: _Sheet, row: int, col: int) -> float | None:
    """A numeric cell as a float, ``None`` for an empty cell."""
    cell_type = sheet.cell_type(row, col)
    if cell_type in (xlrd.XL_CELL_EMPTY, xlrd.XL_CELL_BLANK):
        return None
    if cell_type != xlrd.XL_CELL_NUMBER:
        raise ReleaseShapeError(
            f"Table S4 row {row + 1} column {TABLE_S4_HEADER[col]!r}: expected a "
            "number or an empty cell"
        )
    return float(sheet.cell_value(row, col))


def _integer(sheet: _Sheet, row: int, col: int) -> int | None:
    """A numeric cell that holds a whole number, ``None`` for an empty cell."""
    value = _number(sheet, row, col)
    if value is None:
        return None
    if value != int(value):
        raise ReleaseShapeError(
            f"Table S4 row {row + 1} column {TABLE_S4_HEADER[col]!r}: {value} is "
            "not a whole number"
        )
    return int(value)


def _required_integer(sheet: _Sheet, row: int, col: int) -> int:
    """A whole-number cell that the release fills on every row."""
    value = _integer(sheet, row, col)
    if value is None:
        raise ReleaseShapeError(
            f"Table S4 row {row + 1} column {TABLE_S4_HEADER[col]!r}: empty"
        )
    return value


def read_table_s4(sheet: _Sheet, n_rows: int) -> list[ReleasedOrfRow]:
    """Every ORF row of the Table S4 sheet, in release order.

    The title, the header and the row count are pinned, so a re-released workbook is
    refused instead of read as this one. The ``5'-UTR_length`` column holds a number
    or a text flag; every other cell is typed by its column.
    """
    if sheet.ncols != len(TABLE_S4_HEADER):
        raise ReleaseShapeError(
            f"Table S4 has {sheet.ncols} columns, expected {len(TABLE_S4_HEADER)}"
        )
    if sheet.cell_value(TITLE_ROW, 0) != TABLE_S4_TITLE:
        raise ReleaseShapeError(
            f"Table S4 title is {sheet.cell_value(TITLE_ROW, 0)!r}, expected "
            f"{TABLE_S4_TITLE!r}"
        )
    header = tuple(sheet.cell_value(HEADER_ROW, col) for col in range(sheet.ncols))
    if header != TABLE_S4_HEADER:
        raise ReleaseShapeError(f"Table S4 header is {header!r}")
    if sheet.nrows - FIRST_DATA_ROW != n_rows:
        raise ReleaseShapeError(
            f"Table S4 has {sheet.nrows - FIRST_DATA_ROW} ORF rows, expected {n_rows}"
        )
    rows: list[ReleasedOrfRow] = []
    for row in range(FIRST_DATA_ROW, sheet.nrows):
        length: int | None = None
        flag: str | None = None
        if sheet.cell_type(row, 6) == xlrd.XL_CELL_TEXT:
            flag = _text(sheet, row, 6)
        else:
            length = _integer(sheet, row, 6)
        rows.append(
            ReleasedOrfRow(
                name=_text(sheet, row, 0),
                chromosome=_text(sheet, row, 1),
                sgd_start=_required_integer(sheet, row, 2),
                sgd_end=_required_integer(sheet, row, 3),
                five_prime_utr_start=_integer(sheet, row, 4),
                three_prime_utr_end=_integer(sheet, row, 5),
                five_prime_utr_length=length,
                five_prime_utr_flag=flag,
                three_prime_utr_length=_integer(sheet, row, 7),
                transcription_level_log2=_number(sheet, row, 8),
            )
        )
    return rows


def table_s4_rows(
    raw_dir: str | Path, *, member_sha256: str | None = None, n_rows: int | None = None
) -> list[ReleasedOrfRow]:
    """Read Table S4 out of the zip under ``raw_dir``, verifying the member's digest.

    ``member_sha256`` and ``n_rows`` default to the module pins, read at call time.
    """
    expected = TABLE_S4_SHA256 if member_sha256 is None else member_sha256
    with zipfile.ZipFile(osp.join(str(raw_dir), ZIP_FILENAME)) as archive:
        data = archive.read(TABLE_S4_MEMBER)
    digest = hashlib.sha256(data).hexdigest()
    if digest != expected:
        raise ReleaseShapeError(
            f"{TABLE_S4_MEMBER} in {ZIP_FILENAME} has sha256 {digest}, pinned "
            f"{expected}"
        )
    book = xlrd.open_workbook(file_contents=data)
    return read_table_s4(
        book.sheet_by_index(0), N_RELEASED_ROWS if n_rows is None else n_rows
    )


def transcription_levels(rows: list[ReleasedOrfRow]) -> dict[str, float]:
    """``{released ORF name: log2 level}`` for every row that prints a level."""
    levels: dict[str, float] = {}
    for row in rows:
        if row.transcription_level_log2 is None:
            continue
        if row.name in levels:
            raise ReleaseShapeError(f"Table S4 prints {row.name} twice with a level")
        levels[row.name] = row.transcription_level_log2
    return levels


def boundary_call(row: ReleasedOrfRow) -> TranscriptBoundaryCall:
    """One row with a called end as a call on its annotated ORF.

    The table prints the start codon's coordinate first, so the printed order is the
    strand; the locus stores the lower coordinate first and the strand beside it.
    """
    strand: Literal["+", "-"] = "+" if row.sgd_start < row.sgd_end else "-"
    return TranscriptBoundaryCall(
        gene=row.name,
        chromosome=row.chromosome,
        start=min(row.sgd_start, row.sgd_end),
        end=max(row.sgd_start, row.sgd_end),
        strand=strand,
        five_prime_end=row.five_prime_utr_start,
        three_prime_end=row.three_prime_utr_end,
        five_prime_utr_length=row.five_prime_utr_length,
        three_prime_utr_length=row.three_prime_utr_length,
        five_prime_utr_flag=row.five_prime_utr_flag,
    )


def boundary_calls(rows: list[ReleasedOrfRow]) -> list[TranscriptBoundaryCall]:
    """A call for every row that prints a 5' end, a 3' end or both, in order."""
    return [boundary_call(row) for row in rows if row.has_boundary]


# --------------------------------------------------------------------------- #
# Record parts
# --------------------------------------------------------------------------- #
def nagalakshmi_media() -> Media:
    """Liquid YPAD: the library composition with the SOM's sentence attached.

    The library ``YPAD`` object is the solid form; the sequenced culture was grown to
    OD600 1.0, so this is that composition in the liquid state (the Puddu 2019
    precedent).
    """
    return Media(
        name="YPAD (YPD + adenine), liquid",
        state="liquid",
        is_synthetic=False,
        base_medium="YPAD",
        components=list(YPAD.components),
        provenance=[*YPAD.provenance, SOURCED_VALUES["culture"]],
    )


def nagalakshmi_environment() -> Environment:
    """YPAD batch culture at 30 C in mid exponential phase; oxygen is a typed gap."""
    return Environment(
        media=nagalakshmi_media(),
        temperature=Temperature(value=TEMPERATURE_C),
        growth_phase=CultureGrowthPhase.exponential,
        aerobicity=None,
        provenance_gaps=[AEROBICITY_GAP],
    )


def nagalakshmi_background() -> EukaryoticStrainBackground:
    """BY4741, whose four deletions the SOM states."""
    return standard_background(
        BACKGROUND_STRAIN, provenance=[SOURCED_VALUES["culture"]]
    )


def reference_genome() -> StrainReferenceGenome:
    """BY4741 on the S288C R64 assembly set."""
    return StrainReferenceGenome(
        species="Saccharomyces cerevisiae",
        strain=BACKGROUND_STRAIN,
        ploidy="haploid",
        background=nagalakshmi_background(),
        assembly_set=SGD_S288C_R64,
        assembly_accession=SGD_S288C_R64_GENBANK_ACCESSION,
    )


def released_genome_build() -> ReleasedGenomeBuild:
    """The build the reads were mapped to, counted as SGD counts."""
    return ReleasedGenomeBuild(
        name=GENOME_BUILD, coordinate_convention=CoordinateConvention.one_based_closed
    )


def table_s4_ref() -> ArtifactRef:
    """The sha256-pinned zip and the workbook inside it that the records are read from."""
    return ArtifactRef(
        tier="raw",
        key=CITATION_KEY,
        path=ZIP_RELPATH,
        member=TABLE_S4_MEMBER,
        sha256=ZIP_SHA256,
        bytes=ZIP_BYTES,
        media_type="application/zip",
    )


def expression_phenotype(levels: dict[str, float]) -> RNASeqLogExpressionPhenotype:
    """The released transcription levels as one log2 expression vector."""
    return RNASeqLogExpressionPhenotype(
        expression_log2=levels, measurement_type=MEASUREMENT_TYPE
    )


def boundary_phenotype(
    calls: list[TranscriptBoundaryCall],
) -> TranscriptBoundaryPhenotype:
    """The released transcript ends as one call set tied to Table S4."""
    return TranscriptBoundaryPhenotype(
        genome_build=released_genome_build(), boundaries=calls, call_ref=table_s4_ref()
    )


def reference_boundary_phenotype() -> TranscriptBoundaryPhenotype:
    """No separate reference map exists: a typed gap on the calls."""
    return TranscriptBoundaryPhenotype(
        genome_build=released_genome_build(),
        boundaries=None,
        provenance_gaps=[REFERENCE_BOUNDARIES_GAP],
    )


def publication() -> Publication:
    """The Science paper."""
    return Publication(doi=PAPER_DOI, doi_url=f"https://doi.org/{PAPER_DOI}")


# --------------------------------------------------------------------------- #
# Count accounting
# --------------------------------------------------------------------------- #
class ReleaseLedger(BaseModel):
    """Table S4's rows against what one class stores, and the tables left out."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    citation_key: str
    dataset: str
    table: str
    table_sha256: str
    released_rows: int
    rows_with_level: int
    rows_without_level: int
    rows_with_boundary: int
    rows_without_boundary: int
    rows_with_five_prime_end: int
    rows_with_three_prime_end: int
    rows_with_five_prime_flag: int
    rows_with_neither: int
    stored_records: int
    stored_values: int
    held_out_tables: tuple[HeldOutTable, ...]

    @model_validator(mode="after")
    def _accounted(self) -> ReleaseLedger:
        """Every released row is a stored value or a row that prints none."""
        if self.rows_with_level + self.rows_without_level != self.released_rows:
            raise ValueError("level rows do not add up to the released rows")
        if self.rows_with_boundary + self.rows_without_boundary != self.released_rows:
            raise ValueError("boundary rows do not add up to the released rows")
        if self.stored_values not in (self.rows_with_level, self.rows_with_boundary):
            raise ValueError(
                f"{self.stored_values} stored values is neither the "
                f"{self.rows_with_level} level rows nor the "
                f"{self.rows_with_boundary} boundary rows"
            )
        if self.stored_records != 1:
            raise ValueError("one record per released table and quantity")
        return self


def release_ledger(
    dataset: str, rows: list[ReleasedOrfRow], stored_values: int, table_sha256: str
) -> ReleaseLedger:
    """The accounting of one built class against the rows it read."""
    with_level = sum(1 for row in rows if row.transcription_level_log2 is not None)
    with_boundary = sum(1 for row in rows if row.has_boundary)
    return ReleaseLedger(
        citation_key=CITATION_KEY,
        dataset=dataset,
        table=TABLE_S4_MEMBER,
        table_sha256=table_sha256,
        released_rows=len(rows),
        rows_with_level=with_level,
        rows_without_level=len(rows) - with_level,
        rows_with_boundary=with_boundary,
        rows_without_boundary=len(rows) - with_boundary,
        rows_with_five_prime_end=sum(
            1 for row in rows if row.five_prime_utr_start is not None
        ),
        rows_with_three_prime_end=sum(
            1 for row in rows if row.three_prime_utr_end is not None
        ),
        rows_with_five_prime_flag=sum(
            1 for row in rows if row.five_prime_utr_flag is not None
        ),
        rows_with_neither=sum(
            1
            for row in rows
            if row.transcription_level_log2 is None and not row.has_boundary
        ),
        stored_records=1,
        stored_values=stored_values,
        held_out_tables=HELD_OUT_TABLES,
    )


# --------------------------------------------------------------------------- #
# Datasets
# --------------------------------------------------------------------------- #
class _Nagalakshmi2008Dataset(ExperimentDataset):
    """Shared retrieval and build of the two Nagalakshmi 2008 classes."""

    organism = Organism.scerevisiae
    #: Every record is the unperturbed BY4741 strain.
    has_gene_perturbations = False

    def __init__(
        self,
        root: str,
        io_workers: int = 0,
        transform: Callable[..., Any] | None = None,
        pre_transform: Callable[..., Any] | None = None,
        **kwargs: Any,
    ) -> None:
        """Initialize; no genome is read, the released ORF names are the keys."""
        super().__init__(root, io_workers, transform, pre_transform, **kwargs)

    @property
    def raw_file_names(self) -> list[str]:
        """The zip of Tables S2 to S6, the only file this loader consumes."""
        return [ZIP_FILENAME]

    def download(self) -> None:
        """Link the zip out of the raw mirror, sha256-verified.

        The mirror manifest must record the digest this loader pins
        (``ManifestPinMismatchError`` otherwise).
        """
        data_root = _data_root()
        manifest = load_manifest(data_root)
        os.makedirs(self.raw_dir, exist_ok=True)
        check_manifest_pin(
            ZIP_RELPATH, manifest_sha256(manifest, ZIP_RELPATH), RAW_PINS[ZIP_FILENAME]
        )
        link_verified(
            raw_mirror_dir(data_root) / ZIP_RELPATH,
            osp.join(self.raw_dir, ZIP_FILENAME),
            RAW_PINS[ZIP_FILENAME],
        )
        log.info("Nagalakshmi 2008 zip linked into %s (sha256 verified)", self.raw_dir)

    def _record(
        self, rows: list[ReleasedOrfRow]
    ) -> tuple[Experiment, ExperimentReference, int]:
        """The one experiment, its reference and the number of values it stores."""
        raise NotImplementedError

    @post_process
    def process(self) -> None:
        """Build the one record of this class from Table S4 and write its ledger."""
        verify_raw_files(self.raw_dir, dict(RAW_PINS))
        rows = table_s4_rows(self.raw_dir)
        experiment, reference, stored_values = self._record(rows)
        os.makedirs(self.preprocess_dir, exist_ok=True)
        os.makedirs(self.processed_dir, exist_ok=True)
        env, interned_env = self._open_write_lmdb(osp.join(self.processed_dir, "lmdb"))
        with env.begin(write=True) as txn, interned_env.begin(write=True) as itxn:
            txn.put(
                b"0", self._intern_record(experiment, reference, publication(), itxn)
            )
        env.close()
        interned_env.close()
        ledger = release_ledger(self.name, rows, stored_values, TABLE_S4_SHA256)
        with open(osp.join(self.preprocess_dir, "release_ledger.json"), "w") as handle:
            json.dump(ledger.model_dump(mode="json"), handle, indent=2)
        log.info(
            "%s: 1 record carrying %d of %d released rows",
            self.name,
            ledger.stored_values,
            ledger.released_rows,
        )

    def preprocess_raw(self, df: Any, preprocess: dict[str, Any] | None = None) -> Any:
        """Preprocessing is handled inside process() for this dataset."""
        return df

    def create_experiment(self) -> None:
        """Experiment construction is handled inline in process() for this dataset."""
        raise NotImplementedError(f"{type(self).__name__} builds records in process()")


@register_dataset
class RnaSeqLogExpressionNagalakshmi2008Dataset(_Nagalakshmi2008Dataset):
    """Nagalakshmi 2008 transcription levels: 1 record, 5,099 ORFs, log2 tag count."""

    organism = Organism.scerevisiae

    def __init__(
        self,
        root: str = "data/torchcell/rnaseq_log_expression_nagalakshmi2008",
        io_workers: int = 0,
        transform: Callable[..., Any] | None = None,
        pre_transform: Callable[..., Any] | None = None,
        **kwargs: Any,
    ) -> None:
        """Build or load the store under ``root``."""
        super().__init__(root, io_workers, transform, pre_transform, **kwargs)

    @property
    def experiment_class(self) -> type[Experiment]:
        """Experiment schema class produced by this dataset."""
        return RNASeqLogExpressionExperiment

    @property
    def reference_class(self) -> type[ExperimentReference]:
        """Experiment-reference schema class produced by this dataset."""
        return RNASeqLogExpressionExperimentReference

    def _record(
        self, rows: list[ReleasedOrfRow]
    ) -> tuple[Experiment, ExperimentReference, int]:
        """The level vector of the one culture, which is also its own reference."""
        levels = transcription_levels(rows)
        environment = nagalakshmi_environment()
        experiment = RNASeqLogExpressionExperiment(
            dataset_name=self.name,
            genotype=Genotype(perturbations=[]),
            environment=environment,
            phenotype=expression_phenotype(levels),
        )
        reference = RNASeqLogExpressionExperimentReference(
            dataset_name=self.name,
            genome_reference=reference_genome(),
            environment_reference=environment,
            phenotype_reference=expression_phenotype(levels),
        )
        return experiment, reference, len(experiment.phenotype.expression_log2)


@register_dataset
class TranscriptBoundaryNagalakshmi2008Dataset(_Nagalakshmi2008Dataset):
    """Nagalakshmi 2008 transcript ends: 1 record, 5,238 ORFs with a called end."""

    organism = Organism.scerevisiae

    def __init__(
        self,
        root: str = "data/torchcell/transcript_boundary_nagalakshmi2008",
        io_workers: int = 0,
        transform: Callable[..., Any] | None = None,
        pre_transform: Callable[..., Any] | None = None,
        **kwargs: Any,
    ) -> None:
        """Build or load the store under ``root``."""
        super().__init__(root, io_workers, transform, pre_transform, **kwargs)

    @property
    def experiment_class(self) -> type[Experiment]:
        """Experiment schema class produced by this dataset."""
        return TranscriptBoundaryExperiment

    @property
    def reference_class(self) -> type[ExperimentReference]:
        """Experiment-reference schema class produced by this dataset."""
        return TranscriptBoundaryExperimentReference

    def _record(
        self, rows: list[ReleasedOrfRow]
    ) -> tuple[Experiment, ExperimentReference, int]:
        """The call set of the one culture; its reference gaps the calls."""
        calls = boundary_calls(rows)
        environment = nagalakshmi_environment()
        experiment = TranscriptBoundaryExperiment(
            dataset_name=self.name,
            genotype=Genotype(perturbations=[]),
            environment=environment,
            phenotype=boundary_phenotype(calls),
        )
        reference = TranscriptBoundaryExperimentReference(
            dataset_name=self.name,
            genome_reference=reference_genome(),
            environment_reference=environment,
            phenotype_reference=reference_boundary_phenotype(),
        )
        return experiment, reference, len(calls)


def verify_build(dataset_root: str, data_root: str | None = None) -> Any:
    """L0-L4 report for a built store (``build_dataset_lmdb --verify`` calls this).

    The module builds two stores, so the gate is picked by the store root's basename
    and a root that is neither store is refused.
    """
    from torchcell.verification import runners

    name = osp.basename(osp.normpath(dataset_root))
    root = data_root or _data_root()
    if name in runners.RNASEQ_DATASETS:
        return runners.verify_rnaseq_store(name, root, abs_root=dataset_root)
    if name in runners.TRANSCRIPT_BOUNDARY_DATASETS:
        return runners.verify_transcript_boundary_dataset(
            name, root, abs_root=dataset_root
        )
    raise ValueError(
        f"{dataset_root} is not a Nagalakshmi 2008 store: expected a root named "
        "rnaseq_log_expression_nagalakshmi2008 or transcript_boundary_nagalakshmi2008"
    )


def main() -> None:
    """Build or load both stores and print each record's summary."""
    data_root = _data_root()
    expression = RnaSeqLogExpressionNagalakshmi2008Dataset(
        root=osp.join(data_root, "data/torchcell/rnaseq_log_expression_nagalakshmi2008")
    )
    boundaries = TranscriptBoundaryNagalakshmi2008Dataset(
        root=osp.join(data_root, "data/torchcell/transcript_boundary_nagalakshmi2008")
    )
    for dataset in (expression, boundaries):
        print(f"{type(dataset).__name__}: len = {len(dataset)}")


if __name__ == "__main__":
    main()
