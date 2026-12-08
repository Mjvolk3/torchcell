# torchcell/datasets/scerevisiae/pelechano2013
# [[torchcell.datasets.scerevisiae.pelechano2013]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/datasets/scerevisiae/pelechano2013
# Test file: tests/torchcell/datasets/scerevisiae/test_pelechano2013.py
"""Pelechano 2013: the transcript isoforms of wild-type S. cerevisiae by TIF-Seq.

Pelechano V, Wei W, Steinmetz LM. "Extensive transcriptional heterogeneity revealed
by isoform profiling." Nature 497:127-131 (2013), doi:10.1038/nature12121.

What was measured. Capped, polyadenylated RNA is converted to full-length cDNA,
circularized, and the junction of the two ends is sequenced as a read pair, so one
pair gives the 5' end and the 3' end of one RNA molecule. A transcript isoform (TIF)
is one distinct pair of ends; a major transcript isoform (mTIF) is the representative
of a cluster of isoforms whose ends co-occur within 5 nucleotides.

What is released, and what is stored. Two Supplementary Data tables, each a
space-separated text file in a zip with a header and eight columns (``chr strand t5
t3 ypd gal type name``):

- Supplementary Data 1, every TIF: 1,881,560 rows (``si/si6.zip``, ``S1_TIFs.txt``).
- Supplementary Data 2, the mTIFs: 371,087 rows (``si/si7.zip``,
  ``S2_tcd_mTIFAnno.txt``).

Each row carries two measurements, the read count in glucose (``ypd``) and the read
count in galactose (``gal``), which are two cultures in two media. One record is one
released table in one condition: a ``TranscriptIsoformExperiment`` whose phenotype
carries every row of the table as a ``TranscriptIsoformCall`` with that condition's
count, in release order. The store therefore holds 4 records (TIF in YPD, TIF in
YPGal, mTIF in YPD, mTIF in YPGal) carrying 2 x (1,881,560 + 371,087) = 4,505,294
calls, one per released (row, condition) value. No row is filtered, merged or
deduplicated, and a count the release prints as 0 is stored as 0.

The two tables are both stored because both were released: an mTIF count is the
count of its cluster, not of the single TIF with the same ends (168,372 of the
371,087 mTIF coordinate pairs appear in Supplementary Data 1, 69,042 of them with the
same two counts), so neither table is derived here from the other.

The annotation columns are stored as printed. ``type`` is one of nine class labels.
``name`` is the feature the authors assign: Supplementary Data 1 prints an empty
field for the classes that name no single feature (845,991 rows, stored as ``None``)
and Supplementary Data 2 prints ``NA`` for them (34,129 rows, stored as ``"NA"``).

What the release carries that is not stored here: the eight other Supplementary Data
files of the same SI (Supplementary Data 3 to 10, 11,250 rows) are analyses derived from these two tables (per-ORF
summaries, test statistics, lists of gene pairs and uORFs), not measurements of a
sample, and are listed with their row counts in ``DERIVED_SI_TABLES``.

Genotype. One strain, SLS045, the wild type: no perturbation. The paper states it is
diploid in the S288c background and homozygous for GAL2; that statement is kept
verbatim on the background.

Environment. Liquid YPD or YPGal, harvested in mid-log phase. The growth temperature
and the oxygen regime are not stated in the paper or the Supplementary Information,
so both are typed gaps.

Coordinates. Positions are on the build the Methods name ("SGD R64"), stored as that
released name. ``t5`` is the 5' end and ``t3`` the poly(A) site, so a minus-strand
row has ``t5 > t3``. No genome is consulted anywhere in this module.
"""

from __future__ import annotations

import json
import logging
import os
import os.path as osp
import zipfile
from pathlib import Path
from typing import Any, Literal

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
from torchcell.datamodels.media import YP_GALACTOSE, YPD_LIQUID, restated
from torchcell.datamodels.schema import (
    CultureGrowthPhase,
    Environment,
    EukaryoticStrainBackground,
    Experiment,
    ExperimentReference,
    Genotype,
    Media,
    Publication,
    StrainReferenceGenome,
    TranscriptIsoformCall,
    TranscriptIsoformExperiment,
    TranscriptIsoformExperimentReference,
    TranscriptIsoformPhenotype,
    TranscriptIsoformSetKind,
)
from torchcell.datasets.dataset_registry import register_dataset
from torchcell.literature.manifest import Manifest
from torchcell.sequence import GeneSet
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
# Pins
# --------------------------------------------------------------------------- #
CITATION_KEY = "pelechanoExtensiveTranscriptionalHeterogeneity2013"
PAPER_DOI = "10.1038/nature12121"
PAPER_TITLE = "Extensive transcriptional heterogeneity revealed by isoform profiling"
RAW_DIR_REL = f"torchcell-raw/{CITATION_KEY}"
GEO_SERIES = "GSE39128"

#: MinerU OCR of the article PDF, in the literature mirror.
PAPER_MD = "paper.md"
PAPER_MD_SHA256 = "98f0c65d3a2276b84069c42838d34dbcb8ddb716f538e9a60a7503e52f7ed741"
#: MinerU OCR of the Supplementary Information PDF (Supplementary Methods, Figures,
#: Tables S1-S5 and the Supplementary Data legends), in the literature mirror.
SI_MD = "si/si1.md"
SI_MD_SHA256 = "904a7e760affe82582274f1703b1dbca55488eaf7321bee7a32bc794aca951b1"

STRAIN = "SLS045"
GENOME_BUILD = "SGD R64"
#: The header line of both released tables.
HEADER = "chr strand t5 t3 ypd gal type name"
#: Columns before the annotation: chr, strand, t5, t3, ypd, gal.
N_FIXED_COLUMNS = 6
#: The nine class labels the ``type`` column prints, verbatim. A label holds spaces
#: and the file is space-separated, so a row is split on this closed list; a row with
#: any other label is a shape error.
ANNOTATION_CLASSES: tuple[str, ...] = (
    "Covering one intact ORF",
    "Overlap 3' of one ORF",
    "Overlap 5' of one ORF",
    "Intergenic transcripts",
    "Covering >=2 ORFs",
    "Overlap >=2 ORFs",
    "Internal transcripts",
    "SUT",
    "CUT/XUT",
)

#: A check made once against a file that is NOT in the mirror and is not read here:
#: GEO GSE39128_tsedall.txt.gz (2,502,656 rows; columns ypd, gal, lypd, lgal, nypd,
#: ngal). For every one of the 1,881,560 rows of Supplementary Data 1, ``ypd`` equals
#: GEO ``ypd + lypd`` and ``gal`` equals GEO ``gal + lgal``, and the rows of
#: Supplementary Data 1 are exactly the GEO rows with ``ypd + gal + lypd + lgal > 0``.
GEO_TSEDALL_URL = (
    "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE39nnn/GSE39128/suppl/"
    "GSE39128_tsedall.txt.gz"
)
GEO_TSEDALL_SHA256 = "e54b10f3c4c786fdf400c5e7e7373a442a26b1223ae8db3de0e2c6629ed43fbb"


class ReleasedTable(BaseModel):
    """One released table: which list it is, where it is mirrored, and its pins."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    isoform_set_kind: TranscriptIsoformSetKind
    supplementary_data: str
    relpath: str
    filename: str
    sha256: str
    member: str
    member_bytes: int
    n_rows: int


TIF_TABLE = ReleasedTable(
    isoform_set_kind=TranscriptIsoformSetKind.unique,
    supplementary_data="Supplementary Data 1",
    relpath="si/si6.zip",
    filename="si6.zip",
    sha256="1491ce605c10752710c689ab364c6a68f5191a5289eeafe9aa1c2f1db5199fa6",
    member="S1_TIFs.txt",
    member_bytes=94536059,
    n_rows=1881560,
)
MTIF_TABLE = ReleasedTable(
    isoform_set_kind=TranscriptIsoformSetKind.major,
    supplementary_data="Supplementary Data 2",
    relpath="si/si7.zip",
    filename="si7.zip",
    sha256="e3dd8c2d939cbd6ac9104073feeefa08a0fe4005d3e57d402a1593b8de682eaa",
    member="S2_tcd_mTIFAnno.txt",
    member_bytes=19687401,
    n_rows=371087,
)
RELEASED_TABLES: tuple[ReleasedTable, ...] = (TIF_TABLE, MTIF_TABLE)


class Condition(BaseModel):
    """One culture condition: the count column it is released in, and its samples."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    column: str
    medium: str
    n_biological_replicates: int
    n_libraries: int


#: Supplementary Table S1: YPD has 2 biological replicates in 6 libraries plus 2
#: libraries enriched for long molecules from the same 2 replicates; YPGal has 4
#: biological replicates in 6 libraries plus 2 long-molecule libraries from 2 of them.
YPD_CONDITION = Condition(
    column="ypd", medium="YPD", n_biological_replicates=2, n_libraries=8
)
GAL_CONDITION = Condition(
    column="gal", medium="YPGal", n_biological_replicates=4, n_libraries=8
)
CONDITIONS: tuple[Condition, ...] = (YPD_CONDITION, GAL_CONDITION)

#: Record order of the store: tables in release order, and within a table the count
#: columns in file order. Index 0 TIF/YPD, 1 TIF/YPGal, 2 mTIF/YPD, 3 mTIF/YPGal.
RECORD_PLAN: tuple[tuple[ReleasedTable, Condition], ...] = tuple(
    (table, condition) for table in RELEASED_TABLES for condition in CONDITIONS
)

N_RELEASED_ROWS = sum(table.n_rows for table in RELEASED_TABLES)
N_RECORDS = len(RECORD_PLAN)
N_STORED_CALLS = N_RELEASED_ROWS * len(CONDITIONS)

#: The other data files of the same SI, with their data-row counts. Each is an
#: analysis computed from the two isoform tables, not a measurement of a sample, so
#: none is a record here. Counted so the release is accounted for in full.
DERIVED_SI_TABLES: dict[str, tuple[str, int]] = {
    "si/si8.txt": ("Supplementary Data 3, number of mTIFs per ORF", 5211),
    "si/si9.txt": ("Supplementary Data 4, start and end interdependence", 382),
    "si/si10.txt": ("Supplementary Data 5, uORF/ORF pairs covered by mTIFs", 1191),
    "si/si11.txt": ("Supplementary Data 6, uORFs classified as dORFs", 192),
    "si/si2.txt": ("Supplementary Data 7, genes with TIFs skipping the first AUG", 153),
    "si/si3.txt": ("Supplementary Data 8, new stop codons by internal poly(A)", 1095),
    "si/si4.txt": ("Supplementary Data 9, tandem pairs with overlapping mTIFs", 2747),
    "si/si5.txt": ("Supplementary Data 10, pairs covered by bicistronic mTIFs", 279),
}


# --------------------------------------------------------------------------- #
# Provenance anchors
# --------------------------------------------------------------------------- #
def _sv(
    value: object,
    quote: str,
    *,
    uri: str = PAPER_MD,
    page: str | None = None,
    note: str | None = None,
) -> SourcedValue:
    """A SourcedValue pinned to a mirrored Pelechano 2013 OCR artifact."""
    return SourcedValue(
        value=value,
        provenance=Provenance(
            source_uri=uri,
            citation_key=CITATION_KEY,
            sha256=PAPER_MD_SHA256 if uri == PAPER_MD else SI_MD_SHA256,
            method="MinerU OCR of the article PDF (torchcell-library mirror)"
            if uri == PAPER_MD
            else "MinerU OCR of the Supplementary Information PDF "
            "(torchcell-library mirror)",
            page=page,
        ),
        quote=quote,
        note=note,
    )


SAMPLES_QUOTE = (
    "S. cerevisiae strain SLS045 (MATa/a GAL2/GAL2, S288c background) was grown to "
    "mid-log phase $(D_{600\\mathrm{nm}} \\approx 1)$ using either YPD (1% yeast "
    "extract, 2% peptone, 2% glucose) or YPGal (1% yeast extract, 2% peptone, 2% "
    "galactose)."
)
GENOME_QUOTE = (
    "The S288c S. cerevisiae genome (SGD R64, "
    "[http://www.yeastgenome.org](http://www.yeastgenome.org)), along with the "
    "sequences of the in vitro transcripts that were included as spike-in controls, "
    "were used as reference sequences."
)
TIF_QUOTE = (
    "we detected over 1.88 million unique transcript isoforms (TIFs) (or 776,874 "
    "supported by at least two sequencing reads, Supplementary Data 1) that are "
    "defined by a unique combination of 59 and 39 end sites at single-nucleotide "
    "resolution."
)
#: The count ``TIF_QUOTE`` prints for the unique isoforms with at least two reads; the
#: verification runner recomputes it from the stored ``ypd`` and ``gal`` records.
PAPER_TIFS_WITH_TWO_READS = 776874
MTIF_QUOTE = (
    "we clustered the transcripts with each of their 59 and 39 end sites "
    "co-occurring within 5 nucleotides, and selected the highest expressed TIF per "
    "cluster as the representative mTIF (major transcript isoform, see Methods), "
    "yielding 371,087 mTIFs genome-wide"
)
MTIF_READS_QUOTE = (
    "mTIFs were defined as connections between mTSS and mTTS supported by at least "
    "2 reads connecting the associated clusters. All TIFs that shared a given "
    "TSS/TTS cluster were assigned to the corresponding mTIF cluster."
)
LENGTH_FILTER_QUOTE = (
    "only TIFs with both ends mapping to the same chromosome with a length ranging "
    "from 40 to 5,000 bp were considered for further analysis."
)
S1_LEGEND_QUOTE = (
    "**Supplementary Data S1. TIFs identified in the wild-type strain in YPD and "
    "YPGal.**"
)
S2_LEGEND_QUOTE = (
    "**Supplementary Data S2. Major transcript isoforms (mTIFs) identified in the "
    "wild-type strain in YPD and YPGal.**"
)
REPLICATES_QUOTE = (
    "Multiple biological and technical replicates were performed, as shown in "
    "Supplementary Table S1."
)
TABLE_S1_YPD_QUOTE = "| YPD | SLS045 | YPD | 2 | 3 | 6 |"
TABLE_S1_GAL_QUOTE = "| GAL | SLS045 | YPGal | 4 | 2 | 6 |"
TABLE_S1_LONG_YPD_QUOTE = (
    "| long_YPD | SLS045 | YPD | 2 | 1 | 2 | Enriched for long molecules:"
    "ypd_bio1_lib4ypd_bio2_lib4 |"
)
TABLE_S1_LONG_GAL_QUOTE = (
    "| long_GAL | SLS045 | YPGal | 2 | 1 | 2 | Enriched for long molecules:"
    "ypgal_bio1_lib4ypgal_bio4_lib4 |"
)
GEO_QUOTE = (
    "The data reported in this paper have been deposited in GEO under accession "
    "number [GSE39128]"
)

_METHODS = "Methods"
_POOLING_NOTE = (
    "the count column pools the six standard libraries and the two libraries "
    "enriched for long molecules of this medium, and not the non-capped library: "
    f"checked row by row against {GEO_TSEDALL_URL} (sha256 {GEO_TSEDALL_SHA256}, "
    "not in the mirror and not read by the loader), where the released column equals "
    "the standard plus the long-molecule column on all 1,881,560 rows of "
    "Supplementary Data 1. The long-molecule libraries are of biological replicates "
    "already counted, so the replicate count is the row's own"
)

SOURCED_VALUES: dict[str, SourcedValue] = {
    "strain": _sv(
        "SLS045, diploid, GAL2/GAL2, S288c background",
        SAMPLES_QUOTE,
        page=f"{_METHODS}, 'Biological samples'",
        note="the OCR prints the mating type as 'MATa/a'; the two-allele notation "
        "(MATa/a, GAL2/GAL2) is what states the strain is diploid. Which of a/alpha "
        "or a/a the PDF prints is not recoverable from this text, so mating_type is a "
        "typed gap",
    ),
    "ypd": _sv(
        "YPD: 1% yeast extract, 2% peptone, 2% glucose",
        SAMPLES_QUOTE,
        page=f"{_METHODS}, 'Biological samples'",
    ),
    "ypgal": _sv(
        "YPGal: 1% yeast extract, 2% peptone, 2% galactose",
        SAMPLES_QUOTE,
        page=f"{_METHODS}, 'Biological samples'",
    ),
    "growth_phase": _sv(
        CultureGrowthPhase.exponential.value,
        SAMPLES_QUOTE,
        page=f"{_METHODS}, 'Biological samples'",
        note="'mid-log phase'; the harvest density (D600nm about 1) has no schema "
        "field and stays in this quote",
    ),
    "genome_build": _sv(
        GENOME_BUILD,
        GENOME_QUOTE,
        page=f"{_METHODS}, 'Sequencing read processing and alignment'",
        note="the released name, not an assembly-set id",
    ),
    "tif": _sv(TIF_TABLE.n_rows, TIF_QUOTE, page="main text"),
    "mtif": _sv(MTIF_TABLE.n_rows, MTIF_QUOTE, page="main text"),
    "mtif_reads": _sv(
        "an mTIF count is the reads connecting its two end clusters",
        MTIF_READS_QUOTE,
        page=f"{_METHODS}, 'TIF clustering and mTIF definition'",
    ),
    "length_filter": _sv(
        "40 to 5,000 bp",
        LENGTH_FILTER_QUOTE,
        page=f"{_METHODS}, 'Sequencing read processing and alignment'",
        note="the authors' own filter, applied before release; the released tables "
        "are stored whole",
    ),
    "s1_columns": _sv(
        HEADER, S1_LEGEND_QUOTE, uri=SI_MD, page="Supplementary Data legends"
    ),
    "s2_columns": _sv(
        HEADER, S2_LEGEND_QUOTE, uri=SI_MD, page="Supplementary Data legends"
    ),
    "replicates": _sv(
        "Supplementary Table S1",
        REPLICATES_QUOTE,
        uri=SI_MD,
        page="Supplementary Methods",
    ),
    "ypd_replicates": _sv(
        YPD_CONDITION.n_biological_replicates,
        TABLE_S1_YPD_QUOTE,
        uri=SI_MD,
        page="Supplementary Table S1",
        note=_POOLING_NOTE,
    ),
    "gal_replicates": _sv(
        GAL_CONDITION.n_biological_replicates,
        TABLE_S1_GAL_QUOTE,
        uri=SI_MD,
        page="Supplementary Table S1",
        note=_POOLING_NOTE,
    ),
    "ypd_long_libraries": _sv(
        2, TABLE_S1_LONG_YPD_QUOTE, uri=SI_MD, page="Supplementary Table S1"
    ),
    "gal_long_libraries": _sv(
        2, TABLE_S1_LONG_GAL_QUOTE, uri=SI_MD, page="Supplementary Table S1"
    ),
    "geo": _sv(GEO_SERIES, GEO_QUOTE, page="Author Information"),
}

_LOOKED_IN = Provenance(
    source_uri=SI_MD,
    citation_key=CITATION_KEY,
    sha256=SI_MD_SHA256,
    method="full read of the article and the Supplementary Information OCR",
)
_PAPER_PDF = Provenance(
    source_uri="paper.pdf",
    citation_key=CITATION_KEY,
    method="read the genotype in the article PDF's Methods, 'Biological samples'",
)

TEMPERATURE_GAP = ProvenanceGap(
    field="temperature",
    reason=ProvenanceGapReason.not_reported_by_primary,
    looked_in=_LOOKED_IN,
    note="no growth temperature is stated; every temperature in the Methods is of "
    "an enzymatic step on purified RNA or cDNA",
)
AEROBICITY_GAP = ProvenanceGap(
    field="aerobicity",
    reason=ProvenanceGapReason.not_reported_by_primary,
    looked_in=_LOOKED_IN,
    note="the culture vessel and aeration are not described",
)
MATING_TYPE_GAP = ProvenanceGap(
    field="mating_type",
    reason=ProvenanceGapReason.deferred_pending_source_review,
    looked_in=_LOOKED_IN,
    resolve_with=_PAPER_PDF,
    note="the OCR prints 'MATa/a', which reads as a/a or as a/alpha with the Greek "
    "letter lost; not chosen here",
)
REFERENCE_ISOFORMS_GAP = ProvenanceGap(
    field="isoforms",
    reason=ProvenanceGapReason.not_reported_by_primary,
    looked_in=_LOOKED_IN,
    note="the sequenced strain is the unperturbed wild type, so the record is itself "
    "the reference state of its condition; the release carries no separate "
    "reference profile",
)


# --------------------------------------------------------------------------- #
# Mirror
# --------------------------------------------------------------------------- #
def _data_root() -> str:
    from dotenv import load_dotenv

    load_dotenv()
    return os.environ["DATA_ROOT"]


def raw_mirror_dir(data_root: str | None = None) -> Path:
    """``$DATA_ROOT/torchcell-raw/pelechanoExtensiveTranscriptionalHeterogeneity2013``."""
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


# --------------------------------------------------------------------------- #
# Reading a released table
# --------------------------------------------------------------------------- #
class ReleaseShapeError(ValueError):
    """A released table does not have the shape this loader pins."""


class ReleasedRow(BaseModel):
    """One table row as printed: both count columns and the annotation."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    chromosome: str
    strand: Literal["+", "-"]
    t5: int
    t3: int
    ypd: int
    gal: int
    annotation_class: str
    name: str | None

    def count(self, column: str) -> int:
        """The read count of one condition's column (``ypd`` or ``gal``)."""
        if column == YPD_CONDITION.column:
            return self.ypd
        if column == GAL_CONDITION.column:
            return self.gal
        raise KeyError(f"no count column {column!r}")


def split_annotation(tail: str, line_number: int) -> tuple[str, str | None]:
    """Split the text after the six fixed columns into the class label and the name.

    The label is matched against ``ANNOTATION_CLASSES`` because it holds spaces. What
    follows it is the name: an empty field becomes ``None`` and any printed token,
    including ``NA``, is kept as printed.
    """
    for label in ANNOTATION_CLASSES:
        if tail == label:
            return label, None
        if tail.startswith(label + " "):
            name = tail[len(label) + 1 :]
            if " " in name:
                raise ReleaseShapeError(
                    f"line {line_number} has more than one name token: {tail!r}"
                )
            return label, name or None
    raise ReleaseShapeError(
        f"line {line_number} has an annotation class outside the pinned nine: {tail!r}"
    )


def parse_row(line: str, line_number: int) -> ReleasedRow:
    """One data line as a row: six fixed columns, then the class label and the name."""
    fields = line.split(" ", N_FIXED_COLUMNS)
    if len(fields) != N_FIXED_COLUMNS + 1:
        raise ReleaseShapeError(
            f"line {line_number} has {len(fields)} fields, expected at least "
            f"{N_FIXED_COLUMNS + 1}: {line!r}"
        )
    chromosome, strand, t5, t3, ypd, gal, tail = fields
    for column, value in (("t5", t5), ("t3", t3), ("ypd", ypd), ("gal", gal)):
        if not value.isdigit():
            raise ReleaseShapeError(
                f"line {line_number} has a non-integer {column} {value!r}"
            )
    if strand not in ("+", "-"):
        raise ReleaseShapeError(f"line {line_number} has strand {strand!r}")
    annotation_class, name = split_annotation(tail, line_number)
    return ReleasedRow(
        chromosome=chromosome,
        strand="+" if strand == "+" else "-",
        t5=int(t5),
        t3=int(t3),
        ypd=int(ypd),
        gal=int(gal),
        annotation_class=annotation_class,
        name=name,
    )


def parse_table(text: str, n_rows: int, source: str) -> list[ReleasedRow]:
    """Every data row of one released table, in file order; the row count is pinned.

    The text is the header, the rows and one final newline. A blank line inside the
    table is a shape error, not a row to skip: the release has none, and a silently
    skipped line is how a count drifts.
    """
    lines = text.split("\n")
    if lines[0] != HEADER:
        raise ReleaseShapeError(f"{source} header is {lines[0]!r}, expected {HEADER!r}")
    if lines[-1] != "":
        raise ReleaseShapeError(f"{source} does not end with a newline")
    rows = [
        parse_row(line, line_number)
        for line_number, line in enumerate(lines[1:-1], start=2)
    ]
    if len(rows) != n_rows:
        raise ReleaseShapeError(
            f"{source} holds {len(rows)} rows, the loader pins {n_rows}"
        )
    return rows


def read_table(zip_path: str | Path, table: ReleasedTable) -> list[ReleasedRow]:
    """The rows of one released zip, whose single member's name and size are pinned."""
    with zipfile.ZipFile(zip_path) as archive:
        names = archive.namelist()
        if names != [table.member]:
            raise ReleaseShapeError(
                f"{zip_path} holds {names}, expected [{table.member!r}]"
            )
        data = archive.read(table.member)
    if len(data) != table.member_bytes:
        raise ReleaseShapeError(
            f"{table.member} is {len(data)} bytes, the loader pins {table.member_bytes}"
        )
    return parse_table(data.decode("ascii"), table.n_rows, table.member)


# --------------------------------------------------------------------------- #
# Record parts
# --------------------------------------------------------------------------- #
def ypd_media() -> Media:
    """Liquid YPD under the library recipe, with the paper's own recipe sentence."""
    return restated(YPD_LIQUID, SOURCED_VALUES["ypd"])


def ypgal_media() -> Media:
    """Liquid YP + 2% galactose: the library's YP galactose components, as a culture."""
    return Media(
        name="YPGal (yeast extract / peptone / galactose), liquid",
        state="liquid",
        is_synthetic=False,
        base_medium="YP",
        components=list(YP_GALACTOSE.components),
        provenance=[*YP_GALACTOSE.provenance, SOURCED_VALUES["ypgal"]],
    )


def condition_environment(condition: Condition) -> Environment:
    """The batch culture of one condition; temperature and oxygen are typed gaps."""
    media = ypd_media() if condition.column == YPD_CONDITION.column else ypgal_media()
    return Environment(
        media=media,
        temperature=None,
        aerobicity=None,
        provenance_gaps=[TEMPERATURE_GAP, AEROBICITY_GAP],
    )


def sls045_background() -> EukaryoticStrainBackground:
    """SLS045 as the Methods state it: diploid, S288c background, GAL2/GAL2.

    The genotype is kept verbatim in ``genotype_statement``. No allele entry is
    written for GAL2: the paper names the allele and does not say how its sequence
    differs from the reference, and an allele entry asserts an edit.
    """
    return EukaryoticStrainBackground(
        name=STRAIN,
        reference_strain="S288C",
        assembly_set=SGD_S288C_R64,
        genotype_statement="MATa/a GAL2/GAL2",
        mating_type=None,
        ploidy="diploid",
        provenance=[SOURCED_VALUES["strain"]],
        provenance_gaps=[MATING_TYPE_GAP],
    )


def reference_genome() -> StrainReferenceGenome:
    """SLS045 on the S288C R64 assembly set, the background the paper states."""
    return StrainReferenceGenome(
        species="Saccharomyces cerevisiae",
        strain=STRAIN,
        ploidy="diploid",
        background=sls045_background(),
        assembly_set=SGD_S288C_R64,
        assembly_accession=SGD_S288C_R64_GENBANK_ACCESSION,
    )


def wild_type_genotype() -> Genotype:
    """The wild type: no perturbation."""
    return Genotype(perturbations=[])


def row_call(row: ReleasedRow, condition: Condition) -> TranscriptIsoformCall:
    """One released row as a call carrying one condition's read count."""
    return TranscriptIsoformCall(
        chromosome=row.chromosome,
        strand=row.strand,
        five_prime_end=row.t5,
        three_prime_end=row.t3,
        read_count=row.count(condition.column),
        annotation_class=row.annotation_class,
        annotated_feature=row.name,
    )


def table_phenotype(
    table: ReleasedTable, condition: Condition, rows: list[ReleasedRow]
) -> TranscriptIsoformPhenotype:
    """One released table in one condition as a phenotype."""
    return TranscriptIsoformPhenotype(
        isoform_set_kind=table.isoform_set_kind,
        genome_build=GENOME_BUILD,
        isoforms=[row_call(row, condition) for row in rows],
        n_samples=condition.n_biological_replicates,
        n_libraries=condition.n_libraries,
        growth_phase=CultureGrowthPhase.exponential,
    )


def reference_phenotype(
    isoform_set_kind: TranscriptIsoformSetKind,
) -> TranscriptIsoformPhenotype:
    """The reference profile, which the release does not carry apart from the record."""
    return TranscriptIsoformPhenotype(
        isoform_set_kind=isoform_set_kind,
        genome_build=GENOME_BUILD,
        isoforms=None,
        provenance_gaps=[REFERENCE_ISOFORMS_GAP],
    )


def publication() -> Publication:
    """The Nature paper."""
    return Publication(doi=PAPER_DOI, doi_url=f"https://doi.org/{PAPER_DOI}")


# --------------------------------------------------------------------------- #
# Count accounting
# --------------------------------------------------------------------------- #
class RecordLedger(BaseModel):
    """Released rows against stored calls, for one record."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    record_index: int
    isoform_set_kind: TranscriptIsoformSetKind
    supplementary_data: str
    relpath: str
    sha256: str
    column: str
    medium: str
    released_rows: int
    stored_calls: int
    calls_with_reads: int
    total_reads: int
    max_reads: int
    annotation_classes: dict[str, int]
    calls_without_name: int

    @model_validator(mode="after")
    def _every_row_is_stored(self) -> RecordLedger:
        """No released row is left out: stored calls equal released rows."""
        if self.stored_calls != self.released_rows:
            raise ValueError(
                f"{self.relpath} [{self.column}]: {self.released_rows} released rows "
                f"but {self.stored_calls} stored calls"
            )
        if sum(self.annotation_classes.values()) != self.stored_calls:
            raise ValueError(
                f"{self.relpath} [{self.column}]: per-class counts do not sum"
            )
        return self


class ReleaseLedger(BaseModel):
    """The whole release: one entry per record, and the totals a reader checks."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    citation_key: str
    records: list[RecordLedger]
    released_rows: int
    released_values: int
    stored_calls: int
    stored_records: int
    withheld_values: int
    derived_si_tables_not_stored: dict[str, int]

    @model_validator(mode="after")
    def _accounted(self) -> ReleaseLedger:
        """Totals are the sums of the per-record entries.

        Each entry already refuses a record whose stored calls differ from its
        released rows, so ``withheld_values`` can only be 0 here; it is written out
        so the ledger file states it.
        """
        if self.released_values != sum(e.released_rows for e in self.records):
            raise ValueError("released_values is not the sum of the records")
        if self.stored_calls != sum(e.stored_calls for e in self.records):
            raise ValueError("stored_calls is not the sum of the records")
        if self.stored_records != len(self.records):
            raise ValueError("one ledger entry per record")
        if self.withheld_values != self.released_values - self.stored_calls:
            raise ValueError("withheld_values is released minus stored")
        return self


def record_ledger(
    record_index: int,
    table: ReleasedTable,
    condition: Condition,
    rows: list[ReleasedRow],
    phenotype: TranscriptIsoformPhenotype,
) -> RecordLedger:
    """The accounting entry of one stored record."""
    calls = phenotype.isoforms or []
    classes: dict[str, int] = {}
    for call in calls:
        label = str(call.annotation_class)
        classes[label] = classes.get(label, 0) + 1
    counts = [call.read_count for call in calls]
    return RecordLedger(
        record_index=record_index,
        isoform_set_kind=table.isoform_set_kind,
        supplementary_data=table.supplementary_data,
        relpath=table.relpath,
        sha256=table.sha256,
        column=condition.column,
        medium=condition.medium,
        released_rows=len(rows),
        stored_calls=len(calls),
        calls_with_reads=sum(1 for count in counts if count > 0),
        total_reads=sum(counts),
        max_reads=max(counts, default=0),
        annotation_classes=classes,
        calls_without_name=sum(1 for call in calls if call.annotated_feature is None),
    )


# --------------------------------------------------------------------------- #
# Dataset
# --------------------------------------------------------------------------- #
@register_dataset
class TranscriptIsoformPelechano2013Dataset(ExperimentDataset):
    """Pelechano 2013 TIF-Seq: 4 records (2 tables x 2 media), 4,505,294 calls."""

    organism = Organism.scerevisiae
    #: The wild type carries no gene perturbation, so the gene set is empty.
    has_gene_perturbations = False

    def __init__(
        self,
        root: str = "data/torchcell/transcript_isoform_pelechano2013",
        io_workers: int = 0,
        transform: Any | None = None,
        pre_transform: Any | None = None,
        **kwargs: Any,
    ) -> None:
        """Build or load the store under ``root``. No genome is consulted."""
        super().__init__(root, io_workers, transform, pre_transform, **kwargs)

    @property
    def experiment_class(self) -> type[Experiment]:
        """Experiment schema class produced by this dataset."""
        return TranscriptIsoformExperiment

    @property
    def reference_class(self) -> type[ExperimentReference]:
        """Experiment-reference schema class produced by this dataset."""
        return TranscriptIsoformExperimentReference

    @property
    def raw_file_names(self) -> list[str]:
        """The two released zips, the only files this loader consumes."""
        return [table.filename for table in RELEASED_TABLES]

    def download(self) -> None:
        """Link both zips out of the raw mirror, sha256-verified.

        The mirror manifest must record the digest this loader pins
        (``ManifestPinMismatchError`` otherwise), so a re-deposited file with other
        bytes cannot be read as this release.
        """
        data_root = _data_root()
        manifest = load_manifest(data_root)
        os.makedirs(self.raw_dir, exist_ok=True)
        for table in RELEASED_TABLES:
            check_manifest_pin(
                table.relpath, manifest_sha256(manifest, table.relpath), table.sha256
            )
            link_verified(
                raw_mirror_dir(data_root) / table.relpath,
                osp.join(self.raw_dir, table.filename),
                table.sha256,
            )
        log.info("Pelechano 2013 tables linked into %s (sha256 verified)", self.raw_dir)

    @post_process
    def process(self) -> None:
        """Build one record per released table and condition, in ``RECORD_PLAN`` order."""
        verify_raw_files(
            self.raw_dir, {table.filename: table.sha256 for table in RELEASED_TABLES}
        )
        os.makedirs(self.preprocess_dir, exist_ok=True)
        genotype = wild_type_genotype()
        genome = reference_genome()
        pub = publication()
        entries: list[RecordLedger] = []
        idx = 0
        env, interned_env = self._open_write_lmdb(osp.join(self.processed_dir, "lmdb"))
        with env.begin(write=True) as txn, interned_env.begin(write=True) as itxn:
            for table in RELEASED_TABLES:
                rows = read_table(osp.join(self.raw_dir, table.filename), table)
                for condition in CONDITIONS:
                    environment = condition_environment(condition)
                    phenotype = table_phenotype(table, condition, rows)
                    experiment = TranscriptIsoformExperiment(
                        dataset_name=self.name,
                        genotype=genotype,
                        environment=environment,
                        phenotype=phenotype,
                    )
                    reference = TranscriptIsoformExperimentReference(
                        dataset_name=self.name,
                        genome_reference=genome,
                        environment_reference=environment,
                        phenotype_reference=reference_phenotype(table.isoform_set_kind),
                    )
                    txn.put(
                        f"{idx}".encode(),
                        self._intern_record(experiment, reference, pub, itxn),
                    )
                    entries.append(
                        record_ledger(idx, table, condition, rows, phenotype)
                    )
                    idx += 1
        env.close()
        interned_env.close()
        ledger = ReleaseLedger(
            citation_key=CITATION_KEY,
            records=entries,
            released_rows=sum(table.n_rows for table in RELEASED_TABLES),
            released_values=sum(entry.released_rows for entry in entries),
            stored_calls=sum(entry.stored_calls for entry in entries),
            stored_records=len(entries),
            withheld_values=0,
            derived_si_tables_not_stored={
                relpath: n_rows for relpath, (_, n_rows) in DERIVED_SI_TABLES.items()
            },
        )
        with open(osp.join(self.preprocess_dir, "release_ledger.json"), "w") as handle:
            json.dump(ledger.model_dump(mode="json"), handle, indent=2)
        pd.DataFrame(
            [
                {
                    "record_index": entry.record_index,
                    "isoform_set_kind": entry.isoform_set_kind.value,
                    "supplementary_data": entry.supplementary_data,
                    "medium": entry.medium,
                    "released_rows": entry.released_rows,
                    "stored_calls": entry.stored_calls,
                    "total_reads": entry.total_reads,
                }
                for entry in entries
            ]
        ).to_csv(osp.join(self.preprocess_dir, "data.csv"), index=False)
        log.info(
            "Wrote %d Pelechano 2013 records carrying %d calls",
            ledger.stored_records,
            ledger.stored_calls,
        )

    @classmethod
    def compute_gene_set(self) -> GeneSet:
        """Empty: the wild type carries no perturbed gene."""
        return GeneSet(wild_type_genotype().systematic_gene_names)

    def preprocess_raw(
        self, df: pd.DataFrame, preprocess: dict[str, Any] | None = None
    ) -> pd.DataFrame:
        """Preprocessing happens inside process() for this dataset."""
        return df

    def create_experiment(self) -> None:
        """Records are assembled inside process()."""
        raise NotImplementedError(
            "TranscriptIsoformPelechano2013Dataset builds its records in process()"
        )


def run_verification(data_root: str | None = None) -> Any:
    """Run the transcript-isoform verifier (L0-L4) on the built dev LMDB."""
    from torchcell.verification.runners import (
        TRANSCRIPT_ISOFORM_DATASETS,
        _write_report,
        verify_transcript_isoform_dataset,
    )

    base = data_root or _data_root()
    name = "transcript_isoform_pelechano2013"
    root = osp.join(base, TRANSCRIPT_ISOFORM_DATASETS[name]["root"])
    report = verify_transcript_isoform_dataset(name, base, abs_root=root)
    _write_report(report, osp.join(root, "preprocess"))
    return report


def main() -> None:
    """Build/load the dataset and print each record's summary."""
    data_root = _data_root()
    dataset = TranscriptIsoformPelechano2013Dataset(
        root=osp.join(data_root, "data/torchcell/transcript_isoform_pelechano2013")
    )
    print(f"len = {len(dataset)}")
    for index in range(len(dataset)):
        experiment = TranscriptIsoformExperiment.model_validate(
            dataset[index]["experiment"]
        )
        print(repr(experiment.phenotype))


if __name__ == "__main__":
    main()
