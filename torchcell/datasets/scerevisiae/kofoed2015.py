# torchcell/datasets/scerevisiae/kofoed2015
# [[torchcell.datasets.scerevisiae.kofoed2015]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/datasets/scerevisiae/kofoed2015
# Test file: tests/torchcell/datasets/scerevisiae/test_kofoed2015.py
r"""Kofoed 2015 barcoded ts-allele collection: barcode intensities and P-body formation.

Kofoed et al. 2015 (G3 5:1879-1887, doi:10.1534/g3.115.019174) complete a collection of
temperature-sensitive (ts) alleles of 600 essential yeast genes, each integrated at its
own locus beside the barcodes of the heterozygous deletion strain it was built in, and
release two per-strain measurements of it. Two dataset classes store them.

``BarcodeIntensityKofoed2015Dataset`` -- Table S4, "Barcode microarray data on the
pooled ts-allele collection" (``si7.xls``). One sheet, two blocks side by side:

* the SCRAPATE block (``time = 0, 25C scrapate``): one row per gene with its
  ``Downtag control`` and ``Uptag control`` intensity, the barcode microarray reading of
  the collection pooled straight off its array plates. 600 rows, 1,200 cells, of which
  25 read ``N/A`` (13 genes have no downtag reading and 6 have neither; the paper says
  "581 alleles had both barcodes represented on the microarray"). An ``N/A`` cell is a
  barcode the array does not carry, so it is no measurement: 1,175 records.
* the COMPETITIVE GROWTH block: one row per (``Gene``, ``Tag``), 1,183 rows, with
  ``Ctrl Avg``, ``Exp Avg``, ``STDEV CTRL`` and ``STDEV Exp`` under each of four
  temperature headings (``37C``, ``34C``, ``30c``, ``25c``).

Every record is one barcode's intensity as released (``MeasurementType.
barcode_intensity``, an absolute signal on the array's own scale). A growth record
stores ``Exp Avg`` with ``STDEV Exp`` (sample SD, n = 3, ``_TRIPLICATE``) and its OWN
reference stores the same row's ``Ctrl Avg`` with ``STDEV CTRL``, so nothing is divided
and the ratio the paper plots (Figure 3C) is a consumer's arithmetic. ``replicate_id``
carries the row's tag (``uptag`` or ``downtag``): the two barcodes of one strain are two
read-outs of one (strain, condition), analyzed independently by the authors
(``_TAGS_INDEPENDENT``), and the tag is what keeps them distinct records.

ONLY THE 37C BLOCK IS STORED, and the reason is measured, not assumed. Each barcode's
scrapate intensity is an independent reading of the same barcode, so it must correlate
with that barcode's control intensity in every block. It does at 37C (Pearson r = 0.846
on log2(x + 1) over all 1,183 rows, 0.79 to 0.89 in every window of 150 rows, and
at most 0.007 in magnitude one row off). It does not at 34C, 30c or 25c (r = -0.001, -0.004, -0.001), whose
control columns agree with each other (r = 0.997 to 0.998) and not with the 37C control
(r = 0.011 to 0.014), and whose median control is the array background (37.6 to 38.7
against 430.4 at 37C). Those three blocks are a table in another row order pasted
beside the gene labels: the (Gene, Tag) label of a row does not name the barcode its
34C, 30c and 25c cells measured, and the release carries no second label column to
recover it. A record whose strain is not identified is held out (constitution,
principle 2; the De Chiara 2022 normalized block is the precedent), so 3 x 1,183 =
3,549 released row-blocks are counted and not stored. ``block_alignment`` recomputes
the statistic at every build and the ledger beside ``processed/`` records it;
``experiments/database/scripts/kofoed2015_table_s4_alignment.py`` is the standalone
measurement.

WHAT ``Ctrl`` IS, the release does not say. The Methods describe one outgrowth at 25
followed by a shift "to the assay temperature for 20 generations", and Figure 3C plots
a ratio against 25; the table gives each temperature its own ``Ctrl Avg``. The
reference environment is therefore liquid YPD with ``temperature`` a typed gap, not a
guessed 25 C or a guessed time zero.

REPEATED LABELS stored as released. Eight (Gene, Tag) labels occur on two rows with
different values (YHR188C and YLR186W, both tags; the uptag of YML015C, YML023C,
YMR005W and YMR033W). Each row is its own record. The block has 600 uptag rows for
594 uptags the scrapate block reads and 583 downtag rows for 581, so the six and the
two extra rows carry a label the table already used; which barcode they are the
release does not say.

``PBodyKofoed2015Dataset`` -- Table S5, "Results of Lsm1-GFP P-body formation screen"
(``si8.xls``): ``ORF``, ``Allele``, ``N`` and ``Percent of cells with P-bodies`` for the
169 alleles whose share of cells with Lsm1-GFP foci after 2 hr at 37 C differs from the
wild type at chi-square p < 0.0001, plus one ``Wildtype`` row (N = 459, 0.1525). Each
allele row is one ``MorphologyExperiment`` read through the one-feature assay
``kofoed2015_lsm1_gfp_pbody``; the released cell is a fraction in [0, 1] and ``N`` is
the number of cells counted (``n_samples``, ``sample_unit=cell``). The ``Wildtype`` row
is the reference of every record, stored as the reference phenotype rather than as a
170th record. The alleles the table does not list "did not meet this cut-off"
(``_S5_FOOTNOTE``) and have no released value; they are not records and no zero is
written for them.

GENOTYPE -- names as released, no genome consulted. A gene identifier with the form of
an S288C systematic name goes on ``ConditionalAllelePerturbation`` with
``allele_class=temperature_sensitive``, the allele designation Table S5 prints (Table
S4 prints none, and four genes have two alleles in the plate map, so none is joined
in), the ``URA3`` marker the allele is linked to and the collection's name. Table S5's
``YDR180w`` does not have that form and is stored verbatim on
``ReleasedIdentifierPerturbation`` (kind ``sequence_allele``). Cell whitespace is
stripped (``YDL132W `` and ``prp16-2 `` carry a trailing space). Every P-body strain
also carries ``LSM1-GFP::NatMX``, a ``ReleasedIdentifierPerturbation`` under the gene
name the Methods write (``LSM1``), kind ``fluorescent_protein_tag``. The reference
genome is the S288C reference the authors aligned the alleles against
(``_REFERENCE_GENOME``); the paper names no laboratory strain.

NOT STORED, with counts: Table S1 (plate map, 604 alleles), Table S2 (GO enrichment),
Table S3 (2,454 sequence-variant rows of 300 alleles) and Table S6 (the survey of
essential-gene collections) carry no per-strain measurement.

DATA SOURCE -- the two workbooks are the PMC open-access copies of the G3 supplement
(``PMC4555224``), held in ``$DATA_ROOT/torchcell-raw/kofoedUpdatedCollectionSequence2015
/si/`` with their retrieval records and sha256-pinned here. The mirror is the source of
record; ``download()`` copies from it and verifies each pin.
"""

from __future__ import annotations

import logging
import os
import os.path as osp
import pickle
import re
from collections.abc import Callable
from typing import Any

import lmdb
import numpy as np
import xlrd
from pydantic import BaseModel, Field

from torchcell.data import (
    ExperimentDataset,
    Organism,
    copy_verified,
    post_process,
    verify_raw_files,
)
from torchcell.datamodels.media import SC_URA, YPD_AGAR, YPD_LIQUID
from torchcell.datamodels.morphology_features import (
    KOFOED2015_PBODY_ASSAY,
    KOFOED2015_PBODY_SYMBOL,
)
from torchcell.datamodels.schema import (
    SGD_S288C_NAMESPACE,
    AssayType,
    ConditionalAlleleClass,
    ConditionalAllelePerturbation,
    Environment,
    EnvironmentResponseExperiment,
    EnvironmentResponseExperimentReference,
    EnvironmentResponsePhenotype,
    Experiment,
    ExperimentReference,
    Genotype,
    MeasurementType,
    MorphologyExperiment,
    MorphologyExperimentReference,
    MorphologyPhenotype,
    Publication,
    ReferenceGenome,
    ReleasedIdentifierPerturbation,
    ReleasedKind,
    SampleUnit,
    Temperature,
    UncertaintyType,
)
from torchcell.datasets.dataset_registry import register_dataset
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

DOI = "10.1534/g3.115.019174"
CITATION_KEY = "kofoedUpdatedCollectionSequence2015"
RAW_MIRROR_REL = f"torchcell-raw/{CITATION_KEY}"

_PAPER_MD = "paper.md"
_PAPER_MD_SHA256 = "33a01cbe52c8598467c31c1337abd58056c3813f8323cfba8e21843a6dc3e407"

#: Table S4 (barcode microarray), the PMC copy ``supp_g3.115.019174_TableS4.xls``.
TABLE_S4_NAME = "si7.xls"
TABLE_S4_SHA256 = "dad1df575d3cd7b12fc7fc8283c71e811d66e78370834a830077407ec4cdf456"
TABLE_S4_URL = (
    "https://pmc-oa-opendata.s3.amazonaws.com/PMC4555224.1/"
    "supp_g3.115.019174_TableS4.xls"
)
#: Table S5 (P-body screen), the PMC copy ``supp_g3.115.019174_TableS5.xls``.
TABLE_S5_NAME = "si8.xls"
TABLE_S5_SHA256 = "6784c57f71ca78f991a4c1d8fd4d721ffc7fdfc6c1bcda569bc8f6f0b0b89c7f"
TABLE_S5_URL = (
    "https://pmc-oa-opendata.s3.amazonaws.com/PMC4555224.1/"
    "supp_g3.115.019174_TableS5.xls"
)

LEDGER_FILENAME = "release_accounting.json"


def _sv(value: Any, quote: str, note: str | None = None) -> SourcedValue:
    """A value sourced from the mirrored OCR of the paper."""
    return SourcedValue(
        value=value,
        quote=quote,
        note=note,
        provenance=Provenance(
            source_uri=_PAPER_MD,
            citation_key=CITATION_KEY,
            sha256=_PAPER_MD_SHA256,
            method="MinerU OCR of the publisher PDF (library mirror)",
            page="G3 2015 5:1879-1887",
        ),
    )


def _cell(value: Any, quote: str, name: str, sha256: str, note: str) -> SourcedValue:
    """A value sourced from a cell of a pinned supplementary workbook."""
    return SourcedValue(
        value=value,
        quote=quote,
        note=note,
        provenance=Provenance(
            source_uri=f"si/{name}",
            citation_key=CITATION_KEY,
            sha256=sha256,
            method="xlrd read of the released workbook (raw mirror)",
        ),
    )


_DEGREE_NOTE = (
    "the OCR renders the publisher's degree sign as the control character U+0001, "
    "kept in the quote as the mirrored text has it; the table headings write the "
    "unit ('25C scrapate', '37C')"
)

# --------------------------------------------------------------------------- #
# Table S4: the barcode microarray
# --------------------------------------------------------------------------- #
_POOL = _sv(
    "ten 1536-density array plates pooled by scraping",
    "Ten freshly grown 1536 density cell arrays were pooled by flooding the plates "
    "with YPD and scraping into sterile YPD.",
    note="the scrapate sample: colonies grown apart on array plates and pooled, with "
    "no competitive growth, which is why its assay_type is 'other' and not "
    "pooled_competitive_growth_barcode",
)

_ARRAY_PLATES = _sv(
    (YPD_AGAR.name, 25.0),
    "Freshly grown 1536 density arrays grown on YPD at 25\x01 were scraped using sterile "
    "water.",
    note="the medium and temperature of the array plates, from the sequencing "
    "paragraph, which scrapes the same freshly grown arrays; Table S4's own heading "
    "for the block is 'time = 0, 25C scrapate'. " + _DEGREE_NOTE,
)

_GROWTH = _sv(
    {"medium": YPD_LIQUID.name, "generations": 20.0},
    "For competitive growth experiments aliquots of the pooled collection were "
    "outgrown at 25\x01 for 210 min before being diluted and shifted to the assay "
    "temperature for 20 generations in YPD.",
    note="the assay temperature of the one stored block is its Table S4 heading, "
    "'37C'. " + _DEGREE_NOTE,
)

_ASSAY = _sv(
    AssayType.pooled_competitive_growth_barcode,
    "Genomic DNA was extracted as above and fed into the established barcode PCR and "
    "microarray hybridization protocol (Pierce et al. 2007; Hoon et al. 2008).",
)

_TAGS_INDEPENDENT = _sv(
    "one record per barcode",
    "Analysis of 39 and 59 barcodes was conducted independently because of the "
    "potential loss of 59 barcodes discussed in the text.",
    note="the OCR reads the publisher's 3' and 5' as '39' and '59'. The 3' barcode is "
    "the downtag and the 5' barcode the uptag (Results, as the mirrored text has them: "
    "'the 39 barcodes (downtags)', where the OCR again reads 3' as '39', and 'the 5' "
    "barcodes (uptags)')",
)

_TRIPLICATE = _sv(
    3,
    "Values from triplicate experiments at each temperature were averaged for "
    "comparison.",
    note="n_samples of the growth block's Ctrl Avg / Exp Avg and of their STDEV "
    "columns. The sentence says 'experiments' and does not say whether the three are "
    "independent cultures or hybridizations of one; sample_unit is "
    "biological_replicate as the reading of 'triplicate experiments', flagged for "
    "review. The scrapate block has one value per barcode and no STDEV, and this "
    "sentence does not cover it",
)

_SIGNAL = _sv(
    "normalized signal intensity",
    "More than 500 of the 581 alleles with downtags on the array met our arbitrary "
    "cutoff of normalized signal intensity 100,",
    note="what the released number is; the normalization itself is deferred to the "
    "cited array protocol and not restated",
)

_STDEV_HEADER = _cell(
    UncertaintyType.sample_sd,
    "STDEV Exp",
    TABLE_S4_NAME,
    TABLE_S4_SHA256,
    "the column headers 'STDEV CTRL' and 'STDEV Exp' name the spreadsheet function "
    "STDEV, the sample standard deviation (n - 1), over the three experiments",
)

# --------------------------------------------------------------------------- #
# Table S5: the Lsm1-GFP P-body screen
# --------------------------------------------------------------------------- #
_LSM1_GFP = _sv(
    {"gene": "LSM1", "cassette": "NatMX", "collection": "yeast GFP collection"},
    "A MATa strain carrying [LSM1](http://www.yeastgenome.org/cgi-bin/locus.fpl?dbid="
    "S000003660)-GFP::HIS3MX from the yeast GFP collection (Huh et al. 2003) was "
    "transformed with EcoRI digested p4339 to switch the His3MX marker to NatMX (Tong "
    "et al. 2001).",
    note="the gene is stored under the name this sentence writes, LSM1; its ORF name "
    "is not printed in the paper and is not looked up",
)

_PBODY_CULTURE = _sv(
    {"medium": SC_URA.name, "temperature": 37.0, "hours": 2.0},
    "The strains from one 96 density array plate were transferred to liquid SC-URA "
    "media, grown overnight at 25\x01, diluted to an OD of\x010.2 at 25\x01 the following day, and "
    "allowed to grow for 4 hr at 25\x01 to obtain log phase cells. Batches of 12 wells "
    "were shifted to a fresh 96-well plate at 37\x01 for 2 hr.",
    note="the scored condition is the 2 hr at 37 C; the 25 C growth before it is the "
    "pre-culture. " + _DEGREE_NOTE,
)

_PBODY_SCORING = _sv(
    KOFOED2015_PBODY_SYMBOL,
    "Candidates from the primary screen were retested and quantified as a percentage "
    "of cells exhibiting Pbodies in a medial focal plane.",
    note="Table S5 holds the retest quantification; 'Pbodies' is the OCR's rendering "
    "of a line-broken 'P-bodies'",
)

_S5_FOOTNOTE = _cell(
    "chi-square p < 0.0001 against the wild type",
    "* The CHI square p-value is p<0.0001 for all indicated alleles. Alleles not shown "
    "did not meet this cut-off",
    TABLE_S5_NAME,
    TABLE_S5_SHA256,
    "why Table S5 lists 169 of the collection's alleles: the others were screened and "
    "have no released value, so they are not records",
)

# --------------------------------------------------------------------------- #
# The strain
# --------------------------------------------------------------------------- #
_CONSTRUCTION = _sv(
    {"marker": "URA3"},
    "A library of mutant genes is excised by restriction digest and targeted to KanMX "
    "in the corresponding YFEG heterozygous diploid deletion strain. Sporulation and "
    "haploid selection create a library of mutant strains from which ts alleles are "
    "selected by replica plating to high temperatures (dotted box). Candidates are "
    "outcrossed to confirm linkage of the ts phenotype to the URA3 marker and "
    "positives are compiled in an array.",
    note="Figure 1A legend: each strain is a haploid carrying the ts allele at the "
    "gene's own locus, linked to URA3, in place of the deletion cassette",
)

_REFERENCE_GENOME = _sv(
    "S288C",
    "MiSeq reporter was used to align reads to the Saccharomyces cerevisiae reference "
    "genome ([www.yeastgenome.org](http://www.yeastgenome.org)) using the resequencing "
    "pipeline",
    note="the reference the released ORF names and allele variants are written "
    "against is the SGD reference genome, which is strain S288C. The paper names no "
    "laboratory strain for the collection (the heterozygous diploid deletion strains "
    "it was built in are not named), so the strain here is the reference's",
)

COLLECTION = "diploid-shuffle ts allele collection (Kofoed et al. 2015)"
GFP_COLLECTION = "yeast GFP collection (Huh et al. 2003)"

_SYSTEMATIC_RE = re.compile(
    r"^(Y[A-P][LR]\d{3}[WC](-[A-Z])?|Q\d{4}|YNC[A-Q]\d{4}[WC])$"
)

# --------------------------------------------------------------------------- #
# Table S4 layout
# --------------------------------------------------------------------------- #
S4_TITLE = (
    "Supplementary Table S4. Barcode microarray data on the pooled ts-allele collection"
)
#: (row, column) -> text of every heading cell the parser relies on.
S4_HEADER: dict[tuple[int, int], str] = {
    (3, 0): "time = 0, 25C scrapate",
    (3, 4): "Competitive Growth",
    (3, 6): "37C",
    (3, 10): "34C",
    (3, 14): "30c",
    (3, 18): "25c",
    (4, 0): "Gene",
    (4, 1): "Downtag control",
    (4, 2): "Uptag control",
    (4, 4): "Gene",
    (4, 5): "Tag",
    **{
        (4, 6 + 4 * block + offset): text
        for block in range(4)
        for offset, text in enumerate(
            ("Ctrl Avg", "Exp Avg", "STDEV CTRL", "STDEV Exp")
        )
    },
}
S4_FIRST_DATA_ROW = 5
#: The temperature headings of the competitive-growth block, in column order.
S4_BLOCKS: tuple[str, ...] = ("37C", "34C", "30c", "25c")
#: The one block whose rows are aligned with their (Gene, Tag) labels.
STORED_BLOCK = "37C"
STORED_BLOCK_TEMPERATURE_C = 37.0
HELD_OUT_BLOCKS: tuple[str, ...] = ("34C", "30c", "25c")
NOT_ON_ARRAY = "N/A"
TAGS: tuple[str, ...] = ("downtag", "uptag")

HELD_OUT_REASON = (
    "the row's (Gene, Tag) label does not name the barcode these cells measured: the "
    "block's control intensity is uncorrelated with the scrapate reading of the "
    "labeled barcode (Pearson r of log2(x + 1) = -0.001 at 34C, -0.004 at 30c, -0.001 "
    "at 25c, against 0.846 at 37C) and with the 37C control (r = 0.011 to 0.014), "
    "while the three blocks agree with each other (r = 0.997 to 0.998); the release "
    "carries no label column for them, so the strain of each value is not stated "
    "(constitution, principle 2)"
)

EXPECTED_SCRAPATE_ROWS = 600
EXPECTED_NOT_ON_ARRAY_CELLS = 25
EXPECTED_SCRAPATE_RECORDS = 1175
EXPECTED_GROWTH_ROWS = 1183
EXPECTED_BARCODE_RECORDS = EXPECTED_SCRAPATE_RECORDS + EXPECTED_GROWTH_ROWS
EXPECTED_HELD_OUT = len(HELD_OUT_BLOCKS) * EXPECTED_GROWTH_ROWS
EXPECTED_REPEATED_LABELS = 8

INTENSITY_UNITS = (
    "normalized barcode-microarray signal intensity of one barcode (uptag or downtag, "
    "named in replicate_id) in genomic DNA of the pooled ts allele collection, on the "
    "array's own scale; the paper's detection cutoff is 100"
)
GROWTH_UNITS = INTENSITY_UNITS + (
    "; 'Exp Avg', the mean of three experiments after 20 generations of pooled growth "
    "in YPD at the assay temperature. The reference carries the same row's 'Ctrl Avg'"
)
SCRAPATE_UNITS = INTENSITY_UNITS + (
    "; the pool scraped from its array plates at time 0 (25 C), one value per barcode"
)

# --------------------------------------------------------------------------- #
# Table S5 layout
# --------------------------------------------------------------------------- #
S5_TITLE = "Supplementary Table S5. Results of Lsm1-GFP P-body formation screen"
S5_HEADER: tuple[str, ...] = ("ORF", "Allele", "N", KOFOED2015_PBODY_SYMBOL)
S5_HEADER_ROW = 2
S5_WILDTYPE = "Wildtype"
EXPECTED_PBODY_ROWS = 170
EXPECTED_PBODY_RECORDS = 169


class TableFormatError(RuntimeError):
    """A pinned table does not have the layout this loader reads."""


def raw_mirror_dir(data_root: str | None = None) -> str:
    """``$DATA_ROOT/torchcell-raw/kofoedUpdatedCollectionSequence2015``."""
    return osp.join(data_root or os.environ["DATA_ROOT"], RAW_MIRROR_REL)


def read_sheet_rows(path: str) -> list[list[Any]]:
    """Every row of the first sheet of a BIFF workbook, as xlrd types its cells."""
    sheet = xlrd.open_workbook(path).sheet_by_index(0)
    return [sheet.row_values(r) for r in range(sheet.nrows)]


def _text(value: Any) -> str:
    """A text cell with its surrounding whitespace removed."""
    return str(value).replace("\xa0", " ").strip()


class ScrapateCell(BaseModel):
    """One barcode's scrapate intensity (a non-``N/A`` cell of the scrapate block)."""

    gene: str
    tag: str
    intensity: float


class GrowthRow(BaseModel):
    """One (Gene, Tag) row of the competitive-growth block, every block as released."""

    gene: str
    tag: str
    ctrl_avg: dict[str, float] = Field(description="'Ctrl Avg' by block heading")
    exp_avg: dict[str, float] = Field(description="'Exp Avg' by block heading")
    stdev_ctrl: dict[str, float] = Field(description="'STDEV CTRL' by block heading")
    stdev_exp: dict[str, float] = Field(description="'STDEV Exp' by block heading")


class TableS4(BaseModel):
    """Table S4 as parsed: both blocks, and the cells that are no measurement."""

    n_scrapate_rows: int
    not_on_array: list[tuple[str, str]] = Field(
        description="(gene, tag) of every scrapate cell that reads 'N/A'"
    )
    scrapate: list[ScrapateCell]
    growth: list[GrowthRow]


def parse_table_s4(rows: list[list[Any]]) -> TableS4:
    """Parse Table S4's sheet rows; refuse a layout other than the pinned one."""
    if not rows or rows[0][0] != S4_TITLE:
        raise TableFormatError(
            f"Table S4 title cell reads {rows[0][0] if rows else None!r}"
        )
    for (r, c), text in S4_HEADER.items():
        if rows[r][c] != text:
            raise TableFormatError(
                f"Table S4 cell ({r}, {c}) reads {rows[r][c]!r}, expected {text!r}"
            )
    scrapate: list[ScrapateCell] = []
    not_on_array: list[tuple[str, str]] = []
    growth: list[GrowthRow] = []
    n_scrapate_rows = 0
    for index, row in enumerate(rows[S4_FIRST_DATA_ROW:], start=S4_FIRST_DATA_ROW):
        if row[0] != "":
            n_scrapate_rows += 1
            gene = _text(row[0])
            for tag, value in zip(TAGS, row[1:3], strict=True):
                if value == NOT_ON_ARRAY:
                    not_on_array.append((gene, tag))
                elif isinstance(value, float):
                    scrapate.append(ScrapateCell(gene=gene, tag=tag, intensity=value))
                else:
                    raise TableFormatError(
                        f"Table S4 row {index}: scrapate {tag} cell reads {value!r}"
                    )
        if row[4] != "":
            tag = _text(row[5])
            if tag not in TAGS:
                raise TableFormatError(f"Table S4 row {index}: Tag reads {row[5]!r}")
            cells = row[6:22]
            if not all(isinstance(value, float) for value in cells):
                raise TableFormatError(
                    f"Table S4 row {index}: a competitive-growth cell is not a number"
                )
            by_block = {
                block: cells[4 * k : 4 * k + 4] for k, block in enumerate(S4_BLOCKS)
            }
            growth.append(
                GrowthRow(
                    gene=_text(row[4]),
                    tag=tag,
                    ctrl_avg={b: v[0] for b, v in by_block.items()},
                    exp_avg={b: v[1] for b, v in by_block.items()},
                    stdev_ctrl={b: v[2] for b, v in by_block.items()},
                    stdev_exp={b: v[3] for b, v in by_block.items()},
                )
            )
    return TableS4(
        n_scrapate_rows=n_scrapate_rows,
        not_on_array=not_on_array,
        scrapate=scrapate,
        growth=growth,
    )


def block_alignment(table: TableS4) -> dict[str, float]:
    """Pearson r of log2(x + 1) between each block's control and the scrapate reading.

    For every competitive-growth row whose labeled barcode has a scrapate intensity,
    the scrapate value is paired with the row's ``Ctrl Avg`` in each block. A block
    whose rows are aligned with their labels correlates strongly (two readings of one
    barcode); a block in another row order does not. This is the measurement behind
    ``HELD_OUT_REASON``, recomputed at every build and written to the ledger.
    """
    scrapate = {(cell.gene, cell.tag): cell.intensity for cell in table.scrapate}
    paired = [row for row in table.growth if (row.gene, row.tag) in scrapate]
    reference = np.log2(
        np.array([scrapate[(row.gene, row.tag)] for row in paired]) + 1.0
    )
    return {
        block: float(
            np.corrcoef(
                reference,
                np.log2(np.array([row.ctrl_avg[block] for row in paired]) + 1.0),
            )[0, 1]
        )
        for block in S4_BLOCKS
    }


class PBodyRow(BaseModel):
    """One row of Table S5: a strain, the cells counted and the share with P-bodies."""

    orf: str
    allele: str
    n_cells: int
    fraction: float


class TableS5(BaseModel):
    """Table S5 as parsed: the allele rows and the one wild-type row."""

    alleles: list[PBodyRow]
    wildtype: PBodyRow


def parse_table_s5(rows: list[list[Any]]) -> TableS5:
    """Parse Table S5's sheet rows; refuse a layout other than the pinned one."""
    if not rows or rows[0][0] != S5_TITLE:
        raise TableFormatError(
            f"Table S5 title cell reads {rows[0][0] if rows else None!r}"
        )
    if rows[1][0] != _S5_FOOTNOTE.quote:
        raise TableFormatError(f"Table S5 footnote cell reads {rows[1][0]!r}")
    if tuple(rows[S5_HEADER_ROW][:4]) != S5_HEADER:
        raise TableFormatError(f"Table S5 header reads {rows[S5_HEADER_ROW][:4]!r}")
    parsed: list[PBodyRow] = []
    for index, row in enumerate(rows[S5_HEADER_ROW + 1 :], start=S5_HEADER_ROW + 1):
        if row[0] == "":
            continue
        n_cells, fraction = row[2], row[3]
        if (
            not isinstance(n_cells, float)
            or n_cells != int(n_cells)
            or not isinstance(fraction, float)
        ):
            raise TableFormatError(
                f"Table S5 row {index}: N {n_cells!r} or fraction {fraction!r} is not "
                "a count and a number"
            )
        parsed.append(
            PBodyRow(
                orf=_text(row[0]),
                allele=_text(row[1]),
                n_cells=int(n_cells),
                fraction=fraction,
            )
        )
    wildtype = [row for row in parsed if row.orf == S5_WILDTYPE]
    if len(wildtype) != 1:
        raise TableFormatError(
            f"Table S5 has {len(wildtype)} {S5_WILDTYPE!r} rows, expected exactly one"
        )
    return TableS5(
        alleles=[row for row in parsed if row.orf != S5_WILDTYPE], wildtype=wildtype[0]
    )


def ts_allele(
    gene: str, allele_name: str | None = None
) -> ConditionalAllelePerturbation | ReleasedIdentifierPerturbation:
    """The ts allele of ``gene`` under the identifier the table releases.

    A systematic-form identifier goes on the placed conditional-allele leaf; any other
    token is stored verbatim as a released identifier. No genome is consulted.
    """
    if _SYSTEMATIC_RE.match(gene):
        return ConditionalAllelePerturbation(
            systematic_gene_name=gene,
            perturbed_gene_name=gene,
            allele_class=ConditionalAlleleClass.temperature_sensitive,
            allele_name=allele_name,
            marker=_CONSTRUCTION.value["marker"],
            collection=COLLECTION,
        )
    return ReleasedIdentifierPerturbation(
        systematic_gene_name=gene,
        gene_namespace=SGD_S288C_NAMESPACE,
        perturbed_gene_name=gene,
        identifier_kind="ORF column entry, as the table writes it",
        strain_label=allele_name,
        released_kind=ReleasedKind.sequence_allele,
        cassette=_CONSTRUCTION.value["marker"],
        collection=COLLECTION,
    )


def lsm1_gfp() -> ReleasedIdentifierPerturbation:
    """The Lsm1-GFP::NatMX marker of P-bodies every screened strain carries."""
    return ReleasedIdentifierPerturbation(
        systematic_gene_name=_LSM1_GFP.value["gene"],
        gene_namespace=SGD_S288C_NAMESPACE,
        perturbed_gene_name=_LSM1_GFP.value["gene"],
        identifier_kind="gene name, as the Methods write it",
        strain_label="LSM1-GFP::NatMX",
        released_kind=ReleasedKind.fluorescent_protein_tag,
        cassette=_LSM1_GFP.value["cassette"],
        collection=GFP_COLLECTION,
    )


def genome_reference() -> ReferenceGenome:
    """The S288C reference the released identifiers are written against."""
    return ReferenceGenome(
        species="Saccharomyces cerevisiae",
        strain=_REFERENCE_GENOME.value,
        assembly_set=SGD_S288C_R64,
        assembly_accession=SGD_S288C_R64_GENBANK_ACCESSION,
    )


def _gap(field: str) -> ProvenanceGap:
    """A value the paper does not report."""
    return ProvenanceGap(
        field=field, reason=ProvenanceGapReason.not_reported_by_primary
    )


def scrapate_environment() -> Environment:
    """The array plates the pool was scraped from: solid YPD at 25 C, time 0."""
    return Environment(
        media=YPD_AGAR,
        temperature=Temperature(value=_ARRAY_PLATES.value[1]),
        aerobicity=None,
        provenance_gaps=[_gap("aerobicity")],
    )


def growth_environment() -> Environment:
    """Pooled growth for 20 generations in liquid YPD at the stored block's 37 C."""
    return Environment(
        media=YPD_LIQUID,
        temperature=Temperature(value=STORED_BLOCK_TEMPERATURE_C),
        duration_generations=_GROWTH.value["generations"],
        aerobicity=None,
        provenance_gaps=[_gap("aerobicity")],
    )


def control_environment() -> Environment:
    """The growth block's control sample: liquid YPD, its temperature not stated."""
    return Environment(
        media=YPD_LIQUID,
        temperature=None,
        aerobicity=None,
        provenance_gaps=[_gap("aerobicity"), _gap("temperature")],
    )


def pbody_environment() -> Environment:
    """Log-phase cells in liquid SC-URA, shifted to 37 C for 2 hr before imaging."""
    return Environment(
        media=SC_URA,
        temperature=Temperature(value=_PBODY_CULTURE.value["temperature"]),
        duration_hours=_PBODY_CULTURE.value["hours"],
        aerobicity=None,
        provenance_gaps=[_gap("aerobicity")],
    )


class RepeatedLabel(BaseModel):
    """A (Gene, Tag) label the competitive-growth block carries on more than one row."""

    gene: str
    tag: str
    n_rows: int


class HeldOutBlock(BaseModel):
    """One competitive-growth block the loader counts and does not store."""

    block: str
    n_rows: int
    reason: str


class BarcodeLedger(BaseModel):
    """Table S4 accounting, written beside ``processed/``."""

    dataset: str
    n_scrapate_rows: int
    n_scrapate_cells: int
    n_not_on_array_cells: int
    not_on_array: list[tuple[str, str]]
    n_scrapate_records: int
    n_growth_rows: int
    n_growth_records: int
    n_records: int
    stored_block: str
    held_out: list[HeldOutBlock]
    n_held_out: int
    control_vs_scrapate_r: dict[str, float]
    repeated_labels: list[RepeatedLabel]


class PBodyLedger(BaseModel):
    """Table S5 accounting, written beside ``processed/``."""

    dataset: str
    n_rows: int
    n_allele_rows: int
    n_wildtype_rows: int
    n_records: int
    n_under_systematic_name: int
    n_under_released_identifier: int
    wildtype_rule: str


WILDTYPE_RULE = (
    "the one 'Wildtype' row is the reference of every record (its N and fraction are "
    "the reference phenotype), not a record of its own"
)


def _copy_from_mirror(raw_dir: str, name: str, sha256: str) -> None:
    """Copy one pinned workbook from the raw mirror into ``raw_dir``."""
    os.makedirs(raw_dir, exist_ok=True)
    dest = osp.join(raw_dir, name)
    if not osp.exists(dest):
        copy_verified(osp.join(raw_mirror_dir(), "si", name), dest, sha256)


def _write_records(
    processed_dir: str, records: list[dict[str, Any]], publication: Publication
) -> None:
    """Write ``records`` (experiment + reference dumps) to the LMDB in order."""
    os.makedirs(processed_dir, exist_ok=True)
    pub_dump = publication.model_dump()
    env = lmdb.open(osp.join(processed_dir, "lmdb"), map_size=int(1e10))
    with env.begin(write=True) as txn:
        for idx, record in enumerate(records):
            txn.put(
                f"{idx}".encode(), pickle.dumps({**record, "publication": pub_dump})
            )
    env.close()


@register_dataset
class BarcodeIntensityKofoed2015Dataset(ExperimentDataset):
    """Table S4: barcode microarray intensities of the pooled ts allele collection."""

    organism = Organism.scerevisiae

    def __init__(
        self,
        root: str = "data/torchcell/barcode_intensity_kofoed2015",
        io_workers: int = 0,
        transform: Callable[..., Any] | None = None,
        pre_transform: Callable[..., Any] | None = None,
        **kwargs: Any,
    ) -> None:
        """Initialize the dataset; one record per released barcode intensity."""
        super().__init__(root, io_workers, transform, pre_transform, **kwargs)

    @property
    def experiment_class(self) -> type[Experiment]:
        """Experiment schema class produced by this dataset."""
        return EnvironmentResponseExperiment

    @property
    def reference_class(self) -> type[ExperimentReference]:
        """Experiment-reference schema class produced by this dataset."""
        return EnvironmentResponseExperimentReference

    @property
    def raw_file_names(self) -> list[str]:
        """The Table S4 workbook."""
        return [TABLE_S4_NAME]

    def download(self) -> None:
        """Copy Table S4 from the raw mirror, verifying its pinned sha256."""
        _copy_from_mirror(self.raw_dir, TABLE_S4_NAME, TABLE_S4_SHA256)

    def _reference(
        self, environment: Environment, phenotype: EnvironmentResponsePhenotype
    ) -> dict[str, Any]:
        """A reference dump for one environment and one reference phenotype."""
        return EnvironmentResponseExperimentReference(
            dataset_name=self.name,
            genome_reference=genome_reference(),
            environment_reference=environment,
            phenotype_reference=phenotype,
        ).model_dump()

    def _scrapate_records(self, table: TableS4) -> list[dict[str, Any]]:
        """One record per scrapate intensity; the pool at time 0 has no control."""
        environment = scrapate_environment()
        reference = self._reference(
            environment.model_copy(),
            EnvironmentResponsePhenotype(
                measurement_type=MeasurementType.barcode_intensity,
                assay_type=AssayType.other,
                environment_response=None,
                units=SCRAPATE_UNITS,
                provenance_gaps=[
                    _gap("environment_response"),
                    _gap("n_samples"),
                    _gap("sample_unit"),
                ],
            ),
        )
        records: list[dict[str, Any]] = []
        for cell in table.scrapate:
            experiment = EnvironmentResponseExperiment(
                dataset_name=self.name,
                genotype=Genotype(perturbations=[ts_allele(cell.gene)]),
                environment=environment,
                phenotype=EnvironmentResponsePhenotype(
                    measurement_type=MeasurementType.barcode_intensity,
                    assay_type=AssayType.other,
                    environment_response=cell.intensity,
                    units=SCRAPATE_UNITS,
                    replicate_id=cell.tag,
                    provenance_gaps=[_gap("n_samples"), _gap("sample_unit")],
                ),
            )
            records.append(
                {"experiment": experiment.model_dump(), "reference": reference}
            )
        return records

    def _growth_phenotype(
        self, value: float, stdev: float, tag: str
    ) -> EnvironmentResponsePhenotype:
        """A mean of three experiments with its released sample SD, for one barcode."""
        return EnvironmentResponsePhenotype(
            measurement_type=MeasurementType.barcode_intensity,
            assay_type=_ASSAY.value,
            environment_response=value,
            environment_response_uncertainty=stdev,
            environment_response_uncertainty_type=_STDEV_HEADER.value,
            n_samples=_TRIPLICATE.value,
            sample_unit=SampleUnit.biological_replicate,
            units=GROWTH_UNITS,
            replicate_id=tag,
        )

    def _growth_records(self, table: TableS4) -> list[dict[str, Any]]:
        """One record per row of the stored block; its reference is the row's control."""
        environment = growth_environment()
        records: list[dict[str, Any]] = []
        for row in table.growth:
            experiment = EnvironmentResponseExperiment(
                dataset_name=self.name,
                genotype=Genotype(perturbations=[ts_allele(row.gene)]),
                environment=environment,
                phenotype=self._growth_phenotype(
                    row.exp_avg[STORED_BLOCK], row.stdev_exp[STORED_BLOCK], row.tag
                ),
            )
            reference = self._reference(
                control_environment(),
                self._growth_phenotype(
                    row.ctrl_avg[STORED_BLOCK], row.stdev_ctrl[STORED_BLOCK], row.tag
                ),
            )
            records.append(
                {"experiment": experiment.model_dump(), "reference": reference}
            )
        return records

    def _ledger(self, table: TableS4, n_records: int) -> BarcodeLedger:
        """The accounting of every Table S4 cell: stored, not a value, or held out."""
        counts: dict[tuple[str, str], int] = {}
        for row in table.growth:
            counts[(row.gene, row.tag)] = counts.get((row.gene, row.tag), 0) + 1
        return BarcodeLedger(
            dataset=self.name,
            n_scrapate_rows=table.n_scrapate_rows,
            n_scrapate_cells=len(TAGS) * table.n_scrapate_rows,
            n_not_on_array_cells=len(table.not_on_array),
            not_on_array=table.not_on_array,
            n_scrapate_records=len(table.scrapate),
            n_growth_rows=len(table.growth),
            n_growth_records=len(table.growth),
            n_records=n_records,
            stored_block=STORED_BLOCK,
            held_out=[
                HeldOutBlock(
                    block=block, n_rows=len(table.growth), reason=HELD_OUT_REASON
                )
                for block in HELD_OUT_BLOCKS
            ],
            n_held_out=len(HELD_OUT_BLOCKS) * len(table.growth),
            control_vs_scrapate_r=block_alignment(table),
            repeated_labels=[
                RepeatedLabel(gene=gene, tag=tag, n_rows=n)
                for (gene, tag), n in counts.items()
                if n > 1
            ],
        )

    @post_process
    def process(self) -> None:
        """Parse Table S4 into barcode-intensity records; write LMDB and the ledger."""
        verify_raw_files(self.raw_dir, {TABLE_S4_NAME: TABLE_S4_SHA256})
        table = parse_table_s4(read_sheet_rows(osp.join(self.raw_dir, TABLE_S4_NAME)))
        records = self._scrapate_records(table) + self._growth_records(table)
        ledger = self._ledger(table, len(records))
        observed = (
            ledger.n_scrapate_rows,
            ledger.n_not_on_array_cells,
            ledger.n_scrapate_records,
            ledger.n_growth_rows,
            len(ledger.repeated_labels),
        )
        expected = (
            EXPECTED_SCRAPATE_ROWS,
            EXPECTED_NOT_ON_ARRAY_CELLS,
            EXPECTED_SCRAPATE_RECORDS,
            EXPECTED_GROWTH_ROWS,
            EXPECTED_REPEATED_LABELS,
        )
        if observed != expected:
            raise TableFormatError(
                "Table S4 counts (scrapate rows, N/A cells, scrapate records, growth "
                f"rows, repeated labels) are {observed}, expected {expected}"
            )
        os.makedirs(self.preprocess_dir, exist_ok=True)
        _write_records(
            self.processed_dir,
            records,
            Publication(doi=DOI, doi_url=f"https://doi.org/{DOI}"),
        )
        with open(osp.join(self.root, LEDGER_FILENAME), "w") as handle:
            handle.write(ledger.model_dump_json(indent=2))
        log.info(
            "Kofoed 2015 Table S4: %d records (%d scrapate, %d growth at %s); %d "
            "row-blocks held out",
            len(records),
            ledger.n_scrapate_records,
            ledger.n_growth_records,
            STORED_BLOCK,
            ledger.n_held_out,
        )

    def preprocess_raw(self, df: Any, preprocess: dict[str, Any] | None = None) -> Any:
        """Preprocessing is handled inside process() for this dataset."""
        return df

    def create_experiment(self) -> None:
        """Experiment construction is handled inline in process() for this dataset."""
        raise NotImplementedError


@register_dataset
class PBodyKofoed2015Dataset(ExperimentDataset):
    """Table S5: share of cells with Lsm1-GFP P-bodies after 2 hr at 37 C."""

    organism = Organism.scerevisiae

    def __init__(
        self,
        root: str = "data/torchcell/pbody_kofoed2015",
        io_workers: int = 0,
        transform: Callable[..., Any] | None = None,
        pre_transform: Callable[..., Any] | None = None,
        **kwargs: Any,
    ) -> None:
        """Initialize the dataset; one record per listed allele."""
        super().__init__(root, io_workers, transform, pre_transform, **kwargs)

    @property
    def experiment_class(self) -> type[Experiment]:
        """Experiment schema class produced by this dataset."""
        return MorphologyExperiment

    @property
    def reference_class(self) -> type[ExperimentReference]:
        """Experiment-reference schema class produced by this dataset."""
        return MorphologyExperimentReference

    @property
    def raw_file_names(self) -> list[str]:
        """The Table S5 workbook."""
        return [TABLE_S5_NAME]

    def download(self) -> None:
        """Copy Table S5 from the raw mirror, verifying its pinned sha256."""
        _copy_from_mirror(self.raw_dir, TABLE_S5_NAME, TABLE_S5_SHA256)

    @staticmethod
    def _phenotype(row: PBodyRow) -> MorphologyPhenotype:
        """The released fraction over the row's own count of cells."""
        return MorphologyPhenotype(
            assay=KOFOED2015_PBODY_ASSAY.name,
            morphology={_PBODY_SCORING.value: row.fraction},
            n_samples=row.n_cells,
            sample_unit=SampleUnit.cell,
        )

    @post_process
    def process(self) -> None:
        """Parse Table S5 into P-body records; write LMDB and the ledger."""
        verify_raw_files(self.raw_dir, {TABLE_S5_NAME: TABLE_S5_SHA256})
        table = parse_table_s5(read_sheet_rows(osp.join(self.raw_dir, TABLE_S5_NAME)))
        n_rows = len(table.alleles) + 1
        if (n_rows, len(table.alleles)) != (
            EXPECTED_PBODY_ROWS,
            EXPECTED_PBODY_RECORDS,
        ):
            raise TableFormatError(
                f"Table S5 has {n_rows} rows and {len(table.alleles)} allele rows, "
                f"expected {EXPECTED_PBODY_ROWS} and {EXPECTED_PBODY_RECORDS}"
            )
        environment = pbody_environment()
        reference = MorphologyExperimentReference(
            dataset_name=self.name,
            genome_reference=genome_reference(),
            environment_reference=environment.model_copy(),
            phenotype_reference=self._phenotype(table.wildtype),
        ).model_dump()
        records: list[dict[str, Any]] = []
        n_systematic = 0
        for row in table.alleles:
            n_systematic += bool(_SYSTEMATIC_RE.match(row.orf))
            experiment = MorphologyExperiment(
                dataset_name=self.name,
                genotype=Genotype(
                    perturbations=[ts_allele(row.orf, row.allele), lsm1_gfp()]
                ),
                environment=environment,
                phenotype=self._phenotype(row),
            )
            records.append(
                {"experiment": experiment.model_dump(), "reference": reference}
            )
        os.makedirs(self.preprocess_dir, exist_ok=True)
        _write_records(
            self.processed_dir,
            records,
            Publication(doi=DOI, doi_url=f"https://doi.org/{DOI}"),
        )
        ledger = PBodyLedger(
            dataset=self.name,
            n_rows=n_rows,
            n_allele_rows=len(table.alleles),
            n_wildtype_rows=1,
            n_records=len(records),
            n_under_systematic_name=n_systematic,
            n_under_released_identifier=len(records) - n_systematic,
            wildtype_rule=WILDTYPE_RULE,
        )
        with open(osp.join(self.root, LEDGER_FILENAME), "w") as handle:
            handle.write(ledger.model_dump_json(indent=2))
        log.info(
            "Kofoed 2015 Table S5: %d records from %d rows (1 wild-type reference row)",
            len(records),
            n_rows,
        )

    def preprocess_raw(self, df: Any, preprocess: dict[str, Any] | None = None) -> Any:
        """Preprocessing is handled inside process() for this dataset."""
        return df

    def create_experiment(self) -> None:
        """Experiment construction is handled inline in process() for this dataset."""
        raise NotImplementedError


def main() -> None:
    """Build/load both datasets for interactive debugging."""
    from dotenv import load_dotenv

    load_dotenv()
    data_root = os.environ["DATA_ROOT"]
    for cls, name in (
        (BarcodeIntensityKofoed2015Dataset, "barcode_intensity_kofoed2015"),
        (PBodyKofoed2015Dataset, "pbody_kofoed2015"),
    ):
        dataset = cls(root=osp.join(data_root, "data/torchcell", name))
        print(f"{cls.__name__}: len = {len(dataset)}")
        print(dataset[0])


if __name__ == "__main__":
    main()
