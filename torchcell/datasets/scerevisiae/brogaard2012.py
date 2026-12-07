# torchcell/datasets/scerevisiae/brogaard2012
# [[torchcell.datasets.scerevisiae.brogaard2012]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/datasets/scerevisiae/brogaard2012
# Test file: tests/torchcell/datasets/scerevisiae/test_brogaard2012.py
"""Brogaard 2012: the chemical map of nucleosome centers in S. cerevisiae.

Brogaard K, Xi L, Wang J-P, Widom J. "A map of nucleosome positions in yeast at
base-pair resolution." Nature 486:496-501 (2012), doi:10.1038/nature11142.

What was measured. Histone H4 carries an engineered cysteine (H4S47C) that anchors a
copper-chelating label next to the DNA backbone; hydroxyl radicals made at the label
cleave the DNA at sites flanking the nucleosome center, the cleavage fragments are
sequenced, and a Bayesian deconvolution turns the cleavage pattern into a nucleosome
center positioning (NCP) score per genomic position. Six independent mapping
experiments were combined into one data set.

What is released, and what is stored. Two Supplementary Tables, each a whitespace
table with no header and four columns (chromosome, position, NCP score, NCP
score/noise ratio), each deposited twice with different rows:

- the NIH author manuscript's supplements on PMC (PMC3786739, NIHMS370046):
  Supplementary Table 2, the unique map, 67,543 rows (``si/si5.txt``), and
  Supplementary Table 3, the redundant map, 351,264 rows (``si/si4.txt``);
- the Nature version of record's supplements (Springer ESM, MOESM263 and MOESM264):
  the unique map, 67,548 rows (``si/si7.txt``), and the redundant map, 344,720 rows
  (``si/si8.txt``).

The two deposits are not copies. Measured: 64,041 unique-map rows and 326,454
redundant-map rows are printed alike in both; the rows that differ are 3,319 of the
author manuscript's 3,502 unique-only rows and 15,980 of its 24,810 redundant-only
rows on chrX (every version-of-record-only row is on chrX), and the version of
record's smallest score/noise ratio is 0.41 where the author manuscript's is 0.40.
Both Supplementary Information PDFs state 67,543 and 351,264 and ">=0.40", which the
author manuscript's tables match and the version of record's do not. Neither deposit
is chosen here: both were released, so both are stored, and each record names its
file in ``call_ref``.

One record is one released table: a ``NucleosomePositionExperiment`` whose phenotype
carries every row of its table as a ``NucleosomeCall``, in release order, with the
chromosome name, position and the two scores as printed. The store therefore holds 4
records carrying 67,543 + 351,264 + 67,548 + 344,720 = 831,075 calls, and no row is
filtered, merged or deduplicated. Within each deposit every row of the unique map also
appears in the redundant map with the same two scores (measured: 67,543 of 67,543 and
67,548 of 67,548); neither map is derived here from the other.

Counts the release states about itself that the tables do not match are recorded,
not reconciled: the Supplementary Methods also write "a final unique map of 67,517
nucleosomes and a redundant map of 355,923 nucleosomes", while the main text, the
table-selection paragraph and the two files agree on 67,543 and 351,264.

Genotype. One strain: BY4741 with the H4S47C substitution in ``HHF1`` and ``HHF2``
replaced by a ura3 marker. The paper names both genes by symbol, so each is a
``ReleasedIdentifierPerturbation`` under the released symbol; no annotation is
consulted and no systematic name is derived.

Environment. YPD, liquid, harvested in mid-log phase, which is stated in
``Environment.growth_phase``. The growth temperature and the
oxygen regime are not stated in the paper or the Supplementary Information, so both
are typed gaps.

Coordinates. Each call is the shared ``ReleasedLocus`` (chromosome and position as
printed; a center is a point, so it has no end and no strand). Positions are on the
build the Supplementary Methods name ("UCSC -SAC2 version"), carried as a
``ReleasedGenomeBuild`` under that released name. The release does not say whether
the position column is 0-based or 1-based, so the build's ``coordinate_convention``
is a typed gap and the positions are stored as printed.

No genome is consulted anywhere in this module.
"""

from __future__ import annotations

import json
import logging
import math
import os
import os.path as osp
from enum import StrEnum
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
from torchcell.datamodels.media import YPD_LIQUID
from torchcell.datamodels.schema import (
    ArtifactRef,
    CultureGrowthPhase,
    Environment,
    EukaryoticStrainBackground,
    Experiment,
    ExperimentReference,
    Genotype,
    Media,
    NucleosomeCall,
    NucleosomeMapKind,
    NucleosomePositionExperiment,
    NucleosomePositionExperimentReference,
    NucleosomePositionPhenotype,
    Publication,
    ReleasedGenomeBuild,
    ReleasedIdentifierPerturbation,
    ReleasedKind,
    StrainReferenceGenome,
)
from torchcell.datamodels.strain_background import standard_background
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
CITATION_KEY = "brogaardMapNucleosomePositions2012"
PAPER_DOI = "10.1038/nature11142"
PAPER_TITLE = "A map of nucleosome positions in yeast at base-pair resolution"
RAW_DIR_REL = f"torchcell-raw/{CITATION_KEY}"
GEO_SERIES = "GSE36063"

#: MinerU OCR of the publisher PDF, in the literature mirror.
PAPER_MD = "paper.md"
PAPER_MD_SHA256 = "6015cc8db0498eaa492ea4fed537e3507ab83db6ed15f52f1edf29ef1e0aafef"
#: MinerU OCR of the Supplementary Information PDF (Supplementary Methods, Figures
#: and the legends of Supplementary Tables 1-3), in the literature mirror. This is the
#: NIH author manuscript's copy (PMC NIHMS370046 supplement 3).
SI_MD = "si/si3.md"
SI_MD_SHA256 = "ee95e008b1bce8cbd5d183c2a7d88bda5a5ba7095677fb8c412c9a35f238a1f2"
#: MinerU OCR of the Nature version of record's Supplementary Information PDF
#: (Springer ESM MOESM262), in the literature mirror.
SI_VOR_MD = "si/si6.md"
SI_VOR_MD_SHA256 = "51526c2d5d424e96081e7b4ff24053b7ec67473b39db352f55207a29dc60508d"
_OCR_SHA256 = {
    PAPER_MD: PAPER_MD_SHA256,
    SI_MD: SI_MD_SHA256,
    SI_VOR_MD: SI_VOR_MD_SHA256,
}
_OCR_METHOD = {
    PAPER_MD: "MinerU OCR of the publisher PDF (torchcell-library mirror)",
    SI_MD: "MinerU OCR of the Supplementary Information PDF of the NIH author "
    "manuscript (torchcell-library mirror)",
    SI_VOR_MD: "MinerU OCR of the Supplementary Information PDF of the Nature version "
    "of record (torchcell-library mirror)",
}

BACKGROUND_STRAIN = "BY4741"
GENOME_BUILD = "UCSC SAC2"
N_MAPPING_EXPERIMENTS = 6
#: The largest overlap the unique map allows between two neighbors, in base pairs.
UNIQUE_MAX_OVERLAP_BP = 40
#: Columns of both released tables, in file order (the files carry no header).
N_COLUMNS = 4


class Deposit(StrEnum):
    """Where a copy of the Supplementary Tables was deposited.

    - ``pmc_author_manuscript``: the NIH author manuscript's supplements on PMC
      (PMC3786739, NIHMS370046).
    - ``nature_version_of_record``: the supplements of the published article on
      Nature's site (Springer ESM).
    """

    pmc_author_manuscript = "pmc_author_manuscript"
    nature_version_of_record = "nature_version_of_record"


class ReleasedMap(BaseModel):
    """One released table: which map it is, where it is mirrored, and its pins."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    map_kind: NucleosomeMapKind
    deposit: Deposit
    supplementary_table: str
    relpath: str
    filename: str
    original_filename: str
    sha256: str
    n_bytes: int
    n_rows: int

    def call_ref(self) -> ArtifactRef:
        """The sha256-pinned raw-mirror file the map's calls are read from."""
        return ArtifactRef(
            tier="raw",
            key=CITATION_KEY,
            path=self.relpath,
            sha256=self.sha256,
            bytes=self.n_bytes,
            media_type="text/plain",
        )


UNIQUE_MAP = ReleasedMap(
    map_kind=NucleosomeMapKind.unique,
    deposit=Deposit.pmc_author_manuscript,
    supplementary_table="Supplementary Table 2",
    relpath="si/si5.txt",
    filename="si5.txt",
    original_filename="NIHMS370046-supplement-5.txt",
    sha256="8e2b583c32a1b34a1f736286d00ae3f5ea345da576cf56a295c2b0d5144af4d8",
    n_bytes=2701720,
    n_rows=67543,
)
REDUNDANT_MAP = ReleasedMap(
    map_kind=NucleosomeMapKind.redundant,
    deposit=Deposit.pmc_author_manuscript,
    supplementary_table="Supplementary Table 3",
    relpath="si/si4.txt",
    filename="si4.txt",
    original_filename="NIHMS370046-supplement-4.txt",
    sha256="c6ed9f60b55f58910c6d76900914f39d747cf0cf8af0ab0d528ad9905c241510",
    n_bytes=14050560,
    n_rows=351264,
)
VOR_UNIQUE_MAP = ReleasedMap(
    map_kind=NucleosomeMapKind.unique,
    deposit=Deposit.nature_version_of_record,
    supplementary_table="Supplementary Table 2",
    relpath="si/si7.txt",
    filename="si7.txt",
    original_filename="41586_2012_BFnature11142_MOESM263_ESM.txt",
    sha256="a3146b53c91a302dc22564c90c96307dde25ad9839d961f8e15e54f81c430243",
    n_bytes=2701920,
    n_rows=67548,
)
VOR_REDUNDANT_MAP = ReleasedMap(
    map_kind=NucleosomeMapKind.redundant,
    deposit=Deposit.nature_version_of_record,
    supplementary_table="Supplementary Table 3",
    relpath="si/si8.txt",
    filename="si8.txt",
    original_filename="41586_2012_BFnature11142_MOESM264_ESM.txt",
    sha256="9bf91efa0d37fa69a3b287069998357104c0ab40b7fb3a65f5aeae4d62ba4707",
    n_bytes=13788800,
    n_rows=344720,
)
#: Record order of the store: the author manuscript's unique (0) and redundant (1)
#: maps, then the version of record's unique (2) and redundant (3) maps.
RELEASED_MAPS: tuple[ReleasedMap, ...] = (
    UNIQUE_MAP,
    REDUNDANT_MAP,
    VOR_UNIQUE_MAP,
    VOR_REDUNDANT_MAP,
)

N_RELEASED_ROWS = sum(released.n_rows for released in RELEASED_MAPS)
N_RECORDS = len(RELEASED_MAPS)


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
    """A SourcedValue pinned to a mirrored Brogaard 2012 OCR artifact."""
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


STRAIN_QUOTE = (
    "The H4S47C S. cerevisiae strain was engineered in the BY4741 (MATa, his3∆1, "
    "leu2∆0, met15∆0, ura3∆0) background. The H4S47C mutation was made in the HHF1 "
    "gene. The second histone H4 gene, HHF2, was knocked out and replaced with the "
    "ura3 selection marker."
)
CULTURE_QUOTE = (
    "The H4S47C S. cerevisiae strain was grown in YPD (10% yeast extract, 20% "
    "peptone and 20% dextrose) to a density of $\\sim 1.5 \\times 10^{7}$ cells/ml."
)
GROWTH_PHASE_QUOTE = (
    "Cells grown to mid-log phase were collected, permeabilized and labelled with "
    "N-(1,10 phenanthroline-5-yl)iodoacetamide."
)
EXPERIMENTS_QUOTE = (
    "Six independent mapping experiments were sequenced – four using single end "
    "sequencing and two using paired end sequencing."
)
ALIGNMENT_QUOTE = (
    "The sequencing reads from the six experiments were first mapped to the yeast "
    "genome (UCSC -SAC2 version)."
)
NCP_SCORE_QUOTE = (
    "We define the nucleosome center positioning (NCP) score at position i as the "
    "average of the Watson and Crick NCP scores"
)
NOISE_RATIO_QUOTE = (
    "We used the ratio of $\\overline{k}_i / \\lambda_i^0$ as the signal/noise ratio "
    "index for a!positioned nucleosome at location i."
)
UNIQUE_SET_QUOTE = (
    "67,543 corresponding to 90% that have highest NCP score/noise ratio were "
    "further selected in the unique set to represent the collection of most likely "
    "nucleosome positions (**Supplementary Table 2**)."
)
REDUNDANT_SET_QUOTE = (
    "comprehensive redundant set by including all positions that have NCP "
    "score/noise ratio >=0.40 which corresponds to the smallest "
    "$\\overline{k}_i / \\lambda_i^0$ value from the unique map of 67,543 "
    "nucleosomes. In total 351,264 positions were selected (**Supplementary Table "
    "3**)."
)
OVERLAP_QUOTE = (
    "By this approach, we allowed a maximum of 40 bp overlap between two "
    "neighboring nucleosomes."
)
TABLE_2_LEGEND_QUOTE = (
    "**Supplementary Table 2| List of nucleosomes in the unique map with NCP score "
    "and NCP score/noise ratio.**"
)
TABLE_3_LEGEND_QUOTE = (
    "**Supplementary Table 3| List of nucleosomes in the redundant map with NCP "
    "score and NCP score/noise ratio.**"
)
COMBINED_MAP_QUOTE = (
    "Hence we combined the six independent data sets and produced a final unique "
    "map of 67,543 nucleosomes (Supplementary Methods), allowing two neighbouring "
    "nucleosomes to overlap by no more than 40 base pairs (bp)"
)
OTHER_COUNTS_QUOTE = (
    "We therefore combined the six data sets and created a final unique map of "
    "67,517 nucleosomes and a redundant map of 355,923 nucleosomes."
)
VOR_REDUNDANT_SET_QUOTE = (
    "comprehensive redundant set by including all positions that have NCP "
    "score/noise ratio >=0.40 which corresponds to the smallest "
    "$\\overline{k}_i / \\lambda_i^0$ value from the unique map of 67,543 "
    "nucleosomes. In total 351,264 positions were selected (**Supplementary Table "
    "3**)."
)
GEO_QUOTE = (
    "Sequence data are deposited in National Center for Biotechnology Information "
    "Gene Expression Omnibus database under accession number GSE36063."
)

_METHODS = "Supplementary Methods"

SOURCED_VALUES: dict[str, SourcedValue] = {
    "strain": _sv(
        "BY4741 MATa his3∆1 leu2∆0 met15∆0 ura3∆0; HHF1 H4S47C; HHF2 replaced by ura3",
        STRAIN_QUOTE,
        page=f"{_METHODS} 1, 'H4S47C Saccharomyces cerevisiae strain'",
    ),
    "culture": _sv(
        "YPD",
        CULTURE_QUOTE,
        page=f"{_METHODS} 2, 'In vivo chemical mapping'",
        note="the parenthetical percentages (10% yeast extract, 20% peptone, 20% "
        "dextrose) are ten times the standard YPD recipe (1%, 2%, 2%) and read as "
        "grams per liter written as percent; the medium is stored under its released "
        "name YPD with the library recipe and this sentence as its provenance, and "
        "the printed percentages are not stored as component amounts. The harvest "
        "density of about 1.5e7 cells per ml has no schema field and stays in this "
        "quote",
    ),
    "growth_phase": _sv(
        CultureGrowthPhase.exponential.value,
        GROWTH_PHASE_QUOTE,
        uri=PAPER_MD,
        page="Methods Summary",
    ),
    "n_mapping_experiments": _sv(
        N_MAPPING_EXPERIMENTS,
        EXPERIMENTS_QUOTE,
        page=f"{_METHODS} 3, 'Preparation of mapped DNA fragment for ABI SOLiD sequencing'",
    ),
    "combined_map": _sv(
        N_MAPPING_EXPERIMENTS,
        COMBINED_MAP_QUOTE,
        uri=PAPER_MD,
        page="main text, 'A chemical approach to mapping nucleosomes'",
        note="the released maps are of the six data sets combined, so each map is "
        "one measurement over six independent mapping experiments",
    ),
    "genome_build": _sv(
        GENOME_BUILD,
        ALIGNMENT_QUOTE,
        page=f"{_METHODS} 5, 'Data'",
        note="stored as the build name without the OCR's stray hyphen; the released "
        "name, not an assembly-set id",
    ),
    "ncp_score": _sv(
        "NCP score: mean of the Watson and Crick deconvolved scores at a position",
        NCP_SCORE_QUOTE,
        page=f"{_METHODS} 9, 'Selection of unique and redundant nucleosome sets'",
    ),
    "ncp_score_noise_ratio": _sv(
        "NCP score divided by the mean of the two strands' noise estimates",
        NOISE_RATIO_QUOTE,
        page=f"{_METHODS} 9, 'Selection of unique and redundant nucleosome sets'",
    ),
    "unique_map": _sv(
        UNIQUE_MAP.n_rows,
        UNIQUE_SET_QUOTE,
        page=f"{_METHODS} 9, 'Selection of unique and redundant nucleosome sets'",
    ),
    "redundant_map": _sv(
        REDUNDANT_MAP.n_rows,
        REDUNDANT_SET_QUOTE,
        page=f"{_METHODS} 9, 'Selection of unique and redundant nucleosome sets'",
        note="the stated threshold is >=0.40; the smallest ratio in the author "
        "manuscript's redundant table is 0.400 and in its unique table 0.404; in "
        "the version of record's tables both are 0.41",
    ),
    "unique_max_overlap_bp": _sv(
        UNIQUE_MAX_OVERLAP_BP,
        OVERLAP_QUOTE,
        page=f"{_METHODS} 9, 'Selection of unique and redundant nucleosome sets'",
    ),
    "table_2_columns": _sv(
        "chromosome, position, NCP score, NCP score/noise ratio",
        TABLE_2_LEGEND_QUOTE,
        page="Supplementary Table legends",
        note="the released file has no header; the legend names the two score "
        "columns in the order the file prints them, after the chromosome and the "
        "position",
    ),
    "table_3_columns": _sv(
        "chromosome, position, NCP score, NCP score/noise ratio",
        TABLE_3_LEGEND_QUOTE,
        page="Supplementary Table legends",
    ),
    "other_counts": _sv(
        "67,517 unique and 355,923 redundant",
        OTHER_COUNTS_QUOTE,
        page=f"{_METHODS} 5, 'Data'",
        note="a second pair of counts in the author manuscript's Supplementary "
        "Methods (the version of record's prints 67,543 and 351,264 here); the main "
        "text, the nucleosome-calling paragraph and the author manuscript's two "
        "tables give 67,543 and 351,264. Recorded as a contradiction inside the "
        "source, not reconciled",
    ),
    "geo": _sv(GEO_SERIES, GEO_QUOTE, uri=PAPER_MD, page="Author Information"),
    "version_of_record_counts": _sv(
        "67,543 unique and 351,264 redundant, ratio >=0.40",
        VOR_REDUNDANT_SET_QUOTE,
        uri=SI_VOR_MD,
        page=f"{_METHODS} 9, 'Selection of unique and redundant nucleosome sets'",
        note="the version of record's Supplementary Information prints the same "
        "counts and threshold as the author manuscript's, but its two deposited "
        "tables hold 67,548 and 344,720 rows with a smallest ratio of 0.41, and 3,507 "
        "unique-map and 18,266 redundant-map rows, all on chrX, that the author "
        "manuscript's tables do not print. Both deposits are stored as released; the "
        "disagreement is recorded, not reconciled",
    ),
}

_LOOKED_IN = Provenance(
    source_uri=SI_MD,
    citation_key=CITATION_KEY,
    sha256=SI_MD_SHA256,
    method="full read of the main text and the Supplementary Information OCR",
)

TEMPERATURE_GAP = ProvenanceGap(
    field="temperature",
    reason=ProvenanceGapReason.not_reported_by_primary,
    looked_in=_LOOKED_IN,
    note="no growth temperature is stated; the temperatures the Supplementary "
    "Methods give (room temperature, 42 C) are of steps on collected cells and "
    "purified DNA",
)
AEROBICITY_GAP = ProvenanceGap(
    field="aerobicity",
    reason=ProvenanceGapReason.not_reported_by_primary,
    looked_in=_LOOKED_IN,
    note="the culture vessel and aeration are not described",
)
COORDINATE_CONVENTION_GAP = ProvenanceGap(
    field="coordinate_convention",
    reason=ProvenanceGapReason.not_reported_by_primary,
    looked_in=_LOOKED_IN,
    note="neither the paper, the Supplementary Methods nor the table legends say "
    "whether the position column counts from 0 or from 1, and the released tables "
    "carry no header; the smallest printed position is 55, so the values do not "
    "decide it either. Positions are stored as printed",
)
REFERENCE_MAP_GAP = ProvenanceGap(
    field="nucleosomes",
    reason=ProvenanceGapReason.not_reported_by_primary,
    looked_in=_LOOKED_IN,
    note="no nucleosome map of the untagged BY4741 parent exists: the mapping "
    "chemistry cleaves from the engineered H4S47C cysteine, so the parent is the "
    "no-cleavage control of the method and has no called centers to release",
)


# --------------------------------------------------------------------------- #
# Mirror
# --------------------------------------------------------------------------- #
def _data_root() -> str:
    from dotenv import load_dotenv

    load_dotenv()
    return os.environ["DATA_ROOT"]


def raw_mirror_dir(data_root: str | None = None) -> Path:
    """``$DATA_ROOT/torchcell-raw/brogaardMapNucleosomePositions2012``."""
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


def parse_call(line: str, line_number: int) -> NucleosomeCall:
    """One table row as a call: chromosome, position, NCP score, NCP score/noise."""
    fields = line.split()
    if len(fields) != N_COLUMNS:
        raise ReleaseShapeError(
            f"line {line_number} has {len(fields)} fields, expected {N_COLUMNS}: "
            f"{line!r}"
        )
    chromosome, position, score, ratio = fields
    if not position.isdigit():
        raise ReleaseShapeError(
            f"line {line_number} has a non-integer position {position!r}"
        )
    return NucleosomeCall(
        chromosome=chromosome,
        start=int(position),
        ncp_score=float(score),
        ncp_score_noise_ratio=float(ratio),
    )


def read_map(path: str | Path, n_rows: int) -> list[NucleosomeCall]:
    """Every row of one released table, in file order; the row count is pinned.

    A blank line is a shape error, not a row to skip: the release has none, and a
    silently skipped line is how a count drifts.
    """
    calls: list[NucleosomeCall] = []
    with open(path, encoding="ascii") as handle:
        for line_number, line in enumerate(handle, start=1):
            calls.append(parse_call(line, line_number))
    if len(calls) != n_rows:
        raise ReleaseShapeError(
            f"{path} holds {len(calls)} rows, the loader pins {n_rows}"
        )
    return calls


# --------------------------------------------------------------------------- #
# Record parts
# --------------------------------------------------------------------------- #
def brogaard_media() -> Media:
    """Liquid YPD, under the library recipe, with the paper's sentence attached."""
    return Media(
        name=YPD_LIQUID.name,
        state="liquid",
        is_synthetic=False,
        base_medium="YPD",
        components=list(YPD_LIQUID.components),
        provenance=[*YPD_LIQUID.provenance, SOURCED_VALUES["culture"]],
    )


def brogaard_environment() -> Environment:
    """YPD batch culture harvested in mid-log phase; temperature and oxygen are gaps."""
    return Environment(
        media=brogaard_media(),
        growth_phase=CultureGrowthPhase.exponential,
        temperature=None,
        aerobicity=None,
        provenance_gaps=[TEMPERATURE_GAP, AEROBICITY_GAP],
    )


def brogaard_background() -> EukaryoticStrainBackground:
    """BY4741, whose genotype the Supplementary Methods state in full."""
    return standard_background(BACKGROUND_STRAIN, provenance=[SOURCED_VALUES["strain"]])


def reference_genome() -> StrainReferenceGenome:
    """BY4741 on the S288C R64 assembly set, the background the strain was built in."""
    return StrainReferenceGenome(
        species="Saccharomyces cerevisiae",
        strain=BACKGROUND_STRAIN,
        ploidy="haploid",
        background=brogaard_background(),
        assembly_set=SGD_S288C_R64,
        assembly_accession=SGD_S288C_R64_GENBANK_ACCESSION,
    )


def brogaard_genotype() -> Genotype:
    """H4S47C in HHF1 and HHF2 replaced by a ura3 marker, under the released symbols."""
    return Genotype(
        perturbations=[
            ReleasedIdentifierPerturbation(
                systematic_gene_name="HHF1",
                perturbed_gene_name="H4S47C",
                gene_namespace="scerevisiae_s288c_sgd_systematic",
                identifier_kind="gene symbol",
                released_kind=ReleasedKind.sequence_allele,
                strain_id=BACKGROUND_STRAIN,
            ),
            ReleasedIdentifierPerturbation(
                systematic_gene_name="HHF2",
                perturbed_gene_name="HHF2",
                gene_namespace="scerevisiae_s288c_sgd_systematic",
                identifier_kind="gene symbol",
                released_kind=ReleasedKind.deletion,
                cassette="ura3",
                strain_id=BACKGROUND_STRAIN,
            ),
        ]
    )


def released_genome_build() -> ReleasedGenomeBuild:
    """The build the reads were mapped to; its counting convention is not stated."""
    return ReleasedGenomeBuild(
        name=GENOME_BUILD,
        coordinate_convention=None,
        provenance_gaps=[COORDINATE_CONVENTION_GAP],
    )


def map_phenotype(
    released: ReleasedMap, calls: list[NucleosomeCall]
) -> NucleosomePositionPhenotype:
    """One released table as a phenotype: its calls, file, build and experiments."""
    return NucleosomePositionPhenotype(
        map_kind=released.map_kind,
        genome_build=released_genome_build(),
        nucleosomes=calls,
        call_ref=released.call_ref(),
        n_samples=N_MAPPING_EXPERIMENTS,
    )


def reference_phenotype(map_kind: NucleosomeMapKind) -> NucleosomePositionPhenotype:
    """The untagged parent's map, which does not exist: a typed gap on the calls."""
    return NucleosomePositionPhenotype(
        map_kind=map_kind,
        genome_build=released_genome_build(),
        nucleosomes=None,
        provenance_gaps=[REFERENCE_MAP_GAP],
    )


def publication() -> Publication:
    """The Nature paper."""
    return Publication(doi=PAPER_DOI, doi_url=f"https://doi.org/{PAPER_DOI}")


# --------------------------------------------------------------------------- #
# Count accounting
# --------------------------------------------------------------------------- #
class MapLedger(BaseModel):
    """Released rows against stored calls, for one released table."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    map_kind: NucleosomeMapKind
    deposit: Deposit
    supplementary_table: str
    relpath: str
    sha256: str
    record_index: int
    released_rows: int
    stored_calls: int
    chromosomes: dict[str, int]
    min_ncp_score: float
    max_ncp_score: float
    min_ncp_score_noise_ratio: float
    max_ncp_score_noise_ratio: float

    @model_validator(mode="after")
    def _every_row_is_stored(self) -> MapLedger:
        """No released row is left out: stored calls equal released rows."""
        if self.stored_calls != self.released_rows:
            raise ValueError(
                f"{self.relpath}: {self.released_rows} released rows but "
                f"{self.stored_calls} stored calls"
            )
        if sum(self.chromosomes.values()) != self.stored_calls:
            raise ValueError(f"{self.relpath}: per-chromosome counts do not sum")
        return self


class ReleaseLedger(BaseModel):
    """The whole release: one entry per table, and the totals a reader checks."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    citation_key: str
    maps: list[MapLedger]
    released_rows: int
    stored_calls: int
    stored_records: int
    withheld_rows: int
    #: Per deposit: unique-map rows its redundant map prints with the same scores.
    unique_calls_also_in_redundant: dict[Deposit, int]
    #: Per map kind: author-manuscript rows the version of record prints alike.
    rows_in_both_deposits: dict[NucleosomeMapKind, int]

    @model_validator(mode="after")
    def _accounted(self) -> ReleaseLedger:
        """Totals are the sums of the per-table entries.

        Each entry already refuses a table whose stored calls differ from its
        released rows, so ``withheld_rows`` can only be 0 here; it is written out
        so the ledger file states it.
        """
        if self.released_rows != sum(entry.released_rows for entry in self.maps):
            raise ValueError("released_rows is not the sum of the tables")
        if self.stored_calls != sum(entry.stored_calls for entry in self.maps):
            raise ValueError("stored_calls is not the sum of the tables")
        if self.stored_records != len(self.maps):
            raise ValueError("one record per released table")
        if self.withheld_rows != self.released_rows - self.stored_calls:
            raise ValueError("withheld_rows is released minus stored")
        return self


def map_ledger(
    released: ReleasedMap, record_index: int, calls: list[NucleosomeCall]
) -> MapLedger:
    """The accounting entry of one stored map."""
    chromosomes: dict[str, int] = {}
    for call in calls:
        chromosomes[call.chromosome] = chromosomes.get(call.chromosome, 0) + 1
    scores = [call.ncp_score for call in calls]
    ratios = [call.ncp_score_noise_ratio for call in calls]
    return MapLedger(
        map_kind=released.map_kind,
        deposit=released.deposit,
        supplementary_table=released.supplementary_table,
        relpath=released.relpath,
        sha256=released.sha256,
        record_index=record_index,
        released_rows=released.n_rows,
        stored_calls=len(calls),
        chromosomes=chromosomes,
        min_ncp_score=min(scores, default=math.nan),
        max_ncp_score=max(scores, default=math.nan),
        min_ncp_score_noise_ratio=min(ratios, default=math.nan),
        max_ncp_score_noise_ratio=max(ratios, default=math.nan),
    )


def shared_calls(unique: list[NucleosomeCall], redundant: list[NucleosomeCall]) -> int:
    """How many unique-map rows the redundant map prints with the same two scores."""
    printed = {
        (call.chromosome, call.start): (call.ncp_score, call.ncp_score_noise_ratio)
        for call in redundant
    }
    return sum(
        printed.get((call.chromosome, call.start))
        == (call.ncp_score, call.ncp_score_noise_ratio)
        for call in unique
    )


# --------------------------------------------------------------------------- #
# Dataset
# --------------------------------------------------------------------------- #
@register_dataset
class NucleosomePositionBrogaard2012Dataset(ExperimentDataset):
    """Brogaard 2012: one record per released table, 4 records, 831,075 calls."""

    organism = Organism.scerevisiae

    def __init__(
        self,
        root: str = "data/torchcell/nucleosome_position_brogaard2012",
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
        return NucleosomePositionExperiment

    @property
    def reference_class(self) -> type[ExperimentReference]:
        """Experiment-reference schema class produced by this dataset."""
        return NucleosomePositionExperimentReference

    @property
    def raw_file_names(self) -> list[str]:
        """The four released tables, the only files this loader consumes."""
        return [released.filename for released in RELEASED_MAPS]

    def download(self) -> None:
        """Link the four tables out of the raw mirror, sha256-verified.

        The mirror manifest must record the digest this loader pins
        (``ManifestPinMismatchError`` otherwise), so a re-deposited file with other
        bytes cannot be read as this release.
        """
        data_root = _data_root()
        manifest = load_manifest(data_root)
        os.makedirs(self.raw_dir, exist_ok=True)
        for released in RELEASED_MAPS:
            check_manifest_pin(
                released.relpath,
                manifest_sha256(manifest, released.relpath),
                released.sha256,
            )
            link_verified(
                raw_mirror_dir(data_root) / released.relpath,
                osp.join(self.raw_dir, released.filename),
                released.sha256,
            )
        log.info("Brogaard 2012 tables linked into %s (sha256 verified)", self.raw_dir)

    @post_process
    def process(self) -> None:
        """Build one record per released table, in ``RELEASED_MAPS`` order."""
        verify_raw_files(
            self.raw_dir,
            {released.filename: released.sha256 for released in RELEASED_MAPS},
        )
        os.makedirs(self.preprocess_dir, exist_ok=True)
        genotype = brogaard_genotype()
        environment = brogaard_environment()
        genome = reference_genome()
        pub = publication()
        entries: list[MapLedger] = []
        by_table: dict[tuple[Deposit, NucleosomeMapKind], list[NucleosomeCall]] = {}
        env, interned_env = self._open_write_lmdb(osp.join(self.processed_dir, "lmdb"))
        with env.begin(write=True) as txn, interned_env.begin(write=True) as itxn:
            for idx, released in enumerate(RELEASED_MAPS):
                calls = read_map(
                    osp.join(self.raw_dir, released.filename), released.n_rows
                )
                by_table[(released.deposit, released.map_kind)] = calls
                experiment = NucleosomePositionExperiment(
                    dataset_name=self.name,
                    genotype=genotype,
                    environment=environment,
                    phenotype=map_phenotype(released, calls),
                )
                reference = NucleosomePositionExperimentReference(
                    dataset_name=self.name,
                    genome_reference=genome,
                    environment_reference=environment,
                    phenotype_reference=reference_phenotype(released.map_kind),
                )
                txn.put(
                    f"{idx}".encode(),
                    self._intern_record(experiment, reference, pub, itxn),
                )
                entries.append(map_ledger(released, idx, calls))
        env.close()
        interned_env.close()
        ledger = ReleaseLedger(
            citation_key=CITATION_KEY,
            maps=entries,
            released_rows=sum(released.n_rows for released in RELEASED_MAPS),
            stored_calls=sum(entry.stored_calls for entry in entries),
            stored_records=len(entries),
            withheld_rows=0,
            unique_calls_also_in_redundant={
                deposit: shared_calls(
                    by_table[(deposit, NucleosomeMapKind.unique)],
                    by_table[(deposit, NucleosomeMapKind.redundant)],
                )
                for deposit in Deposit
                if (deposit, NucleosomeMapKind.unique) in by_table
                and (deposit, NucleosomeMapKind.redundant) in by_table
            },
            rows_in_both_deposits={
                kind: shared_calls(
                    by_table[(Deposit.pmc_author_manuscript, kind)],
                    by_table[(Deposit.nature_version_of_record, kind)],
                )
                for kind in NucleosomeMapKind
                if (Deposit.pmc_author_manuscript, kind) in by_table
                and (Deposit.nature_version_of_record, kind) in by_table
            },
        )
        with open(osp.join(self.preprocess_dir, "release_ledger.json"), "w") as handle:
            json.dump(ledger.model_dump(mode="json"), handle, indent=2)
        pd.DataFrame(
            [
                {
                    "record_index": entry.record_index,
                    "map_kind": entry.map_kind.value,
                    "deposit": entry.deposit.value,
                    "supplementary_table": entry.supplementary_table,
                    "released_rows": entry.released_rows,
                    "stored_calls": entry.stored_calls,
                }
                for entry in entries
            ]
        ).to_csv(osp.join(self.preprocess_dir, "data.csv"), index=False)
        log.info(
            "Wrote %d Brogaard 2012 map records carrying %d calls",
            ledger.stored_records,
            ledger.stored_calls,
        )

    @classmethod
    def compute_gene_set(self) -> GeneSet:
        """The two histone H4 genes the strain edits, under their released symbols."""
        return GeneSet(brogaard_genotype().systematic_gene_names)

    def preprocess_raw(
        self, df: pd.DataFrame, preprocess: dict[str, Any] | None = None
    ) -> pd.DataFrame:
        """Preprocessing happens inside process() for this dataset."""
        return df

    def create_experiment(self) -> None:
        """Records are assembled inside process()."""
        raise NotImplementedError(
            "NucleosomePositionBrogaard2012Dataset builds its records in process()"
        )


def verify_build(dataset_root: str, data_root: str | None = None) -> Any:
    """L0-L4 report for a built store (``build_dataset_lmdb --verify`` calls this)."""
    from torchcell.verification import runners

    return runners.verify_nucleosome_position_dataset(
        "nucleosome_position_brogaard2012",
        data_root or _data_root(),
        abs_root=dataset_root,
    )


def main() -> None:
    """Build/load the dataset and print each record's summary."""
    data_root = _data_root()
    dataset = NucleosomePositionBrogaard2012Dataset(
        root=osp.join(data_root, "data/torchcell/nucleosome_position_brogaard2012")
    )
    print(f"len = {len(dataset)}")
    for index in range(len(dataset)):
        experiment = NucleosomePositionExperiment.model_validate(
            dataset[index]["experiment"]
        )
        print(repr(experiment.phenotype))


if __name__ == "__main__":
    main()
