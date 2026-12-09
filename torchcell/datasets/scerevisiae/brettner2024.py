# torchcell/datasets/scerevisiae/brettner2024
# [[torchcell.datasets.scerevisiae.brettner2024]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/datasets/scerevisiae/brettner2024
# Test file: tests/torchcell/datasets/scerevisiae/test_brettner2024.py
"""Brettner 2024: SPLiT-seq UMI counts of S288C and BY4741 along a growth curve.

Brettner et al. 2024 (Yeast 41:242, doi:10.1002/yea.3927; citation key
``brettnerUltraHighthroughputMassively2024``) adapt SPLiT-seq, a split-pool
combinatorial-barcoding single-cell RNA-seq method, to yeast. Fixed and permeabilized
cells are reverse transcribed in situ in 48 wells with well-specific barcoded primers,
pooled, and split twice more through 96-well ligation plates, so the three barcodes a
transcript carries name the path its cell took.

What the release is
-------------------
GEO GSE251966 holds seven STARsolo matrices, one per sequenced sublibrary of three
experiments (``exp1s1`` to ``exp3s2``), "in their raw form without any filtering": a
column for every one of the 96^3 = 884,736 barcode combinations, counted with
multi-mapping UMIs spread uniformly (``UniqueAndMult-Uniform``), so a count is a
float. The barcode string is ``round3_round2_round1``.

One record is ONE barcode combination that carries at least one count, in a
sublibrary. It is not a called cell. The authors' cell filter (a "knee" cut) and their
merge of a cell's two round-1 barcodes are functions their analysis script calls and
never defines, so neither is applied: nothing is filtered and nothing is collapsed.
Each reverse-transcription well holds two barcoded primers, an oligo-dT and a random
hexamer ("well E1 mixed with A1, etc."), so a cell appears under two combinations
that share the round-2 and round-3 barcodes; the record states the primer and the
reverse-transcription well, which is what joins them downstream.

Which combinations are stored
-----------------------------
A record needs a strain. The strain of a combination is read off its round-1 barcode:
barcode to primer plate position (Supporting Information Table 2, sheet ``Round 1 RT
Barcodes``), primer to reverse-transcription well (the same sheet's note), well to
sample (the OSF analysis script). Only Experiment 3's growth curve loads ONE described
strain per well: diploid S288C or haploid BY4741 in SCD, sampled 17, 19, 21 and 23 h
after inoculation, two samples per strain and time (samples ``s1`` to ``s16``, wells A1
to C8). Those combinations are stored. Everything else the release carries is counted
in the ledger and held out, each for a stated reason (``HOLD_OUT_RULES``):

* Experiments 1 and 2, wells of diploid *S. cerevisiae* mixed with *C. albicans*: the
  species of a combination is a computed call (``assign_cell_species``, undefined) that
  the release does not carry;
* Experiment 2, wells of two haploid reporter strains mixed: the strain of a
  combination is not released;
* Experiment 3, samples ``s17`` to ``s22`` (``wtYFP``, ``m3YFP``, ``m4YFP``): the
  paper describes no such strains;
* Experiment 3, wells D9 to D12: the script assigns them no sample.

A column with no count is a possible combination that was never observed; it is
counted and is not a record.

Reference records
-----------------
Two, one per strain: the strain's 17 h combinations pooled (samples ``s1`` + ``s2``
for S288C, ``s3`` + ``s4`` for BY4741), in the 17 h culture.

Raw files
---------
Four files of the raw mirror, each pinned by sha256: the GEO tar, the OSF analysis
script, the OSF round-1 whitelist STARsolo was run with, and Supporting Information
Table 2. Table 2 arrived by hand (Wiley serves no file to a script; owner deposit of
2026-12-08 in the library mirror) and ``deposit_table_2`` copies it into the raw
mirror with its own ``manual_browser`` record.
"""

from __future__ import annotations

import gzip
import hashlib
import io
import logging
import math
import os
import os.path as osp
import re
import tarfile
from collections import Counter
from pathlib import Path
from typing import Any, Literal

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
from torchcell.datamodels.media import SC
from torchcell.datamodels.schema import (
    CultureEnvironment,
    CultureFormat,
    EndpointRule,
    EukaryoticStrainBackground,
    Experiment,
    ExperimentReference,
    Genotype,
    Media,
    PreCulture,
    PreCultureSource,
    Publication,
    SplitSeqExpressionExperiment,
    SplitSeqExpressionExperimentReference,
    SplitSeqExpressionPhenotype,
    StrainReferenceGenome,
    Temperature,
)
from torchcell.datamodels.strain_background import (
    BRACHMANN_1998,
    pending_source_review,
    standard_background,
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

# --------------------------------------------------------------------------- #
# Provenance anchors
# --------------------------------------------------------------------------- #
CITATION_KEY = "brettnerUltraHighthroughputMassively2024"
PAPER_DOI = "10.1002/yea.3927"
PAPER_TITLE = (
    "An ultra high-throughput, massively multiplexable, single-cell RNA-seq platform "
    "in yeasts"
)
GEO_ACCESSION = "GSE251966"
RAW_DIR_REL = f"torchcell-raw/{CITATION_KEY}"
LIBRARY_DIR_REL = f"torchcell-library/{CITATION_KEY}"
DATASET_ROOT_REL = "data/torchcell/growth_curve_split_seq_brettner2024"

#: MinerU OCR of the article in the library mirror; every paper quote is read there.
PAPER_MD = "paper.md"
PAPER_MD_SHA256 = "396ea6844ed3ca708c8b00a3d921f0c2cbbf357450ccaa54c7e6e1116931eb86"

TAR_NAME = "GSE251966_RAW.tar"
TAR_REL = f"data/{TAR_NAME}"
TAR_SHA256 = "8ea6341dc74833fc6b122eb4eda7ecf96f2b602b289176757a0baa35649c336e"
SCRIPT_NAME = "Brettner.et.al.2023.Analysis.txt"
SCRIPT_REL = f"data/osf_xh8s3/{SCRIPT_NAME}"
SCRIPT_SHA256 = "5064b3f3f19a141960eec5aff59de9b7f7ea9e48909368efb32f2235447b2d84"
WHITELIST_NAME = "Round1_barcodes_new5.txt"
WHITELIST_REL = f"data/osf_xh8s3/{WHITELIST_NAME}"
WHITELIST_SHA256 = "7d1dc18d64e02dd1d598e4afabd947d2fd2a2f66ee9a11d3b49909282c2f8755"
#: Supporting Information Table 2 under the name Wiley serves it by.
TABLE_2_NAME = "yea3927-sup-0002-supplementary_table_2.xlsx"
TABLE_2_REL = f"data/{TABLE_2_NAME}"
TABLE_2_SHA256 = "ac7e2ddb712974a648e5028d2f836565b2e6277e9d9b57fc3c0e3656cbc578ff"
#: Where the owner's deposit of Table 2 sits in the library mirror.
TABLE_2_LIBRARY_REL = "si/si2.xlsx"
TABLE_2_URL = "https://onlinelibrary.wiley.com/doi/10.1002/yea.3927"

RAW_FILES: dict[str, str] = {
    TAR_NAME: TAR_SHA256,
    SCRIPT_NAME: SCRIPT_SHA256,
    WHITELIST_NAME: WHITELIST_SHA256,
    TABLE_2_NAME: TABLE_2_SHA256,
}
RAW_RELPATHS: dict[str, str] = {
    TAR_NAME: TAR_REL,
    SCRIPT_NAME: SCRIPT_REL,
    WHITELIST_NAME: WHITELIST_REL,
    TABLE_2_NAME: TABLE_2_REL,
}

#: The seven sublibraries, as the GEO member names give them (``<GSM>_<sublibrary>``).
LIBRARY_STEMS: dict[str, str] = {
    "exp1s1": "GSM7990653_exp1s1",
    "exp1s2": "GSM7990654_exp1s2",
    "exp1s3": "GSM7990655_exp1s3",
    "exp2s1": "GSM7990656_exp2s1",
    "exp2s2": "GSM7990657_exp2s2",
    "exp3s1": "GSM7990658_exp3s1",
    "exp3s2": "GSM7990659_exp3s2",
}
#: The sublibraries of Experiment 3, the growth curve the records come from.
STORED_LIBRARIES: tuple[str, ...] = ("exp3s1", "exp3s2")
MATRIX_SUFFIX = "_UniqueAndMult-Uniform.mtx.gz"
FEATURES_SUFFIX = "_features.tsv.gz"
BARCODES_SUFFIX = "_barcodes.tsv.gz"
#: The MatrixMarket banners the release carries. Experiments 1 and 2 say ``integer``
#: over fractional values (measured: every one of the seven matrices holds
#: non-integers), so the banner's field word is not read as the value type.
MATRIX_HEADERS: tuple[str, ...] = (
    "%%MatrixMarket matrix coordinate real general",
    "%%MatrixMarket matrix coordinate integer general",
)

ROUND1_SHEET = "Round 1 RT Barcodes"
ROUND1_HEADER = ("WellPosition", "PrimerType", "Name", "Sequence")
PRIMER_DT = "dt(15)VN"
PRIMER_HEXAMER = "random hexamer"
#: A round-1 primer: 5' phosphate, a constant 7-mer, the 8-nt well barcode, the primer.
ROUND1_SEQUENCE = re.compile(
    r"\\5Phos\\ACTGTGG(?P<barcode>[ACGT]{8})(?P<tail>T{15}VN|TN{6})"
)
PLATE_ROWS = "ABCDEFGH"
PLATE_COLUMNS = 12
N_ROUND1_PRIMERS = 96
#: Plate rows between a random-hexamer primer and the oligo-dT primer it is mixed with.
HEXAMER_ROW_OFFSET = 4

#: What the paper reports after the authors' own filter; the release is unfiltered and
#: the filter is not reproducible, so this is context and is never a record count.
PAPER_FILTERED_CELLS = 43388

MEASUREMENT_TYPE = "splitseq_umi_count"


def _sv(
    value: object,
    quote: str,
    *,
    uri: str = PAPER_MD,
    sha: str = PAPER_MD_SHA256,
    page: str | None = None,
    note: str | None = None,
) -> SourcedValue:
    """A SourcedValue pinned to a mirrored Brettner 2024 artifact (quote + sha256)."""
    return SourcedValue(
        value=value,
        provenance=Provenance(
            source_uri=uri, citation_key=CITATION_KEY, sha256=sha, page=page
        ),
        quote=quote,
        note=note,
    )


# --------------------------------------------------------------------------- #
# Verbatim quotes (paper.md is MinerU OCR, so LaTeX markup is kept as written)
# --------------------------------------------------------------------------- #
STRAINS_QUOTE = "Diploid s288c, genetically naive haploid BY4741,"
PLATE_QUOTE = (
    "Cells were streaked on YP plus $2 \\%$ dextrose agar plates from frozen -80C "
    "glycerol stocks and grown at 30 C for $4 8 \\mathrm { h }$ ."
)
MEDIUM_QUOTE = (
    "In Experiment 3, diploid ${ \\tt S 2 8 8 c }$ cells and haploid BY4741 cells were "
    "picked into Synthetic Complete (Sunrise) plus $2 \\%$ glucose media (SCD)."
)
PRE_CULTURE_QUOTE = (
    "All cultures were grown with shaking at 30 C for $^ { 2 4 \\mathrm { h } }$"
)
GROWTH_CURVE_QUOTE = (
    "For Experiment 3, approximately 15,000 total cells were transferred into "
    "$5 0 \\mathrm { m l }$ of fresh SCD and sampled at 17, 19, 21, and "
    "$^ { 2 3 \\mathfrak { h } }$ after inoculation"
)
RT_WELLS_QUOTE = (
    "Reverse transcription (in situ) was performed in $2 5 \\mu \\mathrm { L }$ "
    "reactions in 48 wells of a $1 0 0 \\mu \\mathrm { L }$ 96-well plate with each well "
    "containing wellspecific, barcoded primers."
)
ALIGNMENT_QUOTE = (
    "Sequencing reads were processed by barcode and aligned to the R64 "
    "${ \\tt S 2 8 8 c }$ genome or a combined R64 s288c and sc5314 V4 genome from "
    "NCBI using STARsolo (Kaminow et al., 2021)."
)
MULTIMAP_QUOTE = "We used the most basic uniform multi-mapping algorithm."
ALL_COMBINATIONS_QUOTE = (
    "This produced a highly sparse gene-by-cell matrix with cell columns for every "
    "possible barcode combination, regardless of gene detection."
)
UNFILTERED_QUOTE = "These matrices are in their raw form without any filtering."
GEO_QUOTE = (
    "Both raw fastq files and alignment data can also be accessed through NCBI Geo "
    "GSE251966."
)
SPECIES_MIX_QUOTE = (
    "We first processed two disparate species, diploid S. cerevisiae and C. albicans, "
    "mixed together in the same SPLiT-seq run."
)
REPORTER_MIX_QUOTE = (
    "We looked at stickiness between haploid S. cerevisiae by using two haploid "
    "strains each expressing a different fluorescent protein."
)

#: Every paper quote the loader relies on; the tests re-read each in the pinned OCR.
PAPER_QUOTES: tuple[str, ...] = (
    STRAINS_QUOTE,
    PLATE_QUOTE,
    MEDIUM_QUOTE,
    PRE_CULTURE_QUOTE,
    GROWTH_CURVE_QUOTE,
    RT_WELLS_QUOTE,
    ALIGNMENT_QUOTE,
    MULTIMAP_QUOTE,
    ALL_COMBINATIONS_QUOTE,
    UNFILTERED_QUOTE,
    GEO_QUOTE,
    SPECIES_MIX_QUOTE,
    REPORTER_MIX_QUOTE,
)

#: The note under Table 2's round-1 sheet: which two primers share a well.
PRIMER_MIX_QUOTE = (
    "Random hexamer and dt(15)VN primers are combined for reverse transcription "
    "reactions (eg, well E1 mixed with A1, etc.)"
)

#: Lines of the OSF analysis script, verbatim (leading spaces dropped).
SCRIPT_EXP1_QUOTE = "exp1_s288c_wr <- subset(exp1_wr, subset = species == 's288c')"
SCRIPT_SPECIES_CALL_QUOTE = (
    'species <- assign_cell_species(SO@assays$RNA,doublet_percentage,"rRNA")'
)
SCRIPT_EXP2_SPECIES_QUOTE = "#Diploid S. cerevisiae and C. albicans"
SCRIPT_EXP2_WT_YFP_QUOTE = "#Haploid wtYFP and mCherry"
SCRIPT_EXP2_M3_YFP_QUOTE = "#Haploid m3YFP and mCherry"
SCRIPT_MUTANT_QUOTE = "#s18 m3YFP, 1PM"
SCRIPT_FILTER_QUOTE = "filteredData <- round_one_bc_collapse(data, elbowcutoff)"
SCRIPT_S1_QUOTE = (
    "s1 <- merge(subset(raw.genefull, subset = well == 'A1'), "
    "y = c(subset(raw.genefull, subset = well == 'A2')))"
)
SCRIPT_QUOTES: tuple[str, ...] = (
    SCRIPT_EXP1_QUOTE,
    SCRIPT_SPECIES_CALL_QUOTE,
    SCRIPT_EXP2_SPECIES_QUOTE,
    SCRIPT_EXP2_WT_YFP_QUOTE,
    SCRIPT_EXP2_M3_YFP_QUOTE,
    SCRIPT_MUTANT_QUOTE,
    SCRIPT_FILTER_QUOTE,
    SCRIPT_S1_QUOTE,
)

_CULTURE = "5.1.1 Yeast cell culture"
_ALIGNMENT = "5.2.1 Transcriptome alignment"
_AVAILABILITY = "Data availability statement"


def _script_sv(value: object, quote: str, note: str | None = None) -> SourcedValue:
    return _sv(value, quote, uri=SCRIPT_REL, sha=SCRIPT_SHA256, note=note)


#: Every value of the records that is not a released column, with its quote.
SOURCED: dict[str, SourcedValue] = {
    "strains": _sv("diploid S288C and haploid BY4741", STRAINS_QUOTE, page=_CULTURE),
    "medium": _sv(
        "Synthetic Complete (Sunrise) plus 2% glucose (SCD)",
        MEDIUM_QUOTE,
        page=_CULTURE,
        note="the paper names the Sunrise synthetic complete powder with 2% glucose "
        "and prints no recipe; the composition on the record is the library SC "
        "object's, whose own source states it",
    ),
    "streak_plate": _sv(
        "YP plus 2% dextrose agar, 30 C, 48 h", PLATE_QUOTE, page=_CULTURE
    ),
    "pre_culture": _sv("SCD, shaking, 30 C, 24 h", PRE_CULTURE_QUOTE, page=_CULTURE),
    "growth_curve": _sv(
        "about 15,000 cells into 50 ml fresh SCD; sampled 17, 19, 21 and 23 h after "
        "inoculation",
        GROWTH_CURVE_QUOTE,
        page=_CULTURE,
    ),
    "rt_wells": _sv(48, RT_WELLS_QUOTE, page="5.1.3 Reverse transcription"),
    "primer_mix": _sv(
        "a random-hexamer primer of rows E to H is mixed with the oligo-dT primer "
        "four rows above it",
        PRIMER_MIX_QUOTE,
        uri=TABLE_2_REL,
        sha=TABLE_2_SHA256,
        page=f"sheet '{ROUND1_SHEET}', note under the table",
    ),
    "alignment": _sv("STARsolo, S288C R64", ALIGNMENT_QUOTE, page=_ALIGNMENT),
    "multimapping": _sv(
        "uniform", MULTIMAP_QUOTE, page=_ALIGNMENT, note="why a count is a fraction"
    ),
    "all_combinations": _sv(
        "a column per possible barcode combination",
        ALL_COMBINATIONS_QUOTE,
        page=_ALIGNMENT,
    ),
    "unfiltered": _sv("no filtering", UNFILTERED_QUOTE, page=_AVAILABILITY),
    "release": _sv(GEO_ACCESSION, GEO_QUOTE, page=_AVAILABILITY),
    "sample_wells": _script_sv(
        "sample s1 is wells A1 and A2",
        SCRIPT_S1_QUOTE,
        note="one such line per sample; read_samples parses all of them",
    ),
    "filter_not_defined": _script_sv(
        "round_one_bc_collapse",
        SCRIPT_FILTER_QUOTE,
        note="the cell filter and the merge of a cell's two round-1 barcodes; the "
        "script calls the function and never defines it, so neither is applied",
    ),
}


# --------------------------------------------------------------------------- #
# Strain backgrounds
# --------------------------------------------------------------------------- #
S288C = "S288C"
BY4741 = "BY4741"
#: The analysis script's ``celltype`` label of each stored strain.
STRAIN_OF_CELLTYPE: dict[str, str] = {"s288c": S288C, "by4741": BY4741}
PLOIDY: dict[str, Literal["haploid", "diploid"]] = {S288C: "diploid", BY4741: "haploid"}

_BY4741_NOTE = (
    "the paper names 'genetically naive haploid BY4741' and states no genotype; the "
    "standard BY4741 genotype (MATa his3Δ1 leu2Δ0 met15Δ0 ura3Δ0) is Brachmann 1998, "
    "which is not mirrored"
)


def _looked_in_paper(page: str | None = None) -> Provenance:
    return Provenance(
        source_uri=PAPER_MD,
        citation_key=CITATION_KEY,
        sha256=PAPER_MD_SHA256,
        page=page,
    )


def strain_background(strain: str) -> EukaryoticStrainBackground:
    """Diploid S288C or haploid BY4741, as the Methods name them.

    The paper states a ploidy for each and no genotype. S288C is the reference strain,
    so it carries no allele; its mating-type state is a gap. BY4741's alleles are the
    standard table, each pending Brachmann 1998.
    """
    if strain == S288C:
        return EukaryoticStrainBackground(
            reference_strain="S288C",
            assembly_set=SGD_S288C_R64,
            name=S288C,
            parents=None,
            construction=None,
            mating_type=None,
            ploidy="diploid",
            alleles=[],
            provenance=[SOURCED["strains"]],
            provenance_gaps=[
                ProvenanceGap(
                    field="mating_type",
                    reason=ProvenanceGapReason.not_reported_by_primary,
                    looked_in=_looked_in_paper(_CULTURE),
                    note="the Methods say 'Diploid s288c' and state neither the "
                    "mating-type locus nor how the diploid was made",
                )
            ],
        )
    if strain == BY4741:
        alleles = standard_background(
            BY4741, resolve_with=BRACHMANN_1998, note=_BY4741_NOTE
        ).alleles
        return EukaryoticStrainBackground(
            reference_strain="S288C",
            assembly_set=SGD_S288C_R64,
            name=BY4741,
            parents=None,
            construction=None,
            mating_type=None,
            ploidy="haploid",
            alleles=alleles,
            provenance=[SOURCED["strains"]],
            provenance_gaps=[
                pending_source_review("mating_type", BRACHMANN_1998, _BY4741_NOTE),
                pending_source_review("parents", BRACHMANN_1998, _BY4741_NOTE),
                pending_source_review("construction", BRACHMANN_1998, _BY4741_NOTE),
            ],
        )
    raise KeyError(f"{strain!r} is not a stored strain ({sorted(PLOIDY)})")


def reference_genome(strain: str) -> StrainReferenceGenome:
    """The strain on the S288C R64 coordinate system the reads were aligned to."""
    return StrainReferenceGenome(
        species="Saccharomyces cerevisiae",
        strain=strain,
        ploidy=PLOIDY[strain],
        background=strain_background(strain),
        assembly_set=SGD_S288C_R64,
        assembly_accession=SGD_S288C_R64_GENBANK_ACCESSION,
    )


# --------------------------------------------------------------------------- #
# Culture
# --------------------------------------------------------------------------- #
#: The paper's medium token, LaTeX markup read out.
MEDIUM_NAME = "Synthetic Complete (Sunrise) plus 2% glucose media (SCD)"
PRE_CULTURE_HOURS = 24.0
PRE_CULTURE_TEMP_C = 30.0
CULTURE_VOLUME_UL = 50_000.0
INOCULUM_CELLS = 15_000.0
#: Hours after inoculation the growth curve was sampled at.
SAMPLING_HOURS: tuple[float, ...] = (17.0, 19.0, 21.0, 23.0)
REFERENCE_HOURS = 17.0


def culture_medium() -> Media:
    """The paper's SCD, joined to the library SC (same composition)."""
    return SC.model_copy(
        update={"name": MEDIUM_NAME, "provenance": [*SC.provenance, SOURCED["medium"]]}
    )


def pre_culture() -> PreCulture:
    """The 24 h shaken SCD culture a colony was picked into, at 30 C."""
    return PreCulture(
        source=PreCultureSource.overnight_culture,
        medium=culture_medium(),
        duration_hours=PRE_CULTURE_HOURS,
        temperature=Temperature(value=PRE_CULTURE_TEMP_C),
        provenance=[SOURCED["streak_plate"], SOURCED["pre_culture"]],
    )


def culture_format() -> CultureFormat:
    """The 50 ml culture started from about 15,000 cells, read at a fixed time."""
    return CultureFormat(
        working_volume_ul=CULTURE_VOLUME_UL,
        inoculum_cells=INOCULUM_CELLS,
        endpoint=EndpointRule.fixed_duration,
        provenance=[SOURCED["growth_curve"]],
    )


def environment_gaps() -> list[ProvenanceGap]:
    """What the Methods do not state about the 50 ml growth-curve culture."""
    return [
        ProvenanceGap(
            field="temperature",
            reason=ProvenanceGapReason.not_reported_by_primary,
            looked_in=_looked_in_paper(_CULTURE),
            note="30 C is stated for the agar plates and for the 24 h culture the "
            "colonies were picked into; no temperature is stated for the 50 ml SCD "
            "culture that was sampled",
        ),
        ProvenanceGap(
            field="aerobicity",
            reason=ProvenanceGapReason.not_reported_by_primary,
            looked_in=_looked_in_paper(_CULTURE),
            note="'with shaking' is stated for the 24 h culture; no vessel, shaking or "
            "oxygen regime is stated for the 50 ml SCD culture that was sampled",
        ),
    ]


def sample_environment(hours: float) -> CultureEnvironment:
    """The SCD growth-curve culture, ``hours`` after inoculation."""
    if hours not in SAMPLING_HOURS:
        raise ValueError(
            f"{hours} h is not a growth-curve sampling time {SAMPLING_HOURS}"
        )
    return CultureEnvironment(
        media=culture_medium(),
        temperature=None,
        aerobicity=None,
        duration_hours=hours,
        culture_format=culture_format(),
        pre_culture=pre_culture(),
        auxotroph_supplements=[],
        provenance_gaps=environment_gaps(),
    )


def wild_type_genotype() -> Genotype:
    """Unperturbed strain: no gene-keyed edit; the background is on the reference."""
    return Genotype(perturbations=[])


def publication() -> Publication:
    """The Yeast paper."""
    return Publication(doi=PAPER_DOI, doi_url=f"https://doi.org/{PAPER_DOI}")


# --------------------------------------------------------------------------- #
# Round-1 barcodes: Supporting Information Table 2 and the STARsolo whitelist
# --------------------------------------------------------------------------- #
class ReleaseShapeError(ValueError):
    """A released file does not have the shape the loader reads."""


class Round1Primer(BaseModel):
    """One row of Table 2's round-1 sheet."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    well: str
    primer_type: str
    name: str
    barcode: str

    @property
    def rt_well(self) -> str:
        """The reverse-transcription well the primer goes into.

        An oligo-dT primer names the well by its own position; a random-hexamer primer
        is mixed with the oligo-dT primer four rows above it (E1 with A1).
        """
        if self.primer_type == PRIMER_DT:
            return self.well
        row = PLATE_ROWS[PLATE_ROWS.index(self.well[0]) - HEXAMER_ROW_OFFSET]
        return f"{row}{self.well[1:]}"


def plate_wells() -> list[str]:
    """A1, A2, ..., H12: the 96 positions in row order."""
    return [f"{row}{c}" for row in PLATE_ROWS for c in range(1, PLATE_COLUMNS + 1)]


def read_round1_primers(path: str | Path) -> list[Round1Primer]:
    """The 96 round-1 primers of Table 2, in sheet order, each with its barcode.

    Refuses a sheet whose header, positions, primer kinds, sequences or closing note
    are not the ones this loader was written against.
    """
    workbook = load_workbook(path, read_only=True, data_only=True)
    if ROUND1_SHEET not in workbook.sheetnames:
        raise ReleaseShapeError(f"Table 2 has no sheet {ROUND1_SHEET!r}")
    rows = [
        tuple(row[: len(ROUND1_HEADER)])
        for row in workbook[ROUND1_SHEET].iter_rows(values_only=True)
    ]
    workbook.close()
    if rows[0] != ROUND1_HEADER:
        raise ReleaseShapeError(f"round-1 sheet header is {rows[0]}")
    body = rows[1 : 1 + N_ROUND1_PRIMERS]
    notes = [row[0] for row in rows[1 + N_ROUND1_PRIMERS :] if row[0] is not None]
    if notes != [PRIMER_MIX_QUOTE]:
        raise ReleaseShapeError(f"round-1 sheet ends with {notes}, not the mix note")
    primers: list[Round1Primer] = []
    for position, row in zip(plate_wells(), body, strict=True):
        well, primer_type, name, sequence = (str(cell) for cell in row)
        match = ROUND1_SEQUENCE.fullmatch(sequence)
        if match is None:
            raise ReleaseShapeError(f"{name}: unreadable primer sequence {sequence!r}")
        dispensed_dt = PLATE_ROWS.index(position[0]) < HEXAMER_ROW_OFFSET
        expected_type = PRIMER_DT if dispensed_dt else PRIMER_HEXAMER
        tail_is_dt = match["tail"].startswith("TT")
        if (
            well != position
            or primer_type != expected_type
            or tail_is_dt != dispensed_dt
        ):
            raise ReleaseShapeError(
                f"{name}: {well} {primer_type} is not the {expected_type} primer of "
                f"position {position}"
            )
        primers.append(
            Round1Primer(
                well=well, primer_type=primer_type, name=name, barcode=match["barcode"]
            )
        )
    if len({p.barcode for p in primers}) != N_ROUND1_PRIMERS:
        raise ReleaseShapeError("two round-1 primers carry the same barcode")
    return primers


def read_whitelist(path: str | Path) -> list[str]:
    """The round-1 barcode whitelist STARsolo was run with, in file order."""
    return Path(path).read_text().split()


def round1_by_barcode(
    primers: list[Round1Primer], whitelist: list[str]
) -> dict[str, Round1Primer]:
    """Barcode to primer, after checking Table 2 against the aligner's whitelist.

    The two files come from different deposits (the journal and OSF). They must list
    the same 96 barcodes in the same order, or the well of a count is not known.
    """
    if [p.barcode for p in primers] != whitelist:
        raise ReleaseShapeError(
            "Table 2's round-1 barcodes are not the STARsolo round-1 whitelist"
        )
    return {p.barcode: p for p in primers}


# --------------------------------------------------------------------------- #
# Samples: the OSF analysis script
# --------------------------------------------------------------------------- #
SCRIPT_EXP3_START = "#exp3"
#: The line that merges a block's samples ends the block.
_BLOCK_END = re.compile(r"<- merge\(s1,\s*y")
_WELL = re.compile(r"well == '([A-H]\d{1,2})'")
_MERGE = re.compile(r"(s\d+) <- merge\(")
_HOUR = re.compile(r"(s\d+)\$hour <- '(\d+) hours'")
_CELLTYPE = re.compile(r"(s\d+)\$celltype <- '([^']+)'")


class Sample(BaseModel):
    """One sample of Experiment 3: its reverse-transcription wells, time and strain."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str
    wells: tuple[str, ...]
    hours: float
    celltype: str

    @property
    def strain(self) -> str | None:
        """The stored strain, or None for a strain the paper does not describe."""
        return STRAIN_OF_CELLTYPE.get(self.celltype)


def _parse_sample_block(block: list[str]) -> dict[str, Sample]:
    wells: dict[str, tuple[str, ...]] = {}
    hours: dict[str, float] = {}
    celltypes: dict[str, str] = {}
    for line in block:
        if merge := _MERGE.match(line):
            wells[merge[1]] = tuple(_WELL.findall(line))
        elif hour := _HOUR.match(line):
            hours[hour[1]] = float(hour[2])
        elif celltype := _CELLTYPE.match(line):
            celltypes[celltype[1]] = celltype[2]
    if not wells or not (set(wells) == set(hours) == set(celltypes)):
        raise ReleaseShapeError(
            "a sample of the #exp3 block lacks its wells, hour or celltype"
        )
    assigned = [well for sample in wells.values() for well in sample]
    if len(set(assigned)) != len(assigned) or any(not w for w in wells.values()):
        raise ReleaseShapeError(
            "a well of the #exp3 block is given to two samples, or a sample has none"
        )
    return {
        name: Sample(
            name=name, wells=wells[name], hours=hours[name], celltype=celltypes[name]
        )
        for name in wells
    }


def read_samples(path: str | Path) -> dict[str, Sample]:
    """Experiment 3's samples, parsed from the analysis script's ``#exp3`` blocks.

    Each sample is three assignments: a ``merge`` of ``well == '..'`` subsets, an
    ``$hour`` and a ``$celltype``. A block runs from its ``#exp3`` line to the line
    that merges the samples. The script states the samples once per analysis (with
    and without rRNA); the blocks must agree. A sample missing an assignment, or a
    well given to two samples, is refused.
    """
    lines = [line.strip() for line in Path(path).read_text().splitlines()]
    starts = [i for i, line in enumerate(lines) if line == SCRIPT_EXP3_START]
    if not starts:
        raise ReleaseShapeError("the analysis script has no #exp3 block")
    parsed: list[dict[str, Sample]] = []
    for start in starts:
        end = next(
            (i for i in range(start, len(lines)) if _BLOCK_END.search(lines[i])),
            len(lines),
        )
        parsed.append(_parse_sample_block(lines[start:end]))
    if any(block != parsed[0] for block in parsed[1:]):
        raise ReleaseShapeError("the script's #exp3 blocks state different samples")
    return parsed[0]


# --------------------------------------------------------------------------- #
# What is held out, and why
# --------------------------------------------------------------------------- #
class HoldOutRule(BaseModel):
    """A set of barcode combinations the release carries and the store does not."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    code: str
    experiment: str
    reason: str
    evidence: tuple[SourcedValue, ...]


_IDENTITY = (
    "an identity the release does not state (constitution principle 2): no record "
    "can be given a sourced strain"
)
HOLD_OUT_RULES: dict[str, HoldOutRule] = {
    rule.code: rule
    for rule in (
        HoldOutRule(
            code="exp1_two_species_per_well",
            experiment="exp1",
            reason="every well of Experiment 1 holds diploid S. cerevisiae mixed with "
            "C. albicans; the species of a barcode combination is a computed call "
            f"the release does not carry: {_IDENTITY}",
            evidence=(
                _sv("two species in one run", SPECIES_MIX_QUOTE, page="3.3"),
                _script_sv("species is a per-barcode call", SCRIPT_EXP1_QUOTE),
                _script_sv(
                    "assign_cell_species",
                    SCRIPT_SPECIES_CALL_QUOTE,
                    note="called and never defined in the script",
                ),
            ),
        ),
        HoldOutRule(
            code="exp2_two_species_per_well",
            experiment="exp2",
            reason="wells A1 to B12 of Experiment 2 hold diploid S. cerevisiae mixed "
            f"with C. albicans, as in Experiment 1: {_IDENTITY}",
            evidence=(
                _script_sv("samples s1 to s6", SCRIPT_EXP2_SPECIES_QUOTE),
                _script_sv("assign_cell_species", SCRIPT_SPECIES_CALL_QUOTE),
            ),
        ),
        HoldOutRule(
            code="exp2_two_strains_per_well",
            experiment="exp2",
            reason="wells C1 to D12 of Experiment 2 hold two haploid reporter strains "
            "mixed (a YFP strain and the mCherry strain); which of the two a barcode "
            f"combination comes from is not released: {_IDENTITY}",
            evidence=(
                _sv("two haploid strains mixed", REPORTER_MIX_QUOTE, page="3.3"),
                _script_sv("samples s7 to s12", SCRIPT_EXP2_WT_YFP_QUOTE),
                _script_sv("samples s13 to s18", SCRIPT_EXP2_M3_YFP_QUOTE),
            ),
        ),
        HoldOutRule(
            code="exp3_strain_not_described",
            experiment="exp3",
            reason="samples s17 to s22 of Experiment 3 are labeled wtYFP, m3YFP and "
            "m4YFP (celltype WT, M3, M4); the paper describes no m3 or m4 strain and "
            f"does not say which strain wtYFP is: {_IDENTITY}",
            evidence=(_script_sv("m3YFP", SCRIPT_MUTANT_QUOTE),),
        ),
        HoldOutRule(
            code="exp3_well_without_sample",
            experiment="exp3",
            reason="the analysis script assigns no sample to these "
            f"reverse-transcription wells of Experiment 3: {_IDENTITY}",
            evidence=(SOURCED["sample_wells"],),
        ),
    )
}
#: Rows of the reverse-transcription plate that hold the two-species samples of exp2.
EXP2_SPECIES_ROWS = "AB"


def experiment_of(library: str) -> str:
    """``exp3`` for sublibrary ``exp3s1``."""
    return library[:4]


def classify(
    library: str, rt_well: str, sample_of_well: dict[str, Sample]
) -> tuple[str | None, Sample | None]:
    """The hold-out code of a barcode combination, or its sample when it is stored."""
    experiment = experiment_of(library)
    if experiment == "exp1":
        return "exp1_two_species_per_well", None
    if experiment == "exp2":
        if rt_well[0] in EXP2_SPECIES_ROWS:
            return "exp2_two_species_per_well", None
        return "exp2_two_strains_per_well", None
    sample = sample_of_well.get(rt_well)
    if sample is None:
        return "exp3_well_without_sample", None
    if sample.strain is None:
        return "exp3_strain_not_described", None
    return None, sample


# --------------------------------------------------------------------------- #
# Release reading
# --------------------------------------------------------------------------- #
class Library(BaseModel):
    """One sublibrary's matrix: entries sorted by barcode column, zeros absent.

    ``starts`` indexes the entry arrays: column ``columns[i]`` (0-based, into
    ``barcodes``) owns entries ``starts[i]:starts[i + 1]``. Only a column with at
    least one entry is listed.
    """

    model_config = ConfigDict(extra="forbid", arbitrary_types_allowed=True)

    name: str
    features: list[str]
    barcodes: list[str]
    columns: npt.NDArray[np.int64]
    starts: npt.NDArray[np.int64]
    rows: npt.NDArray[np.int64]
    values: npt.NDArray[np.float64]

    @property
    def universe_sha256(self) -> str:
        """sha256 of the sorted feature names joined by newlines."""
        return hashlib.sha256("\n".join(sorted(self.features)).encode()).hexdigest()


def _member_lines(tar: tarfile.TarFile, name: str) -> list[str]:
    handle = tar.extractfile(name)
    if handle is None:
        raise ReleaseShapeError(f"{name} is not a file of the GEO tar")
    return gzip.decompress(handle.read()).decode().splitlines()


def read_library(tar_path: str | Path, library: str) -> Library:
    """Read one sublibrary's three GEO members out of the tar.

    Refuses a matrix whose banner is not a MatrixMarket coordinate one,
    whose dimensions disagree with the feature and barcode lists, that repeats a
    (feature, barcode) entry, or that holds a non-positive value.
    """
    stem = LIBRARY_STEMS[library]
    with tarfile.open(tar_path) as tar:
        features = [
            line.split("\t")[0] for line in _member_lines(tar, stem + FEATURES_SUFFIX)
        ]
        barcodes = _member_lines(tar, stem + BARCODES_SUFFIX)
        handle = tar.extractfile(stem + MATRIX_SUFFIX)
        if handle is None:
            raise ReleaseShapeError(f"{stem}{MATRIX_SUFFIX} is not a file of the tar")
        text = gzip.decompress(handle.read())
    head, _, body = text.partition(b"\n")
    if head.decode() not in MATRIX_HEADERS:
        raise ReleaseShapeError(f"{library}: matrix header is {head.decode()!r}")
    while body.startswith(b"%"):
        body = body.partition(b"\n")[2]
    dims, _, body = body.partition(b"\n")
    n_features, n_barcodes, n_entries = (int(x) for x in dims.split())
    if n_features != len(features) or n_barcodes != len(barcodes):
        raise ReleaseShapeError(
            f"{library}: matrix is {n_features} x {n_barcodes}, the lists hold "
            f"{len(features)} features and {len(barcodes)} barcodes"
        )
    if len(set(features)) != len(features) or len(set(barcodes)) != len(barcodes):
        raise ReleaseShapeError(f"{library}: a feature or a barcode repeats")
    frame = pd.read_csv(
        io.BytesIO(body),
        sep=" ",
        header=None,
        names=["row", "column", "value"],
        dtype={"row": np.int64, "column": np.int64, "value": np.float64},
    )
    if len(frame) != n_entries:
        raise ReleaseShapeError(
            f"{library}: {len(frame)} entries, the header states {n_entries}"
        )
    frame = frame.sort_values(["column", "row"], kind="stable", ignore_index=True)
    if frame.duplicated(["column", "row"]).any():
        raise ReleaseShapeError(f"{library}: a (feature, barcode) entry repeats")
    rows: npt.NDArray[np.int64] = frame["row"].to_numpy(dtype=np.int64) - 1
    column_of_entry: npt.NDArray[np.int64] = (
        frame["column"].to_numpy(dtype=np.int64) - 1
    )
    values: npt.NDArray[np.float64] = frame["value"].to_numpy(dtype=np.float64)
    if not (
        np.isfinite(values).all()
        and (values > 0).all()
        and rows.min(initial=0) >= 0
        and rows.max(initial=0) < n_features
        and column_of_entry.min(initial=0) >= 0
        and column_of_entry.max(initial=0) < n_barcodes
    ):
        raise ReleaseShapeError(f"{library}: an entry is out of range or not positive")
    columns, first = np.unique(column_of_entry, return_index=True)
    return Library(
        name=library,
        features=features,
        barcodes=barcodes,
        columns=columns,
        starts=np.append(first, len(frame)),
        rows=rows,
        values=values,
    )


def round1_barcode(barcode: str) -> str:
    """The round-1 part of a released ``round3_round2_round1`` barcode string."""
    parts = barcode.split("_")
    if len(parts) != 3:
        raise ReleaseShapeError(f"barcode {barcode!r} is not three joined barcodes")
    return parts[2]


# --------------------------------------------------------------------------- #
# Phenotypes
# --------------------------------------------------------------------------- #
def column_total(library: Library, position: int) -> float:
    """UMI total of ``library.columns[position]`` over every feature."""
    lo, hi = int(library.starts[position]), int(library.starts[position + 1])
    return math.fsum(library.values[lo:hi].tolist())


def combination_phenotype(
    library: Library, position: int, primer: Round1Primer
) -> SplitSeqExpressionPhenotype:
    """One barcode combination: ``library.columns[position]`` and its counts."""
    lo, hi = int(library.starts[position]), int(library.starts[position + 1])
    total = column_total(library, position)
    return SplitSeqExpressionPhenotype(
        splitseq_umi_count={
            library.features[row]: value
            for row, value in zip(
                library.rows[lo:hi].tolist(),
                library.values[lo:hi].tolist(),
                strict=True,
            )
        },
        total_umis=total,
        n_features=len(library.features),
        feature_universe_sha256=library.universe_sha256,
        n_barcodes=1,
        library_barcode_counts={library.name: 1},
        barcodes=[library.barcodes[int(library.columns[position])]],
        barcode_libraries=[library.name],
        barcode_total_umis=[total],
        round1_primer_wells=[primer.well],
        round1_primer_types=[primer.primer_type],
        rt_wells=[primer.rt_well],
    )


#: Barcode combinations of one sublibrary: ``(position, primer)`` pairs.
Selection = tuple[Library, list[tuple[int, Round1Primer]]]


def pooled_phenotype(selections: list[Selection]) -> SplitSeqExpressionPhenotype:
    """Barcode combinations summed over sublibraries: a reference.

    The sublibraries must share one feature list, or a sum over them has no meaning.
    The pool does not list its combinations (the leaf's rule for a pool): each is a
    record of the store, and ``library_barcode_counts`` says how many were summed.
    """
    features = selections[0][0].features
    if any(library.features != features for library, _ in selections):
        raise ReleaseShapeError("pooled sublibraries do not share a feature list")
    summed = np.zeros(len(features), dtype=np.float64)
    totals: list[float] = []
    per_library: dict[str, int] = {}
    for library, members in selections:
        for position, _ in members:
            lo, hi = int(library.starts[position]), int(library.starts[position + 1])
            np.add.at(summed, library.rows[lo:hi], library.values[lo:hi])
            totals.append(column_total(library, position))
        if members:
            per_library[library.name] = len(members)
    return SplitSeqExpressionPhenotype(
        splitseq_umi_count={
            features[int(row)]: float(summed[row]) for row in np.flatnonzero(summed)
        },
        total_umis=math.fsum(totals),
        n_features=len(features),
        feature_universe_sha256=selections[0][0].universe_sha256,
        n_barcodes=len(totals),
        library_barcode_counts=per_library,
        barcodes=None,
        barcode_libraries=None,
        barcode_total_umis=None,
        round1_primer_wells=None,
        round1_primer_types=None,
        rt_wells=None,
    )


# --------------------------------------------------------------------------- #
# Accounting
# --------------------------------------------------------------------------- #
class LibraryCount(BaseModel):
    """One sublibrary: its columns, and where each column with a count went."""

    model_config = ConfigDict(extra="forbid")

    n_features: int
    n_barcode_columns: int
    n_columns_without_counts: int
    n_columns_with_counts: int
    n_stored: int
    held_out: dict[str, int]
    n_entries_released: int

    @model_validator(mode="after")
    def _accounted(self) -> LibraryCount:
        if (
            self.n_columns_with_counts + self.n_columns_without_counts
            != self.n_barcode_columns
        ):
            raise ValueError("columns with and without counts are not every column")
        if self.n_stored + sum(self.held_out.values()) != self.n_columns_with_counts:
            raise ValueError("stored plus held out is not every column with a count")
        return self


class ReleaseLedger(BaseModel):
    """Every released barcode combination, accounted for (``release_ledger.json``)."""

    model_config = ConfigDict(extra="forbid")

    tar_sha256: str
    libraries: dict[str, LibraryCount]
    n_barcode_columns: int
    n_columns_without_counts: int
    n_released: int
    n_records: int
    n_held_out: int
    held_out: dict[str, int]
    hold_out_reasons: dict[str, str]
    n_references: int
    reference_barcodes: dict[str, int]
    records_per_library: dict[str, int]
    records_per_sample: dict[str, int]
    records_per_strain: dict[str, int]
    records_per_hours: dict[str, int]
    records_per_primer_type: dict[str, int]
    n_entries_stored: int
    umis_stored: float
    paper_filtered_cells: int

    @model_validator(mode="after")
    def _accounted(self) -> ReleaseLedger:
        counts = self.libraries.values()
        if self.n_released != sum(c.n_columns_with_counts for c in counts):
            raise ValueError("n_released is not the columns with a count")
        if self.n_records + self.n_held_out != self.n_released:
            raise ValueError("stored plus held out is not every released combination")
        if self.n_held_out != sum(self.held_out.values()):
            raise ValueError("held_out does not sum to n_held_out")
        if set(self.held_out) - set(self.hold_out_reasons):
            raise ValueError("a hold-out code has no stated reason")
        for name in (
            "records_per_library",
            "records_per_sample",
            "records_per_strain",
            "records_per_hours",
            "records_per_primer_type",
        ):
            if sum(getattr(self, name).values()) != self.n_records:
                raise ValueError(f"{name} does not sum to the records")
        if self.n_records != sum(c.n_stored for c in counts):
            raise ValueError("n_records is not the stored columns")
        return self


# --------------------------------------------------------------------------- #
# Raw mirror
# --------------------------------------------------------------------------- #
def _data_root() -> str:
    from dotenv import load_dotenv

    load_dotenv()
    return os.environ["DATA_ROOT"]


def raw_mirror_dir(data_root: str | None = None) -> Path:
    """``$DATA_ROOT/torchcell-raw/brettnerUltraHighthroughputMassively2024``."""
    return Path(data_root or _data_root()) / RAW_DIR_REL


def library_mirror_dir(data_root: str | None = None) -> Path:
    """``$DATA_ROOT/torchcell-library/brettnerUltraHighthroughputMassively2024``."""
    return Path(data_root or _data_root()) / LIBRARY_DIR_REL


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


def deposit_table_2(data_root: str | None = None) -> Path:
    """Copy Supporting Information Table 2 from the library mirror into the raw mirror.

    The workbook arrived by hand: the owner downloaded it in a browser and deposited
    it in the library mirror as ``si/si2.xlsx``, with ``si/DEPOSIT.md``,
    ``si/SHA256SUMS.txt`` and a ``manual_browser`` record in that mirror's manifest.
    None of those is touched. The copy's record in the raw manifest repeats that
    retrieval (same method, URL, recipe and arrival time) and adds where the bytes
    were copied from. The bytes must hash to the loader's pin before anything is
    written, and a raw manifest that already lists the file is left as it is.
    """
    root = raw_mirror_dir(data_root)
    manifest = load_manifest(data_root)
    if any(record.path == TABLE_2_REL for record in manifest.files):
        return root / TABLE_2_REL
    library = library_mirror_dir(data_root)
    library_manifest = Manifest.model_validate_json(
        (library / "manifest.json").read_text()
    )
    deposited = next(
        record
        for record in library_manifest.files
        if record.path == TABLE_2_LIBRARY_REL
    )
    retrieval = deposited.retrieval
    if retrieval is None or retrieval.method is not RetrievalMethod.manual_browser:
        raise ReleaseShapeError(
            f"{TABLE_2_LIBRARY_REL} has no manual_browser record in the library mirror"
        )
    data = (library / TABLE_2_LIBRARY_REL).read_bytes()
    dest = root / TABLE_2_REL
    write_verified(data, dest, TABLE_2_SHA256, str(library / TABLE_2_LIBRARY_REL))
    source = f"{LIBRARY_DIR_REL}/{TABLE_2_LIBRARY_REL}"
    manifest.files.append(
        ArtifactRecord(
            path=TABLE_2_REL,
            role=ROLE_RAW_DATA,
            bytes=len(data),
            sha256=TABLE_2_SHA256,
            source=retrieval.source_url,
            original_filename=deposited.original_filename,
            retrieval=RetrievalRecord(
                method=RetrievalMethod.manual_browser,
                source_url=retrieval.source_url,
                retriever=retrieval.retriever,
                params={
                    **retrieval.params,
                    "copied_from": source,
                    "deposit_record": f"{LIBRARY_DIR_REL}/si/DEPOSIT.md",
                    "checksums": f"{LIBRARY_DIR_REL}/si/SHA256SUMS.txt",
                },
                sha256=TABLE_2_SHA256,
                retrieved_at=retrieval.retrieved_at,
            ),
        )
    )
    if TABLE_2_URL not in manifest.si_data_sources:
        manifest.si_data_sources.append(TABLE_2_URL)
    (root / "manifest.json").write_text(manifest.model_dump_json(indent=2))
    return dest


# --------------------------------------------------------------------------- #
# Dataset
# --------------------------------------------------------------------------- #
@register_dataset
class GrowthCurveSplitSeqBrettner2024Dataset(ExperimentDataset):
    """Brettner 2024: one record per SPLiT-seq barcode combination of the growth curve."""

    organism = Organism.scerevisiae
    #: Every record is an unperturbed strain: the gene set is empty by design.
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
        return SplitSeqExpressionExperiment

    @property
    def reference_class(self) -> type[ExperimentReference]:
        """Experiment-reference schema class produced by this dataset."""
        return SplitSeqExpressionExperimentReference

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
            "Brettner 2024 raw files linked into %s (sha256 verified)", self.raw_dir
        )

    @post_process
    def process(self) -> None:
        """Build one record per stored barcode combination and one reference per strain."""
        verify_raw_files(self.raw_dir, RAW_FILES)
        os.makedirs(self.preprocess_dir, exist_ok=True)
        raw = Path(self.raw_dir)
        primer_of = round1_by_barcode(
            read_round1_primers(raw / TABLE_2_NAME),
            read_whitelist(raw / WHITELIST_NAME),
        )
        samples = read_samples(raw / SCRIPT_NAME)
        sample_of_well = {w: s for s in samples.values() for w in s.wells}

        counts: dict[str, LibraryCount] = {}
        stored: dict[str, tuple[Library, list[tuple[int, Round1Primer, Sample]]]] = {}
        for name in LIBRARY_STEMS:
            library = read_library(raw / TAR_NAME, name)
            held: Counter[str] = Counter()
            kept: list[tuple[int, Round1Primer, Sample]] = []
            for position, column in enumerate(library.columns):
                primer = primer_of[round1_barcode(library.barcodes[int(column)])]
                code, sample = classify(name, primer.rt_well, sample_of_well)
                if sample is None:
                    held[str(code)] += 1
                else:
                    kept.append((position, primer, sample))
            counts[name] = LibraryCount(
                n_features=len(library.features),
                n_barcode_columns=len(library.barcodes),
                n_columns_without_counts=len(library.barcodes) - len(library.columns),
                n_columns_with_counts=len(library.columns),
                n_stored=len(kept),
                held_out=dict(held),
                n_entries_released=len(library.rows),
            )
            if kept:
                stored[name] = (library, kept)

        environments = {hours: sample_environment(hours) for hours in SAMPLING_HOURS}
        strains = sorted(
            {str(s.strain) for _, kept in stored.values() for _, _, s in kept}
        )
        references = {
            strain: SplitSeqExpressionExperimentReference(
                dataset_name=self.name,
                genome_reference=reference_genome(strain),
                environment_reference=environments[REFERENCE_HOURS],
                phenotype_reference=pooled_phenotype(
                    [
                        (
                            library,
                            [
                                (position, primer)
                                for position, primer, sample in kept
                                if sample.strain == strain
                                and sample.hours == REFERENCE_HOURS
                            ],
                        )
                        for library, kept in stored.values()
                    ]
                ),
            )
            for strain in strains
        }
        genotype = wild_type_genotype()
        pub = publication()

        rows: list[dict[str, str]] = []
        n_entries = 0
        umis: list[float] = []
        env, interned_env = self._open_write_lmdb(osp.join(self.processed_dir, "lmdb"))
        with env.begin(write=True) as txn, interned_env.begin(write=True) as itxn:
            for name, (library, kept) in stored.items():
                for position, primer, sample in kept:
                    strain = str(sample.strain)
                    phenotype = combination_phenotype(library, position, primer)
                    experiment = SplitSeqExpressionExperiment(
                        dataset_name=self.name,
                        genotype=genotype,
                        environment=environments[sample.hours],
                        phenotype=phenotype,
                    )
                    txn.put(
                        f"{len(rows)}".encode(),
                        self._intern_record(experiment, references[strain], pub, itxn),
                    )
                    n_entries += len(phenotype.splitseq_umi_count)
                    umis.append(phenotype.total_umis)
                    rows.append(
                        {
                            "library": name,
                            "barcode": library.barcodes[int(library.columns[position])],
                            "sample": sample.name,
                            "strain": strain,
                            "hours": f"{sample.hours:g}",
                            "rt_well": primer.rt_well,
                            "round1_primer_well": primer.well,
                            "round1_primer_type": primer.primer_type,
                            "total_umis": repr(phenotype.total_umis),
                            "n_detected_features": str(
                                len(phenotype.splitseq_umi_count)
                            ),
                        }
                    )
        env.close()
        interned_env.close()
        pd.DataFrame(rows).to_csv(
            osp.join(self.preprocess_dir, "data.csv"), index=False
        )

        held_out: Counter[str] = Counter()
        for count in counts.values():
            held_out.update(count.held_out)
        ledger = ReleaseLedger(
            tar_sha256=TAR_SHA256,
            libraries=counts,
            n_barcode_columns=sum(c.n_barcode_columns for c in counts.values()),
            n_columns_without_counts=sum(
                c.n_columns_without_counts for c in counts.values()
            ),
            n_released=sum(c.n_columns_with_counts for c in counts.values()),
            n_records=len(rows),
            n_held_out=sum(held_out.values()),
            held_out=dict(held_out),
            hold_out_reasons={c: r.reason for c, r in HOLD_OUT_RULES.items()},
            n_references=len(references),
            reference_barcodes={
                strain: r.phenotype_reference.n_barcodes
                for strain, r in references.items()
            },
            records_per_library=dict(Counter(r["library"] for r in rows)),
            records_per_sample=dict(Counter(r["sample"] for r in rows)),
            records_per_strain=dict(Counter(r["strain"] for r in rows)),
            records_per_hours=dict(Counter(r["hours"] for r in rows)),
            records_per_primer_type=dict(
                Counter(r["round1_primer_type"] for r in rows)
            ),
            n_entries_stored=n_entries,
            umis_stored=math.fsum(umis),
            paper_filtered_cells=PAPER_FILTERED_CELLS,
        )
        Path(self.preprocess_dir, "release_ledger.json").write_text(
            ledger.model_dump_json(indent=2)
        )
        log.info("Wrote %d Brettner 2024 barcode-combination records", len(rows))

    def preprocess_raw(
        self, df: pd.DataFrame, preprocess: dict[str, Any] | None = None
    ) -> pd.DataFrame:
        """Preprocessing happens inside process() for this dataset."""
        return df

    def create_experiment(self) -> None:
        """Records are assembled inside process()."""
        raise NotImplementedError(
            "GrowthCurveSplitSeqBrettner2024Dataset builds its records in process()"
        )


def verify_build(dataset_root: str, data_root: str | None = None) -> Any:
    """L0-L4 report for a built store (``build_dataset_lmdb --verify`` calls this)."""
    from torchcell.verification import runners

    return runners.verify_splitseq_expression_dataset(
        "growth_curve_split_seq_brettner2024",
        data_root or _data_root(),
        abs_root=dataset_root,
    )
