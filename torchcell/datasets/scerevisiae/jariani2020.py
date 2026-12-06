# torchcell/datasets/scerevisiae/jariani2020
# [[torchcell.datasets.scerevisiae.jariani2020]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/datasets/scerevisiae/jariani2020
# Test file: tests/torchcell/datasets/scerevisiae/test_jariani2020.py
"""Jariani 2020: single-cell RNA-seq of wild-type yeast through a glucose-maltose shift.

Jariani et al. 2020 (eLife 9:e55320, doi:10.7554/eLife.55320; citation key
``jarianiNewProtocolSinglecell2020``) adapted the 10x Chromium Single Cell 3' v2 kit to
yeast by adding zymolyase to the reverse-transcription mix, and profiled one wild-type
strain (AN63, a maltose-prototrophic BY4742 derivative) at four points of a
maltose-glucose-maltose shift plus one mixed control sample.

RELEASE. GEO GSE144820, five ``processed_counts`` tables (members of
``GSE144820_RAW.tar``), one per 10x library: rows are 7,105 features, columns are cells.
Every count is a non-negative integer. The cells per table are 1,695, 1,096, 1,172,
1,469 and 686, the numbers the Results state ("The number of cells analyzed in ..."),
6,118 cells in all; the counts sum to 19,651,004 UMIs. The five tables carry the same
7,105 feature names in the same order.

RECORD. One ``PseudobulkUmiCountExperiment`` per released cell (``n_cells`` 1), 6,118
records and nothing dropped: the release is per cell, so each cell is its own record
(a released replicate is never collapsed). The phenotype is
``SingleCellExpressionPhenotype``, the one 10x UMI-count leaf. A cell's barcode is
stored as released (``AAACCTGTCGGAAACG-2``, the Cell Ranger GEM-group suffix kept) and
its library is the paper's sample label (``glucose-6h``). The release labels no
cell-cycle stage and counts no drug-cassette feature apart from the genes, so both are
typed gaps.

FEATURES. The 7,105 row names are stored verbatim as the keys of ``umi_count``: Cell
Ranger gene names, a standard name where the authors' annotation has one (``COS7``,
``TDH3``) and a systematic name otherwise (``YDL247W-A``), with tRNA, rRNA and
mitochondrial features included. ``MAL63`` is the gene the authors added to the
reference ("The reference genome of S288c was modified to include MAL63"). No name is
resolved, renamed or dropped against an annotation: the genome is a separate layer, and
name resolution happens downstream.

REFERENCE. One per sample: the sum of that sample's cells, the paper's own population
aggregate ("we summed the UMI count for each gene across the population"). The strain is
the wild type, so the reference is the population the cell was drawn from.

GENOTYPE. No perturbation: every cell is the wild-type strain AN63, whose differences
from S288C ride on the ``StrainReferenceGenome`` background (the BY4742 alleles, the
``MAL13:: HygR-MAL63_c9`` integration, ``SAL1+`` and MATa, each quoted from the Key
resources table).

ENVIRONMENT. ``CultureEnvironment`` per sample. glucose-6h and glucose-12h: YP + 5%
glucose, 6 h and 12 h after transfer from the maltose pre-growth. lag-1h and lag-3h: YP +
10% maltose, 1 h and 3 h after the shift from the 12 h glucose culture. All at 30 C. The
mix-glucose-maltose control is "a 50-50% mix of cells actively growing on maltose and
cells actively growing on glucose", and the release does not say which culture a cell
came from, so those 686 cells are stored on a medium whose name is a typed gap (liquid,
complex, composition not entered), never on a guessed carbon source. The oxygen regime
of the cultures is not stated and is a typed gap.

NOTE ON THE PAPER'S MEDIANS. The Results give "the per-cell median number of transcripts
in each condition" as 1261, 894, 528, 607 and 975. The released tables' per-cell median
UMI totals are 4971, 2515, 957.5, 936 and 2640.5; their per-cell median numbers of
detected genes are 1264, 898, 531, 611 and 980.5. The loader stores the released counts
and pins neither statement.

RAW MIRROR. ``$DATA_ROOT/torchcell-raw/jarianiNewProtocolSinglecell2020/data/``: the five
tables, each cut from ``GSE144820_RAW.tar`` (container sha256 pinned) by
``experiments/database/scripts/jariani2020_release_inventory.py``.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import os.path as osp
from pathlib import Path
from typing import Any

import numpy as np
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
from torchcell.datamodels.media import YP
from torchcell.datamodels.schema import (
    SGD_S288C_NAMESPACE,
    AlleleEdit,
    BackgroundAllele,
    Concentration,
    ConcentrationUnit,
    CultureEnvironment,
    CultureFormat,
    EndpointRule,
    EukaryoticStrainBackground,
    Experiment,
    ExperimentReference,
    Genotype,
    IntegratedCassette,
    MatingType,
    Media,
    MediaComponent,
    MediaComponentRole,
    PreCulture,
    PreCultureSource,
    PseudobulkUmiCountExperiment,
    PseudobulkUmiCountExperimentReference,
    Publication,
    SingleCellExpressionPhenotype,
    StrainReferenceGenome,
    Temperature,
    Zygosity,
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
CITATION_KEY = "jarianiNewProtocolSinglecell2020"
PAPER_DOI = "10.7554/eLife.55320"
PAPER_TITLE = (
    "A new protocol for single-cell RNA-seq reveals stochastic gene expression during "
    "lag phase in budding yeast"
)
GEO_ACCESSION = "GSE144820"
GEO_TAR_URL = "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE144nnn/GSE144820/suppl/GSE144820_RAW.tar"
GEO_TAR_SHA256 = "12114c897156ed51ae7fe529bec30cab08a5a293ae92c8ef25c4e16f8d4411a6"
RAW_DIR_REL = f"torchcell-raw/{CITATION_KEY}"
DATASET_NAME = "scrnaseq_lag_phase_jariani2020"

#: Library-mirror artifact every quote below is read from (sha256 of the bytes).
PAPER_MD = "paper.md"
PAPER_MD_SHA256 = "035a2488080491bc33e78bd0a78061c786b94bc23139f1130892ea35f43a8da3"


class SampleSpec(BaseModel):
    """One 10x library of the release: its GEO sample, table and the paper's count."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    label: str
    gsm: str
    file_name: str
    sha256: str
    barcode_suffix: str
    paper_cells: int
    released_umis: int

    @property
    def relpath(self) -> str:
        """The table's path inside the raw mirror."""
        return f"data/{self.file_name}"


#: The five libraries in GEO sample order. ``label`` is the paper's sample name,
#: ``paper_cells`` the Results' count for it, ``released_umis`` the table's count total
#: (measured on the pinned bytes; a change means the table changed).
SAMPLES: tuple[SampleSpec, ...] = (
    SampleSpec(
        label="glucose-6h",
        gsm="GSM4297054",
        file_name="GSM4297054_processed_counts_glu_6h.csv.gz",
        sha256="8dd74adf3e04c859324cc912f5d61bb7a15d0e55dff26f5e3b9fb0e2361f8461",
        barcode_suffix="-2",
        paper_cells=1695,
        released_umis=9030146,
    ),
    SampleSpec(
        label="glucose-12h",
        gsm="GSM4297055",
        file_name="GSM4297055_processed_counts_glu_12h.csv.gz",
        sha256="9b634c86490e20abbc22fc4bdc1f1be4d47ee77abe13e318613bd555cd5931e0",
        barcode_suffix="-1",
        paper_cells=1096,
        released_umis=4530726,
    ),
    SampleSpec(
        label="lag-1h",
        gsm="GSM4297056",
        file_name="GSM4297056_processed_counts_inlag_1h.csv.gz",
        sha256="349b129a606233b1364c5405b5c9b0d5bd8433cfeb9320c31154a4725ebd352d",
        barcode_suffix="-3",
        paper_cells=1172,
        released_umis=1699029,
    ),
    SampleSpec(
        label="lag-3h",
        gsm="GSM4297057",
        file_name="GSM4297057_processed_counts_inlag_3h.csv.gz",
        sha256="70ba1144e818083776371a41cc6fa3198386fe47c76830fab6f54b7089680af7",
        barcode_suffix="-4",
        paper_cells=1469,
        released_umis=2050729,
    ),
    SampleSpec(
        label="mix-glucose-maltose",
        gsm="GSM4297058",
        file_name="GSM4297058_processed_counts_mix_glu_mal.csv.gz",
        sha256="1f3651b237635a2b7aac12a295b72089840dc63b0b4589f1c3001973006d2584",
        barcode_suffix="-5",
        paper_cells=686,
        released_umis=2340374,
    ),
)
SAMPLE_BY_LABEL: dict[str, SampleSpec] = {s.label: s for s in SAMPLES}
MIX_LABEL = "mix-glucose-maltose"

RAW_FILES: dict[str, str] = {s.file_name: s.sha256 for s in SAMPLES}
RAW_RELPATHS: dict[str, str] = {s.file_name: s.relpath for s in SAMPLES}

#: The release as counted on the pinned tables.
N_RELEASED_CELLS = 6118
N_RELEASED_FEATURES = 7105
N_RELEASED_UMIS = 19651004
#: sha256 of the 7,105 released feature names, sorted and newline-joined.
FEATURE_UNIVERSE_SHA256 = (
    "508bbbb87c5b6a7c86aef40c0741d3d88625f177021f783bd25e85789d5ad13e"
)
#: The gene the authors added to the S288c reference (``REFERENCE_QUOTE``).
ADDED_REFERENCE_FEATURE = "MAL63"


def _sv(
    value: object,
    quote: str,
    *,
    page: str | None = None,
    note: str | None = None,
    sha: str = PAPER_MD_SHA256,
) -> SourcedValue:
    """A SourcedValue pinned to the mirrored Jariani 2020 paper OCR (quote + sha256)."""
    return SourcedValue(
        value=value,
        provenance=Provenance(
            source_uri=PAPER_MD, citation_key=CITATION_KEY, sha256=sha, page=page
        ),
        quote=quote,
        note=note,
    )


PAPER_PROVENANCE = Provenance(
    source_uri=PAPER_MD, citation_key=CITATION_KEY, sha256=PAPER_MD_SHA256
)

# --------------------------------------------------------------------------- #
# Verbatim quotes (paper.md is MinerU OCR, so LaTeX markup is kept as written)
# --------------------------------------------------------------------------- #
STRAIN_QUOTE = (
    "The wild-type strain used in this study is AN63, which is derived from BY4742 "
    "(Brachmann et al., 1998) by making it maltose-prototrophic (Brown et al., 2010), "
    "reducing its high-petite frequency (Dimitrov et al., 2009) and finally switching "
    "its mating type to MATa."
)
BY4742_ROW_QUOTE = (
    "<td>BY4742</td><td>PMID:9483801</td><td></td><td>S288c MATalpha; his3Δ1 leu2Δ0 "
    "lys2∆0 ura3Δ0</td>"
)
KV1156_ROW_QUOTE = "<td>KV1156</td><td>PMID:20471265</td><td></td><td>BY4742 MAL13:: HygR-MAL63_c9</td>"
AN62_ROW_QUOTE = (
    "AN62</td><td>Source or reference PMID:24453942</td><td>Identifiers Additional "
    "information KV1156 SAL1+</td>"
)
AN63_ROW_QUOTE = "<td>AN63</td><td>PMID:24453942</td><td>AN62 MATa</td>"
TEMPERATURE_QUOTE = (
    "All experiments were performed at $3 0 ^ { \\circ } \\mathsf { C }$ using rich "
    "media."
)
MEDIA_QUOTE = (
    "The media that were used were YP $1 0 \\mathsf { g } / \\mathsf { L }$ yeast "
    "extract, and $2 0 ~ \\mathsf { g } / \\mathsf { L }$ peptone) supplemented with "
    "$5 \\%$ glucose or $10 \\%$ maltose."
)
CHEMISTRY_QUOTE = (
    "We used the Chromium Single Cell ${ \\mathfrak { 3 } } ^ { \\prime }$ kit "
    "$( \\mathsf { v } 2 )$ of $ 1 0 \\times$ Genomics for scRNA-seq."
)
ZYMOLYASE_QUOTE = (
    "We modified the protocol to include zymolyase for digestion of the cell wall."
)
PREGROWTH_QUOTE = (
    "The cells were pre-grown in $3 \\mathsf { m L }$ maltose media "
    "$( Y P M A L 1 0 \\% )$ for two overnights in dilute conditions."
)
INOCULATION_QUOTE = (
    "At the end of maltose pre-growth, the cells were washed and inoculated into "
    "$5 0 ~ \\mathsf { m L }$ glucose media to reach a starting cell density of "
    "$1 0 ^ { 4 } ~ { \\mathsf { c e l l s } } / { \\mathsf { m L } }$ ."
)
SHIFT_QUOTE = (
    "The cells were then grown in glucose for ${ 1 2 \\mathsf { h r } } ,$ before being "
    "washed to maltose media where they experience a lag phase."
)
SAMPLES_QUOTE = (
    "Samples were taken after 6 hr of glucose growth (glucose-6h), after "
    "$1 2 \\ \\mathsf { h r }$ of glucose growth, just prior to the shift to maltose "
    "(glucose-12h), 1 hr after the shift to maltose $( \\log - 1 h )$ , and "
    "$3 \\ : \\mathsf { h r }$ after the shift to maltose $( { \\log } 3 h )$ ."
)
MIX_QUOTE = (
    "Furthermore, a control sample (mix-glucose-maltose) consisting of a "
    "$5 0 \\mathrm { - } 5 0 \\%$ mix of cells actively growing on maltose and cells "
    "actively growing on glucose (glucose-12h) was added."
)
CELL_COUNT_QUOTE = (
    "The number of cells analyzed in the glucose-6h, glucose-12h, lag-1h, lag-3h and "
    "mix-glucose-maltose samples was 1695, 1096, 1172, 1469 and 686, respectively"
)
MEDIAN_QUOTE = (
    "and the per-cell median number of transcripts in each condition was 1261, 894, "
    "528, 607 and 975, respectively."
)
UMI_COUNT_QUOTE = (
    "Cell Ranger with count option was used to map and filter the reads and carry out "
    "UMI counting."
)
REFERENCE_QUOTE = (
    "The reference genome of S288c was modified to include MAL63, a functional MAL "
    "activator, which we introduced in the used strain."
)
FILTER_QUOTE = (
    "The Seurat package (Butler et al., 2018; Stuart et al., 2019) was used to filter "
    "out cells with excess mitochondrial reads, possible doublets, and to normalize the "
    "data."
)
POPULATION_SUM_QUOTE = "we summed the UMI count for each gene across the population"
GEO_QUOTE = "Sequencing data have been deposited in GEO under accession code GSE144820."

#: Every paper.md quote the loader states, for the verifier's provenance audit.
PAPER_QUOTES: tuple[str, ...] = (
    STRAIN_QUOTE,
    BY4742_ROW_QUOTE,
    KV1156_ROW_QUOTE,
    AN62_ROW_QUOTE,
    AN63_ROW_QUOTE,
    TEMPERATURE_QUOTE,
    MEDIA_QUOTE,
    CHEMISTRY_QUOTE,
    ZYMOLYASE_QUOTE,
    PREGROWTH_QUOTE,
    INOCULATION_QUOTE,
    SHIFT_QUOTE,
    SAMPLES_QUOTE,
    MIX_QUOTE,
    CELL_COUNT_QUOTE,
    MEDIAN_QUOTE,
    UMI_COUNT_QUOTE,
    REFERENCE_QUOTE,
    FILTER_QUOTE,
    POPULATION_SUM_QUOTE,
    GEO_QUOTE,
)

_KEY_RESOURCES = "Materials and methods, Key resources table"
_STRAINS_SECTION = "Materials and methods, 'Yeast strains and growth media used'"
_SCRNASEQ_SECTION = "Materials and methods, 'scRNA-seq using the 10x genomics platform'"
_SCHEMA_SECTION = "Results, 'Media shift schema for scRNA-seq experiment'"

# --------------------------------------------------------------------------- #
# Strain background: AN63
# --------------------------------------------------------------------------- #
STRAIN_NAME = "AN63"

_BY4742_GENOTYPE = _sv(
    "S288c MATalpha; his3Δ1 leu2Δ0 lys2Δ0 ura3Δ0",
    BY4742_ROW_QUOTE,
    page=_KEY_RESOURCES,
    note="the OCR prints the lys2 delta as the mathematical operator '∆'; the stored "
    "alleles are the STANDARD_ALLELES spellings",
)
_PLACEMENT_GAP_NOTE = (
    "the Key resources table gives the integration as the strain string 'BY4742 "
    "MAL13:: HygR-MAL63_c9' and cites the strain's source (PMID:20471265), and the "
    "Methods say only that the S288c reference 'was modified to include MAL63'; no "
    "contig, accession or coordinate of the cassette is released with this paper"
)


def an63_background() -> EukaryoticStrainBackground:
    """AN63: BY4742 made maltose-prototrophic, SAL1+ and MATa, as the paper states it.

    The four BY4742 alleles are the shared ``standard_background`` table sourced to the
    Key resources row. ``MAL13:: HygR-MAL63_c9`` is an integrated cassette at the MAL13
    locus (the notation states an insertion at the locus; what remains of the MAL13 ORF
    is not stated here, so no ``AlleleEdit`` is asserted). ``SAL1+`` is an in-place
    functional allele of SAL1. The mating type is the strain's own, MATa.
    """
    by4742 = standard_background("BY4742", provenance=[_BY4742_GENOTYPE])
    sal1 = BackgroundAllele(
        systematic_gene_name="YNL083W",
        gene_namespace=SGD_S288C_NAMESPACE,
        gene_name="SAL1",
        allele_name="SAL1+",
        edit=AlleleEdit.sequence_variant,
        functional=True,
        zygosity=Zygosity.haploid,
        provenance=[
            _sv(
                "KV1156 SAL1+",
                AN62_ROW_QUOTE,
                page=_KEY_RESOURCES,
                note="the OCR merged the continued table's header cells into this "
                "row; the row reads AN62 | PMID:24453942 | KV1156 SAL1+. The paper "
                "describes the step as 'reducing its high-petite frequency (Dimitrov "
                "et al., 2009)'; the sequence change itself is in that reference, "
                "which is not mirrored. YNL083W is the R64-4-1 gene row whose "
                "standard name is SAL1 (strain_background.R64_GFF)",
            )
        ],
    )
    mal63 = IntegratedCassette(
        name="MAL13:: HygR-MAL63_c9",
        locus="MAL13",
        locus_systematic_gene_name="YGR288W",
        elements=["HygR", "MAL63_c9"],
        marker="HygR",
        zygosity=Zygosity.haploid,
        placement=None,
        provenance=[
            _sv(
                "BY4742 MAL13:: HygR-MAL63_c9",
                KV1156_ROW_QUOTE,
                page=_KEY_RESOURCES,
                note="YGR288W is the R64-4-1 gene row whose standard name is MAL13 "
                "(strain_background.R64_GFF)",
            ),
            _sv(
                "MAL63, a functional MAL activator, introduced in the strain",
                REFERENCE_QUOTE,
                page=_SCRNASEQ_SECTION,
            ),
        ],
        provenance_gaps=[
            ProvenanceGap(
                field="placement",
                reason=ProvenanceGapReason.not_released_by_primary,
                looked_in=PAPER_PROVENANCE,
                note=_PLACEMENT_GAP_NOTE,
            )
        ],
    )
    return EukaryoticStrainBackground(
        name=STRAIN_NAME,
        reference_strain="S288C",
        assembly_set=SGD_S288C_R64,
        parents=["AN62"],
        construction="BY4742 -> KV1156 (MAL13:: HygR-MAL63_c9, maltose-prototrophic) "
        "-> AN62 (SAL1+, reduced petite frequency) -> AN63 (mating type switched to "
        "MATa)",
        genotype_statement="AN62 MATa",
        mating_type=MatingType.a,
        ploidy="haploid",
        alleles=[*by4742.alleles, sal1],
        integrations=[mal63],
        provenance=[
            _sv(STRAIN_NAME, STRAIN_QUOTE, page=_STRAINS_SECTION),
            _sv("AN62 MATa", AN63_ROW_QUOTE, page=_KEY_RESOURCES),
            _BY4742_GENOTYPE,
        ],
    )


def reference_genome() -> StrainReferenceGenome:
    """The haploid AN63 background on the S288C R64 coordinate system."""
    return StrainReferenceGenome(
        species="Saccharomyces cerevisiae",
        strain=STRAIN_NAME,
        ploidy="haploid",
        background=an63_background(),
        assembly_set=SGD_S288C_R64,
        assembly_accession=SGD_S288C_R64_GENBANK_ACCESSION,
    )


# --------------------------------------------------------------------------- #
# Media: YP + 5% glucose, YP + 10% maltose, and the mix sample's unnamed medium
# --------------------------------------------------------------------------- #
_PERCENT_BASIS_NOTE = (
    "the source writes '%' with no w/v or v/v basis; recorded as w/v, the basis of "
    "every other percentage in the media library"
)
_YP_STATEMENT = _sv(
    "YP: 10 g/L yeast extract, 20 g/L peptone",
    MEDIA_QUOTE,
    page=_STRAINS_SECTION,
    note="10 g/L and 20 g/L are the library YP base's 1% and 2% (w/v)",
)
_YP_COMPONENTS: list[MediaComponent] = [
    component.model_copy(update={"provenance": [*component.provenance, _YP_STATEMENT]})
    for component in YP.components
]


def _yp_plus(sugar: str, percent: float, name: str) -> Media:
    """Liquid YP plus one carbon source at ``percent`` %, as the Methods state it."""
    return Media(
        name=name,
        state="liquid",
        is_synthetic=False,
        base_medium="YP",
        components=[
            *_YP_COMPONENTS,
            MediaComponent(
                compound=resolved_compound(sugar),
                role=MediaComponentRole.carbon_source,
                concentration=Concentration(
                    value=percent, unit=ConcentrationUnit.percent_w_v
                ),
                provenance=[
                    _sv(
                        f"{percent:g}% {sugar}",
                        MEDIA_QUOTE,
                        page=_STRAINS_SECTION,
                        note=_PERCENT_BASIS_NOTE,
                    )
                ],
            ),
        ],
        provenance=[_YP_STATEMENT],
    )


YP_GLUCOSE_5 = _yp_plus("glucose", 5.0, "YP + 5% glucose, liquid")
"""The glucose medium of the shift: YP with 5% glucose."""
YP_MALTOSE_10 = _yp_plus("maltose", 10.0, "YP + 10% maltose, liquid")
"""The maltose medium of the shift and of the pre-growth (``YPMAL 10%``)."""

_MIX_MEDIUM_NOTE = (
    "the mix-glucose-maltose library is 'a 50-50% mix of cells actively growing on "
    "maltose and cells actively growing on glucose (glucose-12h)': each cell grew in YP "
    "+ 5% glucose or in YP + 10% maltose, and the released table carries only the cell "
    "barcode, so which of the two media a cell came from is not released. The medium is "
    "stored without a name or a composition instead of a guessed carbon source; both "
    "candidate media are liquid and complex, which is what state and is_synthetic say"
)
MIX_MEDIUM = Media(
    name=None,
    state="liquid",
    is_synthetic=False,
    provenance=[_sv("50-50% mix of two cultures", MIX_QUOTE, page=_SCHEMA_SECTION)],
    provenance_gaps=[
        ProvenanceGap(
            field="name",
            reason=ProvenanceGapReason.not_released_by_primary,
            looked_in=PAPER_PROVENANCE,
            note=_MIX_MEDIUM_NOTE,
        )
    ],
)
"""The medium of a mix-sample cell: one of two stated media, the assignment unreleased."""

# --------------------------------------------------------------------------- #
# Environments
# --------------------------------------------------------------------------- #
GLUCOSE_CULTURE_ML = 50.0
GLUCOSE_INOCULUM_CELLS_PER_ML = 1e4
GLUCOSE_HOURS_BEFORE_SHIFT = 12.0

_AEROBICITY_GAP = ProvenanceGap(
    field="aerobicity",
    reason=ProvenanceGapReason.not_reported_by_primary,
    looked_in=PAPER_PROVENANCE,
    note="the scRNA-seq Methods give the culture volumes and times and state no vessel, "
    "shaking or oxygen regime for the 50 mL cultures (the 300 rpm sentence describes "
    "the separate 150 uL microscopy pre-cultures)",
)
_TEMPERATURE = _sv(30.0, TEMPERATURE_QUOTE, page=_STRAINS_SECTION)


def _maltose_pregrowth() -> PreCulture:
    """Two overnights in YP + 10% maltose, before the transfer to glucose."""
    return PreCulture(
        source=PreCultureSource.overnight_culture,
        medium=YP_MALTOSE_10,
        provenance=[
            _sv(
                "3 mL YP + 10% maltose, two overnights, dilute",
                PREGROWTH_QUOTE,
                page=_SCRNASEQ_SECTION,
            )
        ],
    )


def _glucose_preculture() -> PreCulture:
    """The 12 h glucose culture the lag-phase samples were shifted from."""
    return PreCulture(
        source=PreCultureSource.timed_culture,
        medium=YP_GLUCOSE_5,
        duration_hours=GLUCOSE_HOURS_BEFORE_SHIFT,
        provenance=[
            _sv(
                "12 h in glucose, then washed to maltose",
                SHIFT_QUOTE,
                page=_SCRNASEQ_SECTION,
            )
        ],
    )


def sample_environment(label: str) -> CultureEnvironment:
    """The culture one library's cells were taken from.

    The four time points state a medium, a time and a pre-culture; the mix sample
    states only that its cells come from two cultures, so its medium is ``MIX_MEDIUM``
    and it carries no duration or pre-culture. Every environment's culture format
    carries the temperature quote, so the 30 C of each record is sourced.
    """
    sampling = _sv(label, SAMPLES_QUOTE, page=_SCHEMA_SECTION)
    if label in ("glucose-6h", "glucose-12h"):
        return CultureEnvironment(
            media=YP_GLUCOSE_5,
            temperature=Temperature(value=30.0),
            aerobicity=None,
            duration_hours=6.0 if label == "glucose-6h" else 12.0,
            culture_format=CultureFormat(
                working_volume_ul=GLUCOSE_CULTURE_ML * 1000.0,
                inoculum_cells=GLUCOSE_INOCULUM_CELLS_PER_ML * GLUCOSE_CULTURE_ML,
                endpoint=EndpointRule.fixed_duration,
                provenance=[
                    _sv(
                        "50 mL at 1e4 cells/mL",
                        INOCULATION_QUOTE,
                        page=_SCRNASEQ_SECTION,
                        note="inoculum_cells is the stated density times the stated "
                        "volume, 1e4 cells/mL x 50 mL",
                    ),
                    sampling,
                    _TEMPERATURE,
                ],
            ),
            pre_culture=_maltose_pregrowth(),
            provenance_gaps=[_AEROBICITY_GAP],
        )
    if label in ("lag-1h", "lag-3h"):
        return CultureEnvironment(
            media=YP_MALTOSE_10,
            temperature=Temperature(value=30.0),
            aerobicity=None,
            duration_hours=1.0 if label == "lag-1h" else 3.0,
            culture_format=CultureFormat(
                endpoint=EndpointRule.fixed_duration,
                provenance=[sampling, _TEMPERATURE],
            ),
            pre_culture=_glucose_preculture(),
            provenance_gaps=[_AEROBICITY_GAP],
        )
    if label == MIX_LABEL:
        # No format value is stated for the mix library; the culture format carries
        # only the quotes behind the sample and its 30 C temperature.
        return CultureEnvironment(
            media=MIX_MEDIUM,
            temperature=Temperature(value=30.0),
            aerobicity=None,
            culture_format=CultureFormat(
                provenance=[_sv(label, MIX_QUOTE, page=_SCHEMA_SECTION), _TEMPERATURE]
            ),
            provenance_gaps=[_AEROBICITY_GAP],
        )
    raise KeyError(f"{label!r} is not a Jariani 2020 sample")


# --------------------------------------------------------------------------- #
# Release reading
# --------------------------------------------------------------------------- #
class ReleaseShapeError(ValueError):
    """A released table does not have the shape the paper and this loader state."""


class SampleCounts(BaseModel):
    """One released table: feature names, cell barcodes, counts and per-cell totals."""

    model_config = ConfigDict(extra="forbid", arbitrary_types_allowed=True)

    features: list[str]
    barcodes: list[str]
    counts: np.ndarray[Any, Any]
    cell_totals: np.ndarray[Any, Any]


def feature_universe_sha256(features: list[str]) -> str:
    """sha256 of the sorted feature names joined by newlines."""
    return hashlib.sha256("\n".join(sorted(features)).encode("utf-8")).hexdigest()


def read_sample(path: str | Path, sample: SampleSpec) -> SampleCounts:
    """Read one ``processed_counts`` table (features x cells) and check its shape.

    Refuses a non-integer or negative count, a repeated feature or barcode, a barcode
    without the library's GEM-group suffix, and a cell count, feature count or count
    total other than the pinned ones.
    """
    table = pd.read_csv(path, index_col=0, compression="gzip")
    counts = table.to_numpy()
    if counts.dtype.kind != "i":
        raise ReleaseShapeError(f"{sample.label}: non-integer counts ({counts.dtype})")
    if (counts < 0).any():
        raise ReleaseShapeError(f"{sample.label}: a negative count")
    features = [str(name) for name in table.index]
    barcodes = [str(name) for name in table.columns]
    if len(set(features)) != len(features):
        raise ReleaseShapeError(f"{sample.label}: a feature name repeats")
    if len(set(barcodes)) != len(barcodes):
        raise ReleaseShapeError(f"{sample.label}: a cell barcode repeats")
    if len(features) != N_RELEASED_FEATURES:
        raise ReleaseShapeError(
            f"{sample.label}: {len(features)} features, expected {N_RELEASED_FEATURES}"
        )
    if len(barcodes) != sample.paper_cells:
        raise ReleaseShapeError(
            f"{sample.label}: {len(barcodes)} cells, the paper states "
            f"{sample.paper_cells}"
        )
    stray = [b for b in barcodes if not b.endswith(sample.barcode_suffix)]
    if stray:
        raise ReleaseShapeError(
            f"{sample.label}: barcodes without the suffix {sample.barcode_suffix!r}: "
            f"{stray[:3]}"
        )
    if int(counts.sum()) != sample.released_umis:
        raise ReleaseShapeError(
            f"{sample.label}: counts sum to {int(counts.sum())}, pinned "
            f"{sample.released_umis}"
        )
    return SampleCounts(
        features=features,
        barcodes=barcodes,
        counts=counts,
        cell_totals=counts.sum(axis=0),
    )


def read_release(raw_dir: str | Path) -> dict[str, SampleCounts]:
    """Every sample's table, keyed by sample label, with one shared feature order."""
    raw = Path(raw_dir)
    out: dict[str, SampleCounts] = {}
    first: list[str] | None = None
    for sample in SAMPLES:
        counts = read_sample(raw / sample.file_name, sample)
        if first is None:
            first = counts.features
            if feature_universe_sha256(first) != FEATURE_UNIVERSE_SHA256:
                raise ReleaseShapeError("the feature names differ from the pinned set")
        elif counts.features != first:
            raise ReleaseShapeError(
                f"{sample.label}: feature names or order differ from {SAMPLES[0].label}"
            )
        out[sample.label] = counts
    return out


# --------------------------------------------------------------------------- #
# Records
# --------------------------------------------------------------------------- #
def _release_provenance(sample: SampleSpec) -> Provenance:
    return Provenance(
        source_uri=sample.relpath, citation_key=CITATION_KEY, sha256=sample.sha256
    )


def phenotype_gaps(sample: SampleSpec) -> list[ProvenanceGap]:
    """The two typed absences of every phenotype: no stage label, no cassette feature."""
    looked_in = _release_provenance(sample)
    return [
        ProvenanceGap(
            field="cell_cycle_stage_counts",
            reason=ProvenanceGapReason.not_reported_by_primary,
            looked_in=looked_in,
            note="the released table is features x cell barcodes with no cell "
            "metadata; no cell carries a cell-cycle stage",
        ),
        ProvenanceGap(
            field="marker_umi_count",
            reason=ProvenanceGapReason.not_reported_by_primary,
            looked_in=looked_in,
            note="the release counts no drug-cassette transcript apart from the genes: "
            "the strain carries HygR (MAL13:: HygR-MAL63_c9), and the Methods say the "
            "reference 'was modified to include MAL63' only; MAL63 is a gene feature "
            "of that reference and is keyed in umi_count",
        ),
    ]


def summed_phenotype(
    sample: SampleSpec, counts: SampleCounts, columns: list[int]
) -> SingleCellExpressionPhenotype:
    """The phenotype of the named cells of one table: one cell, or a sample's sum."""
    summed = counts.counts[:, columns].sum(axis=1)
    totals = counts.cell_totals
    return SingleCellExpressionPhenotype(
        umi_count={
            name: int(value)
            for name, value in zip(counts.features, summed, strict=True)
            if value > 0
        },
        marker_umi_count=None,
        total_umis=int(summed.sum()),
        n_features=len(counts.features),
        feature_universe_sha256=feature_universe_sha256(counts.features),
        n_cells=len(columns),
        cell_cycle_stage_counts=None,
        library_cell_counts={sample.label: len(columns)},
        cell_barcodes=[counts.barcodes[i] for i in columns],
        cell_libraries=[sample.label] * len(columns),
        cell_total_umis=[int(totals[i]) for i in columns],
        provenance_gaps=phenotype_gaps(sample),
    )


def cell_phenotype(
    sample: SampleSpec, counts: SampleCounts, column: int
) -> SingleCellExpressionPhenotype:
    """One released cell (one table column) as the phenotype its record stores."""
    return summed_phenotype(sample, counts, [column])


def sample_reference_phenotype(
    sample: SampleSpec, counts: SampleCounts
) -> SingleCellExpressionPhenotype:
    """A sample's population sum: every cell of the table, summed per feature."""
    return summed_phenotype(sample, counts, list(range(len(counts.barcodes))))


def wild_type_genotype() -> Genotype:
    """No perturbation: the strain is the reference's own background, AN63."""
    return Genotype(perturbations=[])


def publication() -> Publication:
    """The eLife paper."""
    return Publication(doi=PAPER_DOI, doi_url=f"https://doi.org/{PAPER_DOI}")


class ReleaseLedger(BaseModel):
    """Every released cell and count, accounted for (``preprocess/release_ledger.json``)."""

    model_config = ConfigDict(extra="forbid")

    geo_accession: str
    container_sha256: str
    table_sha256: dict[str, str]
    n_features_released: int
    feature_universe_sha256: str
    cells_released: dict[str, int]
    cells_stored: dict[str, int]
    paper_cells: dict[str, int]
    umis_released: dict[str, int]
    umis_stored: dict[str, int]
    n_cells_released: int
    n_records: int
    n_references: int
    cells_on_unnamed_medium: int
    refused: dict[str, int]

    @model_validator(mode="after")
    def _accounted(self) -> ReleaseLedger:
        if self.n_records + sum(self.refused.values()) != self.n_cells_released:
            raise ValueError("stored + refused cells must equal released cells")
        if self.cells_stored != self.cells_released:
            raise ValueError("a sample stores another cell count than it releases")
        if self.cells_released != self.paper_cells:
            raise ValueError("a sample's cell count is not the paper's")
        if self.umis_stored != self.umis_released:
            raise ValueError("a sample stores another UMI total than it releases")
        return self


# --------------------------------------------------------------------------- #
# Raw mirror
# --------------------------------------------------------------------------- #
def _data_root() -> str:
    from dotenv import load_dotenv

    load_dotenv()
    return os.environ["DATA_ROOT"]


def raw_mirror_dir(data_root: str | None = None) -> Path:
    """``$DATA_ROOT/torchcell-raw/jarianiNewProtocolSinglecell2020``."""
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
class ScRnaSeqLagPhaseJariani2020Dataset(ExperimentDataset):
    """Jariani 2020: one record per released wild-type cell, 6,118 records."""

    organism = Organism.scerevisiae
    #: Every cell is the wild-type strain: the edits that define AN63 live on the
    #: reference's background, so the gene set is legitimately empty.
    has_gene_perturbations = False

    def __init__(
        self,
        root: str = f"data/torchcell/{DATASET_NAME}",
        io_workers: int = 0,
        transform: Any | None = None,
        pre_transform: Any | None = None,
        **kwargs: Any,
    ) -> None:
        """Build or load the store. No genome is read: names are stored as released."""
        super().__init__(root, io_workers, transform, pre_transform, **kwargs)

    @property
    def experiment_class(self) -> type[Experiment]:
        """Experiment schema class produced by this dataset."""
        return PseudobulkUmiCountExperiment

    @property
    def reference_class(self) -> type[ExperimentReference]:
        """Experiment-reference schema class produced by this dataset."""
        return PseudobulkUmiCountExperimentReference

    @property
    def raw_file_names(self) -> list[str]:
        """The five raw-mirror tables the build reads."""
        return list(RAW_FILES)

    def download(self) -> None:
        """Link the five mirror tables, each checked against its pin and the manifest."""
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
            "Jariani 2020 raw files linked into %s (sha256 verified)", self.raw_dir
        )

    @post_process
    def process(self) -> None:
        """Build the 6,118 per-cell records and the 5 per-sample references."""
        verify_raw_files(self.raw_dir, RAW_FILES)
        os.makedirs(self.preprocess_dir, exist_ok=True)
        release = read_release(self.raw_dir)

        genome_reference = reference_genome()
        genotype = wild_type_genotype()
        pub = publication()
        rows: list[dict[str, str]] = []
        cells_stored: dict[str, int] = {}
        umis_stored: dict[str, int] = {}
        env, interned_env = self._open_write_lmdb(osp.join(self.processed_dir, "lmdb"))
        idx = 0
        with env.begin(write=True) as txn, interned_env.begin(write=True) as itxn:
            for sample in SAMPLES:
                counts = release[sample.label]
                environment = sample_environment(sample.label)
                reference = PseudobulkUmiCountExperimentReference(
                    dataset_name=self.name,
                    genome_reference=genome_reference,
                    environment_reference=environment,
                    phenotype_reference=sample_reference_phenotype(sample, counts),
                )
                stored_umis = 0
                for column, barcode in enumerate(counts.barcodes):
                    phenotype = cell_phenotype(sample, counts, column)
                    experiment = PseudobulkUmiCountExperiment(
                        dataset_name=self.name,
                        genotype=genotype,
                        environment=environment,
                        phenotype=phenotype,
                    )
                    txn.put(
                        f"{idx}".encode(),
                        self._intern_record(experiment, reference, pub, itxn),
                    )
                    rows.append(
                        {
                            "sample": sample.label,
                            "gsm": sample.gsm,
                            "cell_barcode": barcode,
                            "total_umis": str(phenotype.total_umis),
                            "n_detected_features": str(len(phenotype.umi_count)),
                        }
                    )
                    stored_umis += phenotype.total_umis
                    idx += 1
                cells_stored[sample.label] = len(counts.barcodes)
                umis_stored[sample.label] = stored_umis
        env.close()
        interned_env.close()
        pd.DataFrame(rows).to_csv(
            osp.join(self.preprocess_dir, "data.csv"), index=False
        )
        ledger = ReleaseLedger(
            geo_accession=GEO_ACCESSION,
            container_sha256=GEO_TAR_SHA256,
            table_sha256={s.label: s.sha256 for s in SAMPLES},
            n_features_released=N_RELEASED_FEATURES,
            feature_universe_sha256=FEATURE_UNIVERSE_SHA256,
            cells_released={
                label: len(counts.barcodes) for label, counts in release.items()
            },
            cells_stored=cells_stored,
            paper_cells={s.label: s.paper_cells for s in SAMPLES},
            umis_released={
                label: int(counts.counts.sum()) for label, counts in release.items()
            },
            umis_stored=umis_stored,
            n_cells_released=sum(len(c.barcodes) for c in release.values()),
            n_records=idx,
            n_references=len(SAMPLES),
            cells_on_unnamed_medium=cells_stored[MIX_LABEL],
            refused={},
        )
        with open(osp.join(self.preprocess_dir, "release_ledger.json"), "w") as handle:
            handle.write(ledger.model_dump_json(indent=2))
        log.info("Wrote %d Jariani 2020 records (%d references)", idx, len(SAMPLES))

    def preprocess_raw(
        self, df: pd.DataFrame, preprocess: dict[str, Any] | None = None
    ) -> pd.DataFrame:
        """Preprocessing happens inside process() for this dataset."""
        return df

    def create_experiment(self) -> None:
        """Records are assembled inside process()."""
        raise NotImplementedError(
            "ScRnaSeqLagPhaseJariani2020Dataset builds its records in process()"
        )


def verify_build(dataset_root: str, data_root: str | None = None) -> Any:
    """L0-L4 report for a built store (``build_dataset_lmdb --verify`` calls this)."""
    from torchcell.verification import runners

    return runners.verify_single_cell_umi_count_dataset(
        DATASET_NAME, data_root or _data_root(), abs_root=dataset_root
    )


def main() -> None:
    """Build/load the dataset and print one record's shape."""
    data_root = _data_root()
    dataset = ScRnaSeqLagPhaseJariani2020Dataset(
        root=osp.join(data_root, f"data/torchcell/{DATASET_NAME}")
    )
    print(f"len = {len(dataset)}")
    record = dataset[0]
    print(record["experiment"].phenotype)
    print(json.dumps(record["reference"].model_dump(mode="json"))[:400])


if __name__ == "__main__":
    main()
