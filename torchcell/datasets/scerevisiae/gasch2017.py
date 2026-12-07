# torchcell/datasets/scerevisiae/gasch2017
# [[torchcell.datasets.scerevisiae.gasch2017]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/datasets/scerevisiae/gasch2017
# Test file: tests/torchcell/datasets/scerevisiae/test_gasch2017.py
"""Gasch 2017: Fluidigm C1 single-cell RNA-seq of BY4741 before and after NaCl.

Gasch et al. 2017 (PLoS Biol 15:e2004050, doi:10.1371/journal.pbio.2004050; citation
key ``gaschSinglecellRNASequencing2017``) profiled single cells of one BY4741 batch
culture in YPD at 30 C: an aliquot taken at mid-log phase (the unstressed sample) and
the remaining culture 30 min after NaCl was added to 0.7 M (the stressed sample).

RELEASE. GEO GSE102475, one supplementary file,
``GSE102475_GASCH_NaCl-scRNAseq_NormData.txt.gz``: a tab-separated matrix of 6,789
feature rows by 163 cell columns of SCnorm-normalized read counts, 1,106,607 values,
none missing and 681,862 of them zero. 6,697 rows are yeast features (6,669 nuclear
systematic names and 28 mitochondrial ``Q`` names) and 92 are ERCC spike-ins
(``ERCC-00002`` ...). The 163 columns are 83 ``BY4741_Unstressed_*`` and 80
``BY4741_Stressed_*`` cells, the paper's "83 and 80 yielded successful libraries".

RECORD. One ``FullLengthSingleCellExpressionExperiment`` per released cell column, 163
records, keyed by the released column name on ``phenotype.cell_ids``. A cell's
phenotype holds all 6,697 gene values under the released feature ids, zeros included,
and the 92 ERCC values apart from the genes, so the 163 records hold every one of the
1,106,607 released values. Nothing is filtered: the 279 features that are zero in every
cell are stored as released, and no feature id is checked against an annotation.

REFERENCE. One per culture: the sum over that culture's cells of each feature's
normalized read count (83 unstressed cells, 80 stressed cells), summed in decimal
arithmetic on the released strings so the sum is exact. The paper compares a cell with
the other cells of its own culture ("for all other unstressed (or stressed) cells"),
which is the population this reference states.

GENOTYPE. Wild type: ``Genotype(perturbations=[])`` on a BY4741
``StrainReferenceGenome``. The paper names the background and nothing more, so the
mating type and the four marker alleles are the literature-standard BY4741 set, each
carried with a pending-review gap that names Brachmann 1998 (not mirrored).

ENVIRONMENT. ``CultureEnvironment``: liquid YPD at 30 C. The Methods state no oxygen
regime for this culture, so ``aerobicity`` is ``None`` beside a typed gap. The stressed
culture adds a
0.7 M sodium chloride ``SmallMoleculePerturbation`` for 0.5 h, with the mid-log YPD
culture it was made from as its ``pre_culture``.

MEASUREMENT. ``FullLengthSingleCellExpressionPhenotype`` (#1294), the one leaf for
full-length, plate-based single-cell RNA-seq (owner ruling of 2026-12-07): C1 capture,
cDNA from Clontech reagents, a Nextera XT library per cell, 150-bp paired-end reads,
duplicate fragments removed with Picard, reads counted with featureCounts and
normalized with SCnorm. The leaf holds raw counts and normalized values, each a value
or a typed gap. This release carries the normalized matrix alone, so
``normalized_read_count`` is the value (``normalization`` ``scnorm``) and ``read_count``
is ``None`` beside a ``not_released_by_primary`` gap. The values are the released
normalized counts, not the logged and mean-centered values the figures show.
Each cell's ``n_genes_detected`` is its S1 Table "# genes covered by at least 5
de-duplicated reads", the count the paper reports as the mRNAs each transcriptome
encompassed (735 to 5,437, median 2,351); a reference pools cells and carries none.
``total_reads`` and ``spike_in_reads`` stay ``None``: S1 Table's "Total # reads" counts
sequenced reads before de-duplication and mapping, not the mapped reads the field
holds, and no released column counts spike-in reads.

NOT STORED. Six of S1 Table's seven per-cell columns, 978 values (163 cells x 6):
total reads, reads after de-duplication, the percent removed by de-duplication, the
percent mapped, the percent on rDNA, and genes covered by at least 50 reads. The leaf has no field for these quantities (``total_reads`` is
mapped reads), so they wait on an additive field. The cell classifications of S9 Table
(cell-cycle phase and the low-RP and high-iESR calls) are analysis outputs, not
measurements, and are not in the raw mirror; the raw reads (SRA) are not loaded.

RAW MIRROR. ``$DATA_ROOT/torchcell-raw/gaschSinglecellRNASequencing2017/``: the one
GEO supplementary file, fetched from the GEO FTP series directory on 2026-11-30, and
S1 Table (``pbio.2004050.s001.xlsx``), fetched from the PMC Article Datasets bucket
(``PMC5746276.1``) on 2026-12-07 with the same bytes as the library mirror's
``si/si1.xlsx``.
"""

from __future__ import annotations

import gzip
import json
import logging
import os
import os.path as osp
from collections import Counter
from decimal import Decimal
from pathlib import Path
from typing import Any

import openpyxl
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
from torchcell.datamodels.media import YPD_LIQUID, restated
from torchcell.datamodels.schema import (
    Concentration,
    ConcentrationUnit,
    CultureEnvironment,
    EukaryoticStrainBackground,
    Experiment,
    ExperimentReference,
    FullLengthSingleCellExpressionExperiment,
    FullLengthSingleCellExpressionExperimentReference,
    FullLengthSingleCellExpressionPhenotype,
    Genotype,
    Media,
    PreCulture,
    PreCultureSource,
    Publication,
    ReadCountNormalization,
    SmallMoleculePerturbation,
    StrainReferenceGenome,
    Temperature,
)
from torchcell.datamodels.strain_background import (
    BRACHMANN_1998,
    pending_source_review,
    standard_background,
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

logging.basicConfig(level=logging.INFO)
log = logging.getLogger(__name__)

# --------------------------------------------------------------------------- #
# Provenance anchors
# --------------------------------------------------------------------------- #
CITATION_KEY = "gaschSinglecellRNASequencing2017"
PAPER_DOI = "10.1371/journal.pbio.2004050"
PAPER_TITLE = (
    "Single-cell RNA sequencing reveals intrinsic and extrinsic regulatory "
    "heterogeneity in yeast responding to stress"
)
GEO_ACCESSION = "GSE102475"
RAW_DIR_REL = f"torchcell-raw/{CITATION_KEY}"
DATASET_NAME = "single_cell_nacl_gasch2017"

#: Library-mirror artifact every quote below is read from (sha256 of the bytes).
PAPER_MD = "paper.md"
PAPER_MD_SHA256 = "87fc596edb716ababeb718888398642ae660572b0aa3292668aa3fa745553650"

#: The one raw-mirror file (path relative to the mirror) and its sha256 pin.
MATRIX_NAME = "GSE102475_GASCH_NaCl-scRNAseq_NormData.txt.gz"
MATRIX_REL = f"data/{MATRIX_NAME}"
MATRIX_SHA256 = "7959f3fcebd73c2bc390a31f973891097e8273117d27082119a532891302c05d"
MATRIX_URL = (
    "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE102nnn/GSE102475/suppl/" + MATRIX_NAME
)
#: S1 Table ("Statistics on sequencing features"), one row per released cell; the
#: loader stores its genes-detected column (``n_genes_detected``).
S1_NAME = "pbio.2004050.s001.xlsx"
S1_REL = f"data/{S1_NAME}"
S1_SHA256 = "6e4ffdee5946a096391d348941b73708ca624f8c7ef5e24c5d898ad8bbc829ba"
S1_URL = "https://pmc-oa-opendata.s3.amazonaws.com/PMC5746276.1/" + S1_NAME
RAW_FILES: dict[str, str] = {MATRIX_NAME: MATRIX_SHA256, S1_NAME: S1_SHA256}
RAW_RELPATHS: dict[str, str] = {MATRIX_NAME: MATRIX_REL, S1_NAME: S1_REL}
#: S1 Table's header, verbatim; columns after these are empty in the release.
S1_HEADER: tuple[str, ...] = (
    "Cell Name",
    "Total # reads",
    "Total # reads after collapsing reads to a single count ('de-duplicating')",
    "% reads removed by de-duplicating",
    "% de-duplicated reads that mapped",
    "% de-duplicated reads maping to rDNA (from NTS1 to RDN5)",
    "# genes covered by at least 5 de-duplicated reads",
    "# genes covered by at least 50 de-duplicated reads",
)
#: The S1 column the paper calls the mRNAs each transcriptome encompassed.
S1_GENES_DETECTED_COLUMN = "# genes covered by at least 5 de-duplicated reads"

#: The release as counted on the pinned bytes
#: (``experiments/database/scripts/gasch2017_release_inventory.py``).
N_RELEASED_ROWS = 6789
N_GENE_FEATURES = 6697
N_SPIKE_IN_FEATURES = 92
N_CELLS = 163
N_MATRIX_VALUES = 1106607
N_ZERO_VALUES = 681862
#: Rows whose id starts with this prefix are the ERCC spike-in controls.
SPIKE_IN_PREFIX = "ERCC-"
#: The header's first cell, above the feature ids.
FEATURE_COLUMN = "gene"
#: The strain token every released column name starts with.
STRAIN = "BY4741"
#: The release's condition tokens (second ``_`` field of a column name), in the order
#: the culture was sampled, and the cells the paper counts in each.
UNSTRESSED = "Unstressed"
STRESSED = "Stressed"
CONDITIONS: tuple[str, ...] = (UNSTRESSED, STRESSED)
PAPER_CELLS: dict[str, int] = {UNSTRESSED: 83, STRESSED: 80}

GROWTH_TEMP_C = 30.0
NACL_MOLAR = 0.7
STRESS_HOURS = 0.5


def _sv(
    value: object, quote: str, *, page: str | None = None, note: str | None = None
) -> SourcedValue:
    """A SourcedValue pinned to the mirrored Gasch 2017 paper OCR (quote + sha256)."""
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
BACKGROUND_QUOTE = "All experiments were done in the BY4741 background."
GROWTH_QUOTE = (
    "Unless noted, cells were grown in rich YPD medium in batch culture at "
    "$3 0 ~ ^ { \\circ } \\mathrm { C }$ for at least seven generations to mid-log "
    "phase, at which point an aliquot was removed to serve as the unstressed sample."
)
STRESS_QUOTE = (
    "NaCl was added to a final concentration of $0 . 7 { } \\mathrm { M }$ in the "
    "remaining culture and cells were grown for $3 0 \\mathrm { { m i n } }$ ."
)
HARVEST_QUOTE = (
    "Unless otherwise noted for specific applications, cells were collected by brief "
    "centrifugation, decanted, and flash frozen in liquid nitrogen."
)
PLATFORM_QUOTE = (
    "We used the Fluidigm C1 system to perform scRNA-seq on actively growing yeast "
    "cells collected from rich medium"
)
CELLS_QUOTE = (
    "We performed two C1 chip runs for each of the unstressed and stressed cultures "
    "and selected 85 and 81 captured single-cells, respectively; 83 and 80 yielded "
    "successful libraries (see Methods)."
)
CDNA_QUOTE = (
    "Spheroplasts were lysed in the Fluidigm instrument and cDNA was generated using "
    "Clontech reagents for Fluidigm C1 based on the single-cell RNA-seq protocol"
)
SPIKE_IN_QUOTE = "ERCC spike-in sequences (mix A) were added at"
LIBRARY_QUOTE = (
    "Diluted cDNA served as the template for Nextera XT library generation following "
    "manufacturer protocol (Illumina catalog number FC-131-1096) with some "
    "modifications."
)
SEQUENCING_QUOTE = (
    "One hundred ng of each pool was combined and sequenced in one run on three lanes "
    "of an Illumina HiSeq-2500 1T v4 sequencer for 150-bp paired-end sequencing."
)
ALIGNMENT_QUOTE = (
    "Paired-end reads were mapped to the S288c S. cerevisiae genome R64-2-1 [42,109] "
    "with ERCC spike-in sequences added using BWA mem Version: 0.7.12-r1039 and "
    "default parameters [109]."
)
COUNT_QUOTE = (
    "Paired-end fragments were deduplicated using the RemoveDuplicate function in "
    "Picardtools, and read counts mapped to genes were extracted using FeatureCounts "
    "Version 1.5.0."
)
CELL_FILTER_QUOTE = (
    "Sequenced wells were removed from the analysis if they had $< 1 , 0 0 0$ total "
    "mapped reads or if the proportion of ERCC spike-ins to total-mapped reads was "
    "$> 0 . 2$ [110]."
)
NORMALIZATION_QUOTE = (
    "Data were normalized by SCNorm [111] in R version 3.3.1; ERCC spike-in samples "
    "were not used in the normalization."
)
CENTERING_QUOTE = (
    "Normalized read counts for each gene were logged and then centered by "
    "subtracting the mean $\\log _ { 2 }$ (read counts) for that gene across all "
    "cells in the analysis."
)
RELEASE_QUOTE = (
    "All data are available in the NIH GEO database under access number GSE102475."
)
REFERENCE_QUOTE = (
    "comparing the set of mean-centered $\\log _ { 2 }$ (read count) values in that "
    "cell to the combined set of mean-centered $\\log _ { 2 }$ (read count) values "
    "for all other unstressed (or stressed) cells"
)
GENES_DETECTED_QUOTE = (
    "Each transcriptome encompassed 735–5,437 mRNAs (median $= 2 , 3 5 1$ ), "
    "with a total of 5,667 out of the 5,888 yeast transcripts [42] covered by at "
    "least 5 reads in $\\geq 5 \\%$ of cells (S1 Table)."
)

#: Every paper quote the loader relies on; the verifier and the tests re-read each one
#: in the pinned OCR.
PAPER_QUOTES: tuple[str, ...] = (
    BACKGROUND_QUOTE,
    GROWTH_QUOTE,
    STRESS_QUOTE,
    HARVEST_QUOTE,
    PLATFORM_QUOTE,
    CELLS_QUOTE,
    CDNA_QUOTE,
    SPIKE_IN_QUOTE,
    LIBRARY_QUOTE,
    SEQUENCING_QUOTE,
    ALIGNMENT_QUOTE,
    COUNT_QUOTE,
    CELL_FILTER_QUOTE,
    NORMALIZATION_QUOTE,
    CENTERING_QUOTE,
    RELEASE_QUOTE,
    REFERENCE_QUOTE,
    GENES_DETECTED_QUOTE,
)

_METHODS_STRAINS = "Methods, 'Strains and growth conditions'"
_METHODS_LIBRARY = "Methods, 'Single-cell sorting, library preparation, and sequencing'"

#: Every value of the records that is not a released column, with its quote.
SOURCED: dict[str, SourcedValue] = {
    "background": _sv(STRAIN, BACKGROUND_QUOTE, page=_METHODS_STRAINS),
    "medium": _sv(
        "YPD, liquid batch culture, mid-log phase",
        GROWTH_QUOTE,
        page=_METHODS_STRAINS,
        note="the paper names rich YPD and prints no recipe; the composition on the "
        "record is the library YPD_LIQUID object's",
    ),
    "temperature_c": _sv(GROWTH_TEMP_C, GROWTH_QUOTE, page=_METHODS_STRAINS),
    "pre_culture": _sv(
        "YPD batch culture at 30 C, at least seven generations to mid-log phase",
        GROWTH_QUOTE,
        page=_METHODS_STRAINS,
        note="'at least seven generations' is a lower bound, so generations is left "
        "unset rather than stored as 7",
    ),
    "nacl_molar": _sv(NACL_MOLAR, STRESS_QUOTE, page=_METHODS_STRAINS),
    "stress_hours": _sv(
        STRESS_HOURS, STRESS_QUOTE, page=_METHODS_STRAINS, note="30 min is 0.5 h"
    ),
    "harvest": _sv(
        "flash frozen in liquid nitrogen", HARVEST_QUOTE, page=_METHODS_STRAINS
    ),
    "platform": _sv("Fluidigm C1", PLATFORM_QUOTE, page="Results, first paragraph"),
    "cells_per_culture": _sv(
        dict(PAPER_CELLS),
        CELLS_QUOTE,
        page="Results, first paragraph",
        note="83 unstressed and 80 stressed libraries, the release's column counts",
    ),
    "cdna": _sv(
        "full-length cDNA from Clontech reagents for the Fluidigm C1",
        CDNA_QUOTE,
        page=_METHODS_LIBRARY,
    ),
    "spike_in": _sv("ERCC mix A", SPIKE_IN_QUOTE, page=_METHODS_LIBRARY),
    "library": _sv("Nextera XT", LIBRARY_QUOTE, page=_METHODS_LIBRARY),
    "sequencing": _sv(
        "Illumina HiSeq 2500, 150-bp paired-end",
        SEQUENCING_QUOTE,
        page=_METHODS_LIBRARY,
    ),
    "alignment_reference": _sv(
        "S288C R64-2-1 plus ERCC sequences, BWA mem",
        ALIGNMENT_QUOTE,
        page=_METHODS_LIBRARY,
        note="the feature ids of the release are this annotation's; they are stored "
        "as released and never resolved against another annotation",
    ),
    "counting": _sv(
        "duplicate fragments removed (Picard), reads per gene by featureCounts 1.5.0",
        COUNT_QUOTE,
        page=_METHODS_LIBRARY,
    ),
    "cell_filter": _sv(
        "wells with < 1,000 mapped reads or an ERCC share > 0.2 removed by the authors",
        CELL_FILTER_QUOTE,
        page=_METHODS_LIBRARY,
        note="the authors' own exclusion, made before the release; the release "
        "carries only the retained cells",
    ),
    "normalization": _sv(
        ReadCountNormalization.scnorm.value,
        NORMALIZATION_QUOTE,
        page=_METHODS_LIBRARY,
        note="the ERCC rows are released in the same normalized matrix although they "
        "were not used to fit the normalization",
    ),
    "not_centered": _sv(
        "released values are normalized counts, before logging and centering",
        CENTERING_QUOTE,
        page=_METHODS_LIBRARY,
        note="measured on the release: every value is non-negative and 681,862 are "
        "exactly 0, which a mean-centered log2 value could not be",
    ),
    "release": _sv(GEO_ACCESSION, RELEASE_QUOTE, page=_METHODS_LIBRARY),
    "reference_population": _sv(
        "a cell is compared with the other cells of its own culture",
        REFERENCE_QUOTE,
        page="Methods, 'Statistical analysis of differential expression'",
    ),
    "genes_detected": _sv(
        S1_GENES_DETECTED_COLUMN,
        GENES_DETECTED_QUOTE,
        page="Results, first paragraph",
        note="the S1 Table column of this name spans 735 to 5,437 with median 2,351 "
        "over the 163 cells, the paper's per-transcriptome count, so it is each "
        "cell's n_genes_detected; the references pool cells and carry none",
    ),
}

GASCH_YPD: Media = restated(YPD_LIQUID, SOURCED["medium"])
"""Liquid YPD the culture grew in: library ``YPD_LIQUID`` plus the paper's growth
sentence. Same ``media_identity`` as ``YPD_LIQUID``."""

_BY4741_NOTE = (
    "the paper names the BY4741 background and states no genotype; the standard "
    "BY4741 genotype (MATa his3Δ1 leu2Δ0 met15Δ0 ura3Δ0) is Brachmann 1998, which is "
    "not mirrored"
)


# --------------------------------------------------------------------------- #
# Strain background
# --------------------------------------------------------------------------- #
def by4741_background() -> EukaryoticStrainBackground:
    """BY4741, named by the Methods; mating type and alleles pending Brachmann 1998."""
    alleles = standard_background(
        STRAIN, resolve_with=BRACHMANN_1998, note=_BY4741_NOTE
    ).alleles
    return EukaryoticStrainBackground(
        reference_strain="S288C",
        assembly_set=SGD_S288C_R64,
        name=STRAIN,
        parents=None,
        construction=None,
        mating_type=None,
        ploidy="haploid",
        alleles=alleles,
        provenance=[SOURCED["background"]],
        provenance_gaps=[
            pending_source_review("mating_type", BRACHMANN_1998, _BY4741_NOTE),
            pending_source_review("parents", BRACHMANN_1998, _BY4741_NOTE),
            pending_source_review("construction", BRACHMANN_1998, _BY4741_NOTE),
        ],
    )


def reference_genome() -> StrainReferenceGenome:
    """The haploid BY4741 background on the S288C R64 coordinate system."""
    return StrainReferenceGenome(
        species="Saccharomyces cerevisiae",
        strain=STRAIN,
        ploidy="haploid",
        background=by4741_background(),
        assembly_set=SGD_S288C_R64,
        assembly_accession=SGD_S288C_R64_GENBANK_ACCESSION,
    )


# --------------------------------------------------------------------------- #
# Environments
# --------------------------------------------------------------------------- #
class UnknownConditionError(ValueError):
    """A released column names a condition other than Unstressed or Stressed."""


#: The oxygen regime is a typed gap: the Methods state none for the scRNA-seq culture
#: (#1045). Built at import, like ``SOURCED``, so it pins the paper bytes read then.
AEROBICITY_GAP = ProvenanceGap(
    field="aerobicity",
    reason=ProvenanceGapReason.not_reported_by_primary,
    looked_in=Provenance(
        source_uri=PAPER_MD,
        citation_key=CITATION_KEY,
        sha256=PAPER_MD_SHA256,
        page=_METHODS_STRAINS,
    ),
    note="the Methods state 'rich YPD medium in batch culture' at 30 C and no vessel, "
    "agitation or oxygen regime for the scRNA-seq culture; 'with shaking' is stated "
    "only for the microscopy strains AGY1328 and AGY1331, so the regime is not guessed",
)


#: The raw read counts are a typed gap: the paper counts reads per gene with
#: featureCounts and the GEO series carries the SCnorm-normalized matrix alone.
READ_COUNT_GAP = ProvenanceGap(
    field="read_count",
    reason=ProvenanceGapReason.not_released_by_primary,
    looked_in=Provenance(
        source_uri=MATRIX_REL, citation_key=CITATION_KEY, sha256=MATRIX_SHA256
    ),
    note="GEO GSE102475 has one supplementary file, the SCnorm-normalized matrix "
    "(GSE102475_GASCH_NaCl-scRNAseq_NormData.txt.gz); the featureCounts integer "
    "counts it was normalized from are not released, and recounting the SRA reads "
    "would be a reanalysis, not the release",
)


def nacl_perturbation() -> SmallMoleculePerturbation:
    """0.7 M sodium chloride, added to the mid-log culture."""
    return SmallMoleculePerturbation(
        description="sodium chloride added to the mid-log YPD culture to a final "
        "concentration of 0.7 M, 30 min before harvest",
        compound=resolved_compound("sodium chloride"),
        concentration=Concentration(value=NACL_MOLAR, unit=ConcentrationUnit.molar),
    )


def pre_culture() -> PreCulture:
    """The mid-log YPD culture the NaCl was added to."""
    return PreCulture(
        source=PreCultureSource.log_phase_culture,
        medium=GASCH_YPD,
        provenance=[SOURCED["pre_culture"]],
    )


def condition_environment(condition: str) -> CultureEnvironment:
    """The culture a cell was taken from: YPD at 30 C, with 0.7 M NaCl for 0.5 h or not."""
    if condition == UNSTRESSED:
        return CultureEnvironment(
            media=GASCH_YPD,
            temperature=Temperature(value=GROWTH_TEMP_C),
            aerobicity=None,
            provenance_gaps=[AEROBICITY_GAP],
        )
    if condition == STRESSED:
        return CultureEnvironment(
            media=GASCH_YPD,
            temperature=Temperature(value=GROWTH_TEMP_C),
            perturbations=[nacl_perturbation()],
            aerobicity=None,
            duration_hours=STRESS_HOURS,
            pre_culture=pre_culture(),
            provenance_gaps=[AEROBICITY_GAP],
        )
    raise UnknownConditionError(
        f"condition {condition!r} is neither of the release's {list(CONDITIONS)}"
    )


# --------------------------------------------------------------------------- #
# The release
# --------------------------------------------------------------------------- #
class ReleaseShapeError(ValueError):
    """The matrix is not the shape, vocabulary or value range the loader pins."""


class Release(BaseModel):
    """The released matrix as its strings: nothing parsed away, nothing reordered.

    ``values[i][j]`` is the released string of feature ``feature_ids[i]`` in cell
    ``cell_ids[j]``. Strings are kept so a sum over cells is exact decimal arithmetic.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    cell_ids: tuple[str, ...]
    feature_ids: tuple[str, ...]
    values: tuple[tuple[str, ...], ...]

    @property
    def gene_rows(self) -> list[int]:
        """Row indices of the yeast features, in release order."""
        return [
            i
            for i, feature in enumerate(self.feature_ids)
            if not feature.startswith(SPIKE_IN_PREFIX)
        ]

    @property
    def spike_in_rows(self) -> list[int]:
        """Row indices of the ERCC spike-in features, in release order."""
        return [
            i
            for i, feature in enumerate(self.feature_ids)
            if feature.startswith(SPIKE_IN_PREFIX)
        ]

    def columns_of(self, condition: str) -> list[int]:
        """Column indices of one condition's cells, in release order."""
        return [
            j
            for j, cell in enumerate(self.cell_ids)
            if cell_condition(cell) == condition
        ]


def cell_condition(cell_id: str) -> str:
    """The condition token of a released column name (``BY4741_<condition>_...``)."""
    fields = cell_id.split("_")
    if len(fields) < 3 or fields[0] != STRAIN:
        raise ReleaseShapeError(
            f"column {cell_id!r} is not a {STRAIN}_<condition> name"
        )
    if fields[1] not in CONDITIONS:
        raise UnknownConditionError(
            f"column {cell_id!r} names condition {fields[1]!r}, not one of "
            f"{list(CONDITIONS)}"
        )
    return fields[1]


def read_release(path: str | Path) -> Release:
    """Read the gzipped matrix and check it is the pinned release's shape.

    Raises ``ReleaseShapeError`` on a ragged row, a repeated feature or cell, a value
    that is not a non-negative decimal, or a count that differs from the pinned
    inventory. Nothing is dropped: a shape the loader does not expect stops the build.
    """
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        lines = handle.read().splitlines()
    header = lines[0].split("\t")
    if header[0] != FEATURE_COLUMN:
        raise ReleaseShapeError(f"first header cell is {header[0]!r}, not 'gene'")
    cell_ids = tuple(header[1:])
    feature_ids: list[str] = []
    values: list[tuple[str, ...]] = []
    for number, line in enumerate(lines[1:], start=2):
        cells = line.split("\t")
        if len(cells) != len(header):
            raise ReleaseShapeError(
                f"line {number} has {len(cells)} cells, the header {len(header)}"
            )
        for value in cells[1:]:
            if not value.replace(".", "", 1).isdigit():
                raise ReleaseShapeError(
                    f"line {number}: {value!r} is not a non-negative decimal"
                )
        feature_ids.append(cells[0])
        values.append(tuple(cells[1:]))
    release = Release(
        cell_ids=cell_ids, feature_ids=tuple(feature_ids), values=tuple(values)
    )
    if len(set(cell_ids)) != len(cell_ids):
        raise ReleaseShapeError("a cell column name repeats")
    if len(set(feature_ids)) != len(feature_ids):
        raise ReleaseShapeError("a feature id repeats")
    observed = {
        "rows": len(feature_ids),
        "gene_features": len(release.gene_rows),
        "spike_in_features": len(release.spike_in_rows),
        "cells": len(cell_ids),
        **{c: len(release.columns_of(c)) for c in CONDITIONS},
    }
    expected = {
        "rows": N_RELEASED_ROWS,
        "gene_features": N_GENE_FEATURES,
        "spike_in_features": N_SPIKE_IN_FEATURES,
        "cells": N_CELLS,
        **PAPER_CELLS,
    }
    if observed != expected:
        raise ReleaseShapeError(f"release counts {observed}, expected {expected}")
    return release


def read_genes_detected(path: str | Path, release: Release) -> dict[str, int]:
    """S1 Table's genes-detected count per cell, keyed by the released cell name.

    Raises ``ReleaseShapeError`` unless the header is ``S1_HEADER``, every row names a
    cell once with an integer count, and the names are exactly the matrix's columns.
    """
    workbook = openpyxl.load_workbook(path, read_only=True, data_only=True)
    rows = list(workbook.worksheets[0].iter_rows(values_only=True))
    workbook.close()
    header = rows[0]
    width = len(S1_HEADER)
    if tuple(header[:width]) != S1_HEADER or any(h is not None for h in header[width:]):
        raise ReleaseShapeError(f"S1 Table header is {header!r}, not {S1_HEADER!r}")
    column = S1_HEADER.index(S1_GENES_DETECTED_COLUMN)
    counts: dict[str, int] = {}
    for number, row in enumerate(rows[1:], start=2):
        cell, value = row[0], row[column]
        if not isinstance(cell, str) or isinstance(value, bool):
            raise ReleaseShapeError(f"S1 Table row {number} is {row!r}")
        if not isinstance(value, int) or value < 0:
            raise ReleaseShapeError(
                f"S1 Table row {number}: {value!r} is not a non-negative integer"
            )
        if cell in counts:
            raise ReleaseShapeError(f"S1 Table names cell {cell!r} twice")
        counts[cell] = value
    if set(counts) != set(release.cell_ids):
        raise ReleaseShapeError(
            f"S1 Table cells differ from the matrix columns: "
            f"{sorted(set(counts) ^ set(release.cell_ids))[:5]}"
        )
    return counts


def _pooled_value(strings: list[str]) -> float:
    """The exact decimal sum of released value strings, as a float."""
    return float(sum((Decimal(s) for s in strings), Decimal(0)))


def pooled_phenotype(
    release: Release, columns: list[int], n_genes_detected: int | None = None
) -> FullLengthSingleCellExpressionPhenotype:
    """The phenotype of the listed cell columns, each feature summed over them.

    One column gives a single cell's released values unchanged; several give the pool
    the references state. ``n_genes_detected`` is a single cell's S1 Table count; the
    release states none for a pool.
    """
    if not columns:
        raise ReleaseShapeError("a phenotype needs at least one cell column")
    if n_genes_detected is not None and len(columns) != 1:
        raise ReleaseShapeError("S1 Table states genes detected per cell, not per pool")

    def summed(rows: list[int]) -> dict[str, float]:
        return {
            release.feature_ids[i]: _pooled_value(
                [release.values[i][j] for j in columns]
            )
            for i in rows
        }

    return FullLengthSingleCellExpressionPhenotype(
        read_count=None,
        provenance_gaps=[READ_COUNT_GAP],
        normalized_read_count=summed(release.gene_rows),
        spike_in_normalized_read_count=summed(release.spike_in_rows),
        n_cells=len(columns),
        cell_ids=[release.cell_ids[j] for j in columns],
        normalization=ReadCountNormalization.scnorm,
        n_genes_detected=n_genes_detected,
    )


def cell_phenotype(
    release: Release, column: int, genes_detected: dict[str, int]
) -> FullLengthSingleCellExpressionPhenotype:
    """One released cell column, with its S1 Table genes-detected count."""
    return pooled_phenotype(release, [column], genes_detected[release.cell_ids[column]])


def publication() -> Publication:
    """The PLoS Biology paper."""
    return Publication(doi=PAPER_DOI, doi_url=f"https://doi.org/{PAPER_DOI}")


class ReleaseLedger(BaseModel):
    """Every released row, cell and value accounted for
    (``preprocess/release_ledger.json``).
    """

    model_config = ConfigDict(extra="forbid")

    matrix_sha256: str
    n_rows_released: int
    n_gene_features: int
    n_spike_in_features: int
    n_cells_released: int
    n_values_released: int
    n_zero_values_released: int
    n_records: int
    n_references: int
    n_values_stored: int
    n_zero_values_stored: int
    n_s1_rows_released: int
    n_genes_detected_stored: int
    cells_per_condition: dict[str, int]
    paper_cells_per_condition: dict[str, int]
    n_features_zero_in_every_cell: int
    refused: dict[str, int]

    @model_validator(mode="after")
    def _accounted(self) -> ReleaseLedger:
        if self.n_records + sum(self.refused.values()) != self.n_cells_released:
            raise ValueError("records + refused cells must equal released cells")
        if self.n_gene_features + self.n_spike_in_features != self.n_rows_released:
            raise ValueError("gene + spike-in features must equal released rows")
        if self.n_values_released != self.n_rows_released * self.n_cells_released:
            raise ValueError("released values must equal rows x cells")
        if self.n_values_stored != self.n_values_released:
            raise ValueError("stored values must equal released values")
        if self.n_zero_values_stored != self.n_zero_values_released:
            raise ValueError("stored zeros must equal released zeros")
        if (
            not self.n_genes_detected_stored
            == self.n_s1_rows_released
            == self.n_records
        ):
            raise ValueError(
                "every record must store its S1 Table genes-detected count"
            )
        if self.cells_per_condition != self.paper_cells_per_condition:
            raise ValueError("the release's cells per culture are not the paper's")
        return self


# --------------------------------------------------------------------------- #
# Raw mirror
# --------------------------------------------------------------------------- #
def _data_root() -> str:
    from dotenv import load_dotenv

    load_dotenv()
    return os.environ["DATA_ROOT"]


def raw_mirror_dir(data_root: str | None = None) -> Path:
    """``$DATA_ROOT/torchcell-raw/gaschSinglecellRNASequencing2017``."""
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
class SingleCellNaClGasch2017Dataset(ExperimentDataset):
    """Gasch 2017: one record per released single cell, 163 records."""

    organism = Organism.scerevisiae
    #: Every cell is the unperturbed BY4741 background, so the gene set is empty.
    has_gene_perturbations = False

    def __init__(
        self,
        root: str = f"data/torchcell/{DATASET_NAME}",
        io_workers: int = 0,
        transform: Any | None = None,
        pre_transform: Any | None = None,
        **kwargs: Any,
    ) -> None:
        """Build or load the store; no genome is needed, ids are stored as released."""
        super().__init__(root, io_workers, transform, pre_transform, **kwargs)

    @property
    def experiment_class(self) -> type[Experiment]:
        """Experiment schema class produced by this dataset."""
        return FullLengthSingleCellExpressionExperiment

    @property
    def reference_class(self) -> type[ExperimentReference]:
        """Experiment-reference schema class produced by this dataset."""
        return FullLengthSingleCellExpressionExperimentReference

    @property
    def raw_file_names(self) -> list[str]:
        """The raw-mirror files the build reads: the matrix and S1 Table."""
        return list(RAW_FILES)

    def download(self) -> None:
        """Link the mirror files, each checked against its pin and the manifest."""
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
        log.info("Gasch 2017 raw files linked into %s (sha256 verified)", self.raw_dir)

    @post_process
    def process(self) -> None:
        """Build the 163 single-cell records and the two culture references."""
        verify_raw_files(self.raw_dir, RAW_FILES)
        os.makedirs(self.preprocess_dir, exist_ok=True)
        release = read_release(osp.join(self.raw_dir, MATRIX_NAME))
        genes_detected = read_genes_detected(osp.join(self.raw_dir, S1_NAME), release)

        genome_reference = reference_genome()
        environments = {c: condition_environment(c) for c in CONDITIONS}
        references = {
            condition: FullLengthSingleCellExpressionExperimentReference(
                dataset_name=self.name,
                genome_reference=genome_reference,
                environment_reference=environments[condition],
                phenotype_reference=pooled_phenotype(
                    release, release.columns_of(condition)
                ),
            )
            for condition in CONDITIONS
        }

        pub = publication()
        rows: list[dict[str, str]] = []
        n_values = 0
        n_zero = 0
        n_genes_detected = 0
        env, interned_env = self._open_write_lmdb(osp.join(self.processed_dir, "lmdb"))
        idx = 0
        with env.begin(write=True) as txn, interned_env.begin(write=True) as itxn:
            for column, cell_id in enumerate(release.cell_ids):
                condition = cell_condition(cell_id)
                phenotype = cell_phenotype(release, column, genes_detected)
                stored = [
                    *(phenotype.normalized_read_count or {}).values(),
                    *(phenotype.spike_in_normalized_read_count or {}).values(),
                ]
                n_values += len(stored)
                n_zero += sum(value == 0 for value in stored)
                n_genes_detected += phenotype.n_genes_detected is not None
                experiment = FullLengthSingleCellExpressionExperiment(
                    dataset_name=self.name,
                    genotype=Genotype(perturbations=[]),
                    environment=environments[condition],
                    phenotype=phenotype,
                )
                txn.put(
                    f"{idx}".encode(),
                    self._intern_record(experiment, references[condition], pub, itxn),
                )
                rows.append({"cell_id": cell_id, "condition": condition})
                idx += 1
        env.close()
        interned_env.close()
        pd.DataFrame(rows).to_csv(
            osp.join(self.preprocess_dir, "data.csv"), index=False
        )
        self._write_ledger(
            release,
            idx,
            len(references),
            n_values,
            n_zero,
            len(genes_detected),
            n_genes_detected,
        )
        log.info("Wrote %d Gasch 2017 single-cell records", idx)

    def _write_ledger(
        self,
        release: Release,
        n_records: int,
        n_references: int,
        n_values: int,
        n_zero: int,
        n_s1_rows: int,
        n_genes_detected: int,
    ) -> None:
        flat = [value for row in release.values for value in row]
        ledger = ReleaseLedger(
            matrix_sha256=MATRIX_SHA256,
            n_rows_released=len(release.feature_ids),
            n_gene_features=len(release.gene_rows),
            n_spike_in_features=len(release.spike_in_rows),
            n_cells_released=len(release.cell_ids),
            n_values_released=len(flat),
            n_zero_values_released=sum(Decimal(value) == 0 for value in flat),
            n_records=n_records,
            n_references=n_references,
            n_values_stored=n_values,
            n_zero_values_stored=n_zero,
            n_s1_rows_released=n_s1_rows,
            n_genes_detected_stored=n_genes_detected,
            cells_per_condition=dict(
                Counter(cell_condition(cell) for cell in release.cell_ids)
            ),
            paper_cells_per_condition=dict(PAPER_CELLS),
            n_features_zero_in_every_cell=sum(
                all(Decimal(value) == 0 for value in row) for row in release.values
            ),
            refused={},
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
            "SingleCellNaClGasch2017Dataset builds its records in process()"
        )


def verify_build(dataset_root: str, data_root: str | None = None) -> Any:
    """L0-L4 report for a built store (``build_dataset_lmdb --verify`` calls this)."""
    from torchcell.verification import runners

    return runners.verify_full_length_single_cell_dataset(
        DATASET_NAME, data_root or _data_root(), abs_root=dataset_root
    )


def main() -> None:
    """Build/load the dataset and print one record's shape."""
    data_root = _data_root()
    dataset = SingleCellNaClGasch2017Dataset(
        root=osp.join(data_root, f"data/torchcell/{DATASET_NAME}")
    )
    print(f"len = {len(dataset)}")
    record = dataset[0]
    phenotype = record["experiment"]["phenotype"]
    print(phenotype["cell_ids"], len(phenotype["normalized_read_count"]))
    print(json.dumps(record["experiment"]["environment"], default=str)[:400])


if __name__ == "__main__":
    main()
