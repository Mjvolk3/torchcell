# torchcell/datasets/scerevisiae/gasch2001
# [[torchcell.datasets.scerevisiae.gasch2001]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/datasets/scerevisiae/gasch2001
# Test file: tests/torchcell/datasets/scerevisiae/test_gasch2001.py
"""Gasch 2001: expression responses to DNA damage in wild-type and Mec1-pathway mutants.

Gasch AP, Huang M, Metzner S, Botstein D, Elledge SJ, Brown PO. "Genomic expression
responses to DNA-damaging agents and the regulatory role of the yeast ATR homolog
Mec1p." Mol Biol Cell 12:2987 (2001), doi 10.1091/mbc.12.10.2987; citation key
``gaschGenomicExpressionResponses2001``.

RELEASE. The paper's "complete data set" on its Stanford supplement site, read from the
Internet Archive: ``DNAcomplete_dataset.cdt``, a Cluster table of 6,167 ORF rows
(``YORF``, ``NAME``, ``GWEIGHT``) by 52 array columns, 308,074 non-blank cells. The 12
unnamed columns between the groups are Cluster spacers (no header, no ``EWEIGHT``, 0 in
every row) and are not arrays. The site's download page (``data.shtml``) states what a
cell is: "normalized, background-corrected log2 values of the Red/Green ratio measured
on each microarray".

RECORD. One record per released array column, 52 in two stores. Nothing is dropped,
filtered or averaged; a blank cell is not a key, and a released ``0`` is stored as 0.

- ``MicroarrayRatioGasch2001Dataset`` (49 records, 289,972 values): the mRNA arrays, on
  the served ratio-only two-channel leaf ``MicroarrayExpressionRatioPhenotype``.
- ``GenomicDnaRatioGasch2001Dataset`` (3 records, 18,102 values): the three genomic DNA
  comparisons (mec1 twice, dun1 once, each against wild-type DNA), on
  ``MicroarrayGenomicDnaRatioPhenotype``. They are the same arrays hybridized with
  labeled genomic DNA, so the ratio is a DNA copy ratio and not an expression ratio.

KEYS (the data is the data). Every ratio is keyed by the released ``YORF`` cell
verbatim; no annotation is consulted. The ``NAME`` annotation column is written to
``preprocess/released_names.tsv`` and is not a record field.

COLUMNS VERSUS METHODS. A column label is the only per-array statement the release
makes; the strain genotypes, doses and channel assignments are in the paper. Each
record is built from the paper's Methods and Table 1, and its column label is kept
verbatim in ``preprocess/gasch2001_ledger.json``. Where they differ:

- The labels name strains ``DES460`` (wt), ``DES459`` (mec1), ``MHY1`` and ``MHY26``
  (dun1), ``MHY1`` (crt1) and ``CRY1`` (wild type); Table 1 names Y580, Y581, Y578,
  Y300 and Y577. Neither source maps one set of names to the other, and ``MHY1`` is
  labeled dun1 in the heat column and crt1 in the crt1 columns. The genotype follows
  the label's own genotype word and the one Table 1 row that carries that mutation.
- Table 1 lists two strains with no mutant allele, Y300 and Y580 (Y580 with the
  ``trp1::GAP-RNR1-TRP1`` integration that keeps a mec1 deletion alive). No source
  says which one a "wild type" column is, so a wild-type record asserts no edit.
- Column 4 of the wild-type MMS series is labeled ``0.2% MMS``; the other six and the
  Methods say 0.02%, and the Methods describe one culture sampled seven times. The
  record carries 0.02%.

GENOTYPE. Deletions are ``ReleasedIdentifierPerturbation`` under the gene symbol Table 1
writes, with its marker; the ``GAP-RNR1`` integration of the mec1 strain and the
``pTS3`` ROX1 plasmid are ``GeneAdditionPerturbation`` with a typed gap on the
construct placement. The mec1 strain also carries the duplicated chromosome IV the
paper reports for it, as a ``ChromosomeCopyChangeCallPerturbation``.

REFERENCE GENOME. The Elledge strains are W303 through Y300 (Hu 2001, mirrored: "All
strains used in this study are isogenic with the W303-derived Y300 strain"). W303's own
assembly is not a schema ``AssemblySet`` member, so those records carry a plain
``ReferenceGenome`` named ``W303`` pinned to the S288C release the array's ORF names
are written in (the Xiao 2014 form); the W303 marker alleles stay in the quoted Table 1
rows. The ROX1 strains (``MATa ura3-52 GAL2`` plus a plasmid) are DBY7286 derivatives,
S288C by the candidate gate's inferred placement, and pin the same release as ``S288C``.

REFERENCE CHANNEL. Cy5 is the sample and Cy3 the reference in every series the Methods
describe; ``reference_basis`` names the Cy3 material per series (the untreated culture
of the same strain, the 30 C sample, the wild type, the empty-vector strain). The
wild-type against wild-type control states no dye assignment. The reference record
carries the neutral 0 for every released ORF.

ENVIRONMENT. YPD at 30 C; the ionizing-radiation series (irradiated, mock and their
untreated reference) at "room temperature", a typed gap on ``temperature``. MMS is a
``SmallMoleculePerturbation`` at 0.02 percent (the paper states no w/v or v/v basis).
The gamma dose is a ``PhysicalExposurePerturbation``: 170 Gray is an absorbed dose,
which has no dose field, so it is in ``source_description`` and the exposure time is
a typed gap. ``duration_hours`` is the sampling time after the treatment. No oxygen
regime is stated (typed gap). ``n_replicates`` is a typed gap.
"""

from __future__ import annotations

import csv
import json
import logging
import os
import os.path as osp
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict
from tqdm import tqdm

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
    SGD_S288C_NAMESPACE,
    ChromosomeCopyChange,
    ChromosomeCopyChangeCallPerturbation,
    Concentration,
    ConcentrationUnit,
    Environment,
    EnvironmentPerturbationType,
    Experiment,
    ExperimentReference,
    GeneAdditionPerturbation,
    Genotype,
    Localization,
    Media,
    MediaComponent,
    MediaComponentRole,
    MicroarrayExpressionRatioExperiment,
    MicroarrayExpressionRatioExperimentReference,
    MicroarrayExpressionRatioPhenotype,
    MicroarrayGenomicDnaRatioExperiment,
    MicroarrayGenomicDnaRatioExperimentReference,
    MicroarrayGenomicDnaRatioPhenotype,
    PhysicalExposurePerturbation,
    PhysicalFactor,
    Publication,
    ReferenceGenome,
    ReleasedIdentifierPerturbation,
    ReleasedKind,
    SmallMoleculePerturbation,
    Temperature,
)
from torchcell.datasets.dataset_registry import register_dataset
from torchcell.literature.manifest import Manifest, sha256_file
from torchcell.sequence.genome.registry import (
    SGD_S288C_R64,
    SGD_S288C_R64_GENBANK_ACCESSION,
)
from torchcell.verification.levels import l0_structural, l1_count
from torchcell.verification.report import (
    Level,
    LevelResult,
    Provenance,
    VerificationReport,
)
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
CITATION_KEY = "gaschGenomicExpressionResponses2001"
DOI = "10.1091/mbc.12.10.2987"
RAW_DIR_REL = f"torchcell-raw/{CITATION_KEY}"
LIBRARY_REL = "torchcell-library"

PAPER_MD = "paper.md"
PAPER_MD_SHA256 = "4f2855c190ecbe3e439f7e3d42bf9d34702e9699997cfaf35797a980b198e06f"
OCR_METHOD = "MinerU OCR of the publisher PDF (torchcell-library mirror)"

#: Hu, Alcasabas and Elledge 2001, the mirrored paper that places Y300 on W303.
HU2001 = "huAsf1LinksRad532001"
HU2001_SHA256 = "788138436ce3dbb8a84567f719550797fabf88a9f1a5f4ec28a0491e5970e685"

CDT_NAME = "DNAcomplete_dataset.cdt"
CDT_REL = f"data/{CDT_NAME}"
CDT_SHA256 = "49678a53cfbfff5fdfd23fcba5d6bf159913c032db93ef7f4b0dae12de5d1315"
DATA_PAGE_NAME = "data.shtml"
DATA_PAGE_REL = f"data/{DATA_PAGE_NAME}"
DATA_PAGE_SHA256 = "b40b6e3a588e24cb87a30cee9b0b223a5ee8a32c5ac63e0eba31ca47ffb507b2"
RAW_PINS: dict[str, str] = {CDT_REL: CDT_SHA256, DATA_PAGE_REL: DATA_PAGE_SHA256}

#: The release is ASCII; latin-1 reads every byte without a decode error.
RAW_ENCODING = "latin-1"
LEADING_COLUMNS = ("YORF", "NAME", "GWEIGHT")
EWEIGHT_LABEL = "EWEIGHT"

#: Release shape, counted from the pinned file.
N_RELEASED_ORFS = 6167
N_RELEASED_ARRAYS = 52
N_SPACER_COLUMNS = 12
N_RELEASED_VALUES = 308_074
N_EXPRESSION_ARRAYS = 49
N_EXPRESSION_VALUES = 289_972
N_GENOMIC_DNA_ARRAYS = 3
N_GENOMIC_DNA_VALUES = 18_102

SPECIES = "Saccharomyces cerevisiae"
MEASUREMENT_TYPE = "scanalyze_normalized_background_corrected_log2_red_green_ratio"
ARRAY_PLATFORM = (
    "Stanford spotted yeast ORF microarray (PCR products of 6200 predicted ORFs)"
)
BASE_TEMPERATURE_C = 30.0
HEAT_TEMPERATURE_C = 37.0
LEDGER_NAME = "gasch2001_ledger.json"
RELEASED_NAMES_NAME = "released_names.tsv"

Analyte = Literal["mrna", "genomic_dna"]
Strain = Literal["wt", "mec1", "dun1", "crt1", "rox1"]
Treatment = Literal["mms", "gamma", "mock", "heat", "none", "galactose"]
Basis = Literal[
    "untreated_same_strain",
    "untreated_asynchronous",
    "same_culture_30c",
    "wt_separate_day",
    "wt_untreated_mms",
    "wt_untreated_ir",
    "wt",
    "empty_vector",
    "wt_genomic_dna",
]


# --------------------------------------------------------------------------- #
# Verbatim quotes
# --------------------------------------------------------------------------- #
def _paper(
    value: Any, quote: str, *, page: str, note: str | None = None
) -> SourcedValue:
    """Bind a value to a verbatim quote in the sha256-pinned paper OCR mirror."""
    return SourcedValue(
        value=value,
        quote=quote,
        note=note,
        provenance=Provenance(
            source_uri=PAPER_MD,
            citation_key=CITATION_KEY,
            sha256=PAPER_MD_SHA256,
            method=OCR_METHOD,
            page=page,
        ),
    )


_TABLE1 = "Table 1. Strains used in this study"
_DELTA_NOTE = (
    "the OCR text holds the control character U+0003 where the page prints a delta; "
    "the quote is the file's bytes"
)
_MMS = "MATERIALS AND METHODS: MMS Time Courses"
_IR = "MATERIALS AND METHODS: Ionizing Radiation Time Courses"
_HEAT = "MATERIALS AND METHODS: 37°C Heat Transfer"
_ROX1 = "MATERIALS AND METHODS: ROX1 Overexpression"
_STRAINS = "MATERIALS AND METHODS: Strain Comparisons Using Microarrays"
_ARRAYS = (
    "MATERIALS AND METHODS: Sample Collection, RNA Isolation, and Microarray Analysis"
)

SOURCED: dict[str, SourcedValue] = {
    "data_site": _paper(
        "http://www-genome.stanford.edu/mec1",
        "The complete data set as well as supplemental materials is available at "
        "http://www-genome.stanford.edu/mec1.",
        page="Abstract",
    ),
    "value": SourcedValue(
        value=MEASUREMENT_TYPE,
        quote="The data represent normalized, background-corrected log2 values\n"
        "of the Red/Green ratio measured on each microarray.",
        provenance=Provenance(
            source_uri=f"{RAW_DIR_REL}/{DATA_PAGE_REL}",
            citation_key=CITATION_KEY,
            sha256=DATA_PAGE_SHA256,
            method="the supplement site's download page, Internet Archive capture",
        ),
    ),
    "array": _paper(
        ARRAY_PLATFORM,
        "contained polymerase chain reactionamplified DNA fragments representing "
        "\x016200 predicted yeast open reading frames identified at the time of our "
        "analysis",
        page=_ARRAYS,
        note="the OCR text holds the control character U+0001 before 6200; the quote "
        "is the file's bytes",
    ),
    "y300": _paper(
        "Y300",
        "| Y300 | MATa can1-100, ade2-1, his3-11,15, leu2-3,12, trp1-1, ura3-1 | Zhou "
        "and Elledge, 1993 |",
        page=_TABLE1,
    ),
    "y580": _paper(
        "Y580",
        "| Y580 | MATa trp1::GAP-RNR1-TRP1, can1-100, ade2-1, his3-11,15, leu2-3,12, "
        "trp1-1, ura3-1 | Desany et al., 1998 |",
        page=_TABLE1,
    ),
    "y581": _paper(
        "Y581",
        "| Y581 | MATa mec1\x03::HIS3 trp1::GAP-RNR1-TRP1 can1-100, ade2-1, "
        "his3-11,15, leu2-3,12, trp1-1, ura3-1 | Desany et al., 1998 |",
        page=_TABLE1,
        note=_DELTA_NOTE,
    ),
    "y578": _paper(
        "Y578",
        "| Y578 | MATa dun1\x03::HIS3, can1-100, ade2-1, his3-11,15, leu2-3,12, "
        "trp1-1, ura3-1 | Desany et al., 1998 |",
        page=_TABLE1,
        note=_DELTA_NOTE,
    ),
    "y577": _paper(
        "Y577",
        "| Y577 | MATa can1-100, ade2-1, his3-11,15, leu2-3,12, trp1-1, ura3-1, "
        "crt1\x03::LEU2 | Huang et al., 1998 |",
        page=_TABLE1,
        note=_DELTA_NOTE,
    ),
    "dby9439": _paper(
        "DBY9439",
        "| DBY9439 | MATa ura3-52 GAL2 pRS416 | Gasch et al., 2000 |",
        page=_TABLE1,
    ),
    "dby9518": _paper(
        "DBY9518", "| DBY9518 | MATa ura3-52 GAL2 pTS3 | Tae Bum Shin |", page=_TABLE1
    ),
    "w303": SourcedValue(
        value="W303",
        quote="All strains used in this study are isogenic with the W303-derived Y300 "
        "strain (Zhou and Elledge 1993)",
        note="the Elledge-lab paper that states Y300's lineage; Gasch 2001 names Y300 "
        "and its derivatives and never writes W303",
        provenance=Provenance(
            source_uri=PAPER_MD,
            citation_key=HU2001,
            sha256=HU2001_SHA256,
            method="MinerU OCR of the publisher PDF (torchcell-library mirror)",
        ),
    ),
    "chromosome_iv": _paper(
        "chromosome IV duplicated in the mec1 strain",
        "Microarray analysis comparing genomic DNA in the mutant and MEC1 cells "
        "revealed that chromosome IV was duplicated in the mec1 strain (see Web "
        "supplement Figure ii).",
        page="RESULTS",
    ),
    "ypd_growth": _paper(
        "YPD, 30 C",
        "YPD was inoculated with overnight cultures of either wild-type or mec1 cells, "
        "and grown at 30°C",
        page=_MMS,
    ),
    "mms_dose": _paper(
        0.02,
        "To the remainder of each culture, 0.02% MMS (Sigma, St. Louis, MO) was added "
        "and the culture growth was resumed.",
        page=_MMS,
        note="percent, no w/v or v/v basis stated",
    ),
    "mms_times": _paper(
        (5, 15, 30, 45, 60, 90, 120),
        "Cells were collected for FACS and microarray analysis at 5, 15, 30, 45, 60, "
        "90, and 120 min.",
        page=_MMS,
    ),
    "mms_dun1": _paper(
        (30, 90, 120),
        "A similar time course was performed for dun1 cells, except that samples were "
        "collected at 30, 90, and 120 min for microarray analysis.",
        page=_MMS,
    ),
    "mms_reference": _paper(
        "untreated culture of the same strain (Cy3)",
        "mRNA isolated from each time point sample was used to generate a cDNA probe "
        "labeled with Cy5-dUTP, and mRNA from the untreated reference sample was used "
        "to prepare probe labeled with Cy3-dUTP.",
        page=_MMS,
    ),
    "ir_temperature": _paper(
        "room temperature",
        "All the ionizing radiation experiments were done at room temperature to "
        "minimize temperature fluctuation during gamma irradiation.",
        page=_IR,
    ),
    "ir_dose": _paper(
        170.0,
        "Cells were irradiated with 170 Gray and subsequently resuspended in fresh YPD "
        "at the original culture volume.",
        page=_IR,
        note="Gray, an absorbed dose",
    ),
    "ir_process": _paper(
        "completed within 20 min",
        "The process of irradiation was completed within 20 min, and irradiated cells "
        "were returned to growth conditions.",
        page=_IR,
    ),
    "ir_times": _paper(
        (5, 10, 20, 30, 45, 60, 90, 120),
        "Samples from the wild-type and mec1 cultures were collected for FACS and "
        "microarray analysis at 5, 10, 20, 30, 45, 60, 90, and 120 min after "
        "completion of the irradiation process.",
        page=_IR,
    ),
    "mock": _paper(
        "mock irradiation",
        "Mock-irradiation time courses of wild-type and mec1 cells were conducted "
        "without irradiation but otherwise identically to the irradiated samples",
        page=_IR,
    ),
    "ir_reference": _paper(
        "asynchronous, untreated cells (Cy3)",
        "mRNA from each time point was used to generate a cDNA probe labeled with "
        "Cy5-dUTP, whereas mRNA from asynchronous, untreated cells was used to prepare "
        "a probe labeled with Cy3-dUTP.",
        page=_IR,
    ),
    "heat": _paper(
        (HEAT_TEMPERATURE_C, 20),
        "Cells were rapidly collected by centrifugation, resuspended in 37°C YPD "
        "medium, and returned to growth at 37°C for 20 min.",
        page=_HEAT,
    ),
    "heat_reference": _paper(
        "the 30 C sample of the same culture (Cy3)",
        "Cy5-labeled cDNA was prepared from total RNA isolated from the 37°C samples, "
        "and Cy3-labeled cDNA was generated from total RNA isolated from the 30°C "
        "samples.",
        page=_HEAT,
    ),
    "wt_wt": _paper(
        "wild type against wild type",
        "the wild-type cells were grown on separate days in different batches of YPD "
        "medium",
        page=_STRAINS,
    ),
    "mec1_wt": _paper(
        "mec1 (Cy5) against wild type (Cy3), untreated",
        "Poly-adenylated RNA isolated from the mec1 cells was used to prepare a cDNA "
        "probe labeled with Cy5-dUTP, and polyadenylated RNA isolated from the "
        "wild-type was used to prepare probe labeled with Cy3-dUTP.",
        page=_STRAINS,
    ),
    "genomic_dna": _paper(
        "mutant DNA (Cy5) against wild-type DNA (Cy3)",
        "DNA from the wild-type cells was labeled with Cy3-dUTP, and DNA from the mec1 "
        "and dun1 mutants was labeled with Cy5-dUTP.",
        page=_STRAINS,
    ),
    "genomic_dna_growth": _paper(
        "YPD, 30 C",
        "genomic DNA was isolated from wild-type, mec1, and dun1 cells grown at 30°C "
        "in YPD medium",
        page=_STRAINS,
    ),
    "crt1": _paper(
        "YPD, 30 C, mid-log",
        "Comparison of the wild-type and crt1 strains was done in duplicate by "
        "isolating mRNA from cells grown at 30°C in YPD medium to mid-log phase.",
        page=_STRAINS,
    ),
    "crt1_reference": _paper(
        "crt1 (Cy5) against wild type (Cy3)",
        "Poly-adenylated RNA collected from the crt1 cells was used to prepare a cDNA "
        "probe labeled with Cy5-dUTP, and poly-adenylated RNA isolated from the "
        "wild-type was used to prepare a cDNA probe labeled with Cy3-dUTP.",
        page=_STRAINS,
    ),
    "rox1_strains": _paper(
        "pTS-3 (GAL promoter, ROX1) against the empty vector pRS416",
        "Cells harboring the plasmid pTS-3, containing ROX1 under control of the Gal "
        "promoter, and cells harboring the empty vector pRS416 were grown at 30°C in "
        "minimal medium supplemented with 2% glucose to early log phase.",
        page=_ROX1,
    ),
    "rox1_medium": _paper(
        (2.0, 4.0),
        "resuspended in minimal medium containing 2% galactose, and returned to 30°C "
        "growth for 4 h, at which time the samples were collected",
        page=_ROX1,
        note="2 percent galactose, 4 hours",
    ),
    "rox1_reference": _paper(
        "the strain harboring pRS416 (Cy3)",
        "A cDNA probe generated from total RNA isolated from the strain carrying pTS-3 "
        "was labeled with Cy5-dUTP, and a cDNA probe made from total RNA isolated from "
        "the strain harboring pRS416 was labeled with Cy3-dUTP.",
        page=_ROX1,
    ),
}


def _looked_in(page: str) -> Provenance:
    """The paper OCR as the place a gap was looked for."""
    return Provenance(
        source_uri=PAPER_MD,
        citation_key=CITATION_KEY,
        sha256=PAPER_MD_SHA256,
        method=OCR_METHOD,
        page=page,
    )


# --------------------------------------------------------------------------- #
# The 52 released arrays
# --------------------------------------------------------------------------- #
class ArraySpec(BaseModel):
    """One released array column and what the paper states about it."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    column: str
    analyte: Analyte
    strain: Strain
    treatment: Treatment
    minutes: int | None
    basis: Basis


def _series(
    labels: Sequence[str],
    minutes: Sequence[int],
    strain: Strain,
    treatment: Treatment,
    basis: Basis,
) -> list[ArraySpec]:
    """The arrays of one time course, in the release's column order."""
    return [
        ArraySpec(
            column=label,
            analyte="mrna",
            strain=strain,
            treatment=treatment,
            minutes=minute,
            basis=basis,
        )
        for label, minute in zip(labels, minutes, strict=True)
    ]


#: The strain word of each single-array label of the heat and genomic DNA groups.
_HEAT_LABELS: tuple[tuple[str, Strain], ...] = (
    ("DES460 (wild type) + heat 20 min", "wt"),
    ("DES459 (mec1) + heat 20 min", "mec1"),
    ("MHY1 (dun1) + heat 20 min", "dun1"),
)
_GENOMIC_DNA_LABELS: tuple[tuple[str, Strain], ...] = (
    ("DES460(wt) vs. DES459(mec1) genomic DNA comparison", "mec1"),
    ("DES460(wt) vs. DES459(mec1) genomic DNA comparison #2", "mec1"),
    ("DES460 genomic DNA vs. MHY26 (dun1) genomic DNA", "dun1"),
)
_MMS_MINUTES = (5, 15, 30, 45, 60, 90, 120)
_IR_MINUTES = (5, 10, 20, 30, 45, 60, 90, 120)
#: The release's own dose text per wild-type MMS column (the 45 min label reads 0.2%).
_WT_MMS_DOSE_TEXT = ("0.02", "0.02", "0.02", "0.2", "0.02", "0.02", "0.02")

#: The 52 array columns, in the release's order, each label verbatim.
ARRAYS: list[ArraySpec] = [
    *_series(
        [
            f"DES460 + {dose}% MMS - {minute} min"
            for dose, minute in zip(_WT_MMS_DOSE_TEXT, _MMS_MINUTES, strict=True)
        ],
        _MMS_MINUTES,
        "wt",
        "mms",
        "untreated_same_strain",
    ),
    *_series(
        [f"DES459 (mec1-) + 0.02% MMS - {minute} min" for minute in _MMS_MINUTES],
        _MMS_MINUTES,
        "mec1",
        "mms",
        "untreated_same_strain",
    ),
    *_series(
        [
            "dun1- + 0.02% MMs - 30 min",
            "dun1- + 0.02% MMS - 90 min",
            "dun1- + 0.02% MMS - 120 min",
        ],
        (30, 90, 120),
        "dun1",
        "mms",
        "untreated_same_strain",
    ),
    *_series(
        [f"wt_plus_gamma_{minute}_min" for minute in _IR_MINUTES],
        _IR_MINUTES,
        "wt",
        "gamma",
        "untreated_asynchronous",
    ),
    *_series(
        [f"DES460 (wt) - mock irradiation - {m} min" for m in (5, 30, 60, 90)],
        (5, 30, 60, 90),
        "wt",
        "mock",
        "untreated_asynchronous",
    ),
    *_series(
        [f"mec1_plus_gamma_{minute}_min" for minute in _IR_MINUTES],
        _IR_MINUTES,
        "mec1",
        "gamma",
        "untreated_asynchronous",
    ),
    *_series(
        [f"DES459 (mec1) - mock irradiation - {m} min" for m in (5, 30, 60)],
        (5, 30, 60),
        "mec1",
        "mock",
        "untreated_asynchronous",
    ),
    *(
        ArraySpec(
            column=label,
            analyte="mrna",
            strain=strain,
            treatment="heat",
            minutes=20,
            basis="same_culture_30c",
        )
        for label, strain in _HEAT_LABELS
    ),
    ArraySpec(
        column="DES460 vs. DES460 YPD log phase control",
        analyte="mrna",
        strain="wt",
        treatment="none",
        minutes=None,
        basis="wt_separate_day",
    ),
    ArraySpec(
        column="DES459 (mec1) - log phase (IR time = 0 sample)",
        analyte="mrna",
        strain="mec1",
        treatment="none",
        minutes=None,
        basis="wt_untreated_ir",
    ),
    ArraySpec(
        column="DES459 (mec1) - log phase (MMS time = 0 sample)",
        analyte="mrna",
        strain="mec1",
        treatment="none",
        minutes=None,
        basis="wt_untreated_mms",
    ),
    *(
        ArraySpec(
            column=label,
            analyte="genomic_dna",
            strain=strain,
            treatment="none",
            minutes=None,
            basis="wt_genomic_dna",
        )
        for label, strain in _GENOMIC_DNA_LABELS
    ),
    *(
        ArraySpec(
            column=label,
            analyte="mrna",
            strain="crt1",
            treatment="none",
            minutes=None,
            basis="wt",
        )
        for label in (
            "MHY1 (crt1) vs CRY1 (wild type)",
            "MHY1 (crt1) vs. CRY1 (wild type) - log phase",
        )
    ),
    ArraySpec(
        column="pRS-ROX1 GAL media",
        analyte="mrna",
        strain="rox1",
        treatment="galactose",
        minutes=240,
        basis="empty_vector",
    ),
]
ARRAY_COLUMNS: list[str] = [array.column for array in ARRAYS]

#: The reference channel of each series, in the paper's terms.
REFERENCE_BASIS: dict[Basis, str] = {
    "untreated_same_strain": "Cy3: mRNA of the untreated culture of the same strain, "
    "an aliquot frozen before MMS was added",
    "untreated_asynchronous": "Cy3: mRNA of asynchronous, untreated cells of the same "
    "strain",
    "same_culture_30c": "Cy3: total RNA of the 30 C sample of the same culture, taken "
    "before the transfer to 37 C",
    "wt_separate_day": "the wild type grown on a separate day in a different batch of "
    "YPD; the paper does not say which culture carries which dye",
    "wt_untreated_ir": "Cy3: mRNA of the untreated wild-type reference sample of the "
    "ionizing radiation time course",
    "wt_untreated_mms": "Cy3: mRNA of the untreated wild-type reference sample of the "
    "MMS time course",
    "wt": "Cy3: mRNA of the wild type grown at 30 C in YPD to mid-log phase",
    "empty_vector": "Cy3: total RNA of the strain harboring the empty vector pRS416, "
    "grown and induced alongside",
    "wt_genomic_dna": "Cy3: genomic DNA of the wild type grown at 30 C in YPD",
}

#: The Table 1 row each genotype word of a column label is built from.
TABLE1_ROW: dict[Strain, str | None] = {
    "wt": None,
    "mec1": "y581",
    "dun1": "y578",
    "crt1": "y577",
    "rox1": "dby9518",
}


# --------------------------------------------------------------------------- #
# Genotype and reference genome
# --------------------------------------------------------------------------- #
def placement_gap(note: str) -> ProvenanceGap:
    """The typed absence of construct bytes for an added gene."""
    return ProvenanceGap(
        field="placement",
        reason=ProvenanceGapReason.not_released_by_primary,
        looked_in=_looked_in(_TABLE1),
        note=note,
    )


def released_deletion(
    gene: str, marker: str, strain: str, written: str
) -> ReleasedIdentifierPerturbation:
    """A deletion Table 1 writes, with its marker and strain name, verbatim."""
    return ReleasedIdentifierPerturbation(
        systematic_gene_name=gene,
        gene_namespace=SGD_S288C_NAMESPACE,
        perturbed_gene_name=gene,
        identifier_kind=f"Table 1 genotype entry ('{written}', the delta printed)",
        strain_label=strain,
        released_kind=ReleasedKind.deletion,
        cassette=marker,
    )


def rnr1_integration() -> GeneAdditionPerturbation:
    """The ``trp1::GAP-RNR1-TRP1`` integration Table 1 writes for the mec1 strain."""
    return GeneAdditionPerturbation(
        systematic_gene_name="RNR1",
        gene_namespace=SGD_S288C_NAMESPACE,
        perturbed_gene_name="RNR1",
        source_organism=SPECIES,
        is_heterologous=False,
        localization=Localization.chromosomal_integration,
        construct_name="trp1::GAP-RNR1-TRP1",
        integration_locus="trp1",
        placement=None,
        provenance_gaps=[
            placement_gap(
                "Table 1 writes the integration as 'trp1::GAP-RNR1-TRP1' and cites "
                "Desany et al. 1998; no construct map, accession or coordinate is "
                "deposited"
            )
        ],
    )


def chromosome_iv_gain() -> ChromosomeCopyChangeCallPerturbation:
    """The duplicated chromosome IV the paper reports for the mec1 strain."""
    change = ChromosomeCopyChange(chromosome=4, change=1)
    return ChromosomeCopyChangeCallPerturbation(
        systematic_gene_name=ChromosomeCopyChangeCallPerturbation.event_id(
            "chromosome IV", change
        ),
        gene_namespace=SGD_S288C_NAMESPACE,
        perturbed_gene_name="chromosome IV",
        reference_sequence="chromosome IV",
        copy_change=change,
        type_statement="chromosome IV was duplicated in the mec1 strain",
        released_designation="chromosome IV",
    )


def rox1_plasmid() -> GeneAdditionPerturbation:
    """ROX1 under the GAL promoter on the plasmid pTS3 (``pTS-3`` in the Methods)."""
    return GeneAdditionPerturbation(
        systematic_gene_name="ROX1",
        gene_namespace=SGD_S288C_NAMESPACE,
        perturbed_gene_name="ROX1",
        source_organism=SPECIES,
        is_heterologous=False,
        localization=Localization.episomal_replicon,
        replicon_statement="the plasmid pTS-3, containing ROX1 under control of the "
        "Gal promoter",
        construct_name="pTS3",
        placement=None,
        provenance_gaps=[
            placement_gap(
                "Table 1 lists DBY9518 as 'MATa ura3-52 GAL2 pTS3' from Tae Bum Shin; "
                "no plasmid sequence or map is deposited"
            )
        ],
    )


def genotype_for(strain: Strain) -> Genotype:
    """The strain of one array, as Table 1 writes it; no genome is consulted."""
    if strain == "wt":
        return Genotype(perturbations=[])
    if strain == "mec1":
        return Genotype(
            perturbations=[
                released_deletion("MEC1", "HIS3", "Y581", "mec1::HIS3"),
                rnr1_integration(),
                chromosome_iv_gain(),
            ]
        )
    if strain == "dun1":
        return Genotype(
            perturbations=[released_deletion("DUN1", "HIS3", "Y578", "dun1::HIS3")]
        )
    if strain == "crt1":
        return Genotype(
            perturbations=[released_deletion("CRT1", "LEU2", "Y577", "crt1::LEU2")]
        )
    if strain == "rox1":
        return Genotype(perturbations=[rox1_plasmid()])
    raise KeyError(f"no genotype mapping for strain {strain!r}")


def genome_reference_for(strain: Strain) -> ReferenceGenome:
    """The reference the ORF names and the strain's edits are written against.

    Both hosts pin the S288C release the array's ORF names are written in. The
    Elledge strains carry the strain name ``W303`` and the ROX1 strains ``S288C``.
    """
    return ReferenceGenome(
        species=SPECIES,
        strain="S288C" if strain == "rox1" else str(SOURCED["w303"].value),
        ploidy="haploid",
        assembly_set=SGD_S288C_R64,
        assembly_accession=SGD_S288C_R64_GENBANK_ACCESSION,
    )


# --------------------------------------------------------------------------- #
# Environment
# --------------------------------------------------------------------------- #
def aerobicity_gap() -> ProvenanceGap:
    """The typed absence of an oxygen regime: the paper states none for its cultures."""
    return ProvenanceGap(
        field="aerobicity",
        reason=ProvenanceGapReason.not_reported_by_primary,
        looked_in=_looked_in("MATERIALS AND METHODS"),
        note="the Methods state media, temperatures and optical densities and no "
        "shaking, aeration or oxygen regime (the paper was searched for shak, aerat, "
        "rpm and oxygen)",
    )


def temperature_gap() -> ProvenanceGap:
    """The typed absence of a number for the radiation series' "room temperature"."""
    return ProvenanceGap(
        field="temperature",
        reason=ProvenanceGapReason.not_reported_by_primary,
        looked_in=_looked_in(_IR),
        note="'All the ionizing radiation experiments were done at room temperature'; "
        "no value in degrees is stated",
    )


def exposure_gap() -> ProvenanceGap:
    """The typed absence of an exposure time for the gamma irradiation."""
    return ProvenanceGap(
        field="exposure_duration_seconds",
        reason=ProvenanceGapReason.not_reported_by_primary,
        looked_in=_looked_in(_IR),
        note="the dose is stated as an absorbed dose, 170 Gray, kept in "
        "source_description; the paper gives no dose rate and bounds the whole "
        "handling at 'completed within 20 min', which is not an exposure time",
    )


def ypd_medium() -> Media:
    """The library liquid YPD with this paper's own culture sentence appended."""
    return restated(YPD_LIQUID, SOURCED["ypd_growth"])


def galactose_medium() -> Media:
    """The induction medium of the ROX1 array: minimal medium with 2% galactose."""
    return Media(
        name="minimal medium + 2% galactose (Gasch 2001)",
        state="liquid",
        is_synthetic=True,
        base_medium="SD",
        components=[
            MediaComponent(
                compound=resolved_compound("D-galactose"),
                role=MediaComponentRole.carbon_source,
                concentration=Concentration(
                    value=SOURCED["rox1_medium"].value[0],
                    unit=ConcentrationUnit.percent,
                ),
                provenance=[SOURCED["rox1_medium"]],
                note="the source writes '2%' with no w/v or v/v basis, so the unit is "
                "the basis-free percent. The minimal base's recipe is not stated",
            )
        ],
        provenance=[SOURCED["rox1_medium"]],
    )


def treatment_perturbations(treatment: Treatment) -> list[EnvironmentPerturbationType]:
    """The agent of a treatment, as the Methods state its dose."""
    if treatment == "mms":
        return [
            SmallMoleculePerturbation(
                compound=resolved_compound("methyl methanesulfonate"),
                concentration=Concentration(
                    value=SOURCED["mms_dose"].value, unit=ConcentrationUnit.percent
                ),
            )
        ]
    if treatment == "gamma":
        return [
            PhysicalExposurePerturbation(
                factor=PhysicalFactor.radiation,
                source_description="ionizing (gamma) radiation, 170 Gray",
                provenance_gaps=[exposure_gap()],
            )
        ]
    return []


def _ypd_environment(
    treatment: Treatment, minutes: int | None, *, room_temperature: bool
) -> Environment:
    """A YPD culture, at 30 C or at the radiation series' room temperature."""
    gaps = [aerobicity_gap()]
    temperature: Temperature | None = Temperature(value=BASE_TEMPERATURE_C)
    if room_temperature:
        temperature = None
        gaps.append(temperature_gap())
    if treatment == "heat":
        temperature = Temperature(value=HEAT_TEMPERATURE_C)
    return Environment(
        media=ypd_medium(),
        temperature=temperature,
        perturbations=treatment_perturbations(treatment),
        aerobicity=None,
        duration_hours=None if minutes is None else minutes / 60.0,
        provenance_gaps=gaps,
    )


def _galactose_environment() -> Environment:
    """Four hours in minimal medium with 2% galactose at 30 C."""
    return Environment(
        media=galactose_medium(),
        temperature=Temperature(value=BASE_TEMPERATURE_C),
        aerobicity=None,
        duration_hours=SOURCED["rox1_medium"].value[1],
        provenance_gaps=[aerobicity_gap()],
    )


def _at_room_temperature(array: ArraySpec) -> bool:
    """True for the radiation series and the comparison of its untreated samples."""
    return array.treatment in ("gamma", "mock") or array.basis == "wt_untreated_ir"


def environment_for(array: ArraySpec) -> Environment:
    """The culture the array's sample (Cy5) was taken from."""
    if array.treatment == "galactose":
        return _galactose_environment()
    return _ypd_environment(
        array.treatment, array.minutes, room_temperature=_at_room_temperature(array)
    )


def reference_environment_for(array: ArraySpec) -> Environment:
    """The culture the array's reference (Cy3) was taken from.

    A time course's reference is the untreated culture (no agent, no duration); a
    strain comparison's reference grew in the sample's own conditions.
    """
    if array.treatment == "galactose":
        return _galactose_environment()
    return _ypd_environment("none", None, room_temperature=_at_room_temperature(array))


# --------------------------------------------------------------------------- #
# The released table
# --------------------------------------------------------------------------- #
class ReleasedTable(BaseModel):
    """The released grid: per array column, the ORFs that carry a value."""

    orfs: list[str]
    names: list[str]
    columns: list[str]
    values: dict[str, dict[str, float]]
    n_spacer_columns: int

    @property
    def n_values(self) -> int:
        """Cells that carry a value."""
        return sum(len(column) for column in self.values.values())


def parse_release(path: str | Path) -> ReleasedTable:
    """Read the Cluster table: ``YORF, NAME, GWEIGHT``, then arrays and spacers.

    A column with a header is an array; a column with none is a Cluster spacer and
    must hold no ``EWEIGHT`` and only 0, or the file is not the one pinned here.
    """
    with open(path, newline="", encoding=RAW_ENCODING) as handle:
        rows = [
            row for row in csv.reader(handle, delimiter="\t", quoting=csv.QUOTE_NONE)
        ]
    rows = [row for row in rows if row]
    header, eweight, body = rows[0], rows[1], rows[2:]
    if tuple(header[:3]) != LEADING_COLUMNS or eweight[0] != EWEIGHT_LABEL:
        raise RuntimeError(f"{path}: unexpected header {header[:3]} / {eweight[:1]}")
    positions = [i for i in range(3, len(header)) if header[i] != ""]
    spacers = [i for i in range(3, len(header)) if header[i] == ""]
    if any(eweight[i] != "" for i in spacers) or any(
        eweight[i] != "1" for i in positions
    ):
        raise RuntimeError(f"{path}: EWEIGHT row does not match the array columns")
    columns = [header[i] for i in positions]
    values: dict[str, dict[str, float]] = {column: {} for column in columns}
    orfs: list[str] = []
    names: list[str] = []
    for row in body:
        if len(row) != len(header):
            raise RuntimeError(f"{path}: row {row[:1]} has {len(row)} cells")
        if any(row[i] != "0" for i in spacers):
            raise RuntimeError(f"{path}: row {row[0]} has a value in a spacer column")
        orfs.append(row[0])
        names.append(row[1])
        for position, column in zip(positions, columns, strict=True):
            if row[position] != "":
                values[column][row[0]] = float(row[position])
    return ReleasedTable(
        orfs=orfs,
        names=names,
        columns=columns,
        values=values,
        n_spacer_columns=len(spacers),
    )


def check_released_shape(table: ReleasedTable) -> None:
    """The released table still carries the rows, columns and cell counts pinned here."""
    if table.columns != ARRAY_COLUMNS:
        raise RuntimeError(
            f"released array columns are not the {len(ARRAY_COLUMNS)} pinned labels: "
            f"{[c for c in table.columns if c not in ARRAY_COLUMNS][:5]}"
        )
    if len(table.orfs) != N_RELEASED_ORFS or len(set(table.orfs)) != N_RELEASED_ORFS:
        raise RuntimeError(
            f"the release holds {len(table.orfs)} ORF rows "
            f"({len(set(table.orfs))} distinct), not {N_RELEASED_ORFS}"
        )
    if table.n_spacer_columns != N_SPACER_COLUMNS:
        raise RuntimeError(f"the release holds {table.n_spacer_columns} spacer columns")
    if table.n_values != N_RELEASED_VALUES:
        raise RuntimeError(
            f"the release holds {table.n_values} values, not {N_RELEASED_VALUES}"
        )


# --------------------------------------------------------------------------- #
# Phenotype and reference
# --------------------------------------------------------------------------- #
def n_replicates_gap() -> ProvenanceGap:
    """The typed absence of the number of spots behind a released ratio."""
    return ProvenanceGap(
        field="n_replicates",
        reason=ProvenanceGapReason.not_reported_by_primary,
        looked_in=_looked_in(_ARRAYS),
        note="one released value per ORF and array; neither the paper nor the "
        "download page states how many spots stand behind an ORF's ratio",
    )


def expression_phenotype(
    ratios: dict[str, float], basis: Basis
) -> MicroarrayExpressionRatioPhenotype:
    """One mRNA array's released log2(Red/Green), keyed by the ``YORF`` column."""
    return MicroarrayExpressionRatioPhenotype(
        expression_log2_ratio=ratios,
        measurement_type=MEASUREMENT_TYPE,
        reference_basis=REFERENCE_BASIS[basis],
        array_platform=ARRAY_PLATFORM,
        n_replicates=None,
        provenance_gaps=[n_replicates_gap()],
    )


def genomic_dna_phenotype(
    ratios: dict[str, float], basis: Basis
) -> MicroarrayGenomicDnaRatioPhenotype:
    """One genomic DNA array's released log2(Red/Green), keyed by the ``YORF`` column."""
    return MicroarrayGenomicDnaRatioPhenotype(
        dna_log2_ratio=ratios,
        measurement_type=MEASUREMENT_TYPE,
        reference_basis=REFERENCE_BASIS[basis],
        array_platform=ARRAY_PLATFORM,
        n_replicates=None,
        provenance_gaps=[n_replicates_gap()],
    )


def experiment_for(
    array: ArraySpec, ratios: dict[str, float], dataset_name: str
) -> Experiment:
    """The record of one released array column."""
    if array.analyte == "genomic_dna":
        return MicroarrayGenomicDnaRatioExperiment(
            dataset_name=dataset_name,
            genotype=genotype_for(array.strain),
            environment=environment_for(array),
            phenotype=genomic_dna_phenotype(ratios, array.basis),
        )
    return MicroarrayExpressionRatioExperiment(
        dataset_name=dataset_name,
        genotype=genotype_for(array.strain),
        environment=environment_for(array),
        phenotype=expression_phenotype(ratios, array.basis),
    )


def reference_for(
    array: ArraySpec, orfs: Sequence[str], dataset_name: str
) -> ExperimentReference:
    """The array's reference channel: the neutral log2 ratio 0 for every released ORF."""
    neutral = dict.fromkeys(orfs, 0.0)
    if array.analyte == "genomic_dna":
        return MicroarrayGenomicDnaRatioExperimentReference(
            dataset_name=dataset_name,
            genome_reference=genome_reference_for(array.strain),
            environment_reference=reference_environment_for(array),
            phenotype_reference=genomic_dna_phenotype(neutral, array.basis),
        )
    return MicroarrayExpressionRatioExperimentReference(
        dataset_name=dataset_name,
        genome_reference=genome_reference_for(array.strain),
        environment_reference=reference_environment_for(array),
        phenotype_reference=expression_phenotype(neutral, array.basis),
    )


def publication() -> Publication:
    """The Molecular Biology of the Cell paper."""
    return Publication(doi=DOI, doi_url=f"https://doi.org/{DOI}")


# --------------------------------------------------------------------------- #
# Ledger: released versus stored
# --------------------------------------------------------------------------- #
class StoredArray(BaseModel):
    """One stored record: its index, its released label and what it was built from."""

    model_config = ConfigDict(extra="forbid")

    index: int
    column: str
    analyte: Analyte
    strain: Strain
    table1_row: str | None
    treatment: Treatment
    minutes: int | None
    reference_basis: str
    n_values: int


class ReleaseLedger(BaseModel):
    """What the release carries and what one store holds of it."""

    model_config = ConfigDict(extra="forbid")

    dataset: str
    n_released_arrays: int
    n_released_orfs: int
    n_released_values: int
    n_spacer_columns: int
    n_stored_records: int
    n_stored_values: int
    n_arrays_in_other_store: int
    other_store: str
    stored: list[StoredArray]
    notes: list[str]


LEDGER_NOTES: list[str] = [
    "column labels name strains DES460, DES459, MHY1, MHY26 and CRY1; Table 1 names "
    "Y580, Y581, Y578, Y300 and Y577, and no source maps one set to the other",
    "MHY1 is labeled dun1 in 'MHY1 (dun1) + heat 20 min' and crt1 in the two "
    "'MHY1 (crt1) vs CRY1' columns; each record follows its label's genotype word",
    "Table 1 lists two strains with no mutant allele (Y300, and Y580 with "
    "trp1::GAP-RNR1-TRP1); a wild-type record asserts no edit",
    "'DES460 + 0.2% MMS - 45 min' reads 0.2%; the Methods and the other six columns "
    "of the series say 0.02%, which the record carries",
    "the 12 unnamed columns are Cluster spacers (no EWEIGHT, 0 in every row), not arrays",
]


# --------------------------------------------------------------------------- #
# Raw mirror
# --------------------------------------------------------------------------- #
def _data_root() -> str:
    """``DATA_ROOT`` from the environment (the mirror + build tree live under it)."""
    return os.environ["DATA_ROOT"]


def raw_mirror_dir(data_root: str | None = None) -> Path:
    """``$DATA_ROOT/torchcell-raw/gaschGenomicExpressionResponses2001``."""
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
# Datasets
# --------------------------------------------------------------------------- #
class _Gasch2001Dataset(ExperimentDataset):
    """Shared build of the two Gasch 2001 stores: one record per array of an analyte."""

    organism = Organism.scerevisiae
    analyte: Analyte
    other_store: str

    def __init__(
        self,
        root: str,
        io_workers: int = 0,
        transform: Callable[..., Any] | None = None,
        pre_transform: Callable[..., Any] | None = None,
        **kwargs: Any,
    ) -> None:
        """Build or load the store under ``root``."""
        super().__init__(root, io_workers, transform, pre_transform, **kwargs)

    @property
    def raw_file_names(self) -> list[str]:
        """The released Cluster table and the download page that defines its values."""
        return [CDT_NAME, DATA_PAGE_NAME]

    def download(self) -> None:
        """Link the mirror files into ``raw/`` after verifying each against its pin."""
        data_root = _data_root()
        manifest = load_manifest(data_root)
        os.makedirs(self.raw_dir, exist_ok=True)
        for relpath, expected in RAW_PINS.items():
            check_manifest_pin(relpath, manifest_sha256(manifest, relpath), expected)
            link_verified(
                raw_mirror_dir(data_root) / relpath,
                osp.join(self.raw_dir, osp.basename(relpath)),
                expected,
            )
        log.info("Gasch 2001 raw files linked into %s", self.raw_dir)

    @post_process
    def process(self) -> None:
        """One record per released array column of this store's analyte."""
        verify_raw_files(
            self.raw_dir, {osp.basename(rel): sha for rel, sha in RAW_PINS.items()}
        )
        table = parse_release(osp.join(self.raw_dir, CDT_NAME))
        check_released_shape(table)
        arrays = [array for array in ARRAYS if array.analyte == self.analyte]
        publication_record = publication()

        os.makedirs(self.preprocess_dir, exist_ok=True)
        os.makedirs(self.processed_dir, exist_ok=True)
        env, interned_env = self._open_write_lmdb(osp.join(self.processed_dir, "lmdb"))
        stored: list[StoredArray] = []
        with env.begin(write=True) as txn, interned_env.begin(write=True) as itxn:
            for idx, array in enumerate(tqdm(arrays, desc=self.name)):
                ratios = table.values[array.column]
                txn.put(
                    f"{idx}".encode(),
                    self._intern_record(
                        experiment_for(array, ratios, self.name),
                        reference_for(array, table.orfs, self.name),
                        publication_record,
                        itxn,
                    ),
                )
                stored.append(
                    StoredArray(
                        index=idx,
                        column=array.column,
                        analyte=array.analyte,
                        strain=array.strain,
                        table1_row=TABLE1_ROW[array.strain],
                        treatment=array.treatment,
                        minutes=array.minutes,
                        reference_basis=REFERENCE_BASIS[array.basis],
                        n_values=len(ratios),
                    )
                )
        env.close()
        interned_env.close()

        ledger = ReleaseLedger(
            dataset=self.name,
            n_released_arrays=len(table.columns),
            n_released_orfs=len(table.orfs),
            n_released_values=table.n_values,
            n_spacer_columns=table.n_spacer_columns,
            n_stored_records=len(stored),
            n_stored_values=sum(s.n_values for s in stored),
            n_arrays_in_other_store=len(table.columns) - len(stored),
            other_store=self.other_store,
            stored=stored,
            notes=LEDGER_NOTES,
        )
        with open(osp.join(self.preprocess_dir, LEDGER_NAME), "w") as handle:
            handle.write(ledger.model_dump_json(indent=2))
        with open(
            osp.join(self.preprocess_dir, RELEASED_NAMES_NAME),
            "w",
            encoding=RAW_ENCODING,
        ) as handle:
            handle.write("\t".join(LEADING_COLUMNS[:2]) + "\n")
            for orf, name in zip(table.orfs, table.names, strict=True):
                handle.write(f"{orf}\t{name}\n")
        log.info(
            "Wrote %d %s records (%d values) to LMDB",
            len(stored),
            self.name,
            ledger.n_stored_values,
        )

    def preprocess_raw(self, df: Any, preprocess: dict[str, Any] | None = None) -> Any:
        """Preprocessing is handled inside process() for this dataset."""
        return df

    def create_experiment(self) -> None:
        """Experiment construction is handled inline in process() for this dataset."""
        raise NotImplementedError


EXPRESSION_STORE = "microarray_ratio_gasch2001"
GENOMIC_DNA_STORE = "genomic_dna_ratio_gasch2001"


@register_dataset
class MicroarrayRatioGasch2001Dataset(_Gasch2001Dataset):
    """Gasch 2001 mRNA arrays: one record per array, 49 records."""

    organism = Organism.scerevisiae
    analyte: Analyte = "mrna"
    other_store = GENOMIC_DNA_STORE

    def __init__(
        self,
        root: str = f"data/torchcell/{EXPRESSION_STORE}",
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
        return MicroarrayExpressionRatioExperiment

    @property
    def reference_class(self) -> type[ExperimentReference]:
        """Experiment-reference schema class produced by this dataset."""
        return MicroarrayExpressionRatioExperimentReference


@register_dataset
class GenomicDnaRatioGasch2001Dataset(_Gasch2001Dataset):
    """Gasch 2001 genomic DNA comparisons: one record per array, 3 records."""

    organism = Organism.scerevisiae
    analyte: Analyte = "genomic_dna"
    other_store = EXPRESSION_STORE

    def __init__(
        self,
        root: str = f"data/torchcell/{GENOMIC_DNA_STORE}",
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
        return MicroarrayGenomicDnaRatioExperiment

    @property
    def reference_class(self) -> type[ExperimentReference]:
        """Experiment-reference schema class produced by this dataset."""
        return MicroarrayGenomicDnaRatioExperimentReference


# --------------------------------------------------------------------------- #
# Verification (L0-L4)
# --------------------------------------------------------------------------- #
#: Per store: the analyte, the ratio field and the released array and value counts.
STORES: dict[str, tuple[Analyte, str, int, int]] = {
    EXPRESSION_STORE: (
        "mrna",
        "expression_log2_ratio",
        N_EXPRESSION_ARRAYS,
        N_EXPRESSION_VALUES,
    ),
    GENOMIC_DNA_STORE: (
        "genomic_dna",
        "dna_log2_ratio",
        N_GENOMIC_DNA_ARRAYS,
        N_GENOMIC_DNA_VALUES,
    ),
}

VERIFICATION_PROVENANCE = Provenance(
    source_uri=f"$DATA_ROOT/{RAW_DIR_REL}/{CDT_REL}",
    citation_key=CITATION_KEY,
    sha256=CDT_SHA256,
    method=(
        "the supplement site's complete clustered data set: one record per released "
        "array column, the column's log2(Red/Green) per released YORF, against the "
        "reference channel the paper's Methods name for its series"
    ),
    page="Mol Biol Cell 12:2987, Materials and Methods",
)


def sourced_path(value: SourcedValue, data_root: str | Path) -> Path:
    """Where a sourced value's artifact is: the raw mirror or the library mirror."""
    uri = value.provenance.source_uri
    if uri.startswith("torchcell-raw/"):
        return Path(data_root) / uri
    return Path(data_root) / LIBRARY_REL / str(value.provenance.citation_key) / uri


def audit_quotes(data_root: str | Path) -> LevelResult:
    """L3: every sourced quote is still verbatim in its sha256-pinned mirror file."""
    failed: list[str] = []
    for name, value in SOURCED.items():
        path = sourced_path(value, data_root)
        if sha256_file(path) != value.provenance.sha256:
            failed.append(f"{name}: sha256 drift in {path.name}")
        elif value.quote not in path.read_text(encoding="utf-8", errors="replace"):
            failed.append(f"{name}: quote not found in {path.name}")
    return LevelResult(
        level=Level.L3,
        name="sourced_value_audit",
        passed=not failed,
        message=f"{len(SOURCED) - len(failed)} of {len(SOURCED)} sourced values backed "
        "by verbatim quotes",
        details={"n_sourced": len(SOURCED), "failed": failed},
    )


def released_fidelity(
    records: Sequence[dict[str, Any]], table: ReleasedTable, store: str
) -> list[LevelResult]:
    """L1 and L2: the store holds its analyte's columns, each verbatim and once.

    ``load_records`` reads the LMDB in key order, which is not the release's column
    order, so each released column is matched to a stored record by content and a
    stored record is matched once.
    """
    analyte, field, _, n_values = STORES[store]
    arrays = [array for array in ARRAYS if array.analyte == analyte]
    unmatched = [dict(record["experiment"]["phenotype"][field]) for record in records]
    n_stored = sum(len(ratios) for ratios in unmatched)
    missing: list[str] = []
    for array in arrays:
        released = table.values[array.column]
        if released in unmatched:
            unmatched.remove(released)
        else:
            missing.append(array.column)
    return [
        LevelResult(
            level=Level.L1,
            name="released_value_count",
            passed=n_stored == n_values,
            message=f"{n_stored} stored ratios against {n_values} released cells of "
            f"the {len(arrays)} {analyte} columns",
            details={"n_stored_values": n_stored, "n_released_values": n_values},
        ),
        LevelResult(
            level=Level.L2,
            name="released_column_fidelity",
            passed=not missing and not unmatched,
            message=f"{len(arrays) - len(missing)} of {len(arrays)} released columns "
            f"stored verbatim; {len(unmatched)} stored records match no column",
            details={"missing": missing, "n_unmatched_records": len(unmatched)},
        ),
    ]


def sgd_containment(
    records: Sequence[dict[str, Any]], sgd_genes: set[str], store: str
) -> LevelResult:
    """L4 finding: how many released ORF names are S288C gene ids. Never a gate."""
    field = STORES[store][1]
    names: set[str] = set()
    for record in records:
        names.update(record["experiment"]["phenotype"][field])
    absent = sorted(names - sgd_genes)
    return LevelResult(
        level=Level.L4,
        name="released_name_containment_sgd",
        passed=True,
        message=f"finding: {len(names) - len(absent)} of {len(names)} released ORF "
        "names are S288C gene ids",
        details={"n_names": len(names), "n_absent": len(absent), "absent": absent[:20]},
    )


def verify_build(dataset_root: str, data_root: str | None = None) -> VerificationReport:
    """L0-L4 for a built store, chosen by the store root's name.

    Both stores share this entry point, so the root names the store: a root that is
    neither is refused before a record is read.
    """
    from pydantic import TypeAdapter

    from torchcell.datamodels.schema import ExperimentType
    from torchcell.verification import runners

    store = osp.basename(osp.normpath(dataset_root))
    if store not in STORES:
        raise ValueError(f"{dataset_root} is not a Gasch 2001 store: {sorted(STORES)}")
    data_root = data_root or _data_root()
    records = runners.load_records(dataset_root)
    report = VerificationReport(dataset_name=store, provenance=VERIFICATION_PROVENANCE)
    report.add(
        l0_structural(
            (record["experiment"] for record in records),
            TypeAdapter(ExperimentType).validate_python,
        )
    )
    report.add(l1_count(len(records), STORES[store][2]))
    raw_dir = osp.join(dataset_root, "raw")
    verify_raw_files(raw_dir, {CDT_NAME: CDT_SHA256})
    table = parse_release(osp.join(raw_dir, CDT_NAME))
    for result in released_fidelity(records, table, store):
        report.add(result)
    if osp.isdir(osp.join(data_root, LIBRARY_REL)):
        report.add(audit_quotes(data_root))
    report.add(sgd_containment(records, runners._sgd_gene_set(data_root), store))
    return report


def main() -> None:
    """Build/load both stores for interactive debugging."""
    from dotenv import load_dotenv

    load_dotenv()
    data_root = os.environ["DATA_ROOT"]
    for cls, store in (
        (MicroarrayRatioGasch2001Dataset, EXPRESSION_STORE),
        (GenomicDnaRatioGasch2001Dataset, GENOMIC_DNA_STORE),
    ):
        dataset = cls(root=osp.join(data_root, "data/torchcell", store))
        print(f"{store}: len = {len(dataset)}")
        print(json.dumps(dataset[0]["experiment"], indent=2, default=str)[:1000])


if __name__ == "__main__":
    main()
