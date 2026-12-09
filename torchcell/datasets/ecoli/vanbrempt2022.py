# torchcell/datasets/ecoli/vanbrempt2022
# [[torchcell.datasets.ecoli.vanbrempt2022]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/datasets/ecoli/vanbrempt2022
# Test file: tests/torchcell/datasets/ecoli/test_vanbrempt2022.py
"""Van Brempt 2022: a naringenin pathway library read by titer and by biosensor.

Van Brempt et al. 2022 (Microbial Cell Factories, doi:10.1186/s12934-022-01775-8;
PMC8962593, citation key ``vanbremptBiosensordrivenModelbasedOptimization2022``)
assembled a combinatorial naringenin biosynthesis pathway library -- four enzymatic
steps, each with a sigma-B-specific promoter out of ``P_B1`` to ``P_B10`` and an isozyme
variant -- in the *E. coli* MG1655 strain carrying the heterologous sigma factor B in its
genome, co-transformed with the naringenin-responsive biosensor plasmid pSynSens1.100.
190 picked colonies were screened and 35 of them, covering the whole fluorescence range,
were characterized individually. Additional file 1: Table S1 is the release: per strain,
the four promoters, the four coding sequences, the UPLC naringenin titer in mg/L and the
biosensor output as ``Fluo/OD600`` in arbitrary units, each ``n = 1``.

TWO STORES, ONE PER RELEASED COLUMN. Both columns come from the SAME 150 uL microtiter
plate culture, but they are different physical measurements (a chromatographic
concentration of an extracted product; a plate-reader fluorescence of a reporter), so
they are two leaves of the schema and two stores:

1. :class:`NaringeninTiterVanBrempt2022Dataset` -- ``ProductTiterExperiment``, the
   ``Nar. (mg/L)`` column, stored in ``ug/mL`` (1 mg/L IS 1 ug/mL exactly, so no
   arithmetic touches a released number), quantified by UPLC-UV.
2. :class:`NaringeninBiosensorVanBrempt2022Dataset` --
   ``BiosensorFluorescenceExperiment``, the ``Fluo/OD600 (a.u.)`` column, with
   ``sensor_name='pSynSens1.100'``, ``reporter_gene='mKate2'`` and
   ``readout=plate_reader_fluorescence``.

RECORD = one library strain:

- GENOTYPE: four :class:`HeterologousPathwayPerturbation` leaves, one per enzymatic
  step, each carrying the isozyme variant as the release writes it (``FjTAL``,
  ``Pc4CL``, ``GhCHS``, ``MsCHI``, ...), its organism of origin from Table 2, the
  promoter the strain's sequencing found (``P_B5``), the pBR322 expression-vector
  context and the released library strain label (``strain_id='135'``). The genome is
  never consulted: not one of these genes is an E. coli gene.
- ENVIRONMENT: the screening culture, 150 uL of 853 complex medium in a 96-well
  flat-bottomed black microtiter plate, 24 h at 30 C shaking at 800 rpm.
- REFERENCE: the platform strain of the same screen (MG1655 with the genomic sigma B and
  pSynSens1.100, no pathway) in the same culture. The release prints no number for it in
  either column, so the reference phenotype carries a typed absence in both stores:
  ``titer=None`` with a ``ProvenanceGap`` (the #788 contract) and
  ``biosensor_signal=None`` with the same contract, which this branch adds to
  ``BiosensorFluorescencePhenotype``.

WHAT IS HELD OUT, AND WHY. The release carries 35 strains; 34 are stored per column.
Strain 232's chalcone-synthase coding sequence reads ``NA``, which the table legend
defines as "NA: not applicable, failed sequencing" and the Results state as "For one out
of the 35 observations, sequencing was unsuccessful." One of the four perturbations of
that record therefore has no stated identity, and constitution principle 2 holds that a
gap never stands in for the identity of a perturbation: the row is counted, quoted and
left out rather than stored with an unnamed gene. The authors themselves modeled 34
observations. Every other released value is stored exactly as printed, including the
titer of strain 135, which the table footnotes as "a Suspected biological outlier based
on further characterization" -- a suspicion is not a withdrawal.

WHAT THE SOURCE MEASURES AND NO RECORD HOLDS, all recorded in
``preprocess/build_accounting.json``:

- The Results state the titers "ranged from 1.52 to 27.03 mg/L" while Table S1 prints
  one decimal and a lowest value of ``1.4``. The stored numbers are Table S1's, which is
  the per-strain release; the prose range is not a per-record value and is not stored.
- The Methods state the antibiotic stocks ("kanamycin (50 ug/mL), chloramphenicol
  (25 ug/mL) and ampicillin (100 ug/mL)") but never say which were in the screening
  medium, so none is asserted as a medium component.
- 155 of the 190 screened colonies: "190 colonies was screened on a microtiter plate
  (MTP)- scale", and only the 35 selected strains have a released number. The other 155
  fluorescence readings exist as the sorted curve of Fig. 3A, an image, so there is no
  per-colony value to store.
- The Fig. 7 re-characterization (strains 135, 220 and 133, the NarRef reference and the
  six constructed Top10.x pathways, in two media) and the 1.5 L batch fermentation
  (286 mg/L in 26 h) are a SECOND experiment at another scale whose per-strain values
  are printed only as figure bars. The Results state three of them in prose (strain 135
  at 16.12 +- 1.76 mg/L with n = 5, Top10.4 at 24.24 +- 1.45 and Top10.5 at 26.18 +-
  0.96 mg/L; the verbatim sentences are pinned as ``_Q_RECHARACTERIZATION`` and
  ``_Q_TOP10_TITERS``),
  and the Top10.x genotypes sit in the Fig. 6 panels, so a store of that experiment
  would hold three of its strains and guess the rest. Neither store holds any of it; a
  later branch can add it whole if the authors' numbers are found released.
- Additional file 1: Fig. S1 (the biosensor dose-response over 0 to 100 mg/L naringenin,
  n = 5), Fig. 6's predicted titers and Table S3's ANN frequencies are a figure image
  and model output, not released per-strain measurements.

The duplicated tables of the Additional file are a WORD artifact, not a duplicated
release: every Table S1 fragment sits inside an ``mc:AlternateContent`` element, once in
its ``mc:Choice`` branch and once in the ``mc:Fallback`` branch that renders the same
text box for older readers. :func:`read_si_tables` parses both branches and refuses the
file unless they are identical, then reads the ``mc:Choice`` copy.
"""

from __future__ import annotations

import argparse
import hashlib
import logging
import os
import os.path as osp
import shutil
from collections.abc import Callable, Hashable, Iterable, Sequence
from pathlib import Path
from typing import Any, ClassVar, Final, Literal
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import pandas as pd
from pydantic import BaseModel, ConfigDict
from tqdm import tqdm

from torchcell.data import (
    ExperimentDataset,
    Organism,
    check_manifest_pin,
    link_verified,
    post_process,
    verify_raw_files,
    verify_sha256,
)
from torchcell.datamodels.compound_identity import resolved_compound
from torchcell.datamodels.schema import (
    BiosensorFluorescenceExperiment,
    BiosensorFluorescenceExperimentReference,
    BiosensorFluorescencePhenotype,
    Concentration,
    ConcentrationUnit,
    CultureEnvironment,
    CultureFormat,
    EndpointRule,
    Environment,
    Experiment,
    ExperimentReference,
    Genotype,
    HeterologousPathwayPerturbation,
    Localization,
    Media,
    MediaComponent,
    MediaComponentRole,
    ProductTiterExperiment,
    ProductTiterExperimentReference,
    ProductTiterPhenotype,
    Publication,
    ReporterReadout,
    SampleUnit,
    StrainBackground,
    Temperature,
)
from torchcell.datasets.bacteria_common import assembly_reference
from torchcell.datasets.dataset_registry import register_dataset
from torchcell.literature.manifest import (
    ROLE_PAPER_OCR,
    ArtifactRecord,
    Manifest,
    ProcessingRecord,
)
from torchcell.verification.levels import (
    l0_structural,
    l1_count,
    l2_value_fidelity,
    l3_convention,
    l4_cross_source,
)
from torchcell.verification.report import LevelResult, Provenance, VerificationReport
from torchcell.verification.sourced import (
    ProvenanceGap,
    ProvenanceGapReason,
    SourcedValue,
)

log = logging.getLogger(__name__)

# --------------------------------------------------------------------------- #
# Provenance anchors
# --------------------------------------------------------------------------- #
CITATION_KEY: Final = "vanbremptBiosensordrivenModelbasedOptimization2022"
DOI: Final = "10.1186/s12934-022-01775-8"
PMCID: Final = "PMC8962593"
PUBMED_ID: Final = "35331231"
TITLE: Final = (
    "Biosensor-driven, model-based optimization of the orthogonally expressed "
    "naringenin biosynthesis pathway"
)
RAW_DIR_REL: Final = f"torchcell-raw/{CITATION_KEY}"
RETRIEVED_AT: Final = "2026-12-09"

#: The Additional file as PMC serves it, the per-strain release (Tables S1 to S3).
SI_DOCX: Final = "si/si1.docx"
SI_DOCX_SHA256: Final = (
    "30d54b762d26b70a300ebead64f897455b67a48de0587c36ee8d7463820a31be"
)
SI_DOCX_URL: Final = (
    "https://pmc-oa-opendata.s3.amazonaws.com/PMC8962593.1/"
    "12934_2022_1775_MOESM1_ESM.docx"
)
#: The MinerU OCR of the article PDF, the anchor of every paper quote.
PAPER_MD: Final = "paper.md"
PAPER_MD_SHA256: Final = (
    "971ac4b89902d46f38abf1a104b46f9a6823f7a69fc62f51c056c91bfc9f4c26"
)
PAPER_PDF: Final = "paper.pdf"
PAPER_PDF_SHA256: Final = (
    "ee640d9ccdaed46bd6e7897ac663df6ea63df23bc7b371f3c0819ad37893343f"
)
MINERU_VERSION: Final = "4.2.3"

# --------------------------------------------------------------------------- #
# Verbatim quotes (MinerU OCR of the article; the Additional file's own runs)
# --------------------------------------------------------------------------- #
_Q_HOST = (
    "The E. coli MG1655 strain bearing the heterologous $\\sigma^{\\mathrm{B}}$ in the "
    "genome [8] was used for all further experiments requiring production pathway "
    "expression."
)
_Q_SIGMA_B = (
    "A strain harboring the heterologous sigma factor B (σ<sup>B</sup>) from "
    "Bacillus subtilis in the genome (inserted in the rpoS operon) [8], was "
    "cotransformed with the naringenin biosynthetic pathway library and the "
    "naringenin-responsive biosensor plasmid (pSynSens1.100) [36]."
)
_Q_COTRANSFORM = (
    "freshly made electrocompetent E. coli MG1655 cells were first transformed with "
    "pSynSens1.100, after which cells were made competent again for electroporation "
    "with the GG assembly mix containing the pathway variants."
)
_Q_MEDIUM_853 = (
    "853 medium was composed of 10 g bacto-tryptone, 5 g yeast extract, "
    "1  g glucose, 5  g NaCl, 0.7 g  $K_{2}HPO_{4}$ and 0.3  g "
    "$\\mathrm{KH_{2}PO_{4}}$ in 1 L water."
)
_Q_ANTIBIOTICS = (
    "The relevant antibiotics were added to the media, kanamycin (50 µg/mL), "
    "chloramphenicol (25 µg/mL) and ampicillin (100 µg/mL)."
)
_Q_SCREEN_CULTURE = (
    "Library screening was performed by randomly picking single colonies by hand after "
    "transformation, and incubation in 150 µL 853 medium in sterile 96-well "
    "flatbottomed black MTPs (Greiner Bio-One, Vilvoorde, Belgium), enclosed by a "
    "Breath-Easy sealing membrane (Sigma-Aldrich) for 24 h at "
    "$30^{\\circ}\\mathrm{C}$ while shaking (800 rpm in a Compact Digital "
    "Microplate Shaker, ThermoFisher Scientific)."
)
_Q_PLATE_READER = (
    "The optical density at 600 nm $(\\mathrm{OD}_{600})$ and biosensor produced "
    "FL was measured (mKate2, excitation: 588 nm and emission: 633 nm) in a "
    "Tecan Infinite M200 Pro plate reader."
)
_Q_FL_CORRECTION = (
    "The reported values were obtained by first correcting FL and "
    "$\\mathrm{OD}_{600}$ for growth medium (blank) and subsequently, calculating the "
    "FL over $\\mathrm{OD}_{600}$ ratio:"
)
_Q_EXTRACTION = (
    "To prepare the samples for product quantification after incubation, 100 µL "
    "of the MTP cultures was transferred to 1.5 mL tubes and product was "
    "extracted with double volume of ethyl acetate by vigorous shaking for 3 min "
    "at 1600 rpm in a BioShake iQ (QInstruments) shaker. Subsequently, the "
    "organic layer was isolated and evaporated to dryness. The remaining products were "
    "dissolved in ethanol for UPLC-UV analysis."
)
_Q_UPLC = (
    "Naringenin and p-coumaric acid were quantified using a Waters Acquity UPLC "
    "H-Class system connected to an ACQUITY TUV-detector operating at 30 °C and "
    "290  nm."
)
_Q_SEQ_FAILED = "For one out of the 35 observations, sequencing was unsuccessful."
_Q_TITER_RANGE = (
    "Of the selected strains, the naringenin titer in the MTP-scale cultures was "
    "determined through UPLC analysis and ranged from 1.52 to 27.03 mg/L (see "
    "Fig. 3B)."
)
_Q_SCREEN_SIZE = (
    "190 colonies was screened on a microtiter plate (MTP)- scale and simultaneously "
    "the naringenin-responsive biosensor was characterized."
)
#: ``\xa0`` is the no-break space the OCR writes before a unit; the quotes keep it.
_Q_RECHARACTERIZATION = (
    "Reference strain 135 produced 27.03\xa0 mg/L naringenin (n = 1) in the "
    "biosensor-driven screening process, while the same pathway results in, "
    "respectively, 16.12 ± 1.76\xa0 mg/L (n = 5) in this experiment."
)
_Q_TOP10_TITERS = (
    "The measured titers of Top10.4 and Top10.5 are 24.24 ± 1.45 and 26.18 ± 0.96\xa0 "
    "mg/L, which are closely in line with their PLS regression model predictions of "
    "26.50 and 24.53\xa0 mg/L, respectively, showing the potential of this model."
)
_Q_SELECTION = (
    "To obtain a quality dataset to train the mathematical models while maintaining "
    "the practical feasibility of further analysis, the selection was restricted to 35 "
    "strains."
)
_Q_GENOTYPING = (
    "To determine the genotype of the 35 fluorescencebased selected library strains, "
    "first, cells from the MTP cultures were streaked on agar plates lacking the "
    "anti-biotic required to sustain replication of the biosensor carrying plasmid. "
    "Next, single colonies were cultured for plasmid isolation and subsequent Sanger "
    "sequencing (Macrogen Inc., Amsterdam, The Netherlands). Sequence alignment was "
    "used to determine the pathway architectures."
)
_Q_BIOSENSOR_ALONE = (
    "The biosensor was also characterized on its own (E. coli MG1655 + "
    "pSynSens1.100), simultaneously with the screening process and in similar manner, "
    "with addition of the indicated naringenin concentrations to the medium."
)
_Q_PLASMID_SEQUENCE = (
    "The complete annotated nucleotide sequence (genbank format) of the assembled "
    "naringenin biosynthesis pathway Top10.4 is given in Additional file 1: "
    "Fig. S12, which is representative for all pathway variants only differing in "
    "promoter [8] and CDS (see Table 2)."
)
_Q_EXPRESSION_VECTOR = "| pBR322 | Pathway expression vector | ~15-20 | Kan | [34] |"
_Q_BIOSENSOR_PLASMID = (
    "| pSC101 | pSynSens1.00 - naringenin-responsive biosen-sor | ~5 | Chlor | [36] |"
)
_Q_TABLE2_TAL = (
    "| RgTAL | Rhodotorula glutinis | Tyrosine ammonia-lyase | 4.3.1.23 | (19) | "
    "[19, 22, 63-65] |\n| FjTAL | Flavobacterium johnsoniae |  |  | This study | [66] |"
)
_Q_TABLE2_REST = (
    "| Pc4CL | Petroselinum crispum | 4-coumaroyl-CoA ligase | 6.2.1.12 | (19) | "
    "[19, 22, 63, 67, 68] |\n| At4CL | Arabidopsis thaliana |  |  | "
    "iGEM2014:BBa_K1497016 | [21] |\n| PhCHS | Petunia hybrida | Chalcone synthase | "
    "2.3.1.74 | (19) | [19, 22, 63, 67, 68] |\n| GhCHS | Gerbera hybrida |  |  | "
    "iGEM2014:BBa_K1497016 | [69] |\n| MsCHI | Medicago sativa | Chalcone isomerase | "
    "5.5.1.6 | (19) | [19, 22, 63, 68] |\n| PhCHI | Petunia hybrida |  |  | "
    "iGEM2014:BBa_K1497016 | [67, 68] |"
)

#: Quotes that live in the Additional file's own text runs rather than in the article.
_Q_SI_CAPTION = (
    "Additional file 1: Table S1: Pathway architecture of the strains selected through "
    "the biosensor-driven combinatorial engineering process. The naringenin titer "
    "determined by UPLC analysis and the biosensor output is also given for each "
    "strain (n = 1)."
)
_Q_SI_LEGEND_NA = "NA: not applicable, failed sequencing"
_Q_SI_FOOTNOTE_OUTLIER = (
    "a Suspected biological outlier based on further characterization."
)

PAPER_QUOTES: Final[tuple[str, ...]] = (
    _Q_HOST,
    _Q_SIGMA_B,
    _Q_COTRANSFORM,
    _Q_MEDIUM_853,
    _Q_ANTIBIOTICS,
    _Q_SCREEN_CULTURE,
    _Q_PLATE_READER,
    _Q_FL_CORRECTION,
    _Q_EXTRACTION,
    _Q_UPLC,
    _Q_SEQ_FAILED,
    _Q_TITER_RANGE,
    _Q_SCREEN_SIZE,
    _Q_RECHARACTERIZATION,
    _Q_TOP10_TITERS,
    _Q_SELECTION,
    _Q_GENOTYPING,
    _Q_BIOSENSOR_ALONE,
    _Q_PLASMID_SEQUENCE,
    _Q_EXPRESSION_VECTOR,
    _Q_BIOSENSOR_PLASMID,
    _Q_TABLE2_TAL,
    _Q_TABLE2_REST,
)
SI_QUOTES: Final[tuple[str, ...]] = (
    _Q_SI_CAPTION,
    _Q_SI_LEGEND_NA,
    _Q_SI_FOOTNOTE_OUTLIER,
)

_METHODS_MEDIA = "Methods, 'Media, strains and plasmid construction'"
_METHODS_SCREEN = "Methods, 'Library screening and characterization'"
_METHODS_ANALYTICS = "Methods, 'Analytical methods'"
_RESULTS_SCREEN = "Results, 'Biosensor-driven combinatorial pathway engineering'"


def _paper(
    value: Any, quote: str, *, page: str, note: str | None = None
) -> SourcedValue:
    """Bind a value to a verbatim quote of the pinned article OCR."""
    return SourcedValue(
        value=value,
        quote=quote,
        note=note,
        provenance=Provenance(
            source_uri=PAPER_MD,
            citation_key=CITATION_KEY,
            sha256=PAPER_MD_SHA256,
            method="MinerU OCR of the publisher PDF (raw mirror)",
            page=page,
            retrieved=RETRIEVED_AT,
        ),
    )


def _si(value: Any, quote: str, *, page: str, note: str | None = None) -> SourcedValue:
    """Bind a value to a verbatim text run of the pinned Additional file."""
    return SourcedValue(
        value=value,
        quote=quote,
        note=note,
        provenance=Provenance(
            source_uri=SI_DOCX,
            citation_key=CITATION_KEY,
            sha256=SI_DOCX_SHA256,
            method="Additional file 1 (.docx) read as the w:t runs of "
            "word/document.xml with the stdlib XML parser",
            page=page,
            retrieved=RETRIEVED_AT,
        ),
    )


# --------------------------------------------------------------------------- #
# What the release says about itself
# --------------------------------------------------------------------------- #
HOST_STRAIN: Final = _paper(
    "MG1655", _Q_HOST, page=_METHODS_MEDIA, note="the chassis of every stored record"
)
SIGMA_B_INSERTION: Final = _paper(
    "sigma factor B from Bacillus subtilis, inserted in the rpoS operon",
    _Q_SIGMA_B,
    page=_RESULTS_SCREEN,
    note="the one genomic edit the platform strain carries beyond MG1655",
)
BIOSENSOR_PLASMID: Final = _paper(
    "pSynSens1.100",
    _Q_COTRANSFORM,
    page=_METHODS_SCREEN,
    note="present in every screened strain and in the platform strain alike",
)
SELECTED_STRAINS: Final = _paper(35, _Q_SELECTION, page=_RESULTS_SCREEN)
SEQUENCING_FAILURES: Final = _paper(1, _Q_SEQ_FAILED, page=_RESULTS_SCREEN)
EXPRESSION_VECTOR_COPIES: Final = _paper(
    15.0,
    _Q_EXPRESSION_VECTOR,
    page="Table 1",
    note="Table 1 gives the pBR322 pathway expression vector's copy number as a "
    "'~15-20' range; the conservative lower end is stored",
)
QUANTIFICATION: Final = _paper(
    "UPLC-UV (Waters Acquity UPLC H-Class, ACQUITY TUV-detector at 290 nm) of an "
    "ethyl-acetate extract of the microtiter-plate culture",
    _Q_UPLC,
    page=_METHODS_ANALYTICS,
)
SIGNAL_DEFINITION: Final = _paper(
    "mKate2 fluorescence (excitation 588 nm, emission 633 nm) read in a Tecan Infinite "
    "M200 Pro plate reader, blank-corrected and divided by the blank-corrected OD600; "
    "arbitrary units",
    _Q_PLATE_READER,
    page=_METHODS_SCREEN,
)
REPLICATES: Final = _si(
    1,
    _Q_SI_CAPTION,
    page="Additional file 1: Table S1 caption",
    note="'(n = 1)': one culture per strain, for both released columns",
)
OUTLIER_FOOTNOTE: Final = _si(
    "135",
    _Q_SI_FOOTNOTE_OUTLIER,
    page="Additional file 1: Table S1 footnote",
    note="a suspicion recorded by the authors, not a withdrawal: the value is stored",
)
FAILED_SEQUENCING_LEGEND: Final = _si(
    "NA",
    _Q_SI_LEGEND_NA,
    page="Additional file 1: Table S1 caption",
    note="what the one NA cell of the CDS rows means",
)

#: Every enzyme variant Table 2 lists, with the organism of origin it states.
VARIANT_ORGANISM: Final[dict[str, str]] = {
    "RgTAL": "Rhodotorula glutinis",
    "FjTAL": "Flavobacterium johnsoniae",
    "Pc4CL": "Petroselinum crispum",
    "At4CL": "Arabidopsis thaliana",
    "PhCHS": "Petunia hybrida",
    "GhCHS": "Gerbera hybrida",
    "MsCHI": "Medicago sativa",
    "PhCHI": "Petunia hybrida",
}
#: The four enzymatic steps, in the column order Table S1 prints them.
PATHWAY_STEPS: Final[tuple[str, ...]] = ("TAL", "4CL", "CHS", "CHI")
PATHWAY_NAME: Final = "naringenin biosynthesis"
EXPRESSION_VECTOR: Final = "pBR322"
BIOSENSOR_NAME: Final = "pSynSens1.100"
REPORTER_GENE: Final = "mKate2"
SIGNAL_UNITS: Final = (
    "blank-corrected mKate2 fluorescence divided by blank-corrected OD600, "
    "arbitrary units (Fluo/OD600 a.u.)"
)
#: The label the table's CDS row prints when the sequencing of a step failed.
FAILED_SEQUENCING = "NA"
REFERENCE_STRAIN: Final[Literal["MG1655"]] = "MG1655"
STRAIN_BACKGROUND_NAME: Final = "MG1655 rpoS::sigB (Bacillus subtilis sigma B)"


def publication() -> Publication:
    """The paper every record cites."""
    return Publication(
        pubmed_id=PUBMED_ID,
        pubmed_url=f"https://pubmed.ncbi.nlm.nih.gov/{PUBMED_ID}/",
        doi=DOI,
        doi_url=f"https://doi.org/{DOI}",
    )


# --------------------------------------------------------------------------- #
# Additional file 1: Table S1
# --------------------------------------------------------------------------- #
_W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
_W = f"{{{_W_NS}}}"
_MC_NS = "http://schemas.openxmlformats.org/markup-compatibility/2006"
_MC = f"{{{_MC_NS}}}"
#: Table S1's header row, exactly as the document prints it.
TABLE_S1_HEADER: Final[tuple[str, ...]] = (
    "Strain ID",
    "Part",
    "TAL",
    "",
    "4CL",
    "",
    "CHS",
    "",
    "CHI",
    "",
    "Nar. (mg/L)",
    "Fluo/OD600 (a.u.)",
)
#: Table S1 is printed as three text boxes; the fourth table of the file is Table S3.
TABLE_S1_FRAGMENTS: Final = 3
#: The strains the release carries, across the three fragments.
RELEASED_STRAINS: Final = 35


def _paragraph_text(paragraph: ET.Element) -> str:
    """Whitespace-normalized text of one ``w:p``, from its ``w:t`` runs."""
    return " ".join(
        "".join(node.text or "" for node in paragraph.iter(f"{_W}t")).split()
    )


def _cell_text(cell: ET.Element) -> str:
    """One ``w:tc``: its paragraphs joined by a single space."""
    return " ".join(
        part for part in (_paragraph_text(p) for p in cell.findall(f"{_W}p")) if part
    ).strip()


def _table_text(table: ET.Element) -> list[list[str]]:
    """One ``w:tbl`` as a matrix of cell strings."""
    return [
        [_cell_text(cell) for cell in row.findall(f"{_W}tc")]
        for row in table.findall(f"{_W}tr")
    ]


def read_si_tables(path: str | Path) -> list[list[list[str]]]:
    """Every table of the Additional file, in document order, read once.

    The tables sit in floating text boxes, which Word writes twice: once in the
    ``mc:Choice`` branch of an ``mc:AlternateContent`` element (the DrawingML shape) and
    once in its ``mc:Fallback`` branch (the VML shape an older reader renders). The two
    branches are the SAME table, so reading the document naively doubles every row. This
    reads both branches, refuses the file unless they are identical, and returns the
    ``mc:Choice`` copy.
    """
    root = ET.fromstring(ZipFile(path).read("word/document.xml"))
    tables: list[list[list[str]]] = []
    for alternate in root.iter(f"{_MC}AlternateContent"):
        choice = alternate.find(f"{_MC}Choice")
        fallback = alternate.find(f"{_MC}Fallback")
        if choice is None or fallback is None:
            raise RuntimeError(
                f"{path}: an mc:AlternateContent element has no Choice/Fallback pair"
            )
        chosen = [_table_text(t) for t in choice.iter(f"{_W}tbl")]
        spare = [_table_text(t) for t in fallback.iter(f"{_W}tbl")]
        if chosen != spare:
            raise RuntimeError(
                f"{path}: the Choice and Fallback copies of a text box differ; the "
                "duplication is no longer a rendering artifact"
            )
        tables.extend(chosen)
    return tables


def read_si_paragraphs(path: str | Path) -> list[str]:
    """Every non-empty paragraph of the Additional file, in document order."""
    root = ET.fromstring(ZipFile(path).read("word/document.xml"))
    seen: list[str] = []
    for paragraph in root.iter(f"{_W}p"):
        text = _paragraph_text(paragraph)
        if text and text not in seen:
            seen.append(text)
    return seen


class StrainRow(BaseModel):
    """One strain of Table S1: its four cassettes and its two released numbers."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    strain_id: str
    #: step -> the promoter label the sequencing found (``B5``)
    promoters: dict[str, str]
    #: step -> the isozyme variant the sequencing found (``FjTAL``), or ``NA``
    coding_sequences: dict[str, str]
    titer_mg_per_l: float
    fluorescence_per_od600: float
    #: the titer cell verbatim, including the ``a`` outlier footnote marker
    titer_cell: str
    #: True when a CDS cell reads ``NA``: the step's gene identity was not sequenced
    has_failed_sequencing: bool

    @property
    def storable(self) -> bool:
        """A row is storable when every one of its four cassettes names a gene."""
        return not self.has_failed_sequencing


def _number(cell: str, *, strain: str, column: str) -> float:
    """One released number, taken from a cell that may carry a footnote marker."""
    token = cell.split()[0] if cell.split() else ""
    try:
        return float(token)
    except ValueError as error:
        raise RuntimeError(
            f"Table S1 strain {strain}: the {column} cell reads {cell!r}, not a number"
        ) from error


def read_table_s1(path: str | Path) -> list[StrainRow]:
    """Table S1's 35 strains, in the order the release prints them.

    Every strain is two rows, ``Promoter`` then ``CDS``, over twelve columns. The
    structure is asserted rather than assumed: the header of each fragment, the
    Promoter/CDS pairing and the released strain count all have to hold, because a
    supplement whose table moved must stop the build instead of being read crookedly.
    """
    tables = read_si_tables(path)
    if len(tables) < TABLE_S1_FRAGMENTS:
        raise RuntimeError(
            f"{path}: {len(tables)} tables, expected at least {TABLE_S1_FRAGMENTS}"
        )
    rows: list[StrainRow] = []
    for fragment in tables[:TABLE_S1_FRAGMENTS]:
        cells = list(fragment)
        if tuple(cells[0]) == TABLE_S1_HEADER:
            cells = cells[1:]
        if len(cells) % 2:
            raise RuntimeError(
                f"{path}: a Table S1 fragment has {len(cells)} data rows, which is not "
                "a whole number of (Promoter, CDS) pairs"
            )
        for promoter_row, cds_row in zip(cells[0::2], cells[1::2], strict=True):
            if promoter_row[1] != "Promoter" or cds_row[1] != "CDS":
                raise RuntimeError(
                    f"{path}: expected a (Promoter, CDS) pair, got "
                    f"{promoter_row[1]!r} and {cds_row[1]!r}"
                )
            strain = promoter_row[0]
            promoters = {
                step: promoter_row[2 + 2 * i] for i, step in enumerate(PATHWAY_STEPS)
            }
            coding = {step: cds_row[3 + 2 * i] for i, step in enumerate(PATHWAY_STEPS)}
            unknown = sorted(
                value
                for value in coding.values()
                if value != FAILED_SEQUENCING and value not in VARIANT_ORGANISM
            )
            if unknown:
                raise RuntimeError(
                    f"{path}: strain {strain} names {unknown}, which Table 2 does not "
                    "list as enzyme variants"
                )
            rows.append(
                StrainRow(
                    strain_id=strain,
                    promoters=promoters,
                    coding_sequences=coding,
                    titer_mg_per_l=_number(
                        promoter_row[10], strain=strain, column="Nar. (mg/L)"
                    ),
                    fluorescence_per_od600=_number(
                        promoter_row[11], strain=strain, column="Fluo/OD600 (a.u.)"
                    ),
                    titer_cell=promoter_row[10],
                    has_failed_sequencing=FAILED_SEQUENCING in coding.values(),
                )
            )
    if len(rows) != RELEASED_STRAINS:
        raise RuntimeError(
            f"{path}: Table S1 holds {len(rows)} strains, expected {RELEASED_STRAINS}"
        )
    if len({row.strain_id for row in rows}) != RELEASED_STRAINS:
        raise RuntimeError(f"{path}: Table S1 repeats a strain id")
    return rows


# --------------------------------------------------------------------------- #
# Environment
# --------------------------------------------------------------------------- #
_G_PER_L = ConcentrationUnit.g_per_l


def _component(
    name: str, role: MediaComponentRole, grams_per_litre: float
) -> MediaComponent:
    """One component of 853 medium, at the amount the Methods state."""
    return MediaComponent(
        compound=resolved_compound(name),
        role=role,
        concentration=Concentration(value=grams_per_litre, unit=_G_PER_L),
        provenance=[_paper(grams_per_litre, _Q_MEDIUM_853, page=_METHODS_MEDIA)],
    )


MEDIUM_853: Final = Media(
    name="853 complex medium (Van Brempt 2022 formulation)",
    state="liquid",
    is_synthetic=False,
    components=[
        _component("bacto-tryptone", MediaComponentRole.complex_ingredient, 10.0),
        _component("yeast extract", MediaComponentRole.complex_ingredient, 5.0),
        _component("glucose", MediaComponentRole.carbon_source, 1.0),
        _component("sodium chloride", MediaComponentRole.bulk_salt, 5.0),
        _component("dipotassium hydrogen phosphate", MediaComponentRole.buffer, 0.7),
        _component("potassium dihydrogen phosphate", MediaComponentRole.buffer, 0.3),
    ],
    provenance=[_paper("853 medium", _Q_MEDIUM_853, page=_METHODS_MEDIA)],
)
"""The paper's own 853 complex medium, kept in this module.

No antibiotic is a component: the Methods state the three stocks the study used
("The relevant antibiotics were added to the media ...") without saying which of them
were in the screening medium, so naming any of them here would be this loader's
inference rather than the paper's statement.
"""

SCREEN_TEMPERATURE_C: Final = _paper(30.0, _Q_SCREEN_CULTURE, page=_METHODS_SCREEN)
SCREEN_HOURS: Final = _paper(24.0, _Q_SCREEN_CULTURE, page=_METHODS_SCREEN)
SCREEN_VOLUME_UL: Final = _paper(150.0, _Q_SCREEN_CULTURE, page=_METHODS_SCREEN)
SCREEN_SHAKING_RPM: Final = _paper(800.0, _Q_SCREEN_CULTURE, page=_METHODS_SCREEN)
SCREEN_VESSEL: Final = _paper(
    "96-well flat-bottomed black MTP (Greiner Bio-One), sealed with a Breath-Easy "
    "membrane",
    _Q_SCREEN_CULTURE,
    page=_METHODS_SCREEN,
)


def culture_format() -> CultureFormat:
    """The screening culture's physical format, as the Methods state it."""
    return CultureFormat(
        vessel=str(SCREEN_VESSEL.value),
        working_volume_ul=float(SCREEN_VOLUME_UL.value),
        shaking_rpm=float(SCREEN_SHAKING_RPM.value),
        endpoint=EndpointRule.fixed_duration,
        provenance=[SCREEN_VESSEL, SCREEN_VOLUME_UL, SCREEN_SHAKING_RPM],
        provenance_gaps=[
            ProvenanceGap(
                field="inoculum_cells",
                reason=ProvenanceGapReason.not_reported_by_primary,
                note="the wells are inoculated by picking single colonies by hand "
                f"('{_Q_SCREEN_CULTURE}'); no cell number and no inoculum OD600 is "
                "stated for them anywhere in the paper or the Additional file",
            )
        ],
    )


def titer_environment() -> CultureEnvironment:
    """The screening culture as a ``CultureEnvironment`` (the titer pair narrows it)."""
    return CultureEnvironment(
        media=MEDIUM_853,
        temperature=Temperature(value=float(SCREEN_TEMPERATURE_C.value)),
        culture_format=culture_format(),
        aerobicity="aerobic",
        duration_hours=float(SCREEN_HOURS.value),
    )


def biosensor_environment() -> Environment:
    """The same culture for the biosensor pair, whose slot is the plain ``Environment``.

    ``BiosensorFluorescenceExperiment.environment`` is not narrowed to a
    ``CultureEnvironment``, and a ``CultureEnvironment`` in an ``Environment``-typed
    slot dumps without its ``culture_format``, so the plate format would be silently
    dropped from the bytes. The honest encoding is the plain class the slot declares,
    with the format stated in the build's accounting instead.
    """
    return Environment(
        media=MEDIUM_853,
        temperature=Temperature(value=float(SCREEN_TEMPERATURE_C.value)),
        aerobicity="aerobic",
        duration_hours=float(SCREEN_HOURS.value),
    )


# --------------------------------------------------------------------------- #
# Genotype
# --------------------------------------------------------------------------- #
def strain_background() -> StrainBackground:
    """The platform strain every record shares: MG1655 with the genomic sigma B.

    The biosensor plasmid pSynSens1.100 is in every screened strain AND in the
    platform strain, so it belongs to the background rather than to the genotype, which
    keeps only what the screen varies (the #507 rule). ``alleles`` is empty because the
    source states the insertion in words and releases no allele designation for it.
    """
    return StrainBackground(
        name=STRAIN_BACKGROUND_NAME,
        reference_strain=REFERENCE_STRAIN,
        assembly_set="ecoli_K12_MG1655_ASM584v2",
        parents=["MG1655"],
        construction="MG1655 carrying the heterologous Bacillus subtilis sigma factor B "
        "in the rpoS operon (Bervoets 2018), co-transformed with the "
        "naringenin-responsive biosensor plasmid pSynSens1.100 (De Paepe 2018)",
        genotype_statement="E. coli MG1655 bearing the heterologous sigma-B in the "
        "genome (inserted in the rpoS operon) + pSynSens1.100",
        provenance=[HOST_STRAIN, SIGMA_B_INSERTION, BIOSENSOR_PLASMID],
    )


def placement_gap() -> ProvenanceGap:
    """The typed absence of a construct sequence for a library strain's vector."""
    return ProvenanceGap(
        field="placement",
        reason=ProvenanceGapReason.not_released_by_primary,
        looked_in=Provenance(
            source_uri=PAPER_MD,
            citation_key=CITATION_KEY,
            sha256=PAPER_MD_SHA256,
            method="MinerU OCR of the publisher PDF (raw mirror)",
            page=_METHODS_MEDIA,
            retrieved=RETRIEVED_AT,
        ),
        note="the only released construct sequence is the GenBank file of the ONE "
        f"model-predicted pathway pTop10.4 ('{_Q_PLASMID_SEQUENCE}'); no sequence, map "
        "or accession is released for any of the 35 library vectors, which differ from "
        "it in promoter and CDS",
    )


def cassette(row: StrainRow, step: str) -> HeterologousPathwayPerturbation:
    """One enzymatic step of one library strain, as its own typed perturbation.

    ``gene_namespace`` names the HOST genome the construct was built in, as the leaf
    requires; the stored gene name is the isozyme variant the release writes, which is
    not an E. coli identifier and is never resolved against the annotation.
    """
    variant = row.coding_sequences[step]
    return HeterologousPathwayPerturbation(
        systematic_gene_name=variant,
        perturbed_gene_name=variant,
        gene_namespace="ecoli_k12_mg1655_bnumber",
        pathway_name=PATHWAY_NAME,
        source_organism=VARIANT_ORGANISM[variant],
        is_heterologous=True,
        localization=Localization.episomal_replicon,
        replicon_statement="Pathway expression vector",
        construct_name=EXPRESSION_VECTOR,
        integration_locus=None,
        promoter_name=f"P_{row.promoters[step]}",
        copy_number=float(EXPRESSION_VECTOR_COPIES.value),
        strain_id=row.strain_id,
        placement=None,
        provenance_gaps=[placement_gap()],
    )


def genotype(row: StrainRow) -> Genotype:
    """One library strain's genotype: the four cassettes of its pathway."""
    if not row.storable:
        raise ValueError(
            f"strain {row.strain_id} has a cassette whose gene the sequencing did not "
            "name; it has no writable genotype"
        )
    return Genotype(perturbations=[cassette(row, step) for step in PATHWAY_STEPS])


# --------------------------------------------------------------------------- #
# Phenotypes
# --------------------------------------------------------------------------- #
def naringenin() -> Any:
    """The product and the sensed metabolite, through the shared compound layer."""
    return resolved_compound("naringenin")


_SINGLE_CULTURE_NOTE = (
    "Table S1 releases one value per strain for each column and states the replicate "
    f"design as '(n = 1)' ('{_Q_SI_CAPTION}'); a single culture has no dispersion, so "
    "the uncertainty fields are typed absences rather than a zero"
)


def titer_phenotype(titer_mg_per_l: float) -> ProductTiterPhenotype:
    """One released naringenin titer, in ``ug/mL`` (1 mg/L IS 1 ug/mL exactly)."""
    return ProductTiterPhenotype(
        product=naringenin(),
        titer=titer_mg_per_l,
        titer_unit=ConcentrationUnit.ug_per_ml,
        n_samples=int(REPLICATES.value),
        sample_unit=SampleUnit.biological_replicate,
        quantification_method=str(QUANTIFICATION.value),
        provenance_gaps=[
            ProvenanceGap(
                field=field,
                reason=ProvenanceGapReason.not_reported_by_primary,
                note=_SINGLE_CULTURE_NOTE,
            )
            for field in ("titer_uncertainty", "titer_uncertainty_type")
        ]
        + [
            ProvenanceGap(
                field=field,
                reason=ProvenanceGapReason.not_reported_by_primary,
                note="no yield on substrate and no volumetric productivity is released "
                "for any library strain",
            )
            for field in (
                "product_yield",
                "product_yield_unit",
                "productivity",
                "productivity_unit",
            )
        ],
    )


def titer_reference_phenotype() -> ProductTiterPhenotype:
    """The platform strain's titer: a typed absence, because none was released."""
    return ProductTiterPhenotype(
        product=naringenin(),
        titer=None,
        titer_unit=ConcentrationUnit.ug_per_ml,
        n_samples=None,
        sample_unit=None,
        quantification_method=str(QUANTIFICATION.value),
        provenance_gaps=[
            ProvenanceGap(
                field="titer",
                reason=ProvenanceGapReason.not_reported_by_primary,
                note="the reference of the screen is the platform strain without a "
                f"pathway ('{_Q_COTRANSFORM}'); no UPLC titer is released for it, and "
                "a zero would be a measurement nobody made",
            ),
            ProvenanceGap(
                field="n_samples",
                reason=ProvenanceGapReason.not_reported_by_primary,
                note="no culture of the platform strain was quantified by UPLC",
            ),
            ProvenanceGap(
                field="sample_unit",
                reason=ProvenanceGapReason.not_reported_by_primary,
                note="no culture of the platform strain was quantified by UPLC",
            ),
        ],
    )


def biosensor_phenotype(signal: float) -> BiosensorFluorescencePhenotype:
    """One released ``Fluo/OD600`` value, in the arbitrary units it was released in."""
    return BiosensorFluorescencePhenotype(
        biosensor_signal=signal,
        n_samples=int(REPLICATES.value),
        sample_unit=SampleUnit.biological_replicate,
        sensed_metabolite=naringenin(),
        sensor_name=BIOSENSOR_NAME,
        reporter_gene=REPORTER_GENE,
        readout=ReporterReadout.plate_reader_fluorescence,
        signal_units=SIGNAL_UNITS,
        provenance_gaps=[
            ProvenanceGap(
                field=field,
                reason=ProvenanceGapReason.not_reported_by_primary,
                note=_SINGLE_CULTURE_NOTE,
            )
            for field in (
                "biosensor_signal_uncertainty",
                "biosensor_signal_uncertainty_type",
            )
        ],
    )


def biosensor_reference_phenotype() -> BiosensorFluorescencePhenotype:
    """The platform strain's signal: a typed absence, because none was released."""
    return BiosensorFluorescencePhenotype(
        biosensor_signal=None,
        n_samples=None,
        sample_unit=None,
        sensed_metabolite=naringenin(),
        sensor_name=BIOSENSOR_NAME,
        reporter_gene=REPORTER_GENE,
        readout=ReporterReadout.plate_reader_fluorescence,
        signal_units=SIGNAL_UNITS,
        provenance_gaps=[
            ProvenanceGap(
                field="biosensor_signal",
                reason=ProvenanceGapReason.not_reported_by_primary,
                note="the platform strain WAS read with the same sensor in the same "
                f"screen ('{_Q_BIOSENSOR_ALONE}'), but only as the dose-response curve "
                "of Additional file 1: Fig. S1, an image; no number for it is printed "
                "in the paper or the Additional file, and a zero would assert that a "
                "biosensor strain does not fluoresce",
            ),
            ProvenanceGap(
                field="n_samples",
                reason=ProvenanceGapReason.not_reported_by_primary,
                note="no replicate design is released for an unreleased value",
            ),
            ProvenanceGap(
                field="sample_unit",
                reason=ProvenanceGapReason.not_reported_by_primary,
                note="no replicate design is released for an unreleased value",
            ),
        ],
    )


# --------------------------------------------------------------------------- #
# Raw mirror
# --------------------------------------------------------------------------- #
def _data_root() -> str:
    """``DATA_ROOT`` from the environment (the mirror and the build tree live there)."""
    return os.environ["DATA_ROOT"]


def raw_mirror_dir(data_root: str | None = None) -> Path:
    """``$DATA_ROOT/torchcell-raw/<citation key>``."""
    return Path(data_root or _data_root()) / RAW_DIR_REL


def library_mirror_dir(data_root: str | None = None) -> Path:
    """``$DATA_ROOT/torchcell-library/<citation key>``: where the OCR is produced."""
    return Path(data_root or _data_root()) / "torchcell-library" / CITATION_KEY


def _sha256(path: str | Path) -> str:
    """Streaming sha256 of a file."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def deposit_raw_mirror(data_root: str | None = None) -> Path:
    """Deposit the consumed OCR (``paper.md``) into the raw mirror beside ``si1.docx``.

    The pipeline deposited the Additional file with its PMC retrieval record; this
    copies the article OCR the quotes cite from the library mirror beside it and adds
    its record to ``manifest.json``, preserving every existing record exactly.
    Idempotent by sha256: a matching file is left alone and a differing one raises.
    """
    library = library_mirror_dir(data_root)
    root = raw_mirror_dir(data_root)
    verify_sha256(library / PAPER_MD, PAPER_MD_SHA256)
    manifest = Manifest.model_validate_json((root / "manifest.json").read_text())
    dest = root / PAPER_MD
    if dest.exists():
        if _sha256(dest) != PAPER_MD_SHA256:
            raise RuntimeError(f"{dest} exists with a different sha256; refusing")
    else:
        shutil.copy2(library / PAPER_MD, dest)
    if PAPER_MD not in {record.path for record in manifest.files}:
        manifest.files = [
            *manifest.files,
            ArtifactRecord(
                path=PAPER_MD,
                role=ROLE_PAPER_OCR,
                bytes=dest.stat().st_size,
                sha256=_sha256(dest),
                source=f"derived from {PAPER_PDF} (torchcell-library mirror) via "
                "MinerU OCR",
                processing=ProcessingRecord(
                    processor="torchcell.literature.ocr.ocr_pdf",
                    tool="mineru",
                    version=MINERU_VERSION,
                    params={"tier": "standard", "method": "auto", "dpi": 200},
                    input_sha256=[PAPER_PDF_SHA256],
                ),
            ),
        ]
        (root / "manifest.json").write_text(manifest.model_dump_json(indent=2))
    return root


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


#: The mirror files every build of this key reads: (relpath, raw/ name, sha256).
RAW_PINS: Final[tuple[tuple[str, str, str], ...]] = (
    (PAPER_MD, "paper.md", PAPER_MD_SHA256),
    (SI_DOCX, "si1.docx", SI_DOCX_SHA256),
)


def _link_mirror_files(raw_dir: str, pins: Iterable[tuple[str, str, str]]) -> None:
    """Link each pinned mirror file into ``raw/`` after checking it against manifest."""
    data_root = _data_root()
    manifest = load_manifest(data_root)
    os.makedirs(raw_dir, exist_ok=True)
    for relpath, filename, expected in pins:
        check_manifest_pin(relpath, manifest_sha256(manifest, relpath), expected)
        src = raw_mirror_dir(data_root) / relpath
        if not src.exists():
            raise RuntimeError(f"required raw artifact missing from mirror: {src}")
        link_verified(src, osp.join(raw_dir, filename), expected)


def verify_quotes(raw_dir: str | Path | None = None) -> dict[str, int]:
    """Re-read every verbatim quote from the pinned bytes before any value is used."""
    root = Path(raw_dir) if raw_dir is not None else raw_mirror_dir()
    paper = (root / "paper.md").read_text()
    missing = [quote for quote in PAPER_QUOTES if quote not in paper]
    if missing:
        raise RuntimeError(
            f"{len(missing)} paper quotes are not in paper.md: {missing}"
        )
    document = (root / "si1.docx") if (root / "si1.docx").exists() else (root / SI_DOCX)
    paragraphs = read_si_paragraphs(document)
    blob = "\n".join(paragraphs)
    si_missing = [quote for quote in SI_QUOTES if quote not in blob]
    if si_missing:
        raise RuntimeError(
            f"{len(si_missing)} Additional file quotes are not in si1.docx: {si_missing}"
        )
    return {"paper": len(PAPER_QUOTES), "si": len(SI_QUOTES)}


# --------------------------------------------------------------------------- #
# Accounting
# --------------------------------------------------------------------------- #
class HeldOutRow(BaseModel):
    """One released row no record holds, with the reason and the source's words."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    strain_id: str
    reason: str
    quote: str


class BuildAccounting(BaseModel):
    """Everything a reader needs to audit one build's retention arithmetic."""

    model_config = ConfigDict(extra="forbid")

    dataset: str
    released_rows: int
    candidate_records: int
    kept_records: int
    held_out: list[HeldOutRow] = []
    quotes_verified: dict[str, int] = {}
    notes: list[str] = []

    def check(self) -> None:
        """Kept plus held out must equal every released row."""
        if self.kept_records + len(self.held_out) != self.released_rows:
            raise RuntimeError(
                f"{self.dataset}: {self.kept_records} kept + {len(self.held_out)} held "
                f"out != {self.released_rows} released rows"
            )
        if self.candidate_records != self.released_rows:
            raise RuntimeError(
                f"{self.dataset}: {self.candidate_records} candidates != "
                f"{self.released_rows} released rows"
            )


def held_out_rows(rows: Iterable[StrainRow]) -> list[HeldOutRow]:
    """The released rows that have no writable genotype, each with its reason."""
    return [
        HeldOutRow(
            strain_id=row.strain_id,
            reason="a coding sequence of the pathway reads 'NA' (failed sequencing), "
            "so one perturbation of the record has no stated identity; a typed gap "
            "never stands in for the identity of a perturbation (constitution "
            "principle 2)",
            quote=f"{_Q_SEQ_FAILED} // {_Q_SI_LEGEND_NA}",
        )
        for row in rows
        if not row.storable
    ]


def _write_accounting(accounting: BuildAccounting, preprocess_dir: str) -> None:
    """Validate and write ``preprocess/build_accounting.json``."""
    accounting.check()
    os.makedirs(preprocess_dir, exist_ok=True)
    with open(osp.join(preprocess_dir, "build_accounting.json"), "w") as handle:
        handle.write(accounting.model_dump_json(indent=2))


_SHARED_NOTES: Final[tuple[str, ...]] = (
    "the two released columns of Table S1 are two physical measurements of one "
    "culture, so they are two stores: the UPLC titer and the biosensor fluorescence",
    "the Results state the titers 'ranged from 1.52 to 27.03 mg/L' while Table S1 "
    "prints one decimal and a lowest value of 1.4; the stored numbers are Table S1's, "
    "the per-strain release, and the prose range is not stored anywhere",
    "no antibiotic is a medium component: the Methods state the three stocks without "
    f"saying which were in the screening medium ('{_Q_ANTIBIOTICS}')",
    "strain 135's titer carries the table's 'a' footnote, 'Suspected biological "
    "outlier based on further characterization'; a suspicion is not a withdrawal, so "
    "the value is stored as printed",
    "the Additional file prints every Table S1 fragment twice (the Choice and Fallback "
    "branches of one text box); the reader asserts the two copies are identical and "
    "reads one, which is a rendering artifact and not a duplicated release",
    "155 of the 190 screened colonies have no released number: the screen read all of "
    f"them ('{_Q_SCREEN_SIZE}') but only the 35 selected strains are printed in Table "
    "S1; the rest exist as the sorted curve of Fig. 3A, an image, so no per-colony "
    "value is available to store",
    "the Fig. 7 re-characterization of strains 135, 220 and 133, the NarRef reference "
    "and the six constructed Top10.x pathways in two media, and the 1.5 L batch "
    "fermentation (286 mg/L), are a second experiment at another scale whose "
    "per-strain values are printed only as figure bars; the Results state three of "
    f"them in prose ('{_Q_RECHARACTERIZATION}'; '{_Q_TOP10_TITERS}') and the rest are "
    "unreleased, so neither store holds any of that experiment",
    "Additional file 1: Fig. S1 (the biosensor dose-response, n = 5), the predicted "
    "titers of Fig. 6 and the ANN frequencies of Table S3 are a figure image and model "
    "output, not released per-strain measurements, and are stored nowhere",
)


# --------------------------------------------------------------------------- #
# The datasets
# --------------------------------------------------------------------------- #
class _VanBrempt2022Dataset(ExperimentDataset):
    """Shared raw-file handling and Table S1 reading for the two released columns."""

    REFERENCE_STRAIN: ClassVar[Literal["MG1655"]] = "MG1655"

    @property
    def raw_file_names(self) -> list[str]:
        """The deposited mirror files this build reads."""
        return [name for _relpath, name, _sha in RAW_PINS]

    def download(self) -> None:
        """Link the pinned mirror files into ``raw/`` after verifying each one."""
        deposit_raw_mirror()
        _link_mirror_files(self.raw_dir, RAW_PINS)

    def _prepare(self) -> tuple[list[StrainRow], dict[str, int]]:
        """Verify the pinned bytes and the quotes, then read Table S1."""
        verify_raw_files(self.raw_dir, {name: sha for _relpath, name, sha in RAW_PINS})
        quotes = verify_quotes(self.raw_dir)
        rows = read_table_s1(osp.join(self.raw_dir, "si1.docx"))
        return rows, quotes

    def preprocess_raw(self, df: Any, preprocess: dict[str, Any] | None = None) -> Any:
        """Preprocessing is handled inside ``process`` for both columns."""
        return df

    def create_experiment(self) -> None:
        """Experiment construction is handled inline in ``process`` for both columns."""
        raise NotImplementedError

    @staticmethod
    def _released_frame(rows: list[StrainRow]) -> pd.DataFrame:
        """Every released row, verbatim, whether or not a record holds it."""
        return pd.DataFrame(
            [
                {
                    "strain_id": row.strain_id,
                    **{f"P_{step}": row.promoters[step] for step in PATHWAY_STEPS},
                    **{
                        f"CDS_{step}": row.coding_sequences[step]
                        for step in PATHWAY_STEPS
                    },
                    "titer_cell": row.titer_cell,
                    "titer_mg_per_l": row.titer_mg_per_l,
                    "fluorescence_per_od600": row.fluorescence_per_od600,
                    "stored": row.storable,
                }
                for row in rows
            ]
        )


@register_dataset
class NaringeninTiterVanBrempt2022Dataset(_VanBrempt2022Dataset):
    """Van Brempt 2022 Table S1: the UPLC naringenin titer of each library strain."""

    organism = Organism.ecoli

    def __init__(
        self,
        root: str = "data/torchcell/naringenin_titer_vanbrempt2022",
        io_workers: int = 0,
        transform: Callable[..., Any] | None = None,
        pre_transform: Callable[..., Any] | None = None,
        **kwargs: Any,
    ) -> None:
        """Initialize with the titer column's default dev-tree root."""
        super().__init__(root, io_workers, transform, pre_transform, **kwargs)

    @property
    def experiment_class(self) -> type[Experiment]:
        """Experiment schema class produced by this dataset."""
        return ProductTiterExperiment

    @property
    def reference_class(self) -> type[ExperimentReference]:
        """Experiment-reference schema class produced by this dataset."""
        return ProductTiterExperimentReference

    @post_process
    def process(self) -> None:
        """Write one titer record per library strain whose pathway was sequenced."""
        rows, quotes = self._prepare()
        reference_genome = assembly_reference(
            self.REFERENCE_STRAIN, background=strain_background()
        )
        environment = titer_environment()
        pub = publication()

        os.makedirs(self.preprocess_dir, exist_ok=True)
        os.makedirs(self.processed_dir, exist_ok=True)
        env, interned_env = self._open_write_lmdb(osp.join(self.processed_dir, "lmdb"))
        idx = 0
        with env.begin(write=True) as txn, interned_env.begin(write=True) as itxn:
            for row in tqdm(rows, desc="vanbrempt2022-naringenin-titer"):
                if not row.storable:
                    continue
                experiment = ProductTiterExperiment(
                    dataset_name=self.name,
                    genotype=genotype(row),
                    environment=environment,
                    phenotype=titer_phenotype(row.titer_mg_per_l),
                )
                reference = ProductTiterExperimentReference(
                    dataset_name=self.name,
                    genome_reference=reference_genome,
                    environment_reference=environment,
                    phenotype_reference=titer_reference_phenotype(),
                )
                txn.put(
                    f"{idx}".encode(),
                    self._intern_record(experiment, reference, pub, itxn),
                )
                idx += 1
        env.close()
        interned_env.close()

        self._released_frame(rows).to_csv(
            osp.join(self.preprocess_dir, "released_rows.csv"), index=False
        )
        _write_accounting(
            BuildAccounting(
                dataset=self.name,
                released_rows=len(rows),
                candidate_records=len(rows),
                kept_records=idx,
                held_out=held_out_rows(rows),
                quotes_verified=quotes,
                notes=[
                    "1 mg/L IS 1 ug/mL, so the stored number is the released number "
                    "with no arithmetic applied to it",
                    "the reference is the platform strain of the same screen, whose "
                    "titer the release never prints: titer=None with a typed gap",
                    *_SHARED_NOTES,
                ],
            ),
            self.preprocess_dir,
        )
        log.info(
            "VanBrempt2022 naringenin titer: %d records of %d rows", idx, len(rows)
        )


@register_dataset
class NaringeninBiosensorVanBrempt2022Dataset(_VanBrempt2022Dataset):
    """Van Brempt 2022 Table S1: the pSynSens1.100 Fluo/OD600 of each library strain."""

    organism = Organism.ecoli

    def __init__(
        self,
        root: str = "data/torchcell/naringenin_biosensor_vanbrempt2022",
        io_workers: int = 0,
        transform: Callable[..., Any] | None = None,
        pre_transform: Callable[..., Any] | None = None,
        **kwargs: Any,
    ) -> None:
        """Initialize with the biosensor column's default dev-tree root."""
        super().__init__(root, io_workers, transform, pre_transform, **kwargs)

    @property
    def experiment_class(self) -> type[Experiment]:
        """Experiment schema class produced by this dataset."""
        return BiosensorFluorescenceExperiment

    @property
    def reference_class(self) -> type[ExperimentReference]:
        """Experiment-reference schema class produced by this dataset."""
        return BiosensorFluorescenceExperimentReference

    @post_process
    def process(self) -> None:
        """Write one biosensor record per library strain whose pathway was sequenced."""
        rows, quotes = self._prepare()
        reference_genome = assembly_reference(
            self.REFERENCE_STRAIN, background=strain_background()
        )
        environment = biosensor_environment()
        pub = publication()

        os.makedirs(self.preprocess_dir, exist_ok=True)
        os.makedirs(self.processed_dir, exist_ok=True)
        env, interned_env = self._open_write_lmdb(osp.join(self.processed_dir, "lmdb"))
        idx = 0
        with env.begin(write=True) as txn, interned_env.begin(write=True) as itxn:
            for row in tqdm(rows, desc="vanbrempt2022-naringenin-biosensor"):
                if not row.storable:
                    continue
                experiment = BiosensorFluorescenceExperiment(
                    dataset_name=self.name,
                    genotype=genotype(row),
                    environment=environment,
                    phenotype=biosensor_phenotype(row.fluorescence_per_od600),
                )
                reference = BiosensorFluorescenceExperimentReference(
                    dataset_name=self.name,
                    genome_reference=reference_genome,
                    environment_reference=environment,
                    phenotype_reference=biosensor_reference_phenotype(),
                )
                txn.put(
                    f"{idx}".encode(),
                    self._intern_record(experiment, reference, pub, itxn),
                )
                idx += 1
        env.close()
        interned_env.close()

        self._released_frame(rows).to_csv(
            osp.join(self.preprocess_dir, "released_rows.csv"), index=False
        )
        _write_accounting(
            BuildAccounting(
                dataset=self.name,
                released_rows=len(rows),
                candidate_records=len(rows),
                kept_records=idx,
                held_out=held_out_rows(rows),
                quotes_verified=quotes,
                notes=[
                    "the signal is stored in the arbitrary units it was released in; "
                    "no calibration to a naringenin concentration is published, so "
                    "nothing is converted",
                    "the environment is the plain Environment the biosensor pair "
                    "declares; the 96-well plate format is stated here rather than "
                    f"dropped silently from a narrowed class ('{_Q_SCREEN_CULTURE}')",
                    "the reference is the platform strain of the same screen, whose "
                    "signal the release never prints: biosensor_signal=None with a "
                    "typed gap",
                    *_SHARED_NOTES,
                ],
            ),
            self.preprocess_dir,
        )
        log.info(
            "VanBrempt2022 naringenin biosensor: %d records of %d rows", idx, len(rows)
        )


# --------------------------------------------------------------------------- #
# Verification (L0 to L4)
# --------------------------------------------------------------------------- #
#: Records each store holds: Table S1's 35 strains less the one strain whose pathway
#: sequencing failed, which is held out and counted in ``build_accounting.json``.
EXPECTED_RECORDS: Final = 34

#: The two released columns, each verified against the same Table S1 bytes.
VerificationFamily = Literal["titer", "biosensor"]


class FamilySpec(BaseModel):
    """What one of the two stores pins: its class, its value field and its unit."""

    model_config = ConfigDict(extra="forbid", frozen=True, arbitrary_types_allowed=True)

    dataset_name: str
    experiment: type[Experiment]
    value_field: str
    uncertainty_fields: tuple[str, str]
    unit: str
    unit_field: str
    released_column: Literal["titer_mg_per_l", "fluorescence_per_od600"]
    method: str


def family_spec(family: VerificationFamily) -> FamilySpec:
    """The pins of one store, keyed by the family name the runner passes."""
    if family == "titer":
        return FamilySpec(
            dataset_name=NaringeninTiterVanBrempt2022Dataset.__name__,
            experiment=ProductTiterExperiment,
            value_field="titer",
            uncertainty_fields=("titer_uncertainty", "titer_uncertainty_type"),
            unit=ConcentrationUnit.ug_per_ml.value,
            unit_field="titer_unit",
            released_column="titer_mg_per_l",
            method=(
                "UPLC naringenin titer of one library strain, stored in ug/mL, which "
                "is the mg/L Table S1 releases with no arithmetic applied to it"
            ),
        )
    return FamilySpec(
        dataset_name=NaringeninBiosensorVanBrempt2022Dataset.__name__,
        experiment=BiosensorFluorescenceExperiment,
        value_field="biosensor_signal",
        uncertainty_fields=(
            "biosensor_signal_uncertainty",
            "biosensor_signal_uncertainty_type",
        ),
        unit=SIGNAL_UNITS,
        unit_field="signal_units",
        released_column="fluorescence_per_od600",
        method=(
            "pSynSens1.100 Fluo/OD600 of one library strain, stored in the arbitrary "
            "units Table S1 releases it in; no calibration is published"
        ),
    )


def _stored_strain_id(experiment: dict[str, Any]) -> str:
    """The library strain label the record's four cassettes carry, asserted to be one."""
    labels = {
        str(perturbation["strain_id"])
        for perturbation in experiment["genotype"]["perturbations"]
    }
    if len(labels) != 1:
        raise AssertionError(
            f"a stored record carries {sorted(labels)} as its strain label; one "
            "record is one library strain"
        )
    return labels.pop()


def _table_s1_l4(
    records: Sequence[dict[str, Any]], spec: FamilySpec, data_root: str
) -> LevelResult:
    """L4: every stored value against Table S1, re-read from the pinned mirror bytes.

    The join key is the released strain label the cassettes carry, so no genome and no
    name resolution takes part in the comparison.
    """
    docx = raw_mirror_dir(data_root) / SI_DOCX
    verify_sha256(docx, SI_DOCX_SHA256)
    released = {row.strain_id: row for row in read_table_s1(docx)}
    shared: list[tuple[Hashable, float, float]] = []
    seen: set[str] = set()
    for record in records:
        experiment = record["experiment"]
        strain = _stored_strain_id(experiment)
        if strain not in released or strain in seen:
            raise AssertionError(
                f"stored strain {strain!r} is not one distinct row of Table S1"
            )
        seen.add(strain)
        shared.append(
            (
                (strain, spec.value_field),
                float(experiment["phenotype"][spec.value_field]),
                float(getattr(released[strain], spec.released_column)),
            )
        )
    return l4_cross_source(shared).model_copy(
        update={"name": "every_value_rejoins_its_table_s1_row"}
    )


def verify_build(
    dataset_root: str, data_root: str | None = None, *, family: VerificationFamily
) -> VerificationReport:
    """Run L0 to L4 over one built store and write its verification report.

    No rule here reads a genome: the stored gene names are the isozyme variant labels
    the release prints, and the family runner adds its own assembly containment on top.
    """
    from torchcell.verification.runners import load_records

    root = data_root or _data_root()
    spec = family_spec(family)
    records = load_records(dataset_root)
    experiments = [record["experiment"] for record in records]
    phenotypes = [experiment["phenotype"] for experiment in experiments]
    references = [record["reference"]["phenotype_reference"] for record in records]
    report = VerificationReport(
        dataset_name=spec.dataset_name,
        provenance=Provenance(
            source_uri=SI_DOCX,
            citation_key=CITATION_KEY,
            sha256=SI_DOCX_SHA256,
            method=spec.method,
        ),
    )
    report.add(l0_structural(experiments, spec.experiment.model_validate))
    report.add(l1_count(len(records), EXPECTED_RECORDS))
    report.add(
        l2_value_fidelity(
            [float(phenotype[spec.value_field]) for phenotype in phenotypes],
            minimum=0.0,
        )
    )
    units = {str(phenotype[spec.unit_field]) for phenotype in phenotypes}
    report.add(
        l3_convention(
            "every_value_is_on_the_unit_its_column_released",
            units == {spec.unit},
            detail=f"stored units {sorted(units)}; no released value was scaled",
        )
    )
    report.add(
        l3_convention(
            "a_single_culture_carries_typed_gaps_instead_of_a_zero_spread",
            all(
                phenotype[field] is None
                and field in {gap["field"] for gap in phenotype["provenance_gaps"]}
                for phenotype in phenotypes
                for field in spec.uncertainty_fields
            ),
            detail=f"Table S1 releases one value per strain ('{_Q_SI_CAPTION}')",
        )
    )
    report.add(
        l3_convention(
            "the_platform_strain_reference_is_a_declared_absence",
            all(
                reference[spec.value_field] is None
                and spec.value_field
                in {gap["field"] for gap in reference["provenance_gaps"]}
                for reference in references
            ),
            detail="no number is released for the platform strain, so the reference "
            "carries a typed gap rather than a zero",
        )
    )
    report.add(_table_s1_l4(records, spec, root))
    out = osp.join(dataset_root, "preprocess", "verification_report.json")
    with open(out, "w") as handle:
        handle.write(report.model_dump_json(indent=2))
    return report


def main() -> None:
    """Build both stores from the pinned mirror (development entry point)."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=os.path.join(_data_root(), "data/torchcell"))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    titer = NaringeninTiterVanBrempt2022Dataset(
        root=osp.join(args.root, "naringenin_titer_vanbrempt2022")
    )
    biosensor = NaringeninBiosensorVanBrempt2022Dataset(
        root=osp.join(args.root, "naringenin_biosensor_vanbrempt2022")
    )
    log.info("titer records: %d; biosensor records: %d", len(titer), len(biosensor))


if __name__ == "__main__":
    main()
