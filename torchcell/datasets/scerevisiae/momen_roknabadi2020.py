# torchcell/datasets/scerevisiae/momen_roknabadi2020
# [[torchcell.datasets.scerevisiae.momen_roknabadi2020]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/datasets/scerevisiae/momen_roknabadi2020
# Test file: tests/torchcell/datasets/scerevisiae/test_momen_roknabadi2020.py
r"""Momen-Roknabadi 2020 inducible CRISPRi library: per-replicate gene depletion scores.

Momen-Roknabadi, Oikonomou, Zegans & Tavazoie 2020 (Commun Biol 3:723,
doi:10.1038/s42003-020-01452-9; PMID 33247197; PMC7695836) built a genome-wide,
ATc-INDUCIBLE CRISPRi library for S. cerevisiae: one plasmid (amPL43, a pRS416
derivative whose URA3 marker is replaced by HIS3) carrying TetR, a tetO-modified RPR1
promoter driving one gRNA and dCas9-Mxi1, transformed into BY4741. The pooled library
(> 51,000 designed gRNAs, 6-12 per ORF) was grown as individual colonies in a SEMISOLID
0.35% SeaPrep agarose gel, and each guide's abundance read out by amplicon sequencing.

RECORD = one (sheet x ORF x biological replicate)
``StrainEnvironmentResponseExperiment``,
one per released replicate cell of Supplementary Data 5 (``si/si8.xls``):

- GENOTYPE: a ``CrisprInterferencePerturbation`` on the row's ORF, stored AS RELEASED
  (#1045, owner rule 2026-10-12: no genome is consulted; the release gives only the
  systematic name, so ``perturbed_gene_name`` is that same string). Its
  ``CrisprConstruct`` carries the effector ``dCas9-Mxi1``; ``guide_sequence`` and
  ``n_guides`` stay None because a GENE-level score aggregates the gene's most
  effective three gRNAs and the release does not say which, nor how many of the gene's
  gRNAs were present in that sample (Supplementary Fig. 4 shows the per-sample
  distribution).
- ENVIRONMENT: one of the three semisolid arms the release names in its own column
  labels (Supplementary Data 4, ``si/si7.csv``): ``SC-His-ATc``, ``SC-His+ATc`` and
  ``SC-His-Ade-Arg+ATc``. SC-His is the shared ``media.SC`` minus L-histidine (the
  HIS3 plasmid selection) and SC-His-Ade-Arg additionally minus adenine and
  L-arginine, each gelled with 0.35% SeaPrep agarose. ATc rides as a
  ``SmallMoleculePerturbation`` at 0.25 ug/mL (the paper's 250 ng/mL).
- PHENOTYPE: ``measurement_type=z_score``, ``assay_type=pooled_competitive_growth_barcode``,
  ``n_samples=1``, ``sample_unit=biological_replicate``, ``replicate_id`` = the released
  column's replicate token (``Rep_1`` ...), ``screen_id`` = the released SHEET name, and
  ``environment_response`` = the released cell, verbatim. Negative = depleted.
- REFERENCE: the comparison's CONTROL arm with the same readout at zero, on a
  ``StrainReferenceGenome`` for BY4741 whose background alleles are pending-review
  gaps naming Brachmann 1998 (the paper states the strain name and no genotype).
  ``n_samples`` is the number of ``<arm> Rep <k>`` columns Supplementary Data 4
  carries for that arm (3 for SC-His-ATc, 5 for SC-His+ATc), read from the pin.

THE THREE SCORE SHEETS, each its own comparison and its own ``screen_id``:

1. ``Induced versus Uninduced`` -- 6,618 ORFs x 3 replicates: SC-His+ATc against
   SC-His-ATc, the dosage-sensitivity outgrowth ("the outgrowth experiment (SC-HIS
   $+ \mathrm { A T c }$ vs SC-HIS -ATc)"). Three replicates, matching the three
   ``SC-His-ATc Rep`` columns of Supplementary Data 4.
2. ``Adenine_Arginine_All_gRNAs`` -- 6,650 ORFs x 5 replicates: SC-His-Ade-Arg+ATc
   against SC-His+ATc ("we quantified the depletion of gRNAs in the
   arginine/adenine/histidine drop-out media against the histidine drop-out media
   control"), over all of a gene's gRNAs.
3. ``Adenine_Arginine_PAM_0_150`` -- 6,423 ORFs x 5 replicates: the SAME comparison
   restricted to gRNAs whose PAM lies 0-150 bp upstream of the TSS (Supplementary Data
   5 sheet 3). It is a second measurement of the same (gene, condition) over a
   different guide set, not a duplicate: ``screen_id`` and ``units`` keep the two
   apart.

A MEDIA-LABEL CONFLICT IS SERVED AS RELEASED. The Methods name the three inoculated
media "A) SC-His with ATc, B) SC-His-Arg-Ade with ATc C) SC-His-Arg-Ade without ATc",
while the released data columns name ``SC-His-ATc``, ``SC-His+ATc`` and
``SC-His-Ade-Arg+ATc``, and the Methods' random-forest paragraph calls the induced /
uninduced comparison "SC-HIS +ATc vs SC-HIS -ATc". The uninduced arm is therefore
served as SC-His without ATc, which is what the DATA's own column label and the
random-forest sentence say; the Methods sentence's "C)" is quoted in
``UNINDUCED_ARM``'s note so the disagreement stays visible.

NOT STORED, and why (``preprocess/dropped_records.json`` is the accounting):

- the ``*_Depletion_Score_Average`` column of each sheet (6,618 + 6,650 + 6,423 =
  19,691 cells). It is the authors' Stouffer combination of the replicate cells stored
  here ("The gene scores $z$ scores) for the replicates were then averaged using
  Stouffer's method"), and ``process()`` RE-DERIVES it on every build: the released
  average equals ``sum(replicates) / sqrt(number of released replicates)`` to within
  1.3e-06 on all 19,691 rows, so storing it would store a function of the stored
  records.
- the ``Non-essential-Genes`` sheet (1,705 rows, read with no header row because its
  first data row is in the header): a HIT LIST of non-essential genes that show
  dosage sensitivity, with the literature reference for 76% of them, and no measured
  value of its own. ``process()`` checks that all 1,705 ORFs are among the ORFs stored
  from sheet 1, so nothing measured is lost by not storing the list.
- a replicate cell whose released content is the text ``nan`` rather than a number
  (3,767 of 85,219: 308 in sheet 1, 1,339 in sheet 2, 2,120 in sheet 3). The authors
  wrote ``nan`` where the gene has no score in that replicate, so there is no number
  to store. No cell is blank and none is infinite; ``process()`` refuses an infinite
  cell rather than counting it here.

OTHER RELEASED FILES OF THIS PAPER, not inputs to this dataset: Supplementary Data 1
(``si4.xlsx``, the raw qPCR Ct / ddCt tables behind Fig. 1b-c for ERG11, ERG25 and
SEC14 -- an expression readout of three genes, a different phenotype family), Data 2
(``si5.csv``, the 56,267 designed library spacers), Data 3 (``si6.csv``, the 499
synthetic randomly shuffled control spacers), Data 6 (``si9.csv``, the essential /
haploinsufficient / non-essential / Ade-Arg gene category lists taken from
Deutschbauer 2005 and Giaever 2002) and Data 7 (``si10.csv``, primers). Supplementary
Data 4 (``si7.csv``) IS read, for its column labels only: the arm names and the
replicate count of each arm, which is where each reference's ``n_samples`` comes from.

SOURCED VALUES are module-level ``SourcedValue``s anchored to the sha256 of
``momen-roknabadiInducibleCRISPRInterference2020/paper.md`` (the MinerU OCR of the
publisher PDF in the ``torchcell-library`` mirror). The screen's temperature,
aerobicity, vessel and agitation are typed ``ProvenanceGap``s: the semisolid protocol
says the gelled media go to "30 $^ \circ \mathrm { C }$ or $3 7 ^ { \circ }
\mathrm { C }$ incubator", which states no screen temperature, and no vessel,
agitation or oxygenation is described for the 250 mL gels. The Ade/Arg comparison's
exposure time is a gap for the same reason: the 24 h is stated for the induced /
uninduced outgrowth only.
"""

from __future__ import annotations

import json
import logging
import math
import os
import os.path as osp
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pandas as pd
from pydantic import BaseModel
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
from torchcell.datamodels.media import SC, dropout
from torchcell.datamodels.schema import (
    AssayType,
    Concentration,
    ConcentrationUnit,
    CrisprConstruct,
    CrisprInterferencePerturbation,
    CultureEnvironment,
    CultureFormat,
    EndpointRule,
    EnvironmentResponsePhenotype,
    Experiment,
    ExperimentReference,
    Genotype,
    MeasurementType,
    Media,
    MediaComponent,
    MediaComponentRole,
    PreCulture,
    PreCultureSource,
    Publication,
    SampleUnit,
    SmallMoleculePerturbation,
    StrainEnvironmentResponseExperiment,
    StrainEnvironmentResponseExperimentReference,
    StrainReferenceGenome,
)
from torchcell.datamodels.strain_background import BRACHMANN_1998, standard_background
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

DOI = "10.1038/s42003-020-01452-9"
#: PMID of PMC7695836, resolved through the PMC id converter
#: (https://pmc.ncbi.nlm.nih.gov/tools/idconv/api/v1/articles/?ids=PMC7695836).
PMID = "33247197"

CITATION_KEY = "momen-roknabadiInducibleCRISPRInterference2020"
RAW_DIR_REL = f"torchcell-raw/{CITATION_KEY}"

#: Supplementary Data 5: the gene depletion scores, one sheet per comparison.
SCORES_FILENAME = "si8.xls"
SCORES_REL = f"si/{SCORES_FILENAME}"
SCORES_SHA256 = "cb845a039a8d5415d600e5df04e2e8028cc98f0a85658c5af7ad93d4c998fd6b"
#: Supplementary Data 4: per-gRNA log2 read frequency per sample. Read for its COLUMN
#: LABELS only -- the arm names and each arm's replicate count.
FREQUENCY_FILENAME = "si7.csv"
FREQUENCY_REL = f"si/{FREQUENCY_FILENAME}"
FREQUENCY_SHA256 = "1b01c499fc43423b7fa382c233774db65c7f9bb314e793c5470fb4a980f71b90"
SI_RETRIEVED_AT = "2026-11-30"

PAPER_MD = "paper.md"
PAPER_MD_SHA256 = "b5eb7eca3bfc1fb533c534f9a654a87056684ec58026c4403fd4e90495adc006"

SHEET_INDUCTION = "Induced versus Uninduced"
SHEET_ADE_ARG_ALL = "Adenine_Arginine_All_gRNAs"
SHEET_ADE_ARG_PAM = "Adenine_Arginine_PAM_0_150"
SHEET_HITS = "Non-essential-Genes"

#: The released header of each score sheet, verbatim -- including the stray space in
#: sheet 1's third replicate column. A build reads these names and no others.
SHEET_COLUMNS: dict[str, list[str]] = {
    SHEET_INDUCTION: [
        "ORF",
        "Essential_Dosage_Sensitivity_Depletion_Score_Average",
        "Essential_Dosage_Sensitivity_Depletion_Score_Rep_1",
        "Essential_Dosage_Sensitivity_Depletion_Score_Rep_2",
        "Essential_Dosage_Sensitivity_Depletion_Score _Rep_3",
    ],
    SHEET_ADE_ARG_ALL: [
        "ORF",
        "Arg_Ade_Depletion_Score_Average",
        "Arg_Ade_Depletion_Score_Rep_1",
        "Arg_Ade_Depletion_Score_Rep_2",
        "Arg_Ade_Depletion_Score_Rep_3",
        "Arg_Ade_Depletion_Score_Rep_4",
        "Arg_Ade_Depletion_Score_Rep_5",
    ],
    SHEET_ADE_ARG_PAM: [
        "ORF",
        "Arg_Ade_Depletion_Score_Average",
        "Arg_Ade_Depletion_Score_Rep_1",
        "Arg_Ade_Depletion_Score_Rep_2",
        "Arg_Ade_Depletion_Score_Rep_3",
        "Arg_Ade_Depletion_Score_Rep_4",
        "Arg_Ade_Depletion_Score_Rep_5",
    ],
}

#: Supplementary Data 4's sample columns, grouped by the arm label they state. The
#: build asserts this mapping against the pinned file's header, so the number of
#: replicate cultures behind each arm is read from the release, not declared here.
EXPECTED_ARM_REPLICATES: dict[str, int] = {
    "Bacterial Library": 2,
    "Yeast": 5,
    "SC-His-ATc": 3,
    "SC-His+ATc": 5,
    "SC-His-Ade-Arg+ATc": 5,
}

#: Tolerance of the Stouffer re-derivation of each sheet's released average column.
STOUFFER_TOLERANCE = 1e-5


def _paper(value: Any, quote: str, *, note: str | None = None) -> SourcedValue:
    """Bind a value to a verbatim quote in the sha256-pinned paper OCR mirror."""
    return SourcedValue(
        value=value,
        quote=quote,
        note=note,
        provenance=Provenance(
            source_uri=PAPER_MD,
            citation_key=CITATION_KEY,
            sha256=PAPER_MD_SHA256,
            method="MinerU OCR of the publisher PDF (torchcell-library mirror)",
            page="Results, 'High-throughput identification of dosage-sensitive genes' / "
            "Methods, 'Strains, plasmids, and media' / 'Next-generation sequencing and "
            "analysis'",
        ),
    )


_MEDIA_QUOTE = (
    "For this study, we inoculated $2 5 0 \\mathrm { m l }$ of the following three "
    "semisolid media with a number of cells equivalent to 1 OD660 unit of the library: "
    "A) SC-His with ATc, B) SC-His-Arg-Ade with ATc C) SC-His-Arg-Ade without ATc."
)
_SEMISOLID_QUOTE = (
    "To prepare the semisolid media, $0 . 3 5 \\%$ of sea prep agarose and media mix "
    "was autoclaved, with the magnetic stir bar left in."
)
_GELLED_QUOTE = (
    "The semisolid media is chilled in an ice-bath for $^ { 1 \\mathrm { h } }$ to "
    "allow the media to gel."
)
_SCREEN_QUOTE = (
    "To this end, we inoculated semisolid media with the equivalent of 1 OD660 of the "
    "library (with an average of ${ \\sim } 4 5 0$ copies of each library member) with "
    "and without ATc induction $( 2 5 0 \\mathrm { n g / m L } )$ )."
)
_HIS3_QUOTE = (
    "For compatibility with an ongoing project in our group, we have replaced the URA3 "
    "selection marker in PRS416 with HIS3."
)

EFFECTOR = _paper(
    "dCas9-Mxi1",
    "TetR and dCas9-Mxi1 are expressed from the GPM1 and TEF1 promoters, respectively.",
    note="the library plasmid amPL43 follows Smith et al. 2016: a catalytically "
    "inactive S. pyogenes Cas9 fused to the MXI1 transcriptional repressor",
)
HOST_STRAIN = _paper(
    "BY4741",
    "The pooled plasmid library was transformed into BY4741 using the standard LiAc/ "
    "PEG method34 with minor modifications, and grown in semisolid SC-His+glu media "
    "(two or three biological replicates, Supplementary Fig. 1) for $4 8 \\mathrm { { h "
    "} }$ , pooled, and resuspended in SC-His+glu media, and frozen for future use.",
)
ATC_UG_PER_ML = _paper(
    0.25,
    _SCREEN_QUOTE,
    note="250 ng/mL, written in the schema's ug/mL. It is the only ATc dose the paper "
    "states; the drop-out arm is described only as 'SC-His-Arg-Ade with ATc', and the "
    "qPCR validation uses the same 250 ng/mL",
)
MEDIUM_SC_HIS = _paper(
    "SC-His",
    _MEDIA_QUOTE,
    note="served as the shared media.SC object minus L-histidine; histidine is "
    "withheld to select the HIS3-marked amPL43 plasmid (" + _HIS3_QUOTE + ")",
)
MEDIUM_SC_HIS_ADE_ARG = _paper(
    "SC-His-Arg-Ade",
    _MEDIA_QUOTE,
    note="served as the shared media.SC object minus L-histidine, adenine and "
    "L-arginine; the paper also writes this arm 'SC-His-Ade-Arg+ATc' in the released "
    "column labels of Supplementary Data 4",
)
GELLING_AGENT = _paper(
    {"agarose": 0.35},
    _SEMISOLID_QUOTE,
    note="SeaPrep agarose at 0.35% w/v, the gel the pooled library grows in as "
    "individual colonies; the paper writes a bare '%', recorded as w/v like every "
    "other percentage in the media library",
)
MEDIA_STATE = _paper(
    "solid",
    _GELLED_QUOTE,
    note="the authors' word is 'semisolid' (0.35% SeaPrep agarose, against ~2% agar "
    "for a plate) and Media.state has only solid, liquid and gas, so the GELLED state "
    "is stored as solid with the authors' sentence kept verbatim here; colonies form "
    "in it ('Individual yeast colonies are visible after two days growth in the "
    "semisolid media', Supplementary Figure 1)",
)
WORKING_VOLUME_UL = _paper(
    250000.0, _MEDIA_QUOTE, note="250 mL of semisolid medium per arm"
)
INOCULUM_COPIES_PER_STRAIN = _paper(
    450.0,
    _SCREEN_QUOTE,
    note="the inoculum is stated as cells per library member; the Methods use the same "
    "'1 OD660 unit of the library' for all three arms",
)
DURATION_HOURS_INDUCTION = _paper(
    24.0,
    "We grew three library replicates for $2 4 \\mathrm { h }$ , extracted plasmids "
    "from pooled samples, and prepared amplicons for nextgeneration sequencing (see "
    "Methods).",
    note="stated for the induced / uninduced outgrowth (Supplementary Data 5 sheet 1) "
    "only; the adenine/arginine drop-out comparison's exposure time is a typed gap",
)
PRE_CULTURE = _paper(
    {"source": "thaw_recovery", "duration_hours": 2.0},
    "To use the frozen stock, we add appropriate amount of thawed stock to $1 0 "
    "\\mathrm { m l }$ of media and shake for $^ { 2 \\mathrm { h } }$ at $3 0 ^ { "
    "\\circ } \\mathrm { C }$ before adding it to the semisolid media.",
    note="the frozen pooled library is thawed and recovered for 2 h in liquid medium "
    "before it goes into the gel; the medium of that 2 h step is written only as "
    "'media', so PreCulture.medium stays None",
)
BIOLOGICAL_REPLICATES = _paper(
    "biological",
    "The five separate biological replicates of the yeast library gave highly "
    "reproducible diversity and abundance (Supplementary Fig. 4 and Supplementary Data "
    "4).",
    note="each replicate column of Supplementary Data 5 is one independently "
    "transformed yeast library culture, not a repeat read of one culture",
)
ASSAY = _paper(
    AssayType.pooled_competitive_growth_barcode,
    "The short gRNA sequences can act as unique identifiers of individual strains and, "
    "like barcodes, can be quantified using next-generation amplicon sequencing.",
)
GUIDE_SCORE = _paper(
    "log(f_A) - log(f_B), f = (reads + 1) / total reads of that sample",
    "The gRNA depletion/enrichment score between sample A and B was calculated using:",
    note="the per-gRNA score; the gene score is the mean of its three most effective "
    "gRNAs, and that gene score is converted to a z score against the replicate's "
    "synthetic scrambled-gene distribution",
)
GENE_SCORE = _paper(
    "mean of the gene's three most effective gRNAs",
    "To assign a gene depletion or enrichment score, we sorted the gene log-fold "
    "change values of the gRNAs targeting a gene. Then, we averaged the highest top "
    "three values and also bottom three values. We compared the absolute numbers for "
    "the top three and the bottom three gRNAs targeting any given gene and we assigned "
    "the largest absolute value as the depletion/enrichment score for that gene.",
    note="with fewer than six gRNAs the authors slide the window, and with three or "
    "fewer they average all of them; which gRNAs entered a given gene's score is not "
    "released, which is why CrisprConstruct.guide_sequence and n_guides stay None",
)
Z_SCORE = _paper(
    MeasurementType.z_score,
    "The gene depletion scores were converted to z scores based on the distribution of "
    "synthetic scrambled genes in that replicate. The gene scores $z$ scores) for the "
    "replicates were then averaged using Stouffer\u2019s method.",
    note="each replicate column is that replicate's z score, which is why the released "
    "average column is exactly sum(replicates)/sqrt(n) (re-derived every build to "
    "within 1e-05) and is not stored",
)
UNINDUCED_ARM = _paper(
    "SC-His-ATc",
    "we collected the $\\mathrm { L o g } _ { 2 } ( \\mathrm { g R N A }$ Depletion "
    "Score) of 3507 sgRNAs corresponding to markedly depleted essential and "
    "haploinsufficient genes from the outgrowth experiment (SC-HIS $+ \\mathrm { A T c "
    "}$ vs SC-HIS -ATc).",
    note="the Methods' media list instead writes the third medium 'C) SC-His-Arg-Ade "
    "without ATc', which disagrees with the released column label 'SC-His-ATc Rep 1-3' "
    "and with this sentence; the released label and this sentence are served, and the "
    "Methods wording is recorded here so the conflict stays visible",
)
ADE_ARG_COMPARISON = _paper(
    "SC-His-Ade-Arg+ATc against SC-His+ATc",
    "As such, we quantified the depletion of gRNAs in the arginine/adenine/histidine "
    "drop-out media against the histidine drop-out media control.",
)
UPSTREAM_FILTER = _paper(
    "read frequency >= 1e-05 in either arm",
    "To calculate the depletion scores, we filtered the gRNAs to have a minimum read "
    "frequency of $1 0 ^ { - 5 }$ in either the treatment or the control group, i.e., "
    "they needed to have a minimum number of reads in the induced or the uninduced "
    "sample.",
    note="applied by the primary before release; this loader adds no filter of its own",
)

_SCREEN_METHODS_PAGE = Provenance(
    source_uri=PAPER_MD,
    citation_key=CITATION_KEY,
    sha256=PAPER_MD_SHA256,
    page="Methods, 'Strains, plasmids, and media' (the semisolid screening media)",
)


def _screen_gap(field: str, note: str) -> ProvenanceGap:
    """A ``not_reported_by_primary`` gap anchored at the screening Methods page."""
    return ProvenanceGap(
        field=field,
        reason=ProvenanceGapReason.not_reported_by_primary,
        looked_in=_SCREEN_METHODS_PAGE,
        note=note,
    )


TEMPERATURE_GAP = _screen_gap(
    "temperature",
    "no incubation temperature is stated for the screening gels: the semisolid "
    "protocol says only 'The media is transferred carefully to 30 $^ \\circ \\mathrm { "
    "C }$ or $3 7 ^ { \\circ } \\mathrm { C }$ incubator not to disrupt the gel', which "
    "names two temperatures and picks neither. The 30 C the paper does state is for the "
    "qPCR tube cultures and for the transformation, not for this screen",
)
AEROBICITY_GAP = _screen_gap(
    "aerobicity",
    "no oxygenation is described for the 250 mL semisolid gels; a gelled, unshaken "
    "culture is not the standard aerobic configuration a shaken flask is, so the axis "
    "is left unstated rather than asserted",
)
VESSEL_GAP = _screen_gap(
    "vessel",
    "the volume of medium is stated (250 mL) but the container holding the gel is not "
    "named",
)
SHAKING_GAP = _screen_gap(
    "shaking_rpm",
    "no agitation is stated for the gelled cultures; the gel is handled 'not to disrupt "
    "the gel', which describes transport rather than an incubation setting",
)
INOCULUM_OD_GAP = _screen_gap(
    "inoculum_od600",
    "the inoculum is given as an AMOUNT of cells ('a number of cells equivalent to 1 "
    "OD660 unit of the library') added to 250 mL of gel, not as the culture's starting "
    "OD600",
)
AUXOTROPH_SUPPLEMENT_GAP = _screen_gap(
    "auxotroph_supplements",
    "no supplement is named BESIDE the medium for BY4741's auxotrophies; SC itself "
    "carries leucine, methionine and uracil, and histidine is deliberately withheld to "
    "select the HIS3-marked plasmid",
)
DURATION_GAPS = [
    _screen_gap(
        "duration_hours",
        "the 24 h of the outgrowth experiment is stated for the induced / uninduced "
        "comparison only; no exposure time is reported for the adenine/arginine "
        "drop-out cultures",
    ),
    _screen_gap(
        "duration_generations",
        "no doubling count is reported for any of the screening gels",
    ),
]
GENERATIONS_GAP = _screen_gap(
    "duration_generations",
    "the outgrowth is dosed in wall-clock time (24 h); no doubling count is reported",
)
ENDPOINT_GAP = _screen_gap(
    "endpoint",
    "no read-out rule is stated for the adenine/arginine drop-out cultures: neither a "
    "duration, nor a doubling count, nor a saturation criterion",
)
_SINGLE_REPLICATE_NOTE = (
    "one biological replicate's released z score, stored verbatim: a single "
    "measurement has no dispersion. The authors' Stouffer combination over a sheet's "
    "replicates is a grouping over these records, not a field of one of them"
)


def _single_measurement_gaps() -> list[ProvenanceGap]:
    """The three dispersion gaps every n = 1 replicate record carries."""
    return [
        ProvenanceGap(
            field=field,
            reason=ProvenanceGapReason.not_applicable_single_measurement,
            note=_SINGLE_REPLICATE_NOTE,
        )
        for field in (
            "environment_response_uncertainty",
            "environment_response_uncertainty_type",
            "environment_response_se",
        )
    ]


# --------------------------------------------------------------------------- #
# Media: the two semisolid synthetic drop-out gels, built off the shared SC
# --------------------------------------------------------------------------- #
def _agarose() -> MediaComponent:
    """0.35% w/v SeaPrep agarose, the gelling agent of the semisolid media."""
    return MediaComponent(
        compound=resolved_compound("agarose"),
        role=MediaComponentRole.gelling_agent,
        concentration=Concentration(value=0.35, unit=ConcentrationUnit.percent_w_v),
        provenance=[GELLING_AGENT],
        note="SeaPrep agarose; the source writes a bare '%', recorded as w/v",
    )


def _semisolid(base: Media, name: str, provenance: list[SourcedValue]) -> Media:
    """``base`` gelled with 0.35% agarose, stored with ``state='solid'``."""
    return Media(
        name=name,
        state=MEDIA_STATE.value,
        is_synthetic=base.is_synthetic,
        base_medium=base.base_medium,
        components=[*base.components, _agarose()],
        dropouts=list(base.dropouts),
        provenance=[*provenance, MEDIA_STATE],
    )


SC_HIS_SEMISOLID: Media = _semisolid(
    dropout(SC, "L-histidine", name="SC-His"),
    "SC-His semisolid (Momen-Roknabadi 2020: SC minus L-histidine, 0.35% agarose gel)",
    [MEDIUM_SC_HIS, GELLING_AGENT],
)
"""SC minus histidine, gelled: the base arm of the screen (HIS3 plasmid selection)."""

# --------------------------------------------------------------------------- #
# Host strain
# --------------------------------------------------------------------------- #
HOST_GENOME = StrainReferenceGenome(
    species="Saccharomyces cerevisiae",
    strain=HOST_STRAIN.value,
    ploidy="haploid",
    background=standard_background(
        "BY4741",
        resolve_with=BRACHMANN_1998,
        note="the paper names the host 'BY4741' and states no genotype, so every "
        "allele of the background is a pending-review element naming Brachmann 1998, "
        "which is not mirrored",
    ),
    assembly_set=SGD_S288C_R64,
    assembly_accession=SGD_S288C_R64_GENBANK_ACCESSION,
)
"""The transformed host: BY4741 carrying the amPL43 CRISPRi plasmid.

The plasmid itself is not an allele of the background: the gRNA it carries IS the
record's perturbation, and its dCas9-Mxi1 effector rides on that perturbation's
``CrisprConstruct``.
"""


SC_HIS_ADE_ARG_SEMISOLID: Media = _semisolid(
    dropout(SC, "L-histidine", "adenine", "L-arginine", name="SC-His-Arg-Ade"),
    "SC-His-Arg-Ade semisolid (Momen-Roknabadi 2020: SC minus L-histidine, adenine and "
    "L-arginine, 0.35% agarose gel)",
    [MEDIUM_SC_HIS_ADE_ARG, GELLING_AGENT],
)
"""SC minus histidine, adenine and arginine, gelled: the drop-out arm of the screen."""


# --------------------------------------------------------------------------- #
# Arms and sheets
# --------------------------------------------------------------------------- #
class Arm(BaseModel):
    """One released culture arm: its label, its medium and whether ATc was in it."""

    label: str
    media_name: str
    induced: bool


ARM_SC_HIS_MINUS_ATC = Arm(
    label="SC-His-ATc", media_name=SC_HIS_SEMISOLID.name or "", induced=False
)
ARM_SC_HIS_PLUS_ATC = Arm(
    label="SC-His+ATc", media_name=SC_HIS_SEMISOLID.name or "", induced=True
)
ARM_SC_HIS_ADE_ARG_PLUS_ATC = Arm(
    label="SC-His-Ade-Arg+ATc",
    media_name=SC_HIS_ADE_ARG_SEMISOLID.name or "",
    induced=True,
)

_MEDIA_BY_NAME: dict[str, Media] = {
    SC_HIS_SEMISOLID.name or "": SC_HIS_SEMISOLID,
    SC_HIS_ADE_ARG_SEMISOLID.name or "": SC_HIS_ADE_ARG_SEMISOLID,
}


class SheetSpec(BaseModel):
    """What one score sheet measures: its two arms, its timing and its readout text."""

    sheet: str
    treatment: Arm
    control: Arm
    duration_hours: float | None
    units: str


_INDUCTION_UNITS = (
    "gene depletion z score of ONE biological replicate, SC-His+ATc against SC-His-ATc: "
    "the gene's log2 read-frequency change on CRISPRi induction, taken over its three "
    "most effective gRNAs and z-scored against that replicate's synthetic "
    "scrambled-gene distribution; negative = depleted on induction (dosage sensitivity)"
)
_ADE_ARG_ALL_UNITS = (
    "gene depletion z score of ONE biological replicate, SC-His-Ade-Arg+ATc against "
    "SC-His+ATc, over ALL of the gene's gRNAs: the gene's log2 read-frequency change in "
    "the adenine/arginine drop-out, taken over its three most effective gRNAs and "
    "z-scored against that replicate's synthetic scrambled-gene distribution; negative "
    "= depleted in the drop-out"
)
_ADE_ARG_PAM_UNITS = (
    "gene depletion z score of ONE biological replicate, SC-His-Ade-Arg+ATc against "
    "SC-His+ATc, over the gene's gRNAs whose PAM lies 0-150 bp upstream of the TSS: the "
    "gene's log2 read-frequency change in the adenine/arginine drop-out, taken over its "
    "three most effective such gRNAs and z-scored against that replicate's synthetic "
    "scrambled-gene distribution; negative = depleted in the drop-out"
)

SHEET_SPECS: dict[str, SheetSpec] = {
    SHEET_INDUCTION: SheetSpec(
        sheet=SHEET_INDUCTION,
        treatment=ARM_SC_HIS_PLUS_ATC,
        control=ARM_SC_HIS_MINUS_ATC,
        duration_hours=DURATION_HOURS_INDUCTION.value,
        units=_INDUCTION_UNITS,
    ),
    SHEET_ADE_ARG_ALL: SheetSpec(
        sheet=SHEET_ADE_ARG_ALL,
        treatment=ARM_SC_HIS_ADE_ARG_PLUS_ATC,
        control=ARM_SC_HIS_PLUS_ATC,
        duration_hours=None,
        units=_ADE_ARG_ALL_UNITS,
    ),
    SHEET_ADE_ARG_PAM: SheetSpec(
        sheet=SHEET_ADE_ARG_PAM,
        treatment=ARM_SC_HIS_ADE_ARG_PLUS_ATC,
        control=ARM_SC_HIS_PLUS_ATC,
        duration_hours=None,
        units=_ADE_ARG_PAM_UNITS,
    ),
}


def replicate_columns(sheet: str) -> list[str]:
    """The released per-replicate score columns of one sheet, in released order."""
    return [name for name in SHEET_COLUMNS[sheet][2:]]


def replicate_label(column: str) -> str:
    """``Rep_1`` from a released column name (the stray space of sheet 1 removed)."""
    token = column.rsplit("_Score", 1)[-1].strip()
    if not token.startswith("_Rep_"):
        raise ValueError(f"no replicate token in released column {column!r}")
    return token[1:]


def average_column(sheet: str) -> str:
    """The released Stouffer-average column of one sheet."""
    return SHEET_COLUMNS[sheet][1]


def arm_replicate_counts(columns: list[str]) -> dict[str, int]:
    """``{arm label: replicate count}`` from Supplementary Data 4's column labels.

    Each sample column is ``"<arm> Rep <k>"``; the arm is everything before the final
    ``Rep``. The count of an arm is how many sample columns carry it, which is the
    number of cultures behind that arm and so a reference's ``n_samples``.
    """
    counts: dict[str, int] = {}
    for column in columns:
        head, sep, index = column.rpartition(" Rep ")
        if not sep or not index.strip().isdigit():
            raise ValueError(
                f"Supplementary Data 4 column {column!r} is not '<arm> Rep <k>'"
            )
        counts[head.strip()] = counts.get(head.strip(), 0) + 1
    return counts


# --------------------------------------------------------------------------- #
# Raw mirror
# --------------------------------------------------------------------------- #
def _data_root() -> str:
    """``DATA_ROOT`` from the environment (the mirror + build tree live under it)."""
    return os.environ["DATA_ROOT"]


def raw_mirror_dir(data_root: str | None = None) -> Path:
    """``$DATA_ROOT/torchcell-raw/momen-roknabadiInducibleCRISPRInterference2020``."""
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
# Retention bookkeeping
# --------------------------------------------------------------------------- #
class DropRule(BaseModel):
    """One retention rule, what it covers and how many released cells it covers."""

    rule: str
    scope: str
    description: str
    n_cells: int
    per_sheet: dict[str, int] = {}


class DropLog(BaseModel):
    """Every released cell of the score sheets, stored or accounted for."""

    dataset: str
    released_replicate_cells: int
    stored_records: int
    unstored_cells: int
    rules: list[DropRule]


@register_dataset
class CrispriDepletionMomenRoknabadi2020Dataset(ExperimentDataset):
    """Momen-Roknabadi 2020 per-replicate CRISPRi gene depletion z scores."""

    organism = Organism.scerevisiae

    def __init__(
        self,
        root: str = "data/torchcell/crispri_depletion_momen_roknabadi2020",
        io_workers: int = 0,
        transform: Callable[..., Any] | None = None,
        pre_transform: Callable[..., Any] | None = None,
        **kwargs: Any,
    ) -> None:
        """Initialize; no genome is needed (every target is stored as released)."""
        super().__init__(root, io_workers, transform, pre_transform, **kwargs)

    @property
    def experiment_class(self) -> type[Experiment]:
        """Experiment schema class produced by this dataset."""
        return StrainEnvironmentResponseExperiment

    @property
    def reference_class(self) -> type[ExperimentReference]:
        """Experiment-reference schema class produced by this dataset."""
        return StrainEnvironmentResponseExperimentReference

    @property
    def raw_file_names(self) -> list[str]:
        """Supplementary Data 5 (the scores) and Data 4 (the arm labels)."""
        return [SCORES_FILENAME, FREQUENCY_FILENAME]

    def download(self) -> None:
        """Link the mirror files into ``raw/`` after verifying each against its pin."""
        data_root = _data_root()
        manifest = load_manifest(data_root)
        os.makedirs(self.raw_dir, exist_ok=True)
        for relpath, filename, expected in (
            (SCORES_REL, SCORES_FILENAME, SCORES_SHA256),
            (FREQUENCY_REL, FREQUENCY_FILENAME, FREQUENCY_SHA256),
        ):
            check_manifest_pin(relpath, manifest_sha256(manifest, relpath), expected)
            src = raw_mirror_dir(data_root) / relpath
            if not src.exists():
                raise RuntimeError(f"required raw artifact missing from mirror: {src}")
            link_verified(src, osp.join(self.raw_dir, filename), expected)
        log.info(
            "Momen-Roknabadi 2020 artifacts linked into %s (sha256 verified)",
            self.raw_dir,
        )

    def _culture_format(self, spec: SheetSpec) -> CultureFormat:
        """250 mL of gel inoculated at ~450 copies per library member.

        ``endpoint`` is ``fixed_duration`` only for the comparison whose 24 h the paper
        states; the drop-out comparison's read-out rule is a typed gap. Vessel,
        agitation and starting OD are gaps for the reasons their gap notes give.
        """
        timed = spec.duration_hours is not None
        return CultureFormat(
            vessel=None,
            working_volume_ul=WORKING_VOLUME_UL.value,
            shaking_rpm=None,
            inoculum_cells_per_strain=INOCULUM_COPIES_PER_STRAIN.value,
            inoculum_od600=None,
            endpoint=EndpointRule.fixed_duration if timed else None,
            provenance=(
                [WORKING_VOLUME_UL, INOCULUM_COPIES_PER_STRAIN]
                + ([DURATION_HOURS_INDUCTION] if timed else [])
            ),
            provenance_gaps=[VESSEL_GAP, SHAKING_GAP, INOCULUM_OD_GAP]
            + ([] if timed else [ENDPOINT_GAP]),
        )

    def _pre_culture(self) -> PreCulture:
        """The thawed frozen library, recovered 2 h in liquid medium before the gel."""
        return PreCulture(
            source=PreCultureSource.thaw_recovery,
            medium=None,
            duration_hours=2.0,
            source_label="thawed frozen pooled library, 2 h shaking at 30 C",
            provenance=[PRE_CULTURE],
        )

    def _environment(self, spec: SheetSpec, arm: Arm) -> CultureEnvironment:
        """One released arm as an environment: its gel, its ATc, its timing."""
        perturbations: list[Any] = []
        if arm.induced:
            perturbations.append(
                SmallMoleculePerturbation(
                    compound=resolved_compound("anhydrotetracycline"),
                    concentration=Concentration(
                        value=ATC_UG_PER_ML.value, unit=ConcentrationUnit.ug_per_ml
                    ),
                )
            )
        timed = spec.duration_hours is not None
        return CultureEnvironment(
            media=_MEDIA_BY_NAME[arm.media_name],
            temperature=None,
            perturbations=perturbations,
            aerobicity=None,
            duration_hours=spec.duration_hours,
            duration_generations=None,
            culture_format=self._culture_format(spec),
            pre_culture=self._pre_culture(),
            auxotroph_supplements=None,
            provenance_gaps=[
                TEMPERATURE_GAP,
                AEROBICITY_GAP,
                AUXOTROPH_SUPPLEMENT_GAP,
                *([GENERATIONS_GAP] if timed else DURATION_GAPS),
            ],
        )

    def _reference(
        self, spec: SheetSpec, environment: CultureEnvironment, n_samples: int
    ) -> StrainEnvironmentResponseExperimentReference:
        """The control arm's own zero: a gene neither depleted nor enriched -> z = 0.

        It stays the AGGREGATE over the control arm's released cultures
        (``n_samples`` = the number of ``<arm> Rep <k>`` columns Supplementary Data 4
        carries for that arm, read from the pinned file), while every experiment record
        is one replicate.
        """
        return StrainEnvironmentResponseExperimentReference(
            dataset_name=self.name,
            genome_reference=HOST_GENOME,
            environment_reference=environment.model_copy(),
            phenotype_reference=EnvironmentResponsePhenotype(
                measurement_type=Z_SCORE.value,
                assay_type=ASSAY.value,
                environment_response=0.0,
                n_samples=n_samples,
                sample_unit=SampleUnit.biological_replicate,
                units=spec.units,
                screen_id=spec.sheet,
            ),
        )

    @staticmethod
    def _phenotype(
        value: float, spec: SheetSpec, replicate: str
    ) -> EnvironmentResponsePhenotype:
        """ONE replicate's released z score: n = 1, no dispersion, released labels."""
        return EnvironmentResponsePhenotype(
            measurement_type=Z_SCORE.value,
            assay_type=ASSAY.value,
            environment_response=value,
            n_samples=1,
            sample_unit=SampleUnit.biological_replicate,
            units=spec.units,
            screen_id=spec.sheet,
            replicate_id=replicate,
            provenance_gaps=_single_measurement_gaps(),
        )

    @staticmethod
    def _genotype(orf: str) -> Genotype:
        """The row's ORF as a CRISPRi perturbation, stored as released."""
        return Genotype(
            perturbations=[
                CrisprInterferencePerturbation(
                    systematic_gene_name=orf,
                    perturbed_gene_name=orf,
                    crispr=CrisprConstruct(
                        effector=EFFECTOR.value, guide_sequence=None, n_guides=None
                    ),
                )
            ]
        )

    def _score_sheet(self, sheet: str) -> pd.DataFrame:
        """One score sheet, with its released header asserted column by column."""
        frame = pd.read_excel(osp.join(self.raw_dir, SCORES_FILENAME), sheet_name=sheet)
        released = [str(name) for name in frame.columns]
        if released != SHEET_COLUMNS[sheet]:
            raise ValueError(
                f"Supplementary Data 5 sheet {sheet!r} header changed: {released!r}"
            )
        orfs = frame["ORF"].astype(str)
        duplicated = orfs[orfs.duplicated()].tolist()
        if duplicated:
            raise ValueError(f"sheet {sheet!r} repeats {len(duplicated)} ORFs")
        return frame

    @staticmethod
    def _check_stouffer(sheet: str, frame: pd.DataFrame) -> None:
        """The released average IS the Stouffer combination of the released replicates.

        ``sum(z) / sqrt(n)`` over the row's numeric replicate cells, which is what
        makes the average column a function of the stored records rather than a
        measurement of its own. Refuses rather than silently dropping it.
        """
        reps = frame[replicate_columns(sheet)]
        n = reps.notna().sum(axis=1)
        if int((n == 0).sum()):
            raise ValueError(f"sheet {sheet!r} has a row with no replicate value")
        derived = reps.sum(axis=1, skipna=True) / n.pow(0.5)
        deviation = float((derived - frame[average_column(sheet)]).abs().max())
        if not deviation <= STOUFFER_TOLERANCE:
            raise ValueError(
                f"sheet {sheet!r}: the released average is not the Stouffer "
                f"combination of the released replicates (max deviation {deviation})"
            )

    def _arm_counts(self) -> dict[str, int]:
        """Supplementary Data 4's per-arm replicate counts, asserted against the pin."""
        header = pd.read_csv(osp.join(self.raw_dir, FREQUENCY_FILENAME), nrows=0)
        columns = [str(name) for name in header.columns][1:]
        counts = arm_replicate_counts(columns)
        if counts != EXPECTED_ARM_REPLICATES:
            raise ValueError(
                f"Supplementary Data 4's sample columns changed: {counts!r}"
            )
        return counts

    def _check_hit_list(self, stored_orfs: set[str]) -> int:
        """Every ORF of the ``Non-essential-Genes`` hit list has a stored record.

        The sheet's first data row sits in its header, so it is read with
        ``header=None``; it carries an ORF and a literature reference, no measured
        value. Returns its released row count.
        """
        hits = pd.read_excel(
            osp.join(self.raw_dir, SCORES_FILENAME), sheet_name=SHEET_HITS, header=None
        )
        orfs = {str(orf).strip() for orf in hits[0]}
        missing = sorted(orfs - stored_orfs)
        if missing:
            raise ValueError(
                f"{len(missing)} hit-list ORFs have no stored record: {missing[:5]}"
            )
        return int(len(hits))

    @post_process
    def process(self) -> None:
        """One record per released replicate cell of the three score sheets."""
        verify_raw_files(
            self.raw_dir,
            {SCORES_FILENAME: SCORES_SHA256, FREQUENCY_FILENAME: FREQUENCY_SHA256},
        )
        arm_counts = self._arm_counts()
        frames = {sheet: self._score_sheet(sheet) for sheet in SHEET_SPECS}
        for sheet, frame in frames.items():
            self._check_stouffer(sheet, frame)

        publication = Publication(
            pubmed_id=PMID,
            pubmed_url=f"https://pubmed.ncbi.nlm.nih.gov/{PMID}/",
            doi=DOI,
            doi_url=f"https://doi.org/{DOI}",
        )
        prepared: dict[str, dict[str, Any]] = {}
        for sheet, spec in SHEET_SPECS.items():
            environment = self._environment(spec, spec.treatment)
            prepared[sheet] = {
                "environment": environment,
                "reference": self._reference(
                    spec,
                    self._environment(spec, spec.control),
                    arm_counts[spec.control.label],
                ),
            }

        os.makedirs(self.preprocess_dir, exist_ok=True)
        os.makedirs(self.processed_dir, exist_ok=True)
        env, interned_env = self._open_write_lmdb(osp.join(self.processed_dir, "lmdb"))
        idx = 0
        empty_cells: dict[str, int] = {}
        released_cells: dict[str, int] = {}
        average_cells: dict[str, int] = {}
        stored_orfs: set[str] = set()
        with env.begin(write=True) as txn, interned_env.begin(write=True) as itxn:
            for sheet, spec in SHEET_SPECS.items():
                frame = frames[sheet]
                columns = replicate_columns(sheet)
                released_cells[sheet] = int(len(frame) * len(columns))
                average_cells[sheet] = int(len(frame))
                empty = 0
                item = prepared[sheet]
                for _, row in tqdm(
                    frame.iterrows(), total=len(frame), desc=f"momen2020:{sheet}"
                ):
                    orf = str(row["ORF"]).strip()
                    stored_orfs.add(orf)
                    genotype = self._genotype(orf)
                    for column in columns:
                        value = row[column]
                        if pd.isna(value):
                            empty += 1
                            continue
                        if not math.isfinite(float(value)):
                            raise ValueError(
                                f"sheet {sheet!r} ORF {orf!r} column {column!r} "
                                f"releases a non-finite score {value!r}; it is a "
                                "released cell and is not skipped as a 'nan' cell"
                            )
                        experiment = StrainEnvironmentResponseExperiment(
                            dataset_name=self.name,
                            genotype=genotype,
                            environment=item["environment"],
                            phenotype=self._phenotype(
                                float(value), spec, replicate_label(column)
                            ),
                        )
                        txn.put(
                            f"{idx}".encode(),
                            self._intern_record(
                                experiment, item["reference"], publication, itxn
                            ),
                        )
                        idx += 1
                empty_cells[sheet] = empty
        env.close()
        interned_env.close()

        hit_rows = self._check_hit_list(stored_orfs)
        released_total = sum(released_cells.values())
        rules = [
            DropRule(
                rule="replicate_cell_is_released_as_nan",
                scope="sheet_orf_replicate",
                description=(
                    "the released cell holds the text 'nan' instead of a number: the "
                    "gene has no depletion score in this replicate, so there is no "
                    "number to store"
                ),
                n_cells=sum(empty_cells.values()),
                per_sheet=empty_cells,
            ),
            DropRule(
                rule="released_average_is_the_stouffer_combination",
                scope="sheet_orf",
                description=(
                    "the sheet's *_Depletion_Score_Average column is the authors' "
                    "Stouffer combination of the replicate cells stored here; the "
                    "build re-derives it as sum(z)/sqrt(n) on every row to within "
                    f"{STOUFFER_TOLERANCE}, so it is a function of the stored records "
                    "and not a measurement of its own"
                ),
                n_cells=sum(average_cells.values()),
                per_sheet=average_cells,
            ),
            DropRule(
                rule="hit_list_sheet_carries_no_measured_value",
                scope="sheet_row",
                description=(
                    f"the {SHEET_HITS!r} sheet lists non-essential genes that show "
                    "dosage sensitivity with the literature reference for 76% of them; "
                    "it releases no value of its own, and the build checks that every "
                    "one of its ORFs has a stored record from the induced / uninduced "
                    "sheet"
                ),
                n_cells=hit_rows,
                per_sheet={SHEET_HITS: hit_rows},
            ),
        ]
        drop_log = DropLog(
            dataset=self.name,
            released_replicate_cells=released_total,
            stored_records=idx,
            unstored_cells=released_total - idx,
            rules=rules,
        )
        with open(osp.join(self.preprocess_dir, "dropped_records.json"), "w") as handle:
            handle.write(drop_log.model_dump_json(indent=2))
        if drop_log.unstored_cells != sum(empty_cells.values()):
            raise RuntimeError(
                f"drop accounting mismatch: {drop_log.unstored_cells} released "
                f"replicate cells are unstored but {sum(empty_cells.values())} are "
                "released as 'nan'"
            )
        log.info(
            "MomenRoknabadi2020: wrote %d (sheet x ORF x replicate) records from %d "
            "released replicate cells; %d cells are released as the text 'nan'",
            idx,
            released_total,
            sum(empty_cells.values()),
        )

    def preprocess_raw(self, df: Any, preprocess: dict[str, Any] | None = None) -> Any:
        """Preprocessing is handled inside process() for this dataset."""
        return df

    def create_experiment(self) -> None:
        """Experiment construction is handled inline in process() for this dataset."""
        raise NotImplementedError


def main() -> None:
    """Build/load the dataset for interactive debugging."""
    from dotenv import load_dotenv

    load_dotenv()
    data_root = os.environ["DATA_ROOT"]
    root = osp.join(data_root, "data/torchcell/crispri_depletion_momen_roknabadi2020")
    dataset = CrispriDepletionMomenRoknabadi2020Dataset(root=root)
    print(f"len = {len(dataset)}")
    print(
        json.dumps(
            json.loads(
                Path(osp.join(root, "preprocess/dropped_records.json")).read_text()
            ),
            indent=2,
        )[:2000]
    )


if __name__ == "__main__":
    main()
