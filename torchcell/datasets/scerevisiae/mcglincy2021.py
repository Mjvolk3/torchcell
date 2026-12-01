# torchcell/datasets/scerevisiae/mcglincy2021
# [[torchcell.datasets.scerevisiae.mcglincy2021]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/datasets/scerevisiae/mcglincy2021
# Test file: tests/torchcell/datasets/scerevisiae/test_mcglincy2021.py
"""McGlincy 2021 genome-scale yeast CRISPRi: per-guide fitness from pooled competition.

McGlincy, Meacham, Reynaud, Munoz, Ding & Ingolia 2021 (BMC Genomics 22:205,
doi:10.1186/s12864-021-07518-0, citation key
``mcglincyGenomescaleCRISPRInterference2021``) built a genome-scale barcoded CRISPRi
guide library for S. cerevisiae and measured the fitness effect of each guide in two
replicate turbidostat cultures after anhydrotetracycline induction of guide expression.
:class:`CrispriGuideFitnessMcGlincy2021Dataset` serves Table S4 (Additional file 5,
"Guide RNA fitness estimates derived from four timepoints of growth in two biological
replicate cultures") as one ``EnvironmentResponseExperiment`` per released guide RNA.

RECORD = one released guide RNA row of Table S4:

- GENOTYPE: one perturbation per TARGET GENE the release names for that guide, all
  carrying the SAME ``CrisprConstruct`` (``effector="dCas9-Mxi1"``, the 20-nt spacer of
  the released ``Oligo``, ``n_guides=1``, the genome-scale library as ``library_pool``).
  A guide at a divergent promoter is released with two or three target genes
  (``Yorfs``), and the record then carries two or three perturbations, because that one
  plasmid lowers the expression of each of those genes. Placement follows the schema's
  own rule: a target whose released name has the S288C systematic form goes on
  ``CrisprInterferencePerturbation``; the 140 perturbations whose released name is a
  non-ORF SGD feature name (32 distinct names in Table S4, e.g. ``snR67``, ``RDN25-1``,
  ``RUF5-1``, ``SCR1``, ``ICR1``)
  go on ``ReleasedIdentifierPerturbation`` with ``released_kind=crispr_interference``
  and the same construct, since no annotation is consulted to key a record.
- ENVIRONMENT: the paper's minimal media (YNB with ammonium sulfate and without amino
  acids, plus dextrose) at 30 C in a turbidostat, with 250 ug/L anhydrotetracycline as a
  ``SmallMoleculePerturbation`` -- the inducer that turns guide expression on, so a
  record without it would describe an un-induced cell. ``duration_generations=11.25``,
  the last timepoint of the released regression's ``gens`` covariate.
- PHENOTYPE: ``EnvironmentResponsePhenotype`` with ``measurement_type=log2_ratio`` and
  ``assay_type=pooled_competitive_growth_barcode``. The value is the released
  ``lfcMean``: the guide-level inverse-variance weighted mean of its barcodes' DESeq2
  ``gens`` coefficients, which the paper calls the fitness score ``log2 s``, 0 for a
  cell doubling with the population and -1 for a cell that has ceased growing
  (``FITNESS_SCORE``). 25,440 of the 35,246 stored values are negative, which is why
  this is not a ``FitnessPhenotype`` (whose validator clamps non-positives to 0.0).
  Uncertainty is the released ``lfcSE`` as ``standard_error`` over ``n_samples=nbc``,
  the number of distinct barcodes the weighted mean averaged, each an independent clone
  lineage expressing the same guide (``BARCODE_LINEAGES``).
- REFERENCE: the fitness score's defined zero (``FITNESS_SCORE``), with no standard
  error and an ``n_samples`` gap, because a definition is not a measurement. The
  release's own "Empty" row, the 167 barcodes that carry no guide at all and that the
  paper "treat[s] ... as internal negative controls" (``EMPTY_CONTROLS``), is stated
  verbatim in the reference's ``units`` (lfcMean 0.0443673214827499, lfcSE
  0.00500015668641175, nbc 167) and in the build accounting's ``held_out_rows``.

WHAT THE 3,615 UNANNOTATED ROWS CARRY. The release assigns 3,615 guide rows no target
gene at all (``Yorfs`` and every ``Yorf``/``Offset``/``StartType`` column blank in both
Table S1 and Table S4): the authors' rules associate a guide with a gene only through a
Pelechano TSS or an annotated CDS start within a fixed window (``TARGET_RULES``), and
these guides -- the mitochondrial genes among them -- fall outside it. They are MEASURED
rows and they are stored, keyed by the gene the released GUIDE NAME names (``Q0105_03``
-> ``Q0105``, ``YOR263C_07`` -> ``YOR263C``), with the perturbation's ``description``
saying in words that the release assigned this guide no target gene and that the gene
named is the one its guide id names. Nothing is looked up to key them, and no row is
dropped for lacking an annotation.

RELEASED ROWS, STORED RECORDS, AND EVERY DIFFERENCE. Table S4 has 35,248 data rows.
35,246 are guides and are stored, one record each. The remaining two are not guides and
are not records:

1. ``empty_guide_control_row`` (1 row): the ``Empty`` row, the pooled estimate over the
   167 no-guide barcodes. It perturbs no gene, so it is the record set's REFERENCE
   phenotype rather than a record.
2. ``defective_guide_aggregate_row`` (1 row): the ``bad`` row, the pooled estimate over
   the 20,933 barcodes whose linked guide carries a cloning or synthesis error
   (``DEFECTIVE_GUIDES``). It names no guide sequence and no gene, so there is no
   genotype to store.

The three ``nbc`` values add up exactly to the paper's own barcode count: 102,406 over
the 35,246 stored guides + 20,933 (``bad``) + 167 (``Empty``) = 123,506, which is "We
analyzed 123,506 barcodes showing adequate abundance (at least 64 reads) at the
pre-induction timepoint" (``BARCODE_COUNT``). The same sentence says "the fitness effect
of 35,223 guide RNAs", 23 fewer than the released table's 35,246 guide rows; the paper
states no rule that would remove 23 rows, so the released rows are what is stored and
the prose count is recorded here as a difference, not applied as a filter.

THE DESIGN TABLE IS READ ONLY TO COMPLETE AND CHECK THE RELEASE. Table S1 (Additional
file 1, the designed guide library) carries the same annotation columns as Table S4 plus
a third target (``Yorf3``/``Offset3``/``StartType3``), which Table S4 drops from its
columns while still listing the gene in its ``Yorfs`` field (28 guides). The loader joins
the two on the guide id and REFUSES the build unless all 35,246 rows agree on
``TargetLoc``, ``Oligo``, ``Yorfs`` and both released offsets -- the check that a
supplementary table has not shifted against its own index -- and unless the three
``Yorf`` columns, in order, reproduce the ``Yorfs`` field verbatim.

NOT STORED, AND WHY. Table S2 (barcode-to-guide assignments) and Table S3 (per-barcode,
per-timepoint read counts) are released and are not records: a read count is not a
phenotype, and the authors release no per-barcode fitness estimate, only the per-guide
weighted mean this loader stores. Tables S5-S7 are a gene-ontology enrichment of those
fitness values (a derived statistic over gene sets, not a strain), Table S8 is an
oligonucleotide table, and Additional files 2, 4 and 7 are figures. The raw reads are
SRA BioProject PRJNA579997 (``SRA_ACCESSION``), recorded and not mirrored.

DATA SOURCE: ``si/si1.txt`` (Table S1) and ``si/si5.txt`` (Table S4) of the raw mirror
``$DATA_ROOT/torchcell-raw/mcglincyGenomescaleCRISPRInterference2021/``, retrieved from
the PMC open-access object store (``PMC7986282.1``) and pinned by sha256 in that
mirror's ``manifest.json``.
"""

from __future__ import annotations

import json
import logging
import os
import os.path as osp
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any, ClassVar, Literal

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
)
from torchcell.datamodels.compound_identity import resolved_compound
from torchcell.datamodels.schema import (
    AssayType,
    ComponentDefinition,
    Concentration,
    ConcentrationUnit,
    CrisprConstruct,
    CrisprInterferencePerturbation,
    Environment,
    EnvironmentResponseExperiment,
    EnvironmentResponseExperimentReference,
    EnvironmentResponsePhenotype,
    Experiment,
    ExperimentReference,
    GenePerturbationType,
    Genotype,
    IntegratedCassette,
    MeasurementType,
    Media,
    MediaComponent,
    MediaComponentRole,
    Publication,
    ReleasedKind,
    SampleUnit,
    SmallMoleculePerturbation,
    StrainReferenceGenome,
    Temperature,
    UncertaintyType,
    Zygosity,
)
from torchcell.datamodels.schema import (
    ReleasedIdentifierPerturbation as ReleasedPerturbation,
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

log = logging.getLogger(__name__)

# --------------------------------------------------------------------------- #
# Paper identity and the pinned artifacts
# --------------------------------------------------------------------------- #
DOI = "10.1186/s12864-021-07518-0"
TITLE = (
    "A genome-scale CRISPR interference guide library enables comprehensive "
    "phenotypic profiling in yeast"
)
CITATION_KEY = "mcglincyGenomescaleCRISPRInterference2021"
RAW_DIR_REL = f"torchcell-raw/{CITATION_KEY}"

#: The article OCR in the literature mirror: quoted here, never parsed.
PAPER_MD = "paper.md"
PAPER_MD_SHA256 = "fa776c371c851f153e41c3c5f0f5c53ac520b23486059b64086292023bccb28e"

#: Table S1 (Additional file 1): the designed guide library.
TABLE_S1_REL = "si/si1.txt"
TABLE_S1_FILENAME = "si1.txt"
TABLE_S1_SHA256 = "85130f3d25a6e37ddeb4918e1c2833b1da40233ae8108687c462022786ccb5c4"

#: Table S4 (Additional file 5): the guide-level fitness estimates this loader stores.
TABLE_S4_REL = "si/si5.txt"
TABLE_S4_FILENAME = "si5.txt"
TABLE_S4_SHA256 = "7a6b3643f1b9ec17c212cd6d5d1932f8213e56259ec616257f82212edeeed41c"

#: Every column of each released table, in order; the build refuses any other header.
TABLE_S1_COLUMNS: tuple[str, ...] = (
    "Guide",
    "TargetLoc",
    "Yorf1",
    "Offset1",
    "StartType1",
    "Yorf2",
    "Offset2",
    "StartType2",
    "Yorf3",
    "Offset3",
    "StartType3",
    "Yorfs",
    "PrimaryGuide",
    "PrimaryGuideSource",
    "Oligo",
)
TABLE_S4_COLUMNS: tuple[str, ...] = (
    "lfcMean",
    "lfcSE",
    "nbc",
    "Gene1",
    "Yorf1",
    "Offset1",
    "StartType1",
    "Yorf2",
    "Offset2",
    "StartType2",
    "Yorfs",
    "TargetLoc",
    "Oligo",
)

#: The two rows of Table S4 that are not guides.
ROW_EMPTY = "Empty"
ROW_BAD = "bad"

#: An S288C systematic name, the form that goes on the placed CRISPRi leaf.
SYSTEMATIC_RE = re.compile(r"^(Y[A-P][LR]\d{3}[WC](-[A-Z])?|Q\d{4}|YNC[A-Q]\d{4}[WC])$")
#: The constant flanks of the released 60-nt cloning oligo around its 20-nt spacer.
OLIGO_PREFIX = "tctgggagctgcgattggca"
OLIGO_SUFFIX = "gttttagagctagaaatagc"
SPACER_RE = re.compile(r"^[ACGT]{20}$")
#: A guide id is ``<target>_<nn>`` and may carry a trailing ``_DEGEN``.
DEGEN_SUFFIX = "_DEGEN"

#: The one screen in this dataset.
SCREEN_ID = "mcglincy2021_crispri_pooled_turbidostat_competition"
#: The guide library every record's construct was screened in.
LIBRARY_POOL = (
    "McGlincy 2021 genome-scale barcoded CRISPRi guide library (pNTI661 backbone)"
)
#: The dead-Cas effector of the host strain.
EFFECTOR = "dCas9-Mxi1"

# --------------------------------------------------------------------------- #
# Frozen oracles, measured on the pinned bytes. The build refuses any other count.
# --------------------------------------------------------------------------- #
EXPECTED_DESIGN_ROWS = 61094
EXPECTED_SOURCE_ROWS = 35248
EXPECTED_RECORDS = 35246
EXPECTED_PERTURBATIONS = 39644
EXPECTED_SYSTEMATIC_PERTURBATIONS = 39504
EXPECTED_RELEASED_NAME_PERTURBATIONS = 140
EXPECTED_TARGETS = 6639
EXPECTED_UNANNOTATED_RECORDS = 3615
EXPECTED_NEGATIVE = 25440
EXPECTED_STORED_BARCODES = 102406
EXPECTED_TARGETS_PER_RECORD: dict[int, int] = {1: 30876, 2: 4342, 3: 28}

#: The two declared drops, each one released row that names no guide.
DROP_EMPTY = "empty_guide_control_row"
DROP_BAD = "defective_guide_aggregate_row"
EXPECTED_DROPS: dict[str, int] = {DROP_EMPTY: 1, DROP_BAD: 1}

#: The paper's own barcode arithmetic, reproduced on the released table.
PAPER_BARCODES = 123506
#: The paper's prose guide count, 23 below the released table's guide rows.
PAPER_GUIDES = 35223

#: SRA BioProject holding the reads every released value was computed from.
SRA_BIOPROJECT = "PRJNA579997"


# --------------------------------------------------------------------------- #
# Sourced values: every quote is a byte-exact substring of the pinned paper.md
# --------------------------------------------------------------------------- #
_OCR_METHOD = "MinerU OCR of the publisher PDF (torchcell-library mirror)"
_PAGE_STRAINS = "Methods, 'Yeast' / 'Strains'"
_PAGE_PLASMIDS = "Methods, 'Plasmids'"
_PAGE_MEDIA = "Methods, 'Media'"
_PAGE_COMPETITION = "Methods, 'Competitive growth' / 'Competitive growth'"
_PAGE_FITNESS_ANALYSIS = "Methods, 'Fitness effect analyses'"
_PAGE_GUIDE_SCORING = "Methods, 'Guide library design' / 'Guide scoring'"
_PAGE_RESULTS_FITNESS = (
    "Results, 'CRISPRi growth phenotypes recapitulate known loss-of-function phenotypes "
    "genome-wide'"
)
_PAGE_RESULTS_LIBRARY = "Results, 'Construction of a barcoded library'"
_PAGE_AVAILABILITY = "Availability of data and materials"


def _paper(
    value: Any, quote: str, *, page: str, note: str | None = None
) -> SourcedValue:
    """Bind a value to a verbatim quote of the pinned McGlincy 2021 OCR."""
    return SourcedValue(
        value=value,
        quote=quote,
        note=note,
        provenance=Provenance(
            source_uri=PAPER_MD,
            citation_key=CITATION_KEY,
            sha256=PAPER_MD_SHA256,
            method=_OCR_METHOD,
            page=page,
        ),
    )


HOST_PARENT = _paper(
    "BY4741",
    "Yeast were derived from S. cerevisiae strain BY4741 (ThermoFisher), a haploid MATa "
    "his3Δ1 leu2Δ0 LYS2 met15Δ ura3Δ0 derivative of S288c.",
    page=_PAGE_STRAINS,
    note="the parent of the screening host; the paper writes the methionine marker as "
    "'met15Δ', which is stored under the registry's met15Δ0 spelling (MET17, YLR303W), "
    "and LYS2 is wild type and so is not an allele",
)
HOST_EFFECTOR_STRAIN = _paper(
    "NIY416",
    "NIY416 was derived from BY4741 by transformation with integrating plasmid pNTI647 "
    "digested with NotI, followed by selection for kanamycin resistance.",
    page=_PAGE_STRAINS,
    note="the dCas9-Mxi1 + TetR effector host, one integration off BY4741",
)
HOST_STRAIN = _paper(
    "NIY425",
    "NIY425 was derived from NIY416 by transformation with integrating plasmid pNTI698 "
    "digested with NotI, followed by selection for Ura and Met prototrophy.",
    page=_PAGE_STRAINS,
    note="the strain the guide library was screened in: NIY416 plus the "
    "HIS3-MET17-URA3 prototrophy cassette",
)
EFFECTOR_CASSETTE = _paper(
    EFFECTOR,
    "pNTI647 was generated by amplifying the adjacent dCas9-Mxi and TetR expression "
    "cassettes from pNTI601 (pRS416-dC $\\mathbf { \\dot { \\tau } } _ { \\mathrm { a s "
    "} 9 - \\mathrm { M x i } 1 } + \\mathbf { \\dot { \\tau } }$ TetR $^ +$ "
    "pRPR1(TetO)-NotI-gRNA, Addgene #73796) [14] using primers NM721 and NM734 "
    "(Additional file 8: Table S8). This insert was assembled into pCfB2225 (AddGene "
    "$\\# 6 7 5 5 3 ,$ ), an “EasyClone $2 . 0 ^ { \\prime \\prime }$ vector for "
    "KanMX-marked integration into the XII-2 safe harbor location [45].",
    page=_PAGE_PLASMIDS,
    note="the effector every record carries: dCas9-Mxi1 with TetR, KanMX-marked, "
    "integrated at the EasyClone XII-2 safe harbor. The OCR mangles the plasmid's "
    "name into LaTeX; the quote is kept byte-exact so it is auditable",
)
PROTOTROPHY_CASSETTE = _paper(
    ("HIS3", "MET17", "URA3"),
    "pNTI698 was generated by amplifying the HIS3, MET17, and URA3 genes from pHLUMv2 "
    "(AddGene $\\# 6 4 1 6 6 )$ [47] using p698Fwd and p698Rev primers (Additional file "
    "8: Table S8). This insert was assembled into pCfB2223 (AddGene #67544), an "
    "“EasyClone $2 . 0 ^ { \\prime \\prime }$ vector for KanMX-marked integration into "
    "the X-3 safe harbor location [45], digested with EcoNI. Note that the KanMX marker "
    "is disrupted by the HIS3-MET17-URA3 cassette and the plasmid no longer confers "
    "resistance.",
    page=_PAGE_PLASMIDS,
    note="the second integration of the host: the BY4741 his3, met15 and ura3 alleles "
    "stay at their native loci and the three genes are supplied at the X-3 safe "
    "harbor, so the screened cells are prototrophic for them. The cassette disrupts "
    "its own KanMX, so it carries no marker",
)
MINIMAL_MEDIA = _paper(
    ("yeast nitrogen base with ammonium sulfate and without amino acids", "dextrose"),
    "Minimal media was prepared using 67. g / l yeast nitrogen base with ammonium "
    "sulfate and without amino acids (BD 291920) and $2 0 0 . \\mathrm { ~ g ~ / ~ l ~ "
    "}$ dextrose (Fisher D16– 500).",
    page=_PAGE_MEDIA,
    note="the competition medium's two ingredients, both identified by product. NO "
    "amount is stored for either: the sentence prints '67. g / l' and '200. g / l', "
    "which are ten-fold the standard strengths of the two named products (BD 291920 is "
    "a 6.7 g/L yeast nitrogen base and 20 g/L is 2% dextrose), so the printed numbers "
    "cannot be read as stated values and a corrected number would be a guess",
)
COMPETITION = _paper(
    (30.0, 250.0),
    "Two independent turbidostats [33] each containing $\\sim$ $2 0 0 \\mathrm { m l }$ "
    "minimal media were inoculated with aliquots of the guide library transformant "
    "pool, yielding an initial $\\mathrm { O D } _ { 6 0 0 }$ of 0.1. Turbidostats were "
    "grown at $3 0 ^ { \\circ } \\mathrm { C }$ with continuous aeration and stirring, "
    "with a target $\\mathrm { O D } _ { 6 0 0 }$ of 0.5.",
    page=_PAGE_COMPETITION,
    note="the two biological replicate cultures of the screen: minimal media, 30 C, "
    "continuously aerated and held at OD600 0.5",
)
INDUCTION = _paper(
    250.0,
    "Turbidostat media was then replaced with minimal media containing $2 5 0 \\mu \\ "
    "g / \\mathrm { ~ l ~ }$ anhydrotetracycline and growth was continued, with "
    "additional $5 0 \\mathrm { m l }$ samples taken at $\\sim 7 2 \\mathrm { h } , "
    "\\sim 9 0 \\mathrm { h }$ , and $\\sim 1 0 7 \\mathrm { h }$ .",
    page=_PAGE_COMPETITION,
    note="the inducer that turns guide expression on: 250 ug/L anhydrotetracycline, "
    "stored as 0.25 ug/mL because the vocabulary has no ug/L member and the conversion "
    "is exact. The three post-induction samples are the 3.75, 7.5 and 11.25 generation "
    "timepoints of the released regression",
)
GENERATIONS = _paper(
    (0.0, 3.75, 7.5, 11.25),
    "These filtered barcode counts were then analyzed using DESeq2 with the model "
    "counts \\~ gens $^ +$ culture, where gens was a numerical factor that was 0.0 for "
    "pre-induction samples and then 3.75, 7.5, and 11.25 for the three postinduction "
    "timepoints, and culture was a discrete factor for the two replicate cultures.",
    page=_PAGE_FITNESS_ANALYSIS,
    note="the four timepoints of the released model; 11.25 generations of induced "
    "competitive growth is the record's duration_generations",
)
GUIDE_LEVEL_ESTIMATE = _paper(
    "weighted mean",
    "The gens parameter from this linear model was taken as an estimate of the "
    "selective coefficient per population doubling for each barcode. Guide-level "
    "analysis was performed by taking the weighted mean of the estimate for each "
    "individual barcode, using the standard error estimate to compute 1/ Var weights "
    "for each barcode.",
    page=_PAGE_FITNESS_ANALYSIS,
    note="what lfcMean and lfcSE ARE: the inverse-variance weighted mean of the "
    "per-barcode DESeq2 gens coefficients and its standard error, which is why the "
    "stored uncertainty type is standard_error and n_samples is the barcode count nbc",
)
READ_FLOOR = _paper(
    64,
    "Barcodes were filtered to eliminate entries that did not have at least 64 reads "
    "tabulated for the pre-induction sample in at least one replicate culture.",
    page=_PAGE_FITNESS_ANALYSIS,
    note="the authors' own floor, already applied to the release; this loader adds no "
    "filter of its own",
)
FITNESS_SCORE = _paper(
    (0.0, -1.0),
    "We use the fitness score $\\log _ { 2 } s ,$ where a fitness score of 0 "
    "corresponds to doubling at the same rate as the population overall, and a cell "
    "that ceases growth entirely has $s = 0 . 5$ and a fitness score of − 1.",
    page=_PAGE_RESULTS_FITNESS,
    note="the released number's meaning and scale: a log2 ratio per population "
    "doubling, routinely negative (25,440 of the 35,246 stored values are), which is "
    "why the readout is an EnvironmentResponsePhenotype and not a FitnessPhenotype",
)
BARCODE_COUNT = _paper(
    (PAPER_GUIDES, PAPER_BARCODES),
    "We took this approach to determine the fitness effect of 35,223 guide RNAs. We "
    "analyzed 123,506 barcodes showing adequate abundance (at least 64 reads) at the "
    "pre-induction timepoint.",
    page=_PAGE_RESULTS_FITNESS,
    note="the released table's nbc column sums to exactly 123,506 (102,406 over the "
    "35,246 stored guides + 20,933 bad + 167 Empty), which ties the stored records to "
    "this sentence; its guide count of 35,223 is 23 below the table's 35,246 guide "
    "rows and the paper states no rule that removes 23 of them, so every released row "
    "is stored and the difference is reported, not applied",
)
BARCODE_LINEAGES = _paper(
    0.79,
    "We compared fitness estimates between different barcodes associated with the same "
    "guide RNA and found a strong correlation between these barcodes $( r = 0 . 7 9 )$ "
    ", which represent independent lineages expressing the same guide.",
    page=_PAGE_RESULTS_FITNESS,
    note="what one of the nbc samples is: an independently transformed clone lineage "
    "carrying the same guide, which is why sample_unit is biological_replicate",
)
EMPTY_CONTROLS = _paper(
    344,
    "We also recovered 344 distinct barcodes $( \\sim 1 \\%$ of the total) lacking a "
    "guide RNA entirely and thus expressing only the truncated single guide RNA "
    "scaffold. We presume that these “empty” guide RNA expression constructs will have "
    "little phenotypic effect and treat these barcodes as internal negative controls.",
    page=_PAGE_RESULTS_LIBRARY,
    note="the reference of this record set: Table S4's 'Empty' row is the guide-level "
    "estimate over the 167 of these barcodes that passed the read floor, and it is a "
    "reference rather than a record because a no-guide plasmid perturbs no gene",
)
DEFECTIVE_GUIDES = _paper(
    "defective guides",
    "Barcodes where the majority alignment contained mismatches, insertions, or "
    "deletions were considered defective guides.",
    page="Methods, 'Sequencing data analysis' (barcode-to-guide assignment)",
    note="what Table S4's 'bad' row aggregates: 20,933 barcodes whose linked guide "
    "carries a cloning or synthesis error. No guide sequence and no gene, so no record",
)
TARGET_RULES = _paper(
    (-220, 20, -350, 0),
    "Guides were associated with gene TSSes when the center of the target sequence fell "
    "between − 220 and $+ 2 0$ nucleotides relative to the TSS. Guides were associated "
    "with CDS genes when the center of the sequence fell between − 350 and 0 "
    "nucleotides relative to the CDS.",
    page=_PAGE_GUIDE_SCORING,
    note="the rule behind the released Yorf/Offset/StartType columns, and behind their "
    "absence: a guide whose target site falls in neither window is released with no "
    "target gene (3,615 of the stored rows), which is a statement about the "
    "annotation, not about whether the fitness was measured",
)
AMBIGUOUS_TARGETS = _paper(
    "unambiguous guide targeting",
    "Fitness effect distributions were calculated by first filtering for genes with "
    "unambiguous guide targeting, where TSS data was available and no guide RNA had an "
    "alternate target gene identified by our approach.",
    page=_PAGE_FITNESS_ANALYSIS,
    note="the authors' own analysis filter, which this loader does NOT apply: a guide "
    "released with two or three target genes is stored with two or three "
    "perturbations, because the measurement exists for it either way",
)
COORDINATE_SYSTEM = _paper(
    "R64–1-1, sacCer3",
    "Yeast genome sequence (R64–1-1, sacCer3) [48] and CDS annotations [21] were "
    "downloaded from the UCSC genome browser, and yeast gene information was downloaded "
    "directly from the Saccharomyces Genome Database [21].",
    page="Methods, 'External data sets'",
    note="the reference the released TargetLoc coordinates are written against; they "
    "are stored verbatim inside the perturbation description and are never re-mapped",
)
SRA_ACCESSION = _paper(
    SRA_BIOPROJECT,
    "High-throughput sequencing data are available from the NCBI SRA under BioProject "
    "PRJNA579997 at https://www.ncbi.nlm.nih.gov/bioproject/PRJNA5 79997",
    page=_PAGE_AVAILABILITY,
    note="the reads every released value was computed from; recorded, not mirrored",
)

#: Every module-level sourced value, so the sourcing can be audited without the code.
SOURCED_VALUES: dict[str, SourcedValue] = {
    "host_parent": HOST_PARENT,
    "host_effector_strain": HOST_EFFECTOR_STRAIN,
    "host_strain": HOST_STRAIN,
    "effector_cassette": EFFECTOR_CASSETTE,
    "prototrophy_cassette": PROTOTROPHY_CASSETTE,
    "minimal_media": MINIMAL_MEDIA,
    "competition": COMPETITION,
    "induction": INDUCTION,
    "generations": GENERATIONS,
    "guide_level_estimate": GUIDE_LEVEL_ESTIMATE,
    "read_floor": READ_FLOOR,
    "fitness_score": FITNESS_SCORE,
    "barcode_count": BARCODE_COUNT,
    "barcode_lineages": BARCODE_LINEAGES,
    "empty_controls": EMPTY_CONTROLS,
    "defective_guides": DEFECTIVE_GUIDES,
    "target_rules": TARGET_RULES,
    "ambiguous_targets": AMBIGUOUS_TARGETS,
    "coordinate_system": COORDINATE_SYSTEM,
    "sra_accession": SRA_ACCESSION,
}


# --------------------------------------------------------------------------- #
# Medium, host background and environment
# --------------------------------------------------------------------------- #
MCGLINCY2021_MINIMAL: Media = Media(
    name="minimal media (yeast nitrogen base with ammonium sulfate and without amino "
    "acids + dextrose, amounts not readable from the source), liquid",
    state="liquid",
    is_synthetic=True,
    base_medium="SD",
    components=[
        MediaComponent(
            compound=resolved_compound("yeast nitrogen base"),
            role=MediaComponentRole.other,
            concentration=None,
            definition=ComponentDefinition.composition_deferred,
            provenance=[MINIMAL_MEDIA],
            note="BD 291920, 'with ammonium sulfate and without amino acids'; the "
            "commercial line's composition is deferred to the product and the printed "
            "amount ('67. g / l') is ten-fold the product's strength, so no "
            "concentration is recorded",
        ),
        MediaComponent(
            compound=resolved_compound("dextrose"),
            role=MediaComponentRole.carbon_source,
            concentration=None,
            definition=ComponentDefinition.defined,
            provenance=[MINIMAL_MEDIA],
            note="Fisher D16-500; the printed amount ('200. g / l') is ten-fold the "
            "2% dextrose of a standard minimal medium, so no concentration is recorded",
        ),
    ],
    provenance=[MINIMAL_MEDIA, COMPETITION],
)
"""The competition medium: the paper's minimal media, with no readable amounts.

Neither ingredient carries an amount, which ``open_gaps()`` reports by name: the recipe
sentence prints '67. g / l' yeast nitrogen base and '200. g / l' dextrose, each ten-fold
the strength of the product it names, so the source states no readable concentration and
none is guessed.
"""


def host_background() -> Any:
    """NIY425: BY4741 plus the dCas9-Mxi1/TetR and HIS3-MET17-URA3 integrations.

    The four BY4741 marker alleles stay at their native loci (the prototrophy cassette
    supplies HIS3, MET17 and URA3 elsewhere, at the X-3 safe harbor), and ``leu2Δ0`` is
    what the LEU2-marked guide plasmid complements, so it is kept as an allele.
    """
    background = standard_background(
        "BY4741",
        provenance=[HOST_PARENT],
        note="the paper's own genotype sentence for its parent strain",
        construction="BY4741 -> NIY416 (pNTI647, dCas9-Mxi1 + TetR, KanMX-marked, "
        "EasyClone XII-2 safe harbor) -> NIY425 (pNTI698, HIS3-MET17-URA3, EasyClone "
        "X-3 safe harbor)",
    )
    placement_gap = ProvenanceGap(
        field="placement",
        reason=ProvenanceGapReason.not_reported_by_primary,
        note="the EasyClone safe-harbor site is named but no coordinate or flanking "
        "ORF is stated for the integration, so no placement is recorded",
    )
    integrations = [
        IntegratedCassette(
            name="pNTI647 dCas9-Mxi1 + TetR cassette (KanMX, EasyClone XII-2)",
            locus="XII-2 safe harbor",
            locus_systematic_gene_name=None,
            elements=["dCas9-Mxi1", "TetR", "KanMX"],
            marker="KanMX",
            zygosity=Zygosity.haploid,
            placement=None,
            provenance=[EFFECTOR_CASSETTE, HOST_EFFECTOR_STRAIN],
            provenance_gaps=[placement_gap],
        ),
        IntegratedCassette(
            name="pNTI698 HIS3-MET17-URA3 cassette (EasyClone X-3)",
            locus="X-3 safe harbor",
            locus_systematic_gene_name=None,
            elements=["HIS3", "MET17", "URA3"],
            marker=None,
            zygosity=Zygosity.haploid,
            placement=None,
            provenance=[PROTOTROPHY_CASSETTE, HOST_STRAIN],
            provenance_gaps=[placement_gap],
        ),
    ]
    return background.model_copy(
        update={
            "name": str(HOST_STRAIN.value),
            "parents": ["BY4741", "NIY416"],
            "integrations": integrations,
            "provenance": [HOST_PARENT, HOST_EFFECTOR_STRAIN, HOST_STRAIN],
        }
    )


def host_reference() -> StrainReferenceGenome:
    """The screening host on the S288C coordinate system."""
    return StrainReferenceGenome(
        species="Saccharomyces cerevisiae",
        strain=str(HOST_STRAIN.value),
        ploidy="haploid",
        background=host_background(),
        assembly_set=SGD_S288C_R64,
        assembly_accession=SGD_S288C_R64_GENBANK_ACCESSION,
    )


def inducer() -> SmallMoleculePerturbation:
    """The 250 ug/L anhydrotetracycline that switches guide expression on."""
    return SmallMoleculePerturbation(
        compound=resolved_compound("anhydrotetracycline"),
        concentration=Concentration(value=0.25, unit=ConcentrationUnit.ug_per_ml),
        provenance_gaps=[
            ProvenanceGap(
                field="solvent",
                reason=ProvenanceGapReason.not_reported_by_primary,
                note="the Methods state the final 250 ug/L in the turbidostat medium "
                "and name no stock solvent",
            )
        ],
    )


def screen_environment() -> Environment:
    """The one induced competition every record and the reference share."""
    return Environment(
        media=MCGLINCY2021_MINIMAL,
        temperature=Temperature(value=30.0),
        perturbations=[inducer()],
        aerobicity="aerobic",
        duration_generations=11.25,
        provenance_gaps=[
            ProvenanceGap(
                field="dilution_rate_per_hour",
                reason=ProvenanceGapReason.not_reported_by_primary,
                note="the turbidostat is stated by its target OD600 of 0.5, not by a "
                "dilution rate, and the 3.75 generations between samples is a property "
                "of the released regression rather than a stated rate",
            )
        ],
    )


_UNITS = (
    "fitness score log2 s: the inverse-variance weighted mean, over the guide's "
    "barcodes, of the DESeq2 'gens' coefficient fit to barcode counts at 0, 3.75, 7.5 "
    "and 11.25 generations of induced pooled competition in two replicate turbidostat "
    "cultures. 0 = doubling at the same rate as the population overall, -1 = a cell "
    "that has ceased growing"
)
_UNITS_REFERENCE = (
    "the same fitness score for the pooled 'Empty' barcodes, which carry no guide RNA "
    "at all and are the screen's internal negative controls"
)


def guide_phenotype(
    lfc_mean: float, lfc_se: float, n_barcodes: int
) -> EnvironmentResponsePhenotype:
    """One guide's released fitness score with its weighted-mean standard error."""
    return EnvironmentResponsePhenotype(
        measurement_type=MeasurementType.log2_ratio,
        assay_type=AssayType.pooled_competitive_growth_barcode,
        environment_response=lfc_mean,
        environment_response_uncertainty=lfc_se,
        environment_response_uncertainty_type=UncertaintyType.standard_error,
        n_samples=n_barcodes,
        sample_unit=SampleUnit.biological_replicate,
        units=_UNITS,
        screen_id=SCREEN_ID,
    )


def reference_phenotype(
    lfc_mean: float, lfc_se: float, n_barcodes: int
) -> EnvironmentResponsePhenotype:
    """The baseline of the score: its defined zero, with the ``Empty`` row stated.

    The score is relative (0 = the population's own rate), so a log2-ratio reference is
    0 by definition, which is what the L3 ``reference_zero`` rule requires. That zero is
    a definition, not a measurement, so it carries no standard error and no sample
    count: the ``Empty`` row's lfcSE and nbc describe the Empty row's own estimate
    (0.0444, not 0) and are not attached to a value they were not computed for. The
    release's ``Empty`` row (no-guide barcodes) is kept verbatim in ``units`` (value,
    SE, barcodes) and in the build accounting's ``held_out_rows``, not dropped.
    """
    return EnvironmentResponsePhenotype(
        measurement_type=MeasurementType.log2_ratio,
        assay_type=AssayType.pooled_competitive_growth_barcode,
        environment_response=0.0,
        units=f"{_UNITS_REFERENCE}; released Empty row: lfcMean={lfc_mean!r}, "
        f"lfcSE={lfc_se!r}, nbc={n_barcodes}",
        screen_id=SCREEN_ID,
        provenance_gaps=[
            ProvenanceGap(
                field="n_samples",
                reason=ProvenanceGapReason.not_reported_by_primary,
                note="the reference value 0 is the fitness score's defined zero "
                "('a fitness score of 0 corresponds to doubling at the same rate as "
                "the population overall'), not a measured set of samples; the "
                "released Empty row's own estimate, SE and barcode count are stated "
                "verbatim in units",
            )
        ],
    )


def publication() -> Publication:
    """This paper, by DOI.

    No PubMed id is recorded: the raw mirror's manifest for this key carries the DOI and
    the title, and the pinned OCR prints no PMID, so asserting one would be an unsourced
    identifier.
    """
    return Publication(
        pubmed_id=None, pubmed_url=None, doi=DOI, doi_url=f"https://doi.org/{DOI}"
    )


# --------------------------------------------------------------------------- #
# Raw mirror
# --------------------------------------------------------------------------- #
def _data_root() -> str:
    """``DATA_ROOT`` from the environment (the mirrors and build tree live under it)."""
    return os.environ["DATA_ROOT"]


def raw_mirror_dir(data_root: str | None = None) -> Path:
    """``$DATA_ROOT/torchcell-raw/mcglincyGenomescaleCRISPRInterference2021``."""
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


def _link_tables(raw_dir: str) -> None:
    """Link the two released tables into ``raw/`` after checking the mirror manifest."""
    data_root = _data_root()
    manifest = load_manifest(data_root)
    os.makedirs(raw_dir, exist_ok=True)
    for relpath, expected in (
        (TABLE_S1_REL, TABLE_S1_SHA256),
        (TABLE_S4_REL, TABLE_S4_SHA256),
    ):
        check_manifest_pin(relpath, manifest_sha256(manifest, relpath), expected)
        src = raw_mirror_dir(data_root) / relpath
        if not src.exists():
            raise RuntimeError(f"required raw artifact missing from mirror: {src}")
        link_verified(src, osp.join(raw_dir, osp.basename(relpath)), expected)


# --------------------------------------------------------------------------- #
# The released tables
# --------------------------------------------------------------------------- #
class ReleaseShapeError(ValueError):
    """A released table does not have the shape the paper and this loader state."""


def read_design_table(path: str | Path) -> pd.DataFrame:
    """Table S1, the designed guide library, indexed by guide id.

    ``float_precision="round_trip"`` parses every released decimal to its nearest
    double, which pandas' default fast parser does not guarantee.
    """
    frame = pd.read_csv(path, sep="\t", float_precision="round_trip")
    if tuple(frame.columns) != TABLE_S1_COLUMNS:
        raise ReleaseShapeError(
            f"Table S1 header is {tuple(frame.columns)!r}, not {TABLE_S1_COLUMNS!r}"
        )
    if len(frame) != EXPECTED_DESIGN_ROWS:
        raise ReleaseShapeError(
            f"Table S1 has {len(frame)} rows, not the pinned {EXPECTED_DESIGN_ROWS}"
        )
    return frame.set_index("Guide")


def read_fitness_table(path: str | Path) -> pd.DataFrame:
    """Table S4, the guide-level fitness estimates, indexed by its row label.

    Parsed with ``float_precision="round_trip"``: pandas' default parser misreads 1,865
    released ``lfcMean`` and 70 ``lfcSE`` decimals by one unit in the last place, and a
    stored value is the released decimal's own double.
    """
    frame = pd.read_csv(path, index_col=0, float_precision="round_trip")
    if tuple(frame.columns) != TABLE_S4_COLUMNS:
        raise ReleaseShapeError(
            f"Table S4 header is {tuple(frame.columns)!r}, not {TABLE_S4_COLUMNS!r}"
        )
    if len(frame) != EXPECTED_SOURCE_ROWS:
        raise ReleaseShapeError(
            f"Table S4 has {len(frame)} rows, not the pinned {EXPECTED_SOURCE_ROWS}"
        )
    for label in (ROW_BAD, ROW_EMPTY):
        if label not in frame.index:
            raise ReleaseShapeError(f"Table S4 has no {label!r} row")
    return frame


def guide_name_target(guide_id: str) -> str:
    """The gene a guide id names, which is the id without its index (and ``_DEGEN``).

    ``YOR263C_07`` -> ``YOR263C``, ``RUF5-1_03_DEGEN`` -> ``RUF5-1``. This is the only
    target identity the release gives for a guide it assigns no target gene.
    """
    stem = (
        guide_id[: -len(DEGEN_SUFFIX)] if guide_id.endswith(DEGEN_SUFFIX) else guide_id
    )
    name, sep, _index = stem.rpartition("_")
    if not sep or not name:
        raise ReleaseShapeError(f"guide id {guide_id!r} is not '<target>_<index>'")
    return name


def spacer_of(oligo: str) -> str:
    """The 20-nt spacer of a released 60-nt cloning oligo, with its flanks checked."""
    if (
        len(oligo) != 60
        or not oligo.startswith(OLIGO_PREFIX)
        or not oligo.endswith(OLIGO_SUFFIX)
    ):
        raise ReleaseShapeError(f"released oligo {oligo!r} has unexpected flanks")
    spacer = oligo[20:40]
    if SPACER_RE.match(spacer) is None:
        raise ReleaseShapeError(f"spacer {spacer!r} is not a 20-nt ACGT sequence")
    return spacer


class ReleasedTarget(BaseModel):
    """One gene a released guide is stated, or named, to target."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str
    common_name: str | None
    offset: float | None
    start_type: str | None
    annotated: bool

    @property
    def description(self) -> str:
        """How this target was reached, in words, for the perturbation description."""
        if not self.annotated:
            return (
                "the release assigns this guide no target gene (no TSS or CDS start "
                "within the authors' window), so the gene named here is the one its "
                "released guide id names"
            )
        return (
            f"released target of this guide, {self.offset:.0f} nt from the "
            f"{self.start_type} start"
        )


class GuideRow(BaseModel):
    """One released guide row of Table S4, joined to its Table S1 design row."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    guide_id: str
    spacer: str
    oligo: str
    target_loc: str
    targets: tuple[ReleasedTarget, ...]
    lfc_mean: float
    lfc_se: float
    n_barcodes: int

    @property
    def annotated(self) -> bool:
        """True when the release names at least one target gene for this guide."""
        return self.targets[0].annotated


def _cell(value: Any) -> Any:
    """``None`` for a blank cell, the value otherwise."""
    return None if pd.isna(value) else value


def _agrees(left: Any, right: Any) -> bool:
    """Two released cells state the same thing (both blank, or equal)."""
    if pd.isna(left) and pd.isna(right):
        return True
    if pd.isna(left) or pd.isna(right):
        return False
    return bool(left == right)


def build_guide_row(
    guide_id: str, fitness: Mapping[str, Any], design: Mapping[str, Any]
) -> GuideRow:
    """One guide's record inputs, refusing any disagreement between the two tables.

    Table S4 drops Table S1's third target column while still listing that gene in its
    ``Yorfs`` field, so the targets are read from Table S1's three ``Yorf`` columns and
    checked, in order, against Table S4's ``Yorfs``. Every column the two tables share
    must agree: that is the check against a supplementary table shifted against its own
    index.
    """
    for column in (
        "TargetLoc",
        "Oligo",
        "Yorfs",
        "Yorf1",
        "Offset1",
        "StartType1",
        "Yorf2",
        "Offset2",
        "StartType2",
    ):
        if not _agrees(fitness[column], design[column]):
            raise ReleaseShapeError(
                f"{guide_id}: Table S4 {column}={fitness[column]!r} but Table S1 "
                f"{column}={design[column]!r}"
            )
    names = [
        str(design[f"Yorf{i}"])
        for i in (1, 2, 3)
        if _cell(design[f"Yorf{i}"]) is not None
    ]
    released = _cell(fitness["Yorfs"])
    if released is not None and ",".join(names) != str(released):
        raise ReleaseShapeError(
            f"{guide_id}: Yorf columns {names!r} do not reproduce Yorfs {released!r}"
        )
    if released is None and names:
        raise ReleaseShapeError(f"{guide_id}: Yorfs is blank but Yorf columns are not")
    common = _cell(fitness["Gene1"])
    if released is None and common is not None:
        raise ReleaseShapeError(
            f"{guide_id}: no target gene but Gene1={common!r} is released"
        )
    if names:
        targets = tuple(
            ReleasedTarget(
                name=name,
                common_name=str(common) if index == 0 and common is not None else None,
                offset=float(design[f"Offset{index + 1}"]),
                start_type=str(design[f"StartType{index + 1}"]),
                annotated=True,
            )
            for index, name in enumerate(names)
        )
    else:
        targets = (
            ReleasedTarget(
                name=guide_name_target(guide_id),
                common_name=None,
                offset=None,
                start_type=None,
                annotated=False,
            ),
        )
    oligo = str(fitness["Oligo"])
    return GuideRow(
        guide_id=guide_id,
        spacer=spacer_of(oligo),
        oligo=oligo,
        target_loc=str(fitness["TargetLoc"]),
        targets=targets,
        lfc_mean=float(fitness["lfcMean"]),
        lfc_se=float(fitness["lfcSE"]),
        n_barcodes=int(fitness["nbc"]),
    )


# --------------------------------------------------------------------------- #
# Genotype
# --------------------------------------------------------------------------- #
def construct(row: GuideRow) -> CrisprConstruct:
    """The guide plasmid of one record: one spacer, the dCas9-Mxi1 effector."""
    return CrisprConstruct(
        effector=EFFECTOR,
        guide_sequence=row.spacer,
        n_guides=1,
        library_pool=LIBRARY_POOL,
    )


def _description(row: GuideRow, target: ReleasedTarget) -> str:
    """What this perturbation is, with the released guide id and target site."""
    return (
        "CRISPR interference (decreased expression of a present gene) by the released "
        f"guide {row.guide_id} of the McGlincy 2021 genome-scale library, target site "
        f"{row.target_loc} on R64-1-1/sacCer3 as released; {target.description}"
    )


def build_perturbation(
    row: GuideRow, target: ReleasedTarget
) -> CrisprInterferencePerturbation | ReleasedPerturbation:
    """One knockdown of one released target gene, keyed under the released name.

    Placement is by the identifier's form, which is the schema's own rule: an S288C
    systematic name goes on the placed CRISPRi leaf, and a released SGD feature name
    that is not systematic (``snR67``, ``RDN25-1``, ``SCR1``) goes on
    ``ReleasedIdentifierPerturbation`` with ``released_kind=crispr_interference`` and
    the same construct. No annotation is consulted either way.
    """
    name = target.name
    common = target.common_name or name
    if SYSTEMATIC_RE.match(name):
        return CrisprInterferencePerturbation(
            systematic_gene_name=name,
            perturbed_gene_name=common,
            identifier_mapping=None,
            description=_description(row, target),
            crispr=construct(row),
        )
    return ReleasedPerturbation(
        systematic_gene_name=name,
        perturbed_gene_name=common,
        gene_namespace="scerevisiae_s288c_sgd_systematic",
        identifier_kind="SGD feature name as Table S1 and Table S4 release it; not an "
        "S288C systematic ORF name (an ncRNA, rRNA, tRNA or other feature)",
        strain_label=row.guide_id,
        released_kind=ReleasedKind.crispr_interference,
        crispr=construct(row),
        description=_description(row, target),
    )


def build_genotype(row: GuideRow) -> Genotype:
    """One guide's genotype: one perturbation per gene the release names for it."""
    perturbations: list[GenePerturbationType] = [
        build_perturbation(row, target) for target in row.targets
    ]
    return Genotype(perturbations=perturbations)


# --------------------------------------------------------------------------- #
# Retention
# --------------------------------------------------------------------------- #
class BuildAccounting(BaseModel):
    """Everything a reader needs to audit one build's retention arithmetic."""

    dataset: str
    released_rows: int
    kept_records: int
    dropped_rows: int
    dropped_rows_by_reason: dict[str, int]
    stored_perturbations: int
    stored_systematic_perturbations: int
    stored_released_name_perturbations: int
    stored_targets: int
    stored_unannotated_records: int
    stored_negative: int
    stored_barcodes: int
    bad_row_barcodes: int
    empty_row_barcodes: int
    held_out_rows: dict[str, dict[str, float | int]]
    targets_per_record: dict[int, int]
    paper_guide_count: int
    paper_barcode_count: int
    notes: list[str] = []

    def check(self) -> None:
        """Nothing may vanish between the released table and the written store."""
        if self.kept_records + self.dropped_rows != self.released_rows:
            raise ReleaseShapeError(
                f"{self.dataset}: {self.kept_records} kept + {self.dropped_rows} "
                f"dropped != {self.released_rows} released rows"
            )
        if self.dropped_rows_by_reason != EXPECTED_DROPS:
            raise ReleaseShapeError(
                f"{self.dataset}: drops {self.dropped_rows_by_reason} are not the "
                f"pinned {EXPECTED_DROPS}"
            )
        if (
            self.stored_systematic_perturbations
            + self.stored_released_name_perturbations
            != self.stored_perturbations
        ):
            raise ReleaseShapeError(
                f"{self.dataset}: {self.stored_systematic_perturbations} systematic + "
                f"{self.stored_released_name_perturbations} released-name != "
                f"{self.stored_perturbations} perturbations"
            )
        pinned = (
            EXPECTED_RECORDS,
            EXPECTED_PERTURBATIONS,
            EXPECTED_SYSTEMATIC_PERTURBATIONS,
            EXPECTED_RELEASED_NAME_PERTURBATIONS,
            EXPECTED_TARGETS,
            EXPECTED_UNANNOTATED_RECORDS,
            EXPECTED_NEGATIVE,
            EXPECTED_STORED_BARCODES,
        )
        measured = (
            self.kept_records,
            self.stored_perturbations,
            self.stored_systematic_perturbations,
            self.stored_released_name_perturbations,
            self.stored_targets,
            self.stored_unannotated_records,
            self.stored_negative,
            self.stored_barcodes,
        )
        if measured != pinned:
            raise ReleaseShapeError(
                f"{self.dataset}: {measured} are not the pinned {pinned}"
            )
        if self.targets_per_record != EXPECTED_TARGETS_PER_RECORD:
            raise ReleaseShapeError(
                f"{self.dataset}: targets per record {self.targets_per_record} are not "
                f"the pinned {EXPECTED_TARGETS_PER_RECORD}"
            )
        total_barcodes = (
            self.stored_barcodes + self.bad_row_barcodes + self.empty_row_barcodes
        )
        if total_barcodes != PAPER_BARCODES:
            raise ReleaseShapeError(
                f"{self.dataset}: {total_barcodes} barcodes over the whole table, not "
                f"the paper's {PAPER_BARCODES}"
            )


def accounting_notes() -> list[str]:
    """The decisions a reader of the accounting file needs stated in words."""
    return [
        "35,248 released rows = 35,246 stored guide records + the 'Empty' row (the "
        "no-guide internal negative controls, stored as the phenotype reference) + the "
        "'bad' row (the pooled estimate over 20,933 barcodes whose linked guide carries "
        "a cloning or synthesis error, which names no guide and no gene)",
        "the 'bad' row is held out, not dropped: what went into the flask is a pool of "
        "unidentified defective constructs, which the ontology cannot state as a "
        "genotype, and the authors themselves set these barcodes aside ('We excluded "
        "$\\sim 1 0 \\%$ of barcodes that were linked to guides with errors introduced "
        "in cloning and synthesis (Fig. 3c).', paper.md sha256 "
        "fa776c371c851f153e41c3c5f0f5c53ac520b23486059b64086292023bccb28e, Results, "
        "'Construction of a barcoded library'); its released lfcMean, lfcSE and nbc "
        "are kept verbatim in held_out_rows, as are the Empty row's",
        "the paper's prose says 'the fitness effect of 35,223 guide RNAs', 23 fewer "
        "than the released table's 35,246 guide rows; no rule in the paper removes 23 "
        "rows, so every released row is stored and the difference is reported here",
        "the nbc column ties the store to the paper: 102,406 barcodes over the stored "
        "guides + 20,933 (bad) + 167 (Empty) = 123,506, the paper's own barcode count",
        "3,615 stored records carry no released target gene (the authors' TSS/CDS "
        "window assigns none) and are keyed by the gene their released guide id names, "
        "which the perturbation description states in words; nothing is looked up",
        "4,342 records carry two perturbations and 28 carry three, one per gene the "
        "release names for that guide: the authors' own 'unambiguous guide targeting' "
        "filter is an analysis choice and is not applied to the store",
        "140 perturbations are keyed by a released SGD feature name that is not an "
        "S288C systematic ORF name and go on ReleasedIdentifierPerturbation with "
        "released_kind=crispr_interference",
        "no record is dropped for a negative value: 25,440 of the stored fitness "
        "scores are below 0, which is the released scale's own meaning",
    ]


# --------------------------------------------------------------------------- #
# The dataset
# --------------------------------------------------------------------------- #
@register_dataset
class CrispriGuideFitnessMcGlincy2021Dataset(ExperimentDataset):
    """McGlincy 2021 per-guide CRISPRi fitness scores from pooled yeast competition."""

    organism = Organism.scerevisiae

    REFERENCE_STRAIN: ClassVar[Literal["NIY425"]] = "NIY425"

    def __init__(
        self,
        root: str = "data/torchcell/crispri_guide_fitness_mcglincy2021",
        io_workers: int = 0,
        transform: Any | None = None,
        pre_transform: Any | None = None,
        **kwargs: Any,
    ) -> None:
        """Initialize. No genome parameter: the loader reads no annotation."""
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
        """Table S1 (the designed library) and Table S4 (the fitness estimates)."""
        return [TABLE_S1_FILENAME, TABLE_S4_FILENAME]

    def download(self) -> None:
        """Link the pinned tables into ``raw/`` after checking them against the manifest."""
        _link_tables(self.raw_dir)
        log.info("McGlincy 2021 tables linked into %s (sha256 verified)", self.raw_dir)

    @post_process
    def process(self) -> None:
        """Build one record per released guide row of Table S4; write LMDB."""
        verify_raw_files(
            self.raw_dir,
            {TABLE_S1_FILENAME: TABLE_S1_SHA256, TABLE_S4_FILENAME: TABLE_S4_SHA256},
        )
        design = read_design_table(osp.join(self.raw_dir, TABLE_S1_FILENAME))
        fitness = read_fitness_table(osp.join(self.raw_dir, TABLE_S4_FILENAME))
        empty = fitness.loc[ROW_EMPTY].to_dict()
        bad = fitness.loc[ROW_BAD].to_dict()
        guides = fitness.drop(index=[ROW_EMPTY, ROW_BAD])
        missing = [str(g) for g in guides.index if g not in design.index]
        if missing:
            raise ReleaseShapeError(
                f"{len(missing)} Table S4 guides are absent from Table S1, e.g. "
                f"{missing[:5]!r}"
            )

        rows = [
            build_guide_row(
                str(guide_id),
                guides.loc[guide_id].to_dict(),
                design.loc[guide_id].to_dict(),
            )
            for guide_id in guides.index
        ]

        environment = screen_environment()
        reference = EnvironmentResponseExperimentReference(
            dataset_name=self.name,
            genome_reference=host_reference(),
            environment_reference=environment,
            phenotype_reference=reference_phenotype(
                float(empty["lfcMean"]), float(empty["lfcSE"]), int(empty["nbc"])
            ),
        )
        pub = publication()

        os.makedirs(self.preprocess_dir, exist_ok=True)
        os.makedirs(self.processed_dir, exist_ok=True)
        env, interned_env = self._open_write_lmdb(osp.join(self.processed_dir, "lmdb"))
        idx = 0
        systematic = 0
        released_name = 0
        with env.begin(write=True) as txn, interned_env.begin(write=True) as itxn:
            for row in tqdm(rows, desc="mcglincy2021"):
                genotype = build_genotype(row)
                for perturbation in genotype.perturbations:
                    if perturbation.perturbation_type == "crispr_interference":
                        systematic += 1
                    else:
                        released_name += 1
                experiment = EnvironmentResponseExperiment(
                    dataset_name=self.name,
                    genotype=genotype,
                    environment=environment,
                    phenotype=guide_phenotype(row.lfc_mean, row.lfc_se, row.n_barcodes),
                )
                txn.put(
                    f"{idx}".encode(),
                    self._intern_record(experiment, reference, pub, itxn),
                )
                idx += 1
        env.close()
        interned_env.close()
        if idx != EXPECTED_RECORDS:
            raise ReleaseShapeError(
                f"{idx} records written, not the pinned {EXPECTED_RECORDS}"
            )

        pd.DataFrame(
            [
                {
                    "guide_id": row.guide_id,
                    "spacer": row.spacer,
                    "target_loc": row.target_loc,
                    "targets": ",".join(target.name for target in row.targets),
                    "target_annotated": row.annotated,
                    "lfc_mean": row.lfc_mean,
                    "lfc_se": row.lfc_se,
                    "n_barcodes": row.n_barcodes,
                }
                for row in rows
            ]
        ).to_csv(osp.join(self.preprocess_dir, "guide_retention.csv"), index=False)

        counts: dict[int, int] = {}
        for row in rows:
            counts[len(row.targets)] = counts.get(len(row.targets), 0) + 1
        accounting = BuildAccounting(
            dataset=self.name,
            released_rows=len(fitness),
            kept_records=idx,
            dropped_rows=len(fitness) - idx,
            dropped_rows_by_reason={
                DROP_EMPTY: int(ROW_EMPTY in fitness.index),
                DROP_BAD: int(ROW_BAD in fitness.index),
            },
            stored_perturbations=systematic + released_name,
            stored_systematic_perturbations=systematic,
            stored_released_name_perturbations=released_name,
            stored_targets=len({t.name for row in rows for t in row.targets}),
            stored_unannotated_records=sum(1 for row in rows if not row.annotated),
            stored_negative=sum(1 for row in rows if row.lfc_mean < 0),
            stored_barcodes=sum(row.n_barcodes for row in rows),
            bad_row_barcodes=int(bad["nbc"]),
            empty_row_barcodes=int(empty["nbc"]),
            held_out_rows={
                label: {
                    "lfcMean": float(released["lfcMean"]),
                    "lfcSE": float(released["lfcSE"]),
                    "nbc": int(released["nbc"]),
                }
                for label, released in ((ROW_EMPTY, empty), (ROW_BAD, bad))
            },
            targets_per_record=dict(sorted(counts.items())),
            paper_guide_count=PAPER_GUIDES,
            paper_barcode_count=PAPER_BARCODES,
            notes=accounting_notes(),
        )
        accounting.check()
        with open(
            osp.join(self.preprocess_dir, "build_accounting.json"), "w"
        ) as handle:
            handle.write(accounting.model_dump_json(indent=2))
        log.info(
            "McGlincy2021 CRISPRi: %d records, %d perturbations over %d targets",
            idx,
            accounting.stored_perturbations,
            accounting.stored_targets,
        )

    def preprocess_raw(self, df: Any, preprocess: dict[str, Any] | None = None) -> Any:
        """Preprocessing is handled inside process() for this dataset."""
        return df

    def create_experiment(self) -> None:
        """Experiment construction is handled inline in process() for this dataset."""
        raise NotImplementedError


def main() -> None:
    """Build the dataset under ``DATA_ROOT`` and print its accounting."""
    from dotenv import load_dotenv

    load_dotenv()
    data_root = _data_root()
    root = osp.join(data_root, "data/torchcell/crispri_guide_fitness_mcglincy2021")
    dataset = CrispriGuideFitnessMcGlincy2021Dataset(root=root)
    print(f"len = {len(dataset)}")
    accounting = json.loads(
        Path(osp.join(root, "preprocess/build_accounting.json")).read_text()
    )
    print(json.dumps({k: v for k, v in accounting.items() if k != "notes"}, indent=2))


if __name__ == "__main__":
    main()
