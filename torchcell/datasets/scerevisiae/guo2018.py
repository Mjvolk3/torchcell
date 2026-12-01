# torchcell/datasets/scerevisiae/guo2018
# [[torchcell.datasets.scerevisiae.guo2018]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/datasets/scerevisiae/guo2018
# Test file: tests/torchcell/datasets/scerevisiae/test_guo2018.py
r"""Guo 2018 guide+donor CRISPR-Cas9 variant libraries profiled by pooled NGS.

Guo, Chavez, Tung et al. 2018 (Nat Biotechnol 36:540-546, doi:10.1038/nbt.4147;
PMC5990468) built three pooled guide+donor libraries in a Cas9-expressing BY4741
derivative and tracked each member's abundance by sequencing the guide+donor amplicon.
Each library is one dataset class here, one record per released (member, screen) cell:

- :class:`CrisprSgs1TilingGuo2018Dataset` -- Supplementary Data 1 (``si/si4.xlsx``):
  237 guide+donors that delete 20-amino-acid windows across SGS1, scored in 40 mM
  hydroxyurea against the no-HU arm. 381 released rows, 144 of them non-targeting
  controls (held out, below).
- :class:`CrisprSgs1SubstitutionGuo2018Dataset` -- Supplementary Data 2
  (``si/si5.xlsx``): 114 guide+donors that substitute one of nine conserved Sgs1
  helicase residues, each scored at 5, 10, 20 and 40 mM HU (456 records). 132 released
  rows x 4 doses = 528 cells, 18 rows x 4 = 72 of them controls.
- :class:`CrisprOrfSmorfDeletionGuo2018Dataset` -- Supplementary Data 3
  (``si/si6.xlsx``): 622 guide+donors that delete 60 bp from the 5' terminus of 42
  essential ORFs, 265 non-essential ORFs and 315 smORFs, each scored in four screens
  (essentiality, heat, HU, fluconazole; 2,488 records). 660 released rows x 4 screens
  = 2,640 cells, 38 rows x 4 = 152 of them no-target controls.

THE RECORD IS A SIGNED LOG2 RATIO, so it is an ``EnvironmentResponsePhenotype`` with
``measurement_type=log2_ratio`` and ``assay_type=pooled_competitive_growth_barcode``
(the guide+donor amplicon is the barcode), never a ``FitnessPhenotype`` (a strictly
positive ko/wt ratio). The released quantity is defined in the Methods: "A fold-change
(FC) for each guid $^ { + }$ donor is calculated as follows" with FC_i =
(test_i/test_total_i)/(control_i/control_total_i), and the tables give "the average
$\\mathrm { l o g } _ { 2 } \\mathrm { F C }$ values of the duplicates and $P$ -values
(two-tailed $Z$ -test)". So ``environment_response`` is the released average log2 FC,
``environment_response_p_value`` the released two-tailed Z-test p-value, ``n_samples``
2 and ``sample_unit`` ``biological_replicate``. The reference is the control arm, whose
response is 0 by the definition of the ratio.

NO DISPERSION IS RELEASED. Each table releases the per-replicate READ COUNTS (control
count/total and test count/total of Replicate 1 and Replicate 2, in the ``si4.xlsx``
columns and in the ``Replicate 1`` / ``Replicate 2`` sheets of ``si5.xlsx`` and
``si6.xlsx``) but no standard deviation, standard error or per-replicate log2 FC. A
per-replicate response is therefore NOT stored: computing log2 of a count ratio would
substitute our arithmetic for released bytes, and the records would carry a number the
paper never states. ``environment_response_uncertainty``, its type and the derived SE
are typed ``not_reported_by_primary`` gaps on every record, and the counts stay in the
sha256-pinned mirror.

THE BONFERRONI COLUMN IS NOT A SECOND NUMBER. Each table's header carries the corrected
alpha (``0.000210970464135021`` = 0.05/237 for the tiling table, ``0.00043859649122807``
= 0.05/114 for the substitution table, ``8.03858520900322e-05`` = 0.05/622 for the
ORF/smORF table -- in each case 0.05 over the number of TARGETING members) and each row
a TRUE/False call. The call is exactly ``p < alpha``: :func:`audit_significance_calls`
checks that identity for all 3,549 released cells at build time and raises on a single
disagreement, so the boolean is a function of the stored p-value and the table's own
alpha rather than a third value that had to be stored. No adjusted p-value is released,
so ``environment_response_p_value_adjusted`` and ``p_value_adjustment_method`` stay
None.

THE CALL IS SPELLED THREE WAYS AND ONE OF THEM IS UNDEFINED. Measured on the cells:
Supplementary Data 1 writes 77 of its positive calls as the TEXT ``TRUE**`` and 7 as a
boolean TRUE (297 boolean False), while Supplementary Data 2 and 3 use booleans only
(65 and 203 True). Nothing in the article, in the supplementary document (``si1.docx``,
which holds only the figure legends) or in the tables' own headers defines the
asterisks, and the starred and unstarred rows satisfy the SAME ``p < alpha`` identity,
so the mark adds no number. :func:`parse_significance_call` therefore keeps the cell
verbatim on :class:`Measurement` over a CLOSED vocabulary (an unmeasured spelling
raises rather than being coerced), the per-table spelling counts are written to
``preprocess/released_significance_calls.json`` at build time, and nothing is stored on
the record: no field of the schema can state an annotation the source never defines.

THE GUIDE AND DONOR ARE READ OUT OF THE RELEASED CONTIG, MEASURED NOT ASSUMED. Every
``guide+donor sequence`` cell is 235 nt with the same layout, which the Methods name
piece by piece: an 18 nt constant head that is the tail of the first-round forward
primer (``...CCGATCTNNNNNNAGTGAAAGATAAATGATC``), the 20 nt N20 spacer, the 99 nt
``sgtail`` quoted verbatim in the Methods, the 80 nt donor ("80-bp donors", "80 bp total
homology"), and an 18 nt constant tail that is the reverse complement of the reverse
primer (``GCGAATTGGGTACCATGT``). Measured on the released bytes: positions 0-17,
38-136 and 217-234 take exactly one value across all 1,173 contigs of the three tables,
and positions 18-37 and 137-216 vary. :func:`split_guide_donor` enforces that layout on
every contig it splits.

PERTURBATION PLACEMENT follows the form of the identifier each table releases, and no
annotation or synonym table is consulted:

- Supplementary Data 3 releases SYSTEMATIC names (``YHR099W``, ``YBL026W``), and the
  edit is a Cas9 cut repaired from a donor that deletes the 5' terminus including the
  start codon ("the smORF deletion library was designed to delete 60 bp from the $5 ^ {
  \\prime }$ terminus of each target, including the initiating ATG when possible"), so
  each record carries a ``CrisprDeletionPerturbation`` with the SpCas9 construct, the
  N20 spacer and the 80 nt donor.
- Supplementary Data 1 and 2 release an ALLELE label (``sgs1Δ1_20``, ``Ala_H908``)
  against the gene the paper names only as ``SGS1``. Mapping ``SGS1`` onto a systematic
  name would key a record through a synonym table, so the target is a
  ``ReleasedIdentifierPerturbation`` with ``systematic_gene_name='SGS1'``,
  ``released_kind=sequence_allele`` and ``strain_label`` the released member name. That
  leaf carries no construct field (``crispr`` is reserved for the two dead-Cas kinds)
  and no donor field, so the 235 nt contig of these two tables is NOT stored on the
  record; it stays in the pinned mirror, keyed by the member name, and an additive
  construct carrier for an in-gene CRISPR allele is the change that would store it.
- Every record also carries the Cas9 cassette the screened cells hold ("YAC2563 was
  constructed by one-step integration of a PmlI-linearized plasmid carrying
  human-codon-optimized Cas9 ... along with a linked NatMX drug selection marker
  (AC6218) into the HO locus"), as a ``GeneAdditionPerturbation`` with a typed gap on
  its placement: the AC6218 map is not released. Because that cassette is an EDIT in
  the genotype, the record's ``ReferenceGenome`` names the strain it was integrated
  INTO, the parent ``YAC2370`` ("All strains were derived from YAC2370 (BY4741
  derivative ...)"), never ``YAC2563``, which already carries it; that is also what the
  essentiality screen's control arm is, a strain lacking Cas9.

HELD OUT, NOT DROPPED: the non-targeting controls. 144 ``control_junkguide+junkdonor_N``
rows of Supplementary Data 1, 18 ``control_junkguideA/B+donor_<residue>`` rows x 4 doses
of Supplementary Data 2 and 38 ``notarget_N`` rows x 4 screens of Supplementary Data 3
(368 cells) are guide+donor plasmids that edit no locus: "Non-targeting control guides
paired with sequence that lack homology regions to qualify as donors are used as
controls". There is no identified perturbation for such a record to state, and 144
control rows of one table would otherwise collide as one genotype, so each is listed by
name with its values in ``preprocess/dropped_records.json`` and admitted the day a leaf
for a plasmid-borne non-targeting construct exists. Nothing else is held out.

THE ESSENTIALITY SCREEN CARRIES NO ENVIRONMENTAL EDIT, by the release's own design:
"the control experiment for essentiality screen was performed in a yeast strain lacking
Cas9", in the same medium at the same temperature. Those 622 records are a measured
condition with no edit, the standing the L3 ``environment_perturbed`` rule gives a
released control arm, and :data:`UNPERTURBED_RECORDS` declares the count.

THE MEDIUM IS SC-Ura. The Methods state the selection ("$\\mathrm { U r a } ^ { + }$
colonies were selected on synthetic complete (SC) medium deficient in uracil (SC-Ura)")
and then say only "liquid media" for the outgrowth the counts come from. The guide+donor
is plasmid-borne on a URA3 vector, so the uracil dropout is what keeps it, and the
shared ``media.SC_URA`` object is used with that reasoning recorded on :data:`MEDIUM`.
Aerobicity is a typed gap: the Methods state no oxygen regime or shaking for the liquid
cultures.

SUPPLEMENTARY DATA 4 (``si/si7.xlsx``) IS NOT A MEASUREMENT OF THIS SCREEN. Its four
sheets hold amino-acid length and human conservation from YeastMine, FPKM values
recomputed from an unrelated SRA run (SRR3126113) and PredictProtein secondary-structure
fractions, for the hits and non-hits of the smORF/ORF library. They are annotations of
the targets, not genotype x environment measurements, so no record is built from them.
"""

from __future__ import annotations

import json
import logging
import os
import os.path as osp
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from typing import Any

import openpyxl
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
from torchcell.datamodels.media import SC_URA
from torchcell.datamodels.schema import (
    AssayType,
    Concentration,
    ConcentrationUnit,
    CrisprConstruct,
    CrisprDeletionPerturbation,
    Environment,
    EnvironmentResponseExperiment,
    EnvironmentResponseExperimentReference,
    EnvironmentResponsePhenotype,
    Experiment,
    ExperimentReference,
    GeneAdditionPerturbation,
    GenePerturbationType,
    Genotype,
    Localization,
    MeasurementType,
    Publication,
    ReferenceGenome,
    ReleasedIdentifierPerturbation,
    ReleasedKind,
    SampleUnit,
    SmallMoleculePerturbation,
    Temperature,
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

DOI = "10.1038/nbt.4147"
PMC_ID = "PMC5990468"

CITATION_KEY = "guoHighthroughputCreationFunctional2018"
RAW_DIR_REL = f"torchcell-raw/{CITATION_KEY}"

#: The MinerU OCR of the article, the artifact every SourcedValue quote is pinned to.
PAPER_MD = "paper.md"
PAPER_MD_SHA256 = "d64d85ccc3e8a1ad9b30ac0366b73cea5f25356eedcbcce8f5eff962b9709657"

TILING_FILENAME = "si4.xlsx"
TILING_REL = "si/si4.xlsx"
TILING_SHA256 = "53c6a638d502fe19193a0d649d7bcd6bd1819b7bce4518b4267f6ced5b8af480"
SUBSTITUTION_FILENAME = "si5.xlsx"
SUBSTITUTION_REL = "si/si5.xlsx"
SUBSTITUTION_SHA256 = "ce51e83d500cdaa0cab65a15499c55526919a632fb6844664811935199955cda"
ORF_FILENAME = "si6.xlsx"
ORF_REL = "si/si6.xlsx"
ORF_SHA256 = "ec8d0041a396992124c77f08ab8cf194fcfd0ac85d1a97013276f9fa813fc5d9"


def _paper(
    value: Any, quote: str, *, page: str, note: str | None = None
) -> SourcedValue:
    """Bind a value to a verbatim quote in the sha256-pinned OCR of the article."""
    return SourcedValue(
        value=value,
        quote=quote,
        note=note,
        provenance=Provenance(
            source_uri=PAPER_MD,
            citation_key=CITATION_KEY,
            sha256=PAPER_MD_SHA256,
            method="MinerU OCR of the publisher PDF (torchcell-library mirror)",
            page=page,
        ),
    )


_STRAIN_QUOTE = (
    "All strains were derived from YAC2370 (BY4741 derivative; MATa his3∆ leu2∆ "
    "met15∆ ura3∆). YAC2563 was constructed by one-step integration of a "
    "PmlI-linearized plasmid carrying human-codon-optimized Cas9 with expression under "
    "the control of the NOP1 promoter along with a linked NatMX drug selection marker "
    "(AC6218) into the HO locus."
)
_SC_URA_QUOTE = (
    "$\\mathrm { U r a } ^ { + }$ colonies were selected on synthetic complete (SC) "
    "medium deficient in uracil (SC-Ura). All growth was at $3 0 ~ ^ { \\circ } "
    "\\mathrm { C }$ ."
)
_SGS1_HU_QUOTE = (
    "For the experiments with SGS1 mutants, hydroxyurea (Sigma-Aldrich) was added to "
    "final concentrations of $5 \\mathrm { m M }$ , $1 0 ~ \\mathrm { m M }$ , $2 0 ~ "
    "\\mathrm { m M }$ , and $4 0 ~ \\mathrm { m M }$ ."
)
_SMORF_DRUG_QUOTE = (
    "For the smORF library drug conditions, fluconazole (Sigma-Aldrich) and HU "
    "(Sigma-Aldrich) were added to final concentrations of $2 5 \\mu \\mathrm { g } / "
    "\\mathrm { m l }$ and $1 0 0 ~ \\mathrm { m M }$ , respectively."
)
_SMORF_SCREEN_QUOTE = (
    "In addition, transformants from the Cas9-expressing cells were also grown in "
    "liquid media containing either $1 0 0 \\mathrm { m M }$ HU, $2 5 \\mu \\mathrm { "
    "g } / \\mathrm { m l }$ fluconazole, or subject to $3 7 ^ { \\circ } \\mathrm { C "
    "}$ for 2 d."
)
_FC_QUOTE = "A fold-change (FC) for each guid $^ { + }$ donor is calculated as follows:"
_AVERAGE_QUOTE = (
    "The average $\\mathrm { l o g } _ { 2 } \\mathrm { F C }$ values of the duplicates "
    "and $P$ -values (two-tailed $Z$ -test) corresponding to each tested guid $^ { + }$ "
    "donor for each library are provided in Supplementary Data 1 and 2."
)

MEDIUM = _paper(
    "SC-Ura",
    _SC_URA_QUOTE,
    page="Online Methods, 'Yeast strains and growth conditions'",
    note="the Methods name SC-Ura as the selective medium and then say only 'liquid "
    "media' for the 1:100 outgrowth the read counts come from; the guide+donor is "
    "borne on a URA3 2 micron vector ('Guide+donor plasmids were built in the yeast "
    "pRS426 2 micron backbone containing the URA3 selection marker'), so the uracil "
    "dropout is what retains it. The shared media.SC_URA object is used and this "
    "reading is recorded here rather than left implicit",
)
TEMPERATURE_C = _paper(
    30.0, _SC_URA_QUOTE, page="Online Methods, 'Yeast strains and growth conditions'"
)
HEAT_TEMPERATURE_C = _paper(
    37.0, _SMORF_SCREEN_QUOTE, page="Online Methods, 'Transformation into yeast'"
)
SGS1_HU_DOSES_MM = _paper(
    (5.0, 10.0, 20.0, 40.0),
    _SGS1_HU_QUOTE,
    page="Online Methods, 'Yeast strains and growth conditions'",
    note="Supplementary Data 2 scores the amino-acid substitution library at all four "
    "doses; Supplementary Data 1 scores the tiling library at 40 mM only ('diluted "
    "1:100 in liquid media that contained either no HU or 40 mM HU')",
)
TILING_HU_MM = _paper(
    40.0,
    "colonies were scraped off the plates, diluted 1:100 in liquid media that "
    "contained either no HU or $4 0 ~ \\mathrm { m M }$ HU, and grown for 2 d.",
    page="Online Methods, 'Transformation into yeast'",
)
SMORF_HU_MM = _paper(
    100.0,
    _SMORF_DRUG_QUOTE,
    page="Online Methods, 'Yeast strains and growth conditions'",
)
FLUCONAZOLE_UG_PER_ML = _paper(
    25.0,
    _SMORF_DRUG_QUOTE,
    page="Online Methods, 'Yeast strains and growth conditions'",
)
N_REPLICATES = _paper(
    2,
    "All experiments were done in duplicate.",
    page="Online Methods, 'Transformation into yeast'",
    note="the SGS1 libraries carry the same design: 'Experiments were done in "
    "duplicate.'; each figure legend says 'n = 2 independent yeast library "
    "transformations'",
)
EFFECTOR = _paper(
    "SpCas9",
    "Our method employs the commonly used Streptococcus pyogenes Cas9 (SpCas9), which "
    "limits the potential target sites because of its PAM-specific requirement.",
    page="Discussion",
)
CAS9_CASSETTE = _paper(
    "AC6218 integrated at HO",
    _STRAIN_QUOTE,
    page="Online Methods, 'Yeast strains and growth conditions'",
    note="human-codon-optimized Cas9 under the NOP1 promoter with a linked NatMX "
    "marker, integrated at the HO locus of the BY4741 derivative YAC2370 to make "
    "YAC2563; present in every screened cell",
)
BACKGROUND_STRAIN = _paper(
    "YAC2563",
    _STRAIN_QUOTE,
    page="Online Methods, 'Yeast strains and growth conditions'",
    note="the Cas9-expressing strain every screened library member was built in; it "
    "IS the parent plus the Cas9 cassette, so it is not the record's reference "
    "genome (see PARENT_STRAIN)",
)
PARENT_STRAIN = _paper(
    "YAC2370",
    _STRAIN_QUOTE,
    page="Online Methods, 'Yeast strains and growth conditions'",
    note="the reference genome of every record: the Cas9 + NatMX cassette is stated as "
    "a GeneAdditionPerturbation in the genotype, so the background it is written "
    "against is the strain it was integrated INTO ('YAC2563 was constructed by "
    "one-step integration of ... (AC6218) into the HO locus' of YAC2370), never "
    "YAC2563, which would carry that cassette twice. It is also what the "
    "essentiality screen's control arm is: 'the control experiment for essentiality "
    "screen was performed in a yeast strain lacking Cas9'",
)
DURATION_HOURS = _paper(
    48.0,
    "colonies were scraped off the plates, diluted 1:100 in liquid media that "
    "contained either no HU or $4 0 ~ \\mathrm { m M }$ HU, and grown for 2 d.",
    page="Online Methods, 'Transformation into yeast'",
    note="2 d of liquid outgrowth is what every arm of all three libraries is counted "
    "after: the SGS1 libraries by this sentence, the smORF library by 'Colonies were "
    "scraped and diluted 1:100 in liquid media and grown for 2 d. In addition, "
    "transformants from the Cas9-expressing cells were also grown in liquid media "
    "containing either $1 0 0 \\mathrm { m M }$ HU, $2 5 \\mu \\mathrm { g } / "
    "\\mathrm { m l }$ fluconazole, or subject to $3 7 ^ { \\circ } \\mathrm { C }$ "
    "for 2 d.'",
)
ASSEMBLY = _paper(
    "GCA_000146045.2",
    "BWA (version 0.6.1-r104) was used to align the reads to the S288C genome "
    "downloaded from GenBank as assembly GCA_000146045.2.",
    page="Online Methods, 'Whole genome sequencing to detect off-target effects'",
    note="the only assembly the paper names; the records' reference genome states it",
)
FOLD_CHANGE = _paper(
    "FC_i = (test_i / test_total_i) / (control_i / control_total_i)",
    _FC_QUOTE,
    page="Online Methods, 'Data analysis and fitness calculation'",
)
AVERAGE_AND_TEST = _paper(
    "average log2 FC of the duplicates, two-tailed Z test",
    _AVERAGE_QUOTE,
    page="Online Methods, 'Data analysis and fitness calculation'",
)
SGS1_CONTROL_ARM = _paper(
    "the experiment performed in the absence of HU",
    "The control experiment for each SGS1 library (tiling deletion and amino acid "
    "substitutions) was the experiment performed in the absence of HU.",
    page="Online Methods, 'Data analysis and fitness calculation'",
)
SMORF_CONTROL_ARMS = _paper(
    "no stress for heat/HU/fluconazole; a strain lacking Cas9 for essentiality",
    "While the control experiment for the last three test conditions was conducted in "
    "the absence of the environmental stress, the control experiment for essentiality "
    "screen was performed in a yeast strain lacking Cas9.",
    page="Online Methods, 'Data analysis and fitness calculation'",
)
TILING_DESIGN = _paper(
    "20-amino-acid deletions on a 5-amino-acid sliding window across SGS1",
    "For the SGS1 tiling deletion library with a sliding window of 15 bp, we generated "
    "donor sequences with 80 bp total homology flanking each 60-bp deletion region, "
    "then coupled a 20-bp guide RNA that was present in each deletion region closest "
    "to the middle of the section being removed.",
    page="Online Methods, 'Guide+donor library design'",
)
SUBSTITUTION_DESIGN = _paper(
    "conserved Sgs1 helicase residues changed to every other amino acid",
    "For the Sgs1 amino acid library, we targeted the conserved residues previously "
    "reported by Kusano et al. $( 1 9 9 9 ) ^ { 4 2 }$ and also included the known "
    "catalytic residue lysine 706 (K706) as a positive control. The N20 was positioned "
    "closest to the target residue and 80-bp donors were designed to change the "
    "conserved target residue to every other amino acid.",
    page="Online Methods, 'Guide+donor library design'",
)
SMORF_DESIGN = _paper(
    "60 bp deleted from the 5' terminus, including the initiating ATG when possible",
    "Finally, the smORF deletion library was designed to delete 60 bp from the $5 ^ { "
    "\\prime }$ terminus of each target, including the initiating ATG when possible.",
    page="Online Methods, 'Guide+donor library design'",
)
NON_TARGETING_CONTROLS = _paper(
    "non-targeting guides paired with sequence that is not a donor",
    "Non-targeting control guides paired with sequence that lack homology regions to "
    "qualify as donors are used as controls and are shown in orange.",
    page="Figure 2 legend",
    note="why the control rows are held out: such a plasmid edits no locus, so the "
    "record has no identified perturbation to state",
)
SGTAIL_SOURCE = _paper(
    "GTTTTAGAGCTAGAAATAGCAAGTTAAAATAAGGCTAGTCCGTTATCAACTTGAAAAAGTGGCACCGAGTCGGTGGTG"
    "CTTTTTTTGTTTTTTATGTCT",
    "Only sequences that contained the perfectly matched N20, sgtail "
    "(GTTTTAGAGCTAGAAATAGCAAGTTAAAATAAGGC "
    "TAGTCCGTTATCAACTTGAAAAAGTGGCACCGAGTCGGTGGTGCTTT TTTTGTTTTTTATGTCT) and donor "
    "sequences were included in count generation.",
    page="Online Methods, 'Preprocessing of library sequences and count generation'",
    note="the OCR wraps the sgtail across lines, so the stored value is the same "
    "string with the two line breaks removed; it is the 99 nt constant block of every "
    "released contig",
)
AMPLICON_PRIMERS = _paper(
    ("AGTGAAAGATAAATGATC", "GCGAATTGGGTACCATGT"),
    "The first round amplified each guide $^ +$ donor with forward "
    "(CTTTCCCTACACGACGCTC TTCCGATCTNNNNNNAGTGAAAGATAAATGATC) and reverse primers "
    "(GGAGTTCAGACGTGTGCTCTTCCGATCTGCGAATTGGGTACCATGT) hybridizing to common flanking "
    "regions.",
    page="Online Methods, 'Guide+donor library preparation and sequencing'",
    note="the released contig opens with the forward primer's 18 nt locus-proximal "
    "tail and closes with the reverse complement of the reverse primer's 18 nt tail",
)

# --------------------------------------------------------------------------- #
# The released contig layout, measured on the bytes and named by the Methods.
# --------------------------------------------------------------------------- #
#: 18 nt constant head of every released contig (the forward primer's tail).
AMPLICON_HEAD = "AGTGAAAGATAAATGATC"
#: 99 nt sgRNA structural tail, verbatim from the Methods.
SGTAIL = (
    "GTTTTAGAGCTAGAAATAGCAAGTTAAAATAAGGCTAGTCCGTTATCAACTTGAAAAAGTGGCACCGAGTCGGTGGTG"
    "CTTTTTTTGTTTTTTATGTCT"
)
#: 18 nt constant tail of every released contig (reverse complement of the reverse
#: primer's tail ``GCGAATTGGGTACCATGT``).
AMPLICON_TAIL = "ACATGGTACCCAATTCGC"
GUIDE_LENGTH = 20
DONOR_LENGTH = 80
CONTIG_LENGTH = (
    len(AMPLICON_HEAD) + GUIDE_LENGTH + len(SGTAIL) + DONOR_LENGTH + len(AMPLICON_TAIL)
)
#: The escape openpyxl returns for the illegal characters that pad one cell of
#: Supplementary Data 1 (``sgs1Δ1421-1440``: the 235 nt contig followed by 1,279
#: ``_xFFFF_`` escapes and one private-use character).
EXCEL_ILLEGAL_ESCAPE = "_xFFFF_"
EXCEL_PRIVATE_USE = ""


def normalize_contig(raw: str) -> str:
    """The released 235 nt contig, with the one padded cell's Excel escapes removed."""
    contig = raw.replace(EXCEL_ILLEGAL_ESCAPE, "").replace(EXCEL_PRIVATE_USE, "")
    if len(contig) != CONTIG_LENGTH:
        raise ValueError(
            f"released contig is {len(contig)} nt after removing Excel escapes, "
            f"expected {CONTIG_LENGTH}: {contig[:60]!r}"
        )
    return contig


def split_guide_donor(raw: str) -> tuple[str, str]:
    """Split a released contig into its N20 spacer and its 80 nt donor.

    The layout is the Methods' own: ``head + N20 + sgtail + donor + tail``, with the
    head, the sgtail and the tail constant across every released contig. Any contig
    that does not carry all three constants is refused rather than split by position.
    """
    contig = normalize_contig(raw)
    head = contig[: len(AMPLICON_HEAD)]
    guide_start = len(AMPLICON_HEAD)
    guide = contig[guide_start : guide_start + GUIDE_LENGTH]
    tail_start = guide_start + GUIDE_LENGTH
    sgtail = contig[tail_start : tail_start + len(SGTAIL)]
    donor_start = tail_start + len(SGTAIL)
    donor = contig[donor_start : donor_start + DONOR_LENGTH]
    tail = contig[donor_start + DONOR_LENGTH :]
    if head != AMPLICON_HEAD or sgtail != SGTAIL or tail != AMPLICON_TAIL:
        raise ValueError(
            f"released contig does not carry the Methods' constant blocks: "
            f"head={head!r} sgtail={sgtail!r} tail={tail!r}"
        )
    return guide, donor


# --------------------------------------------------------------------------- #
# The released tables.
# --------------------------------------------------------------------------- #
#: Rows each supplementary table releases (data rows under its two header rows).
TILING_ROWS = 381
SUBSTITUTION_ROWS = 132
ORF_ROWS = 660
#: Bonferroni-corrected alpha each table's header states, and 0.05 over how many
#: targeting members it is.
TILING_ALPHA = 0.000210970464135021
SUBSTITUTION_ALPHA = 0.00043859649122807
ORF_ALPHA = 8.03858520900322e-05
TILING_TESTS = 237
SUBSTITUTION_TESTS = 114
ORF_TESTS = 622

LIBRARY_TILING = "SGS1 tiling deletion"
LIBRARY_SUBSTITUTION = "Sgs1 amino acid substitution"
LIBRARY_ORF_SMORF = "ORF/smORF deletion"

#: Screen labels, each the table header's own word for the screen.
SCREEN_TILING = "40 mM HU"
SUBSTITUTION_SCREENS: tuple[tuple[str, float, int], ...] = (
    ("5mM HU", 5.0, 3),
    ("10mM HU", 10.0, 9),
    ("20mM HU", 20.0, 15),
    ("40mM HU", 40.0, 21),
)
#: ``(header label, first column, extra columns before the class column)`` of the four
#: ORF/smORF blocks; the essentiality block alone carries the contig column.
ORF_SCREENS: tuple[tuple[str, int, int], ...] = (
    ("Essentiality screen", 0, 1),
    ("Heat screen", 7, 0),
    ("HU screen", 13, 0),
    ("FLU screen", 19, 0),
)
#: Records of the ORF/smORF build whose environment carries no edit (the essentiality
#: screen is run against a no-Cas9 strain in the same medium at the same temperature).
UNPERTURBED_RECORDS = ORF_TESTS


class Measurement(BaseModel):
    """One released (guide+donor, screen) cell of a Guo 2018 supplementary table."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    library: str
    screen: str
    member_name: str
    target: str | None
    target_class: str | None
    contig: str | None
    log2_fold_change: float
    p_value: float
    #: The Bonferroni cell exactly as the table writes it (``'TRUE**'``, ``'True'``,
    #: ``'False'``), kept verbatim so the starred spelling is not silently normalized.
    significance_call: str
    significant: bool
    is_control: bool


def _sheet_rows(path: str | Path, sheet: str) -> list[tuple[Any, ...]]:
    """Every row of one worksheet, values only, headers included."""
    workbook = openpyxl.load_workbook(path, read_only=True, data_only=True)
    try:
        return list(workbook[sheet].iter_rows(values_only=True))
    finally:
        workbook.close()


#: Every spelling the three tables use in their Bonferroni column. Supplementary Data 1
#: writes 77 of its calls as the TEXT ``TRUE**`` and 7 as a boolean TRUE (the 297 False
#: calls and both other tables' cells are booleans); neither the article, the
#: supplementary document nor the table itself defines the asterisks, and both spellings
#: satisfy the same ``p < alpha`` identity (:func:`audit_significance_calls`).
SIGNIFICANCE_CALLS: dict[str, bool] = {"TRUE": True, "TRUE**": True, "FALSE": False}


def parse_significance_call(cell: Any) -> tuple[str, bool]:
    """The Bonferroni cell verbatim, and the boolean it states.

    The vocabulary is closed: a spelling this module has not measured in the released
    bytes raises rather than being coerced, because an unrecognized mark would carry
    information the stored p-value does not.
    """
    call = str(cell)
    parsed = SIGNIFICANCE_CALLS.get(call.upper())
    if parsed is None:
        raise ValueError(
            f"unknown Bonferroni call {call!r}; this module knows "
            f"{sorted(SIGNIFICANCE_CALLS)}"
        )
    return call, parsed


def released_call_spellings(measurements: Sequence[Measurement]) -> dict[str, int]:
    """How many released cells carry each verbatim spelling of the Bonferroni call."""
    counts: dict[str, int] = {}
    for measurement in measurements:
        counts[measurement.significance_call] = (
            counts.get(measurement.significance_call, 0) + 1
        )
    return dict(sorted(counts.items()))


def _check_alpha(observed: Any, expected: float, table: str) -> None:
    """The table header's Bonferroni alpha is the one this module pins."""
    if float(observed) != expected:
        raise ValueError(
            f"{table} header states alpha {observed!r}, this module pins {expected!r}"
        )


def audit_significance_calls(measurements: Sequence[Measurement], alpha: float) -> None:
    """Assert the released TRUE/False call is exactly ``p < alpha`` on every row.

    The tables release a Bonferroni call and no adjusted p-value. The call is stored
    nowhere because this identity holds for every released cell; a disagreement means
    the call carries information the p-value does not and raises instead of being
    silently discarded.
    """
    disagreeing = [
        m.member_name for m in measurements if (m.p_value < alpha) is not m.significant
    ]
    if disagreeing:
        raise RuntimeError(
            f"{len(disagreeing)} released rows whose Bonferroni call is not "
            f"p < {alpha}: {disagreeing[:10]}"
        )


def read_tiling(path: str | Path) -> list[Measurement]:
    """Supplementary Data 1: 381 rows, one 40 mM HU measurement each."""
    rows = _sheet_rows(path, "Sheet1")
    _check_alpha(rows[1][4], TILING_ALPHA, "Supplementary Data 1")
    data = [row for row in rows[2:] if row[0] is not None]
    if len(data) != TILING_ROWS:
        raise ValueError(
            f"Supplementary Data 1 has {len(data)} rows, expected {TILING_ROWS}"
        )
    measurements = []
    for row in data:
        call, significant = parse_significance_call(row[4])
        measurements.append(
            Measurement(
                library=LIBRARY_TILING,
                screen=SCREEN_TILING,
                member_name=str(row[0]),
                target=None if str(row[0]).startswith("control") else "SGS1",
                target_class=None,
                contig=normalize_contig(str(row[1])),
                log2_fold_change=float(row[2]),
                p_value=float(row[3]),
                significance_call=call,
                significant=significant,
                is_control=str(row[0]).startswith("control"),
            )
        )
    audit_significance_calls(measurements, TILING_ALPHA)
    return measurements


def read_substitutions(path: str | Path) -> list[Measurement]:
    """Supplementary Data 2: 132 rows x four HU doses."""
    rows = _sheet_rows(path, "Sheet1")
    data = [row for row in rows[2:] if row[0] is not None]
    if len(data) != SUBSTITUTION_ROWS:
        raise ValueError(
            f"Supplementary Data 2 has {len(data)} rows, expected {SUBSTITUTION_ROWS}"
        )
    measurements: list[Measurement] = []
    for label, _dose, column in SUBSTITUTION_SCREENS:
        _check_alpha(
            rows[1][column + 3], SUBSTITUTION_ALPHA, f"Supplementary Data 2 {label}"
        )
        if str(rows[0][column]) != label:
            raise ValueError(
                f"Supplementary Data 2 column {column} is headed {rows[0][column]!r}, "
                f"expected {label!r}"
            )
        for row in data:
            name = str(row[column])
            if name != str(row[3]):
                raise ValueError(
                    f"Supplementary Data 2 row {row[3]!r} is {name!r} in block {label}"
                )
            call, significant = parse_significance_call(row[column + 3])
            measurements.append(
                Measurement(
                    library=LIBRARY_SUBSTITUTION,
                    screen=label,
                    member_name=name,
                    target=None if name.startswith("control") else "SGS1",
                    target_class=None,
                    contig=normalize_contig(str(row[2])),
                    log2_fold_change=float(row[column + 1]),
                    p_value=float(row[column + 2]),
                    significance_call=call,
                    significant=significant,
                    is_control=name.startswith("control"),
                )
            )
    audit_significance_calls(measurements, SUBSTITUTION_ALPHA)
    return measurements


def read_orf_smorf(path: str | Path) -> list[Measurement]:
    """Supplementary Data 3: 660 rows x four screens, each block ordered its own way."""
    rows = _sheet_rows(path, "Sheet1")
    data = rows[2:]
    contigs = {
        str(row[0]): normalize_contig(str(row[1])) for row in data if row[0] is not None
    }
    measurements: list[Measurement] = []
    for label, column, offset in ORF_SCREENS:
        _check_alpha(
            rows[1][column + 4 + offset], ORF_ALPHA, f"Supplementary Data 3 {label}"
        )
        if str(rows[0][column]) != label:
            raise ValueError(
                f"Supplementary Data 3 column {column} is headed {rows[0][column]!r}, "
                f"expected {label!r}"
            )
        block = [row for row in data if row[column] is not None]
        if len(block) != ORF_ROWS:
            raise ValueError(
                f"Supplementary Data 3 {label} has {len(block)} rows, expected {ORF_ROWS}"
            )
        for row in block:
            target = str(row[column])
            target_class = str(row[column + 1 + offset])
            is_control = target_class == "No target controls"
            call, significant = parse_significance_call(row[column + 4 + offset])
            measurements.append(
                Measurement(
                    library=LIBRARY_ORF_SMORF,
                    screen=label,
                    member_name=target,
                    target=None if is_control else target,
                    target_class=target_class,
                    contig=None if is_control else contigs[target],
                    log2_fold_change=float(row[column + 2 + offset]),
                    p_value=float(row[column + 3 + offset]),
                    significance_call=call,
                    significant=significant,
                    is_control=is_control,
                )
            )
    audit_significance_calls(measurements, ORF_ALPHA)
    return measurements


# --------------------------------------------------------------------------- #
# Genotype, environment, phenotype.
# --------------------------------------------------------------------------- #
def _cas9_placement_gap() -> ProvenanceGap:
    """The typed absence of a sequence for the AC6218 Cas9 integration plasmid."""
    return ProvenanceGap(
        field="placement",
        reason=ProvenanceGapReason.not_released_by_primary,
        looked_in=Provenance(
            source_uri=PAPER_MD,
            citation_key=CITATION_KEY,
            sha256=PAPER_MD_SHA256,
            method="MinerU OCR of the publisher PDF (torchcell-library mirror)",
            page="Online Methods, 'Yeast strains and growth conditions'; 'Plasmids'",
        ),
        note="the paper names the integration plasmid (AC6218) and deposits no map or "
        "accession for it, so there are no construct bytes to point at",
    )


def cas9_cassette() -> GeneAdditionPerturbation:
    """The human-codon-optimized Cas9 + NatMX cassette at HO that YAC2563 carries."""
    return GeneAdditionPerturbation(
        systematic_gene_name="cas9",
        gene_namespace="scerevisiae_s288c_sgd_systematic",
        perturbed_gene_name="cas9",
        source_organism="Streptococcus pyogenes (human-codon-optimized cas9)",
        is_heterologous=True,
        localization=Localization.chromosomal_integration,
        construct_name="AC6218",
        integration_locus="HO",
        placement=None,
        provenance_gaps=[_cas9_placement_gap()],
    )


#: The systematic-name slot of the constant Cas9 cassette, for the verifier entry.
BACKGROUND_GENES = frozenset({"cas9"})


def sgs1_allele(member_name: str) -> ReleasedIdentifierPerturbation:
    """One SGS1 guide+donor member under the allele label its table releases."""
    return ReleasedIdentifierPerturbation(
        systematic_gene_name="SGS1",
        gene_namespace="scerevisiae_s288c_sgd_systematic",
        perturbed_gene_name="SGS1",
        identifier_kind="gene symbol of the edited gene, as the paper writes it",
        released_kind=ReleasedKind.sequence_allele,
        strain_label=member_name,
        strain_id=BACKGROUND_STRAIN.value,
    )


def orf_deletion(target: str, contig: str) -> CrisprDeletionPerturbation:
    """One ORF/smORF member: an SpCas9 cut repaired from the released 80 nt donor."""
    guide, donor = split_guide_donor(contig)
    return CrisprDeletionPerturbation(
        systematic_gene_name=target,
        perturbed_gene_name=target,
        crispr=CrisprConstruct(
            effector=EFFECTOR.value, guide_sequence=guide, n_guides=1
        ),
        donor_sequence=donor,
    )


def genotype_for(measurement: Measurement) -> Genotype:
    """The strain one record was measured on: the Cas9 cassette plus the member's edit."""
    if measurement.target is None:
        raise ValueError(
            f"{measurement.member_name!r} is a non-targeting control; it is held out, "
            "not given a genotype"
        )
    target: GenePerturbationType
    if measurement.library == LIBRARY_ORF_SMORF:
        if measurement.contig is None:
            raise ValueError(f"{measurement.member_name!r} has no released contig")
        target = orf_deletion(measurement.target, measurement.contig)
    else:
        target = sgs1_allele(measurement.member_name)
    return Genotype(perturbations=[cas9_cassette(), target])


def _hydroxyurea(millimolar: float) -> SmallMoleculePerturbation:
    """Hydroxyurea at one released dose."""
    return SmallMoleculePerturbation(
        compound=resolved_compound("hydroxyurea"),
        concentration=Concentration(
            value=millimolar, unit=ConcentrationUnit.millimolar
        ),
    )


def _fluconazole() -> SmallMoleculePerturbation:
    """Fluconazole at the released 25 ug/ml."""
    return SmallMoleculePerturbation(
        compound=resolved_compound("fluconazole"),
        concentration=Concentration(
            value=FLUCONAZOLE_UG_PER_ML.value, unit=ConcentrationUnit.ug_per_ml
        ),
    )


def _aerobicity_gap() -> ProvenanceGap:
    """The typed absence of an oxygen regime for the liquid outgrowth."""
    return ProvenanceGap(
        field="aerobicity",
        reason=ProvenanceGapReason.not_reported_by_primary,
        looked_in=Provenance(
            source_uri=PAPER_MD,
            citation_key=CITATION_KEY,
            sha256=PAPER_MD_SHA256,
            method="MinerU OCR of the publisher PDF (torchcell-library mirror)",
            page="Online Methods, 'Yeast strains and growth conditions'; "
            "'Transformation into yeast'",
        ),
        note="the Methods state the medium, the temperature and the 2 d outgrowth and "
        "never state shaking, vessel or oxygen regime, so no regime is asserted",
    )


def environment(
    *, temperature_c: float, perturbations: list[SmallMoleculePerturbation]
) -> Environment:
    """SC-Ura at one temperature, with the screen's compound edits."""
    return Environment(
        media=SC_URA,
        temperature=Temperature(value=temperature_c),
        perturbations=list(perturbations),
        aerobicity=None,
        provenance_gaps=[_aerobicity_gap()],
        duration_hours=DURATION_HOURS.value,
    )


def environments_for(screen: str) -> tuple[Environment, Environment]:
    """The (test, control) environments of one screen, as the Methods state them."""
    baseline = TEMPERATURE_C.value
    if screen == SCREEN_TILING:
        return (
            environment(
                temperature_c=baseline, perturbations=[_hydroxyurea(TILING_HU_MM.value)]
            ),
            environment(temperature_c=baseline, perturbations=[]),
        )
    for label, dose, _column in SUBSTITUTION_SCREENS:
        if screen == label:
            return (
                environment(temperature_c=baseline, perturbations=[_hydroxyurea(dose)]),
                environment(temperature_c=baseline, perturbations=[]),
            )
    if screen == "Essentiality screen":
        # No environmental edit: the control arm is a strain lacking Cas9, in the same
        # medium at the same temperature (SMORF_CONTROL_ARMS).
        return (
            environment(temperature_c=baseline, perturbations=[]),
            environment(temperature_c=baseline, perturbations=[]),
        )
    if screen == "Heat screen":
        return (
            environment(temperature_c=HEAT_TEMPERATURE_C.value, perturbations=[]),
            environment(temperature_c=baseline, perturbations=[]),
        )
    if screen == "HU screen":
        return (
            environment(
                temperature_c=baseline, perturbations=[_hydroxyurea(SMORF_HU_MM.value)]
            ),
            environment(temperature_c=baseline, perturbations=[]),
        )
    if screen == "FLU screen":
        return (
            environment(temperature_c=baseline, perturbations=[_fluconazole()]),
            environment(temperature_c=baseline, perturbations=[]),
        )
    raise ValueError(f"unknown screen {screen!r}")


def _units(library: str, screen: str, alpha: float) -> str:
    """The human-readable definition of the stored number for one screen."""
    return (
        f"average log2 fold-change of the {library} guide+donor's abundance in the "
        f"{screen} arm against its control arm, over 2 independent yeast library "
        "transformations; FC_i = (test_i / test_total_i) / (control_i / "
        "control_total_i) on guide+donor amplicon read counts. The p-value is the "
        "source's two-tailed Z test; the table's Bonferroni-corrected threshold is "
        f"alpha = {alpha!r}"
    )


def _dispersion_gaps() -> list[ProvenanceGap]:
    """The typed absence of any released dispersion of the averaged log2 FC."""
    looked_in = Provenance(
        source_uri=PAPER_MD,
        citation_key=CITATION_KEY,
        sha256=PAPER_MD_SHA256,
        method="MinerU OCR of the publisher PDF (torchcell-library mirror)",
        page="Online Methods, 'Data analysis and fitness calculation'; Supplementary "
        "Data 1-3 (Replicate 1 / Replicate 2 count sheets)",
    )
    note = (
        "the release gives the average of two replicates and the per-replicate READ "
        "COUNTS, and never a standard deviation, standard error or per-replicate log2 "
        "FC; computing one from the counts would store a number the paper does not "
        "state"
    )
    return [
        ProvenanceGap(
            field=field,
            reason=ProvenanceGapReason.not_reported_by_primary,
            looked_in=looked_in,
            note=note,
        )
        for field in (
            "environment_response_uncertainty",
            "environment_response_uncertainty_type",
            "environment_response_se",
        )
    ]


def phenotype_for(
    measurement: Measurement, alpha: float
) -> EnvironmentResponsePhenotype:
    """The released log2 FC and its two-tailed Z-test p-value for one cell."""
    return EnvironmentResponsePhenotype(
        measurement_type=MeasurementType.log2_ratio,
        assay_type=AssayType.pooled_competitive_growth_barcode,
        environment_response=measurement.log2_fold_change,
        environment_response_p_value=measurement.p_value,
        n_samples=N_REPLICATES.value,
        sample_unit=SampleUnit.biological_replicate,
        units=_units(measurement.library, measurement.screen, alpha),
        screen_id=measurement.screen,
        provenance_gaps=_dispersion_gaps(),
    )


def reference_phenotype(
    library: str, screen: str, alpha: float
) -> EnvironmentResponsePhenotype:
    """The control arm: log2 FC 0 by the definition of the released ratio."""
    return EnvironmentResponsePhenotype(
        measurement_type=MeasurementType.log2_ratio,
        assay_type=AssayType.pooled_competitive_growth_barcode,
        environment_response=0.0,
        n_samples=N_REPLICATES.value,
        sample_unit=SampleUnit.biological_replicate,
        units=_units(library, screen, alpha),
        screen_id=screen,
        provenance_gaps=_dispersion_gaps(),
    )


def reference_genome() -> ReferenceGenome:
    """The S288C assembly the paper names, on the BY4741 derivative the edits are made to.

    The strain is the PARENT ``YAC2370``, not the Cas9-expressing ``YAC2563``: the Cas9
    + NatMX cassette is a ``GeneAdditionPerturbation`` in every record's genotype, and
    a reference genome is what a record's background edits are written against, so
    naming YAC2563 here would state that cassette twice. It is also the arm the
    essentiality screen is scored against ("a yeast strain lacking Cas9").
    """
    return ReferenceGenome(
        species="Saccharomyces cerevisiae",
        strain=PARENT_STRAIN.value,
        assembly_set=SGD_S288C_R64,
        assembly_accession=SGD_S288C_R64_GENBANK_ACCESSION,
    )


def publication() -> Publication:
    """The source article."""
    return Publication(doi=DOI, doi_url=f"https://doi.org/{DOI}")


class DropLog(BaseModel):
    """The build's retention accounting: released cells, stored records, held out."""

    dataset: str
    source_records: int
    kept_records: int
    dropped_records: int
    rules: list[dict[str, Any]]


def _data_root() -> str:
    """``DATA_ROOT`` from the environment (the mirror + build tree live under it)."""
    return os.environ["DATA_ROOT"]


def raw_mirror_dir(data_root: str | None = None) -> Path:
    """``$DATA_ROOT/torchcell-raw/guoHighthroughputCreationFunctional2018``."""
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


class _Guo2018Dataset(ExperimentDataset):
    """Shared build for the three Guo 2018 guide+donor libraries."""

    organism = Organism.scerevisiae

    #: ``(mirror-relative path, raw file name, sha256)`` of this library's table.
    table: tuple[str, str, str]
    #: The library label and its table's Bonferroni-corrected alpha.
    library: str
    alpha: float

    def __init__(
        self,
        root: str,
        io_workers: int = 0,
        transform: Callable[..., Any] | None = None,
        pre_transform: Callable[..., Any] | None = None,
        **kwargs: Any,
    ) -> None:
        """Initialize; every member is stored under the name its table releases."""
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
        """The one supplementary table this library is built from."""
        return [self.table[1]]

    def download(self) -> None:
        """Link the mirror table into ``raw/`` after verifying it against its pin."""
        data_root = _data_root()
        manifest = load_manifest(data_root)
        relpath, filename, expected = self.table
        check_manifest_pin(relpath, manifest_sha256(manifest, relpath), expected)
        src = raw_mirror_dir(data_root) / relpath
        if not src.exists():
            raise RuntimeError(f"required raw artifact missing from mirror: {src}")
        os.makedirs(self.raw_dir, exist_ok=True)
        link_verified(src, osp.join(self.raw_dir, filename), expected)
        log.info("Guo 2018 %s linked into %s (sha256 verified)", filename, self.raw_dir)

    def read_measurements(self, path: str) -> list[Measurement]:
        """Every released (member, screen) cell of this library's table."""
        raise NotImplementedError

    def _records(
        self, measurements: Sequence[Measurement]
    ) -> Iterator[
        tuple[
            Measurement,
            EnvironmentResponseExperiment,
            EnvironmentResponseExperimentReference,
        ]
    ]:
        """One experiment + reference per targeting measurement."""
        genome = reference_genome()
        for measurement in measurements:
            if measurement.is_control:
                continue
            test_env, control_env = environments_for(measurement.screen)
            experiment = EnvironmentResponseExperiment(
                dataset_name=self.name,
                genotype=genotype_for(measurement),
                environment=test_env,
                phenotype=phenotype_for(measurement, self.alpha),
            )
            reference = EnvironmentResponseExperimentReference(
                dataset_name=self.name,
                genome_reference=genome,
                environment_reference=control_env,
                phenotype_reference=reference_phenotype(
                    measurement.library, measurement.screen, self.alpha
                ),
            )
            yield measurement, experiment, reference

    @post_process
    def process(self) -> None:
        """Build one record per targeting (member, screen) cell; write LMDB."""
        _relpath, filename, sha256 = self.table
        verify_raw_files(self.raw_dir, {filename: sha256})
        measurements = self.read_measurements(osp.join(self.raw_dir, filename))
        paper = publication()

        os.makedirs(self.preprocess_dir, exist_ok=True)
        os.makedirs(self.processed_dir, exist_ok=True)
        env, interned_env = self._open_write_lmdb(osp.join(self.processed_dir, "lmdb"))
        idx = 0
        with env.begin(write=True) as txn, interned_env.begin(write=True) as itxn:
            for _measurement, experiment, reference in tqdm(
                self._records(measurements), desc=self.name
            ):
                txn.put(
                    f"{idx}".encode(),
                    self._intern_record(experiment, reference, paper, itxn),
                )
                idx += 1
        env.close()
        interned_env.close()

        controls = [m for m in measurements if m.is_control]
        drop_log = DropLog(
            dataset=self.name,
            source_records=len(measurements),
            kept_records=idx,
            dropped_records=len(measurements) - idx,
            rules=[
                {
                    "rule": "non_targeting_control_held_out",
                    "scope": "released cell",
                    "description": (
                        "a non-targeting guide+donor edits no locus, so the record has "
                        "no identified perturbation to state (constitution principle "
                        "2): " + NON_TARGETING_CONTROLS.quote
                    ),
                    "n_records": len(controls),
                    "items": [
                        {
                            "member_name": m.member_name,
                            "screen": m.screen,
                            "log2_fold_change": m.log2_fold_change,
                            "p_value": m.p_value,
                        }
                        for m in controls
                    ],
                }
            ],
        )
        with open(osp.join(self.preprocess_dir, "dropped_records.json"), "w") as handle:
            handle.write(drop_log.model_dump_json(indent=2))

        spellings = released_call_spellings(measurements)
        with open(
            osp.join(self.preprocess_dir, "released_significance_calls.json"), "w"
        ) as handle:
            json.dump(
                {
                    "dataset": self.name,
                    "alpha": self.alpha,
                    "released_cells": len(measurements),
                    "spellings": spellings,
                    "note": (
                        "the verbatim Bonferroni cell of every released cell, including "
                        "the undefined 'TRUE**' spelling Supplementary Data 1 uses for "
                        "77 of its rows. Every spelling satisfies p < alpha exactly "
                        "(audit_significance_calls), and no field of the schema can "
                        "state an annotation the source never defines, so the call "
                        "itself is not on the record"
                    ),
                },
                handle,
                indent=2,
            )
        log.info(
            "Wrote %d %s records to LMDB; released Bonferroni call spellings %s",
            idx,
            self.name,
            spellings,
        )

    def preprocess_raw(self, df: Any, preprocess: dict[str, Any] | None = None) -> Any:
        """Preprocessing is handled inside process() for this dataset."""
        return df

    def create_experiment(self) -> None:
        """Experiment construction is handled inline in process() for this dataset."""
        raise NotImplementedError


@register_dataset
class CrisprSgs1TilingGuo2018Dataset(_Guo2018Dataset):
    """Guo 2018 Supplementary Data 1: SGS1 tiling deletions in 40 mM hydroxyurea."""

    organism = Organism.scerevisiae
    table = (TILING_REL, TILING_FILENAME, TILING_SHA256)
    library = LIBRARY_TILING
    alpha = TILING_ALPHA

    def __init__(
        self,
        root: str = "data/torchcell/crispr_sgs1_tiling_guo2018",
        io_workers: int = 0,
        transform: Callable[..., Any] | None = None,
        pre_transform: Callable[..., Any] | None = None,
        **kwargs: Any,
    ) -> None:
        """Initialize the SGS1 tiling-deletion build."""
        super().__init__(root, io_workers, transform, pre_transform, **kwargs)

    def read_measurements(self, path: str) -> list[Measurement]:
        """The 381 released rows of Supplementary Data 1."""
        return read_tiling(path)


@register_dataset
class CrisprSgs1SubstitutionGuo2018Dataset(_Guo2018Dataset):
    """Guo 2018 Supplementary Data 2: Sgs1 residue substitutions at four HU doses."""

    organism = Organism.scerevisiae
    table = (SUBSTITUTION_REL, SUBSTITUTION_FILENAME, SUBSTITUTION_SHA256)
    library = LIBRARY_SUBSTITUTION
    alpha = SUBSTITUTION_ALPHA

    def __init__(
        self,
        root: str = "data/torchcell/crispr_sgs1_substitution_guo2018",
        io_workers: int = 0,
        transform: Callable[..., Any] | None = None,
        pre_transform: Callable[..., Any] | None = None,
        **kwargs: Any,
    ) -> None:
        """Initialize the Sgs1 amino-acid-substitution build."""
        super().__init__(root, io_workers, transform, pre_transform, **kwargs)

    def read_measurements(self, path: str) -> list[Measurement]:
        """The 132 released rows x four HU doses of Supplementary Data 2."""
        return read_substitutions(path)


@register_dataset
class CrisprOrfSmorfDeletionGuo2018Dataset(_Guo2018Dataset):
    """Guo 2018 Supplementary Data 3: ORF/smORF 5' deletions in four screens."""

    organism = Organism.scerevisiae
    table = (ORF_REL, ORF_FILENAME, ORF_SHA256)
    library = LIBRARY_ORF_SMORF
    alpha = ORF_ALPHA

    def __init__(
        self,
        root: str = "data/torchcell/crispr_orf_smorf_guo2018",
        io_workers: int = 0,
        transform: Callable[..., Any] | None = None,
        pre_transform: Callable[..., Any] | None = None,
        **kwargs: Any,
    ) -> None:
        """Initialize the ORF/smORF deletion build."""
        super().__init__(root, io_workers, transform, pre_transform, **kwargs)

    def read_measurements(self, path: str) -> list[Measurement]:
        """The 660 released rows x four screens of Supplementary Data 3."""
        return read_orf_smorf(path)


def main() -> None:
    """Build/load the three datasets for interactive debugging."""
    from dotenv import load_dotenv

    load_dotenv()
    data_root = os.environ["DATA_ROOT"]
    for cls, rel in (
        (CrisprSgs1TilingGuo2018Dataset, "data/torchcell/crispr_sgs1_tiling_guo2018"),
        (
            CrisprSgs1SubstitutionGuo2018Dataset,
            "data/torchcell/crispr_sgs1_substitution_guo2018",
        ),
        (
            CrisprOrfSmorfDeletionGuo2018Dataset,
            "data/torchcell/crispr_orf_smorf_guo2018",
        ),
    ):
        dataset = cls(root=osp.join(data_root, rel))
        print(f"{cls.__name__}: len = {len(dataset)}")
        print(json.dumps(dataset[0]["experiment"], indent=2, default=str)[:1500])


if __name__ == "__main__":
    main()
