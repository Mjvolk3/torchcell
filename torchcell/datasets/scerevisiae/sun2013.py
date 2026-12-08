# torchcell/datasets/scerevisiae/sun2013.py
# [[torchcell.datasets.scerevisiae.sun2013]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/datasets/scerevisiae/sun2013.py
"""Sun 2013 (Mol Cell 52:52): cDTA mRNA turnover across mRNA-degradation mutants.

Comparative dynamic transcriptome analysis (cDTA) pulses a culture with 4-thiouracil,
purifies the labeled RNA and hybridizes total and labeled RNA to arrays, with labeled
S. pombe cells spiked in as an internal standard. The release is four supplementary
files:

* Table S2 (``si/si2.xlsx``): one row per condition, the global folds of total level,
  labeled level, their ratio, degradation rate, half-life and synthesis rate against
  the reference, each with a standard deviation. 53 rows.
* Tables S3, S4, S5 (``si/si3.txt``, ``si/si4.txt``, ``si/si5.txt``): 4,305 ORF rows
  each, and for each of the same 53 sample-versus-reference comparisons twelve columns:
  reference median and interval, sample median and interval, ``fold (real)``,
  ``fold (normalized)``, ``logFC``, ``t``, ``P.Value``, ``adj.P.Val``, ``B`` and a
  ``significance (normalized)`` call.

WHICH TABLE IS WHICH QUANTITY IS NOT STATED IN THE MIRROR. The legends of Tables S3
to S5 live on the publisher's article page, which answers 403 to a script, and neither
``paper.md`` nor ``si/si1.md`` describes them. The assignment used here (S3 total
level, S4 labeled level, S5 degradation rate) is measured from the pinned bytes, in
two independent ways, by ``experiments/database/scripts/sun2013_table_identity.py``:

1. Table S2 defines its columns in its own notes ("TE.folds is the measured total
   expression level", "LE.folds is the measured labeld expression level", "dr.folds is
   the calculated degradation rate"), and the per-comparison median of ``fold (real)``
   over the ORFs reproduces ``TE.folds`` from S3, ``LE.folds`` from S4 and
   ``dr.folds`` from S5 for the deletion strains.
2. Per ORF, S5 equals ``-ln(1 - S4/S3) / 6 - a`` with one constant ``a`` per sample
   column (6 is the labeling time in minutes), the cDTA decay-rate estimator.

The release therefore holds NO per-gene synthesis rate; only Table S2's global
synthesis-rate fold. The time unit of the degradation rate, the level of the printed
intervals and how they were made are typed gaps for the same reason.

TWO STORES, because a released comparison holds two kinds of statement (owner ruling
of 2026-12-07: a contrast statistic does not live on the per-culture leaf, the rule
``FitnessContrastPhenotype`` set):

* ``MrnaTurnoverSun2013Dataset`` (``MRNATurnoverExperiment``): what was measured on
  each arm. One record per comparison, the sample's three per-ORF vectors with their
  intervals, and the reference's on the record's reference.
* ``MrnaTurnoverContrastSun2013Dataset`` (``MRNATurnoverContrastExperiment``): what the
  release states about the difference between the two arms. One record per comparison,
  the eight contrast columns of each of the three tables and the comparison's Table S2
  row. Its reference tests nothing and carries typed gaps.

53 comparisons are released; each store holds 50 (46 kanMX deletions against wild
type, and wild type under 1,10-phenanthroline for 18 and 60 min and cycloheximide for
10 and 60 min against untreated wild type). Every released cell of a stored
comparison is in exactly one of the two stores.

HELD OUT of both stores, pending an owner decision, written to each store's
``preprocess/held_out.json``: three comparisons that pass the host-and-perturbation criterion only in part, or whose
typing needs a choice no served leaf makes. Each sample and reference column is
checked against the release: all three are counted in the 53 released comparisons.

* ``xrn1pm`` against ``Isogenic WT`` (release row 45). Both strains are BY4741 with
  the XRN1 locus replaced by a pFA6a construct, ``YGL173C:: pFA6a-YGL173C-3HA-His3MX``
  in the reference and ``ygl173c:: pFA6a-ygl173c-D206A,D208A-3HA-His3MX`` in the
  sample (Table S1 rows 51 and 52). A ``StrainReferenceGenome`` background can carry
  the reference's construct, but ``BackgroundAllele.edit`` has no tag-insertion kind,
  and no served gene-perturbation leaf states an engineered amino-acid substitution
  with its residues (``AllelePerturbation`` has no substitution field,
  ``NamedAllelePerturbation`` asserts that no sequence change is stated, and
  ``SequenceVariantPerturbation`` is natural variation by pointer).
* ``XRN1-AA`` against ``XRN1-AA w/o Treatment`` (row 47): the anchor-away strain is
  built in the W303 derivative Y40343 (``tor1-1 fpr1::NAT RPL13A-2xFKBP12::TRP1``),
  and W303 is not a ``ReferenceStrain`` with a deposited assembly set in the genomes
  tier. Table S2's reference label also disagrees with the column header, which names
  the parental strain with rapamycin.
* ``xrn1`` against ``xrn1pm`` (row 48): the sample is the BY4741 ``xrn1::kanMX4``
  deletion and the reference is the xrn1pm strain, which the Experimental Procedures
  say was made from the xrn1 deletion strain, so the reference derives from the
  sample and not the reverse. ``genome_reference`` is the background the sample's genotype is written
  against, so a reference strain that is not the sample's background has no field.
  Both sides repeat released columns: the sample median and interval columns are
  byte-identical to the stored ``xrn1`` record's sample (row 46) in all three tables,
  and the reference columns to the ``xrn1pm`` sample (row 45). What only this
  comparison carries is its eight contrast columns per table and its Table S2 row.

NOT STORED AS A VALUE: a released ``NA`` or ``NaN`` is the absence of a number, so the
ORF is not a key of that map; 253 interval cells that the release carries as
spreadsheet date serials (for example ``41598,000``) cannot be read as an interval and
are not keys of the bound maps either. ``preprocess/cell_census.json`` counts each
kind per table for the stored and the held-out comparisons.

DATA SOURCE: the four files in the raw mirror
``$DATA_ROOT/torchcell-raw/sunGlobalAnalysisEukaryotic2013/`` (Elsevier ``mmc2`` to
``mmc5``, deposited by ``experiments/database/scripts/sun2013_deposit_raw.py``). The
loader verifies every sha256; the URLs are retrieval metadata.
"""

from __future__ import annotations

import json
import logging
import os
import os.path as osp
import re
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from statistics import median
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
from torchcell.datamodels.media import YPD_LIQUID
from torchcell.datamodels.schema import (
    Concentration,
    ConcentrationUnit,
    Environment,
    Experiment,
    ExperimentReference,
    Genotype,
    KanMxDeletionPerturbation,
    MRNAContrastCall,
    MRNAContrastStatistics,
    MRNAGlobalFoldSummary,
    MRNATurnoverContrastExperiment,
    MRNATurnoverContrastExperimentReference,
    MRNATurnoverContrastPhenotype,
    MRNATurnoverExperiment,
    MRNATurnoverExperimentReference,
    MRNATurnoverPhenotype,
    Publication,
    ReferenceGenome,
    SmallMoleculePerturbation,
    Temperature,
)
from torchcell.datasets.dataset_registry import register_dataset
from torchcell.literature.manifest import Manifest
from torchcell.sequence.genome.registry import (
    SGD_S288C_R64,
    SGD_S288C_R64_GENBANK_ACCESSION,
)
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
    audit_sourced_value,
    library_available,
)

logging.basicConfig(level=logging.INFO)
log = logging.getLogger(__name__)

CITATION_KEY = "sunGlobalAnalysisEukaryotic2013"
DOI = "10.1016/j.molcel.2013.09.010"
PMID = "24119399"
RAW_DIR_REL = f"torchcell-raw/{CITATION_KEY}"
DATASET_ROOT = "data/torchcell/mrna_turnover_sun2013"
CONTRAST_DATASET_ROOT = "data/torchcell/mrna_turnover_contrast_sun2013"

PAPER_MD = "paper.md"
PAPER_MD_SHA256 = "f9be7b00aa2786b596acc709acfd871c70eabab68b4821991f7fdfd1e9843db7"
#: A second MinerU OCR of the paper (``ocr`` method at 300 dpi, slurm job 8735), read
#: for the sentences whose unit ``paper.md`` garbles ("0.1 μg/ml", "25 μg/ml",
#: "50 ml"); the page images print the same values.
PAPER_OCR300_MD = "ocr/mineru-4.2.3-standard-ocr-dpi300/paper.md"
PAPER_OCR300_MD_SHA256 = (
    "abfe6a6a0014d72d7db8261285ad32afe7c4d8ee2ca85ab91afc2d9e29014357"
)
SI_MD = "si/si1.md"
SI_MD_SHA256 = "e2f281938738966c2f7bb3d30883d74df8f5d7750d76e67b4050b22b6f521cba"

S2_RELPATH = "si/si2.xlsx"
S2_SHA256 = "b93c9b145e1635d34b77e80fd5505a65c55a9c101047946746b3ee269e1df812"
S3_RELPATH = "si/si3.txt"
S3_SHA256 = "70698857551ad3ef6a5d99c92f6612220714bcdc5604643f15ff09d1a281e2bd"
S4_RELPATH = "si/si4.txt"
S4_SHA256 = "ce0fd5e300da853b1a2bed6443837d2d051fca09e3f6b870a04f052946c9dd62"
S5_RELPATH = "si/si5.txt"
S5_SHA256 = "e748ef78e406e4b8d49cf1a522eb3c210204c8920f3485415291b11fc8bf6289"
#: ``{mirror relpath: sha256}`` of every file the loader consumes.
RAW_PINS: dict[str, str] = {
    S2_RELPATH: S2_SHA256,
    S3_RELPATH: S3_SHA256,
    S4_RELPATH: S4_SHA256,
    S5_RELPATH: S5_SHA256,
}
#: The quantity each per-ORF table holds (see the module docstring for the evidence).
TABLE_QUANTITY: dict[str, str] = {
    S3_RELPATH: "total_level",
    S4_RELPATH: "labeled_level",
    S5_RELPATH: "mrna_degradation_rate",
}

#: ORF rows in each of Tables S3 to S5.
N_ORFS = 4305
#: Comparisons the release carries (Table S2 rows; column blocks of Tables S3 to S5).
N_COMPARISONS = 53
EXPECTED_RECORDS = 50
COLUMNS_PER_COMPARISON = 12

S2_HEADER: tuple[str, ...] = (
    "Condition",
    "Reference",
    "theoretical.TE.folds",
    "TE.folds",
    "TE.folds.sd",
    "LE.folds",
    "LE.folds.sd",
    "LT.folds",
    "LT.folds.sd",
    "dr.folds",
    "dr.folds.sd",
    "hl.folds",
    "hl.folds.sd",
    "sr.folds",
    "sr.folds.sd",
)
#: ``MRNAGlobalFoldSummary`` field for each Table S2 column, in column order.
S2_FIELDS: tuple[str, ...] = (
    "condition",
    "reference",
    "theoretical_total_level_fold",
    "total_level_fold",
    "total_level_fold_sd",
    "labeled_level_fold",
    "labeled_level_fold_sd",
    "labeled_to_total_ratio_fold",
    "labeled_to_total_ratio_fold_sd",
    "degradation_rate_fold",
    "degradation_rate_fold_sd",
    "half_life_fold",
    "half_life_fold_sd",
    "synthesis_rate_fold",
    "synthesis_rate_fold_sd",
)


# --------------------------------------------------------------------------- #
# Verbatim quotes
# --------------------------------------------------------------------------- #
def _sourced(
    value: Any,
    quote: str,
    *,
    page: str,
    note: str | None = None,
    uri: str = PAPER_MD,
    sha: str = PAPER_MD_SHA256,
) -> SourcedValue:
    """Bind a value to a verbatim quote in the sha256-pinned library mirror."""
    return SourcedValue(
        value=value,
        quote=quote,
        note=note,
        provenance=Provenance(
            source_uri=uri,
            citation_key=CITATION_KEY,
            sha256=sha,
            method="MinerU OCR of the publisher PDF (torchcell-library mirror)",
            page=page,
        ),
    )


_Q_STRAINS = (
    "We gathered cDTA data from Saccharomyces cerevisiae BY4741 strains during "
    "logarithmic growth in YPD media (Table S1)."
)
_Q_LABELING = "Briefly, RNA was metabolically labeled with 4sU for 6 min,"
_Q_REPLICATES = "From each strain, at least two biological replicates were measured."
_Q_GROWTH = "S. cerevisiae cultures were grown at 30°C in 50 ml aliquots of YPD medium."
_Q_KANMX = (
    "Yeast knockout strains were purchased from the YKO library (Thermo Scientific) or "
    "generated by substituting the target gene for a KanMX cassette using homologous "
    "recombination in the same genetic background (Longtine et al."
)
_Q_CYCLOHEXIMIDE_DOSE = (
    "We added cycloheximide to cells during the mid-log growth phase at a low "
    "concentration of 0.1  $\\mu$ g/ml,"
)
_Q_CYCLOHEXIMIDE_LABELING = (
    "Then cycloheximide was added and cells were labeled for $1 0 ~ \\mathsf { m i n }$ "
    "and $6 0 ~ \\mathsf { m i n }$ ."
)
_Q_PHENANTHROLINE = (
    "1,10-Phenanthroline was added to the culture to a final concentration of "
    "25 μg/ml as described (Dori-Bachash et al."
)
_Q_RATES = (
    "DRs and SRs were obtained as described in the Supplemental Experimental "
    "Procedures of Miller et al. (2011)."
)

PARENT_STRAIN = _sourced("BY4741", _Q_STRAINS, page="Results")
MEDIUM = _sourced(
    "YPD_LIQUID",
    _Q_GROWTH,
    page="Experimental Procedures, 'cDTA and Perturbation Assays'",
    note="50 ml liquid cultures, so the shared liquid YPD",
    uri=PAPER_OCR300_MD,
    sha=PAPER_OCR300_MD_SHA256,
)
TEMPERATURE_C = _sourced(
    30.0,
    _Q_GROWTH,
    page="Experimental Procedures, 'cDTA and Perturbation Assays'",
    uri=PAPER_OCR300_MD,
    sha=PAPER_OCR300_MD_SHA256,
)
LABELING_MINUTES = _sourced(6.0, _Q_LABELING, page="Results")
N_REPLICATES = _sourced(
    2,
    _Q_REPLICATES,
    page="Results",
    note="the source gives a lower bound and no per-strain count, so the "
    "conservative lower end, 2, is stored on every record and reference",
)
KANMX = _sourced("KanMX", _Q_KANMX, page="Experimental Procedures, 'Yeast Strains'")
CYCLOHEXIMIDE_UG_PER_ML = _sourced(
    0.1,
    _Q_CYCLOHEXIMIDE_DOSE,
    page="Results",
    uri=PAPER_OCR300_MD,
    sha=PAPER_OCR300_MD_SHA256,
)
CYCLOHEXIMIDE_LABELING = _sourced(
    {"cycloheximide 10 min": 10.0, "cycloheximide 60 min": 60.0},
    _Q_CYCLOHEXIMIDE_LABELING,
    page="Experimental Procedures, 'cDTA and Perturbation Assays'",
    note="label and drug were present together, so the labeling time is the "
    "treatment time of each sample",
)
PHENANTHROLINE_UG_PER_ML = _sourced(
    25.0,
    _Q_PHENANTHROLINE,
    page="Experimental Procedures, 'cDTA and Perturbation Assays'",
    note="the sentence goes on 'and labeled for 6 min after 18 min treatment', which "
    "states the labeling time of the 18 min sample only",
    uri=PAPER_OCR300_MD,
    sha=PAPER_OCR300_MD_SHA256,
)
RATE_METHOD = _sourced(
    "Miller et al. (2011), Supplemental Experimental Procedures",
    _Q_RATES,
    page="Experimental Procedures, 'cDTA Data Analysis'",
)

#: Table S2 condition label -> the ORF Table S1 gives for that strain's kanMX4
#: deletion. Each is bound to its Table S1 row by ``STRAIN_ORFS`` below.
_ORF_BY_STRAIN: dict[str, str] = {
    "air1": "YIL079C",
    "air2": "YDL175C",
    "bud13": "YGL174W",
    "ccr4": "YAL021C",
    "caf40": "YNL288W",
    "cth1": "YDR151C",
    "dcs1": "YLR270W",
    "dcs2": "YOR173W",
    "dhh1": "YDL160C",
    "dom34": "YNL001W",
    "edc2": "YER035W",
    "edc1": "YGL222C",
    "edc3": "YEL015W",
    "esc1": "YMR219W",
    "hbs1": "YKR084C",
    "lsm1": "YJL124C",
    "lsm6": "YDR378C",
    "lsm7": "YNL147W",
    "not3": "YIL038C",
    "pan2": "YGL094C",
    "pan3": "YKL025C",
    "pop2": "YNR052C",
    "pat1": "YCR077C",
    "pub1": "YNL016W",
    "puf1": "YJR091C",
    "puf2": "YPR042C",
    "puf3": "YLL013C",
    "puf4": "YGL014W",
    "puf5": "YGL178W",
    "puf6": "YDR496C",
    "rrp47": "YHR081W",
    "rai1": "YGL246C",
    "rrp6": "YOR001W",
    "rtt103": "YDR289C",
    "scd6": "YPR129W",
    "ski2": "YLR398C",
    "ski3": "YPR189W",
    "ski7": "YOR076C",
    "ski8": "YGL213C",
    "swt1": "YOR166C",
    "tex1": "YNL253W",
    "thp2": "YHR167W",
    "tpa1": "YER049W",
    "upf2": "YHR077C",
    "upf3": "YGR072W",
    "xrn1": "YGL173C",
}


def _table_s1_quote(strain: str, orf: str) -> str:
    """The Table S1 text that names ``strain``'s deletion, verbatim from the OCR."""
    allele = f"{orf.lower()}::kanMX4"
    if strain == "xrn1":
        # the OCR splits this row; the genotype continues on a row with no name
        return f"|  |  | met15Δ0; ura3Δ0; {allele} |  |"
    spacer = "" if strain == "caf40" else " "
    return f"| {strain} | BY4741 MATa his3Δ1; leu2Δ0;met15Δ0; ura3Δ0;{spacer}{allele} |"


STRAIN_ORFS: dict[str, SourcedValue] = {
    strain: _sourced(
        orf,
        _table_s1_quote(strain, orf),
        page="Table S1, 'Strains used in this study'",
        uri=SI_MD,
        sha=SI_MD_SHA256,
    )
    for strain, orf in _ORF_BY_STRAIN.items()
}

#: The strains of the three held-out comparisons, verbatim from Table S1 and the
#: Experimental Procedures: the evidence each held-out reason rests on.
_S1_PAGE = "Table S1, 'Strains used in this study'"
XRN1PM_STRAIN = _sourced(
    "xrn1pm",
    "| 51 | xrn1pm | BY4741 MATa his3Δ1; leu2Δ0;met15Δ0; ura3Δ0; ygl173c:: "
    "pFA6a-ygl173c-D206A,D208A-3HA-His3MX |",
    page=_S1_PAGE,
    uri=SI_MD,
    sha=SI_MD_SHA256,
)
XRN1_WT_STRAIN = _sourced(
    "XRN1-WT",
    "| 52 | XRN1-WT | BY4741 MATa his3Δ1; leu2Δ0;met15Δ0; ura3Δ0; YGL173C:: "
    "pFA6a-YGL173C-3HA-His3MX |",
    page=_S1_PAGE,
    uri=SI_MD,
    sha=SI_MD_SHA256,
    note="the 'Isogenic WT' reference of the xrn1pm comparison",
)
Y40343_STRAIN = _sourced(
    "Y40343",
    "| 49 | Y40343 | W303 MATalpha tor1-1fpr1::NAT RPL13A-2×FKBP12::TRP1 |",
    page=_S1_PAGE,
    uri=SI_MD,
    sha=SI_MD_SHA256,
)
XRN1_AA_STRAIN = _sourced(
    "XRN1AA",
    "| 50 | XRN1AA | W303 MATalpha tor1-1fpr1::NAT RPL13A-2×FKBP12::TRP1YGL173C::"
    "YGL173C-FRB-GFP-KanMX4 |",
    page=_S1_PAGE,
    uri=SI_MD,
    sha=SI_MD_SHA256,
)
XRN1PM_ORIGIN = _sourced(
    "xrn1pm is made from the xrn1 deletion strain",
    "The xrn1pm strain is generated by transforming the construct containing point "
    "mutation into the xrn1D strain",
    page="Experimental Procedures, 'Yeast Strains'",
    note="the OCR renders the PDF's 'xrn1Δ' as 'xrn1D'",
)
#: Release row of each held-out comparison -> the sourced strains its reason cites.
HELD_OUT_SOURCES: dict[int, tuple[SourcedValue, ...]] = {
    45: (XRN1PM_STRAIN, XRN1_WT_STRAIN),
    47: (Y40343_STRAIN, XRN1_AA_STRAIN),
    48: (XRN1PM_ORIGIN, XRN1PM_STRAIN),
}

SOURCED_VALUES: tuple[SourcedValue, ...] = (
    PARENT_STRAIN,
    MEDIUM,
    TEMPERATURE_C,
    LABELING_MINUTES,
    N_REPLICATES,
    KANMX,
    CYCLOHEXIMIDE_UG_PER_ML,
    CYCLOHEXIMIDE_LABELING,
    PHENANTHROLINE_UG_PER_ML,
    RATE_METHOD,
    *STRAIN_ORFS.values(),
    XRN1PM_STRAIN,
    XRN1_WT_STRAIN,
    Y40343_STRAIN,
    XRN1_AA_STRAIN,
    XRN1PM_ORIGIN,
)

_LOOKED_IN = Provenance(
    source_uri=PAPER_MD,
    citation_key=CITATION_KEY,
    sha256=PAPER_MD_SHA256,
    page="Experimental Procedures, 'cDTA Data Analysis'; si/si1.md; the notes column "
    "of si/si2.xlsx",
)
_LEGEND_NOTE = (
    "the legends of Tables S3 to S5 are on the publisher's article page, which a "
    "script cannot fetch (HTTP 403), and are not in the mirror"
)
RATE_UNIT_GAP = ProvenanceGap(
    field="rate_time_unit",
    reason=ProvenanceGapReason.not_reported_by_primary,
    looked_in=_LOOKED_IN,
    note="the paper defers the rate estimator to Miller et al. (2011), which is not "
    f"mirrored, and {_LEGEND_NOTE}. Measured, not stated: the released rates satisfy "
    "rate = -ln(1 - labeled/total) / 6 - a per sample column with the 6 min labeling "
    "time (experiments/database/scripts/sun2013_table_identity.py), which is what a "
    "rate per minute would give",
)
CONFIDENCE_LEVEL_GAP = ProvenanceGap(
    field="confidence_level",
    reason=ProvenanceGapReason.not_reported_by_primary,
    looked_in=_LOOKED_IN,
    note=f"the columns are headed '(confidence)' and print 'low - high'; {_LEGEND_NOTE}",
)
INTERVAL_METHOD_GAP = ProvenanceGap(
    field="interval_method",
    reason=ProvenanceGapReason.not_reported_by_primary,
    looked_in=_LOOKED_IN,
    note=f"no source in the mirror says how the interval was made; {_LEGEND_NOTE}",
)
LABELING_GAP = ProvenanceGap(
    field="labeling_time_minutes",
    reason=ProvenanceGapReason.not_reported_by_primary,
    looked_in=_LOOKED_IN,
    note="the Experimental Procedures give the labeling time of the 18 min "
    "1,10-phenanthroline sample ('labeled for 6 min after 18 min treatment') and say "
    "nothing of the 60 min sample Table S2 lists",
)

TEST_NAME_GAP = ProvenanceGap(
    field="test_name",
    reason=ProvenanceGapReason.not_reported_by_primary,
    looked_in=_LOOKED_IN,
    note="Tables S3 to S5 print 't', 'P.Value', 'adj.P.Val' and 'B' columns and no "
    f"source in the mirror names the test that produced them; {_LEGEND_NOTE}",
)
P_VALUE_ADJUSTMENT_GAP = ProvenanceGap(
    field="p_value_adjustment_method",
    reason=ProvenanceGapReason.not_reported_by_primary,
    looked_in=_LOOKED_IN,
    note="the column is headed 'adj.P.Val' and no source in the mirror names the "
    f"multiple-testing correction; {_LEGEND_NOTE}",
)
#: The reference arm of a contrast is one of its two sides and tests nothing.
REFERENCE_CONTRAST_GAPS: tuple[ProvenanceGap, ...] = tuple(
    ProvenanceGap(
        field=f"{quantity}_contrast",
        reason=ProvenanceGapReason.not_reported_by_primary,
        looked_in=_LOOKED_IN,
        note="the reference arm of a comparison is one of its two sides: the release "
        "states its contrast columns for the sample against this reference only",
    )
    for quantity in TABLE_QUANTITY.values()
)

MEASUREMENT_TYPE = "cdta_4su_labeling_microarray_median_over_replicates"
CONTRAST_MEASUREMENT_TYPE = (
    "cdta_4su_labeling_microarray_sample_vs_reference_contrast; log_fold_change is "
    "the released logFC, whose base no mirrored source states"
)


# --------------------------------------------------------------------------- #
# The released design
# --------------------------------------------------------------------------- #
class Comparison(BaseModel):
    """One of the 53 released comparisons, in release order."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    index: int
    condition: str
    reference: str
    sample_code: str
    reference_code: str
    kind: str
    held_out: str | None = None
    #: the verbatim quotes the held-out reason rests on; empty for a stored comparison
    held_out_source: tuple[SourcedValue, ...] = ()


_CODE_EXCEPTIONS: dict[str, str] = {
    "bud13": "BU13BU13",
    "caf40": "CF40CF40",
    "dom34": "DO34DO34",
    "edc2": "EC2SEDC2",
    "pop2": "PP2SPOP2",
    "pat1": "PT1SPAT1",
    "rrp47": "R47SR47S",
    "rrp6": "RP6SRRP6",
    "rtt103": "RT13RT13",
    "xrn1": "XN2SXRN1",
}
_SPECIAL: dict[int, Comparison] = {
    45: Comparison(
        index=45,
        condition="xrn1pm",
        reference="Isogenic WT",
        sample_code="X1PMxxxxxxxxXRN1",
        reference_code="WTXR",
        kind="point_mutant",
        held_out="both strains carry a pFA6a XRN1-3HA-His3MX construct at the XRN1 "
        "locus (Table S1 rows 51 and 52); BackgroundAllele.edit has no tag-insertion "
        "kind for the reference's construct and no served leaf states the sample's "
        "engineered D206A,D208A substitution with its residues",
        held_out_source=HELD_OUT_SOURCES[45],
    ),
    47: Comparison(
        index=47,
        condition="XRN1-AA",
        reference="XRN1-AA w/o Treatment",
        sample_code="XRA2xxxxxxxxmmmmppppXRN1aaaaaaaaaaaaaaaaRAPA",
        reference_code="WTA2",
        kind="anchor_away",
        held_out="the anchor-away strain is built in the W303 derivative Y40343 "
        "(Table S1 rows 49 and 50), and W303 is not a ReferenceStrain with a "
        "deposited assembly set; Table S2 names the reference 'XRN1-AA w/o Treatment' "
        "while the column header names the parental strain with rapamycin",
        held_out_source=HELD_OUT_SOURCES[47],
    ),
    48: Comparison(
        index=48,
        condition="xrn1",
        reference="xrn1pm",
        sample_code="XN2SXRN1",
        reference_code="X1PM",
        kind="deletion_vs_point_mutant",
        held_out="the BY4741 xrn1 deletion against the xrn1pm strain, which the "
        "Experimental Procedures say was made from the xrn1 deletion strain: the "
        "reference is derived from the sample, not the sample from the reference. "
        "genome_reference is the background the sample genotype is written against, "
        "so this reference has no field. The sample columns repeat the stored xrn1 "
        "sample (row 46) and the reference columns the xrn1pm sample (row 45); only "
        "the contrast columns and the Table S2 row are its own",
        held_out_source=HELD_OUT_SOURCES[48],
    ),
    49: Comparison(
        index=49,
        condition="phenanthrolin 18 min",
        reference="WT w/o treatment",
        sample_code="WTPHxxxxxxxxmmmmppppeeeeaaaaaaaaaaaaaaaaPHEN18",
        reference_code="WTPH",
        kind="phenanthroline",
    ),
    50: Comparison(
        index=50,
        condition="phenanthrolin 60 min",
        reference="WT w/o treatment",
        sample_code="WTPHxxxxxxxxmmmmppppeeeeaaaaaaaaaaaaaaaaPHEN60",
        reference_code="WTPH",
        kind="phenanthroline",
    ),
    51: Comparison(
        index=51,
        condition="cycloheximide 10 min",
        reference="WT w/o treatment",
        sample_code="WTCCxxxxxxxxmmmmppppeeeeaaaaaaaaaaaaaaaaCYCL10",
        reference_code="WTCC",
        kind="cycloheximide",
    ),
    52: Comparison(
        index=52,
        condition="cycloheximide 60 min",
        reference="WT w/o treatment",
        sample_code="WTCCxxxxxxxxmmmmppppeeeeaaaaaaaaaaaaaaaaCYCL60",
        reference_code="WTCC",
        kind="cycloheximide",
    ),
}


def _design() -> tuple[Comparison, ...]:
    """The 53 comparisons: 46 deletions in Table S2 order, and the seven others."""
    deletions = iter(_ORF_BY_STRAIN)
    out: list[Comparison] = []
    for index in range(N_COMPARISONS):
        if index in _SPECIAL:
            out.append(_SPECIAL[index])
            continue
        strain = next(deletions)
        out.append(
            Comparison(
                index=index,
                condition=strain,
                reference="WT",
                sample_code=_CODE_EXCEPTIONS.get(strain, strain.upper() * 2),
                reference_code="WILD",
                kind="deletion",
            )
        )
    return tuple(out)


#: The released design, in release order. Tables S3 to S5 and Table S2 are joined by
#: position, and every position is checked against this table before anything is read.
DESIGN: tuple[Comparison, ...] = _design()


# --------------------------------------------------------------------------- #
# Readers
# --------------------------------------------------------------------------- #
def raw_mirror_dir(data_root: str | None = None) -> Path:
    """``$DATA_ROOT/torchcell-raw/sunGlobalAnalysisEukaryotic2013``."""
    return Path(data_root or os.environ["DATA_ROOT"]) / RAW_DIR_REL


def manifest_sha256(manifest: Manifest, relpath: str) -> str:
    """The recorded sha256 of one mirror file."""
    for record in manifest.files:
        if record.path == relpath:
            return record.sha256
    raise KeyError(f"{relpath} is not in the raw-mirror manifest")


def read_table_s2(path: str | Path) -> list[MRNAGlobalFoldSummary]:
    """Table S2: one global-fold summary per released comparison, in release order."""
    workbook = openpyxl.load_workbook(path, read_only=True)
    rows = list(workbook.active.iter_rows(values_only=True))
    workbook.close()
    header = tuple(rows[0][: len(S2_HEADER)])
    if header != S2_HEADER:
        raise RuntimeError(f"Table S2 header is {header}, expected {S2_HEADER}")
    body = [row[: len(S2_HEADER)] for row in rows[1:] if row[0] is not None]
    if len(body) != N_COMPARISONS:
        raise RuntimeError(f"Table S2 has {len(body)} rows, expected {N_COMPARISONS}")
    out: list[MRNAGlobalFoldSummary] = []
    for row, comparison in zip(body, DESIGN, strict=True):
        if (row[0], row[1]) != (comparison.condition, comparison.reference):
            raise RuntimeError(
                f"Table S2 row {comparison.index} is {row[:2]}, expected "
                f"({comparison.condition!r}, {comparison.reference!r})"
            )
        fields: dict[str, Any] = dict(zip(S2_FIELDS, row, strict=True))
        for name in S2_FIELDS[2:]:
            fields[name] = float(fields[name])
        out.append(MRNAGlobalFoldSummary(**fields))
    return out


class Side(BaseModel):
    """One sample column of one table: the released median and interval per ORF."""

    center: dict[str, float] = {}
    lower: dict[str, float] = {}
    upper: dict[str, float] = {}
    n_na: int = 0
    n_nan: int = 0
    n_interval_na: int = 0
    unreadable_intervals: dict[str, str] = {}


class Block(BaseModel):
    """One comparison of one table: both sides and the released contrast columns."""

    label: str
    reference: Side
    sample: Side
    contrast: dict[str, dict[str, float]]
    call: dict[str, str]
    n_contrast_na: int = 0


_CONTRAST_COLUMNS: tuple[tuple[str, str], ...] = (
    ("fold (real)", "fold_change"),
    ("fold (normalized)", "fold_change_normalized"),
    ("logFC", "log_fold_change"),
    ("t", "t_statistic"),
    ("P.Value", "p_value"),
    ("adj.P.Val", "p_value_adjusted"),
    ("B", "log_odds"),
)
_INTERVAL_RE = re.compile(r"^(\S+) - (\S+)$")


def _number(cell: str) -> float | None:
    """A released number (decimal comma, trailing blank); None for ``NA`` / ``NaN``."""
    text = cell.strip()
    if text in ("NA", "NaN"):
        return None
    return float(text.replace(",", "."))


def _read_side(side: Side, orf: str, median: str, interval: str) -> None:
    """Store one ORF's median and interval; count what the release leaves empty."""
    value = _number(median)
    if value is None:
        if median.strip() == "NaN":
            side.n_nan += 1
        else:
            side.n_na += 1
    else:
        side.center[orf] = value
    text = interval.strip()
    if text == "NA":
        side.n_interval_na += 1
        return
    match = _INTERVAL_RE.match(text)
    if match is None:
        side.unreadable_intervals[orf] = interval
        return
    side.lower[orf] = float(match.group(1))
    side.upper[orf] = float(match.group(2))


def _check_header(header: list[str], relpath: str) -> None:
    """Every column block is the comparison ``DESIGN`` puts at that position."""
    width = 2 + COLUMNS_PER_COMPARISON * N_COMPARISONS
    if header[:2] != ["orf", "gene"] or len(header) != width:
        raise RuntimeError(
            f"{relpath}: header is not orf, gene and {width - 2} columns"
        )
    for comparison in DESIGN:
        base = 2 + COLUMNS_PER_COMPARISON * comparison.index
        reference, sample = header[base], header[base + 2]
        versus = f"({sample[: -len(' (median)')]} vs {reference[: -len(' (median)')]})"
        expected = [
            reference,
            reference.replace("(median)", "(confidence)"),
            sample,
            sample.replace("(median)", "(confidence)"),
            *(f"{name} {versus}" for name, _ in _CONTRAST_COLUMNS),
            f"significance (normalized) {versus}",
        ]
        if (
            not reference.startswith(comparison.reference_code)
            or not sample.startswith(comparison.sample_code)
            or not reference.endswith(" (median)")
            or header[base : base + COLUMNS_PER_COMPARISON] != expected
        ):
            raise RuntimeError(
                f"{relpath}: column block {comparison.index} is not "
                f"{comparison.condition!r} vs {comparison.reference!r}"
            )


def read_table(path: str | Path, relpath: str) -> tuple[list[str], list[Block]]:
    """One of Tables S3 to S5: the ORFs in file order and one block per comparison.

    The files are tab separated with carriage-return line ends, decimal commas and a
    trailing blank on each number; intervals print as ``low - high`` with a decimal
    point.
    """
    with open(path, encoding="ascii", newline="") as handle:
        lines = [line for line in re.split(r"\r\n|\r|\n", handle.read()) if line]
    header = lines[0].split("\t")
    _check_header(header, relpath)
    if len(lines) - 1 != N_ORFS:
        raise RuntimeError(f"{relpath}: {len(lines) - 1} ORF rows, expected {N_ORFS}")
    prefix = f"{_CONTRAST_COLUMNS[0][0]} ("
    blocks = [
        Block(
            # The header's own "<sample> vs <reference>", checked by _check_header.
            label=header[6 + COLUMNS_PER_COMPARISON * comparison.index][
                len(prefix) : -1
            ],
            reference=Side(),
            sample=Side(),
            contrast={name: {} for _, name in _CONTRAST_COLUMNS},
            call={},
        )
        for comparison in DESIGN
    ]
    orfs: list[str] = []
    for line in lines[1:]:
        cells = line.split("\t")
        if len(cells) != len(header):
            raise RuntimeError(f"{relpath}: row {cells[0]} has {len(cells)} cells")
        orf = cells[0]
        orfs.append(orf)
        for block, comparison in zip(blocks, DESIGN, strict=True):
            base = 2 + COLUMNS_PER_COMPARISON * comparison.index
            _read_side(block.reference, orf, cells[base], cells[base + 1])
            _read_side(block.sample, orf, cells[base + 2], cells[base + 3])
            for offset, (_, name) in enumerate(_CONTRAST_COLUMNS, start=4):
                value = _number(cells[base + offset])
                if value is None:
                    block.n_contrast_na += 1
                else:
                    block.contrast[name][orf] = value
            call = cells[base + 11].strip()
            if call == "NA":
                block.n_contrast_na += 1
            else:
                block.call[orf] = call
    if len(set(orfs)) != len(orfs):
        raise RuntimeError(f"{relpath}: an ORF is listed twice")
    return orfs, blocks


# --------------------------------------------------------------------------- #
# Records
# --------------------------------------------------------------------------- #
def _contrast(block: Block) -> MRNAContrastStatistics:
    """The released contrast columns of one quantity, as released."""
    return MRNAContrastStatistics(
        call={orf: MRNAContrastCall(token) for orf, token in block.call.items()},
        **block.contrast,
    )


def phenotype_of(
    comparison: Comparison, blocks: dict[str, Block], *, reference: bool
) -> MRNATurnoverPhenotype:
    """One arm of one comparison: the three vectors, their intervals and the gaps.

    ``blocks`` maps each quantity to that table's block. Nothing about the contrast
    is stored here; that is ``contrast_phenotype_of``.
    """
    fields: dict[str, Any] = {}
    for quantity, block in blocks.items():
        side = block.reference if reference else block.sample
        fields[quantity] = side.center
        fields[f"{quantity}_lower"] = side.lower
        fields[f"{quantity}_upper"] = side.upper
    gaps = [RATE_UNIT_GAP, CONFIDENCE_LEVEL_GAP, INTERVAL_METHOD_GAP]
    labeling: float | None = LABELING_MINUTES.value
    if not reference and comparison.kind == "cycloheximide":
        labeling = CYCLOHEXIMIDE_LABELING.value[comparison.condition]
    if not reference and comparison.condition == "phenanthrolin 60 min":
        labeling = None
        gaps.append(LABELING_GAP)
    return MRNATurnoverPhenotype(
        **fields,
        measurement_type=MEASUREMENT_TYPE,
        rate_time_unit=None,
        labeling_time_minutes=labeling,
        n_replicates=N_REPLICATES.value,
        provenance_gaps=gaps,
    )


def contrast_label_of(blocks: dict[str, Block]) -> str:
    """The comparison's own ``<sample> vs <reference>``, one across the three tables."""
    labels = {block.label for block in blocks.values()}
    if len(labels) != 1:
        raise RuntimeError(f"the three tables label one comparison {sorted(labels)}")
    return labels.pop()


def contrast_phenotype_of(
    blocks: dict[str, Block], summary: MRNAGlobalFoldSummary | None, *, reference: bool
) -> MRNATurnoverContrastPhenotype:
    """The released contrast of one comparison, or its reference arm's typed gaps.

    The sample side carries the eight contrast columns of each table and the Table S2
    row; the reference side tests nothing and carries neither.
    """
    fields: dict[str, Any] = {
        "measurement_type": CONTRAST_MEASUREMENT_TYPE,
        "contrast_label": contrast_label_of(blocks),
        "n_replicates_condition": N_REPLICATES.value,
        "n_replicates_reference": N_REPLICATES.value,
    }
    for quantity, block in blocks.items():
        fields[f"{quantity}_contrast"] = None if reference else _contrast(block)
    if reference:
        return MRNATurnoverContrastPhenotype(
            **fields, provenance_gaps=list(REFERENCE_CONTRAST_GAPS)
        )
    return MRNATurnoverContrastPhenotype(
        **fields,
        global_fold_summary=summary,
        provenance_gaps=[TEST_NAME_GAP, P_VALUE_ADJUSTMENT_GAP],
    )


_TREATMENT_MINUTES = re.compile(r" (\d+) min$")


def environment_of(comparison: Comparison, *, reference: bool) -> Environment:
    """Liquid YPD at 30 C, plus the drug and its exposure time on a treated sample."""
    base = Environment(
        media=YPD_LIQUID, temperature=Temperature(value=TEMPERATURE_C.value)
    )
    if reference or comparison.kind not in ("phenanthroline", "cycloheximide"):
        return base
    if comparison.kind == "phenanthroline":
        compound, dose = "1,10-phenanthroline", PHENANTHROLINE_UG_PER_ML.value
    else:
        compound, dose = "cycloheximide", CYCLOHEXIMIDE_UG_PER_ML.value
    match = _TREATMENT_MINUTES.search(comparison.condition)
    if match is None:
        raise RuntimeError(f"{comparison.condition!r} names no treatment time")
    return Environment(
        media=YPD_LIQUID,
        temperature=Temperature(value=TEMPERATURE_C.value),
        perturbations=[
            SmallMoleculePerturbation(
                compound=resolved_compound(compound),
                concentration=Concentration(
                    value=dose, unit=ConcentrationUnit.ug_per_ml
                ),
            )
        ],
        duration_hours=int(match.group(1)) / 60,
    )


def genotype_of(comparison: Comparison) -> Genotype:
    """The kanMX deletion Table S1 names, or the unperturbed wild type under a drug."""
    if comparison.kind != "deletion":
        return Genotype(perturbations=[])
    return Genotype(
        perturbations=[
            KanMxDeletionPerturbation(
                systematic_gene_name=STRAIN_ORFS[comparison.condition].value,
                perturbed_gene_name=comparison.condition,
            )
        ]
    )


def _census(side: Side) -> dict[str, int]:
    return {
        "values": len(side.center),
        "na": side.n_na,
        "nan": side.n_nan,
        "intervals": len(side.lower),
        "interval_na": side.n_interval_na,
        "interval_unreadable": len(side.unreadable_intervals),
    }


def _link_raw(raw_dir: str) -> None:
    """Link the four mirror files into ``raw_dir`` after verifying their sha256."""
    root = raw_mirror_dir()
    manifest = Manifest.model_validate_json((root / "manifest.json").read_text())
    os.makedirs(raw_dir, exist_ok=True)
    for relpath, sha256 in RAW_PINS.items():
        check_manifest_pin(relpath, manifest_sha256(manifest, relpath), sha256)
        src = root / relpath
        if not src.exists():
            raise RuntimeError(f"required raw artifact missing from mirror: {src}")
        link_verified(src, osp.join(raw_dir, osp.basename(relpath)), sha256)


def read_release(
    raw_dir: str | Path,
) -> tuple[list[MRNAGlobalFoldSummary], dict[str, list[Block]], int]:
    """Table S2's rows, each quantity's blocks, and the ORF rows the tables share."""
    summaries = read_table_s2(osp.join(raw_dir, osp.basename(S2_RELPATH)))
    tables: dict[str, list[Block]] = {}
    orfs: list[str] | None = None
    for relpath, quantity in TABLE_QUANTITY.items():
        table_orfs, blocks = read_table(
            osp.join(raw_dir, osp.basename(relpath)), relpath
        )
        if orfs is not None and table_orfs != orfs:
            raise RuntimeError(f"{relpath}: ORF rows differ from the other tables")
        orfs = table_orfs
        tables[quantity] = blocks
    return summaries, tables, len(orfs or [])


def _build_store(dataset: Any, *, contrast: bool) -> None:
    """Write one record per stored comparison, then the ledgers.

    ``contrast`` picks the leaf: the per-arm measurements (False) or the released
    statistics of the difference between the arms (True). Genotype, environment,
    genome reference and publication are the same for both.
    """
    verify_raw_files(
        dataset.raw_dir, {osp.basename(rel): sha for rel, sha in RAW_PINS.items()}
    )
    summaries, tables, n_orfs = read_release(dataset.raw_dir)
    genome_reference = ReferenceGenome(
        species="Saccharomyces cerevisiae",
        strain=PARENT_STRAIN.value,
        assembly_set=SGD_S288C_R64,
        assembly_accession=SGD_S288C_R64_GENBANK_ACCESSION,
    )
    publication = Publication(
        pubmed_id=PMID,
        pubmed_url=f"https://pubmed.ncbi.nlm.nih.gov/{PMID}/",
        doi=DOI,
        doi_url=f"https://doi.org/{DOI}",
    )
    os.makedirs(dataset.preprocess_dir, exist_ok=True)
    os.makedirs(dataset.processed_dir, exist_ok=True)
    env, interned_env = dataset._open_write_lmdb(
        osp.join(dataset.processed_dir, "lmdb")
    )
    idx = 0
    with env.begin(write=True) as txn, interned_env.begin(write=True) as itxn:
        for comparison in tqdm(DESIGN, desc=dataset.name):
            if comparison.held_out is not None:
                continue
            blocks = {q: tables[q][comparison.index] for q in tables}
            experiment: Experiment
            reference: ExperimentReference
            if contrast:
                experiment = MRNATurnoverContrastExperiment(
                    dataset_name=dataset.name,
                    genotype=genotype_of(comparison),
                    environment=environment_of(comparison, reference=False),
                    phenotype=contrast_phenotype_of(
                        blocks, summaries[comparison.index], reference=False
                    ),
                )
                reference = MRNATurnoverContrastExperimentReference(
                    dataset_name=dataset.name,
                    genome_reference=genome_reference,
                    environment_reference=environment_of(comparison, reference=True),
                    phenotype_reference=contrast_phenotype_of(
                        blocks, None, reference=True
                    ),
                )
            else:
                experiment = MRNATurnoverExperiment(
                    dataset_name=dataset.name,
                    genotype=genotype_of(comparison),
                    environment=environment_of(comparison, reference=False),
                    phenotype=phenotype_of(comparison, blocks, reference=False),
                )
                reference = MRNATurnoverExperimentReference(
                    dataset_name=dataset.name,
                    genome_reference=genome_reference,
                    environment_reference=environment_of(comparison, reference=True),
                    phenotype_reference=phenotype_of(
                        comparison, blocks, reference=True
                    ),
                )
            txn.put(
                f"{idx}".encode(),
                dataset._intern_record(experiment, reference, publication, itxn),
            )
            idx += 1
    env.close()
    interned_env.close()
    _write_ledgers(dataset, tables, n_orfs, idx)


def _write_ledgers(
    dataset: Any, tables: dict[str, list[Block]], n_orfs: int, n_written: int
) -> None:
    """The held-out comparisons and the per-table cell census, beside the LMDB."""
    held = [c for c in DESIGN if c.held_out is not None]
    if n_written + len(held) != len(DESIGN):
        raise RuntimeError("stored plus held-out does not cover the release")
    with open(osp.join(dataset.preprocess_dir, "held_out.json"), "w") as handle:
        json.dump(
            {
                "dataset": dataset.name,
                "released_comparisons": len(DESIGN),
                "stored_comparisons": n_written,
                "held_out_comparisons": len(held),
                "orf_rows_per_table": n_orfs,
                "held_out": [c.model_dump(mode="json") for c in held],
            },
            handle,
            indent=2,
        )
    census: dict[str, Any] = {}
    for quantity, blocks in tables.items():
        rows = []
        for comparison, block in zip(DESIGN, blocks, strict=True):
            rows.append(
                {
                    "index": comparison.index,
                    "condition": comparison.condition,
                    "reference": comparison.reference,
                    "stored": comparison.held_out is None,
                    "sample": _census(block.sample),
                    "reference_side": _census(block.reference),
                    "contrast_na": block.n_contrast_na,
                    "unreadable_intervals": {
                        "sample": block.sample.unreadable_intervals,
                        "reference": block.reference.unreadable_intervals,
                    },
                }
            )
        census[quantity] = rows
    with open(osp.join(dataset.preprocess_dir, "cell_census.json"), "w") as handle:
        json.dump(census, handle, indent=2)
    log.info(
        "%s: wrote %d records, held out %d of %d released comparisons",
        dataset.name,
        n_written,
        len(held),
        len(DESIGN),
    )


@register_dataset
class MrnaTurnoverSun2013Dataset(ExperimentDataset):
    """Sun 2013 cDTA: per-ORF total level, labeled level and degradation rate."""

    organism = Organism.scerevisiae

    def __init__(
        self,
        root: str = DATASET_ROOT,
        io_workers: int = 0,
        transform: Callable[..., Any] | None = None,
        pre_transform: Callable[..., Any] | None = None,
        **kwargs: Any,
    ) -> None:
        """Initialize the dataset; ORFs are stored as released, so no genome is read."""
        super().__init__(root, io_workers, transform, pre_transform, **kwargs)

    @property
    def experiment_class(self) -> type[Experiment]:
        """Experiment schema class produced by this dataset."""
        return MRNATurnoverExperiment

    @property
    def reference_class(self) -> type[ExperimentReference]:
        """Experiment-reference schema class produced by this dataset."""
        return MRNATurnoverExperimentReference

    @property
    def raw_file_names(self) -> list[str]:
        """Table S2 and the three per-ORF tables."""
        return [osp.basename(relpath) for relpath in RAW_PINS]

    def download(self) -> None:
        """Link the four mirror files into ``raw/`` after verifying their sha256."""
        _link_raw(self.raw_dir)

    @post_process
    def process(self) -> None:
        """Build one record per stored comparison; write the LMDB and the ledgers."""
        _build_store(self, contrast=False)

    def preprocess_raw(self, df: Any, preprocess: dict[str, Any] | None = None) -> Any:
        """Preprocessing is handled inside process() for this dataset."""
        return df

    def create_experiment(self) -> None:
        """Experiment construction is handled inline in process() for this dataset."""
        raise NotImplementedError


@register_dataset
class MrnaTurnoverContrastSun2013Dataset(ExperimentDataset):
    """Sun 2013 cDTA: the released sample-versus-reference contrast statistics."""

    organism = Organism.scerevisiae

    def __init__(
        self,
        root: str = CONTRAST_DATASET_ROOT,
        io_workers: int = 0,
        transform: Callable[..., Any] | None = None,
        pre_transform: Callable[..., Any] | None = None,
        **kwargs: Any,
    ) -> None:
        """Initialize the dataset; ORFs are stored as released, so no genome is read."""
        super().__init__(root, io_workers, transform, pre_transform, **kwargs)

    @property
    def experiment_class(self) -> type[Experiment]:
        """Experiment schema class produced by this dataset."""
        return MRNATurnoverContrastExperiment

    @property
    def reference_class(self) -> type[ExperimentReference]:
        """Experiment-reference schema class produced by this dataset."""
        return MRNATurnoverContrastExperimentReference

    @property
    def raw_file_names(self) -> list[str]:
        """Table S2 and the three per-ORF tables."""
        return [osp.basename(relpath) for relpath in RAW_PINS]

    def download(self) -> None:
        """Link the four mirror files into ``raw/`` after verifying their sha256."""
        _link_raw(self.raw_dir)

    @post_process
    def process(self) -> None:
        """Build one contrast record per stored comparison, and the ledgers."""
        _build_store(self, contrast=True)

    def preprocess_raw(self, df: Any, preprocess: dict[str, Any] | None = None) -> Any:
        """Preprocessing is handled inside process() for this dataset."""
        return df

    def create_experiment(self) -> None:
        """Experiment construction is handled inline in process() for this dataset."""
        raise NotImplementedError


def audit_quotes(library_root: str | Path) -> list[LevelResult]:
    """Re-read every sourced quote against the sha256-pinned library mirror."""
    return [audit_sourced_value(value, library_root) for value in SOURCED_VALUES]


# --------------------------------------------------------------------------- #
# Verification (L0-L4): the mRNA-turnover family gate plus this release's own pins
# --------------------------------------------------------------------------- #
#: Each stored quantity and the Table S2 column that summarizes its fold.
S2_FOLD_FIELDS: dict[str, str] = {
    "total_level": "total_level_fold",
    "labeled_level": "labeled_level_fold",
    "mrna_degradation_rate": "degradation_rate_fold",
}
#: Largest mean absolute difference, over the 46 deletion comparisons, between a Table
#: S2 global fold and the median over ORFs of that quantity's per-ORF ``fold (real)``.
#: Measured on the pinned release: 0.0176 (total level), 0.0085 (labeled level) and
#: 0.0127 (degradation rate), against 0.07 to 0.28 for the nearest wrong Table S2 column
#: (``experiments/database/scripts/sun2013_table_identity.py``), so 0.05 separates the
#: assignment the loader uses from every other one.
S2_FOLD_TOLERANCE = 0.05
#: ``experiment_type`` of the contrast store; the other store is ``mrna_turnover``.
CONTRAST_EXPERIMENT_TYPE = "mrna_turnover_contrast"


def _comparison_of(record: Mapping[str, Any]) -> Comparison | None:
    """The stored comparison whose genotype and environment a record carries.

    Both stores key a record by the sample arm, and the 50 stored comparisons differ
    pairwise in genotype or environment, so the pair identifies the comparison.
    """
    genotype = Genotype.model_validate(record["experiment"]["genotype"])
    environment = Environment.model_validate(record["experiment"]["environment"])
    for comparison in DESIGN:
        if (
            comparison.held_out is None
            and genotype_of(comparison) == genotype
            and environment_of(comparison, reference=False) == environment
        ):
            return comparison
    return None


def _l1_released_design_accounted(records: Sequence[Mapping[str, Any]]) -> LevelResult:
    """L1: the stored comparisons are the released design minus the held-out ones."""
    found = [_comparison_of(rec) for rec in records]
    stored = sorted(c.index for c in found if c is not None)
    expected = [c.index for c in DESIGN if c.held_out is None]
    held = [c.index for c in DESIGN if c.held_out is not None]
    return LevelResult(
        level=Level.L1,
        name="released_design_accounted",
        passed=stored == expected and len(expected) + len(held) == N_COMPARISONS,
        message=(
            f"{len(DESIGN)} released comparisons: {len(stored)} stored, "
            f"{len(held)} held out (release rows {held})"
        ),
        details={
            "released": len(DESIGN),
            "stored": len(stored),
            "held_out": held,
            "unrecognized_records": sum(c is None for c in found),
            "missing": [i for i in expected if i not in stored][:20],
        },
    )


def _n_cells(phenotype: MRNATurnoverPhenotype | MRNATurnoverContrastPhenotype) -> int:
    """Released cells one phenotype holds: every per-ORF value and the summary row."""
    n = 0
    for quantity in TABLE_QUANTITY.values():
        if isinstance(phenotype, MRNATurnoverPhenotype):
            for name in (quantity, f"{quantity}_lower", f"{quantity}_upper"):
                n += len(getattr(phenotype, name) or {})
            continue
        contrast = getattr(phenotype, f"{quantity}_contrast")
        if contrast is not None:
            n += sum(len(column) for column in contrast.model_dump().values())
    if (
        isinstance(phenotype, MRNATurnoverContrastPhenotype)
        and phenotype.global_fold_summary is not None
    ):
        n += len(S2_HEADER) - 2
    return n


def _l2_stored_cells_are_the_released_cells(
    records: Sequence[Mapping[str, Any]], raw_dir: str | Path, *, contrast: bool
) -> LevelResult:
    """L2: both phenotypes of every record equal a re-read of the build's raw files."""
    summaries, tables, _ = read_release(raw_dir)
    by_index = {
        comparison.index: rec
        for rec in records
        if (comparison := _comparison_of(rec)) is not None
    }
    n_cells = 0
    differing: list[dict[str, Any]] = []
    for comparison in DESIGN:
        if comparison.held_out is not None:
            continue
        record = by_index.get(comparison.index)
        if record is None:
            differing.append({"index": comparison.index, "side": "absent"})
            continue
        blocks = {q: tables[q][comparison.index] for q in tables}
        for side, stored in (
            ("sample", record["experiment"]["phenotype"]),
            ("reference", record["reference"]["phenotype_reference"]),
        ):
            is_reference = side == "reference"
            released: MRNATurnoverPhenotype | MRNATurnoverContrastPhenotype
            if contrast:
                released = contrast_phenotype_of(
                    blocks,
                    None if is_reference else summaries[comparison.index],
                    reference=is_reference,
                )
            else:
                released = phenotype_of(comparison, blocks, reference=is_reference)
            n_cells += _n_cells(released)
            if type(released).model_validate(stored) != released:
                differing.append({"index": comparison.index, "side": side})
    return LevelResult(
        level=Level.L2,
        name="stored_cells_are_the_released_cells",
        passed=n_cells > 0 and not differing,
        message=(
            f"{n_cells} released cells re-read over {len(by_index)} records; "
            f"{len(differing)} phenotypes differ"
        ),
        details={"n_cells": n_cells, "differing": differing[:20]},
    )


def _l2_rated_orfs_have_levels(records: Sequence[Mapping[str, Any]]) -> LevelResult:
    """L2: every ORF with a rate has a total and a labeled level on the same side.

    A statement about this release, measured on it (0 of 427,985 stored rates lack a
    level): the rate is estimated from the two levels, so a rate beside an empty level
    would mean the three tables are not row-aligned. An ORF with levels and no rate is
    the ragged key the release carries and is not a finding.
    """
    n_rates = 0
    missing: list[dict[str, Any]] = []
    for index, record in enumerate(records):
        for side, phenotype in (
            ("sample", record["experiment"]["phenotype"]),
            ("reference", record["reference"]["phenotype_reference"]),
        ):
            rated = set(phenotype["mrna_degradation_rate"])
            n_rates += len(rated)
            for name in ("total_level", "labeled_level"):
                for orf in sorted(rated - set(phenotype[name])):
                    missing.append(
                        {"index": index, "side": side, "field": name, "orf": orf}
                    )
    return LevelResult(
        level=Level.L2,
        name="rated_orfs_have_levels",
        passed=n_rates > 0 and not missing,
        message=f"{n_rates} rates; {len(missing)} with no total or labeled level",
        details={
            "n_rates": n_rates,
            "n_missing": len(missing),
            "missing": missing[:20],
        },
    )


def _l4_table_s2_folds_match_per_orf_medians(
    records: Sequence[Mapping[str, Any]],
) -> LevelResult:
    """L4: Table S2's global folds agree with the per-ORF tables' median folds.

    Table S2 and Tables S3 to S5 are separate released files. Over the deletion
    records, each quantity's Table S2 fold is compared with the median over ORFs of
    that quantity's stored ``fold_change``; the mean absolute difference per quantity
    must stay within ``S2_FOLD_TOLERANCE``. This is the measurement the table-to-
    quantity assignment rests on, since the legends of Tables S3 to S5 are not in the
    mirror.
    """
    differences: dict[str, list[float]] = {quantity: [] for quantity in S2_FOLD_FIELDS}
    for record in records:
        if not record["experiment"]["genotype"]["perturbations"]:
            continue
        phenotype = record["experiment"]["phenotype"]
        for quantity, field in S2_FOLD_FIELDS.items():
            folds = phenotype[f"{quantity}_contrast"]["fold_change"].values()
            differences[quantity].append(
                abs(float(phenotype["global_fold_summary"][field]) - median(folds))
            )
    means = {
        quantity: (sum(values) / len(values) if values else float("inf"))
        for quantity, values in differences.items()
    }
    n = len(differences["mrna_degradation_rate"])
    return LevelResult(
        level=Level.L4,
        name="table_s2_folds_match_per_orf_median_folds",
        passed=all(value <= S2_FOLD_TOLERANCE for value in means.values()),
        message=(
            f"{n} deletion records; mean |Table S2 fold - median per-ORF fold| "
            + ", ".join(f"{q} {v:.4f}" for q, v in means.items())
            + f"; tolerance {S2_FOLD_TOLERANCE}"
        ),
        details={
            "n_deletion_records": n,
            "mean_abs_difference": means,
            "tolerance": S2_FOLD_TOLERANCE,
        },
    )


def verify_build(
    dataset_root: str,
    *,
    data_root: str | None = None,
    expected_count: int = EXPECTED_RECORDS,
) -> VerificationReport:
    """Run the L0-L4 gate on either built tree and write its report.

    The store's leaf is read from its records' ``experiment_type``. The mRNA-turnover
    family gate (``torchcell.verification.mrna_turnover``) runs L0, the count and the
    shape rules both leaves share. This release adds its accounting against the 53
    released comparisons (L1), a re-read of every stored cell from the build's own
    ``raw/`` files (L2) and the verbatim quotes (L3, when the library mirror is
    present). The per-arm store adds the row alignment of the three per-ORF tables
    (L2); the contrast store adds the agreement of Table S2 with Tables S3 to S5 (L4),
    since it is the one that holds both.
    """
    from torchcell.verification.mrna_turnover import verify_mrna_turnover_dataset
    from torchcell.verification.runners import load_records

    stores = (osp.basename(DATASET_ROOT), osp.basename(CONTRAST_DATASET_ROOT))
    if osp.basename(osp.normpath(dataset_root)) not in stores:
        raise ValueError(f"{dataset_root} is not a Sun 2013 store ({stores})")
    records = load_records(dataset_root)
    contrast = records[0]["experiment"]["experiment_type"] == CONTRAST_EXPERIMENT_TYPE
    raw_dir = osp.join(dataset_root, "raw")
    verify_raw_files(raw_dir, {osp.basename(rel): sha for rel, sha in RAW_PINS.items()})
    stored = (
        "the eight contrast columns of each table and the Table S2 global folds; one "
        "MRNATurnoverContrastExperiment per stored comparison"
        if contrast
        else "per-ORF total level, labeled level and degradation rate of each arm "
        "with their intervals; one MRNATurnoverExperiment per stored comparison"
    )
    report = verify_mrna_turnover_dataset(
        records,
        dataset_name=osp.basename(osp.normpath(dataset_root)),
        provenance=Provenance(
            source_uri=f"$DATA_ROOT/{RAW_DIR_REL}/{S5_RELPATH}",
            citation_key=CITATION_KEY,
            sha256=S5_SHA256,
            method=f"cDTA (4sU labeling, microarrays), Tables S2 to S5: {stored}",
            page=f"Mol Cell 52:52 (doi:{DOI}); Tables S2 to S5",
        ),
        expected_count=expected_count,
    )
    report.add(_l1_released_design_accounted(records))
    report.add(
        _l2_stored_cells_are_the_released_cells(records, raw_dir, contrast=contrast)
    )
    if not contrast:
        report.add(_l2_rated_orfs_have_levels(records))
    library_root = osp.join(data_root or os.environ["DATA_ROOT"], "torchcell-library")
    if library_available(library_root):
        for result in audit_quotes(library_root):
            report.add(result)
    if contrast:
        report.add(_l4_table_s2_folds_match_per_orf_medians(records))
    preprocess = osp.join(dataset_root, "preprocess")
    os.makedirs(preprocess, exist_ok=True)
    with open(osp.join(preprocess, "verification_report.json"), "w") as handle:
        handle.write(report.model_dump_json(indent=2))
    return report
