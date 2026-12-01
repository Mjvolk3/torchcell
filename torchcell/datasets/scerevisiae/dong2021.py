# torchcell/datasets/scerevisiae/dong2021
# [[torchcell.datasets.scerevisiae.dong2021]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/datasets/scerevisiae/dong2021
# Test file: tests/torchcell/datasets/scerevisiae/test_dong2021.py
"""Dong 2021 MAGIC SAM-biosensor rounds: the RNA-seq transcriptomes of WT, R1, R2, R3.

Dong, Schultz, Liu, Lian, Huang, Xu & Zhao 2021 (Metab Eng 66:319,
doi:10.1016/j.ymben.2021.03.005) screened the MAGIC genome-wide CRISPRa/i/d libraries
(Lian et al. 2019) in a SAM biosensor strain and, after each of three rounds of
FACS-based genome-scale engineering, integrated the winning guide cassette into the
genome: R1 = WT + SNZ3a, R2 = R1 + RFC4a, R3 = R2 + RPS18Ba. The four strains were then
profiled by RNA-seq in biological triplicate, and the per-gene read counts of all twelve
libraries are released as Supplementary Data File 1 (``si/si2.xlsx``).

RECORD = one SEQUENCED LIBRARY as an ``RNASeqExpressionExperiment``: 4 strains x 3
biological replicates = 12 records, each carrying all 7,127 released gene rows.

- GENOTYPE: the round's accumulated CRISPRa cassettes, under the names the paper
  releases (#1045 form): each is a ``ReleasedIdentifierPerturbation`` of kind
  ``crispr_activation`` on the common name the paper writes (``SNZ3``, ``RFC4``,
  ``RPS18B``), carrying the MAGIC activation ``CrisprConstruct``. WT carries no
  perturbation: it IS the host, and the host's content lives in the background below.
  No genome or synonym table is consulted to decide a name or a record.
- GUIDE SPACERS come from Supplementary Table S2 ("SgRNAs used in this study",
  ``si/si1.docx``), parsed and checked at build time (``parse_table_s2``,
  ``audit_table_s2``). RFC4 (``Sg581``) and RPS18B (``Sg635``) each have exactly one
  Activation guide in that table, so each record stores that spacer. SNZ3 does NOT:
  Table S2 lists seven Activation guides against ``SNZ3-SNO3 (SNZ2-SNO2)`` and the paper
  names the integrated cassette only as "the SNZ3a expression cassette", so which
  spacer R1 carries is not stated and ``guide_sequence`` stays ``None`` -- the schema's
  own "identifies only the target gene" case, never a pick among the seven.
- BACKGROUND: every record is measured in bAID6-SAM-VP16, built here as
  ``biosensor_background()``: Lian 2019's shared ``baid_background()`` (BY4742's four
  auxotrophies plus the Delta-site CRISPR-AID cassette; bAID6 is "BY4742-iAID6") plus
  the SAM biosensor cassette integrated at the X4 locus, whose elements are plasmid
  P1's with the B42 activation domain replaced by VP16. It rides on a
  ``StrainReferenceGenome`` so the whole host is stated once per record instead of
  being folded into the perturbation set.
- ENVIRONMENT: the SAM screening medium ``media.SED_MET_URA_G418``, whose whole recipe
  is sourced from this paper's one Methods sentence, at 30 C. The paper states no oxygen
  regime, so ``aerobicity`` is ``None`` beside a typed gap (``aerobicity_gap``). No
  compound is added on top: the medium IS the condition.
- PHENOTYPE (``RNASeqExpressionPhenotype``): ``expression_count`` is the library's
  released column of the "Read counts" sheet, verbatim, over all 7,127 released rows
  (6,706 systematic ORF names and 421 non-ORF feature names: tRNAs, snoRNAs, rDNA
  segments and other ncRNAs, each stored under the ``Geneid`` the release writes). ``expression_tpm`` is
  ``(count / length) / sum(count / length) * 1e6`` over those rows, computed here from
  the release's OWN ``Length`` column, which is why ``measurement_type`` names the
  derivation (``rnaseq_tpm_from_released_counts``, the Caglar 2017 / Lamoureux 2023
  convention for a release that publishes counts and no TPM: this paper releases counts
  only, the differential-expression values of Supplementary Table S4 are summary counts
  of genes and not a per-gene matrix). ``n_mapped_reads`` is the library's "Mapped
  reads" cell of the "Total reads" sheet, a read rather than a derivation.
  ``replicate_id`` is the release's own column label (``WT-1`` ... ``R3-3``).
- REFERENCE: the WT strain's mean profile (mean TPM, mean count rounded half to even,
  over the three WT libraries), an absolute WT-equivalent baseline rather than a
  centered 0. It is an aggregate, so it carries no ``replicate_id`` and a typed gap on
  ``n_mapped_reads`` (a per-library QC number that an aggregate does not have). The
  three WT libraries are themselves stored as records, as every culture is.

COUNTS. Released rows: 7,127 gene rows x 12 library columns = 85,524 measured values in
the "Read counts" sheet. Stored: 12 records x 7,127 keys = 85,524 values. Nothing is
dropped, collapsed or filtered: a zero count is stored as 0 (and as 0.0 TPM), and the
421 non-ORF rows (tRNA, snoRNA, rDNA, ncRNA) are stored under their released names.

SCOPE of this loader, deliberate and not silent: the RNA-seq release only. The paper's
other released files are a different measurement family and are not loaded here --
``si/si3.xlsx`` (LC/MS metabolite profiling of the four strains) and ``si/si4.xlsx``
(per-sgRNA read counts of the MAGIC plasmid library in E. coli and three yeast
libraries, library-composition QC for the Lian 2019 library rather than a phenotype of
this paper's strains). The SAM titers and fluorescence intensities of Figs 2-3 are
figure-only (bar charts; no released numeric table), so no digitized value is ingested.

Sources (sha256-pinned, raw mirror ``$DATA_ROOT/torchcell-raw/
dongIdentificationNovelMetabolic2021/``):
  - ``si/si2.xlsx`` Supplementary Data File 1, sheets "Read counts" and "Total reads"
    (sha256 ab1566b84cfde8ed23d640a66d372ea38bf6f206d9bcdf0dafb726982b69aa80).
  - ``si/si1.docx`` Supplementary Materials, Table S2 SgRNAs
    (sha256 b12e3c325a9b0590a389072d0adaedf2242c3f37c00c478946b676d7afde63e7).
  - every quoted value: the paper OCR ``paper.md`` of the torchcell-library mirror
    (sha256 7c9e1e6edd346707e23a81b9900cd0947a3c124ed4c5d7e8f1e39eb34702cd1c).
"""

from __future__ import annotations

import html
import json
import logging
import os
import os.path as osp
import re
import zipfile
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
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
from torchcell.datamodels.media import SED_MET_URA_G418
from torchcell.datamodels.schema import (
    CrisprConstruct,
    Environment,
    EukaryoticStrainBackground,
    Experiment,
    ExperimentReference,
    Genotype,
    IntegratedCassette,
    Publication,
    ReleasedIdentifierPerturbation,
    ReleasedKind,
    RNASeqExpressionExperiment,
    RNASeqExpressionExperimentReference,
    RNASeqExpressionPhenotype,
    StrainReferenceGenome,
    Temperature,
    Zygosity,
)
from torchcell.datamodels.strain_background import baid_background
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

DOI = "10.1016/j.ymben.2021.03.005"
CITATION_KEY = "dongIdentificationNovelMetabolic2021"
RAW_DIR_REL = f"torchcell-raw/{CITATION_KEY}"

#: The paper OCR the quotes are taken from (torchcell-library mirror, not a raw file).
PAPER_MD = "paper.md"
PAPER_MD_SHA256 = "7c9e1e6edd346707e23a81b9900cd0947a3c124ed4c5d7e8f1e39eb34702cd1c"

SI1_FILENAME = "si1.docx"
SI1_REL = "si/si1.docx"
SI1_SHA256 = "b12e3c325a9b0590a389072d0adaedf2242c3f37c00c478946b676d7afde63e7"
SI2_FILENAME = "si2.xlsx"
SI2_REL = "si/si2.xlsx"
SI2_SHA256 = "ab1566b84cfde8ed23d640a66d372ea38bf6f206d9bcdf0dafb726982b69aa80"

COUNTS_SHEET = "Read counts"
TOTALS_SHEET = "Total reads"
GENE_COLUMN = "Geneid"
LENGTH_COLUMN = "Length"
MAPPED_READS_ROW = "Mapped reads"

#: Released gene rows and library columns of the "Read counts" sheet.
N_RELEASED_GENES = 7127
N_RELEASED_LIBRARIES = 12

MEASUREMENT_TYPE = "rnaseq_tpm_from_released_counts"
TPM_TOTAL = 1e6
TPM_TOTAL_TOLERANCE = 1e-3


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
            page="Methods 2.1, 2.2, 2.6; Table 1; Results 3.2",
        ),
    )


_MEDIUM_QUOTE = (
    "SAM screening medium (SED-MET-URA/G418) consisted of $0 . 1 7 \\%$ yeast "
    "nitrogen base, $0 . 1 \\%$ monosodium glutamate, and $0 . 0 7 9 \\%$ CSM-MET-URA "
    "(MP Biomedicals, Solon, OH), $2 \\%$ glucose, and $2 0 0 ~ \\mu \\mathrm { g / m "
    "L }$ G418."
)
_RNASEQ_QUOTE = (
    "Biological triplicates of each strain were grown in SAM screening medium to "
    "mid-log phase."
)
_TEMPERATURE_QUOTE = (
    "Yeast strains were routinely grown at $3 0 ^ { \\circ } \\mathrm { C }$ in YPD "
    "medium"
)

MEDIUM = _paper(
    "SED-MET-URA/G418",
    _MEDIUM_QUOTE,
    note="served as the shared media.SED_MET_URA_G418 object, whose every component "
    "(0.17% YNB, 0.1% monosodium glutamate, 0.079% CSM-MET-URA, 2% glucose, "
    "200 ug/mL G418) is sourced from THIS sentence",
)
RNASEQ_MEDIUM = _paper(
    "SAM screening medium",
    _RNASEQ_QUOTE,
    note="the RNA-seq cultures were grown in the SAM screening medium, i.e. "
    "SED-MET-URA/G418, and harvested at mid-log phase; the harvest phase is a "
    "property of the SAMPLE and RNASeqExpressionPhenotype carries no harvest field, "
    "so it is recorded here rather than as an Environment.growth_phase, which names a "
    "phase a culture is HELD in as the condition",
)
N_REPLICATES = _paper(3, _RNASEQ_QUOTE)
TEMPERATURE_C = _paper(
    30.0,
    _TEMPERATURE_QUOTE,
    note="the paper states one routine cultivation temperature for its yeast strains "
    "and no other temperature for the RNA-seq cultures",
)
HOST_STRAIN = _paper(
    "bAID6-SAM-VP16",
    "<td>bAID6-SAM-VP16 [WT]</td><td>Replacing B42 with VP16 in bAID6-SAM- B42</td>",
    note="Table 1 marks bAID6-SAM-VP16 as the [WT] of this study: the biosensor strain "
    "every round is built on, and the strain of the three WT RNA-seq libraries",
)
BAID6_PARENT = _paper(
    "bAID6 = BY4742-iAID6",
    "<td>bAID6</td><td>BY4742-iAID6</td><td>Lian et al. (2019)</td>",
    note="the CRISPR-AID host, the same strain Lian 2019's MAGIC screen used, so this "
    "dataset joins Lian 2019 on one shared background object",
)
BIOSENSOR_CASSETTE = _paper(
    "X4::[ADH1p-MetJ-VP16]-[metO-CYC1p-mVenus]",
    "The SAM biosensor expression cassettes were integrated into the X4 locus of the "
    "genome of bAID6 in a CRISPR-aided and marker-free manner to construct the SAM "
    "biosensor strains",
    note="the cassette elements are plasmid P1's, 'pRS415-[ADH1p-MetJ-B42]-[metO-' "
    "'CYC1p-mVenus], SAM biosensor plasmid' (Table 1), with the B42 activation domain "
    "replaced by VP16: 'the original B42 activation domain was replaced with VP16 or "
    "VP64'. Integration is marker-free, so the cassette carries no marker",
)
INTEGRATION_LOCI = _paper(
    "X3 and XI1, XI3, XII5",
    "SNZ3a, RFC4a, and RPS18Ba expression cassettes were integrated into the "
    "previously characterized loci (X3 and XI1, XI3, and XII5, respectively)",
    note="the released loci of the three activation cassettes, verbatim; the "
    "released-identifier perturbation leaf carries no integration-locus field, so the "
    "string is recorded here rather than silently split among the three cassettes",
)
ROUND_1 = _paper(
    "SNZ3",
    "Strain R1 was constructed by integrating the SNZ3a expression cassette, for their "
    "highest fluorescent intensity improvement.",
)
ROUND_2 = _paper(
    "RFC4",
    "Strain R2 was further constructed by integrating the RFC4a expression cassette "
    "into the genome of strain R1.",
)
ROUND_3 = _paper(
    "RPS18B",
    "Strain R3 was constructed by integrating the RPS18Ba expression cassette into "
    "strain R2.",
)
SNZ3_GUIDE_UNSTATED = _paper(
    "SNZ3a",
    "Notably, several different SgRNAs activating the same target (Table S2) were "
    "sorted, indicating a positive role of the SNO and SNZ family genes on SAM "
    "accumulation in yeast.",
    note="Table S2 lists seven Activation guides against 'SNZ3-SNO3 (SNZ2-SNO2)' and "
    "paper names the integrated cassette only as SNZ3a, so WHICH spacer R1 carries is "
    "not stated; guide_sequence stays None (the schema's 'identifies only the target "
    "gene' case) rather than a pick among the seven",
)
SRA_ACCESSION = _paper(
    "PRJNA701359",
    "The RNA sequencing data is available from the NCBI Sequence Read Archive, "
    "accession number PRJNA701359.",
    note="the sequencing runs behind the released count matrix; the counts themselves "
    "are what this loader stores",
)
COUNT_PIPELINE = _paper(
    "featureCounts against sacCer3 after HISAT2",
    "mRNA transcript levels in the resulting alignment files were quantified with "
    "featureCounts (Liao et al., 2014)",
    note="the released counts are featureCounts totals over sacCer3; the Length column "
    "of the same sheet is the feature length featureCounts counted against, which is "
    "the length this loader's TPM uses",
)

#: The MAGIC activation effector, deferred to the method paper this one cites.
ACTIVATION_EFFECTOR = "dLbCas12a-VP"
EFFECTOR_SOURCE = _paper(
    ACTIVATION_EFFECTOR,
    "genome-scale engineering using our previously established MAGIC system was "
    "performed to identify new engineering targets for SAM overproduction",
    note="this paper states the system (MAGIC) and defers the machinery to Lian et al. "
    "2019, whose activation module is dLbCas12a-VP (the CRISPR-AID cassette of the "
    "shared bAID background writes it dLbCpf1-VP; Cpf1 and Cas12a are one nuclease). "
    "The effector is therefore the cited method paper's, not a guess",
)

#: Table S2 rows this loader stores a spacer from: target -> (guide id, spacer).
TABLE_S2_GUIDES: dict[str, tuple[str, str]] = {
    "RFC4": ("Sg581", "tctcatcattggacatgttgttt"),
    "RPS18B": ("Sg635", "ctggggccatccaagctcatcct"),
}
#: The Table S2 target string whose Activation guides are many, so R1 keeps no spacer.
SNZ3_TABLE_S2_TARGET = "SNZ3-SNO3 (SNZ2-SNO2)"

#: One entry per RNA-seq strain: (column prefix, strain label, accumulated targets).
STRAIN_ROUNDS: list[tuple[str, str, tuple[str, ...]]] = [
    ("WT", "bAID6-SAM-VP16", ()),
    ("R1", "R1", ("SNZ3",)),
    ("R2", "R2", ("SNZ3", "RFC4")),
    ("R3", "R3", ("SNZ3", "RFC4", "RPS18B")),
]

#: The release's own library labels, in sheet order.
LIBRARY_COLUMNS: list[str] = [
    f"{prefix}-{replicate}" for prefix, _, _ in STRAIN_ROUNDS for replicate in (1, 2, 3)
]


def reference_reads_gap() -> ProvenanceGap:
    """``n_mapped_reads`` of the WT-mean reference: a per-library number an aggregate lacks."""
    return ProvenanceGap(
        field="n_mapped_reads",
        reason=ProvenanceGapReason.not_applicable_single_measurement,
        looked_in=Provenance(
            source_uri=SI2_REL,
            citation_key=CITATION_KEY,
            sha256=SI2_SHA256,
            page=f"sheet {TOTALS_SHEET!r} (one 'Mapped reads' cell per library)",
        ),
        note="the reference is the mean over the three WT libraries, and the release "
        "states mapped reads per LIBRARY; an aggregate profile has no sequencing depth "
        "of its own, and summing or averaging the three would invent one",
    )


def aerobicity_gap() -> ProvenanceGap:
    """The typed absence of an oxygen regime: the paper states none for these cultures."""
    return ProvenanceGap(
        field="aerobicity",
        reason=ProvenanceGapReason.not_reported_by_primary,
        looked_in=Provenance(
            source_uri=PAPER_MD,
            citation_key=CITATION_KEY,
            sha256=PAPER_MD_SHA256,
            method="MinerU OCR of the publisher PDF (torchcell-library mirror)",
            page="Methods 2.1 'Strains, plasmids, media and reagents'; 2.6 RNA-seq",
        ),
        note="the Methods state the medium, the 30 C routine temperature and the "
        "mid-log harvest of the RNA-seq cultures, but no vessel, agitation, aeration "
        "or oxygen regime; the paper and Supplementary Materials were searched for "
        "rpm, shaking, flask, tube, oxygen and aerobic with no hit, so the regime is a "
        "gap rather than a guessed 'aerobic'",
    )


# --------------------------------------------------------------------------- #
# Supplementary Table S2 (si1.docx): the guide spacers, parsed and audited
# --------------------------------------------------------------------------- #
_TABLE_S2_START = "Supplementary Table S2. SgRNAs used in this study"
_TABLE_S2_END = "Supplementary Table S3."
_TABLE_S2_HEADER = 4


def docx_paragraphs(path: str | Path) -> list[str]:
    """Every non-empty paragraph/cell string of a .docx, in document order.

    The .docx is a zip of XML, so a substring audit of the packed bytes is meaningless;
    this is the structural equivalent, the Bloom 2019 convention for a binary source.
    """
    with zipfile.ZipFile(path) as archive:
        document = archive.read("word/document.xml").decode("utf-8")
    text = re.sub(r"</w:p>", "\n", document)
    text = html.unescape(re.sub(r"<[^>]+>", "", text))
    return [line.strip() for line in text.split("\n") if line.strip()]


def parse_table_s2(path: str | Path) -> list[tuple[str, str, str, str]]:
    """Supplementary Table S2's rows as ``(sgRNA, target, mode, sequence)`` 4-tuples."""
    paragraphs = docx_paragraphs(path)
    try:
        start = next(i for i, p in enumerate(paragraphs) if p == _TABLE_S2_START)
        end = next(i for i, p in enumerate(paragraphs) if p.startswith(_TABLE_S2_END))
    except StopIteration as error:
        raise RuntimeError(
            "Supplementary Table S2 is not delimited as expected in si1.docx"
        ) from error
    cells = paragraphs[start + 1 + _TABLE_S2_HEADER : end]
    if len(cells) % 4 != 0:
        raise RuntimeError(
            f"Table S2 holds {len(cells)} cells, not a whole number of 4-cell rows"
        )
    return [
        (cells[i], cells[i + 1], cells[i + 2], cells[i + 3])
        for i in range(0, len(cells), 4)
    ]


def audit_table_s2(path: str | Path) -> None:
    """Assert Table S2 still says what the stored guides and the SNZ3 gap claim.

    Each stored target must have EXACTLY ONE Activation guide in the table, with the
    stored id and spacer; and the SNZ3 target must have MORE than one, which is why R1
    stores no spacer. A table that no longer says this raises rather than being ingested.
    """
    rows = parse_table_s2(path)
    for target, (guide_id, sequence) in TABLE_S2_GUIDES.items():
        matches = [r for r in rows if r[1] == target and r[2] == "Activation"]
        if [(r[0], r[3]) for r in matches] != [(guide_id, sequence)]:
            raise RuntimeError(
                f"Table S2 no longer lists exactly one Activation guide "
                f"{guide_id} for {target}: {matches}"
            )
    snz3 = [r for r in rows if r[1] == SNZ3_TABLE_S2_TARGET and r[2] == "Activation"]
    if len(snz3) < 2:
        raise RuntimeError(
            f"Table S2 lists {len(snz3)} Activation guides for "
            f"{SNZ3_TABLE_S2_TARGET}; the SNZ3 spacer gap assumes several"
        )


def activation_construct(target: str) -> CrisprConstruct:
    """The MAGIC activation construct of one integrated cassette.

    ``guide_sequence`` is Table S2's single Activation spacer for the target, or
    ``None`` for SNZ3, whose cassette the paper names without saying which of the seven
    listed SNZ3-SNO3 guides it carries.
    """
    guide = TABLE_S2_GUIDES.get(target)
    return CrisprConstruct(
        effector=ACTIVATION_EFFECTOR,
        guide_sequence=None if guide is None else guide[1],
        n_guides=1,
    )


def activation_perturbation(target: str) -> ReleasedIdentifierPerturbation:
    """One integrated CRISPRa cassette, under the common name the paper releases."""
    return ReleasedIdentifierPerturbation(
        systematic_gene_name=target,
        gene_namespace="scerevisiae_s288c_sgd_systematic",
        perturbed_gene_name=target,
        identifier_kind="common name, as the paper writes the integrated cassette",
        strain_label=TABLE_S2_GUIDES[target][0] if target in TABLE_S2_GUIDES else None,
        released_kind=ReleasedKind.crispr_activation,
        crispr=activation_construct(target),
    )


def biosensor_background() -> EukaryoticStrainBackground:
    """bAID6-SAM-VP16: the shared bAID host plus the SAM biosensor cassette at X4.

    Built by re-validating Lian 2019's ``baid_background()`` field by field rather than
    copied, so the biosensor strain is the shared host object plus exactly one more
    integrated cassette and every invariant of the background is checked again.
    """
    host = baid_background()
    cassette = IntegratedCassette(
        name=BIOSENSOR_CASSETTE.value,
        locus="X4",
        elements=["ADH1p-MetJ-VP16", "metO-CYC1p-mVenus"],
        marker=None,
        zygosity=Zygosity.haploid,
        placement=None,
        provenance=[BIOSENSOR_CASSETTE, HOST_STRAIN],
        provenance_gaps=[_biosensor_placement_gap()],
    )
    return EukaryoticStrainBackground(
        name=HOST_STRAIN.value,
        reference_strain=host.reference_strain,
        assembly_set=host.assembly_set,
        parents=["bAID6"],
        construction=BIOSENSOR_CASSETTE.quote,
        genotype_statement=host.genotype_statement,
        mating_type=host.mating_type,
        ploidy=host.ploidy,
        alleles=host.alleles,
        integrations=[*host.integrations, cassette],
        provenance=[*(host.provenance or []), HOST_STRAIN, BAID6_PARENT],
    )


def _biosensor_placement_gap() -> ProvenanceGap:
    """The typed absence of construct bytes for the SAM biosensor cassette."""
    return ProvenanceGap(
        field="placement",
        reason=ProvenanceGapReason.not_released_by_primary,
        looked_in=Provenance(
            source_uri=PAPER_MD,
            citation_key=CITATION_KEY,
            sha256=PAPER_MD_SHA256,
            method="MinerU OCR of the publisher PDF (torchcell-library mirror)",
            page="Methods 2.2 'Plasmid and strain construction'; Table 1",
        ),
        note="the paper names plasmid P1 and cites Umeyama et al. 2013 for it, states "
        "the X4 integration locus, and deposits no map, accession or coordinate for "
        "the cassette; closing this needs that reference's deposit or the authors",
    )


# --------------------------------------------------------------------------- #
# The released matrix -> phenotypes
# --------------------------------------------------------------------------- #
def tpm(
    counts: np.ndarray[Any, np.dtype[np.float64]],
    lengths: np.ndarray[Any, np.dtype[np.float64]],
) -> np.ndarray[Any, np.dtype[np.float64]]:
    """Transcripts per million: counts per base, scaled to sum to one million."""
    rate = counts / lengths
    return np.asarray(rate / rate.sum() * TPM_TOTAL, dtype=np.float64)


def library_phenotype(
    genes: Sequence[str],
    counts: np.ndarray[Any, np.dtype[np.int64]],
    lengths: np.ndarray[Any, np.dtype[np.float64]],
    n_mapped_reads: int,
    replicate_id: str,
) -> RNASeqExpressionPhenotype:
    """One sequenced library: its released counts, its computed TPM, its mapped reads."""
    values = tpm(counts.astype(np.float64), lengths)
    if abs(float(values.sum()) - TPM_TOTAL) > TPM_TOTAL_TOLERANCE:
        raise RuntimeError(f"TPM sums to {values.sum()}, not {TPM_TOTAL}")
    return RNASeqExpressionPhenotype(
        expression_tpm=dict(zip(genes, (float(v) for v in values), strict=True)),
        expression_count={g: int(c) for g, c in zip(genes, counts, strict=True)},
        measurement_type=MEASUREMENT_TYPE,
        n_mapped_reads=n_mapped_reads,
        replicate_id=replicate_id,
    )


def wt_reference_phenotype(
    genes: Sequence[str],
    counts: np.ndarray[Any, np.dtype[np.int64]],
    lengths: np.ndarray[Any, np.dtype[np.float64]],
) -> RNASeqExpressionPhenotype:
    """The WT strain's mean profile: mean TPM and mean count (rounded half to even)."""
    profiles = np.stack(
        [tpm(counts[:, j].astype(np.float64), lengths) for j in range(counts.shape[1])]
    )
    return RNASeqExpressionPhenotype(
        expression_tpm=dict(
            zip(genes, (float(v) for v in profiles.mean(axis=0)), strict=True)
        ),
        expression_count={
            g: int(c) for g, c in zip(genes, np.rint(counts.mean(axis=1)), strict=True)
        },
        measurement_type=MEASUREMENT_TYPE,
        n_mapped_reads=None,
        replicate_id=None,
        provenance_gaps=[reference_reads_gap()],
    )


# --------------------------------------------------------------------------- #
# Raw mirror
# --------------------------------------------------------------------------- #
def _data_root() -> str:
    """``DATA_ROOT`` from the environment (the mirror + build tree live under it)."""
    return os.environ["DATA_ROOT"]


def raw_mirror_dir(data_root: str | None = None) -> Path:
    """``$DATA_ROOT/torchcell-raw/dongIdentificationNovelMetabolic2021``."""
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


class DropLog(BaseModel):
    """The build's retention accounting (no rule drops a Dong record)."""

    dataset: str
    source_records: int
    kept_records: int
    dropped_records: int
    rules: list[dict[str, Any]]


@register_dataset
class RnaseqDong2021Dataset(ExperimentDataset):
    """Dong 2021 RNA-seq of the four MAGIC SAM-biosensor strains (12 libraries)."""

    organism = Organism.scerevisiae

    def __init__(
        self,
        root: str = "data/torchcell/rnaseq_dong2021",
        io_workers: int = 0,
        transform: Callable[..., Any] | None = None,
        pre_transform: Callable[..., Any] | None = None,
        **kwargs: Any,
    ) -> None:
        """Initialize; every gene is stored under the ``Geneid`` the release writes."""
        super().__init__(root, io_workers, transform, pre_transform, **kwargs)

    @property
    def experiment_class(self) -> type[Experiment]:
        """Experiment schema class produced by this dataset."""
        return RNASeqExpressionExperiment

    @property
    def reference_class(self) -> type[ExperimentReference]:
        """Experiment-reference schema class produced by this dataset."""
        return RNASeqExpressionExperimentReference

    @property
    def raw_file_names(self) -> list[str]:
        """The count workbook and the Supplementary Materials the guides come from."""
        return [SI1_FILENAME, SI2_FILENAME]

    def download(self) -> None:
        """Link the mirror files into ``raw/`` after verifying each against its pin."""
        data_root = _data_root()
        manifest = load_manifest(data_root)
        os.makedirs(self.raw_dir, exist_ok=True)
        for relpath, expected in ((SI1_REL, SI1_SHA256), (SI2_REL, SI2_SHA256)):
            check_manifest_pin(relpath, manifest_sha256(manifest, relpath), expected)
            src = raw_mirror_dir(data_root) / relpath
            if not src.exists():
                raise RuntimeError(f"required raw artifact missing from mirror: {src}")
            link_verified(src, osp.join(self.raw_dir, osp.basename(relpath)), expected)
        log.info("Dong 2021 artifacts linked into %s (sha256 verified)", self.raw_dir)

    def _environment(self) -> Environment:
        """SAM screening medium at 30 C, oxygen regime a typed gap; no added compound."""
        return Environment(
            media=SED_MET_URA_G418,
            temperature=Temperature(value=TEMPERATURE_C.value),
            perturbations=[],
            aerobicity=None,
            provenance_gaps=[aerobicity_gap()],
        )

    def _genome_reference(self) -> StrainReferenceGenome:
        """bAID6-SAM-VP16, typed: the bAID host plus the biosensor cassette at X4."""
        return StrainReferenceGenome(
            species="Saccharomyces cerevisiae",
            strain=HOST_STRAIN.value,
            ploidy="haploid",
            background=biosensor_background(),
            assembly_set=SGD_S288C_R64,
            assembly_accession=SGD_S288C_R64_GENBANK_ACCESSION,
        )

    def _genotype(self, targets: Sequence[str]) -> Genotype:
        """The round's accumulated CRISPRa cassettes; empty for the WT host."""
        return Genotype(
            perturbations=[activation_perturbation(target) for target in targets]
        )

    @post_process
    def process(self) -> None:
        """One record per sequenced library (12); write LMDB."""
        verify_raw_files(
            self.raw_dir, {SI1_FILENAME: SI1_SHA256, SI2_FILENAME: SI2_SHA256}
        )
        audit_table_s2(osp.join(self.raw_dir, SI1_FILENAME))
        workbook = osp.join(self.raw_dir, SI2_FILENAME)
        counts = pd.read_excel(workbook, sheet_name=COUNTS_SHEET)
        totals = pd.read_excel(workbook, sheet_name=TOTALS_SHEET, index_col=0)
        self._check_released_shape(counts, totals)

        genes = [str(g) for g in counts[GENE_COLUMN]]
        lengths = counts[LENGTH_COLUMN].to_numpy(dtype=np.float64)
        matrix = counts[LIBRARY_COLUMNS].to_numpy(dtype=np.int64)
        mapped_row = totals.loc[MAPPED_READS_ROW].astype("int64")
        mapped = {
            str(column): int(reads)
            for column, reads in zip(
                mapped_row.index, mapped_row.to_numpy(), strict=True
            )
        }

        environment = self._environment()
        wt_columns = [LIBRARY_COLUMNS.index(c) for c in ("WT-1", "WT-2", "WT-3")]
        reference = RNASeqExpressionExperimentReference(
            dataset_name=self.name,
            genome_reference=self._genome_reference(),
            environment_reference=environment.model_copy(),
            phenotype_reference=wt_reference_phenotype(
                genes, matrix[:, wt_columns], lengths
            ),
        )
        publication = Publication(doi=DOI, doi_url=f"https://doi.org/{DOI}")

        os.makedirs(self.preprocess_dir, exist_ok=True)
        os.makedirs(self.processed_dir, exist_ok=True)
        env, interned_env = self._open_write_lmdb(osp.join(self.processed_dir, "lmdb"))
        idx = 0
        with env.begin(write=True) as txn, interned_env.begin(write=True) as itxn:
            for prefix, _strain, targets in tqdm(STRAIN_ROUNDS, desc="dong2021"):
                for replicate in (1, 2, 3):
                    column = f"{prefix}-{replicate}"
                    position = LIBRARY_COLUMNS.index(column)
                    experiment = RNASeqExpressionExperiment(
                        dataset_name=self.name,
                        genotype=self._genotype(targets),
                        environment=environment,
                        phenotype=library_phenotype(
                            genes, matrix[:, position], lengths, mapped[column], column
                        ),
                    )
                    txn.put(
                        f"{idx}".encode(),
                        self._intern_record(experiment, reference, publication, itxn),
                    )
                    idx += 1
        env.close()
        interned_env.close()

        drop_log = DropLog(
            dataset=self.name,
            source_records=N_RELEASED_LIBRARIES,
            kept_records=idx,
            dropped_records=N_RELEASED_LIBRARIES - idx,
            rules=[
                {
                    "rule": "none",
                    "scope": "library",
                    "description": (
                        "every released library is a record and every released gene "
                        f"row is a key: {N_RELEASED_LIBRARIES} libraries x "
                        f"{N_RELEASED_GENES} rows = "
                        f"{N_RELEASED_LIBRARIES * N_RELEASED_GENES} stored values. A "
                        "zero count is stored as 0, and the non-ORF rows are "
                        "stored under the names the release writes"
                    ),
                    "n_records": 0,
                    "items": [],
                }
            ],
        )
        with open(osp.join(self.preprocess_dir, "dropped_records.json"), "w") as handle:
            handle.write(drop_log.model_dump_json(indent=2))
        log.info("Wrote %d Dong2021 RNA-seq records to LMDB", idx)

    @staticmethod
    def _check_released_shape(counts: pd.DataFrame, totals: pd.DataFrame) -> None:
        """The released sheets still carry the rows, columns and labels pinned here."""
        if len(counts) != N_RELEASED_GENES:
            raise RuntimeError(
                f"'{COUNTS_SHEET}' holds {len(counts)} gene rows, not "
                f"{N_RELEASED_GENES}"
            )
        missing = [c for c in LIBRARY_COLUMNS if c not in counts.columns]
        if missing:
            raise RuntimeError(f"released library columns absent: {missing}")
        if counts[GENE_COLUMN].duplicated().any():
            raise RuntimeError(f"'{COUNTS_SHEET}' repeats a {GENE_COLUMN}")
        absent = [c for c in LIBRARY_COLUMNS if c not in totals.columns]
        if absent or MAPPED_READS_ROW not in totals.index:
            raise RuntimeError(
                f"'{TOTALS_SHEET}' lacks {MAPPED_READS_ROW!r} for {absent or 'all'}"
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
    root = osp.join(data_root, "data/torchcell/rnaseq_dong2021")
    dataset = RnaseqDong2021Dataset(root=root)
    print(f"len = {len(dataset)}")
    print(json.dumps(dataset[0]["experiment"], indent=2, default=str)[:2000])


if __name__ == "__main__":
    main()
