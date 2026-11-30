# torchcell/datasets/scerevisiae/crook2016
# [[torchcell.datasets.scerevisiae.crook2016]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/datasets/scerevisiae/crook2016
# Test file: tests/torchcell/datasets/scerevisiae/test_crook2016.py
"""Crook 2016 tunable-RNAi isobutanol / 1-butanol tolerance hits (11 cassette strains).

Crook, Sun, Morse, Schmitz & Alper 2016 (Appl Microbiol Biotechnol 100:10005-10018,
doi:10.1007/s00253-016-7791-2; PMID 27654654) screened four cDNA-derived dsRNA
knockdown libraries (two insert lengths x two promoters) in *S. cerevisiae* BY4741
co-expressing Dicer and Argonaute, selecting in rising isobutanol and 1-butanol. The
release of per-strain numbers is Tables 1-3: 11 knockdown cassettes, each with its
BLAST target map, insert size, promoter, measured growth rate (h^-1) and the percent
improvement over the control. Table S11 releases the insert SEQUENCE of all 11.

RECORD = one released table row as an ``EnvironmentResponseExperiment``:

- GENOTYPE, four kinds of perturbation, none of them resolved against a genome:
  * the knocked-down targets, one ``ReleasedIdentifierPerturbation`` per "Maps to"
    entry of the row with ``released_kind=ReleasedKind.rnai_knockdown`` (additive this
    build; SO:0000337 ``RNAi_reagent``). The released identifier is stored verbatim and
    is a gene symbol (``SSB1``), a chromosome coordinate range
    (``ChrIV:555646-555779``) or a repeat-family label (``Ty1 gag-pol (40 matches)``)
    exactly as the table writes it; ``strain_label`` is the row's own "Target name"
    (``Hsp70 KD (1)``), which is what keeps the 8 targets of one cassette together and
    apart from the 10 of the other;
  * the cassette itself as a ``GeneAdditionPerturbation`` (added DNA: a yeast cDNA
    fragment between convergent promoters), episomal for the 9 plasmid-borne cassettes
    and integrated at TRP1 for the second-round parent's ADH1 KD (3);
  * the RNAi machinery, Dicer + Ago2 from *S. castellii* on p415-GPD-Dicer-TEF-Ago2,
    present in every screened strain AND in the control, a constant background;
  * ``trp1::KanMX`` (host ``BY4741 Dtrp1``, Table S1/S4) for the 9 first-round rows;
    the two second-round rows replace it with the integrated ADH1 KD (3) cassette
    (host ``BY4741 trp1::adhkd3``, Table S4/S5) and carry that cassette's own target.
    Every released target carries its round's host verbatim in ``strain_id``
    (``BY4741 Δtrp1`` or ``BY4741 trp1::adhkd3``, Table S4's Host column).
- ENVIRONMENT: YSC-Trp-Leu (Table S4's growth medium for every cassette strain) as a
  typed ``dropout(SC, "L-tryptophan", "L-leucine")``, 30 C, plus the alcohol:
  9 g/L 1-butanol for Table 2, 10 g/L 1-butanol for Table 3, and for Table 1 a
  ``DoseBasis.fixed`` dose with NO value, because the paper never states the isobutanol
  concentration its Table 1 growth rates were measured at
  (see ``ISOBUTANOL_DOSE_STATEMENT``).
  ``aerobicity`` is a typed gap: the cultures were "incubated and sealed", and no
  oxygen regime is stated.
- PHENOTYPE: ``measurement_type=growth_rate``, ``assay_type=liquid_od_growth``,
  ``environment_response`` the released rate in h^-1, uncertainty the released +/-
  read CONSERVATIVELY as a ``standard_error`` (the tables state no kind; the figures of
  these strains state "standard error of the mean among three biological replicates"
  for Figs 4a/4c/6a-c and "standard deviation among three biological replicates" for
  Figs 4b/6d/7, and reading the number as an SE never divides it by sqrt(3)).
  ``n_samples=3``, ``sample_unit=biological_replicate`` (every tolerance figure legend
  says three biological replicates). ``screen_id`` is the table the row comes from.
  The reference is the control strain of the same round, whose growth rate the paper
  does NOT release (a typed gap on ``environment_response``).

COUNTS: 11 released rows (Table 1: 2, Table 2: 7, Table 3: 2) -> 11 stored records.
Nothing is dropped and nothing is deduplicated.

WHAT IS NOT A RECORD, deliberately and with its reason:

- the "% Improvement" column is a RATIO of the row's stored growth rate to a control
  growth rate the paper never releases, not a second measurement of the strain; it is
  kept verbatim in ``ReleasedRow.percent_improvement``, audited against the pinned PDF
  on every build, and reported in ``dropped_records.json`` rather than stored twice.
- every figure (growth curves, qPCR, library selections) is bar/line art with no
  released data matrix; digitizing it would invent values.
- the four PERCENTAGES the Results read off those figures (Hsp70 KD at 75 % in 9 g/L
  1-butanol and ADH1 KD at 39 % in 11 g/L isobutanol "after 1 day", Fig. S4; the
  integrated ADH1 KD (3) strain "by as much as 284 %" in 10 g/L 1-butanol, Fig. 6d;
  the ADH1 + ENO1/2 double knockdown at 347 % and 3100 %, Fig. 7b) are the same kind
  of number as the "% Improvement" column -- a ratio to a control growth (or a
  one-day OD) the paper never releases -- with no absolute value, no uncertainty and
  no stated replicate design of their own. Each is listed verbatim in
  ``FIGURE_RELATIVE_STATEMENTS`` and in ``dropped_records.json`` so the accounting
  names them, and none is turned into a record.
- the knockdown insert SEQUENCES of Table S11 are READ and CHECKED at build time (each
  of the 11 has exactly the length the row's "Size (bp)" column states, which is also
  what proves the cassette-to-row mapping), but they are not deposited as construct
  contigs here, so each ``GeneAdditionPerturbation`` carries ``placement=None`` with a
  typed gap naming the SI table that holds the bytes.

DATA SOURCE: the raw mirror ``$DATA_ROOT/torchcell-raw/crookIdentificationGeneKnockdown2016/``
holds the publisher PDF (``paper.pdf``), its MinerU OCR (``paper.md``) and the Springer
ESM (``si/ESM1.pdf``), each sha256-pinned here and in the mirror manifest. Tables 1-3
are read from the PDF's own text layer (pypdf) rather than from ``paper.md``, because
the OCR of Table 1 is shifted: it loses the 16.3 % cell of the Hsp70 KD (2) row and
merges neighbouring cells. Every stored row is asserted VERBATIM against that text
layer at build time.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import os.path as osp
import re
import shutil
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel
from pypdf import PdfReader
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
from torchcell.datamodels.media import SC, dropout
from torchcell.datamodels.schema import (
    AssayType,
    Concentration,
    ConcentrationUnit,
    DoseBasis,
    Environment,
    EnvironmentResponseExperiment,
    EnvironmentResponseExperimentReference,
    EnvironmentResponsePhenotype,
    Experiment,
    ExperimentReference,
    GeneAdditionPerturbation,
    Genotype,
    Localization,
    MeasurementType,
    Media,
    Publication,
    ReferenceGenome,
    ReleasedIdentifierPerturbation,
    ReleasedKind,
    SampleUnit,
    SmallMoleculePerturbation,
    Temperature,
    UncertaintyType,
)
from torchcell.datasets.dataset_registry import register_dataset
from torchcell.literature.manifest import (
    ROLE_PAPER_OCR,
    ROLE_PAPER_PDF,
    ROLE_SI_PDF,
    ArtifactRecord,
    Manifest,
    ProcessingRecord,
    RetrievalMethod,
    RetrievalRecord,
)
from torchcell.sequence.genome.registry import (
    SGD_S288C_R64,
    SGD_S288C_R64_GENBANK_ACCESSION,
)
from torchcell.verification.report import Provenance, VerificationReport
from torchcell.verification.sourced import (
    ProvenanceGap,
    ProvenanceGapReason,
    SourcedValue,
)

logging.basicConfig(level=logging.INFO)
log = logging.getLogger(__name__)

DOI = "10.1007/s00253-016-7791-2"
PMID = "27654654"

CITATION_KEY = "crookIdentificationGeneKnockdown2016"
RAW_DIR_REL = f"torchcell-raw/{CITATION_KEY}"

PDF_FILENAME = "paper.pdf"
PDF_REL = "paper.pdf"
PDF_SHA256 = "5d7bf217323413ec11352bb015a26f0f63cf93a744f54557013e3222e3ba3e04"
PDF_URL = "https://link.springer.com/content/pdf/10.1007/s00253-016-7791-2.pdf"
PAPER_MD = "paper.md"
PAPER_MD_REL = "paper.md"
PAPER_MD_SHA256 = "c0c7ffb3e19a070008f662386fa43cce122c84fdc4a6c66cef3f6a748e5e0119"
ESM_FILENAME = "ESM1.pdf"
ESM_REL = "si/ESM1.pdf"
ESM_SHA256 = "99975d61696b6ee0c33e49c12c13a8fe51347996f60986112fd63bba8815f396"
ESM_URL = (
    "https://static-content.springer.com/esm/art%3A10.1007%2Fs00253-016-7791-2/"
    "MediaObjects/253_2016_7791_MOESM1_ESM.pdf"
)
RETRIEVED_AT = "2026-11-30"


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


def _si(value: Any, quote: str, *, page: str, note: str | None = None) -> SourcedValue:
    """Bind a value to a verbatim quote in the sha256-pinned Springer ESM PDF."""
    return SourcedValue(
        value=value,
        quote=quote,
        note=note,
        provenance=Provenance(
            source_uri=ESM_REL,
            citation_key=CITATION_KEY,
            sha256=ESM_SHA256,
            method="pypdf text layer of the Springer electronic supplementary material",
            page=page,
        ),
    )


# --------------------------------------------------------------------------- #
# Sourced values: the medium, the culture, the replicate design, the machinery
# --------------------------------------------------------------------------- #
MEDIUM_RECIPE = _paper(
    "YSC (6.7 g/L yeast nitrogen base, 20 g/L glucose, CSM)",
    "Yeast strains were cultivated on a yeast synthetic complete (YSC) medium "
    "containing $6 . 7 \\ \\mathrm { g }$ of yeast nitrogen base (Difco)/L, $2 0 \\ "
    "\\mathrm { g }$ glucose/L, and a mixture of appropriate nucleotides and amino "
    "acids (CSM, MP Biomedicals, Solon, OH).",
    page="Materials and methods, 'Media and strain propagation'",
)
MEDIUM_SELECTION = _si(
    "YSC-Trp-Leu",
    "YSC-Trp- Leu",
    page="Table S4, 'Strains generated through plasmid transformation', Growth Medium "
    "column (strains 13-20, 22-29, 34-37)",
    note="every strain that carries a knockdown cassette (p414, TRP1) plus the RNAi "
    "machinery (p415, LEU2) is grown in YSC minus tryptophan and leucine; the two "
    "drop-outs are the plasmid selections, so the medium is SC with those two removed",
)
TEMPERATURE_C = _paper(
    30.0,
    "Cultures were incubated and sealed at $3 0 ~ ^ { \\circ } \\mathrm { C }$ on a "
    "rotary drum, and optical density was measured each day.",
    page="Materials and methods, 'Measurement of tolerance'",
)
N_REPLICATES = _paper(
    3,
    "error bars represent standard error of the mean among three biological replicates",
    page="Fig. 4 legend (also Fig. 6 and Fig. 7 legends)",
    note="every tolerance figure of these strains states three biological replicates, "
    "whether its bars are SEM (Figs 4a, 4c, 6a-c) or SD (Figs 4b, 6d, 7)",
)
UNCERTAINTY_KIND = _paper(
    "standard_error",
    "For a and c, error bars represent standard error of the mean among three "
    "biological replicates, while for b, error bars represent standard deviation among "
    "three biological replicates",
    page="Fig. 4 legend",
    note="Tables 1-3 state no kind for their '+/-'. The panels that show these strains "
    "state both kinds across the paper, so the conservative reading is taken: a number "
    "read as a standard error is used as-is, where reading it as a sample SD would "
    "divide it by sqrt(3) and understate the uncertainty",
)
MACHINERY_ORGANISM = _paper(
    "Saccharomyces castellii",
    "encoding Dicer and Argonaute from S. castelli",
    page="Fig. 1 legend",
    note="the paper spells the species 'S. castelli'; the species is Saccharomyces "
    "castellii (now Naumovozyma castellii)",
)
MACHINERY_PLASMID = _paper(
    "p415-GPD-Dicer-TEF-Ago2",
    "we transformed the four yeast cDNA-derived knockdown libraries into S. cerevisiae "
    "BY4741 co-expressing the RNAi machinery on a centromeric plasmid",
    page="Results, 'Knockdown of Hsp70 heat shock proteins improves isobutanol "
    "tolerance'; Table S2",
)
HOST_FIRST_ROUND = _si(
    "BY4741 Δtrp1",
    "BY4741 Δtrp1",
    page="Table S4 (Host column, strains 13-20 and 22-29); Table S1 gives the genotype "
    "'MATa; his3∆1; leu2∆0; met15∆0; ura3∆0; trp1::KanMX'",
)
HOST_SECOND_ROUND = _si(
    "BY4741 trp1::adhkd3",
    "BY4741 trp1::adhkd3",
    page="Table S4 (Host column, strains 34-37); Table S5 gives its construction from "
    "BY4741 with the 'ADHKD insertion cassette'",
)
CASSETTE_SOURCE = _paper(
    "Saccharomyces cerevisiae",
    "This purified, double-stranded, full-length cDNA was then sheared using a Covaris "
    "sonicator to an average length of 200 or 400 bp",
    page="Materials and methods, 'Construction of gene downregulation libraries'",
    note="each cassette insert is a fragment of the S. cerevisiae transcriptome (the "
    "RNA of the quote's first sentence is 'extracted from yeast growing in YPD'), so "
    "the added DNA is native rather than heterologous and its source organism is the "
    "host species itself",
)
MACHINERY_REPLICON = _paper(
    "centromeric plasmid",
    "co-expressing the RNAi machinery on a centromeric plasmid",
    page="Results, 'Knockdown of Hsp70 heat shock proteins improves isobutanol "
    "tolerance'",
)
CASSETTE_REPLICON = _paper(
    "centromeric plasmid",
    "we moved the intron-containing, dual promoter construct from an episomal to a "
    "centromeric plasmid, keeping all other features of the RNAi system the same",
    page="Results, 'Decreasing dsRNA cassette copy number increases downregulation'",
    note="the four screened libraries are that low-copy design, blunt-ligated 'into one "
    "of two intron-containing dsRNA expression vectors under the control of either a "
    "strong (pTDH3) or moderate (pCYC1) promoter' (the p414-CYC/GPD-rad9-MCS-rad9'-TEF' "
    "backbones of Table S2); the paper calls the screened construct 'our low-copy RNAi "
    "cassette'",
)
BUTANOL_9G_L = _paper(
    9.0,
    "We then transformed these insert-containing plasmids into a fresh strain of yeast "
    "to confirm increases to tolerance in $9 \\ \\mathrm { g / L }$ 1-butanol.",
    page="Results, 'Identification of knockdowns conferring increased 1-butanol "
    "tolerance'",
    note="the same section reports Table 2's own percentages at this dose ('improved "
    "growth rate 22 % in the presence of 9 g/L 1-butanol' for the RPS6B KD row, whose "
    "Table 2 cell is 22.0)",
)
BUTANOL_10G_L = _paper(
    10.0,
    "we identified two targets, VMA1 (ATPase involved in the acidification of yeast "
    "vacuoles) and ENO1/2 (homologous enzymes which convert 2- phosphoglycerate to "
    "phosphoenolpyruvate during glycolysis), which improve growth rate in $1 0 ~ "
    "\\mathrm { g / L }$ 1-butanol upon knockdown from their ADH KD-integrated parent "
    "(Table 3, Fig. 7a, Table S11)",
    page="Results, 'ENO1/2 knockdown improves 1-butanol tolerance during ADH knockdown'",
)

#: Where the loader looked before declaring Table 1's isobutanol dose unstated.
_ISOBUTANOL_DOSE_LOOKED_IN = Provenance(
    source_uri=PAPER_MD,
    citation_key=CITATION_KEY,
    sha256=PAPER_MD_SHA256,
    method="MinerU OCR of the publisher PDF (torchcell-library mirror)",
    page="Table 1 and its surrounding Results section; Fig. 4 legend; Fig. S4 legend; "
    "Materials and methods, 'Measurement of tolerance'",
)
_ISOBUTANOL_DOSE_NOTE = (
    "Table 1 states no isobutanol concentration for its 'Growth rate (h-1)' column, and "
    "the concentrations the text does state for these two strains do not identify it: "
    "the paper reports 'Hsp70 KD (1) conferring a 47 % higher growth rate in 11 g/L "
    "isobutanol (Fig. 4a)' and 'by up to 64 % in 12 g/L isobutanol', while Table 1's own "
    "cell for that strain is 33.8 %. The dose is therefore a fixed but unreported one, "
    "not 11 g/L and not 12 g/L, and is left as DoseBasis.fixed with no value rather than "
    "guessed. Tables 2 and 3 are not affected: the Results state 9 g/L and 10 g/L "
    "1-butanol for them and the stated percentages match those tables' cells."
)


#: What Table 1's dose statement IS, in the schema's own vocabulary: a fixed dose
#: whose value the primary never reports. ``Concentration`` carries no
#: ``provenance_gaps`` (it is a plain value object in 36 served closures), and
#: ``DoseBasis.fixed`` is the member written for exactly this case -- "an explicit
#: fixed dose" whose "molar value is not released" -- so the absence is typed by the
#: basis rather than by a gap object, and the reason and the search are recorded here
#: and in the build's ``dropped_records.json``.
ISOBUTANOL_DOSE_STATEMENT: dict[str, str] = {
    "basis": DoseBasis.fixed.value,
    "reason": ProvenanceGapReason.not_reported_by_primary.value,
    "looked_in": str(_ISOBUTANOL_DOSE_LOOKED_IN.page),
    "note": _ISOBUTANOL_DOSE_NOTE,
}

#: Every percentage the Results read off a figure for a strain of Tables 1-3, verbatim.
#: Each is a ratio to a control growth (or one-day OD) the paper never releases, with no
#: absolute value of its own, so none becomes a record; the ledger names all four so the
#: accounting covers the whole article and not only its tables.
FIGURE_RELATIVE_STATEMENTS: list[dict[str, str]] = [
    {
        "figure": "Fig. S4A and S4B",
        "quote": (
            "We indeed found that Hsp70 knockdown improves growth by $75 \\%$ after 1 "
            "day in $9 ~ \\mathrm { g / L }$ 1 - butanol (Fig. S4A) and that $A D H I$ "
            "knockdown improves growth by $39 \\%$ after 1 day in $1 1 \\ \\mathrm { "
            "\\ g / L }$ isobutanol (Fig. S4B)"
        ),
        "source_uri": PAPER_MD,
        "sha256": PAPER_MD_SHA256,
        "page": "Results, 'Hsp70 and ADH knockdowns confer increased tolerance to both "
        "isobutanol and 1-butanol'",
        "reason": "a one-day OD improvement over an unreleased control, read off Fig. "
        "S4; no growth rate, no uncertainty and no replicate design of its own",
    },
    {
        "figure": "Fig. 6d",
        "quote": (
            "The resulting strain improved growth rate on $1 0 ~ \\mathrm { g / L }$ "
            "1-butanol by as much as $284 \\%$ ."
        ),
        "source_uri": PAPER_MD,
        "sha256": PAPER_MD_SHA256,
        "page": "Results, 'Genomic integration of ADH knockdown cassette improves "
        "1-butanol tolerance'",
        "reason": "'as much as' over the 8-12 g/L series of Fig. 6d, relative to an "
        "unreleased plasmid-borne control; no absolute rate is released",
    },
    {
        "figure": "Fig. 7b",
        "quote": (
            "proves growth rate over 347 % relative to plasmid- encoded ADH knockdown "
            "and by 3100 % relative to a strain expressing the RNAi machinery alone "
            "(Fig. 7b)"
        ),
        "source_uri": PDF_FILENAME,
        "sha256": PDF_SHA256,
        "page": "Results, 'ENO1/2 knockdown improves 1-butanol tolerance in wild-type "
        "yeast' (pypdf text layer of the publisher PDF)",
        "reason": "two ratios to unreleased controls for the ADH1 + ENO1/2 double "
        "knockdown; quoted from the PDF text layer because the MinerU OCR of paper.md "
        "drops a digit there ('over $34 \\%$'), which is why Tables 1-3 are read from "
        "the PDF layer and not from the OCR",
    },
]


def aerobicity_gap() -> ProvenanceGap:
    """The typed absence of an oxygen regime: the cultures are 'sealed', not classified."""
    return ProvenanceGap(
        field="aerobicity",
        reason=ProvenanceGapReason.not_reported_by_primary,
        looked_in=Provenance(
            source_uri=PAPER_MD,
            citation_key=CITATION_KEY,
            sha256=PAPER_MD_SHA256,
            method="MinerU OCR of the publisher PDF (torchcell-library mirror)",
            page="Materials and methods, 'Measurement of tolerance' and 'Screening for "
            "improved tolerance'",
        ),
        note="'Cultures were incubated and sealed at 30 C on a rotary drum' states a "
        "sealed vessel, which is neither of the four typed oxygen regimes; no aeration, "
        "headspace or anaerobic handling is described, so the regime is not guessed",
    )


def _placement_gap() -> ProvenanceGap:
    """The typed absence of a deposited construct contig for a cassette."""
    return ProvenanceGap(
        field="placement",
        reason=ProvenanceGapReason.not_released_by_primary,
        looked_in=Provenance(
            source_uri=ESM_REL,
            citation_key=CITATION_KEY,
            sha256=ESM_SHA256,
            method="pypdf text layer of the Springer electronic supplementary material",
            page="Tables S2, S6, S7, S8 (plasmid and fragment names) and Table S11 "
            "(cassette insert sequences)",
        ),
        note="Table S11 releases each cassette's insert sequence as text in the SI PDF "
        "(read and length-checked against the row's 'Size (bp)' cell on every build), "
        "but no construct contig is deposited: the vector backbones "
        "(p414-CYC/GPD-rad9-MCS-rad9'-TEF') are cited to Lee et al. 2016 and no map or "
        "accession is released, so there are no whole-construct bytes to point at",
    )


# --------------------------------------------------------------------------- #
# The medium
# --------------------------------------------------------------------------- #
CROOK_YSC_TRP_LEU: Media = dropout(
    SC,
    "L-tryptophan",
    "L-leucine",
    name="YSC-Trp-Leu (yeast synthetic complete minus tryptophan and leucine; "
    "TRP1 cassette plasmid + LEU2 RNAi-machinery plasmid selection)",
    provenance=[MEDIUM_RECIPE, MEDIUM_SELECTION],
)
"""Crook 2016's selective medium for every cassette strain: library ``SC`` minus the two
amino acids Table S4's ``YSC-Trp-Leu`` drops. Loader-local, as ``media.py`` is a value
surface of the served graph."""


# --------------------------------------------------------------------------- #
# The released rows (Tables 1-3), each with the verbatim run that audits it
# --------------------------------------------------------------------------- #
class ReleasedTarget(BaseModel):
    """One "Maps to" entry of a released row: what the cassette's insert aligns to."""

    maps_to: str
    match_length: str
    e_value: str
    annotation: str


class ReleasedRow(BaseModel):
    """One row of Crook 2016 Table 1, 2 or 3: a cassette and its measured growth rate."""

    table: str
    target_name: str
    sequence_name: str
    targets: list[ReleasedTarget]
    size_bp: int
    promoter: str
    growth_rate: float
    uncertainty: float
    percent_improvement: float
    audit: str


def _t(
    maps_to: str, match_length: str, e_value: str, annotation: str
) -> ReleasedTarget:
    return ReleasedTarget(
        maps_to=maps_to,
        match_length=match_length,
        e_value=e_value,
        annotation=annotation,
    )


_CHAPERONE = "Ribosome-associated molecular chaperone"
_VACUOLAR = "Involved in the folding and vacuolar import of proteins"
_NUCLEAR = "Involved in the folding and nuclear import of proteins"
_TRANSLOCASE = "Motor component of mitochondrial translocase"
_ER_IMPORT = "Involved in endoplasmic reticulum protein import"
_STRESS = "Involved in stress response and membrane targeting"
_ECM10 = "Plays a role in mitochondrial protein translocation"
_ADH = "Alcohol dehydrogenase"

#: Table 1 (isobutanol, first round), 2 rows.
TABLE_1_ROWS: list[ReleasedRow] = [
    ReleasedRow(
        table="Table 1",
        target_name="Hsp70 KD (1)",
        sequence_name="Hsp70KD 1",
        targets=[
            _t("SSB1", "96/96", "5e-44", _CHAPERONE),
            _t("SSB2", "94/96", "3e-41", _CHAPERONE),
            _t("SSA2", "84/95", "3e-28", _VACUOLAR),
            _t("SSA1", "84/95", "3e-28", _NUCLEAR),
            _t("SSC1", "76/95", "2e-17", _TRANSLOCASE),
            _t("KAR2", "76/95", "2e-17", _ER_IMPORT),
            _t("SSA3", "74/95", "1e-14", _STRESS),
            _t("ECM10", "69/95", "4e-8", _ECM10),
        ],
        size_bp=104,
        promoter="pTDH3",
        growth_rate=0.103,
        uncertainty=0.008,
        percent_improvement=33.8,
        audit=(
            "Hsp70 KD (1) SSB1 96/96 5e-44 Ribosome-associated molecular chaperone 104 "
            "pTDH3 0.103 ± 0.008 33.8 SSB2 94/96 3e-41 Ribosome-associated molecular "
            "chaperone SSA2 84/95 3e-28 Involved in the folding and vacuolar import of "
            "proteins SSA1 84/95 3e-28 Involved in the folding and nuclear import of "
            "proteins SSC1 76/95 2e-17 Motor component of mitochondrial translocase "
            "KAR2 76/95 2e-17 Involved in endoplasmic reticulum protein import SSA3 "
            "74/95 1e-14 Involved in stress response and membrane targeting ECM10 69/95 "
            "4e-8 Plays a role in mitochondrial protein translocation"
        ),
    ),
    ReleasedRow(
        table="Table 1",
        target_name="Hsp70 KD (2)",
        sequence_name="Hsp70KD 2",
        targets=[
            _t("SSB1", "217/217", "1e-109", _CHAPERONE),
            _t("SSB2", "217/217", "1e-109", _CHAPERONE),
            _t("SSA2", "156/217", "1e-26", _VACUOLAR),
            _t("SSA1", "155/217", "1e-25", _NUCLEAR),
            _t("SSA3", "156/218", "6e-24", _STRESS),
            _t("SSC1", "89/116", "6e-18", _TRANSLOCASE),
            _t("SSA4", "77/101", "4e-14", _STRESS),
            _t("KAR2", "77/104", "2e-11", _ER_IMPORT),
            _t("ECM10", "99/142", "2e-10", _ECM10),
            _t("SSQ1", "73/105", "2e-5", "Mitochondrial chaperone"),
        ],
        size_bp=256,
        promoter="pTDH3",
        growth_rate=0.089,
        uncertainty=0.007,
        percent_improvement=16.3,
        audit=(
            "Hsp70 KD (2) SSB1 217/217 1e- 109 Ribosome-associated molecular chaperone "
            "256 pTDH3 0.089 ± 0.007 16.3 SSB2 217/217 1e- 109 Ribosome-associated "
            "molecular chaperone SSA2 156/217 1e-26 Involved in the folding and "
            "vacuolar import of proteins SSA1 155/217 1e-25 Involved in the folding and "
            "nuclear import of proteins SSA3 156/218 6e-24 Involved in stress response "
            "and membrane targeting SSC1 89/116 6e-18 Motor component of mitochondrial "
            "translocase SSA4 77/101 4e-14 Involved in stress response and membrane "
            "targeting KAR2 77/104 2e-11 Involved in endoplasmic reticulum protein "
            "import ECM10 99/142 2e-10 Plays a role in mitochondrial protein "
            "translocation SSQ1 73/105 2e-5 Mitochondrial chaperone"
        ),
    ),
]

#: Table 2 (1-butanol, first round), 7 rows.
TABLE_2_ROWS: list[ReleasedRow] = [
    ReleasedRow(
        table="Table 2",
        target_name="ADE5,7 KD",
        sequence_name="ADE5,7K D",
        targets=[_t("ADE5,7", "403/403", "0", "Purine biosynthesis pathway")],
        size_bp=403,
        promoter="pTDH3",
        growth_rate=0.046,
        uncertainty=0.004,
        percent_improvement=23.1,
        audit=(
            "ADE5,7 KD ADE5,7 403/403 0 Purine biosynthesis pathway 403 pTDH3 0.046 ± "
            "0.004 23.1"
        ),
    ),
    ReleasedRow(
        table="Table 2",
        target_name="TPI1 KD",
        sequence_name="TPI1KD",
        targets=[
            _t(
                "ChrIV:555646–555779",
                "133/134",
                "3e-63",
                "CDS and 3′ UTR of triose phosphate isomerase TPI1",
            )
        ],
        size_bp=180,
        promoter="pTDH3",
        growth_rate=0.046,
        uncertainty=0.004,
        percent_improvement=25.0,
        audit=(
            "TPI1 KD ChrIV:555646 – 555779 133/134 3e-63 CDS and 3′ UTR of triose "
            "phosphate isomerase TPI1 180 pTDH3 0.046 ± 0.004 25.0"
        ),
    ),
    ReleasedRow(
        table="Table 2",
        target_name="ADH KD (1)",
        sequence_name="ADHKD1",
        targets=[
            _t(
                "ChrXV:159449–159616",
                "161/168",
                "5e-74",
                "CDS and 3′ UTR of ADH1, also small CDS of MHF1",
            ),
            _t("ChrXIII:873262–873359", "86/98", "2e-27", "CDS and 3′ UTR of ADH2"),
            _t("ADH5", "57/67", "3e-14", _ADH),
            _t("ADH3", "41/52", "4e-5", _ADH),
        ],
        size_bp=212,
        promoter="pTDH3",
        growth_rate=0.063,
        uncertainty=0.001,
        percent_improvement=68.8,
        audit=(
            "ADH KD (1) ChrXV:159449– 159616 161/168 5e-74 CDS and 3′ UTR of ADH1, also "
            "small CDS of MHF1 212 pTDH3 0.063 ± 0.001 68.8 ChrXIII:873262– 873359 "
            "86/98 2e-27 CDS and 3′ UTR of ADH2 ADH5 57/67 3e-14 Alcohol dehydrogenase "
            "ADH3 41/52 4e-5 Alcohol dehydrogenase"
        ),
    ),
    ReleasedRow(
        table="Table 2",
        target_name="RPS6B KD",
        sequence_name="RPS6BK D",
        targets=[
            _t("ChrII:591628–591690", "63/63", "5e-26", "22 bp downstream of RPS6B"),
            _t("ChrXVI:909696–909729", "31/34", "7e-5", "5 bp downstream of PZF1"),
        ],
        size_bp=112,
        promoter="pTDH3",
        growth_rate=0.045,
        uncertainty=0.001,
        percent_improvement=22.0,
        audit=(
            "RPS6B KD ChrII:591628 – 591690 63/63 5e-26 22 bp downstream of RPS6B 112 "
            "pTDH3 0.045 ± 0.001 22.0 ChrXVI:909696– 909729 31/34 7e-5 5 bp downstream "
            "of PZF1"
        ),
    ),
    ReleasedRow(
        table="Table 2",
        target_name="ADH KD (2)",
        sequence_name="ADHKD2",
        targets=[
            _t("ADH1", "217/217", "3e-109", _ADH),
            _t("ADH2", "209/215", "4e-100", _ADH),
            _t("ADH3", "171/215", "2e-48", "Mitochondrial alcohol dehydrogenase"),
            _t("ADH5", "162/202", "7e-47", _ADH),
        ],
        size_bp=218,
        promoter="pCYC1",
        growth_rate=0.044,
        uncertainty=0.004,
        percent_improvement=19.2,
        audit=(
            "ADH KD (2) ADH1 217/217 3e-109 Alcohol dehydrogenase 218 pCYC1 0.044 ± "
            "0.004 19.2 ADH2 209/215 4e-100 Alcohol dehydrogenase ADH3 171/215 2e-48 "
            "Mitochondrial alcohol dehydrogenase ADH5 162/202 7e-47 Alcohol "
            "dehydrogenase"
        ),
    ),
    ReleasedRow(
        table="Table 2",
        target_name="ADH1 KD (3)",
        sequence_name="ADH1KD 3",
        targets=[
            _t(
                "ChrXV:159449–159532",
                "82/84",
                "7e-35",
                "15 bp downstream of ADH1 and 3 bp downstream of MHF1",
            )
        ],
        size_bp=90,
        promoter="pCYC1",
        growth_rate=0.047,
        uncertainty=0.001,
        percent_improvement=26.5,
        audit=(
            "ADH1 KD (3) ChrXV:159449– 159532 82/84 7e-35 15 bp downstream of ADH1 and "
            "3 bp downstream of MHF1 90 pCYC1 0.047 ± 0.001 26.5"
        ),
    ),
    ReleasedRow(
        table="Table 2",
        target_name="Ty1 gag-pol KD",
        sequence_name="Ty1KD",
        targets=[
            _t(
                "Ty1 gag-pol (40 matches)",
                "(231/231)-(50/51)",
                "4e-114 to 2e-16",
                "Retrotransposon",
            )
        ],
        size_bp=231,
        promoter="pCYC1",
        growth_rate=0.049,
        uncertainty=0.003,
        percent_improvement=33.2,
        audit=(
            "Ty1 gag- pol KD Ty1 gag-pol (40 matches) (231/231)- (50/51) 4e-114 to "
            "2e-16 Retrotransposon 231 pCYC1 0.049 ± 0.003 33.2"
        ),
    ),
]

#: Table 3 (1-butanol, second round, from the ADH1 KD (3)-integrated parent), 2 rows.
TABLE_3_ROWS: list[ReleasedRow] = [
    ReleasedRow(
        table="Table 3",
        target_name="VMA1 KD",
        sequence_name="VMA1KD",
        targets=[
            _t("ChrIV:130188–130238", "50/51", "3e-18", "110 bp downstream of VMA1")
        ],
        size_bp=64,
        promoter="pTDH3",
        growth_rate=0.075,
        uncertainty=0.014,
        percent_improvement=18.6,
        audit=(
            "VMA1 KD ChrIV:130188 – 130238 50/51 3e-18 110 bp downstream of VMA1 64 "
            "pTDH3 0.075 ± 0.014 18.6"
        ),
    ),
    ReleasedRow(
        table="Table 3",
        target_name="ENO1/2 KD",
        sequence_name="ENO1/2K D",
        targets=[
            _t("ENO2", "137/139", "2e-64", "Enolase II, a phosphopyruvate hydratase"),
            _t("ENO1", "131/139", "3e-56", "Enolase I, a phosphopyruvate hydratase"),
        ],
        size_bp=163,
        promoter="pTDH3",
        growth_rate=0.081,
        uncertainty=0.017,
        percent_improvement=28.6,
        audit=(
            "ENO1/2 KD ENO2 137/139 2e-64 Enolase II, a phosphopyruvate hydratase 163 "
            "pTDH3 0.081 ± 0.017 28.6 ENO1 131/139 3e-56 Enolase I, a phosphopyruvate "
            "hydratase"
        ),
    ),
]

RELEASED_ROWS: list[ReleasedRow] = [*TABLE_1_ROWS, *TABLE_2_ROWS, *TABLE_3_ROWS]

#: The second-round parent's integrated cassette: ADH1 KD (3), the Table 2 row.
PARENT_ROW: ReleasedRow = next(
    row for row in TABLE_2_ROWS if row.target_name == "ADH1 KD (3)"
)

#: Table S11's cassette names, in the order the SI prints them (the parse keys).
SEQUENCE_NAMES: list[str] = [
    "Hsp70KD 1",
    "Hsp70KD 2",
    "ADHKD2",
    "ADH1KD 3",
    "Ty1KD",
    "ADE5,7K D",
    "TPI1KD",
    "ADHKD1",
    "RPS6BK D",
    "VMA1KD",
    "ENO1/2K D",
]

UNITS = (
    "specific growth rate in h^-1 of the knockdown strain in the stated alcohol, the "
    "'Growth rate (h-1)' column of Crook 2016 Table 1 (isobutanol), Table 2 (9 g/L "
    "1-butanol) or Table 3 (10 g/L 1-butanol)"
)


# --------------------------------------------------------------------------- #
# Build-time audits against the pinned PDFs
# --------------------------------------------------------------------------- #
def normalized_pdf_text(path: str | Path) -> str:
    """Whitespace-normalized text layer of a PDF (pypdf), the audit surface."""
    reader = PdfReader(str(path))
    return re.sub(
        r"\s+", " ", "\n".join(page.extract_text() or "" for page in reader.pages)
    )


def audit_released_rows(paper_text: str) -> None:
    """Assert every stored row appears VERBATIM in the article PDF's own text layer.

    The values are a literal in this module, so the build re-derives nothing; this check
    is what makes the literal auditable instead of merely transcribed. A row that no
    longer matches means the pinned bytes or the extractor changed under us, and the
    build raises rather than ingesting a value nobody can trace.
    """
    missing = [row.target_name for row in RELEASED_ROWS if row.audit not in paper_text]
    if missing:
        raise RuntimeError(
            f"{len(missing)} released rows are not present verbatim in {PDF_FILENAME}: "
            f"{missing}"
        )


def read_cassette_sequences(si_text: str) -> dict[str, str]:
    """The 11 Table S11 knockdown-cassette insert sequences, by their SI name.

    The table prints ``Name`` then ``Sequence`` wrapped over several lines, so each
    cassette's sequence is every IUPAC character between its name and the next name.
    """
    start = si_text.find("Table S11")
    if start < 0:
        raise RuntimeError("Table S11 is not present in the SI text layer")
    end = si_text.find("References", start)
    table = si_text[start : end if end > 0 else len(si_text)]
    positions = sorted((table.find(name), name) for name in SEQUENCE_NAMES)
    if positions[0][0] < 0:
        raise RuntimeError(
            f"Table S11 does not name {[n for p, n in positions if p < 0]}"
        )
    sequences: dict[str, str] = {}
    for index, (position, name) in enumerate(positions):
        stop = positions[index + 1][0] if index + 1 < len(positions) else len(table)
        body = table[position + len(name) : stop]
        sequences[name] = re.sub(r"[^ACGTN]", "", body)
    return sequences


def audit_cassette_sequences(si_text: str) -> dict[str, str]:
    """Read Table S11 and assert each insert is exactly its row's 'Size (bp)' long.

    The length agreement is what proves the cassette-to-row mapping (a cassette named
    ``ADHKD1`` in the SI against the ``ADH KD (1)`` row of Table 2): all 11 agree, and a
    disagreement raises instead of being stored under the wrong row.
    """
    sequences = read_cassette_sequences(si_text)
    wrong = [
        (row.target_name, row.size_bp, len(sequences[row.sequence_name]))
        for row in RELEASED_ROWS
        if len(sequences[row.sequence_name]) != row.size_bp
    ]
    if wrong:
        raise RuntimeError(
            f"Table S11 insert lengths disagree with the 'Size (bp)' column: {wrong}"
        )
    return sequences


# --------------------------------------------------------------------------- #
# Raw mirror
# --------------------------------------------------------------------------- #
def _data_root() -> str:
    """``DATA_ROOT`` from the environment (the mirror + build tree live under it)."""
    return os.environ["DATA_ROOT"]


def raw_mirror_dir(data_root: str | None = None) -> Path:
    """``$DATA_ROOT/torchcell-raw/crookIdentificationGeneKnockdown2016``."""
    return Path(data_root or _data_root()) / RAW_DIR_REL


def _sha256(path: str | Path) -> str:
    """Streaming sha256 of a file."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def deposit_raw_mirror(
    *,
    pdf_path: str | Path,
    paper_md_path: str | Path,
    retrieved_at: str = RETRIEVED_AT,
    data_root: str | None = None,
) -> Path:
    """Add the article PDF and its OCR to the mirror beside the Springer ESM.

    Idempotent by sha256: a file already present with the pinned digest is kept, one
    present with another digest is refused. ``si/ESM1.pdf`` is deposited by
    ``experiments/database/scripts/crook2016_mirror_si.py`` and its retrieval record is
    carried over verbatim, so the rewritten manifest never loses the ESM's provenance.
    """
    root = raw_mirror_dir(data_root)
    deposits = (
        (pdf_path, PDF_REL, PDF_SHA256),
        (paper_md_path, PAPER_MD_REL, PAPER_MD_SHA256),
    )
    for source, _, expected in deposits:
        verify_sha256(source, expected)
    esm = root / ESM_REL
    if not esm.exists():
        raise RuntimeError(f"the Springer ESM is missing from the mirror: {esm}")
    if _sha256(esm) != ESM_SHA256:
        raise RuntimeError(f"{esm} is present with a different sha256; refusing")
    for source, relpath, expected in deposits:
        dest = root / relpath
        if dest.exists():
            if _sha256(dest) != expected:
                raise RuntimeError(f"{dest} exists with a different sha256; refusing")
        else:
            shutil.copy2(source, dest)
    files = [
        ArtifactRecord(
            path=PDF_REL,
            role=ROLE_PAPER_PDF,
            bytes=(root / PDF_REL).stat().st_size,
            sha256=PDF_SHA256,
            source=PDF_URL,
            retrieval=RetrievalRecord(
                method=RetrievalMethod.zotero_attachment,
                source_url=PDF_URL,
                retriever="torchcell.literature.capture (Zotero attachment mirror)",
                params={"citation_key": CITATION_KEY, "zotero_item_key": "DSF2649W"},
                sha256=PDF_SHA256,
                retrieved_at=retrieved_at,
            ),
        ),
        ArtifactRecord(
            path=PAPER_MD_REL,
            role=ROLE_PAPER_OCR,
            bytes=(root / PAPER_MD_REL).stat().st_size,
            sha256=PAPER_MD_SHA256,
            source="mineru-ocr",
            processing=ProcessingRecord(
                processor="torchcell.literature.ocr.ocr_pdf",
                tool="mineru",
                version="unrecorded",
                params={
                    "note": "the OCR run of 2026-11-30 recorded no tool version in "
                    "paper_ocr_provenance.json; the artifact is sha256-pinned and the "
                    "version is NOT fabricated here"
                },
                input_sha256=[PDF_SHA256],
            ),
        ),
        ArtifactRecord(
            path=ESM_REL,
            role=ROLE_SI_PDF,
            bytes=esm.stat().st_size,
            sha256=ESM_SHA256,
            source=ESM_URL,
            retrieval=RetrievalRecord(
                method=RetrievalMethod.springer_esm,
                source_url=ESM_URL,
                retriever="torchcell.literature.retrieve.springer_esm",
                params={"url": ESM_URL},
                sha256=ESM_SHA256,
                retrieved_at=RETRIEVED_AT,
            ),
        ),
    ]
    manifest = Manifest(
        citation_key=CITATION_KEY,
        doi=DOI,
        title=(
            "Identification of gene knockdown targets conferring enhanced isobutanol "
            "and 1-butanol tolerance to Saccharomyces cerevisiae using a tunable RNAi "
            "screening approach"
        ),
        library_id="6582362",
        zotero_item_key="DSF2649W",
        files=files,
        si_data_sources=[ESM_URL],
        si_expected=[
            "si/ESM1.pdf -- the single Springer ESM (Figs S1-S5, Tables S1-S11); the "
            "per-record numbers are in the ARTICLE's Tables 1-3, and Table S11 of this "
            "file holds the 11 cassette insert sequences"
        ],
        provenance_complete=False,
        created_at=datetime.now(UTC).isoformat(),
    )
    (root / "manifest.json").write_text(manifest.model_dump_json(indent=2))
    return root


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
    """The build's retention accounting (no rule drops a Crook record)."""

    dataset: str
    source_records: int
    kept_records: int
    dropped_records: int
    rules: list[dict[str, Any]]


# --------------------------------------------------------------------------- #
# Genotype pieces
# --------------------------------------------------------------------------- #
def rnai_machinery() -> list[GeneAdditionPerturbation]:
    """Dicer + Ago2 on p415-GPD-Dicer-TEF-Ago2: the constant background of every strain."""
    return [
        GeneAdditionPerturbation(
            systematic_gene_name=name,
            gene_namespace="scerevisiae_s288c_sgd_systematic",
            perturbed_gene_name=name,
            source_organism=MACHINERY_ORGANISM.value,
            is_heterologous=True,
            localization=Localization.episomal_replicon,
            replicon_statement=MACHINERY_REPLICON.value,
            construct_name=MACHINERY_PLASMID.value,
            placement=None,
            provenance_gaps=[_placement_gap()],
        )
        for name in ("Dicer", "Ago2")
    ]


def trp1_deletion() -> ReleasedIdentifierPerturbation:
    """``trp1::KanMX`` of the first-round host BY4741 Dtrp1 (Tables S1 and S4)."""
    return ReleasedIdentifierPerturbation(
        systematic_gene_name="trp1",
        gene_namespace="scerevisiae_s288c_sgd_systematic",
        perturbed_gene_name="trp1",
        identifier_kind="strain genotype entry of Table S1, verbatim ('trp1::KanMX')",
        released_kind=ReleasedKind.deletion,
        cassette="KanMX",
        strain_id=HOST_FIRST_ROUND.value,
    )


def knockdown_cassette(
    row: ReleasedRow, *, integrated: bool
) -> GeneAdditionPerturbation:
    """The cassette as ADDED DNA: a yeast cDNA fragment between convergent promoters."""
    return GeneAdditionPerturbation(
        systematic_gene_name=row.target_name,
        gene_namespace="scerevisiae_s288c_sgd_systematic",
        perturbed_gene_name=row.target_name,
        source_organism=CASSETTE_SOURCE.value,
        is_heterologous=False,
        localization=(
            Localization.chromosomal_integration
            if integrated
            else Localization.episomal_replicon
        ),
        replicon_statement=None if integrated else CASSETTE_REPLICON.value,
        construct_name=f"{row.promoter}-driven dsRNA knockdown cassette {row.target_name}",
        integration_locus="TRP1" if integrated else None,
        placement=None,
        provenance_gaps=[_placement_gap()],
    )


def knockdown_targets(
    row: ReleasedRow, host: str = HOST_FIRST_ROUND.value
) -> list[ReleasedIdentifierPerturbation]:
    """One perturbation per "Maps to" entry, under the identifier the table releases.

    ``host`` is the background strain Table S4's Host column names for the round the
    row belongs to, verbatim: ``BY4741 Δtrp1`` for the nine first-round cassettes and
    ``BY4741 trp1::adhkd3`` for the two second-round ones.
    """
    return [
        ReleasedIdentifierPerturbation(
            systematic_gene_name=target.maps_to,
            gene_namespace="scerevisiae_s288c_sgd_systematic",
            perturbed_gene_name=target.maps_to,
            identifier_kind=(
                f"'Maps to' entry of {row.table}, verbatim (BLAST hit "
                f"{target.match_length}, e value {target.e_value}: "
                f"{target.annotation})"
            ),
            strain_label=row.target_name,
            released_kind=ReleasedKind.rnai_knockdown,
            strain_id=host,
        )
        for target in row.targets
    ]


def genotype_for(row: ReleasedRow) -> Genotype:
    """The strain of one released row: host edits + machinery + cassette + its targets."""
    perturbations: list[Any] = [*rnai_machinery()]
    host = HOST_SECOND_ROUND.value if row.table == "Table 3" else HOST_FIRST_ROUND.value
    if row.table == "Table 3":
        perturbations.append(knockdown_cassette(PARENT_ROW, integrated=True))
        perturbations.extend(knockdown_targets(PARENT_ROW, host))
    else:
        perturbations.append(trp1_deletion())
    perturbations.append(knockdown_cassette(row, integrated=False))
    perturbations.extend(knockdown_targets(row, host))
    return Genotype(perturbations=perturbations)


# --------------------------------------------------------------------------- #
# Environment
# --------------------------------------------------------------------------- #
def environment_for(table: str) -> Environment:
    """YSC-Trp-Leu at 30 C with the alcohol of the round this table reports."""
    if table == "Table 1":
        perturbation = SmallMoleculePerturbation(
            compound=resolved_compound("isobutanol"),
            concentration=Concentration(basis=DoseBasis.fixed),
        )
        gaps = [aerobicity_gap()]
    else:
        dose = BUTANOL_9G_L.value if table == "Table 2" else BUTANOL_10G_L.value
        perturbation = SmallMoleculePerturbation(
            compound=resolved_compound("1-butanol"),
            concentration=Concentration(value=dose, unit=ConcentrationUnit.g_per_l),
        )
        gaps = [aerobicity_gap()]
    return Environment(
        media=CROOK_YSC_TRP_LEU,
        temperature=Temperature(value=TEMPERATURE_C.value),
        perturbations=[perturbation],
        aerobicity=None,
        provenance_gaps=gaps,
    )


def _reference_response_gap() -> ProvenanceGap:
    """The control strain's growth rate, which the paper reports only as a percentage."""
    return ProvenanceGap(
        field="environment_response",
        reason=ProvenanceGapReason.not_reported_by_primary,
        looked_in=Provenance(
            source_uri=PAPER_MD,
            citation_key=CITATION_KEY,
            sha256=PAPER_MD_SHA256,
            method="MinerU OCR of the publisher PDF (torchcell-library mirror)",
            page="Tables 1-3 ('% Improvement' column) and Figs 4, 6, 7",
        ),
        note="the comparator is the same-round control strain, the RNAi machinery plus "
        "a blank downregulation cassette ('over a strain expressing a blank "
        "downregulation cassette', the figures' 'RNAi only' and 'Blank pTDH3 Cassette' "
        "series). Its growth rate is never released as a number, only through each "
        "row's '% Improvement', so the reference carries a typed gap instead of a rate "
        "back-solved from a percentage",
    )


@register_dataset
class RnaiToleranceCrook2016Dataset(ExperimentDataset):
    """Crook 2016 tunable-RNAi isobutanol / 1-butanol tolerance hits (11 rows)."""

    organism = Organism.scerevisiae

    def __init__(
        self,
        root: str = "data/torchcell/rnai_tolerance_crook2016",
        io_workers: int = 0,
        transform: Callable[..., Any] | None = None,
        pre_transform: Callable[..., Any] | None = None,
        **kwargs: Any,
    ) -> None:
        """Initialize; every target is stored under the identifier Tables 1-3 release."""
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
        """The article PDF (Tables 1-3), its OCR (the quotes) and the ESM (Table S11)."""
        return [PDF_FILENAME, PAPER_MD, ESM_FILENAME]

    def download(self) -> None:
        """Link the mirror files into ``raw/`` after verifying each against its pin."""
        data_root = _data_root()
        manifest = load_manifest(data_root)
        os.makedirs(self.raw_dir, exist_ok=True)
        for relpath, expected in (
            (PDF_REL, PDF_SHA256),
            (PAPER_MD_REL, PAPER_MD_SHA256),
            (ESM_REL, ESM_SHA256),
        ):
            check_manifest_pin(relpath, manifest_sha256(manifest, relpath), expected)
            src = raw_mirror_dir(data_root) / relpath
            if not src.exists():
                raise RuntimeError(f"required raw artifact missing from mirror: {src}")
            link_verified(src, osp.join(self.raw_dir, osp.basename(relpath)), expected)
        log.info("Crook 2016 artifacts linked into %s (sha256 verified)", self.raw_dir)

    def _reference(
        self, environment: Environment, table: str
    ) -> EnvironmentResponseExperimentReference:
        """The round's control strain: same environment, no released growth rate."""
        return EnvironmentResponseExperimentReference(
            dataset_name=self.name,
            genome_reference=ReferenceGenome(
                species="Saccharomyces cerevisiae",
                strain="BY4741",
                assembly_set=SGD_S288C_R64,
                assembly_accession=SGD_S288C_R64_GENBANK_ACCESSION,
            ),
            environment_reference=environment.model_copy(),
            phenotype_reference=EnvironmentResponsePhenotype(
                measurement_type=MeasurementType.growth_rate,
                assay_type=AssayType.liquid_od_growth,
                environment_response=None,
                n_samples=N_REPLICATES.value,
                sample_unit=SampleUnit.biological_replicate,
                units=UNITS,
                screen_id=table,
                provenance_gaps=[_reference_response_gap()],
            ),
        )

    @post_process
    def process(self) -> None:
        """Build one record per released table row; write LMDB."""
        verify_raw_files(
            self.raw_dir,
            {
                PDF_FILENAME: PDF_SHA256,
                PAPER_MD: PAPER_MD_SHA256,
                ESM_FILENAME: ESM_SHA256,
            },
        )
        audit_released_rows(normalized_pdf_text(osp.join(self.raw_dir, PDF_FILENAME)))
        audit_cassette_sequences(
            normalized_pdf_text(osp.join(self.raw_dir, ESM_FILENAME))
        )
        publication = Publication(
            pubmed_id=PMID,
            pubmed_url=f"https://pubmed.ncbi.nlm.nih.gov/{PMID}/",
            doi=DOI,
            doi_url=f"https://doi.org/{DOI}",
        )
        environments = {
            table: environment_for(table) for table in ("Table 1", "Table 2", "Table 3")
        }
        references = {
            table: self._reference(environment, table)
            for table, environment in environments.items()
        }

        os.makedirs(self.preprocess_dir, exist_ok=True)
        os.makedirs(self.processed_dir, exist_ok=True)
        env, interned_env = self._open_write_lmdb(osp.join(self.processed_dir, "lmdb"))
        idx = 0
        with env.begin(write=True) as txn, interned_env.begin(write=True) as itxn:
            for row in tqdm(RELEASED_ROWS, desc="crook2016"):
                experiment = EnvironmentResponseExperiment(
                    dataset_name=self.name,
                    genotype=genotype_for(row),
                    environment=environments[row.table],
                    phenotype=EnvironmentResponsePhenotype(
                        measurement_type=MeasurementType.growth_rate,
                        assay_type=AssayType.liquid_od_growth,
                        environment_response=row.growth_rate,
                        environment_response_uncertainty=row.uncertainty,
                        environment_response_uncertainty_type=UncertaintyType(
                            UNCERTAINTY_KIND.value
                        ),
                        n_samples=N_REPLICATES.value,
                        sample_unit=SampleUnit.biological_replicate,
                        units=UNITS,
                        screen_id=row.table,
                    ),
                )
                txn.put(
                    f"{idx}".encode(),
                    self._intern_record(
                        experiment, references[row.table], publication, itxn
                    ),
                )
                idx += 1
        env.close()
        interned_env.close()

        drop_log = DropLog(
            dataset=self.name,
            source_records=len(RELEASED_ROWS),
            kept_records=idx,
            dropped_records=len(RELEASED_ROWS) - idx,
            rules=[
                {
                    "rule": "none",
                    "scope": "row",
                    "description": (
                        "no retention rule removes a Crook record: all 11 released rows "
                        "(Table 1: 2, Table 2: 7, Table 3: 2) are stored, isobutanol and "
                        "1-butanol both resolve to a structure, every target is kept "
                        "under the identifier the table releases, and each row is "
                        "verified verbatim against the pinned article PDF"
                    ),
                    "n_records": 0,
                    "items": [],
                },
                {
                    "rule": "isobutanol_dose_not_reported",
                    "scope": "environment",
                    "description": ISOBUTANOL_DOSE_STATEMENT["note"],
                    "n_records": 0,
                    "items": [ISOBUTANOL_DOSE_STATEMENT],
                },
                {
                    "rule": "percent_improvement_is_not_a_second_measurement",
                    "scope": "column",
                    "description": (
                        "the '% Improvement' column is the row's growth rate relative "
                        "to a control growth rate the paper never releases, so it is a "
                        "ratio of the stored value against an unstored one rather than "
                        "a second measurement of the strain; it is kept verbatim in "
                        "ReleasedRow.percent_improvement and audited against the PDF"
                    ),
                    "n_records": 0,
                    "items": [
                        {
                            "target_name": row.target_name,
                            "percent_improvement": row.percent_improvement,
                        }
                        for row in RELEASED_ROWS
                    ],
                },
                {
                    "rule": "figure_percentages_are_not_records",
                    "scope": "figure",
                    "description": (
                        "the percentages the Results read off Figs S4, 6d and 7b for "
                        "these strains are ratios to a control growth (or one-day OD) "
                        "the paper never releases, with no absolute value, no "
                        "uncertainty and no replicate design of their own; each is "
                        "listed verbatim here and none is turned into a record"
                    ),
                    "n_records": 0,
                    "items": list(FIGURE_RELATIVE_STATEMENTS),
                },
            ],
        )
        with open(osp.join(self.preprocess_dir, "dropped_records.json"), "w") as handle:
            handle.write(drop_log.model_dump_json(indent=2))
        log.info("Wrote %d Crook2016 RNAi tolerance records to LMDB", idx)

    def preprocess_raw(self, df: Any, preprocess: dict[str, Any] | None = None) -> Any:
        """Preprocessing is handled inside process() for this dataset."""
        return df

    def create_experiment(self) -> None:
        """Experiment construction is handled inline in process() for this dataset."""
        raise NotImplementedError


DATASET_SLUG = "rnai_tolerance_crook2016"


def verify_build(
    dataset_root: str, *, data_root: str | None = None
) -> VerificationReport:
    """L0-L4 over the built store, as the environment-response family run verifies it.

    The registry entry (``runners.ENVIRONMENT_RESPONSE_DATASETS[DATASET_SLUG]``) is the
    one specification; ``dataset_root`` must be the store that entry names.
    """
    from torchcell.verification import runners

    root = data_root or _data_root()
    expected = osp.join(
        root, runners.ENVIRONMENT_RESPONSE_DATASETS[DATASET_SLUG]["root"]
    )
    if osp.abspath(dataset_root) != osp.abspath(expected):
        raise ValueError(f"{dataset_root} is not the registered store {expected}")
    return runners.verify_environment_response_entry(DATASET_SLUG, root)


def main() -> None:
    """Build/load the dataset for interactive debugging."""
    from dotenv import load_dotenv

    load_dotenv()
    data_root = os.environ["DATA_ROOT"]
    root = osp.join(data_root, "data/torchcell/rnai_tolerance_crook2016")
    dataset = RnaiToleranceCrook2016Dataset(root=root)
    print(f"len = {len(dataset)}")
    print(json.dumps(dataset[0]["experiment"], indent=2, default=str)[:3000])


if __name__ == "__main__":
    main()
