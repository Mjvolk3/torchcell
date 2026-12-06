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
  kept verbatim in ``ReleasedRow.percent_improvement``, audited against the pinned OCR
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
holds the publisher PDF (``paper.pdf``), its first MinerU OCR (``paper.md``), the
Springer ESM (``si/ESM1.pdf``) and the MinerU 4.2.3 (tier standard) OCR of both PDFs
(``ocr/mineru-4.2.3-standard/paper.md`` and ``ocr/mineru-4.2.3-standard/si/si1.md``,
copied from the literature mirror's versioned OCR tree with its ledger's processing
record), each sha256-pinned here and in the mirror manifest. Tables 1-3 and the Fig. 7b
quote are read from the 4.2.3 article OCR rather than from ``paper.md``, because the
first OCR of Table 1 is shifted: it loses the 16.3 % cell of the Hsp70 KD (2) row and
merges neighbouring cells. Every stored row is asserted cell by cell against the 4.2.3
OCR's HTML tables at build time (``audit_released_rows``), and Table S11's insert
sequences are read from the 4.2.3 SI OCR. No PDF text layer is read anywhere.
"""

from __future__ import annotations

import hashlib
import html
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
    ROLE_SI_OCR,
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

#: The MinerU OCR variant every build-time read uses: MinerU 4.2.3, tier ``standard``,
#: run side by side with the first OCR in the literature mirror's versioned OCR tree
#: (``ocr/<variant>/``), whose ledger ``versioned_ocr.json`` records the version, tier,
#: arguments, model revisions and the sha256 of each input PDF and output markdown.
OCR_VARIANT = "mineru-4.2.3-standard"
OCR_LEDGER_REL = f"ocr/{OCR_VARIANT}/versioned_ocr.json"
OCR_METHOD = (
    "MinerU 4.2.3 OCR, tier standard (versioned OCR, torchcell-library mirror "
    f"ocr/{OCR_VARIANT})"
)
#: The 4.2.3 OCR of ``paper.pdf``: Tables 1-3 and the Fig. 7b quote.
ARTICLE_OCR = f"paper.{OCR_VARIANT}.md"
ARTICLE_OCR_REL = f"ocr/{OCR_VARIANT}/paper.md"
ARTICLE_OCR_SHA256 = "26eea0cf797c401b81e0a6cfe396d64900c34b6550abd33c8f707517b2d41ada"
#: The 4.2.3 OCR of the Springer ESM (``si/ESM1.pdf``, the literature mirror's
#: ``si/si1.pdf``, same bytes): Tables S4 and S11.
SI_OCR = f"si1.{OCR_VARIANT}.md"
SI_OCR_REL = f"ocr/{OCR_VARIANT}/si/si1.md"
SI_OCR_SHA256 = "12f73dc6b67ef640f4271c735d26d3d7539742219464885d688ae4363f01c1cd"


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
    """Bind a value to a verbatim quote in the sha256-pinned OCR of the Springer ESM."""
    return SourcedValue(
        value=value,
        quote=quote,
        note=note,
        provenance=Provenance(
            source_uri=SI_OCR_REL,
            citation_key=CITATION_KEY,
            sha256=SI_OCR_SHA256,
            method=OCR_METHOD,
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
    "p415-GPD- p414-GPD-rad9- none BY4741 Δtrp1 YSC-Trp-Dicer-TEF-Ago2 "
    "Hsp70KD1-rad9'-TEF' Leu",
    page="Table S4, 'Strains generated through plasmid transformation', row 17; the "
    "same Growth Medium cell in strains 13-20, 22-29, 34-37",
    note="every strain that carries a knockdown cassette (p414, TRP1) plus the RNAi "
    "machinery (p415, LEU2) is grown in YSC minus tryptophan and leucine; the two "
    "drop-outs are the plasmid selections, so the medium is SC with those two removed. "
    "The OCR prints each wrapped cell's two lines apart, first lines then second "
    "lines: Plasmid 1 'p415-GPD-' + 'Dicer-TEF-Ago2', Plasmid 2 'p414-GPD-rad9-' + "
    "'Hsp70KD1-rad9'-TEF'', Growth Medium 'YSC-Trp-' + 'Leu', which reads YSC-Trp-Leu",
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
            "improves growth rate over 347 % relative to plasmidencoded ADH knockdown "
            "and by 3100 % relative to a strain expressing the RNAi machinery alone "
            "(Fig. 7b)"
        ),
        "source_uri": ARTICLE_OCR_REL,
        "sha256": ARTICLE_OCR_SHA256,
        "page": "Results, 'ENO1/2 knockdown improves 1-butanol tolerance in wild-type "
        "yeast' (MinerU 4.2.3 OCR of the publisher PDF)",
        "reason": "two ratios to unreleased controls for the ADH1 + ENO1/2 double "
        "knockdown; quoted from the MinerU 4.2.3 OCR because the first OCR (paper.md) "
        "drops a digit there ('over $34 \\%$'), which is also why Tables 1-3 are read "
        "from the 4.2.3 OCR",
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
            source_uri=SI_OCR_REL,
            citation_key=CITATION_KEY,
            sha256=SI_OCR_SHA256,
            method=OCR_METHOD,
            page="Tables S2, S6, S7, S8 (plasmid and fragment names) and Table S11 "
            "(cassette insert sequences)",
        ),
        note="Table S11 releases each cassette's insert sequence as text in the SI PDF "
        "(read from its MinerU 4.2.3 OCR and length-checked against the row's 'Size "
        "(bp)' cell on every build), "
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
# The released rows (Tables 1-3), as the publisher PDF prints them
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
    ),
]

RELEASED_ROWS: list[ReleasedRow] = [*TABLE_1_ROWS, *TABLE_2_ROWS, *TABLE_3_ROWS]

#: The second-round parent's integrated cassette: ADH1 KD (3), the Table 2 row.
PARENT_ROW: ReleasedRow = next(
    row for row in TABLE_2_ROWS if row.target_name == "ADH1 KD (3)"
)

#: Table S11's cassette names, in the order the SI prints them (the parse keys). The
#: OCR prints a name's last token apart from the rest: the cell reads ``Hsp70KD``, the
#: first wrapped line of the sequence, then ``1``, then the remaining lines, so a name
#: here is its leading token plus, after a space, the token the OCR interleaves.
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

RELEASED_TABLES: tuple[str, ...] = ("Table 1", "Table 2", "Table 3")

#: The cells the MinerU 4.2.3 OCR spells differently from the stored literal, each
#: listed by ``(table, literal)`` with the OCR's exact text. The literals keep the
#: publisher PDF's glyphs (an en dash in a coordinate range, a prime and a space in
#: "3′ UTR", the promoter in roman type); the OCR writes a hyphen in Table 2's ranges
#: (and an en dash in Table 3's), an apostrophe with no space, and wraps the italic
#: promoter of Tables 1 and 3 in inline math. Each pair is the same printed cell, so
#: the audit compares the OCR cell with exactly this text, and an entry no row uses
#: fails the audit as stale.
OCR_CELL_SPELLINGS: dict[tuple[str, str], str] = {
    ("Table 1", "pTDH3"): "$pTDH3$",
    ("Table 3", "pTDH3"): "$pTDH3$",
    ("Table 2", "ChrIV:555646–555779"): "ChrIV:555646-555779",
    ("Table 2", "ChrXV:159449–159616"): "ChrXV:159449-159616",
    ("Table 2", "ChrXIII:873262–873359"): "ChrXIII:873262-873359",
    ("Table 2", "ChrII:591628–591690"): "ChrII:591628-591690",
    ("Table 2", "ChrXVI:909696–909729"): "ChrXVI:909696-909729",
    ("Table 2", "ChrXV:159449–159532"): "ChrXV:159449-159532",
    (
        "Table 2",
        "CDS and 3′ UTR of triose phosphate isomerase TPI1",
    ): "CDS and 3'UTR of triose phosphate isomerase TPI1",
    (
        "Table 2",
        "CDS and 3′ UTR of ADH1, also small CDS of MHF1",
    ): "CDS and 3'UTR of ADH1, also small CDS of MHF1",
    ("Table 2", "CDS and 3′ UTR of ADH2"): "CDS and 3'UTR of ADH2",
}

#: Targets the OCR's row grouping places one row late: ``(target name, maps to, match
#: length)``. Hsp70 KD (1)'s last hit (ECM10, 69/95, 4e-8) shares an OCR row with the
#: "Hsp70 KD (2)" label, the first row of that label's span. It belongs to Hsp70 KD (1):
#: its match length is out of 95 like the other six hits of that 104 bp cassette (the
#: 256 bp Hsp70 KD (2) cassette's hits are out of 101-218), and the publisher PDF's text
#: order puts it after Hsp70 KD (1)'s SSA3 and before the "Hsp70 KD (2)" label. The
#: audit accepts such a target only in the first row of the NEXT label's span.
OCR_REGROUPED_TARGETS: frozenset[tuple[str, str, str]] = frozenset(
    {("Hsp70 KD (1)", "ECM10", "69/95")}
)


# --------------------------------------------------------------------------- #
# Build-time audits against the pinned MinerU 4.2.3 OCR
# --------------------------------------------------------------------------- #
def read_released_tables(article_text: str) -> dict[str, list[list[str]]]:
    """Tables 1-3 of the 4.2.3 article OCR as body rows of cell texts.

    MinerU writes each table as one HTML ``<table>`` after its caption line. A cell's
    text is HTML-unescaped (``&#x27;`` is the apostrophe it encodes) and stripped of
    the spaces MinerU pads inline math with; the header row is dropped.
    """
    tables: dict[str, list[list[str]]] = {}
    for table in RELEASED_TABLES:
        caption = article_text.find(f"\n{table} ")
        if caption < 0:
            raise RuntimeError(f"{table} is not present in {ARTICLE_OCR_REL}")
        start = article_text.find("<table>", caption)
        end = article_text.find("</table>", start)
        rows = re.findall(r"<tr>(.*?)</tr>", article_text[start:end])
        tables[table] = [
            [
                html.unescape(cell).strip()
                for cell in re.findall(r"<td[^>]*>(.*?)</td>", row)
            ]
            for row in rows[1:]
        ]
    return tables


def _split_cells(
    table: str, cells: list[str]
) -> tuple[str | None, list[str], list[str]]:
    """One OCR row as (target name or None, the 4 target cells, the 4 value cells)."""
    if len(cells) == 9:
        return cells[0], cells[1:5], cells[5:9]
    if len(cells) == 8:
        return None, cells[0:4], cells[4:8]
    raise RuntimeError(f"{table} has an OCR row of {len(cells)} cells: {cells}")


def audit_released_rows(article_text: str) -> dict[str, int]:
    """Assert every cell of every stored row is a cell of its table in the 4.2.3 OCR.

    The values are a literal in this module, so the build re-derives nothing; this check
    is what makes the literal auditable instead of merely transcribed. Per table: the
    target names are the OCR's labels in order; each row's size, promoter, growth rate
    +/- and % improvement are the one filled value run in its label's span of OCR rows;
    each of its targets (maps to, match length, e value, annotation) is exactly one OCR
    row in that span (``OCR_REGROUPED_TARGETS`` aside); and every OCR row is claimed by
    exactly one stored target, so nothing the table prints is left out. A literal is
    compared through ``OCR_CELL_SPELLINGS`` and nothing else. Any disagreement raises;
    otherwise the number of OCR rows each table's stored targets claimed is returned.
    """
    tables = read_released_tables(article_text)
    used: set[tuple[str, str]] = set()

    def ocr(table: str, literal: str) -> str:
        if (table, literal) in OCR_CELL_SPELLINGS:
            used.add((table, literal))
            return OCR_CELL_SPELLINGS[(table, literal)]
        return literal

    problems: list[str] = []
    claimed_rows: dict[str, int] = {}
    for table, body in tables.items():
        rows = [row for row in RELEASED_ROWS if row.table == table]
        split = [_split_cells(table, cells) for cells in body]
        starts = [i for i, (name, _, _) in enumerate(split) if name is not None]
        labels = [split[i][0] for i in starts]
        if labels != [row.target_name for row in rows]:
            problems.append(f"{table}: OCR target names {labels}")
            continue
        bounds = [*starts, len(split)]
        claimed: list[int] = []
        for k, row in enumerate(rows):
            span = range(bounds[k], bounds[k + 1])
            values = [
                ocr(table, str(row.size_bp)),
                ocr(table, row.promoter),
                f"{row.growth_rate} ± {row.uncertainty}",
                str(row.percent_improvement),
            ]
            filled = [split[i][2] for i in span if any(split[i][2])]
            if filled != [values]:
                problems.append(f"{row.target_name}: values {values}, OCR has {filled}")
            for target in row.targets:
                cells = [
                    ocr(table, target.maps_to),
                    ocr(table, target.match_length),
                    ocr(table, target.e_value),
                    ocr(table, target.annotation),
                ]
                key = (row.target_name, target.maps_to, target.match_length)
                allowed = [bounds[k + 1]] if key in OCR_REGROUPED_TARGETS else span
                found = [i for i in allowed if i < len(split) and split[i][1] == cells]
                if len(found) != 1:
                    problems.append(
                        f"{row.target_name}: target {cells} not in its rows"
                    )
                claimed.extend(found)
        if sorted(claimed) != list(range(len(split))):
            problems.append(f"{table}: OCR rows claimed {sorted(claimed)}")
        claimed_rows[table] = len(claimed)
    stale = sorted(set(OCR_CELL_SPELLINGS) - used)
    if stale:
        problems.append(f"OCR_CELL_SPELLINGS entries no row uses: {stale}")
    if problems:
        raise RuntimeError(
            f"{len(problems)} released-row cells disagree with {ARTICLE_OCR_REL}: "
            f"{problems}"
        )
    return claimed_rows


def read_cassette_sequences(si_text: str) -> dict[str, str]:
    """The 11 Table S11 knockdown-cassette insert sequences, by their SI name.

    The OCR prints each cassette as its name's leading token, the sequence's wrapped
    lines separated by spaces, and the name's last token (``1``, ``2``, ``3``, ``D``)
    between the first and second line. Each body runs from its leading token to the
    next name's, with the markdown table pipes and bold markers blanked; the
    interleaved token must be the name's own, and every other token must be pure
    nucleotides (``ACGTN``), which are joined in order.
    """
    start = si_text.find("Table S11")
    if start < 0:
        raise RuntimeError(f"Table S11 is not present in {SI_OCR_REL}")
    end = si_text.find("## References", start)
    table = si_text[start : end if end > 0 else len(si_text)]
    heads = [name.split(" ") for name in SEQUENCE_NAMES]
    positions: list[int] = []
    cursor = 0
    for head in heads:
        position = table.find(head[0], cursor)
        if position < 0:
            raise RuntimeError(
                f"Table S11 does not name {head[0]} after offset {cursor}"
            )
        positions.append(position)
        cursor = position + len(head[0])
    sequences: dict[str, str] = {}
    for index, (name, head) in enumerate(zip(SEQUENCE_NAMES, heads, strict=True)):
        stop = positions[index + 1] if index + 1 < len(positions) else len(table)
        tokens = re.sub(
            r"[|*]", " ", table[positions[index] + len(head[0]) : stop]
        ).split()
        interleaved = tokens[1:2] if len(head) == 2 else []
        if interleaved != head[1:]:
            raise RuntimeError(f"Table S11 {name}: interleaved token {tokens[1:2]}")
        chunks = tokens[:1] + tokens[1 + len(interleaved) :]
        if not all(re.fullmatch(r"[ACGTN]+", chunk) for chunk in chunks):
            raise RuntimeError(f"Table S11 {name}: a non-nucleotide token in {chunks}")
        sequences[name] = "".join(chunks)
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


def raw_files() -> list[tuple[str, str, str]]:
    """Every mirror file the build links into ``raw/``: (mirror path, pin, raw name)."""
    return [
        (PDF_REL, PDF_SHA256, PDF_FILENAME),
        (PAPER_MD_REL, PAPER_MD_SHA256, PAPER_MD),
        (ESM_REL, ESM_SHA256, ESM_FILENAME),
        (ARTICLE_OCR_REL, ARTICLE_OCR_SHA256, ARTICLE_OCR),
        (SI_OCR_REL, SI_OCR_SHA256, SI_OCR),
    ]


def raw_mirror_dir(data_root: str | None = None) -> Path:
    """``$DATA_ROOT/torchcell-raw/crookIdentificationGeneKnockdown2016``."""
    return Path(data_root or _data_root()) / RAW_DIR_REL


def _read_text(path: str | Path) -> str:
    """A pinned OCR markdown file's text."""
    return Path(path).read_text(encoding="utf-8")


class VersionedOcrEntry(BaseModel):
    """One PDF's entry in a versioned OCR ledger (``ocr/<variant>/versioned_ocr.json``)."""

    pdf: str
    pdf_sha256: str
    markdown: str
    markdown_sha256: str
    mineru_version: str
    tier: str
    processing: ProcessingRecord
    ocr_at: str


class VersionedOcrLedger(BaseModel):
    """The literature mirror's ledger of one key's side-by-side OCR variant."""

    citation_key: str
    variant: str
    entries: list[VersionedOcrEntry]


def ocr_ledger_entry(ledger: VersionedOcrLedger, markdown: str) -> VersionedOcrEntry:
    """The ledger entry of one OCR markdown, refusing a ledger of another key/variant."""
    if (ledger.citation_key, ledger.variant) != (CITATION_KEY, OCR_VARIANT):
        raise RuntimeError(
            f"ledger is {ledger.citation_key}/{ledger.variant}, not "
            f"{CITATION_KEY}/{OCR_VARIANT}"
        )
    matches = [entry for entry in ledger.entries if entry.markdown == markdown]
    if len(matches) != 1:
        raise RuntimeError(f"ledger has {len(matches)} entries for {markdown}")
    return matches[0]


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
    ocr_ledger_path: str | Path,
    retrieved_at: str = RETRIEVED_AT,
    data_root: str | None = None,
) -> Path:
    """Add the article PDF, its OCR and the 4.2.3 OCR of both PDFs beside the ESM.

    Idempotent by sha256: a file already present with the pinned digest is kept, one
    present with another digest is refused. ``si/ESM1.pdf`` is deposited by
    ``experiments/database/scripts/crook2016_mirror_si.py`` and its retrieval record is
    carried over verbatim, so the rewritten manifest never loses the ESM's provenance.
    The two 4.2.3 markdowns are copied from the literature mirror's versioned OCR tree
    (``ocr_ledger_path`` is its ``versioned_ocr.json``, whose key directory holds them at
    the same relative paths), and each carries its ledger entry's processing record
    verbatim after the ledger's input and output digests are checked against the pins.
    """
    root = raw_mirror_dir(data_root)
    ledger = VersionedOcrLedger.model_validate_json(Path(ocr_ledger_path).read_text())
    library_dir = Path(ocr_ledger_path).parents[2]
    ocr_entries = {
        ARTICLE_OCR_REL: ocr_ledger_entry(ledger, ARTICLE_OCR_REL),
        SI_OCR_REL: ocr_ledger_entry(ledger, SI_OCR_REL),
    }
    for relpath, pdf_pin, md_pin in (
        (ARTICLE_OCR_REL, PDF_SHA256, ARTICLE_OCR_SHA256),
        (SI_OCR_REL, ESM_SHA256, SI_OCR_SHA256),
    ):
        entry = ocr_entries[relpath]
        if (entry.pdf_sha256, entry.markdown_sha256) != (pdf_pin, md_pin):
            raise RuntimeError(
                f"ledger records {entry.pdf_sha256} -> {entry.markdown_sha256} for "
                f"{relpath}, not the pinned {pdf_pin} -> {md_pin}"
            )
    deposits = (
        (pdf_path, PDF_REL, PDF_SHA256),
        (paper_md_path, PAPER_MD_REL, PAPER_MD_SHA256),
        (library_dir / ARTICLE_OCR_REL, ARTICLE_OCR_REL, ARTICLE_OCR_SHA256),
        (library_dir / SI_OCR_REL, SI_OCR_REL, SI_OCR_SHA256),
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
            dest.parent.mkdir(parents=True, exist_ok=True)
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
        ArtifactRecord(
            path=ARTICLE_OCR_REL,
            role=ROLE_PAPER_OCR,
            bytes=(root / ARTICLE_OCR_REL).stat().st_size,
            sha256=ARTICLE_OCR_SHA256,
            source="mineru-ocr",
            processing=ocr_entries[ARTICLE_OCR_REL].processing,
        ),
        ArtifactRecord(
            path=SI_OCR_REL,
            role=ROLE_SI_OCR,
            bytes=(root / SI_OCR_REL).stat().st_size,
            sha256=SI_OCR_SHA256,
            source="mineru-ocr",
            processing=ocr_entries[SI_OCR_REL].processing,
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
        """The two PDFs, the first article OCR (quotes) and the 4.2.3 OCR of both."""
        return [PDF_FILENAME, PAPER_MD, ESM_FILENAME, ARTICLE_OCR, SI_OCR]

    def download(self) -> None:
        """Link the mirror files into ``raw/`` after verifying each against its pin."""
        data_root = _data_root()
        manifest = load_manifest(data_root)
        os.makedirs(self.raw_dir, exist_ok=True)
        for relpath, expected, name in raw_files():
            check_manifest_pin(relpath, manifest_sha256(manifest, relpath), expected)
            src = raw_mirror_dir(data_root) / relpath
            if not src.exists():
                raise RuntimeError(f"required raw artifact missing from mirror: {src}")
            link_verified(src, osp.join(self.raw_dir, name), expected)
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
                ARTICLE_OCR: ARTICLE_OCR_SHA256,
                SI_OCR: SI_OCR_SHA256,
            },
        )
        audit_released_rows(_read_text(osp.join(self.raw_dir, ARTICLE_OCR)))
        audit_cassette_sequences(_read_text(osp.join(self.raw_dir, SI_OCR)))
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
                        "ReleasedRow.percent_improvement and audited against the article OCR"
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
