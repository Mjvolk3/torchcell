# torchcell/datasets/scerevisiae/sharifpoor2012
# [[torchcell.datasets.scerevisiae.sharifpoor2012]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/datasets/scerevisiae/sharifpoor2012
# Test file: tests/torchcell/datasets/scerevisiae/test_sharifpoor2012.py
"""Sharifpoor 2012 kinome synthetic dosage lethality and kinome SGA interactions.

Sharifpoor et al. 2012 (Genome Res 22:791-801, doi:10.1101/gr.129213.111, PMID 22282571)
crossed 92 non-essential kinase deletion queries (kinaseΔ::NatR, S288C, Table S1/S2) to
the GST-ORF overexpression array (BY4741 carrying ``pEGH-GAL1/10-GST-ORF-URA3``, one
plasmid per ORF), induced the ORF on galactose and scored colony size with the SGA
score. The same kinase queries were crossed to the deletion array for loss-of-function
SGA interactions. The one file this loader consumes is the supplementary workbook
``Supplementary_Tables_Sharifpoor_et_al_GR_Oct_2011.xlsx`` (mirrored as ``si/si3.xlsx``).

THREE STORES, ONE PER RELEASED VALUE TABLE (rows counted on the pinned workbook):

* ``SdlSharifpoor2012Dataset``: Table S3, 934 rows. Kinase deletion x GST-ORF
  overexpression, ``ε-Score`` and ``P-Value`` from the colony-size screen. Every row is
  a record. Two rows print the overexpressed ORF with a trailing asterisk
  (``YMR306W*``, ``YER109C*``) and the sheet carries no footnote for it; the cell is
  stored verbatim, asterisk included.
* ``SdlSpotAssaySharifpoor2012Dataset``: Table S4, 691 rows. The secondary assay:
  plasmids re-transformed into the kinase deletion and the wild-type query, serial spot
  dilutions quantified, ``Raw difference -spot dilution score (Obs-Exp)`` released with
  a ``Confidence  Bin (Based on Z-score)``. 626 rows carry a number and are records.
  65 rows (all PHO85) print ``Sopko et al, 2006`` in BOTH the value and the bin cell:
  the release states no measurement for them here (the value lives in another paper),
  so they are held out and counted in the ledger. Two kinase/ORF pairs appear on two
  rows each with different values; all four rows are records.
* ``DmiSharifpoor2012Dataset``: Table S7, 7,427 rows, 7,391 records. Double-mutant SGA
  scores at the intermediate cutoff, the union of 30 kinase queries screened here and
  the kinase data of Costanzo 2010 (the table does not mark which row came from which).
  47 query/array pairs appear on two rows. 36 of them print one measurement twice
  (below): the first printed row is the record and the later row is listed in
  ``preprocess/dropped_records.json``. The other 11 print two different values and
  both rows are records. Query cells follow the Costanzo
  strain convention: a bare ORF is a NatR deletion query, ``<ORF>_damp`` a DAmP allele
  and ``<ORF>_tsq<N>`` a temperature-sensitive allele; the cell is the ``strain_id``.

TABLE S7 PRINTS 36 MEASUREMENTS TWICE, and nothing in the release says they are two
(measured cell by cell on the pinned workbook, 2026-12-17). The sheet carries eleven
columns; A to G hold the six ``SGA_HEADER`` cells and ``Kinase query or array?``, and H
to K are empty on every row. 47 (query cell, array ORF) pairs are printed on exactly two
rows each:

* 23 pairs are EQUAL in all eleven columns.
* 13 pairs are equal in every column but G, which reads ``Q`` on one row and ``QA`` on
  the other.
* 11 pairs print different score and p-value cells (the last bullet).

The 23 + 13 = 36 pairs are equal in every cell a record is built from, so each pair is
two byte-identical records with one ``Experiment`` content id. Example: LMDB keys 1963
and 3707 are sheet rows 1966 and 3710, query ``YDL101C`` (DUN1) x array ``YJL095W``
(BCK1), SGA score 0.098, p-value 0.00414 on both rows.

Why the sheet repeats them: its title reads "Table S7- Positive and negative genetic
interactions of the kinome (Combined kinase query and array, |ε|≥0.08, P<0.05)", and its
body is a run of kinase blocks, each listing one kinase's interactions either as the
query (75 blocks, one per kinase query, the paper's "45 kinases from Costanzo et al,
2010" plus "an additional 30 kinase queries") or as the array strain (36 blocks). In
every one of the 36 pairs one row sits in the query kinase's query block and the other
in the array kinase's array block (19 pairs with the query block first, 17 the other
way). Both rows print the SAME query strain cell and the SAME array ORF, so they are one
query x array cross listed under each of its two kinases, not a reciprocal cross (which
would print the two kinases in swapped columns). The two rows agree in score to the
printed three decimals and in p-value to the printed three significant figures over
p-values from 0.0486 to 4.92e-119. The listing is not systematic: 27 other crosses of a
query-block kinase with an array-block kinase are printed once, so the repetition is a
fact of how the table was assembled, not a rule a loader could apply.

Column G does not distinguish a measurement. It is constant within every kinase block
of the sheet, so it labels the kinase a row is LISTED UNDER, not the cross. In the 13
pairs it differs only because the two kinases' blocks carry different labels: DUN1's
query block (rows 1917 to 2023) reads ``Q`` and BCK1's array block (rows 3690 to 3834)
reads ``QA``. The flag stays verbatim in ``preprocess/data.csv`` beside every stored
row, and the ledger keeps it for every row that is not stored.

ONE MEASUREMENT IS ONE RECORD (owner ruling, 2026-12-17: "yes we shouldn't be too
literal and store duplicates"). The rule is read off the data, not off a list: a Table
S7 row equal to an EARLIER row in columns A to F (query cell, query gene, array ORF,
array gene, SGA score, p-value; ``sga_measurement_repeats``) prints that row's
measurement again. The first printed row is the record; the later row builds no record
and is written to ``preprocess/dropped_records.json`` with its sheet row, its cells, its
column G value and the sheet row it repeats. The pinned release yields 36 such rows
(``SGA_ROWS_PRINTED_TWICE``, held by the tests and by the verifier's record count), so
the store holds 7,427 - 36 = 7,391 records and every record has its own ``Experiment`` content id. No
measurement is lost (each dropped row's values are the stored row's values) and no
synthetic discriminator is invented. Before this ruling (#1659) both rows were stored
and the graph merged each pair into one node.

* The other 11 pairs are two records with two content ids and never collided. Each has
  one row in the main section of the sheet (rows 3 to 6510, three-decimal scores) and
  one in a tail section (rows 6511 to 7429, four-decimal scores and
  five-significant-figure p-values) that lists eight kinases as the query and six of
  them as the array strain. Ten agree once the tail value is rounded to the
  main section's precision; the eleventh (MKK2 x MKK1, -0.223 against -0.2225) sits at
  a rounding half-way. Whether these are also one measurement at two precisions is an
  untested hypothesis; the release prints two different values, so both are stored.

NOT STORED, AND WHY (each is in ``preprocess/release_accounting.json``):

* Table S7, 36 rows that print an earlier row's measurement a second time (above;
  itemized in ``preprocess/dropped_records.json``).

* Table S4, 65 rows with no released value (above).
* Table S6, 89 rows (78 ``hog1Δ`` on 0.2 M NaCl, 11 ``cmk1Δ`` on CaCl2): lists of
  confirmed conditional SDL hits with no score, no p-value and no statement of the
  pairs that were tested and not hits. ``GeneInteractionPhenotype`` requires the
  interaction value, so a membership list is not a record of this family.
* Tables S1, S2, S5, S8 hold no per-strain measurement (kinase list, strains and
  plasmids, the literature gold standard, motif instances derived from S3/S7).

Table S9 is a released measurement and has its own store,
``SynthRescueSharifpoor2012Dataset`` in
:mod:`torchcell.datasets.scerevisiae.sharifpoor2012_suppression`: 40 yes/no calls of
whether a gene deletion suppresses the caffeine or calcofluor white sensitivity of
``bck1Δ`` and ``slt2Δ``.

RELEASED COLUMNS THAT ARE NOT RECORD FIELDS: Table S4's confidence bin
(``High``/``Medium``/``Low``) and Table S7's ``Kinase query or array?`` flag have no
field on ``GeneInteractionPhenotype``; both are kept verbatim in
``preprocess/data.csv`` beside every stored row.

SIGN OF THE SPOT-ASSAY VALUE: the supplementary methods write ε as expected minus
observed TOXICITY, the Table S4 header writes ``(Obs-Exp)``, and every released value
is negative for a confirmed dosage-lethal pair. The value is stored as released.

ENVIRONMENT: the screen medium is the supplement's galactose haploid-selection plate
(``SG-Ura/Arg/His/Lys+ canavanine + thialysine +cloNAT``) at 30 C; the spot-assay
medium is ``SG-U+cloNat`` at 30 C for 3 days. The paper says the screen plates were
incubated "for 2 days" and the supplement says "3 days (galactose)"; the two disagree,
so the screen records state no duration. The SGA table defers its whole method to
Baryshnikova 2010; the medium is the library's SGA double-mutant selection medium
restated with this paper's sentence, and temperature is a typed gap.

No genome is consulted: every identifier is stored as the workbook prints it.
"""

from __future__ import annotations

import csv
import json
import logging
import os
import os.path as osp
import re
from collections import Counter
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import openpyxl
from pydantic import BaseModel, ConfigDict

from torchcell.data import (
    ExperimentDataset,
    Organism,
    link_verified,
    post_process,
    verify_raw_files,
)
from torchcell.datamodels.compound_identity import resolved_compound
from torchcell.datamodels.media import SD_MSG, SGA_DM_SELECTION, restated
from torchcell.datamodels.schema import (
    ComponentDefinition,
    Compound,
    Concentration,
    ConcentrationUnit,
    Environment,
    Experiment,
    ExperimentReference,
    GeneAdditionPerturbation,
    GeneInteractionExperiment,
    GeneInteractionExperimentReference,
    GeneInteractionPhenotype,
    Genotype,
    Localization,
    Media,
    MediaComponent,
    MediaComponentRole,
    Publication,
    ReferenceGenome,
    SampleUnit,
    SgaDampPerturbation,
    SgaKanMxDeletionPerturbation,
    SgaNatMxDeletionPerturbation,
    SgaTsAllelePerturbation,
    Temperature,
)
from torchcell.datasets.dataset_registry import register_dataset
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

DOI = "10.1101/gr.129213.111"
PMID = "22282571"
CITATION_KEY = "sharifpoorFunctionalWiringYeast2012"

# The one raw file, as the raw mirror holds it (``<mirror>/si/si3.xlsx``).
XLSX_NAME = "si3.xlsx"
XLSX_RELPATH = "si/si3.xlsx"
XLSX_SHA256 = "c80d9f8a82e6fdf0db1440da7a78dcf03890d7f26d57f89791b834a0c58ea327"
XLSX_ORIGINAL_NAME = "Supplementary_Tables_Sharifpoor_et_al_GR_Oct_2011.xlsx"

# The mirrored OCR texts every quote below is anchored to (library mirror, by sha256).
PAPER_MD = "paper.md"
PAPER_MD_SHA256 = "9f86112fa64eee41e9c88b418399de7d707fbee7d02de0d38a6bc20c9b55a245"
SI_METHODS_MD = "si/si2.md"
SI_METHODS_MD_SHA256 = (
    "a51caf004257c64e8a27178a270ee953663c92c8ba20f257f9a33b549e571632"
)

SHEET_SDL = "Table S3-SDL dataset"
SHEET_SPOT = "Table S4-SDL confirmed"
SHEET_CONDITIONAL = "Table S6-Conditional SDL intxns"
SHEET_SGA = "Table S7-SGA dataset"
SHEET_STRAINS = "Table S2- Strains & plasmids"

SDL_HEADER: tuple[str, ...] = (
    "Kinase (ORF)",
    "Kinase (Gene)",
    "SDL (ORF)",
    "SDL (Gene)",
    "ε-Score",
    "P-Value",
)
SPOT_HEADER: tuple[str, ...] = (
    "Kinase (ORF)",
    "Kinase (Gene)",
    "SDL (ORF)",
    "SDL (Gene)",
    "Raw difference -spot dilution score (Obs-Exp)",
    "Confidence  Bin (Based on Z-score)",
)
SGA_HEADER: tuple[str, ...] = (
    "Query ORF",
    "Query gene name",
    "Array ORF",
    "Array gene name",
    "SGA score",
    "p-value",
)
SPOT_BINS: frozenset[str] = frozenset({"High", "Medium", "Low"})
#: The text Table S4 prints in place of a value and a bin on its 65 PHO85 rows.
SPOT_NO_VALUE_CELL = "Sopko et al, 2006"
KINASE_SIDES: frozenset[str] = frozenset({"Q", "A", "QA"})
CONDITIONAL_HEADINGS: tuple[str, ...] = (
    "HOG1 interactions (78)",
    "CMK1 interactions (11)",
)

_ORF_RE = re.compile(r"^Y[A-P][LR]\d{3}[WC](-[A-Z])?$")
_QUERY_RE = re.compile(r"^(Y[A-P][LR]\d{3}[WC](?:-[A-Z])?)(?:_(damp|tsq\d+))?$")

#: The overexpression construct, as Table S2's strain sheet writes the array genotype.
CONSTRUCT_NAME = "pEGH-GAL1/10-GST-ORF-URA3"

HELD_OUT_SPOT_RULE = (
    "Table S4 rows whose value cell is the text 'Sopko et al, 2006' are held out: the "
    "release prints a citation where the spot-dilution difference and its confidence "
    "bin would be, so no measurement of the pair is stated in this release"
)
HELD_OUT_CONDITIONAL_RULE = (
    "Table S6 is two lists of confirmed conditional SDL hits (ORF and gene name only): "
    "no score, no p-value, and no list of tested pairs that were not hits, so there is "
    "no interaction value to store"
)
DUPLICATE_RULE = (
    "a pair printed on more than one row is stored once per row, in sheet order; "
    "nothing is collapsed"
)
SGA_DUPLICATE_RULE = (
    "a Table S7 pair printed on more than one row with different values is stored once "
    "per row, in sheet order; a row equal to an earlier row in columns A to F is that "
    "row's measurement printed again and is not stored (held out below)"
)
SGA_PRINTED_TWICE_RULE = (
    "the source printed one measurement twice: this Table S7 row equals an earlier row "
    "in every cell that describes the measurement (columns A to F: query cell, query "
    "gene, array ORF, array gene, SGA score, p-value). Table S7 lists each kinase's "
    "interactions in a block of its own, and this cross is listed under both of its "
    "kinases; column G labels the block, not the cross. The first printed row is the "
    "record"
)
#: Table S7 rows that print an earlier row's measurement again (equal in columns A to
#: F; one query x array cross listed under both of its kinases, module docstring). They
#: build no record and are itemized in ``preprocess/dropped_records.json``.
SGA_ROWS_PRINTED_TWICE = 36
#: Table S7 records: every released row but the rows printed a second time.
SGA_RELEASED_ROWS = 7427
SGA_RECORDS = SGA_RELEASED_ROWS - SGA_ROWS_PRINTED_TWICE


def _sv(
    value: Any,
    quote: str,
    *,
    uri: str = PAPER_MD,
    sha256: str = PAPER_MD_SHA256,
    note: str | None = None,
) -> SourcedValue:
    """A ``SourcedValue`` anchored to a mirrored OCR text by sha256."""
    return SourcedValue(
        value=value,
        provenance=Provenance(
            source_uri=uri,
            citation_key=CITATION_KEY,
            sha256=sha256,
            method="MinerU OCR of the mirrored PDF",
        ),
        quote=quote,
        note=note,
    )


def _si(value: Any, quote: str, note: str | None = None) -> SourcedValue:
    """A ``SourcedValue`` anchored to the supplementary methods text."""
    return _sv(value, quote, uri=SI_METHODS_MD, sha256=SI_METHODS_MD_SHA256, note=note)


def _xlsx(value: Any, quote: str, sheet: str, note: str | None = None) -> SourcedValue:
    """A ``SourcedValue`` anchored to a cell of the pinned workbook."""
    return SourcedValue(
        value=value,
        provenance=Provenance(
            source_uri=XLSX_RELPATH,
            citation_key=CITATION_KEY,
            sha256=XLSX_SHA256,
            method="openpyxl cell read",
            page=sheet,
        ),
        quote=quote,
        note=note,
    )


_PAPER = Provenance(
    source_uri=PAPER_MD, citation_key=CITATION_KEY, sha256=PAPER_MD_SHA256
)

SOURCED_VALUES: dict[str, SourcedValue] = {
    "sdl_cross": _sv(
        "kinase deletion (NatR) x GST-ORF overexpression array",
        "Kinase deletion mutants (marked with the $NAT^{R}$ cassette) were crossed to "
        "a GST-ORF overexpression array",
    ),
    "sdl_n_samples": _sv(
        8,
        "Screens were performed in a 1536 colony format, where each colony is "
        "represented 4 times on the array, producing 8 replicates per gene.",
        note="eight colonies per kinase/ORF pair; the unit is the pinned colony",
    ),
    "sdl_induction": _sv(
        "2% galactose, 30 C",
        "Gene overexpression was induced by pinning the final haploid array onto "
        "medium containing 2% galactose and plates were then incubated at "
        "$30^{\\circ}\\mathrm{C}$ for 2 days.",
        note="the supplementary methods say 3 days for the galactose plates; the two "
        "disagree, so no duration is stored on the screen records",
    ),
    "sdl_score": _sv(
        "SGA score (epsilon) of colony size",
        "SDL and SDS interactions were scored using the previously described SGA "
        "score method with the assumption that no kinase queries have significant "
        "fitness defects on the final selection plates.",
    ),
    "sdl_cutoff": _sv(
        "|epsilon| >= 0.2, P < 0.05",
        "SDL and SDS interactions were defined as gene pairs that satisfy the "
        "following SGA score cut off: |ε|≥ 0.2, P<0.05 (Table S3).",
        note="Table S3 is the thresholded release; pairs below the cutoff are not "
        "released",
    ),
    "overexpression_plasmid": _sv(
        "multicopy plasmid",
        "Each strain on the array contains a different yeast open reading frame "
        "(ORF) tagged at its amino terminus with GST and expressed from the inducible "
        "GAL promoter on a multicopy plasmid (Sopko et al., 2006a).",
    ),
    "construct_name": _xlsx(
        CONSTRUCT_NAME,
        "MATa; his3∆1 leu2∆0 met15∆0 ura3∆0; pEGH-GAL1/10-GST-ORF-URA3",
        SHEET_STRAINS,
        note="the 'BY4741 +pEGH-GAL-ORF' overexpression array row of Table S2",
    ),
    "background": _xlsx(
        "S288C",
        "S288C",
        SHEET_STRAINS,
        note="the Background column of every strain row of Table S2",
    ),
    "spot_quantification": _sv(
        "quantified spot assay with confidence bins",
        "Spot assays were quantified and assigned confidence scores according to the "
        "calculated standard deviation (Table S4).",
    ),
    "spot_score": _si(
        "difference of observed and expected toxicity",
        "Calculate the difference between the observed and expected toxicity due to "
        "ORF overexpression (ε=Expected toxicity in kinase delete-observed toxicity "
        "in kinase delete).",
        note="the Table S4 header writes '(Obs-Exp)' and the released values are "
        "negative for confirmed pairs; stored as released",
    ),
    "spot_bins": _si(
        "High / Medium / Low",
        "Assign confidence scores based on the standard deviation (SD). For example: "
        "3X SD-high confidence, 2X SD-medium confidence and 1.5X SD-low confidence.",
        note="released per row in Table S4; kept in preprocess/data.csv, not a record "
        "field",
    ),
    "spot_incubation": _sv(
        "30 C, 3 days on galactose",
        "All glucose-containing plates were incubated for 2 days, while "
        "galactose-containing plates were grown for 3 days at "
        "$30^{\\circ}\\mathrm{C}$",
    ),
    "sga_cross": _sv(
        "kinase deletion (NatR) query x haploid deletion array",
        "For analysis of growth defects in double deletion mutants, the "
        "kinaseΔ::NAT$^{R}$ (Table S2) query strains were crossed to the viable "
        "haploid deletion array (Baryshnikova et al., 2010a; Giaever et al., 2002) as "
        "previously described (Baryshnikova et al., 2010a) .",
    ),
    "sga_score": _sv(
        "SGA score (epsilon)",
        "Negative and positive SGA genetic interactions were quantified as described "
        "elsewhere (Baryshnikova et al., 2010b) .",
    ),
    "sga_sources": _sv(
        "45 kinases from Costanzo 2010 plus 30 kinase queries screened here",
        "We included genetic interaction data for 45 kinases from Costanzo et al, "
        "2010 (Costanzo et al., 2010) (37 of which provided SDL interactions) and "
        "performed genome-wide SGA screens for an additional 30 kinase queries (Table "
        "S7, Fig S5).",
        note="Table S7 does not mark which row came from which study",
    ),
}

# --------------------------------------------------------------------------- #
# Media. The supplement prints one synthetic recipe (YNB without amino acids and
# ammonium sulfate, MSG, agar, sugar, a drop-out mix and drugs) and names each plate
# by its drop-outs and drugs.
# --------------------------------------------------------------------------- #
_SYNTHETIC_RECIPE_QUOTE = (
    "1.7 g yeast nitrogen base without amino acids and ammonium sulfate (BD Difco), "
    "1.0 g MSG (L-glutamic acid sodium salt hydrate, Sigma), 20 g bacto agar (for "
    "solid media only), 850 ml distilled water"
)
_DROPOUT_QUOTE = (
    "Drop out mix is created as a combination of all the above amino acids minus the "
    "appropriate selectable supplement. Mix 2g of dry stock is used per litre of "
    "medium."
)
_DRUG_QUOTE = "1ml of each drug is used for 1L of media"
_SCREEN_PLATE_QUOTE = (
    "Pin MATa haploids onto both glucose (SD-Ura/Arg/His/Lys+ canavanine + thialysine "
    "+cloNAT) and galactose (inducing overexpression) plates (SG-Ura/Arg/His/Lys+ "
    "canavanine + thialysine +cloNAT)"
)
_SPOT_PLATE_QUOTE = (
    "Spot 5μl of serial dilutions onto non-inducing (SD-Ura+cloNat) and inducing "
    "(SG-U+cloNat) synthetic solid media."
)

_URA = resolved_compound("uracil")
_ARG = resolved_compound("L-arginine")
_HIS = resolved_compound("L-histidine")
_LYS = resolved_compound("L-lysine")


def _drug(name: str) -> MediaComponent:
    """One selection drug at the supplement's 1 mL of 100 mg/mL stock per liter."""
    return MediaComponent(
        compound=resolved_compound(name),
        role=MediaComponentRole.selection_agent,
        concentration=Concentration(value=100.0, unit=ConcentrationUnit.ug_per_ml),
        provenance=[
            _si(
                "100 mg/L",
                _DRUG_QUOTE,
                note="each drug stock is listed at 100mg/ml in the same section",
            )
        ],
    )


def _galactose(concentration: Concentration | None, note: str) -> MediaComponent:
    """Galactose as the carbon source and inducer of the GAL1/10 promoter."""
    return MediaComponent(
        compound=resolved_compound("galactose"),
        role=MediaComponentRole.carbon_source,
        concentration=concentration,
        provenance=[SOURCED_VALUES["sdl_induction"]],
        note=note,
    )


def _synthetic_plate(
    name: str,
    plate_quote: str,
    *,
    galactose: MediaComponent,
    drugs: Sequence[str],
    dropouts: Sequence[Compound],
) -> Media:
    """A solid galactose plate of the supplement's synthetic (YNB + MSG) recipe."""
    return Media(
        name=name,
        state="solid",
        is_synthetic=True,
        base_medium="SD_MSG",
        components=[
            *SD_MSG.components,
            galactose,
            MediaComponent(
                compound=Compound(name="amino acid supplement powder (drop-out mix)"),
                role=MediaComponentRole.amino_acid,
                concentration=Concentration(value=2.0, unit=ConcentrationUnit.g_per_l),
                definition=ComponentDefinition.composition_deferred,
                provenance=[_si("2 g dry stock per liter", _DROPOUT_QUOTE)],
                note="the complete supplement powder minus the plate's drop-outs",
            ),
            MediaComponent(
                compound=resolved_compound("agar"),
                role=MediaComponentRole.gelling_agent,
                concentration=Concentration(
                    value=2.0, unit=ConcentrationUnit.percent_w_v
                ),
                provenance=[_si("20 g/L", _SYNTHETIC_RECIPE_QUOTE)],
            ),
            *[_drug(drug) for drug in drugs],
        ],
        dropouts=list(dropouts),
        provenance=[
            _si(name, plate_quote),
            _si(
                "YNB without amino acids and ammonium sulfate + MSG",
                _SYNTHETIC_RECIPE_QUOTE,
            ),
        ],
    )


SDL_SCREEN_MEDIA: Media = _synthetic_plate(
    "SG-Ura/Arg/His/Lys+ canavanine + thialysine +cloNAT",
    _SCREEN_PLATE_QUOTE,
    galactose=_galactose(
        Concentration(value=2.0, unit=ConcentrationUnit.percent_w_v),
        "the paper's '2% galactose'; no w/v or v/v basis is written, recorded as w/v",
    ),
    drugs=(
        "L-canavanine",
        "thialysine (S-(2-aminoethyl)-L-cysteine)",
        "nourseothricin (clonNAT)",
    ),
    dropouts=(_URA, _ARG, _HIS, _LYS),
)
"""The final galactose plate of the SDL screen (supplementary methods, step 7)."""

SDL_SPOT_MEDIA: Media = _synthetic_plate(
    "SG-U+cloNat",
    _SPOT_PLATE_QUOTE,
    galactose=_galactose(
        None,
        "the spot-assay section states no galactose percentage for this plate; the "
        "2% sentence quoted here is the screen's",
    ),
    drugs=("nourseothricin (clonNAT)",),
    dropouts=(_URA,),
)
"""The inducing plate of the serial spot dilution confirmation assay."""

SGA_MEDIA: Media = restated(SGA_DM_SELECTION, SOURCED_VALUES["sga_cross"])
"""Table S7's medium: the paper prints none and defers the SGA method to Baryshnikova
2010, so the library's SGA double-mutant selection medium is restated with the paper's
own deferring sentence."""

_PLACEMENT_GAP = ProvenanceGap(
    field="placement",
    reason=ProvenanceGapReason.not_released_by_primary,
    looked_in=_PAPER,
    note="the GST-ORF plasmids are the Sopko 2006 / Zhu 2000 pEGH collection; neither "
    "the paper nor its supplement deposits a construct sequence, so there is no "
    "contig to place the ORF on",
)
_SPOT_P_GAP = ProvenanceGap(
    field="gene_interaction_p_value",
    reason=ProvenanceGapReason.not_reported_by_primary,
    looked_in=_PAPER,
    note="Table S4 releases a confidence bin (High/Medium/Low, from the SD of the "
    "quantified spot assays), not a p-value",
)
_SPOT_N_GAP = ProvenanceGap(
    field="n_samples",
    reason=ProvenanceGapReason.not_reported_by_primary,
    looked_in=_PAPER,
    note="five serial dilutions are averaged per strain; the number of independent "
    "transformants or cultures per pair is not stated",
)
_SGA_N_GAP = ProvenanceGap(
    field="n_samples",
    reason=ProvenanceGapReason.not_reported_by_primary,
    looked_in=_PAPER,
    note="the paper states no replicate design for the SGA screens and defers the "
    "scoring to Baryshnikova 2010; Table S7 pools this study's 30 queries with "
    "Costanzo 2010 rows without marking them",
)
_SGA_TEMPERATURE_GAP = ProvenanceGap(
    field="temperature",
    reason=ProvenanceGapReason.not_reported_by_primary,
    looked_in=_PAPER,
    note="no incubation temperature is stated for the SGA double-mutant screens; the "
    "method is deferred to Baryshnikova 2010",
)


# --------------------------------------------------------------------------- #
# Rows as the workbook prints them.
# --------------------------------------------------------------------------- #
class _Row(BaseModel):
    """One released row; ``row_index`` is the 1-based sheet row."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    row_index: int


class SdlRow(_Row):
    """A Table S3 row: kinase deletion, overexpressed ORF, ε-score and p-value."""

    kinase_orf: str
    kinase_gene: str
    sdl_orf: str
    sdl_gene: str
    score: float
    p_value: float


class SpotRow(_Row):
    """A Table S4 row that carries a number: the spot-dilution difference and its bin."""

    kinase_orf: str
    kinase_gene: str
    sdl_orf: str
    sdl_gene: str
    score: float
    confidence_bin: str


class HeldOutSpotRow(_Row):
    """A Table S4 row whose value and bin cells are a citation, not a measurement."""

    kinase_orf: str
    kinase_gene: str
    sdl_orf: str
    sdl_gene: str
    value_cell: str
    bin_cell: str


class ConditionalRow(_Row):
    """A Table S6 row: a confirmed conditional SDL hit with no released value."""

    heading: str
    sdl_orf: str
    sdl_gene: str


class SgaRow(_Row):
    """A Table S7 row: query strain cell, array ORF, SGA score and p-value."""

    query_cell: str
    query_gene: str
    array_orf: str
    array_gene: str
    score: float
    p_value: float
    kinase_side: str


class ReleaseAccounting(BaseModel):
    """Released rows, stored records and every difference, per store."""

    model_config = ConfigDict(extra="forbid")

    dataset_name: str
    sheet: str
    workbook_sha256: str
    n_released_rows: int
    n_stored: int
    n_held_out: int
    held_out_rule: str | None
    held_out_rows: list[dict[str, Any]]
    n_pairs_on_more_than_one_row: int
    n_rows_beyond_first_of_pair: int
    duplicate_rule: str
    n_related_rows_not_stored: int
    related_rows_rule: str | None
    related_rows: list[dict[str, Any]]


class PrintedTwiceRow(BaseModel):
    """A Table S7 row that prints an earlier row's measurement again; no record."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    row_index: int
    query_cell: str
    query_gene: str
    array_orf: str
    array_gene: str
    score: float
    p_value: float
    kinase_side: str
    repeats_row_index: int
    repeats_kinase_side: str
    reason: str


class DroppedRecords(BaseModel):
    """``preprocess/dropped_records.json``: released rows that build no record."""

    model_config = ConfigDict(extra="forbid")

    dataset_name: str
    sheet: str
    workbook_sha256: str
    source_records: int
    kept_records: int
    dropped_records: int
    rule: str
    rows: list[PrintedTwiceRow]


def _sheet(path: str | Path, sheet: str) -> list[tuple[Any, ...]]:
    """Every row of one sheet of the workbook, as cell values."""
    workbook = openpyxl.load_workbook(path, read_only=True, data_only=True)
    rows = [tuple(row) for row in workbook[sheet].iter_rows(values_only=True)]
    workbook.close()
    return rows


def _body(
    rows: Sequence[tuple[Any, ...]], header: tuple[str, ...]
) -> list[tuple[int, tuple[Any, ...]]]:
    """The non-empty rows under the one row that equals ``header``, with sheet rows."""
    width = len(header)
    at = [i for i, row in enumerate(rows) if tuple(row[:width]) == header]
    if len(at) != 1:
        raise ValueError(f"expected one header row {header}, found {len(at)}")
    return [
        (i + 1, row)
        for i, row in enumerate(rows)
        if i > at[0] and row[0] not in (None, "")
    ]


def _text(cell: Any, what: str, row_index: int) -> str:
    """A released text cell, verbatim; a non-string cell is a broken sheet."""
    if not isinstance(cell, str) or not cell:
        raise ValueError(f"row {row_index}: {what} is not text: {cell!r}")
    return cell


def _number(cell: Any, what: str, row_index: int) -> float:
    """A released numeric cell as a float; a text cell is a broken sheet."""
    if isinstance(cell, bool) or not isinstance(cell, int | float):
        raise ValueError(f"row {row_index}: {what} is not a number: {cell!r}")
    return float(cell)


def read_sdl_screen(path: str | Path) -> list[SdlRow]:
    """Table S3, one ``SdlRow`` per released row, in sheet order."""
    return [
        SdlRow(
            row_index=i,
            kinase_orf=_text(row[0], "Kinase (ORF)", i),
            kinase_gene=_text(row[1], "Kinase (Gene)", i),
            sdl_orf=_text(row[2], "SDL (ORF)", i),
            sdl_gene=_text(row[3], "SDL (Gene)", i),
            score=_number(row[4], "ε-Score", i),
            p_value=_number(row[5], "P-Value", i),
        )
        for i, row in _body(_sheet(path, SHEET_SDL), SDL_HEADER)
    ]


def read_sdl_spot(path: str | Path) -> tuple[list[SpotRow], list[HeldOutSpotRow]]:
    """Table S4 split into rows with a number and rows that print a citation instead."""
    kept: list[SpotRow] = []
    held: list[HeldOutSpotRow] = []
    for i, row in _body(_sheet(path, SHEET_SPOT), SPOT_HEADER):
        names = {
            "kinase_orf": _text(row[0], "Kinase (ORF)", i),
            "kinase_gene": _text(row[1], "Kinase (Gene)", i),
            "sdl_orf": _text(row[2], "SDL (ORF)", i),
            "sdl_gene": _text(row[3], "SDL (Gene)", i),
        }
        if row[4] == SPOT_NO_VALUE_CELL:
            held.append(
                HeldOutSpotRow(
                    row_index=i,
                    value_cell=row[4],
                    bin_cell=_text(row[5], "Confidence Bin", i),
                    **names,
                )
            )
            continue
        confidence_bin = _text(row[5], "Confidence Bin", i)
        if confidence_bin not in SPOT_BINS:
            raise ValueError(f"row {i}: unknown confidence bin {confidence_bin!r}")
        kept.append(
            SpotRow(
                row_index=i,
                score=_number(row[4], "Raw difference", i),
                confidence_bin=confidence_bin,
                **names,
            )
        )
    return kept, held


def read_conditional_sdl(path: str | Path) -> list[ConditionalRow]:
    """Table S6's two hit lists, each row under the heading it sits below."""
    out: list[ConditionalRow] = []
    heading: str | None = None
    for i, row in enumerate(_sheet(path, SHEET_CONDITIONAL), start=1):
        cell = row[0]
        if cell in CONDITIONAL_HEADINGS:
            heading = cell
            continue
        if cell in (None, "") or heading is None:
            continue
        out.append(
            ConditionalRow(
                row_index=i,
                heading=heading,
                sdl_orf=_text(cell, "ORF", i),
                sdl_gene=_text(row[1], "gene", i),
            )
        )
    return out


def read_sga(path: str | Path) -> list[SgaRow]:
    """Table S7, one ``SgaRow`` per released row, in sheet order."""
    out: list[SgaRow] = []
    for i, row in _body(_sheet(path, SHEET_SGA), SGA_HEADER):
        kinase_side = _text(row[6], "Kinase query or array?", i)
        if kinase_side not in KINASE_SIDES:
            raise ValueError(f"row {i}: unknown kinase side {kinase_side!r}")
        out.append(
            SgaRow(
                row_index=i,
                query_cell=_text(row[0], "Query ORF", i),
                query_gene=_text(row[1], "Query gene name", i),
                array_orf=_text(row[2], "Array ORF", i),
                array_gene=_text(row[3], "Array gene name", i),
                score=_number(row[4], "SGA score", i),
                p_value=_number(row[5], "p-value", i),
                kinase_side=kinase_side,
            )
        )
    return out


def _pair_repeats(pairs: Sequence[tuple[str, str]]) -> tuple[int, int]:
    """(pairs printed on more than one row, rows beyond the first of such a pair)."""
    counts = Counter(pairs)
    repeated = [n for n in counts.values() if n > 1]
    return len(repeated), sum(n - 1 for n in repeated)


def sga_measurement_repeats(rows: Sequence[SgaRow]) -> list[list[SgaRow]]:
    """Groups of Table S7 rows equal in every cell a record is built from.

    The cells are the query strain, both gene names, the array ORF, the SGA score and
    the p-value. ``kinase_side`` is not one of them: it labels the kinase block a row is
    listed under, not the cross (module docstring). Groups come in sheet order.
    """
    groups: dict[tuple[Any, ...], list[SgaRow]] = {}
    for row in rows:
        key = (
            row.query_cell,
            row.query_gene,
            row.array_orf,
            row.array_gene,
            row.score,
            row.p_value,
        )
        groups.setdefault(key, []).append(row)
    return [group for group in groups.values() if len(group) > 1]


def split_printed_twice(
    rows: Sequence[SgaRow],
) -> tuple[list[SgaRow], list[PrintedTwiceRow]]:
    """Table S7 rows that build a record, and the rows that print one again.

    Within each group of ``sga_measurement_repeats`` the first printed row is kept and
    every later row is returned as a ``PrintedTwiceRow`` naming the row it repeats.
    Kept rows stay in sheet order.
    """
    dropped: list[PrintedTwiceRow] = []
    for first, *later in sga_measurement_repeats(rows):
        dropped.extend(
            PrintedTwiceRow(
                row_index=row.row_index,
                query_cell=row.query_cell,
                query_gene=row.query_gene,
                array_orf=row.array_orf,
                array_gene=row.array_gene,
                score=row.score,
                p_value=row.p_value,
                kinase_side=row.kinase_side,
                repeats_row_index=first.row_index,
                repeats_kinase_side=first.kinase_side,
                reason=SGA_PRINTED_TWICE_RULE,
            )
            for row in later
        )
    dropped.sort(key=lambda row: row.row_index)
    gone = {row.row_index for row in dropped}
    return [row for row in rows if row.row_index not in gone], dropped


# --------------------------------------------------------------------------- #
# Record parts.
# --------------------------------------------------------------------------- #
def kinase_deletion(orf: str, gene: str) -> SgaNatMxDeletionPerturbation:
    """The NatR kinase deletion query; the released ORF cell is the strain id."""
    return SgaNatMxDeletionPerturbation(
        systematic_gene_name=orf, perturbed_gene_name=gene, strain_id=orf
    )


def gst_orf_overexpression(orf: str, gene: str) -> GeneAdditionPerturbation:
    """An extra native copy of ``orf`` as GAL1/10-GST-ORF on the pEGH plasmid.

    ``orf`` is the workbook cell verbatim, so the two asterisked cells of Table S3
    stay asterisked. The construct sequence is a typed gap.
    """
    return GeneAdditionPerturbation(
        systematic_gene_name=orf,
        gene_namespace="scerevisiae_s288c_sgd_systematic",
        perturbed_gene_name=gene,
        source_organism="Saccharomyces cerevisiae",
        is_heterologous=False,
        localization=Localization.episomal_replicon,
        replicon_statement="multicopy plasmid",
        construct_name=CONSTRUCT_NAME,
        placement=None,
        provenance_gaps=[_PLACEMENT_GAP],
    )


def sga_query(
    cell: str, gene: str
) -> SgaNatMxDeletionPerturbation | SgaDampPerturbation | SgaTsAllelePerturbation:
    """The query strain of a Table S7 row, read off the released cell's suffix.

    A bare ORF is a NatR deletion query, ``_damp`` a DAmP allele and ``_tsq<N>`` a
    temperature-sensitive allele (the Costanzo strain-id convention the table reuses).
    A cell of any other form raises: nothing is guessed.
    """
    match = _QUERY_RE.match(cell)
    if match is None:
        raise ValueError(f"Table S7 query cell of unknown form: {cell!r}")
    orf, suffix = match.group(1), match.group(2)
    if suffix is None:
        return SgaNatMxDeletionPerturbation(
            systematic_gene_name=orf, perturbed_gene_name=gene, strain_id=cell
        )
    if suffix == "damp":
        return SgaDampPerturbation(
            systematic_gene_name=orf, perturbed_gene_name=gene, strain_id=cell
        )
    return SgaTsAllelePerturbation(
        systematic_gene_name=orf, perturbed_gene_name=gene, strain_id=cell
    )


def _publication() -> Publication:
    return Publication(
        pubmed_id=PMID,
        pubmed_url=f"https://pubmed.ncbi.nlm.nih.gov/{PMID}/",
        doi=DOI,
        doi_url=f"https://doi.org/{DOI}",
    )


def _genome_reference() -> ReferenceGenome:
    return ReferenceGenome(
        species="Saccharomyces cerevisiae",
        strain="S288C",
        assembly_set=SGD_S288C_R64,
        assembly_accession=SGD_S288C_R64_GENBANK_ACCESSION,
    )


def raw_mirror_dir(data_root: str | None = None) -> Path:
    """``$DATA_ROOT/torchcell-raw/<citation key>``."""
    root = data_root if data_root is not None else os.environ["DATA_ROOT"]
    return Path(root) / "torchcell-raw" / CITATION_KEY


class _Sharifpoor2012Base(ExperimentDataset):
    """Shared retrieval, record assembly and ledgers of the three Sharifpoor stores."""

    organism = Organism.scerevisiae

    def __init__(
        self,
        root: str,
        io_workers: int = 0,
        transform: Callable[..., Any] | None = None,
        pre_transform: Callable[..., Any] | None = None,
        genome: Any | None = None,
        **kwargs: Any,
    ) -> None:
        """Initialize the dataset. ``genome`` is accepted for the registry's uniform
        constructor and never read: no identifier is resolved at load time.
        """
        self.genome = genome
        super().__init__(root, io_workers, transform, pre_transform, **kwargs)

    @property
    def experiment_class(self) -> type[Experiment]:
        """Experiment schema class produced by this dataset."""
        return GeneInteractionExperiment

    @property
    def reference_class(self) -> type[ExperimentReference]:
        """Experiment-reference schema class produced by this dataset."""
        return GeneInteractionExperimentReference

    @property
    def raw_file_names(self) -> list[str]:
        """The supplementary workbook required before processing."""
        return [XLSX_NAME]

    def download(self) -> None:
        """Link the workbook from the sha256-verified raw mirror; no network path."""
        os.makedirs(self.raw_dir, exist_ok=True)
        dest = osp.join(self.raw_dir, XLSX_NAME)
        if osp.exists(dest):
            return
        source = raw_mirror_dir() / XLSX_RELPATH
        if not source.exists():
            raise FileNotFoundError(
                f"raw mirror file {source} is absent; it is {XLSX_ORIGINAL_NAME} "
                f"(sha256 {XLSX_SHA256}), retrieved once from the Internet Archive "
                "copy of the Genome Research supplement"
            )
        link_verified(source, dest, XLSX_SHA256)
        log.info("Linked %s from the raw mirror (sha256 verified)", XLSX_NAME)

    def _record(
        self,
        genotype: Genotype,
        environment: Environment,
        phenotype: GeneInteractionPhenotype,
    ) -> tuple[
        GeneInteractionExperiment, GeneInteractionExperimentReference, Publication
    ]:
        """One experiment with its reference (interaction 0 by definition)."""
        experiment = GeneInteractionExperiment(
            dataset_name=self.name,
            genotype=genotype,
            environment=environment,
            phenotype=phenotype,
        )
        reference = GeneInteractionExperimentReference(
            dataset_name=self.name,
            genome_reference=_genome_reference(),
            environment_reference=environment.model_copy(),
            phenotype_reference=GeneInteractionPhenotype(
                gene_interaction=0.0, gene_interaction_p_value=None, graph_level="edge"
            ),
        )
        return experiment, reference, _publication()

    def _write_store(
        self, records: Sequence[tuple[Experiment, ExperimentReference, Publication]]
    ) -> None:
        """Write the records LMDB, one key per released row in sheet order."""
        os.makedirs(self.processed_dir, exist_ok=True)
        env, interned_env = self._open_write_lmdb(osp.join(self.processed_dir, "lmdb"))
        # LIFO exit: the interned txn commits before the records txn (crash safety).
        with env.begin(write=True) as txn, interned_env.begin(write=True) as itxn:
            for idx, (experiment, reference, publication) in enumerate(records):
                txn.put(
                    f"{idx}".encode(),
                    self._intern_record(experiment, reference, publication, itxn),
                )
        env.close()
        interned_env.close()
        log.info("%s: wrote %d records", self.name, len(records))

    def _write_ledgers(
        self,
        accounting: ReleaseAccounting,
        header: Sequence[str],
        table: Sequence[Sequence[Any]],
        sourced_values: dict[str, SourcedValue] | None = None,
    ) -> None:
        """``preprocess/``: the stored rows as CSV, the accounting and the quotes.

        ``sourced_values`` defaults to this module's ``SOURCED_VALUES``; a store built
        from another table of the workbook passes its own.
        """
        os.makedirs(self.preprocess_dir, exist_ok=True)
        with open(osp.join(self.preprocess_dir, "data.csv"), "w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(header)
            writer.writerows(table)
        with open(osp.join(self.preprocess_dir, "release_accounting.json"), "w") as f:
            f.write(accounting.model_dump_json(indent=2))
        payload = {
            key: value.model_dump(mode="json")
            for key, value in sorted(
                (SOURCED_VALUES if sourced_values is None else sourced_values).items()
            )
        }
        with open(osp.join(self.preprocess_dir, "sourced_values.json"), "w") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)

    def preprocess_raw(self, df: Any, preprocess: dict[str, Any] | None = None) -> Any:
        """Preprocessing is handled inside process() for this dataset."""
        return df

    def create_experiment(self) -> None:
        """Records are assembled per row inside process()."""
        raise NotImplementedError


@register_dataset
class SdlSharifpoor2012Dataset(_Sharifpoor2012Base):
    """Table S3: kinase deletion x GST-ORF overexpression SGA scores (934 rows)."""

    organism = Organism.scerevisiae

    def __init__(
        self, root: str = "data/torchcell/sdl_sharifpoor2012", **kwargs: Any
    ) -> None:
        """Initialize the screen store."""
        super().__init__(root, **kwargs)

    @staticmethod
    def _environment() -> Environment:
        return Environment(
            media=SDL_SCREEN_MEDIA.model_copy(), temperature=Temperature(value=30.0)
        )

    @post_process
    def process(self) -> None:
        """Verify the workbook pin, then store every Table S3 row as a record."""
        verify_raw_files(self.raw_dir, {XLSX_NAME: XLSX_SHA256})
        path = osp.join(self.raw_dir, XLSX_NAME)
        rows = read_sdl_screen(path)
        conditional = read_conditional_sdl(path)
        n_samples = int(SOURCED_VALUES["sdl_n_samples"].value)
        records = [
            self._record(
                Genotype(
                    perturbations=[
                        kinase_deletion(row.kinase_orf, row.kinase_gene),
                        gst_orf_overexpression(row.sdl_orf, row.sdl_gene),
                    ]
                ),
                self._environment(),
                GeneInteractionPhenotype(
                    gene_interaction=row.score,
                    gene_interaction_p_value=row.p_value,
                    graph_level="edge",
                    n_samples=n_samples,
                    sample_unit=SampleUnit.colony,
                ),
            )
            for row in rows
        ]
        self._write_store(records)
        n_pairs, n_extra = _pair_repeats([(r.kinase_orf, r.sdl_orf) for r in rows])
        self._write_ledgers(
            ReleaseAccounting(
                dataset_name=self.name,
                sheet=SHEET_SDL,
                workbook_sha256=XLSX_SHA256,
                n_released_rows=len(rows),
                n_stored=len(records),
                n_held_out=0,
                held_out_rule=None,
                held_out_rows=[],
                n_pairs_on_more_than_one_row=n_pairs,
                n_rows_beyond_first_of_pair=n_extra,
                duplicate_rule=DUPLICATE_RULE,
                n_related_rows_not_stored=len(conditional),
                related_rows_rule=HELD_OUT_CONDITIONAL_RULE,
                related_rows=[row.model_dump() for row in conditional],
            ),
            ("row_index", *SDL_HEADER),
            [
                (
                    r.row_index,
                    r.kinase_orf,
                    r.kinase_gene,
                    r.sdl_orf,
                    r.sdl_gene,
                    r.score,
                    r.p_value,
                )
                for r in rows
            ],
        )


@register_dataset
class SdlSpotAssaySharifpoor2012Dataset(_Sharifpoor2012Base):
    """Table S4: quantified spot-dilution confirmation of SDL pairs (626 of 691 rows)."""

    organism = Organism.scerevisiae

    def __init__(
        self, root: str = "data/torchcell/sdl_spot_assay_sharifpoor2012", **kwargs: Any
    ) -> None:
        """Initialize the spot-assay store."""
        super().__init__(root, **kwargs)

    @staticmethod
    def _environment() -> Environment:
        return Environment(
            media=SDL_SPOT_MEDIA.model_copy(),
            temperature=Temperature(value=30.0),
            duration_hours=72.0,
        )

    @post_process
    def process(self) -> None:
        """Verify the workbook pin, then store every Table S4 row that has a value."""
        verify_raw_files(self.raw_dir, {XLSX_NAME: XLSX_SHA256})
        rows, held = read_sdl_spot(osp.join(self.raw_dir, XLSX_NAME))
        records = [
            self._record(
                Genotype(
                    perturbations=[
                        kinase_deletion(row.kinase_orf, row.kinase_gene),
                        gst_orf_overexpression(row.sdl_orf, row.sdl_gene),
                    ]
                ),
                self._environment(),
                GeneInteractionPhenotype(
                    gene_interaction=row.score,
                    gene_interaction_p_value=None,
                    graph_level="edge",
                    provenance_gaps=[_SPOT_P_GAP, _SPOT_N_GAP],
                ),
            )
            for row in rows
        ]
        self._write_store(records)
        n_pairs, n_extra = _pair_repeats([(r.kinase_orf, r.sdl_orf) for r in rows])
        self._write_ledgers(
            ReleaseAccounting(
                dataset_name=self.name,
                sheet=SHEET_SPOT,
                workbook_sha256=XLSX_SHA256,
                n_released_rows=len(rows) + len(held),
                n_stored=len(records),
                n_held_out=len(held),
                held_out_rule=HELD_OUT_SPOT_RULE,
                held_out_rows=[row.model_dump() for row in held],
                n_pairs_on_more_than_one_row=n_pairs,
                n_rows_beyond_first_of_pair=n_extra,
                duplicate_rule=DUPLICATE_RULE,
                n_related_rows_not_stored=0,
                related_rows_rule=None,
                related_rows=[],
            ),
            ("row_index", *SPOT_HEADER),
            [
                (
                    r.row_index,
                    r.kinase_orf,
                    r.kinase_gene,
                    r.sdl_orf,
                    r.sdl_gene,
                    r.score,
                    r.confidence_bin,
                )
                for r in rows
            ],
        )


@register_dataset
class DmiSharifpoor2012Dataset(_Sharifpoor2012Base):
    """Table S7: kinome double-mutant SGA scores, |ε| >= 0.08 and P < 0.05 (7,391 records)."""

    organism = Organism.scerevisiae

    def __init__(
        self, root: str = "data/torchcell/dmi_sharifpoor2012", **kwargs: Any
    ) -> None:
        """Initialize the SGA store."""
        super().__init__(root, **kwargs)

    @staticmethod
    def _environment() -> Environment:
        return Environment(
            media=SGA_MEDIA.model_copy(),
            temperature=None,
            provenance_gaps=[_SGA_TEMPERATURE_GAP],
        )

    @post_process
    def process(self) -> None:
        """Verify the workbook pin, then store one record per Table S7 measurement.

        A row that prints an earlier row's measurement again builds no record; it is
        written to ``preprocess/dropped_records.json`` (``split_printed_twice``).
        """
        verify_raw_files(self.raw_dir, {XLSX_NAME: XLSX_SHA256})
        released = read_sga(osp.join(self.raw_dir, XLSX_NAME))
        rows, printed_twice = split_printed_twice(released)
        records = [
            self._record(
                Genotype(
                    perturbations=[
                        sga_query(row.query_cell, row.query_gene),
                        SgaKanMxDeletionPerturbation(
                            systematic_gene_name=row.array_orf,
                            perturbed_gene_name=row.array_gene,
                            strain_id=row.array_orf,
                        ),
                    ]
                ),
                self._environment(),
                GeneInteractionPhenotype(
                    gene_interaction=row.score,
                    gene_interaction_p_value=row.p_value,
                    graph_level="edge",
                    provenance_gaps=[_SGA_N_GAP],
                ),
            )
            for row in rows
        ]
        self._write_store(records)
        n_pairs, n_extra = _pair_repeats([(r.query_cell, r.array_orf) for r in rows])
        self._write_ledgers(
            ReleaseAccounting(
                dataset_name=self.name,
                sheet=SHEET_SGA,
                workbook_sha256=XLSX_SHA256,
                n_released_rows=len(released),
                n_stored=len(records),
                n_held_out=len(printed_twice),
                held_out_rule=SGA_PRINTED_TWICE_RULE,
                held_out_rows=[row.model_dump() for row in printed_twice],
                n_pairs_on_more_than_one_row=n_pairs,
                n_rows_beyond_first_of_pair=n_extra,
                duplicate_rule=SGA_DUPLICATE_RULE,
                n_related_rows_not_stored=0,
                related_rows_rule=None,
                related_rows=[],
            ),
            ("row_index", *SGA_HEADER, "kinase_side"),
            [
                (
                    r.row_index,
                    r.query_cell,
                    r.query_gene,
                    r.array_orf,
                    r.array_gene,
                    r.score,
                    r.p_value,
                    r.kinase_side,
                )
                for r in rows
            ],
        )
        dropped = DroppedRecords(
            dataset_name=self.name,
            sheet=SHEET_SGA,
            workbook_sha256=XLSX_SHA256,
            source_records=len(released),
            kept_records=len(records),
            dropped_records=len(printed_twice),
            rule=SGA_PRINTED_TWICE_RULE,
            rows=printed_twice,
        )
        with open(osp.join(self.preprocess_dir, "dropped_records.json"), "w") as f:
            f.write(dropped.model_dump_json(indent=2))


def main() -> None:
    """Build/load the three stores for interactive debugging."""
    from dotenv import load_dotenv

    load_dotenv()
    data_root = os.environ["DATA_ROOT"]
    for cls, folder in (
        (SdlSharifpoor2012Dataset, "sdl_sharifpoor2012"),
        (SdlSpotAssaySharifpoor2012Dataset, "sdl_spot_assay_sharifpoor2012"),
        (DmiSharifpoor2012Dataset, "dmi_sharifpoor2012"),
    ):
        dataset = cls(root=osp.join(data_root, "data/torchcell", folder))
        print(f"{folder} len = {len(dataset)}")
        print(dataset[0])


if __name__ == "__main__":
    main()
