# torchcell/datasets/scerevisiae/pereira2014
# [[torchcell.datasets.scerevisiae.pereira2014]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/datasets/scerevisiae/pereira2014
# Test file: tests/torchcell/datasets/scerevisiae/test_pereira2014.py
r"""Pereira 2014 wheat-straw / synthetic hydrolysate susceptibility screen.

Pereira et al. 2014 (J Ind Microbiol Biotechnol 41:1753, doi:10.1007/s10295-014-1519-z)
spotted the EUROSCARF BY4741 haploid single-deletion collection onto two solid media and
scored each mutant against the parental strain after 72 h at 30 C:

- **WSH**, an industrial wheat straw hydrolysate (the hemicellulosic liquor of a 180 C
  autohydrolysis, pH adjusted to 4.5 with NaOH, plus glucose and the four auxotrophy
  supplements), and
- **SH**, a synthetic hydrolysate (the MM4 minimal medium plus 30 mM acetic acid, 4.5 mM
  furfural and 0.67 mM HMF, the concentrations HPLC found in the WSH).

RELEASE -- two supplementary spreadsheets, each ONE sheet listing only the susceptible
mutants, grouped under functional-category header rows: Table S1 (``si1.xlsx``, WSH,
241 scored rows: 199 ``-`` and 42 ``--``) and Table S2 (``si2.xlsx``, SH, 216 scored
rows: 183 ``-`` and 33 ``--``); and the paper's own Table 1, 29 mutants with a WSH and
an SH call each (58 cells: 41 ``-``, 5 ``--`` and 12 ``(n.i)``), quoted verbatim from
the pinned ``paper.md`` (``_TABLE_1_HTML``). 467 records: one per scored row, less the
2 rows the source printed twice (455), and one per Table 1 cell that reprints no sheet
row (12 of 58; below). Table 1 is the only place a named mutant is called ``n.i``; the other
strains that showed no inhibition are not released (the paper gives only
"approximately 5,100 mutants"), so no further ``n.i`` record is invented. The abstract
and Results say 242 WSH determinants; the sheet carries 241 scored rows (240 distinct
tokens), and the file is what is stored.

TABLE 1 AGAINST THE SUPPLEMENT -- Table 1 reprints, for 29 mutants, calls the same
paper already releases in Tables S1 and S2. Owner ruling 2026-12-17 (relayed by the
coordinator): a within-paper reprint is the same measurement printed again and gets no
second record. The rule is ``split_table_1_reprints``: a Table 1 cell builds no record
when a KEPT sheet row of the same medium carries the same released token, compared
IGNORING LETTER CASE, and the same grade; it is ledgered in ``printed_twice`` against
that sheet row with the reason ``TABLE_1_REPRINT_REASON``. No genome or alias table is
consulted, so any difference in spelling other than case is no match.

ASSUMPTION, ruled by the owner on 2026-12-17 ("i think we do need to match and leave
comment on dataset with this assumption"): a Table 1 token and a sheet token that
differ only in letter case name ONE mutant. Measured on the pinned release, ignoring case
creates exactly ONE match that exact comparison does not: Table 1's ``-`` for RPL13B on
SH against Table S2 row 156, which prints ``RPL13b`` with the same ``-``. No other Table
1 token matches a sheet token only once case is ignored, on either medium and under any
grade, and no two kept rows of one sheet differ only in case. That cell builds no
record, the stored record is the Table S2 row under its released ``RPL13b``, and its
ledger reason names both spellings and the ruling. Before the ruling it was a separate
record and a disagreement.

On the pinned release 46 of the 58 cells are reprints (26 WSH, 20 SH) and 12 stay
records: the twelve ``(n.i)`` calls, which no sheet prints. Three of them disagree with
the supplementary table of the same medium and are stored as printed, beside the
supplementary rows: ``(n.i)`` for PPT2 and SSQ1 on WSH and for BUD21 on SH, which Tables
S1 and S2 list as ``-``. The ledger names all three. A Table 1 record carries
``identifier_kind`` from its own column header ("Gene name"), a supplementary record
from the sheets' ("Gene/ORF name").

READOUT -- an ORDINAL susceptibility grade, stored as ``MeasurementType.ordinal`` on the
served ``EnvironmentResponsePhenotype`` exactly as the Mota 2024 screen from the same
group is: the rank rides on ``environment_response`` (``-`` = 1.0, ``--`` = 2.0), the
shared call on ``category`` (``reduced`` / ``severely_reduced``, ``_SCORING``) and the
source's own symbol on ``category_label``. The reference is the PARENTAL BY4741 on the
same plate, whose call the paper writes ``n.i`` (no inhibition, ``_NO_INHIBITION``):
rank 0.0, ``no_change``. No schema symbol is added.

ENVIRONMENT -- two media of the shared library (``torchcell.datamodels.media``, keys
``WSH_AGAR_PEREIRA2014`` and ``MM4_AGAR_PEREIRA2014``, each its own base), composition
sourced sentence by sentence.
``PEREIRA_WSH_AGAR`` is natural and undefined at its core (the liquor is one
``intrinsically_undefined`` component), with the stated supplements, the 2 % agar and the
three inhibitors the paper measured in it as components; its pH 4.5 is a typed
``EnvironmentPhysicalPerturbation(factor=ph, agent=sodium hydroxide)``.
``PEREIRA_MM4_AGAR`` is the defined MM4 base with agar, and on it the three SH
inhibitors are ``SmallMoleculePerturbation`` at their stated millimolar doses. The paper
states no pH for the SH plates (pH 4.5 is stated for the liquid MM4 pre-culture and for
the WSH), so the SH environment carries no pH perturbation. Both perturbation sets ride
on the treated AND the reference environment: the comparator is the parental strain on
the same medium (``_COMPARATOR``).

REPLICATES -- "At least two independent replicates" gives a lower bound and no
per-record count, and a single call carries no companion statistic to back-solve from,
so ``n_samples`` is the conservative lower end, 2 (``_REPLICATES``).

GENE IDENTITY -- every scored row is one record under its ``Gene/ORF name`` cell,
verbatim after stripping surrounding whitespace (17 cells of Table S2 carry a leading
or trailing space). A token in the S288C systematic form goes on
``KanMxDeletionPerturbation``; any other token (a gene symbol, or the sheets'
lower-case-strand spellings such as ``YDL009c``) goes on
``ReleasedIdentifierPerturbation`` as released. No genome is consulted and no row is
renamed, merged or dropped for its name.

ROWS PRINTED TWICE are stored ONCE (owner ruling 2026-12-17, relayed by the
coordinator: "yes we shouldn't be too literal and store duplicates"). The rule is
``split_printed_twice``: within one sheet, a scored row equal to an EARLIER row in the
gene token and the grade, the cells that describe the measurement, builds no record; the
first printed row's record is the measurement. The functional heading above a row is
layout (the authors' grouping of the gene, below) and does not enter the comparison. A
token listed again under a DIFFERENT grade is a second released value and stays a
second record. In the pinned sheets the rule drops exactly 2 rows, both ``PPT2``, each
listed in ``printed_twice`` of the ledger beside ``processed/`` with its sheet, row,
grade, heading, and the row and heading it repeats.

THE PPT2 REPETITIONS ARE ONE MEASUREMENT PRINTED TWICE, and nothing in the release says
otherwise (checked cell by cell against the pinned sheets, 2026-12-17). PPT2 is the only
token either sheet lists twice. Both sheets span columns A to W and populate three of
them on a gene row: A ``Gene/ORF name``, B ``Cellular function`` (merged across B:J) and
K ``Susceptibility level``; no cell outside A, B and K holds a value anywhere in either
sheet. Table S1 (``si1.xlsx``) sheet rows 117 and 141 are EQUAL in all 23 cells A:W
(``PPT2``, the byte-identical description "Phosphopantetheine:protein transferase
(PPTase), activates mitochondrial acyl carrier protein (Acp1p) by
phosphopantetheinylation", grade ``-``, every other cell empty, no fill, number format
``General`` throughout); Table S2 (``si2.xlsx``) rows 110 and 134 are the same pair. What
differs is only the category heading row above each: S1 rows 110 and 134, S2 rows 104
and 127, "Mitochondrial function" against "Intracellular traficking and protein
sorting". The heading is the authors' annotation of the GENE, assigned after the screen,
and names no second strain, plate or grade: "Groups of genes that are overrepresented in
our dataset, compared to yeast genome, were assigned to determined functional groups
using the GOToolBox tool", and "Table S1 (Additional File 1, Supplementary Material) was
put together, in which the 242 genes were grouped according to their biological
functions". The paper's own category totals count PPT2 in both groups: "intracellular
trafficking (34 genes)" equals the 34 scored rows under Table S1's trafficking heading,
PPT2 among them. Table 1 lists PPT2 once.
The consequence: Table S1 row 141 and Table S2 row 134 build no record (before this
change the store held both printings, whose PPT2 pairs shared one content id: LMDB keys
89 and 107 on WSH, 323 and 341 on SH). With the 46 Table 1 reprints also ledgered, the
store holds 467 records with no two byte-identical. The heading is not stored as a
discriminator, because it describes the gene and not the measurement.

NOT STORED, because it is not a measurement: the "Cellular function" and
"Description" columns and the functional-category header rows (20 in Table S1, 19 in
Table S2, 5 in Table 1), which are the authors' SGD-derived annotation of the gene. ``si3.pdf`` (Figure S1, a Venn diagram)
carries no per-record data and is not consumed.

DATA SOURCE -- the Springer ESM spreadsheets, held in
``$DATA_ROOT/torchcell-raw/pereiraGenomewideScreeningSaccharomyces2014/si/`` and
sha256-pinned here. A build reads the mirror and falls to the ESM URL only when the
mirror does not hold the file. Table 1 is a ``SourcedValue`` quote of the mirrored
``paper.md`` (sha256 pinned in ``_PAPER_MD_SHA256``), parsed from the quote itself.
"""

import logging
import os
import os.path as osp
import pickle
import re
from collections.abc import Callable
from typing import Any

import lmdb
import openpyxl
from pydantic import BaseModel, Field
from tqdm import tqdm

from torchcell.data import (
    ExperimentDataset,
    Organism,
    copy_verified,
    post_process,
    verify_raw_files,
    write_verified,
)
from torchcell.datamodels import media as _media
from torchcell.datamodels.compound_identity import resolved_compound
from torchcell.datamodels.schema import (
    AssayType,
    Concentration,
    ConcentrationUnit,
    Environment,
    EnvironmentPhysicalPerturbation,
    EnvironmentResponseExperiment,
    EnvironmentResponseExperimentReference,
    EnvironmentResponsePhenotype,
    Experiment,
    ExperimentReference,
    Genotype,
    KanMxDeletionPerturbation,
    MeasurementType,
    PhysicalFactor,
    Publication,
    ReferenceGenome,
    ReleasedIdentifierPerturbation,
    ReleasedKind,
    ResponseCategory,
    SampleUnit,
    SmallMoleculePerturbation,
    Temperature,
)
from torchcell.datasets.dataset_registry import register_dataset
from torchcell.sequence.genome.registry import (
    SGD_S288C_R64,
    SGD_S288C_R64_GENBANK_ACCESSION,
)
from torchcell.verification.report import Provenance
from torchcell.verification.sourced import SourcedValue

logging.basicConfig(level=logging.INFO)
log = logging.getLogger(__name__)

DOI = "10.1007/s10295-014-1519-z"
CITATION_KEY = "pereiraGenomewideScreeningSaccharomyces2014"

_PAPER_MD = "paper.md"
_PAPER_MD_SHA256 = "92492a662c56e60a10ad90a930c7926cc222267bd431f7947af5b6c5100e23ff"

_ESM_URL = (
    "https://static-content.springer.com/esm/"
    "art%3A10.1007%2Fs10295-014-1519-z/MediaObjects/"
    "10295_2014_1519_MOESM{n}_ESM.xlsx"
)

RAW_MIRROR_REL = f"torchcell-raw/{CITATION_KEY}"
_LEDGER_FILENAME = "dropped_records.json"

_GENE_HEADER = "Gene/ORF name"
_SCORE_HEADER = "Susceptibility level"
#: 0-based column of the "Susceptibility level" header (sheet column K).
_SCORE_COL = 10

#: Per-medium source spec: the mirror's file name, its pin and the ESM index.
_TABLE_SPECS: list[dict[str, Any]] = [
    {
        "medium": "WSH",
        "table": "Table S1",
        "n": 1,
        "filename": "si1.xlsx",
        "sha256": "c2f9673aa36a97735599b7dd193c3605b3fc7a503bc78dcc5439a219743f6eee",
    },
    {
        "medium": "SH",
        "table": "Table S2",
        "n": 2,
        "filename": "si2.xlsx",
        "sha256": "bbebf38759db762e100a1363c2df1760f1cc09f0a42fefee3ebaeed954fcf8c0",
    },
]


def _sv(value: Any, quote: str, note: str | None = None) -> SourcedValue:
    """A value sourced from the mirrored OCR of the paper."""
    return SourcedValue(
        value=value,
        quote=quote,
        note=note,
        provenance=Provenance(
            source_uri=_PAPER_MD,
            citation_key=CITATION_KEY,
            sha256=_PAPER_MD_SHA256,
            method="MinerU OCR of the publisher PDF (library mirror)",
            page="J Ind Microbiol Biotechnol 2014 41:1753, Methods and Results",
        ),
    )


_BACKGROUND = _sv(
    "BY4741",
    "S. cerevisiae BY4741 strain (MATα his3Δ1 leu2Δ0 met15Δ0 ura3Δ0) and the EUROSCARF "
    "collection of BY4741-derived haploid mutant strains, with all non-essential open "
    "reading frames (ORFs) individually deleted",
    note="the paper prints the mating type as MATα; BY4741 is MATa in the EUROSCARF "
    "catalog. Stored as the named strain, with the paper's own spelling kept in the "
    "quote",
)

#: The media and the values their recipes rest on live in the shared library
#: (``torchcell.datamodels.media``, the pereira2014 block); the loader reads them here.
_MM4_RECIPE = _media.PEREIRA2014_MM4_RECIPE
_MM4_AGAR = _media.PEREIRA2014_MM4_AGAR
_SH_RECIPE = _media.PEREIRA2014_SH_RECIPE
_WSH_LIQUOR = _media.PEREIRA2014_WSH_LIQUOR
_WSH_PLATE = _media.PEREIRA2014_WSH_PLATE
_WSH_SUPPLEMENTS = _media.PEREIRA2014_WSH_SUPPLEMENTS
_WSH_INHIBITORS = _media.PEREIRA2014_WSH_INHIBITORS
_WSH_SH_SAME = _media.PEREIRA2014_WSH_SH_SAME
PEREIRA_MM4_AGAR = _media.PEREIRA_MM4_AGAR
PEREIRA_WSH_AGAR = _media.PEREIRA_WSH_AGAR

_ASSAY = _sv(
    AssayType.spot_dilution,
    "After 12 h of growth, a 96-pin replica platter was used to spot these cells onto "
    "the surface of WSH, YPD and SH with either 0 or the cocktail inhibitor described "
    "above.",
    note="a single-density 96-pin stamp read as spot growth; spot_dilution is the "
    "closest AssayType member (the Mota 2024 precedent) and the distinction is "
    "recorded here. The spots sit on the plate surface in air, which is the "
    "environment's aerobicity",
)

_TEMPERATURE = _sv(
    30.0,
    "Susceptibility phenotypes were registered after incubation at "
    "$30^{\\circ}\\mathrm{C}$ for 2 and 3 days, depending on the severity of growth "
    "inhibition.",
)

_DURATION = _sv(
    72.0,
    "The inhibition phenotype in WSH and SH was scored as (-), if the strain showed a "
    "residual growth after 72 h; and (--), if the strain showed no growth after 72 h "
    "(see Fig. 1).",
    note="RULE: duration_hours is the time at which the STORED call was made. Both "
    "grades are defined at 72 h; the '2 and 3 days' of the preceding sentence is when "
    "phenotypes were registered",
)

_SCORING = _sv(
    {"-": ResponseCategory.reduced, "--": ResponseCategory.severely_reduced},
    "The inhibition phenotype in WSH and SH was scored as (-), if the strain showed a "
    "residual growth after 72 h; and (--), if the strain showed no growth after 72 h "
    "(see Fig. 1).",
)

_NO_INHIBITION = _sv(
    ResponseCategory.no_change,
    "the growth phenotype of the other single gene deletion strains was considered "
    "“n.i”, no inhibition)",
    note="Fig. 1 caption. 'n.i' is the source's symbol for the call the parental "
    "strain defines: rank 0.0, ResponseCategory.no_change",
)

_COMPARATOR = _sv(
    "parental BY4741 on the same medium",
    "Two levels of inhibition were considered [(-) and (--)] based on increasing levels "
    "of growth deficiency of the deletion mutants tested in WSH, compared to the "
    "parental strain (Table S1).",
    note="the comparator is the parental strain on the same plate, so the reference "
    "environment keeps the medium and its perturbations. Growth on YPD was a hit "
    "filter ('Only the mutants that present normal growth in control media (YPD) "
    "comparatively to parental strain have been considered susceptible'), not the "
    "comparator",
)

_REPLICATES = _sv(
    2,
    "At least two independent replicates were conducted for each set of mutants.",
    note="a lower bound with no per-record count and no companion statistic to "
    "back-solve from, so the conservative lower end is stored",
)

#: The paper's Table 1, verbatim from the pinned ``paper.md`` (one MinerU line; split
#: here only for line length). Its cells are the source's own: ``-``, ``--`` and
#: ``(n.i)`` per mutant and medium.
_TABLE_1_HTML = (
    "<table><tr><td>Gene"
    " name</td><td>Description</td><td>WSH</td><td>SH</td></tr>"
    '<tr><td colspan="4">Vitamin metabolism</td></tr>'
    "<tr><td>PAN6</td><td>Pantothenate synthase, also known as"
    " pantoate-beta-alanine ligase, required for pantothenic acid biosynthesis,"
    " deletion causes pantothenic acid auxotrophy, homologous to E. coli"
    " panC</td><td>-</td><td>(n.i)</td></tr>"
    "<tr><td>THI2</td><td>Zinc finger protein of the Zn(II)2Cys6 type, probable"
    " transcriptional activator of thiamine biosynthetic"
    " genes</td><td>--</td><td>(n.i)</td></tr>"
    "<tr><td>THI3</td><td>Probable alpha-ketoisocaproate decarboxylase; required"
    " for expression of enzymes involved in thiamine"
    " biosynthesis</td><td>--</td><td>-</td></tr>"
    '<tr><td colspan="4">Mitochondrial function</td></tr>'
    "<tr><td>FZO1</td><td>Mitofusin; integral membrane protein involved in"
    " mitochondrial outer membrane tethering and fusion; role in mitochondrial"
    " genome maintenance</td><td>-</td><td>(n.i)</td></tr>"
    "<tr><td>MRPL3</td><td>Mitochondrial ribosomal protein of the large"
    " subunit</td><td>-</td><td>(n.i)</td></tr>"
    "<tr><td>MRPL32</td><td>Mitochondrial ribosomal protein of the large"
    " subunit</td><td>-</td><td>-</td></tr>"
    "<tr><td>MRPS35</td><td>Mitochondrial ribosomal protein of the small"
    " subunit</td><td>-</td><td>-</td></tr>"
    "<tr><td>PET20</td><td>Mitochondrial protein, required for respiratory"
    " growth under some conditions and for stability of the mitochondrial"
    " genome</td><td>-</td><td>-</td></tr>"
    "<tr><td>PPT2</td><td>Phosphopantetheine:protein transferase (PPTase),"
    " activates mitochondrial acyl carrier protein (Acp1p) by"
    " phospho-pantetheinylation</td><td>(n.i)</td><td>-</td></tr>"
    "<tr><td>SSQ1</td><td>Mitochondrial hsp70-type molecular chaperone, required"
    " for assembly of iron/sulfur clusters into proteins at a step after cluster"
    " synthesis, and for maturation of Yfh1p</td><td>(n.i)</td><td>-</td></tr>"
    '<tr><td colspan="4">Peroxisomal function</td></tr>'
    "<tr><td>PEX6</td><td>AAA-peroxin that heterodimerizes with AAA-peroxin"
    " Pex1p and participates in the recycling of peroxisomal signal receptor"
    " Pex5p from the peroxisomal membrane to the"
    " cytosol</td><td>-</td><td>--</td></tr>"
    "<tr><td>PEX7</td><td>Peroxisomal signal receptor for the N-terminal"
    " nonapeptide signal (PTS2) of peroxisomal matrix"
    " proteins</td><td>-</td><td>-</td></tr>"
    "<tr><td>PEX34</td><td>Peroxisomal integral membrane protein that regulates"
    " peroxisome populations; interacts with Pex11p, Pex25p, and Pex27p to"
    " control both constitutive peroxisome division and peroxisome morphology"
    " and abundance during peroxisome proliferation</td><td>-</td><td>-</td></tr>"
    '<tr><td colspan="4">Response to reactive oxygen species</td></tr>'
    "<tr><td>SOD1</td><td>Cytosolic copper-zinc superoxide"
    " dismutase</td><td>-</td><td>-</td></tr>"
    "<tr><td>SOD2</td><td>Mitochondrial manganese superoxide"
    " dismutase</td><td>--</td><td>(n.i)</td></tr>"
    '<tr><td colspan="4">Ribosome biogenesis</td></tr>'
    "<tr><td>ARX1</td><td>Shuttling pre-60S factor; involved in the biogenesis"
    " of ribosomal large subunit biogenesis</td><td>-</td><td>-</td></tr>"
    "<tr><td>BUD21</td><td>Component of small ribosomal subunit (SSU)"
    " processosome that contains U3 snoRNA</td><td>-</td><td>(n.i)</td></tr>"
    "<tr><td>DBP7</td><td>Putative ATP-dependent RNA helicase of the DEAD-box"
    " family involved in ribosomal biogenesis</td><td>(n.i)</td><td>-</td></tr>"
    "<tr><td>RPL13a</td><td>Protein component of the large (60S) ribosomal"
    " subunit</td><td>-</td><td>-</td></tr>"
    "<tr><td>RPL13B</td><td>Protein component of the large (60S) ribosomal"
    " subunit</td><td>-</td><td>-</td></tr>"
    "<tr><td>RPL20b</td><td>Protein component of the large (60S) ribosomal"
    " subunit</td><td>-</td><td>-</td></tr>"
    "<tr><td>RPL9b</td><td>Protein component of the large (60S) ribosomal"
    " subunit</td><td>-</td><td>-</td></tr>"
    "<tr><td>RPS16a</td><td>Protein component of the small (40S) ribosomal"
    " subunit</td><td>-</td><td>-</td></tr>"
    "<tr><td>RPS16b</td><td>Protein component of the small (40S) ribosomal"
    " subunit</td><td>-</td><td>-</td></tr>"
    "<tr><td>SFP1</td><td>Transcription factor that controls expression of"
    " ribosome biogenesis genes in response to nutrients and"
    " stress</td><td>-</td><td>-</td></tr>"
    "<tr><td>SRO9</td><td>Cytoplasmic RNA-binding protein that associates with"
    " translating ribosomes</td><td>-</td><td>--</td></tr>"
    "<tr><td>LOC1</td><td>Nuclear protein involved in asymmetric localization of"
    " ASH1 mRNA; constituent of 66S pre-ribosomal"
    " particles</td><td>-</td><td>(n.i)</td></tr>"
    "<tr><td>REI1</td><td>Cytoplasmic pre-60S factor; required for the correct"
    " recycling of shuttling factors Alb1, Arx1 and Tif6 at the end of the"
    " ribosomal large subunit biogenesis</td><td>-</td><td>(n.i)</td></tr>"
    "<tr><td>RML2</td><td>Mitochondrial ribosomal protein of the large"
    " subunit</td><td>-</td><td>(n.i)</td></tr>"
    "</table>"
)

_TABLE_1_CAPTION = (
    "Two levels of inhibition were considered [(-) and (--)] based on increasing levels "
    "of growth deficiency of the deletion mutants, compared to the parental strain. No "
    "inhibition (n.i) phenotypes are also represented"
)


#: The ordinal scale, in the source's own symbols. The spacing between ranks means
#: nothing, which is what ``MeasurementType.ordinal`` records.
_RANK = {"n.i": 0.0, "-": 1.0, "--": 2.0}
_REFERENCE_SYMBOL = "n.i"

MEASUREMENT_UNITS = (
    "ordinal spot-growth susceptibility grade vs the parental BY4741 strain on the same "
    "solid medium after 72 h at 30 C: 0 = (n.i) no inhibition, 1 = (-) residual growth, "
    "2 = (--) no growth. The rank is an ORDER, not a quantity: the spacing between "
    "grades has no meaning"
)

RETENTION_RULE = (
    "one record per scored row of Tables S1 and S2 (a row with a 'Gene/ORF name' cell "
    "and a 'Susceptibility level' cell) and one per WSH or SH cell of the paper's "
    "Table 1 (including its '(n.i)' calls), under the released token verbatim "
    "(surrounding whitespace stripped): a systematic name on KanMxDeletionPerturbation, "
    "any other token on ReleasedIdentifierPerturbation; no genome is consulted, nothing "
    "is renamed; a row of Table S1 or S2 that repeats an EARLIER row of the same sheet "
    "in token and grade (the source printing one measurement twice, under a second "
    "functional heading) builds no record and is listed in the ledger, while a token "
    "listed again under a different grade is a second record; a Table 1 call that "
    "reprints a kept Table S1 or S2 row of the same medium (the same released token "
    "ignoring letter case, an assumption the owner ruled on 2026-12-17 that RPL13B and "
    "RPL13b name one mutant, and the same grade) builds no record and is listed in the "
    "ledger, while a Table 1 call that no sheet row prints, or that contradicts one, "
    "is stored"
)

PRINTED_TWICE_REASON = (
    "the source printed one measurement twice: this row repeats an earlier row of the "
    "same sheet in the gene token and the susceptibility grade, the cells that describe "
    "the measurement; only the functional-category heading above it differs, which is "
    "the authors' grouping of the gene and not a second strain, plate or grade. The "
    "first printed row's record is stored"
)

TABLE_1_REPRINT_REASON = (
    "Table 1 reprints a Table S1/S2 row of the same paper: the same medium, the same "
    "released gene token and the same grade as a stored sheet row, so it is the same "
    "measurement printed again and builds no second record"
)

#: ``identifier_kind`` per source: each table's own header for the identifier column.
_SI_IDENTIFIER_KIND = "gene or ORF name, as the table lists it"
_TABLE_1_IDENTIFIER_KIND = "gene name, as the paper's Table 1 lists it"
#: Table 1's cell symbol for the parental-strain call, and the symbol stored for it.
_TABLE_1_NO_INHIBITION = "(n.i)"

#: An S288C systematic name, the form that goes on the placed deletion leaf.
_SYSTEMATIC_RE = re.compile(
    r"^(Y[A-P][LR]\d{3}[WC](-[A-Z])?|Q\d{4}|YNC[A-Q]\d{4}[WC])$"
)

_GL = ConcentrationUnit.g_per_l
#: The paper writes mg/L; ug/mL is the same unit (1 mg/L = 1 ug/mL) and is the
#: ``ConcentrationUnit`` member that states it, so the number is stored unchanged.
_MGL = ConcentrationUnit.ug_per_ml
_MM = ConcentrationUnit.millimolar


def raw_mirror_dir(data_root: str | None = None) -> str:
    """``$DATA_ROOT/torchcell-raw/pereiraGenomewideScreeningSaccharomyces2014``."""
    return osp.join(data_root or os.environ["DATA_ROOT"], RAW_MIRROR_REL)


class RepeatedToken(BaseModel):
    """One token a table lists more than once, with every grade it carries."""

    medium: str
    token: str = Field(description="the 'Gene/ORF name' cell, stripped")
    scores: list[str] = Field(description="the grade symbols in sheet order")


class TableCount(BaseModel):
    """What one sheet holds below its header row."""

    medium: str
    filename: str
    n_scored_rows: int
    n_records: int = Field(
        description="records built: the scored rows less the rows printed twice"
    )
    n_category_header_rows: int = Field(
        description="rows with a first-column label and no grade: the functional "
        "category headings, which are annotation and not records"
    )
    n_by_grade: dict[str, int] = Field(
        description="released scored rows per grade symbol ('-', '--', and 'n.i' for "
        "the paper's Table 1), the rows printed twice included"
    )


class Table1Disagreement(BaseModel):
    """One Table 1 call that the supplementary table of the same medium contradicts."""

    medium: str
    token: str
    table_1_grade: str = Field(description="the stored symbol ('-', '--' or 'n.i')")
    si_grades: list[str] = Field(
        description="the grades the supplementary table lists for the token, in sheet "
        "order; empty when it does not list the token"
    )


class ScoredRow(BaseModel):
    """One scored row of a supplementary sheet, where it sits and what it releases."""

    token: str = Field(description="the 'Gene/ORF name' cell, stripped")
    grade: str = Field(description="the 'Susceptibility level' cell, stripped")
    sheet_row: int = Field(description="1-based row number in the sheet")
    heading: str = Field(
        description="the functional-category heading row above it, verbatim"
    )


class Table1Row(BaseModel):
    """One gene row of the paper's Table 1, where it sits and its two calls."""

    token: str = Field(description="the 'Gene name' cell, stripped")
    wsh: str = Field(description="the WSH call ('-', '--' or 'n.i')")
    sh: str = Field(description="the SH call ('-', '--' or 'n.i')")
    table_row: int = Field(description="1-based position among Table 1's gene rows")
    heading: str = Field(description="the functional-category heading row above it")


class PrintedTwice(BaseModel):
    """A released row or cell that prints again a measurement already stored.

    A Table S1 or S2 row equal to an earlier row of its sheet in token and grade, or a
    Table 1 cell equal to a kept sheet row of the same medium in token and grade. It
    builds no record: the first printing's record is the measurement.
    """

    table: str = Field(description="'Table S1', 'Table S2' or 'Table 1'")
    medium: str
    filename: str
    row: int = Field(
        description="the sheet row (Tables S1 and S2) or the 1-based gene row of "
        "Table 1"
    )
    token: str
    grade: str
    heading: str
    duplicates_table: str = Field(description="the table of the stored printing")
    duplicates_sheet_row: int = Field(
        description="the sheet row of the stored printing"
    )
    duplicates_heading: str
    reason: str


class Ledger(BaseModel):
    """The build's accounting, written beside ``processed/``.

    The only rows that build no record are the ``printed_twice`` rows.
    """

    dataset: str
    rule: str
    n_raw_rows: int
    n_kept_records: int
    n_dropped_records: int
    n_under_systematic_name: int
    n_under_released_symbol: int
    tables: list[TableCount]
    printed_twice: list[PrintedTwice] = Field(
        default_factory=list,
        description="the dropped rows: one measurement the source printed twice",
    )
    repeated: list[RepeatedToken] = Field(default_factory=list)
    table_1_disagreements: list[Table1Disagreement] = Field(
        default_factory=list,
        description="Table 1 calls that the matching supplementary table does not "
        "print: an 'n.i' for a token the table lists, or a grade for a token it lists "
        "under another grade or not at all. Both are stored as released",
    )
    n_table_1_repeats: int = Field(
        description="Table 1 calls whose (medium, token, grade) a Table S1 or S2 row "
        "also prints; each is a reprint in ``printed_twice`` and builds no record"
    )


def _released_deletion(
    token: str, identifier_kind: str = _SI_IDENTIFIER_KIND
) -> KanMxDeletionPerturbation | ReleasedIdentifierPerturbation:
    """The deletion under the token the table releases."""
    if _SYSTEMATIC_RE.match(token):
        return KanMxDeletionPerturbation(
            systematic_gene_name=token, perturbed_gene_name=token
        )
    return ReleasedIdentifierPerturbation(
        systematic_gene_name=token,
        gene_namespace="scerevisiae_s288c_sgd_systematic",
        perturbed_gene_name=token,
        identifier_kind=identifier_kind,
        released_kind=ReleasedKind.deletion,
        cassette="KanMX",
    )


def parse_table(path: str) -> tuple[list[tuple[str, str]], int]:
    """Parse one sheet into ``([(released token, grade symbol)], category rows)``.

    One entry per scored row in sheet order (:func:`parse_table_rows` without the
    sheet row and heading).
    """
    rows, n_category = parse_table_rows(path)
    return [(row.token, row.grade) for row in rows], n_category


def parse_table_rows(path: str) -> tuple[list[ScoredRow], int]:
    """Parse one sheet into ``([ScoredRow], category rows)``.

    One entry per scored row in sheet order, with its 1-based sheet row and the
    functional-category heading it sits under. A row with a first-column label and no
    grade is a functional-category heading and is counted, not stored. A grade with no
    token, a grade outside ``-`` / ``--`` and a sheet without the two header cells each
    refuse the build, so a row can never vanish uncounted.
    """
    name = osp.basename(path)
    workbook = openpyxl.load_workbook(path, read_only=True)
    sheet = workbook[workbook.sheetnames[0]]
    rows = [
        tuple(row) + (None,) * (_SCORE_COL + 1 - len(row))
        for row in sheet.iter_rows(values_only=True)
    ]
    workbook.close()
    header_idx = next(
        (
            i
            for i, row in enumerate(rows)
            if row[0] == _GENE_HEADER and row[_SCORE_COL] == _SCORE_HEADER
        ),
        None,
    )
    if header_idx is None:
        raise RuntimeError(
            f"{name}: no row carries the {_GENE_HEADER!r} header in column A and "
            f"{_SCORE_HEADER!r} in column K of the first sheet"
        )
    scored: list[ScoredRow] = []
    n_category = 0
    heading = ""
    for sheet_row, row in enumerate(rows[header_idx + 1 :], start=header_idx + 2):
        token = "" if row[0] is None else str(row[0]).replace("\xa0", " ").strip()
        score = "" if row[_SCORE_COL] is None else str(row[_SCORE_COL]).strip()
        if not token and not score:
            continue
        if not score:
            n_category += 1
            heading = token
            continue
        if not token:
            raise RuntimeError(f"{name}: a grade {score!r} sits on a row with no token")
        if score not in _SCORING.value:
            raise RuntimeError(
                f"{name}: grade {score!r} for {token!r} is not one of the symbols "
                f"{sorted(_SCORING.value)}"
            )
        scored.append(
            ScoredRow(token=token, grade=score, sheet_row=sheet_row, heading=heading)
        )
    return scored, n_category


def split_printed_twice(
    rows: list[ScoredRow], table: str, medium: str, filename: str
) -> tuple[list[ScoredRow], list[PrintedTwice]]:
    """Keep the first printed row of each (token, grade); ledger every later one.

    The token and the grade are the cells of a row that describe the measurement; the
    heading is the authors' grouping of the gene and the description its SGD
    annotation. A later row equal to an earlier row of the SAME sheet in token and grade
    is the source printing one measurement twice, so it builds no record. A token
    listed again under a DIFFERENT grade is a second released value and is kept.
    """
    first: dict[tuple[str, str], ScoredRow] = {}
    kept: list[ScoredRow] = []
    dropped: list[PrintedTwice] = []
    for row in rows:
        key = (row.token, row.grade)
        if key not in first:
            first[key] = row
            kept.append(row)
            continue
        original = first[key]
        dropped.append(
            PrintedTwice(
                table=table,
                medium=medium,
                filename=filename,
                row=row.sheet_row,
                token=row.token,
                grade=row.grade,
                heading=row.heading,
                duplicates_table=table,
                duplicates_sheet_row=original.sheet_row,
                duplicates_heading=original.heading,
                reason=PRINTED_TWICE_REASON,
            )
        )
    return kept, dropped


def split_table_1_reprints(
    table_1: list[Table1Row], medium: str, kept_rows: list[ScoredRow], sheet_table: str
) -> tuple[list[tuple[str, str]], list[PrintedTwice]]:
    """Keep the Table 1 calls of one medium that no kept sheet row already prints.

    A cell is a reprint when a kept row of the same medium's sheet carries the same
    released token, compared IGNORING LETTER CASE, and the SAME grade; it builds no
    record and is ledgered against that row. A match that holds only once case is
    ignored is an assumption (owner ruling 2026-12-17: the two spellings name one
    mutant) and its ledger reason says so, naming both spellings. No genome or alias
    table is consulted, so any other difference in spelling is no match. Two kept rows
    of one sheet that differ only in case would make the match ambiguous and refuse.
    A cell with no such row, an ``n.i`` call or a grade the sheet does not give the
    token, stays a record.
    """
    by_call: dict[tuple[str, str], list[ScoredRow]] = {}
    for sheet_row in kept_rows:
        by_call.setdefault((sheet_row.token.casefold(), sheet_row.grade), []).append(
            sheet_row
        )
    for (token, grade), rows in by_call.items():
        if len(rows) > 1:
            raise RuntimeError(
                f"{sheet_table}: rows {[r.sheet_row for r in rows]} print {token!r} "
                f"{grade!r} in spellings that differ only in case; a Table 1 match "
                "would be ambiguous"
            )
    kept: list[tuple[str, str]] = []
    dropped: list[PrintedTwice] = []
    for row in table_1:
        grade = row.wsh if medium == "WSH" else row.sh
        matches = by_call.get((row.token.casefold(), grade))
        if matches is None:
            kept.append((row.token, grade))
            continue
        (sheet_row,) = matches
        reason = TABLE_1_REPRINT_REASON
        if sheet_row.token != row.token:
            reason = (
                f"{TABLE_1_REPRINT_REASON}; matched ignoring letter case: Table 1 "
                f"prints {row.token}, {sheet_table} row {sheet_row.sheet_row} prints "
                f"{sheet_row.token}; assumed one mutant, owner ruling 2026-12-17"
            )
        dropped.append(
            PrintedTwice(
                table="Table 1",
                medium=medium,
                filename=_PAPER_MD,
                row=row.table_row,
                token=row.token,
                grade=grade,
                heading=row.heading,
                duplicates_table=sheet_table,
                duplicates_sheet_row=sheet_row.sheet_row,
                duplicates_heading=sheet_row.heading,
                reason=reason,
            )
        )
    return kept, dropped


def parse_paper_table_1(html: str) -> tuple[list[tuple[str, str, str]], int]:
    """Parse the paper's Table 1 into ``([(token, WSH symbol, SH symbol)], headings)``.

    :func:`parse_paper_table_1_rows` without the row position and heading.
    """
    rows, n_category = parse_paper_table_1_rows(html)
    return [(row.token, row.wsh, row.sh) for row in rows], n_category


def parse_paper_table_1_rows(html: str) -> tuple[list[Table1Row], int]:
    """Parse the paper's Table 1 into ``([Table1Row], headings)``.

    One entry per gene row, in table order; a one-cell row is a functional-category
    heading, carried on the rows below it. ``(n.i)`` is stored as ``n.i``, the symbol the reference carries. A table
    whose header is not ``Gene name | Description | WSH | SH``, or a cell outside
    ``-`` / ``--`` / ``(n.i)``, refuses.
    """
    rows = [
        re.findall(r"<td[^>]*>(.*?)</td>", row)
        for row in re.findall(r"<tr>(.*?)</tr>", html)
    ]
    if not rows or rows[0] != ["Gene name", "Description", "WSH", "SH"]:
        raise RuntimeError(f"Table 1: unexpected header row {rows[:1]!r}")
    symbols = {**{s: s for s in _SCORING.value}, _TABLE_1_NO_INHIBITION: "n.i"}
    parsed: list[Table1Row] = []
    n_category = 0
    heading = ""
    for cells in rows[1:]:
        if len(cells) == 1:
            n_category += 1
            heading = cells[0].strip()
            continue
        if len(cells) != 4:
            raise RuntimeError(f"Table 1: a row with {len(cells)} cells: {cells!r}")
        token, _, wsh, sh = (cell.strip() for cell in cells)
        for cell in (wsh, sh):
            if cell not in symbols:
                raise RuntimeError(
                    f"Table 1: cell {cell!r} for {token!r} is not one of "
                    f"{sorted(symbols)}"
                )
        parsed.append(
            Table1Row(
                token=token,
                wsh=symbols[wsh],
                sh=symbols[sh],
                table_row=len(parsed) + 1,
                heading=heading,
            )
        )
    return parsed, n_category


_TABLE_1 = _sv(
    parse_paper_table_1(_TABLE_1_HTML)[0],
    _TABLE_1_HTML,
    note="the paper's Table 1 (29 deletion mutants, a WSH and an SH call each), whose "
    "footnote reads: '" + _TABLE_1_CAPTION + "'. It is the only place the release "
    "prints an n.i call for a named mutant, and it disagrees with Tables S1 and S2 in "
    "three cells (the ledger lists them); a cell that reprints a kept sheet row of the "
    "same medium in token and grade builds no record, every other cell is stored as "
    "printed",
)


@register_dataset
class EnvChemgenPereira2014Dataset(ExperimentDataset):
    """Wheat-straw and synthetic hydrolysate env x geno -> ordinal susceptibility."""

    organism = Organism.scerevisiae

    def __init__(
        self,
        root: str = "data/torchcell/env_chemgen_pereira2014",
        io_workers: int = 0,
        transform: Callable[..., Any] | None = None,
        pre_transform: Callable[..., Any] | None = None,
        **kwargs: Any,
    ) -> None:
        """Initialize the dataset; every scored row is stored under its released token."""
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
        """The two supplementary spreadsheets required before processing."""
        return [spec["filename"] for spec in _TABLE_SPECS]

    def download(self) -> None:
        """Take the two spreadsheets from the raw mirror; verify each pinned sha256.

        The mirror is the source of record. The Springer ESM CDN is used only when the
        mirror does not hold the file, so a rebuild does not depend on a live URL.
        """
        import urllib.request

        os.makedirs(self.raw_dir, exist_ok=True)
        for spec in _TABLE_SPECS:
            dest = osp.join(self.raw_dir, spec["filename"])
            if osp.exists(dest):
                continue
            mirror = osp.join(raw_mirror_dir(), "si", spec["filename"])
            if osp.exists(mirror):
                copy_verified(mirror, dest, spec["sha256"])
                continue
            url = _ESM_URL.format(n=spec["n"])
            log.info("raw mirror missing %s; fetching %s", spec["filename"], url)
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=180) as resp:
                data = resp.read()
            write_verified(data, dest, spec["sha256"], url)

    def _environment(self, medium: str) -> Environment:
        """The WSH or SH plate: 30 C, 72 h, in air."""
        perturbations: list[Any]
        if medium == "WSH":
            _, ph, agent = _WSH_PLATE.value
            media = PEREIRA_WSH_AGAR
            perturbations = [
                EnvironmentPhysicalPerturbation(
                    factor=PhysicalFactor.ph,
                    magnitude=Concentration(value=ph, unit=ConcentrationUnit.ph),
                    agent=resolved_compound(agent),
                )
            ]
        else:
            media = PEREIRA_MM4_AGAR
            perturbations = [
                SmallMoleculePerturbation(
                    compound=resolved_compound(name),
                    concentration=Concentration(value=millimolar, unit=_MM),
                )
                for name, millimolar in _SH_RECIPE.value.items()
            ]
        return Environment(
            media=media,
            temperature=Temperature(value=_TEMPERATURE.value),
            perturbations=perturbations,
            aerobicity="aerobic",
            duration_hours=_DURATION.value,
        )

    def _phenotype(self, symbol: str) -> EnvironmentResponsePhenotype:
        """The ordinal grade under the source's symbol, with its typed call."""
        category = (
            _NO_INHIBITION.value
            if symbol == _REFERENCE_SYMBOL
            else _SCORING.value[symbol]
        )
        return EnvironmentResponsePhenotype(
            measurement_type=MeasurementType.ordinal,
            assay_type=_ASSAY.value,
            environment_response=_RANK[symbol],
            category=category,
            category_label=symbol,
            n_samples=_REPLICATES.value,
            sample_unit=SampleUnit.biological_replicate,
            units=MEASUREMENT_UNITS,
        )

    def _reference(
        self, environment: Environment
    ) -> EnvironmentResponseExperimentReference:
        """Parental BY4741 on the SAME plate: the source's own call ``n.i``."""
        return EnvironmentResponseExperimentReference(
            dataset_name=self.name,
            genome_reference=ReferenceGenome(
                species="Saccharomyces cerevisiae",
                strain=_BACKGROUND.value,
                assembly_set=SGD_S288C_R64,
                assembly_accession=SGD_S288C_R64_GENBANK_ACCESSION,
            ),
            environment_reference=environment.model_copy(),
            phenotype_reference=self._phenotype(_REFERENCE_SYMBOL),
        )

    def _experiment(
        self,
        *,
        token: str,
        score: str,
        environment: Environment,
        identifier_kind: str = _SI_IDENTIFIER_KIND,
    ) -> EnvironmentResponseExperiment:
        """Build one env x geno -> ordinal-susceptibility experiment."""
        return EnvironmentResponseExperiment(
            dataset_name=self.name,
            genotype=Genotype(
                perturbations=[_released_deletion(token, identifier_kind)]
            ),
            environment=environment,
            phenotype=self._phenotype(score),
        )

    @post_process
    def process(self) -> None:
        """Parse both spreadsheets into ordinal records; write the LMDB and ledger."""
        verify_raw_files(
            self.raw_dir, {spec["filename"]: spec["sha256"] for spec in _TABLE_SPECS}
        )
        pub_dump = Publication(doi=DOI, doi_url=f"https://doi.org/{DOI}").model_dump()

        # Parse every sheet BEFORE the store exists: a refusal must not leave an empty
        # ``processed/lmdb`` that a retry would serve as a built dataset.
        si_grades = ("-", "--")
        #: (medium, file, released [(token, grade)], stored [(token, grade)], heading
        #: rows, identifier_kind, grades)
        sources: list[
            tuple[
                str,
                str,
                list[tuple[str, str]],
                list[tuple[str, str]],
                int,
                str,
                tuple[str, ...],
            ]
        ] = []
        si_by_medium: dict[str, dict[str, list[str]]] = {}
        printed_twice: list[PrintedTwice] = []
        kept_by_medium: dict[str, tuple[str, list[ScoredRow]]] = {}
        for spec in _TABLE_SPECS:
            rows, n_category = parse_table_rows(
                osp.join(self.raw_dir, spec["filename"])
            )
            kept, dropped = split_printed_twice(
                rows, spec["table"], spec["medium"], spec["filename"]
            )
            printed_twice.extend(dropped)
            kept_by_medium[spec["medium"]] = (spec["table"], kept)
            scored = [(row.token, row.grade) for row in rows]
            sources.append(
                (
                    spec["medium"],
                    spec["filename"],
                    scored,
                    [(row.token, row.grade) for row in kept],
                    n_category,
                    _SI_IDENTIFIER_KIND,
                    si_grades,
                )
            )
            # keyed ignoring case, as split_table_1_reprints matches Table 1
            by_token: dict[str, list[str]] = {}
            for token, score in scored:
                by_token.setdefault(token.casefold(), []).append(score)
            si_by_medium[spec["medium"]] = by_token
        table_1_rows, n_table_1_category = parse_paper_table_1_rows(_TABLE_1_HTML)
        table_1 = [(row.token, row.wsh, row.sh) for row in table_1_rows]
        for column, medium in enumerate(("WSH", "SH"), start=1):
            sheet_table, kept_rows = kept_by_medium[medium]
            column_kept, reprints = split_table_1_reprints(
                table_1_rows, medium, kept_rows, sheet_table
            )
            printed_twice.extend(reprints)
            sources.append(
                (
                    medium,
                    _PAPER_MD,
                    [(row[0], row[column]) for row in table_1],
                    column_kept,
                    n_table_1_category,
                    _TABLE_1_IDENTIFIER_KIND,
                    (*si_grades, _REFERENCE_SYMBOL),
                )
            )

        disagreements: list[Table1Disagreement] = []
        n_table_1_repeats = 0
        for token, *cells in table_1:
            for medium, grade in zip(("WSH", "SH"), cells, strict=True):
                listed = si_by_medium[medium].get(token.casefold(), [])
                if grade == _REFERENCE_SYMBOL and not listed:
                    continue
                if grade in listed:
                    n_table_1_repeats += 1
                if listed and all(listed_grade == grade for listed_grade in listed):
                    continue
                disagreements.append(
                    Table1Disagreement(
                        medium=medium,
                        token=token,
                        table_1_grade=grade,
                        si_grades=listed,
                    )
                )

        os.makedirs(self.preprocess_dir, exist_ok=True)
        os.makedirs(self.processed_dir, exist_ok=True)
        env = lmdb.open(osp.join(self.processed_dir, "lmdb"), map_size=int(1e11))
        idx = 0
        n_systematic = 0
        tables: list[TableCount] = []
        repeated: list[RepeatedToken] = []
        with env.begin(write=True) as txn:
            for medium, filename, scored, stored, n_category, kind, symbols in sources:
                environment = self._environment(medium)
                ref_dump = self._reference(environment).model_dump()
                by_token = {}
                for token, score in scored:
                    by_token.setdefault(token, []).append(score)
                repeated.extend(
                    RepeatedToken(medium=medium, token=token, scores=scores)
                    for token, scores in by_token.items()
                    if len(scores) > 1
                )
                tables.append(
                    TableCount(
                        medium=medium,
                        filename=filename,
                        n_scored_rows=len(scored),
                        n_records=len(stored),
                        n_category_header_rows=n_category,
                        n_by_grade={
                            symbol: sum(score == symbol for _, score in scored)
                            for symbol in symbols
                        },
                    )
                )
                for token, score in tqdm(stored, desc=f"{filename} {medium}"):
                    n_systematic += bool(_SYSTEMATIC_RE.match(token))
                    experiment = self._experiment(
                        token=token,
                        score=score,
                        environment=environment,
                        identifier_kind=kind,
                    )
                    txn.put(
                        f"{idx}".encode(),
                        pickle.dumps(
                            {
                                "experiment": experiment.model_dump(),
                                "reference": ref_dump,
                                "publication": pub_dump,
                            }
                        ),
                    )
                    idx += 1
        env.close()

        ledger = Ledger(
            dataset=self.name,
            rule=RETENTION_RULE,
            n_raw_rows=idx + len(printed_twice),
            n_kept_records=idx,
            n_dropped_records=len(printed_twice),
            n_under_systematic_name=n_systematic,
            n_under_released_symbol=idx - n_systematic,
            tables=tables,
            printed_twice=printed_twice,
            repeated=repeated,
            table_1_disagreements=disagreements,
            n_table_1_repeats=n_table_1_repeats,
        )
        with open(osp.join(self.root, _LEDGER_FILENAME), "w") as handle:
            handle.write(ledger.model_dump_json(indent=2))
        log.info(
            "Wrote %d Pereira2014 environment-response experiments to LMDB (%d rows "
            "printed twice and ledgered, %d under a systematic name, %d under a "
            "released symbol, %d repeated tokens, %d Table 1 calls repeating a "
            "supplementary row, %d disagreeing with one)",
            idx,
            len(printed_twice),
            n_systematic,
            idx - n_systematic,
            len(repeated),
            n_table_1_repeats,
            len(disagreements),
        )

    def preprocess_raw(self, df: Any, preprocess: dict[str, Any] | None = None) -> Any:
        """Preprocessing is handled inside process() for this dataset."""
        return df

    def create_experiment(self) -> None:
        """Experiment construction is handled inline in process() for this dataset."""
        raise NotImplementedError
