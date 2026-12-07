# torchcell/datasets/scerevisiae/mulleder2012.py
# [[torchcell.datasets.scerevisiae.mulleder2012]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/datasets/scerevisiae/mulleder2012.py
"""Mulleder 2012: growth rates of the 16 auxotrophic-marker strains in SC and SM.

Mulleder, Capuano, Pir, Christen, Sauer, Oliver & Ralser, "A prototrophic deletion mutant
collection for yeast metabolomics and systems biology", Nat. Biotechnol. 30, 1176-1178
(2012), doi 10.1038/nbt.2442 (PMC3520112).

WHAT THE RELEASE HOLDS. The paper is a correspondence with one supplementary PDF and no
data file. Its per-record data is Supplementary Table 1: the maximum specific growth
rate (``µmax``, per hour) and its standard deviation for 16 strains carrying every
combination of the four auxotrophic markers of the MATa deletion collection (``his3``,
``leu2``, ``met15``, ``ura3``), each grown in synthetic complete (SC) and in synthetic
minimal (SM) medium. That is 16 rows x 2 media = 32 measurements, each a mean with an SD
over ``n=5``; the five individual curves are not released.

ONE RECORD PER TABLE CELL PAIR (strain, medium): 32 ``EnvironmentResponseExperiment``
records in table row order, the SC value before the SM value of each row.

- GENOTYPE: the row's ``Sample`` label, split on whitespace into its marker tokens. A
  token is a marker label followed by the delta the PDF prints (``leu2`` + delta); the
  OCR text carries that delta as U+F044, the Symbol-font private-use code point. The
  label is stored as a ``ReleasedIdentifierPerturbation`` (``leu2``, ``ura3``,
  ``met15``, ``his3``), the delta as ``released_kind = deletion``, and the whole label,
  with U+F044 written as the Greek capital delta it prints as, as ``strain_label``. The
  article's prose names the same markers ``his3D``, ``leu2D``, ``met15D``, ``ura3D``
  (its OCR renders the delta as ``D``). The ``prototroph`` row is a record with an
  empty genotype (the da Silveira 2014 wild-type precedent). No genome is consulted:
  nothing is resolved to an ORF at load time.
- ENVIRONMENT: the media recipes of the SI ("Saccharomyces cerevisiae growth media
  recipes"). SC is one medium for all 16 strains. SM is PER STRAIN: Fig. 1a, whose
  values Supplementary Table 1 lists, grows the strains "in the matching synthetic
  minimal media" and Fig. 1b speaks of "the 16 minimal media", so a strain's SM is YNB +
  glucose + the supplements of exactly the markers it carries, at the SM recipe's
  amounts; the prototroph's SM has none. Temperature and oxygen regime of the plate
  reader run are not stated in the paper or SI: both are typed gaps.
- PHENOTYPE: ``EnvironmentResponsePhenotype`` with ``MeasurementType.growth_rate``
  (µmax in h^-1, spline fit by the R package grofit) by ``AssayType.liquid_od_growth``
  (OD595 in 96-well plates), the released STDEV as ``sample_sd`` and ``n_samples = 5``.
  What one of the five samples is (well, culture, colony) is NOT stated. The schema
  requires a ``sample_unit`` beside a ``sample_sd`` and offers no gap there, so the
  loader stores ``SampleUnit.technical_replicate``: a LOADER CHOICE flagged for review,
  the conservative label because it claims no independent biological origin for the
  five. The derived SE (SD / sqrt(5)) does not depend on it.
- REFERENCE: the ``prototroph`` row of the same column, in its own medium (SC for the SC
  records, supplement-free SM for the SM records), against S288C.

WHAT IS NOT STORED (13 rows, held out under a named rule). Supplementary Table 2 lists
13 genes of the titratable-promoter (Tet-OFF) essential collection whose lethal
phenotype on SC + 40 µg/ml doxycycline was lost after transformation with pHLUM (13 of
370 lethal strains named; the 357 others and the 839 screened are not named). The rows
are held out because the release does not state the strains' genotype (constitution
principle 2): the record's subject is which auxotrophic markers pHLUM complements, and
neither the paper nor the SI says which markers the Tet-OFF collection's background
carries, nor what its promoter construct is; both cite the collection's own paper
(Mnaimneh et al. 2004, Cell 118, 31-44; SI ref. 6, article ref. 3), which is not in the
mirror. Storing the gene symbol with pHLUM alone would state a genotype the source does
not. ``process()`` counts the rows from the pinned file and writes them to
``preprocess/dropped_records.json`` under the rule
``supplementary_table_2_host_genotype_not_stated`` with the quotes in
``TABLE_2_HOST``. Mirroring Mnaimneh 2004 is what would let a later revision store them.

THE CSM. The SC recipe's last block is "tryptophan + complete supplement mixture
(CSM)(-Ade-His-Leu-Trp-Ura) containing:" (MPBio 4550-122) followed by nine amino-acid
rows with amounts. The original MinerU text (``si/si1.md``) lost those rows (empty
cells) and merged the tryptophan and CSM lines. A versioned re-OCR of the same PDF
(MinerU 4.2.3, image OCR at 300 DPI, ``ocr/mineru-4.2.3-standard-ocr-dpi300/si/si1.md``
in the library mirror) recovers them; it is quoted for the CSM composition ONLY
(``_CSM_HEADER`` and the nine ``CSM_ROWS``), and every other quote stays on the original
text. The nine constituents are stored as their own ``defined`` components at the
printed amounts, each noting the mixture it came in.

OCR NOTES, recorded so nobody reads them as source statements:

- The original text merges the tryptophan row (40 mg/l, Sigma T0254) with the CSM line;
  tryptophan is stored at 40 mg/l from that merged cell, which the re-OCR's table and
  the PDF agree belongs to tryptophan alone.
- The SM recipe prints methionine at 60 mg/l, while the recipe footnote on the Fig. 1c
  1X/10X comparison gives "20mg/l; 200mg/l methionine". The recipe row is stored (60);
  the footnote describes another experiment's 1X level.

DATA SOURCE. ``si/si1.pdf`` (the PMC open-data copy of the supplementary PDF) and its
MinerU OCR ``si/si1.md`` in ``$DATA_ROOT/torchcell-raw/<citation key>/``, both sha256
pinned. The table is PARSED from ``si1.md`` at build time; the build raises unless the
header reads SC before SM and exactly 16 data rows are found. Prose quotes that come
from the article itself are pinned to the library mirror's ``paper.md``.
"""

import json
import logging
import os
import os.path as osp
import re
import shutil
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Final

from pydantic import BaseModel
from tqdm import tqdm

from torchcell.data import (
    ExperimentDataset,
    Organism,
    copy_verified,
    post_process,
    verify_raw_files,
    verify_sha256,
)
from torchcell.datamodels.compound_identity import resolved_compound
from torchcell.datamodels.schema import (
    AssayType,
    ComponentDefinition,
    Compound,
    Concentration,
    ConcentrationUnit,
    Environment,
    EnvironmentResponseExperiment,
    EnvironmentResponseExperimentReference,
    EnvironmentResponsePhenotype,
    Experiment,
    ExperimentReference,
    Genotype,
    MeasurementType,
    Media,
    MediaComponent,
    MediaComponentRole,
    Publication,
    ReferenceGenome,
    ReleasedIdentifierPerturbation,
    ReleasedKind,
    SampleUnit,
    UncertaintyType,
)
from torchcell.datasets.dataset_registry import register_dataset
from torchcell.literature.manifest import (
    ROLE_SI_OCR,
    ArtifactRecord,
    Manifest,
    ProcessingRecord,
)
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

DOI = "10.1038/nbt.2442"
CITATION_KEY = "mullederPrototrophicDeletionMutant2012"
RAW_DIR_REL = f"torchcell-raw/{CITATION_KEY}"

SI_PDF = "si1.pdf"
SI_PDF_REL = "si/si1.pdf"
SI_PDF_SHA256 = "888e2ec0484dc42413cd0370cefad5466554842ec5e547eea3e58435fdf92fb0"
SI_MD = "si1.md"
SI_MD_REL = "si/si1.md"
SI_MD_SHA256 = "21a0f9eb38807c43c95d9ed660cd3e4bae1b86f014e2aada94acac995d103c44"
#: The article OCR in the library mirror; quoted, never read by the build.
PAPER_MD = "paper.md"
PAPER_MD_SHA256 = "6c416dcf056537b4a7b0ca5f61d3775296fd90e131bd950752b2963d3a58b90f"
#: The versioned re-OCR of ``si/si1.pdf`` in the library mirror (MinerU 4.2.3, image OCR,
#: 300 DPI). Quoted for the CSM composition rows ONLY; read by no build step.
CSM_OCR_REL = "ocr/mineru-4.2.3-standard-ocr-dpi300/si/si1.md"
CSM_OCR_SHA256 = "d8c84548278b400896214a8e46845d7eaa544fad33574ac763293a4af21671c4"
_CSM_OCR_METHOD = (
    "MinerU 4.2.3 image OCR of si/si1.pdf at 300 DPI (versioned re-OCR, "
    "torchcell-library mirror)"
)
#: MinerU version of the ``si1.md`` run, from the mirror's ``si1_ocr_provenance.json``.
SI_OCR_MINERU_VERSION = "4.2.3"

_OCR_METHOD = "MinerU OCR of the PDF (torchcell-library mirror)"


def _si(value: Any, quote: str, page: str, *, note: str | None = None) -> SourcedValue:
    """Bind a value to a verbatim quote in the sha256-pinned SI OCR ``si/si1.md``."""
    return SourcedValue(
        value=value,
        quote=quote,
        note=note,
        provenance=Provenance(
            source_uri=SI_MD_REL,
            citation_key=CITATION_KEY,
            sha256=SI_MD_SHA256,
            method=_OCR_METHOD,
            page=page,
        ),
    )


def _paper(
    value: Any, quote: str, page: str, *, note: str | None = None
) -> SourcedValue:
    """Bind a value to a verbatim quote in the sha256-pinned article OCR ``paper.md``."""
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


def _csm(value: Any, quote: str, *, note: str | None = None) -> SourcedValue:
    """Bind a CSM composition value to a verbatim quote in the pinned re-OCR text."""
    return SourcedValue(
        value=value,
        quote=quote,
        note=note,
        provenance=Provenance(
            source_uri=CSM_OCR_REL,
            citation_key=CITATION_KEY,
            sha256=CSM_OCR_SHA256,
            method=_CSM_OCR_METHOD,
            page="SI page 5, 'Saccharomyces cerevisiae growth media recipes', SC block",
        ),
    )


_TABLE_1 = "Supplementary Table 1 caption"
_RECIPES = "SI, 'Saccharomyces cerevisiae growth media recipes'"

N_SAMPLES = _si(
    5,
    "Growth was recorded in 96 well plates (n=5), Vol 200µl, by measuring "
    "$\\mathrm{OD}_{595}$ using a FLUOstar OPTIMA (BMG Labtech) plate reader.",
    _TABLE_1,
    note="the caption does not say what one of the five is; see SAMPLE_UNIT",
)
ASSAY = _si(
    AssayType.liquid_od_growth.value,
    N_SAMPLES.quote,
    _TABLE_1,
    note="OD595 of 200 µl liquid cultures in a 96-well plate reader",
)
MEASUREMENT = _si(
    MeasurementType.growth_rate.value,
    "Maximum growth rate was determined using a model free spline fit within the R "
    "package ‘grofit’ , values are given per hour.",
    _TABLE_1,
)
UNCERTAINTY_TYPE = _si(
    UncertaintyType.sample_sd.value,
    '<td rowspan="2">STDEV</td>',
    "Supplementary Table 1 header",
    note="the article's Fig. 1 legend says the same: '(n = 5; error bars, s.d.)'",
)
MEDIA_COLUMNS = _si(
    ["SC", "SM"],
    "The different strains were grown in either synthetic complete (SC) or synthetic "
    "minimal (SM) media.",
    _TABLE_1,
)
MATCHING_SM = _paper(
    "each strain's SM carries the supplements of the markers it carries",
    "(a) Growth of 16 yeast strains carrying the auxotrophies of the MATa collection "
    "(his3D, leu2D, ura3D and met15D) in all possible combinations in the matching "
    "synthetic minimal media (n = 5; error bars, s.d.). Red bars indicate "
    "$\\mu_{\\mathrm{max}}$ (Supplementary Table 1 for values)",
    "Figure 1 legend, panel a",
    note="panel b of the same legend speaks of 'the 16 minimal media'; the SM column "
    "of Supplementary Table 1 is this panel",
)
MARKER_KIND = _paper(
    ReleasedKind.deletion.value,
    "16 yeast strains carrying all possible combinations of the markers (histidine "
    "(his3D; his3D306-495, his3D1), leucine (leu2D), methionine (met15D) and uracil "
    "(ura3D)) used in the MATa version of the yeast deletion collection",
    "main text, paragraph 2",
    note="the article OCR renders the printed delta as 'D'; the Supplementary Table 1 "
    "OCR carries it as U+F044 after each marker label (TABLE_DELTA)",
)
#: The Symbol-font private-use code point the SI OCR carries for the printed delta.
DELTA_GLYPH = "\uf044"
TABLE_DELTA = _si(
    "Δ",
    "<td>leu2\uf044 ura3\uf044 met15\uf044 his3\uf044</td>",
    "Supplementary Table 1, first data row",
    note="U+F044 is the Symbol-font code point of the capital delta the PDF prints "
    "after each marker label; it is read as the deletion mark and written as U+0394 "
    "in strain_label",
)
STRAIN = _paper(
    "S288C",
    "This new deletant library is based on the popular S228c (MATa) knock-out "
    "collection",
    "main text, paragraph 1",
    note="'S228c' is the article's own spelling; the Supplementary Table 1 caption "
    "writes 'S288c gene deletion collection'. The 16-strain panel is given no strain "
    "name of its own",
)

#: Why the 13 Supplementary Table 2 rows are held out: the hit list names genes of a
#: collection whose background genotype both texts defer to the collection's own paper.
TABLE_2_HOST = _si(
    "Tet-OFF essential collection; background genotype deferred to SI ref. 6",
    "370 strains of the titratable-promoter (Tet-OFF) essential collection  exhibit a "
    "lethal phenotype after being replicated to SC media containing 40µg/ml "
    "doxycycline (DOX).",
    "Supplementary Table 2 caption",
    note="the OCR drops the reference superscript after 'collection' (SI ref. 6: "
    "'Mnaimneh, S. et al. Exploration of essential gene functions via titratable "
    "promoter alleles. Cell 118, 31-44 (2004).'); the article's own sentence "
    "'reintroduced auxotrophic markers into the MATa versions of the S288c-based "
    "deletion collection (5,185 strains)<sup>1</sup> and the titratable-promoter "
    "essential collection (839 strains)<sup>3</sup>' names no marker of that "
    "collection either",
)

#: NOT a sourced value. The caption says "(n=5)" and nothing about what one of the
#: five is, while the schema requires a unit beside a sample SD. The conservative label
#: is stored (no claim of independent biological origin) and flagged for review.
SAMPLE_UNIT = SampleUnit.technical_replicate

#: Human-readable definition of the stored number.
UNITS = "h^-1 (maximum specific growth rate, µmax, model-free spline fit, grofit)"

#: The label of the one row that carries no marker.
PROTOTROPH_LABEL = "prototroph"
#: Data rows the pinned table holds; the build refuses any other count.
N_TABLE_1_ROWS = 16
#: Hit-list rows of Supplementary Table 2, counted at build time and not stored.
N_TABLE_2_ROWS = 13
IDENTIFIER_KIND = (
    "marker label in the Sample column of Supplementary Table 1, without its delta"
)
GENE_NAMESPACE: Final = "scerevisiae_s288c_sgd_systematic"

_UG_ML = ConcentrationUnit.ug_per_ml
_G_L = ConcentrationUnit.g_per_l
_MG_L_NOTE = "printed in mg / l, which is numerically ug/mL"


def _recipe(value: str, quote: str, *, note: str | None = None) -> SourcedValue:
    """A recipe row of the SI media section, quoted as the OCR table cells."""
    return _si(value, quote, _RECIPES, note=note)


_YNB_ROW = _recipe(
    "6.7 g/l yeast nitrogen base (Sigma Y0626)",
    "<td>6.7</td><td>g / l</td><td>yeast nitrogen base (YNB) $^{10}$ </td>"
    "<td>Sigma</td><td>Y0626</td>",
)
_GLUCOSE_ROW = _recipe(
    "20 g/l glucose",
    "<td>20</td><td>g / l</td><td>glucose</td><td>MERCK</td><td>1.083422500</td>",
)
_SM_HEADER = _recipe("SM", '<td colspan="5">2. Synthetic minimal media (SM)*</td>')
_SC_HEADER = _recipe("SC", '<td colspan="5">2. Synthetic complete media (SC)</td>')
_SM_URACIL_ROW = _recipe(
    "20 mg/l uracil",
    "<td>20</td><td>mg / l</td><td>uracil, in 200μM NaOH</td><td>Sigma</td>"
    "<td>U8000</td>",
)
_SM_METHIONINE_ROW = _recipe(
    "60 mg/l methionine",
    "<td>60</td><td>mg / l</td><td>methionine*</td><td>Sigma</td><td>M9625</td>",
    note="the recipe footnote on the Fig. 1c 1X/10X comparison gives '20mg/l; "
    "200mg/l methionine'; the recipe row is what is stored",
)
_LEUCINE_ROW = _recipe(
    "60 mg/l leucine",
    "<td>60</td><td>mg / l</td><td>leucine</td><td>Sigma</td><td>L8000</td>",
)
_HISTIDINE_ROW = _recipe(
    "20 mg/l histidine",
    "<td>20</td><td>mg / l</td><td>histidine</td><td>Sigma</td><td>H8000</td>",
    note="the recipe writes 'histidine'; stored as L-histidine, the proteinogenic "
    "amino acid the his3 auxotrophy requires",
)
_SC_URACIL_ROW = _recipe(
    "20 mg/l uracil",
    "<td>20</td><td>mg / l</td><td>uracil in 200μM NaOH</td><td>Sigma</td>"
    "<td>U8000</td>",
)
_SC_ADENINE_ROW = _recipe(
    "10 mg/l adenine hemisulfate",
    "<td>10</td><td>mg / l</td><td>adenine hemisulfate, in 100μM NaOH</td>"
    "<td>Sigma</td><td>A9126</td>",
)
_SC_TRYPTOPHAN_CSM_ROW = _recipe(
    "40 mg/l tryptophan + complete supplement mixture (CSM)(-Ade-His-Leu-Trp-Ura)",
    '<td rowspan="16">40</td><td rowspan="16">mg / l</td><td rowspan="16">'
    "tryptophan+ complete supplement mixture (CSM)(-Ade-His-Leu-Trp-Ura) "
    "containing:</td>",
    note="this text merges the tryptophan row (40 mg/l, Sigma T0254) with the CSM "
    "line and carries the CSM's constituent rows as empty cells; the 40 mg/l is "
    "tryptophan's alone, and the constituents are quoted from the re-OCR (CSM_ROWS)",
)
_CSM_HEADER = _csm(
    "complete supplement mixture (CSM)(-Ade-His-Leu-Trp-Ura), MPBio 4550-122",
    '<td rowspan="2">tryptophan+ complete supplement mixture (CSM)'
    "(-Ade-His-Leu-Trp-Ura) containing:</td><td>Sigma</td><td>T0254</td></tr>"
    "<tr><td>MPBio</td><td>4550-122</td>",
)
#: The nine constituent rows of the CSM as printed: (label, mg/l).
_CSM_PRINTED: tuple[tuple[str, float], ...] = (
    ("L-arginine HCl", 50.0),
    ("L-aspartic Acid", 80.0),
    ("L-isoleucine", 50.0),
    ("L-lysine HCl", 50.0),
    ("L-methionine", 20.0),
    ("L-phenylalanine", 50.0),
    ("L-threonine", 100.0),
    ("L-tyrosine", 50.0),
    ("L-valine", 140.0),
)
CSM_ROWS: tuple[SourcedValue, ...] = tuple(
    _csm(
        f"{amount:g} mg/l {label}", f"<td>{amount:g}</td><td>mg/l</td><td>{label}</td>"
    )
    for label, amount in _CSM_PRINTED
)


def _defined(
    name: str,
    role: MediaComponentRole,
    value: float,
    unit: ConcentrationUnit,
    row: SourcedValue,
    *,
    note: str | None = None,
) -> MediaComponent:
    """One single-substance recipe row, resolved through the shared compound table."""
    return MediaComponent(
        compound=resolved_compound(name),
        role=role,
        concentration=Concentration(value=value, unit=unit),
        provenance=[row],
        note=note,
    )


def _base_components() -> list[MediaComponent]:
    """YNB and glucose, the two rows SM and SC share."""
    return [
        MediaComponent(
            compound=Compound(name="yeast nitrogen base (YNB)"),
            role=MediaComponentRole.other,
            definition=ComponentDefinition.composition_deferred,
            concentration=Concentration(value=6.7, unit=_G_L),
            provenance=[_YNB_ROW],
            note="Sigma Y0626; the recipe defers its composition to its reference 10 "
            "(Wickerham 1951)",
        ),
        _defined(
            "D-glucose", MediaComponentRole.carbon_source, 20.0, _G_L, _GLUCOSE_ROW
        ),
    ]


#: marker label -> the SM supplement row that complements it.
SM_SUPPLEMENTS: dict[str, Callable[[], MediaComponent]] = {
    "ura3": lambda: _defined(
        "uracil",
        MediaComponentRole.nucleobase,
        20.0,
        _UG_ML,
        _SM_URACIL_ROW,
        note=_MG_L_NOTE,
    ),
    "met15": lambda: _defined(
        "L-methionine",
        MediaComponentRole.amino_acid,
        60.0,
        _UG_ML,
        _SM_METHIONINE_ROW,
        note=_MG_L_NOTE,
    ),
    "leu2": lambda: _defined(
        "L-leucine",
        MediaComponentRole.amino_acid,
        60.0,
        _UG_ML,
        _LEUCINE_ROW,
        note=_MG_L_NOTE,
    ),
    "his3": lambda: _defined(
        "L-histidine",
        MediaComponentRole.amino_acid,
        20.0,
        _UG_ML,
        _HISTIDINE_ROW,
        note=_MG_L_NOTE,
    ),
}
#: The order the SM recipe lists its supplements in.
_SM_RECIPE_ORDER = ("ura3", "met15", "leu2", "his3")


def sm_medium(markers: tuple[str, ...]) -> Media:
    """The matching synthetic minimal medium of a strain carrying ``markers``.

    YNB + glucose + the SM recipe row of each marker, in recipe order. A marker the SM
    recipe has no row for raises ``KeyError``: the pinned table holds only the four.
    """
    for marker in markers:
        if marker not in SM_SUPPLEMENTS:
            raise KeyError(f"no SM supplement row for marker {marker!r}")
    present = [m for m in _SM_RECIPE_ORDER if m in markers]
    supplements = [SM_SUPPLEMENTS[m]() for m in present]
    names = [c.compound.name for c in supplements]
    suffix = " + " + " + ".join(names) if names else ", no supplement"
    return Media(
        name=f"SM (synthetic minimal, Mulleder 2012: YNB + glucose){suffix}",
        state="liquid",
        is_synthetic=True,
        base_medium="SD",
        components=[*_base_components(), *supplements],
        provenance=[_SM_HEADER, MEDIA_COLUMNS, MATCHING_SM],
    )


def csm_components() -> list[MediaComponent]:
    """The CSM (-Ade-His-Leu-Trp-Ura) expanded into its nine printed constituents.

    Each label is stored as printed (``L-arginine HCl`` is the salt, not the free
    base) through the shared compound table; each amount is the recipe's mg/l.
    """
    return [
        _defined(
            label,
            MediaComponentRole.amino_acid,
            amount,
            _UG_ML,
            row,
            note=_MG_L_NOTE + "; a constituent of the complete supplement mixture "
            "(CSM)(-Ade-His-Leu-Trp-Ura), MPBio 4550-122, as the recipe lists it",
        )
        for (label, amount), row in zip(_CSM_PRINTED, CSM_ROWS, strict=True)
    ]


def sc_medium() -> Media:
    """The paper's synthetic complete medium, as its SI recipe prints it."""
    return Media(
        name="SC (synthetic complete, Mulleder 2012: YNB + glucose + uracil + adenine "
        "+ leucine + histidine + tryptophan + CSM -Ade-His-Leu-Trp-Ura, 9 amino acids)",
        state="liquid",
        is_synthetic=True,
        base_medium="SC",
        components=[
            *_base_components(),
            _defined(
                "uracil",
                MediaComponentRole.nucleobase,
                20.0,
                _UG_ML,
                _SC_URACIL_ROW,
                note=_MG_L_NOTE,
            ),
            MediaComponent(
                compound=resolved_compound("adenine hemisulfate"),
                role=MediaComponentRole.nucleobase,
                concentration=Concentration(value=10.0, unit=_UG_ML),
                provenance=[_SC_ADENINE_ROW],
                note=_MG_L_NOTE,
            ),
            _defined(
                "L-leucine",
                MediaComponentRole.amino_acid,
                60.0,
                _UG_ML,
                _LEUCINE_ROW,
                note=_MG_L_NOTE,
            ),
            _defined(
                "L-histidine",
                MediaComponentRole.amino_acid,
                20.0,
                _UG_ML,
                _HISTIDINE_ROW,
                note=_MG_L_NOTE,
            ),
            _defined(
                "L-tryptophan",
                MediaComponentRole.amino_acid,
                40.0,
                _UG_ML,
                _SC_TRYPTOPHAN_CSM_ROW,
                note=_MG_L_NOTE + "; the OCR merges this row with the CSM line",
            ),
            *csm_components(),
        ],
        provenance=[_SC_HEADER, MEDIA_COLUMNS, _CSM_HEADER],
    )


def _looked_in(page: str) -> Provenance:
    return Provenance(
        source_uri=SI_MD_REL,
        citation_key=CITATION_KEY,
        sha256=SI_MD_SHA256,
        method=_OCR_METHOD,
        page=page,
    )


_CONDITION_GAP_NOTE = (
    "the Supplementary Table 1 caption gives the plate format, volume, wavelength and "
    "reader and nothing else; the article states 30 C only for the YPD chronological "
    "lifespan cultures of Fig. 1e, a different experiment"
)


def environment(media: Media) -> Environment:
    """A plate-reader culture in ``media``; temperature and oxygen regime unstated."""
    return Environment(
        media=media,
        temperature=None,
        aerobicity=None,
        provenance_gaps=[
            ProvenanceGap(
                field=field,
                reason=ProvenanceGapReason.not_reported_by_primary,
                looked_in=_looked_in(_TABLE_1),
                note=_CONDITION_GAP_NOTE,
            )
            for field in ("temperature", "aerobicity")
        ],
    )


def phenotype(mu_max: float, stdev: float) -> EnvironmentResponsePhenotype:
    """One released (µmax, STDEV) pair as a growth-rate environment response."""
    return EnvironmentResponsePhenotype(
        measurement_type=MeasurementType.growth_rate,
        assay_type=AssayType.liquid_od_growth,
        environment_response=mu_max,
        environment_response_uncertainty=stdev,
        environment_response_uncertainty_type=UncertaintyType.sample_sd,
        n_samples=N_SAMPLES.value,
        sample_unit=SAMPLE_UNIT,
        units=UNITS,
    )


def genotype(label: str) -> Genotype:
    """The genotype a ``Sample`` label states: one released marker label per token."""
    if label == PROTOTROPH_LABEL:
        return Genotype(perturbations=[])
    return Genotype(
        perturbations=[
            ReleasedIdentifierPerturbation(
                systematic_gene_name=marker,
                gene_namespace=GENE_NAMESPACE,
                perturbed_gene_name=marker,
                identifier_kind=IDENTIFIER_KIND,
                strain_label=label.replace(DELTA_GLYPH, TABLE_DELTA.value),
                released_kind=ReleasedKind.deletion,
            )
            for marker in markers_of(label)
        ]
    )


def markers_of(label: str) -> tuple[str, ...]:
    """The marker labels of a ``Sample`` cell, in the order it prints them.

    Each token is a label followed by the delta glyph; a token without it raises, since
    the row would then not state a deletion.
    """
    if label == PROTOTROPH_LABEL:
        return ()
    tokens = label.split()
    for token in tokens:
        if not token.endswith(DELTA_GLYPH) or token == DELTA_GLYPH:
            raise ValueError(f"marker token {token!r} of {label!r} carries no delta")
    return tuple(token.removesuffix(DELTA_GLYPH) for token in tokens)


# --------------------------------------------------------------------------- #
# Parsing the pinned OCR
# --------------------------------------------------------------------------- #
class Table1Row(BaseModel):
    """One data row of Supplementary Table 1, as released."""

    sample: str
    sc_mu_max: float
    sc_stdev: float
    sm_mu_max: float
    sm_stdev: float


#: The header run that fixes the column order: Sample, SC value, STDEV, SM value, STDEV.
TABLE_1_HEADER = (
    '<td rowspan="2">Sample</td><td rowspan="2">µmax h-<sup>1</sup> SC media</td>'
    '<td rowspan="2">STDEV</td><td rowspan="2">µmax h-<sup>1</sup> SM media</td>'
    '<td rowspan="2">STDEV</td>'
)
_TABLE_1_ROW_RE = re.compile(
    r"<tr><td>([^<]+)</td><td>(\d+\.\d+)</td><td>(\d+\.\d+)</td>"
    r"<td>(\d+\.\d+)</td><td>(\d+\.\d+)</td></tr>"
)
_TABLE_2_ANCHOR = '<table><tr><td colspan="2">Gene</td></tr>'
_TABLE_2_ROW_RE = re.compile(
    r'<tr><td colspan="2">([^<]+)</td></tr>|<tr><td>([^<]+)</td><td>[^<]+</td></tr>'
)


def _table_after(si_md: str, anchor: str, what: str) -> str:
    """The text from ``anchor`` to the end of its HTML table."""
    start = si_md.find(anchor)
    if start < 0:
        raise RuntimeError(f"{what} not found in {SI_MD}")
    return si_md[start : si_md.index("</table>", start)]


def parse_table_1(si_md: str) -> list[Table1Row]:
    """The 16 data rows of Supplementary Table 1, in release order.

    Raises unless the pinned header (SC columns before SM columns) is present and
    exactly ``N_TABLE_1_ROWS`` rows follow it: a re-OCR that moved a column or lost a
    row must not be ingested.
    """
    body = _table_after(si_md, TABLE_1_HEADER, "the Supplementary Table 1 header")
    rows = [
        Table1Row(
            sample=sample.strip(),
            sc_mu_max=float(sc),
            sc_stdev=float(sc_sd),
            sm_mu_max=float(sm),
            sm_stdev=float(sm_sd),
        )
        for sample, sc, sc_sd, sm, sm_sd in _TABLE_1_ROW_RE.findall(body)
    ]
    if len(rows) != N_TABLE_1_ROWS:
        raise RuntimeError(
            f"Supplementary Table 1 has {len(rows)} data rows in {SI_MD}, expected "
            f"{N_TABLE_1_ROWS}"
        )
    return rows


def parse_table_2_genes(si_md: str) -> list[str]:
    """The gene names of Supplementary Table 2 (the Tet-OFF rescue hit list)."""
    body = _table_after(si_md, _TABLE_2_ANCHOR, "Supplementary Table 2")
    body = body[len(_TABLE_2_ANCHOR) :]
    return [a or b for a, b in _TABLE_2_ROW_RE.findall(body)]


# --------------------------------------------------------------------------- #
# Raw mirror
# --------------------------------------------------------------------------- #
def _data_root() -> str:
    """``DATA_ROOT`` from the environment (the mirror + build tree live under it)."""
    return os.environ["DATA_ROOT"]


def raw_mirror_dir(data_root: str | None = None) -> Path:
    """``$DATA_ROOT/torchcell-raw/mullederPrototrophicDeletionMutant2012``."""
    return Path(data_root or _data_root()) / RAW_DIR_REL


def deposit_si_ocr(si_md_path: str | Path, data_root: str | None = None) -> Path:
    """Add the SI OCR ``si/si1.md`` to the raw mirror beside the PDF it was read from.

    The raw mirror is created by the retrieval stage with ``si/si1.pdf`` only; the
    table the loader parses is in the MinerU text of that PDF, a DERIVED artifact kept
    in the library mirror. This copies it in (verified against ``SI_MD_SHA256``) and
    appends its record, with the OCR run as its processing provenance, to the existing
    ``manifest.json``. Idempotent by sha256.
    """
    verify_sha256(si_md_path, SI_MD_SHA256)
    root = raw_mirror_dir(data_root)
    manifest_path = root / "manifest.json"
    manifest = Manifest.model_validate_json(manifest_path.read_text())
    dest = root / SI_MD_REL
    if dest.exists():
        verify_sha256(dest, SI_MD_SHA256)
    else:
        shutil.copy2(si_md_path, dest)
    if all(record.path != SI_MD_REL for record in manifest.files):
        manifest.files.append(
            ArtifactRecord(
                path=SI_MD_REL,
                role=ROLE_SI_OCR,
                bytes=dest.stat().st_size,
                sha256=SI_MD_SHA256,
                source="mineru-ocr",
                processing=ProcessingRecord(
                    processor="torchcell.literature.ocr.ocr_pdf",
                    tool="mineru",
                    version=SI_OCR_MINERU_VERSION,
                    params={
                        "provenance_record": (
                            f"torchcell-library/{CITATION_KEY}/si/"
                            "si1_ocr_provenance.json"
                        ),
                        "deposited_at": datetime.now(UTC).isoformat(),
                    },
                    input_sha256=[SI_PDF_SHA256],
                ),
            )
        )
        manifest_path.write_text(manifest.model_dump_json(indent=2))
    return dest


class DropLog(BaseModel):
    """The build's accounting of released rows against stored records."""

    dataset: str
    source_records: int
    kept_records: int
    dropped_records: int
    rules: list[dict[str, Any]]


_RAW_PINS = {SI_PDF: SI_PDF_SHA256, SI_MD: SI_MD_SHA256}
_RAW_RELS = {SI_PDF: SI_PDF_REL, SI_MD: SI_MD_REL}


@register_dataset
class AuxotrophyGrowthRateMulleder2012Dataset(ExperimentDataset):
    """Mulleder 2012 Supplementary Table 1: µmax of 16 marker strains in SC and SM."""

    organism = Organism.scerevisiae

    def __init__(
        self,
        root: str = "data/torchcell/auxotrophy_growth_rate_mulleder2012",
        io_workers: int = 0,
        transform: Callable[..., Any] | None = None,
        pre_transform: Callable[..., Any] | None = None,
        **kwargs: Any,
    ) -> None:
        """Initialize; every strain is stored under the label the table releases."""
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
        """The supplementary PDF and the OCR text the table is parsed from."""
        return [SI_PDF, SI_MD]

    def download(self) -> None:
        """Copy both pinned files from the raw mirror into ``raw/``, verifying each."""
        mirror = raw_mirror_dir()
        os.makedirs(self.raw_dir, exist_ok=True)
        for name, expected in _RAW_PINS.items():
            src = mirror / _RAW_RELS[name]
            if not src.exists():
                raise RuntimeError(f"required raw artifact missing from mirror: {src}")
            copy_verified(src, osp.join(self.raw_dir, name), expected)
        log.info("Mulleder 2012 SI copied into %s (sha256 verified)", self.raw_dir)

    def _reference(
        self, media: Media, row: Table1Row, column: str
    ) -> EnvironmentResponseExperimentReference:
        """The prototroph row of one column, in its own medium, against S288C."""
        mu_max, stdev = (
            (row.sc_mu_max, row.sc_stdev)
            if column == "SC"
            else (row.sm_mu_max, row.sm_stdev)
        )
        return EnvironmentResponseExperimentReference(
            dataset_name=self.name,
            genome_reference=ReferenceGenome(
                species="Saccharomyces cerevisiae",
                strain=STRAIN.value,
                assembly_set=SGD_S288C_R64,
                assembly_accession=SGD_S288C_R64_GENBANK_ACCESSION,
            ),
            environment_reference=environment(media),
            phenotype_reference=phenotype(mu_max, stdev),
        )

    @post_process
    def process(self) -> None:
        """Build one record per (strain, medium) cell pair of the table; write LMDB."""
        verify_raw_files(self.raw_dir, _RAW_PINS)
        si_md = Path(osp.join(self.raw_dir, SI_MD)).read_text(encoding="utf-8")
        rows = parse_table_1(si_md)
        held_out = parse_table_2_genes(si_md)
        prototrophs = [row for row in rows if row.sample == PROTOTROPH_LABEL]
        if len(prototrophs) != 1:
            raise RuntimeError(
                f"expected one {PROTOTROPH_LABEL!r} row, found {len(prototrophs)}"
            )
        publication = Publication(doi=DOI, doi_url=f"https://doi.org/{DOI}")
        sc = sc_medium()
        references = {
            "SC": self._reference(sc, prototrophs[0], "SC"),
            "SM": self._reference(sm_medium(()), prototrophs[0], "SM"),
        }

        os.makedirs(self.preprocess_dir, exist_ok=True)
        os.makedirs(self.processed_dir, exist_ok=True)
        env, interned_env = self._open_write_lmdb(osp.join(self.processed_dir, "lmdb"))
        idx = 0
        with env.begin(write=True) as txn, interned_env.begin(write=True) as itxn:
            for row in tqdm(rows, desc="mulleder2012"):
                cells = (
                    ("SC", sc, row.sc_mu_max, row.sc_stdev),
                    (
                        "SM",
                        sm_medium(markers_of(row.sample)),
                        row.sm_mu_max,
                        row.sm_stdev,
                    ),
                )
                for column, media, mu_max, stdev in cells:
                    experiment = EnvironmentResponseExperiment(
                        dataset_name=self.name,
                        genotype=genotype(row.sample),
                        environment=environment(media),
                        phenotype=phenotype(mu_max, stdev),
                    )
                    txn.put(
                        f"{idx}".encode(),
                        self._intern_record(
                            experiment, references[column], publication, itxn
                        ),
                    )
                    idx += 1
        env.close()
        interned_env.close()

        released = 2 * len(rows) + len(held_out)
        drop_log = DropLog(
            dataset=self.name,
            source_records=released,
            kept_records=idx,
            dropped_records=released - idx,
            rules=[
                {
                    "rule": "supplementary_table_2_host_genotype_not_stated",
                    "scope": "table",
                    "description": (
                        "Supplementary Table 2 names the Tet-OFF essential-collection "
                        "genes whose lethal phenotype on SC + doxycycline was lost "
                        "after transformation with pHLUM. The release does not state "
                        "the strains' genotype (constitution principle 2): neither "
                        "the paper nor the SI says which auxotrophic markers or "
                        "promoter construct the Tet-OFF collection carries; both "
                        "defer to Mnaimneh et al. 2004 (Cell 118, 31-44), which is "
                        "not mirrored. Not an author withdrawal."
                    ),
                    "quote": TABLE_2_HOST.quote,
                    "source_uri": SI_MD_REL,
                    "sha256": SI_MD_SHA256,
                    "n_records": len(held_out),
                    "items": held_out,
                }
            ],
        )
        with open(osp.join(self.preprocess_dir, "dropped_records.json"), "w") as handle:
            handle.write(drop_log.model_dump_json(indent=2))
        log.info("Wrote %d Mulleder 2012 growth-rate records to LMDB", idx)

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
    root = osp.join(data_root, "data/torchcell/auxotrophy_growth_rate_mulleder2012")
    dataset = AuxotrophyGrowthRateMulleder2012Dataset(root=root)
    print(f"len = {len(dataset)}")
    print(json.dumps(dataset[0]["experiment"], indent=2, default=str)[:3000])


if __name__ == "__main__":
    main()
