# torchcell/datasets/scerevisiae/aulakh2025.py
# [[torchcell.datasets.scerevisiae.aulakh2025]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/datasets/scerevisiae/aulakh2025.py
"""Aulakh et al. 2025 (Cell Systems 16:101319): deletion-collection growth on metal-depleted media.

The paper's own genome-scale genotype x environment data is the growth screen of the
prototrophic haploid deletion collection on synthetic minimal (SM) agarose depleted of
one metal at a time. Supplementary Table S15 (sheet ``ST_15`` of
``metallica_manuscript_supplementary_tables.xlsx``, Zenodo record 18428635) releases one
row per (ORF, condition): 80,833 rows, 4,759 ORFs, 17 conditions. Two dataset classes
store that one sheet, every row in each:

- ``EnvMetalDepletionFitnessAulakh2025Dataset``: ``mean_fitness_log2``, the mean over
  the strain's colonies on that medium of log2(grid-corrected colony size). The grid
  is the his3 deletion control strain pinned on every plate, so 0 = grows like the
  control strain on the same medium (``MeasurementType.log2_ratio``).
- ``EnvMetalDepletionEffectAulakh2025Dataset``: ``mean_effect_size_log2`` with its
  Welch p-value and Benjamini-Hochberg adjusted p-value. The released numbers satisfy
  effect = mean_fitness_log2(condition) - mean_fitness_log2(AE) for the same ORF to
  1.1e-14 on all 80,833 rows, so the effect is the SAME strain's fitness on the
  depleted medium minus on the control medium ``AE`` (``differential_fitness``), and
  its reference is the control medium. The 4,759 ``AE`` rows carry the release's own
  0 / 1 / 1 and are stored as released.

Signed log2 values are why both sit on ``EnvironmentResponsePhenotype`` and not on
``FitnessPhenotype``, which is a positive linear ratio that clamps non-positive values.

NOT STORED from the sheet, each derivable from what is stored: ``metal`` (the element
of the condition label), ``significant`` (adjusted p < 0.10 and |effect| > log2(1.2),
``_SIGNIFICANCE_RULE``; the rule reproduces the column on all 80,833 rows),
``sig_in_metal`` and ``sig_in_any_metal`` (that call OR-ed over a metal's conditions
and over all conditions).

NOT RELEASED: the per-colony measurements. The paper counts 357,972 colony sizes
(``_COLONY_COUNT``) but neither Zenodo version (10708992, 18428635) nor the code
archive (15047222) carries them; the released ``observation_count`` column sums to
352,380 and is stored per record as ``n_samples`` (``SampleUnit.colony``). No
dispersion is released, so no uncertainty is stored.

GENOTYPE: the ORF cell as released (#1045, "the data is the data"). An ORF-shaped
name goes on ``KanMxDeletionPerturbation``; the three released spellings that are not
(``YAL043C-a``, ``YLR287-A``, ``YML009c``) go on ``ReleasedIdentifierPerturbation``
verbatim. No genome is consulted. ``YOR202W`` is the his3 deletion control strain
itself (1,686 to 2,364 colonies per condition). Every strain also carries the pHLUM
prototrophy plasmid (``_PROTOTROPHY``), which is not yet modeled as genotype content.

ENVIRONMENT: 17 media from Methods Table S9 (sheet ``ST_M9`` of
``metallica_manuscript_supplementary_tables_M.xlsx``), 30 C, 2 days. ``AE`` is the
complete SM agarose (``SM_AllEle``); an omission moves the salt into ``dropouts``, a
reduction restates its concentration, and the K and Mg media add the sodium salt the
recipe substitutes. ``Fe_DiP`` is the Fe-omission medium plus 0.05 mM 2,2'-dipyridyl
as a ``SmallMoleculePerturbation``. The ST_15 label to ST_M9 row mapping is by label
(``_CONDITIONS``); ``K50`` is ``K_x/50``, the series whose excluded plate
(``_K50_PLATE``) explains its lower counts. Recipe concentrations are released in
mg/L and recorded in the numerically equal ug/mL unit.
"""

import logging
import os
import os.path as osp
import pickle
import re
from collections.abc import Callable
from typing import Any

import lmdb
import pandas as pd
from pydantic import BaseModel, Field
from tqdm import tqdm

from torchcell.data import (
    ExperimentDataset,
    Organism,
    link_verified,
    post_process,
    verify_raw_files,
)
from torchcell.datamodels.compound_identity import resolved_compound
from torchcell.datamodels.media import dropout
from torchcell.datamodels.schema import (
    AssayType,
    Concentration,
    ConcentrationUnit,
    Environment,
    EnvironmentPerturbationType,
    EnvironmentResponseExperiment,
    EnvironmentResponseExperimentReference,
    EnvironmentResponsePhenotype,
    Experiment,
    ExperimentReference,
    Genotype,
    KanMxDeletionPerturbation,
    MeasurementType,
    Media,
    MediaComponent,
    MediaComponentRole,
    Publication,
    ReferenceGenome,
    ReleasedIdentifierPerturbation,
    ReleasedKind,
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

DOI = "10.1016/j.cels.2025.101319"
CITATION_KEY = "aulakhMolecularLandscapeCellular2025"

# Provenance anchors. ``paper.md`` is the MinerU OCR in the LIBRARY mirror; the two
# workbooks are the Zenodo 18428635 files in the RAW mirror.
_PAPER_MD = "paper.md"
_PAPER_MD_SHA256 = "a1887a24dcb38e28797b05f8d1bea23e5d421e7f246e27f054a9197d2913b5f6"
_TABLES_FILENAME = "metallica_manuscript_supplementary_tables.xlsx"
_TABLES_SHA256 = "517fd765133191b77cd5ab978a8fc63ba9c351c5d874ccfeb99e797c1fb1f518"
_TABLES_RAW_RELPATH = f"si/{_TABLES_FILENAME}"
_METHODS_FILENAME = "metallica_manuscript_supplementary_tables_M.xlsx"
_METHODS_SHA256 = "806c6d1ed6f56c170a632368d736fa41d2264fa072f44606133c6f0754eb2a40"
_METHODS_RAW_RELPATH = f"si/{_METHODS_FILENAME}"
_GROWTH_SHEET = "ST_15"
_RECIPE_SHEET = "ST_M9"
ZENODO_RECORD_URL = "https://zenodo.org/records/18428635"
RAW_MIRROR_REL = f"torchcell-raw/{CITATION_KEY}"

#: The eleven columns of sheet ST_15, in released order.
GROWTH_COLUMNS = (
    "ORF",
    "condition",
    "mean_effect_size_log2",
    "mean_fitness_log2",
    "observation_count",
    "p_Welch",
    "p_Welch_BH",
    "significant",
    "metal",
    "sig_in_metal",
    "sig_in_any_metal",
)
_ACCOUNTING_FILENAME = "release_accounting.json"
_SYSTEMATIC_RE = re.compile(r"^Y[A-P][LR]\d{3}[WC](-[A-Z])?$")
_CONTROL_CONDITION = "AE"


def _paper_sv(value: Any, quote: str, note: str | None = None) -> SourcedValue:
    """A value sourced from the mirrored OCR of the paper (STAR Methods)."""
    return SourcedValue(
        value=value,
        quote=quote,
        note=note,
        provenance=Provenance(
            source_uri=_PAPER_MD,
            citation_key=CITATION_KEY,
            sha256=_PAPER_MD_SHA256,
            method="MinerU OCR of the publisher PDF (library mirror)",
            page="Cell Systems 16, 101319, STAR Methods",
        ),
    )


def _recipe_sv(
    value: Any, quote: str, cell: str, note: str | None = None
) -> SourcedValue:
    """A value sourced from a verbatim cell of Methods Table S9 (sheet ST_M9)."""
    return SourcedValue(
        value=value,
        quote=quote,
        note=note,
        provenance=Provenance(
            source_uri=_METHODS_RAW_RELPATH,
            citation_key=CITATION_KEY,
            sha256=_METHODS_SHA256,
            method="openpyxl cell read (raw mirror)",
            page=f"sheet {_RECIPE_SHEET!r}, {cell}",
        ),
    )


_TEMPERATURE = _paper_sv(
    30.0,
    "After 2 days of incubation at $30^{\\circ}\\mathrm{C}$ all plates were scanned "
    "on an Epson V800 PHOTO scanner in grey and transmission scanning mode at 600 dpi "
    "using pyphe.",
)

_DURATION_HOURS = _paper_sv(
    48.0,
    "After 2 days of incubation at $30^{\\circ}\\mathrm{C}$ all plates were scanned "
    "on an Epson V800 PHOTO scanner in grey and transmission scanning mode at 600 dpi "
    "using pyphe.",
    note="2 days on the assay plate, recorded as 48 hours",
)

_ASSAY = _paper_sv(
    AssayType.colony_size_array,
    "Images of agarose plates from the Epson V800 PHOTO scanner were processed using "
    "the Gitter R library to extract the colony size.",
)

_GRID = _paper_sv(
    "his3 deletion control strain grid on every plate",
    "At this stage, the reference grid was combined with the library by pinning the "
    "reference strain colonies onto the combined plates into the A1, D4 and C2 "
    "sub-positions in 1,536-spot format.",
    note="the grid the colony sizes are corrected against, which is why a "
    "mean_fitness_log2 of 0 means growth like the control strain on the same plate",
)

_CONTROL_STRAIN = _paper_sv(
    "YOR202W",
    "The same<sup>19</sup> deletion mutant library was employed for the growth screen "
    "under metal depletion conditions on agarose media and the his3Δ deletion strain "
    "was used as the control strain reference to assess growth alterations for this "
    "screen.",
    note="HIS3 is YOR202W; its ST_15 rows carry 1,686 to 2,364 colonies per "
    "condition against 2 to 18 for every other ORF",
)

_PROTOTROPHY = _paper_sv(
    "pHLUM",
    "The library contains a centromeric plasmid containing the HIS3, LEU2, URA5 and "
    "MET17 genes to restore prototrophy in the BY4741 strain.",
    note="carried by every strain of the screen and not yet modeled as genotype "
    "content; 'URA5' is the paper's word and is quoted as printed",
)

_LIBRARY = _paper_sv(
    "prototrophic haploid deletion collection",
    "The resulting assay contained four biological replicates of each strain in the "
    "PHKo collection.",
    note="the four replicates are four plate arrangements; the per-row colony count "
    "is the released observation_count column, stored as n_samples",
)

_EFFECT_DEFINITION = _paper_sv(
    MeasurementType.differential_fitness,
    "Next, pyphe-interpret was used to obtain effect sizes of each mutant relative to "
    "the control strain (Δhis3 from the haploid prototrophic library we used).",
    note="the sentence names the control STRAIN, but the released column equals "
    "mean_fitness_log2(condition) - mean_fitness_log2(AE) of the same ORF on all "
    "80,833 rows (max absolute difference 1.1e-14), so the stored reading is the one "
    "the numbers state: the same strain on the depleted medium minus on the control "
    "medium. The control strain enters one step earlier, in the grid correction",
)

_TEST = _paper_sv(
    "benjamini_hochberg",
    "The P values derived from Welch’s t-test for samples with unequal variance were "
    "corrected for multiple testing using the Benjamini-Hochberg method.",
)

_SIGNIFICANCE_RULE = _paper_sv(
    (0.10, 1.2),
    "A P value (adjusted) threshold of < 0.10 and an abs(log<sub>2</sub>(effect "
    "size)) > log<sub>2</sub>(1.2) was chosen to determine which mutants showed "
    "significantly altered growth in each condition.",
    note="reproduces the released 'significant' column on all 80,833 rows, which is "
    "why that column and its two roll-ups are not stored",
)

_COLONY_COUNT = _paper_sv(
    357972,
    "In total, 357,972 colony size measurements, corresponding to 4,759 unique "
    "deletion (and control) strains across 17 cultivation media conditions, remained "
    "after data processing.",
    note="the per-colony values are not in any deposit; the released "
    "observation_count column sums to 352,380",
)

_K50_PLATE = _paper_sv(
    "K50",
    "One plate (corresponding to the reduction of K to 1/50<sup>th</sup> the level in "
    "synthetic minimal agarose media) contained 13 contaminated footprints and was "
    "therefore excluded from further analysis.",
    note="K50 has 4,709 ORFs against 4,756 for K20 and K100, which is what fixes the "
    "label K50 to the 1/50 medium K_x/50 and so K20 and K100 to K_x/20 and K_x/100",
)

_MEDIA_SET = _paper_sv(
    20,
    "These media included two types of depletion for Ca and Fe [Ca omission, Ca "
    "omission with chelator EGTA (Ethylene glycol tetraacetic acid), Fe omission and "
    "Fe omission combined with the chelator dipyridyl (DiP)], three concentrations of "
    "K, Mg and Zn and three controls (SM media, SM with DiP and SM with EGTA).",
    note="17 of the 20 reach ST_15; the label 'Ca' is read as the omission without "
    "EGTA because the chelator arm of Fe is labeled 'Fe_DiP' and no label names EGTA",
)

FITNESS_UNITS = (
    "mean over the strain's colonies on one medium of log2(grid-corrected colony size); "
    "the grid is the his3 deletion control strain pinned on the same plate, so 0 = "
    "grows like the control strain (Table S15 column mean_fitness_log2)"
)
EFFECT_UNITS = (
    "mean_fitness_log2 on the condition medium minus mean_fitness_log2 of the same "
    "strain on the control medium AE (Table S15 column mean_effect_size_log2); "
    "p-value from Welch's t-test, adjusted by Benjamini-Hochberg within a condition"
)

_UG_ML = ConcentrationUnit.ug_per_ml
_ROLE = MediaComponentRole

#: Row 3 of ST_M9 ("Conc. (in mg/L) in SM"): (column header, compound, role, mg/L, cell).
_SM_RECIPE: tuple[tuple[str, str, MediaComponentRole, float, str], ...] = (
    ("H3BO3", "boric acid", _ROLE.trace_element, 0.5, "0.5"),
    ("CaCl2", "calcium chloride", _ROLE.bulk_salt, 100.0, "100"),
    ("CuSO4", "copper sulfate", _ROLE.trace_element, 0.04, "0.04"),
    ("FeCl3", "iron(III) chloride", _ROLE.trace_element, 0.2, "0.2"),
    ("KH2PO4", "potassium dihydrogen phosphate", _ROLE.bulk_salt, 1000.0, "1000"),
    ("MgSO4", "magnesium sulfate", _ROLE.bulk_salt, 500.0, "500"),
    (
        "MnCl2.4H2O (original media has MnSO4.4H2O - 0.4 mg/L )",
        "manganese(II) chloride tetrahydrate",
        _ROLE.trace_element,
        0.4,
        "0.4 ( change to account for difference in Cl and SO4)",
    ),
    (
        "(NH4)6Mo7O24 \xb7 4H2O",
        "ammonium heptamolybdate tetrahydrate",
        _ROLE.trace_element,
        0.2,
        "0.2 ( Change to account for different in Na and and NH4 molybdate)",
    ),
    ("NaCl", "sodium chloride", _ROLE.bulk_salt, 100.0, "100"),
    ("ZnSO4", "zinc sulfate", _ROLE.trace_element, 0.4, "0.4"),
    ("KI", "potassium iodide", _ROLE.trace_element, 0.1, "0.1"),
    ("(NH4)2SO4", "ammonium sulfate", _ROLE.nitrogen_source, 5000.0, "5000"),
    ("Biotin", "biotin", _ROLE.vitamin, 0.002, "0.002"),
    ("Ca Pantothenate", "calcium pantothenate", _ROLE.vitamin, 0.4, "0.4"),
    ("Folic Acid", "folic acid", _ROLE.vitamin, 0.002, "0.002"),
    ("p-Amino Benzoic Acid", "4-aminobenzoic acid", _ROLE.vitamin, 0.2, "0.2"),
)

#: The one ST_M9 column that holds five vitamins, and its row-3 cell.
_BASE_HEADER = (
    "Base minimal media (myinositol + nicotinic acid + pyridoxine HCl + riboflavin + "
    "thiamine HCl)"
)
_BASE_CELL = "(2 + 0.4 + 0.4 +0.2 + 0.4)"
_BASE_VITAMINS: tuple[tuple[str, float], ...] = (
    ("myo-inositol", 2.0),
    ("nicotinic acid", 0.4),
    ("pyridoxine hydrochloride", 0.4),
    ("riboflavin", 0.2),
    ("thiamine hydrochloride", 0.4),
)
_GLUCOSE_CELL = "2% ( 20g/L)"
_AGAROSE_CELL = "1% (1g/100mL)"
_DIP_CELL = "0.05mM ( 7.809 ug/mL)"
_NAH2PO4_CELL = "to sub PO4 lost when removing KH2PO4"
_NA2SO4_CELL = "to sub SO4 lost when removing MgSO4"


def _mg_per_l(value: float) -> Concentration:
    """A released mg/L amount in the numerically equal ug/mL unit."""
    return Concentration(value=value, unit=_UG_ML)


def _sm_components() -> list[MediaComponent]:
    """The complete SM agarose of ST_M9 row ``SM_AllEle``, one component per reagent."""
    vitamins = [
        MediaComponent(
            compound=resolved_compound(name),
            role=_ROLE.vitamin,
            concentration=_mg_per_l(amount),
            provenance=[
                _recipe_sv(
                    amount,
                    _BASE_CELL,
                    f"column {_BASE_HEADER!r}, row 'Conc. (in mg/L) in SM'",
                    note="the cell lists five amounts in the order the column header "
                    "names the five vitamins",
                )
            ],
        )
        for name, amount in _BASE_VITAMINS
    ]
    salts = [
        MediaComponent(
            compound=resolved_compound(name),
            role=role,
            concentration=_mg_per_l(amount),
            provenance=[
                _recipe_sv(
                    amount, cell, f"column {header!r}, row 'Conc. (in mg/L) in SM'"
                )
            ],
        )
        for header, name, role, amount, cell in _SM_RECIPE
    ]
    glucose = MediaComponent(
        compound=resolved_compound("D-glucose"),
        role=_ROLE.carbon_source,
        concentration=Concentration(value=2.0, unit=ConcentrationUnit.percent_w_v),
        provenance=[
            _recipe_sv(
                2.0, _GLUCOSE_CELL, "column 'Glucose', row 'Conc. (in mg/L) in SM'"
            )
        ],
    )
    agarose = MediaComponent(
        compound=resolved_compound("agarose"),
        role=_ROLE.gelling_agent,
        concentration=Concentration(value=1.0, unit=ConcentrationUnit.percent_w_v),
        provenance=[
            _recipe_sv(
                1.0, _AGAROSE_CELL, "column 'Agarose', row 'Conc. (in mg/L) in SM'"
            )
        ],
    )
    return [*vitamins, *salts, glucose, agarose]


class ConditionSpec(BaseModel):
    """One ST_15 condition label and the ST_M9 medium row it names."""

    label: str = Field(description="the ST_15 'condition' cell, verbatim")
    recipe_row: str = Field(description="the ST_M9 'Media Name' cell, verbatim")
    salt: str | None = Field(
        default=None, description="the SM reagent the medium omits or reduces"
    )
    depleted_mg_per_l: float | None = Field(
        default=None,
        description="the ST_M9 'Depleted Conc (mg/L)' value; 0 = the salt is omitted",
    )
    depleted_cell: str | None = Field(
        default=None, description="that cell as released (a number or a formula)"
    )
    substitute: str | None = Field(
        default=None, description="the sodium salt the recipe adds in the salt's place"
    )
    substitute_cell: str | None = Field(
        default=None, description="the substitute's stock-volume formula, as released"
    )
    chelator: bool = Field(
        default=False, description="0.05 mM 2,2'-dipyridyl is added (Fe_0x+DiP)"
    )
    note: str | None = None


def _omit(
    label: str, recipe_row: str, salt: str, note: str | None = None
) -> ConditionSpec:
    return ConditionSpec(
        label=label,
        recipe_row=recipe_row,
        salt=salt,
        depleted_mg_per_l=0.0,
        depleted_cell="0",
        note=note,
    )


def _reduce(
    label: str,
    recipe_row: str,
    salt: str,
    amount: float,
    cell: str,
    substitute: str | None = None,
    substitute_cell: str | None = None,
) -> ConditionSpec:
    return ConditionSpec(
        label=label,
        recipe_row=recipe_row,
        salt=salt,
        depleted_mg_per_l=amount,
        depleted_cell=cell,
        substitute=substitute,
        substitute_cell=substitute_cell,
    )


_KH2PO4 = "potassium dihydrogen phosphate"
_MGSO4 = "magnesium sulfate"
_ZNSO4 = "zinc sulfate"
_NAH2PO4 = "sodium dihydrogen phosphate"
_NA2SO4 = "sodium sulfate"

#: The 17 ST_15 condition labels, in the order ST_M9 lists their media.
_CONDITIONS: tuple[ConditionSpec, ...] = (
    _omit(
        "Ca",
        "Ca_0x",
        "calcium chloride",
        note="calcium pantothenate (0.4 mg/L) stays in the recipe",
    ),
    _omit("Cu", "Cu_0x", "copper sulfate"),
    _omit("Fe", "Fe_0x", "iron(III) chloride"),
    ConditionSpec(
        label="Fe_DiP",
        recipe_row="Fe_0x+DiP",
        salt="iron(III) chloride",
        depleted_mg_per_l=0.0,
        depleted_cell="0",
        chelator=True,
    ),
    _reduce("K20", "K_x/20", _KH2PO4, 50.0, "=J3/20", _NAH2PO4, "=D11/100-J11"),
    _reduce("K50", "K_x/50", _KH2PO4, 20.0, "=J3/50", _NAH2PO4, "=D12/100-J12"),
    _reduce("K100", "K_x/100", _KH2PO4, 10.0, "=J3/100", _NAH2PO4, "=D13/100-J13"),
    _reduce("Mg100", "Mg_x/100", _MGSO4, 5.0, "=K3/100", _NA2SO4, "=D14/100-K14"),
    _reduce("Mg500", "Mg_x/500", _MGSO4, 1.0, "=K3/500", _NA2SO4, "=D15/100-K15"),
    _reduce("Mg1000", "Mg_x/1000", _MGSO4, 0.5, "=K3/1000", _NA2SO4, "=D16/100-K16"),
    _omit("Mn", "Mn_0x", "manganese(II) chloride tetrahydrate"),
    _omit(
        "Mo",
        "Mo_0x",
        "ammonium heptamolybdate tetrahydrate",
        note="the row's 'Depleted Conc (mg/L)' cell is 0 and the paper calls the "
        "medium Mo-depleted, but the row's molybdate stock-volume cell still holds "
        "the full-strength formula '=round(D18/268.83,2)'; the omission is stored "
        "because the label and the depleted-concentration cell both state it",
    ),
    _omit("Na", "Na_0x", "sodium chloride"),
    _reduce("Zn100", "Zn_x/100", _ZNSO4, 0.004, "=O3/100"),
    _reduce("Zn1000", "Zn_x/1000", _ZNSO4, 0.0004, "=O3/1000"),
    _reduce("Zn5000", "Zn_x/5000", _ZNSO4, 0.00008, "=O3/5000"),
    ConditionSpec(label=_CONTROL_CONDITION, recipe_row="SM_AllEle"),
)

SM_ALLELE_AULAKH2025 = Media(
    name="SM agarose, SM_AllEle (Aulakh 2025 Methods Table S9)",
    state="solid",
    is_synthetic=True,
    base_medium="SM_ALLELE_AULAKH2025",
    components=_sm_components(),
    provenance=[
        _recipe_sv(
            "SM_AllEle",
            "SM_AllEle",
            "column 'Media Name'",
            note="the complete synthetic minimal agarose, made from single-reagent "
            "stocks so that one metal salt at a time can be left out; ST_15 calls it "
            "AE",
        ),
        _MEDIA_SET,
    ],
)
"""The control medium ``AE``: every reagent of ST_M9 at its 'Conc. (in mg/L) in SM'."""


def condition_medium(spec: ConditionSpec) -> Media:
    """The medium of one condition: the control recipe with that row's one edit."""
    if spec.salt is None:
        return SM_ALLELE_AULAKH2025
    name = f"SM agarose, {spec.recipe_row} (Aulakh 2025 Methods Table S9)"
    statement = _recipe_sv(
        spec.depleted_mg_per_l,
        str(spec.depleted_cell),
        f"row {spec.recipe_row!r}, column 'Depleted Conc (mg/L)'",
        note=spec.note,
    )
    if spec.depleted_mg_per_l == 0.0:
        return dropout(
            SM_ALLELE_AULAKH2025, spec.salt, name=name, provenance=[statement]
        )
    salt = resolved_compound(spec.salt).name
    full = next(c for c in SM_ALLELE_AULAKH2025.components if c.compound.name == salt)
    assert full.concentration is not None and full.concentration.value is not None
    assert spec.depleted_mg_per_l is not None
    components = [
        (
            c.model_copy(
                update={
                    "concentration": _mg_per_l(spec.depleted_mg_per_l),
                    "provenance": [statement],
                }
            )
            if c.compound.name == salt
            else c
        )
        for c in SM_ALLELE_AULAKH2025.components
    ]
    if spec.substitute is not None:
        added = full.concentration.value - spec.depleted_mg_per_l
        header, cell = (
            ("NaH2PO4", _NAH2PO4_CELL)
            if spec.substitute == _NAH2PO4
            else ("Na2SO4", _NA2SO4_CELL)
        )
        components.append(
            MediaComponent(
                compound=resolved_compound(spec.substitute),
                role=_ROLE.bulk_salt,
                concentration=_mg_per_l(added),
                provenance=[
                    _recipe_sv(
                        added,
                        str(spec.substitute_cell),
                        f"row {spec.recipe_row!r}, column {header!r}",
                        note="DERIVED from the stock-volume formula: the substitute "
                        "stock has the mass concentration of the salt's stock, and "
                        "its volume is the salt's full volume minus the volume "
                        f"used, so it is added at {full.concentration.value:g} - "
                        f"{spec.depleted_mg_per_l:g} = {added:g} mg/L",
                    ),
                    _recipe_sv(
                        spec.substitute,
                        cell,
                        f"column {header!r}, row 'Conc. (in mg/L) in SM'",
                    ),
                ],
            )
        )
    return Media(
        name=name,
        state="solid",
        is_synthetic=True,
        base_medium=SM_ALLELE_AULAKH2025.base_medium,
        components=components,
        provenance=[statement],
    )


def condition_environment(spec: ConditionSpec) -> Environment:
    """30 C, 2 days on the condition's medium; ``Fe_DiP`` adds the chelator."""
    perturbations: list[EnvironmentPerturbationType] = []
    if spec.chelator:
        perturbations.append(
            SmallMoleculePerturbation(
                compound=resolved_compound("2,2'-dipyridyl"),
                concentration=Concentration(
                    value=0.05, unit=ConcentrationUnit.millimolar
                ),
            )
        )
    return Environment(
        media=condition_medium(spec),
        temperature=Temperature(value=_TEMPERATURE.value),
        perturbations=perturbations,
        duration_hours=_DURATION_HOURS.value,
    )


def released_deletion(
    orf: str,
) -> KanMxDeletionPerturbation | ReleasedIdentifierPerturbation:
    """The deletion under the ORF cell as released (#1045).

    An ORF-shaped cell goes on the placed KanMX leaf with both names the cell; any
    other spelling goes on the released-identifier leaf verbatim. The shape of the
    string decides, never an annotation.
    """
    if _SYSTEMATIC_RE.match(orf):
        return KanMxDeletionPerturbation(
            systematic_gene_name=orf, perturbed_gene_name=orf
        )
    return ReleasedIdentifierPerturbation(
        systematic_gene_name=orf,
        gene_namespace="scerevisiae_s288c_sgd_systematic",
        perturbed_gene_name=orf,
        identifier_kind="ORF column entry of Table S15, as released",
        released_kind=ReleasedKind.deletion,
        cassette="KanMX",
    )


class ReleaseAccounting(BaseModel):
    """Released rows against stored records, written beside ``processed/``."""

    dataset: str
    sheet: str
    n_sheet_rows: int = Field(description="rows of the sheet below the header")
    n_blank_rows: int = Field(description="rows with every cell empty; no record")
    n_released_rows: int = Field(description="rows that carry a measurement")
    n_stored_records: int
    n_orfs: int
    n_conditions: int


class GrowthSheetError(ValueError):
    """Sheet ST_15 is not the released table (columns, blanks, repeats or labels)."""


def read_growth_sheet(path: str) -> tuple[pd.DataFrame, int]:
    """Sheet ST_15 as released, plus the number of wholly blank rows it carries.

    A wholly blank row holds no measurement (the released sheet ends in two) and is
    counted, not stored. Anything else that is not one complete measurement per
    (ORF, condition) is refused by name: a missing column, a partly blank row, an
    unknown condition label or a repeated (ORF, condition).
    """
    frame = pd.read_excel(path, sheet_name=_GROWTH_SHEET)
    missing = [c for c in GROWTH_COLUMNS if c not in frame.columns]
    if missing:
        raise GrowthSheetError(f"sheet {_GROWTH_SHEET} lacks column(s) {missing}")
    frame = frame[list(GROWTH_COLUMNS)]
    blank = frame.isna().all(axis=1)
    n_blank = int(blank.sum())
    frame = frame[~blank].reset_index(drop=True)
    partial = frame.index[frame.isna().any(axis=1)].tolist()
    if partial:
        raise GrowthSheetError(
            f"sheet {_GROWTH_SHEET} has {len(partial)} partly blank row(s), first "
            f"at data row {partial[0] + 1}; refusing to guess a missing cell"
        )
    known = {spec.label for spec in _CONDITIONS}
    unknown = sorted(set(frame["condition"]) - known)
    if unknown:
        raise GrowthSheetError(
            f"sheet {_GROWTH_SHEET} has condition label(s) {unknown} with no medium "
            "in _CONDITIONS"
        )
    repeated = frame.duplicated(subset=["ORF", "condition"])
    if repeated.any():
        first = frame[repeated].iloc[0]
        raise GrowthSheetError(
            f"sheet {_GROWTH_SHEET} repeats ({first['ORF']}, {first['condition']}); "
            "one strain on one medium is one row"
        )
    return frame, n_blank


class _Aulakh2025GrowthDataset(ExperimentDataset):
    """Shared build of sheet ST_15: one record per released (ORF, condition) row."""

    def __init__(
        self,
        root: str,
        io_workers: int = 0,
        transform: Callable[..., Any] | None = None,
        pre_transform: Callable[..., Any] | None = None,
        **kwargs: Any,
    ) -> None:
        """Initialize the dataset (no genome: every ORF is stored as released)."""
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
        """The supplementary-tables workbook that holds sheet ST_15."""
        return [_TABLES_FILENAME]

    def download(self) -> None:
        """Link the workbook from the raw mirror into ``raw_dir`` after verifying it."""
        os.makedirs(self.raw_dir, exist_ok=True)
        mirror = osp.join(os.environ["DATA_ROOT"], RAW_MIRROR_REL, _TABLES_RAW_RELPATH)
        if not osp.exists(mirror):
            raise RuntimeError(
                f"raw-mirror file not found: {mirror}. Retrieve {_TABLES_FILENAME} "
                f"from {ZENODO_RECORD_URL} into the raw mirror (sha256 "
                f"{_TABLES_SHA256}), then rebuild."
            )
        link_verified(mirror, osp.join(self.raw_dir, _TABLES_FILENAME), _TABLES_SHA256)

    def _process(self) -> None:
        """Verify the workbook in ``raw/`` before PyG creates ``processed/``."""
        if not osp.isdir(osp.join(self.processed_dir, "lmdb")):
            verify_raw_files(self.raw_dir, {_TABLES_FILENAME: _TABLES_SHA256})
        super()._process()

    def _phenotype(self, row: Any) -> EnvironmentResponsePhenotype:
        """The phenotype one ST_15 row states for this dataset's column."""
        raise NotImplementedError

    def _reference_phenotype(self) -> EnvironmentResponsePhenotype:
        """The reference's phenotype: 0 by construction of this dataset's column."""
        raise NotImplementedError

    def _reference_environment(self, spec: ConditionSpec) -> Environment:
        """The environment this dataset's column is measured against."""
        raise NotImplementedError

    def _reference_dump(self, spec: ConditionSpec) -> dict[str, Any]:
        """The reference of one condition's records."""
        return EnvironmentResponseExperimentReference(
            dataset_name=self.name,
            genome_reference=ReferenceGenome(
                species="Saccharomyces cerevisiae",
                strain="S288C",
                assembly_set=SGD_S288C_R64,
                assembly_accession=SGD_S288C_R64_GENBANK_ACCESSION,
            ),
            environment_reference=self._reference_environment(spec),
            phenotype_reference=self._reference_phenotype(),
        ).model_dump()

    @post_process
    def process(self) -> None:
        """Parse sheet ST_15 into records; write the LMDB and the release accounting."""
        verify_raw_files(self.raw_dir, {_TABLES_FILENAME: _TABLES_SHA256})
        frame, n_blank = read_growth_sheet(osp.join(self.raw_dir, _TABLES_FILENAME))
        pub_dump = Publication(doi=DOI, doi_url=f"https://doi.org/{DOI}").model_dump()
        by_label = {
            spec.label: (condition_environment(spec), self._reference_dump(spec))
            for spec in _CONDITIONS
        }
        genotypes: dict[str, Genotype] = {}

        os.makedirs(self.preprocess_dir, exist_ok=True)
        os.makedirs(self.processed_dir, exist_ok=True)
        env = lmdb.open(osp.join(self.processed_dir, "lmdb"), map_size=int(1e11))
        idx = 0
        with env.begin(write=True) as txn:
            for row in tqdm(
                frame.itertuples(index=False), total=len(frame), desc="Aulakh2025"
            ):
                orf = str(row.ORF)
                if orf not in genotypes:
                    genotypes[orf] = Genotype(perturbations=[released_deletion(orf)])
                environment, reference = by_label[str(row.condition)]
                experiment = EnvironmentResponseExperiment(
                    dataset_name=self.name,
                    genotype=genotypes[orf],
                    environment=environment,
                    phenotype=self._phenotype(row),
                )
                txn.put(
                    f"{idx}".encode(),
                    pickle.dumps(
                        {
                            "experiment": experiment.model_dump(),
                            "reference": reference,
                            "publication": pub_dump,
                        }
                    ),
                )
                idx += 1
        env.close()

        accounting = ReleaseAccounting(
            dataset=self.name,
            sheet=_GROWTH_SHEET,
            n_sheet_rows=len(frame) + n_blank,
            n_blank_rows=n_blank,
            n_released_rows=len(frame),
            n_stored_records=idx,
            n_orfs=len(genotypes),
            n_conditions=int(frame["condition"].nunique()),
        )
        with open(osp.join(self.root, _ACCOUNTING_FILENAME), "w") as handle:
            handle.write(accounting.model_dump_json(indent=2))
        log.info(
            "Wrote %d %s records from %d released rows (%d blank rows carry none)",
            idx,
            self.name,
            len(frame),
            n_blank,
        )

    def preprocess_raw(self, df: Any, preprocess: dict[str, Any] | None = None) -> Any:
        """Preprocessing is handled inside process() for this dataset."""
        return df

    def create_experiment(self) -> None:
        """Experiment construction is handled inline in process() for this dataset."""
        raise NotImplementedError


@register_dataset
class EnvMetalDepletionFitnessAulakh2025Dataset(_Aulakh2025GrowthDataset):
    """Aulakh 2025 Table S15: deletion x metal-depleted medium -> log2 colony fitness."""

    organism = Organism.scerevisiae

    def __init__(
        self,
        root: str = "data/torchcell/env_metal_depletion_fitness_aulakh2025",
        io_workers: int = 0,
        transform: Callable[..., Any] | None = None,
        pre_transform: Callable[..., Any] | None = None,
        **kwargs: Any,
    ) -> None:
        """Initialize the log2 colony-fitness dataset."""
        super().__init__(root, io_workers, transform, pre_transform, **kwargs)

    def _phenotype(self, row: Any) -> EnvironmentResponsePhenotype:
        """``mean_fitness_log2`` over ``observation_count`` colonies."""
        return EnvironmentResponsePhenotype(
            measurement_type=MeasurementType.log2_ratio,
            assay_type=_ASSAY.value,
            environment_response=float(row.mean_fitness_log2),
            n_samples=int(row.observation_count),
            sample_unit=SampleUnit.colony,
            units=FITNESS_UNITS,
        )

    def _reference_phenotype(self) -> EnvironmentResponsePhenotype:
        """The control-strain grid: log2 of a corrected colony size of 1."""
        return EnvironmentResponsePhenotype(
            measurement_type=MeasurementType.log2_ratio,
            assay_type=_ASSAY.value,
            environment_response=0.0,
            sample_unit=SampleUnit.colony,
            units=FITNESS_UNITS,
        )

    def _reference_environment(self, spec: ConditionSpec) -> Environment:
        """The control strain grows on the SAME plate, so on the same medium."""
        return condition_environment(spec)


@register_dataset
class EnvMetalDepletionEffectAulakh2025Dataset(_Aulakh2025GrowthDataset):
    """Aulakh 2025 Table S15: deletion x metal-depleted medium -> effect vs control medium."""

    organism = Organism.scerevisiae

    def __init__(
        self,
        root: str = "data/torchcell/env_metal_depletion_effect_aulakh2025",
        io_workers: int = 0,
        transform: Callable[..., Any] | None = None,
        pre_transform: Callable[..., Any] | None = None,
        **kwargs: Any,
    ) -> None:
        """Initialize the effect-size dataset."""
        super().__init__(root, io_workers, transform, pre_transform, **kwargs)

    def _phenotype(self, row: Any) -> EnvironmentResponsePhenotype:
        """``mean_effect_size_log2`` with its Welch p-value and BH-adjusted p-value."""
        return EnvironmentResponsePhenotype(
            measurement_type=_EFFECT_DEFINITION.value,
            assay_type=_ASSAY.value,
            environment_response=float(row.mean_effect_size_log2),
            n_samples=int(row.observation_count),
            sample_unit=SampleUnit.colony,
            units=EFFECT_UNITS,
            environment_response_p_value=float(row.p_Welch),
            environment_response_p_value_adjusted=float(row.p_Welch_BH),
            p_value_adjustment_method=_TEST.value,
        )

    def _reference_phenotype(self) -> EnvironmentResponsePhenotype:
        """The same strain on the control medium: an effect of 0, with no test."""
        return EnvironmentResponsePhenotype(
            measurement_type=_EFFECT_DEFINITION.value,
            assay_type=_ASSAY.value,
            environment_response=0.0,
            sample_unit=SampleUnit.colony,
            units=EFFECT_UNITS,
        )

    def _reference_environment(self, spec: ConditionSpec) -> Environment:
        """Every effect is taken against the control medium ``AE``."""
        return condition_environment(_CONDITIONS[-1])


def main() -> None:
    """Build/load both datasets for interactive debugging."""
    from dotenv import load_dotenv

    load_dotenv()
    data_root = os.environ["DATA_ROOT"]
    for cls, leaf in (
        (
            EnvMetalDepletionFitnessAulakh2025Dataset,
            "env_metal_depletion_fitness_aulakh2025",
        ),
        (
            EnvMetalDepletionEffectAulakh2025Dataset,
            "env_metal_depletion_effect_aulakh2025",
        ),
    ):
        dataset = cls(root=osp.join(data_root, "data/torchcell", leaf))
        print(f"len = {len(dataset)}")
        print(dataset[0])


if __name__ == "__main__":
    main()
