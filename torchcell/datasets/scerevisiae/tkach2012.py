# torchcell/datasets/scerevisiae/tkach2012
# [[torchcell.datasets.scerevisiae.tkach2012]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/datasets/scerevisiae/tkach2012
# Test file: tests/torchcell/datasets/scerevisiae/test_tkach2012.py
"""Tkach 2012: confocal imaging of the yeast GFP collection under replication stress.

Tkach JM, Yimit A, Lee AY, Riffle M, Costanzo M, Jaschob D, Hendry JA, Ou J, Moffat J,
Boone C, Davis TN, Nislow C, Brown GW. "Dissecting DNA damage response pathways by
analysing protein localization and abundance changes during DNA replication stress."
Nat Cell Biol 14:966-976 (2012). doi:10.1038/ncb2549.

SOURCE. Supplementary Table S1 (``si/si2.xls`` in the raw mirror, PMC object
``NIHMS390373-supplement-5.xls``), sheet ``Abundance Measurements``: 4,148 rows, one
per strain of the GFP collection (4,144 distinct ORFs). Each row prints the median
total cellular GFP fluorescence in medium alone (``Control``), in 0.03% methyl
methanesulfonate (``MMS``) and in 0.2 M hydroxyurea (``HU``), and the two log2 ratios
of drug over control. A cell is a number or the text ``NA`` ("NA = not available").

TWO DATASETS, one record per released number:

* ``ProteinAbundanceTkach2012Dataset`` (``ProteinAbundancePhenotype``): 4,067 Control,
  4,067 MMS and 4,069 HU medians, 12,203 records.
* ``ProteinFoldChangeTkach2012Dataset`` (``ProteinFoldChangePhenotype``, log2): 4,062
  MMS and 4,063 HU ratios, 8,125 records. The ratio columns are stored and not left
  to be recomputed because the release does not make them a function of the printed
  medians: 3,972 MMS and 3,882 HU ratios equal ``log2(drug / control)`` of the same
  row within 1e-6, 90 MMS and 180 HU ratios differ from it (by up to 0.26 and 0.98
  log2 units), and one HU ratio (YIL115C) is printed beside an ``NA`` HU median.
  ``ratio_agreement`` counts the three cases and the build ledger records them. Why
  the 270 differ is not stated by the paper and is not guessed here.

DUPLICATED ROWS. Four ORFs are printed on two adjacent rows each. YGL201C, YMR288W
and YOR117W are ``NA`` in every cell on both rows and give no record. YBR163W carries
the same five numbers on rows 260 and 261; both rows are stored (nothing is
deduplicated) and told apart by ``replicate_id`` (``table_s1_row_260`` and
``table_s1_row_261``, the 1-based sheet rows). Every other record carries
``replicate_id`` None. Whether the two rows are two wells or one row pasted twice is
not stated.

GENOTYPE. One ``MarkedAllelePerturbation`` per record: the row's ORF fused to GFP at
its own locus and selected with ``HIS3MX`` (Table S9: ``MATa xxx-GFP::HIS3MX, ura3∆0,
leu2∆0, his3∆1, met15∆0``). ``terminus`` is None (this paper does not state the end
the tag is on) and ``allele_effect`` is ``not_stated``. Table S1 prints no gene name,
so the ORF is stored as the gene name. No identifier is checked against an annotation.

Not modeled per record, and stated here instead (the Chong 2015 precedent): every
imaged strain is the product of an SGA cross of the GFP collection with JTY7, so it
also carries ``NUP49-mCherry::CaURA3``, the nuclear marker the image analysis segments
on, and the SGA haploid-selection markers of JTY7 (Table S9: ``MATα
NUP49-mCherry::CaURA3, can1∆::STE2pr-LEU2, ura3∆0, lyp1∆, leu2∆0, his3∆1,
met15∆0``). The paper prints the JTY7 genotype and not the genotype of the cross
progeny, and names NUP49 by its standard name only.

ENVIRONMENT. A loader-local low-fluorescence medium: yeast nitrogen base (MP
Biomedicals, amount not printed), 5 g/L ammonium sulfate, 2% (w/v) glucose, and
"standard amounts" of methionine, histidine, leucine and uracil (amounts deferred to
the paper's ref. 58, Sherman 2002, which is not mirrored, so each amount is None).
30 C; 2 h with further medium, 0.2 M hydroxyurea or 0.03% MMS (percent basis not
stated). The 2 h is ``duration_hours``; the roughly 16 h of growth to mid-log before
the transfer is in the sourced growth statement.

REFERENCE. An abundance record's reference is its own measurement in its own
environment: every strain is its own reporter and the release has no untagged-parent
reading. A fold-change record's reference is the neutral log2 ratio 0 in the control
environment, the denominator of the ratio.

REPLICATION. ``n_replicates`` is 1: one well per strain and condition, imaged in
three areas, and the released number is the median over those three images. No
dispersion is released, so the standard error is None beside a typed gap.

RELEASED AND NOT STORED (counted by
``experiments/database/scripts/tkach2012_inventory.py``):

* Table S1 ``NA`` cells: 81 Control, 81 MMS, 79 HU medians and 86 MMS, 85 HU ratios.
  The release states no number, so no record exists; the ledger counts each.
* Table S2 (``si/si3.xls``, 254 ORFs): manually scored localization descriptions, 254
  Control, 189 MMS and 173 HU calls (616), with their refined single-term calls and
  change classes. HELD OUT and flagged for the owner: a categorical localization call
  has no served phenotype class (the score-per-class leaf proposed with Chong 2015 is
  not landed and holds numbers, not text calls). Tables S3 and S4 (comparison with
  Huh 2003 for 323 strains; the rescreen of 252 strains, 171 MMS and 160 HU rescreen
  calls) are of the same kind.
* Table S8 (``si/si9.xls`` in the literature mirror, not in the raw mirror): 70 rows
  of SGA score, standard deviation and P-value, one per CMR1 (YDL156W) negative
  genetic interaction with CMR1 as query or as array. HELD OUT: a genetic-interaction
  measurement, outside these two protein classes, and a list the authors cut at the
  intermediate SGA threshold (Methods: "with the intermediate cutoff (−0.08)").
  Whether these scores are already served through an SGA compendium is not checked.
* Tables S5, S6, S7 and S10 are an SGD sensitivity list, overlap statistics, GO
  enrichments and custom process annotations: analyses, not per-strain measurements.
"""

import json
import logging
import math
import os
import os.path as osp
from collections import Counter
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, Literal, get_args

import pandas as pd
from pydantic import BaseModel, ConfigDict

from torchcell.data import (
    ExperimentDataset,
    Organism,
    link_verified,
    post_process,
    verify_raw_files,
)
from torchcell.datamodels.compound_identity import resolved_compound
from torchcell.datamodels.schema import (
    SGD_S288C_NAMESPACE,
    ComponentDefinition,
    Compound,
    Concentration,
    ConcentrationUnit,
    Environment,
    EnvironmentPerturbationType,
    Experiment,
    ExperimentReference,
    FoldChangeScale,
    Genotype,
    MarkedAllelePerturbation,
    Media,
    MediaComponent,
    MediaComponentRole,
    ProteinAbundanceExperiment,
    ProteinAbundanceExperimentReference,
    ProteinAbundancePhenotype,
    ProteinFoldChangeExperiment,
    ProteinFoldChangeExperimentReference,
    ProteinFoldChangePhenotype,
    Publication,
    ReferenceGenome,
    SmallMoleculePerturbation,
    Temperature,
)
from torchcell.datasets.dataset_registry import register_dataset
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
)

logging.basicConfig(level=logging.INFO)
log = logging.getLogger(__name__)

DOI = "10.1038/ncb2549"
CITATION_KEY = "tkachDissectingDNADamage2012"

# OCR text in the literature mirror ($DATA_ROOT/torchcell-library/<CITATION_KEY>/).
PAPER_MD = "paper.md"
PAPER_MD_SHA256 = "77e48eb0b1fd218df1ccb5a3ed71a69b91bd2b785ba9b90030ee48940e68f187"

# Raw mirror files ($DATA_ROOT/torchcell-raw/<CITATION_KEY>/).
S1_FILENAME = "si2.xls"
S1_RELPATH = f"si/{S1_FILENAME}"
S1_SHA256 = "d2c8e1d54c1758846c7ed864d992f405840ad5f793c06fa879e32ca609d1203a"
S1_SOURCE_URL = (
    "https://pmc-oa-opendata.s3.amazonaws.com/PMC3434236.1/NIHMS390373-supplement-5.xls"
)
S9_RELPATH = "si/si10.xls"
S9_SHA256 = "5fe7c45bb2e8d3e90dea0d728d3225228acdc123616fdb73ac2c6d2262f87a64"

ABUNDANCE_MEASUREMENT_TYPE = (
    "gfp_fusion_confocal_median_total_cellular_fluorescence_over_three_images"
)
FOLD_CHANGE_MEASUREMENT_TYPE = (
    "gfp_fusion_confocal_median_total_cellular_fluorescence_log2_ratio"
)
REFERENCE_BASIS = (
    "the same GFP-fusion strain incubated for 2 h with further medium and no drug "
    "(Table S1 column 'Control')"
)
N_REPLICATES = 1

Condition = Literal["Control", "MMS", "HU"]
Treatment = Literal["MMS", "HU"]
CONDITIONS: tuple[Condition, ...] = get_args(Condition)
TREATMENTS: tuple[Treatment, ...] = get_args(Treatment)

# Table S1 layout, checked cell by cell before any row is read.
SHEET_NAME = "Abundance Measurements"
N_COLUMNS = 11
N_HEADER_ROWS = 4
TITLE = (
    "Supplementary Table S1. Median abundance measurements for GFP-fusion strains "
    "and log2 ratios for drug treated samples relative to control"
)
COLUMN_HEADER: dict[int, str] = {
    0: "Systematic ORF",
    2: "Control",
    4: "MMS",
    5: "MMS ratio log2",
    7: "HU",
    8: "HU ratio log2",
    10: "NA = not available",
}
ABUNDANCE_COLUMN: dict[Condition, int] = {"Control": 2, "MMS": 4, "HU": 7}
RATIO_COLUMN: dict[Treatment, int] = {"MMS": 5, "HU": 8}
NOT_AVAILABLE = "NA"
RATIO_TOLERANCE = 1e-6

# Counted from the pinned file (tests/.../test_tkach2012.py re-counts them).
RELEASED_ABUNDANCE = 12203
RELEASED_FOLD_CHANGE = 8125

RELEASED_NOT_STORED = (
    "Table S2 (si/si3.xls, 254 ORFs) releases manually scored localization "
    "descriptions: 254 Control, 189 MMS and 173 HU calls (616). Held out: a "
    "categorical localization call has no served phenotype class. Table S8 "
    "(si/si9.xls) releases 70 rows of SGA score, standard deviation and P-value "
    "for CMR1 (YDL156W) negative genetic interactions. Held out: a "
    "genetic-interaction measurement, outside these two protein classes."
)
RELEASED_LOCALIZATION_CALLS = 616
RELEASED_CMR1_SGA_ROWS = 70


# --------------------------------------------------------------------------- #
# Sourced values and typed gaps
# --------------------------------------------------------------------------- #
def _sv(value: Any, quote: str, *, note: str | None = None) -> SourcedValue:
    """A ``SourcedValue`` anchored to the mirrored OCR of the article by sha256."""
    return SourcedValue(
        value=value,
        provenance=Provenance(
            source_uri=PAPER_MD,
            citation_key=CITATION_KEY,
            sha256=PAPER_MD_SHA256,
            method="MinerU OCR of the article PDF (mirrored artifact)",
            page="Methods",
        ),
        quote=quote,
        note=note,
    )


_MEDIUM_QUOTE = (
    "For high-throughput screening, lowfluorescence media, yeast nitrogen base (MP "
    "Biomedicals) was supplemented with 5 g l<sup>−1</sup>ammonium sulphate, 2% (w/v) "
    "glucose and standard amounts of methionine, histidine, leucine and "
    "uracil<sup>58</sup>."
)
_TREATMENT_QUOTE = (
    "Cells were transferred to a 384-well slide to a final density of 0.045 OD "
    "ml<sup>−1</sup>(Perkin-Elmer) and incubated at 30 ◦C for 2 h with further medium "
    "(control), 0.2 M hydroxyurea (Sigma) or 0.03% methyl methanesulphonate (MMS, "
    "Sigma)."
)

SOURCED_VALUES: dict[str, SourcedValue] = {
    "background": _sv(
        "BY4741",
        "Yeast strains used in this study (Supplementary Information, Table S9) are "
        "derivatives of BY4741 (ref. 57).",
    ),
    "collection": _sv(
        "yeast GFP collection crossed with JTY7 (NUP49-mCherry::CaURA3) by SGA",
        "JTY7 containing a NUP49–mCherry::CaURA3 marker was crossed with the yeast "
        "GFP collection by SGA (ref. 36).",
    ),
    "selection_marker": SourcedValue(
        value="HIS3MX",
        provenance=Provenance(
            source_uri=S9_RELPATH,
            citation_key=CITATION_KEY,
            sha256=S9_SHA256,
            method="cell text of the released workbook (raw mirror)",
            page="Supplementary Table S9, sheet 'Strain Table', row 'GFP collection'",
        ),
        quote="MATa xxx-GFP::HIS3MX, ura3∆0, leu2∆0, his3∆1, met15∆0",
    ),
    "medium": _sv(
        "low-fluorescence yeast nitrogen base, 5 g/L ammonium sulfate, 2% (w/v) "
        "glucose, methionine, histidine, leucine, uracil",
        _MEDIUM_QUOTE,
        note="the supplement amounts are deferred to ref. 58 (Sherman 2002), which is "
        "not mirrored; the amount of yeast nitrogen base is not printed",
    ),
    "growth": _sv(
        "mid-log phase at 30 C before the transfer",
        "The resulting strains were grown to saturation (∼24 h growth time) in a "
        "96-well format and further subcultured to mid-log phase (∼0.3 OD "
        "ml<sup>−1</sup>) at 30 ◦C in low-fluorescence medium (∼16 h growth time).",
    ),
    "temperature_celsius": _sv(30.0, _TREATMENT_QUOTE),
    "treatment_hours": _sv(2.0, _TREATMENT_QUOTE),
    "hydroxyurea_molar": _sv(0.2, _TREATMENT_QUOTE),
    "mms_percent": _sv(
        0.03,
        _TREATMENT_QUOTE,
        note="the paper prints a percent without stating v/v or w/v",
    ),
    "images_per_well": _sv(
        3,
        "Images from three areas per well in the green (405/488/640 primary "
        "dichroic, 540/75 emission band-pass filter, 800 ms exposure) and red "
        "channels (405/561/640 primary dichroic, 600/40 emission band-pass filter, "
        "2,000 ms exposure) were obtained using the EVOTEC Opera confocal microscope "
        "system (PerkinElmer).",
    ),
    "abundance_definition": _sv(
        ABUNDANCE_MEASUREMENT_TYPE,
        "The sum of the intensities measured for the nucleus and calculated for the "
        "cytoplasm represents the total cellular fluorescence.",
    ),
    "n_replicates": _sv(
        N_REPLICATES,
        "We next compared the median fluorescence intensity of all three control "
        "images with the median intensity of all three drug-treated images to "
        "calculate an abundance change ratio (Supplementary Table S1) for each "
        "strain.",
        note="one well per strain and condition; the three images are areas of that "
        "well, so the released median summarizes one culture",
    ),
}

_LOOKED_IN = Provenance(
    source_uri=PAPER_MD,
    citation_key=CITATION_KEY,
    sha256=PAPER_MD_SHA256,
    page="Methods, Automated analysis to determine abundance changes",
)
ABUNDANCE_SE_GAP = ProvenanceGap(
    field="protein_abundance_se",
    reason=ProvenanceGapReason.not_reported_by_primary,
    looked_in=_LOOKED_IN,
    note="Table S1 prints one median per strain and condition and no dispersion",
)
FOLD_CHANGE_SE_GAP = ProvenanceGap(
    field="protein_fold_change_se",
    reason=ProvenanceGapReason.not_reported_by_primary,
    looked_in=_LOOKED_IN,
    note="Table S1 prints one log2 ratio per strain and drug and no error; the Z "
    "scores the paper computes from the control MAD are not released",
)


# --------------------------------------------------------------------------- #
# Environment
# --------------------------------------------------------------------------- #
def _supplement(name: str, role: MediaComponentRole) -> MediaComponent:
    """One of the four supplements, named by the paper at a "standard" amount."""
    return MediaComponent(
        compound=resolved_compound(name),
        role=role,
        concentration=None,
        provenance=[SOURCED_VALUES["medium"]],
        note="'standard amounts' deferred to the paper's ref. 58, not mirrored",
    )


TKACH_LOW_FLUORESCENCE: Media = Media(
    name="low-fluorescence medium (Tkach 2012 screen)",
    state="liquid",
    is_synthetic=True,
    components=[
        MediaComponent(
            compound=Compound(name="low-fluorescence yeast nitrogen base"),
            role=MediaComponentRole.other,
            concentration=None,
            definition=ComponentDefinition.composition_deferred,
            provenance=[SOURCED_VALUES["medium"]],
            note="MP Biomedicals product; neither its amount nor its composition is "
            "printed",
        ),
        MediaComponent(
            compound=resolved_compound("ammonium sulfate"),
            role=MediaComponentRole.nitrogen_source,
            concentration=Concentration(value=5.0, unit=ConcentrationUnit.g_per_l),
            provenance=[SOURCED_VALUES["medium"]],
        ),
        MediaComponent(
            compound=resolved_compound("glucose"),
            role=MediaComponentRole.carbon_source,
            concentration=Concentration(value=2.0, unit=ConcentrationUnit.percent_w_v),
            provenance=[SOURCED_VALUES["medium"]],
        ),
        _supplement("L-methionine", MediaComponentRole.amino_acid),
        _supplement("L-histidine", MediaComponentRole.amino_acid),
        _supplement("L-leucine", MediaComponentRole.amino_acid),
        _supplement("uracil", MediaComponentRole.nucleobase),
    ],
    provenance=[SOURCED_VALUES["medium"], SOURCED_VALUES["growth"]],
)
"""Loader-local on purpose: ``media.py`` is a value surface of the served graph."""


def environment(condition: Condition) -> Environment:
    """The 2 h incubation at 30 C: further medium, 0.03% MMS or 0.2 M hydroxyurea."""
    perturbations: list[EnvironmentPerturbationType] = []
    if condition == "MMS":
        perturbations.append(
            SmallMoleculePerturbation(
                compound=resolved_compound("methyl methanesulfonate"),
                concentration=Concentration(
                    value=SOURCED_VALUES["mms_percent"].value,
                    unit=ConcentrationUnit.percent,
                ),
            )
        )
    if condition == "HU":
        perturbations.append(
            SmallMoleculePerturbation(
                compound=resolved_compound("hydroxyurea"),
                concentration=Concentration(
                    value=SOURCED_VALUES["hydroxyurea_molar"].value,
                    unit=ConcentrationUnit.molar,
                ),
            )
        )
    return Environment(
        media=TKACH_LOW_FLUORESCENCE,
        temperature=Temperature(value=SOURCED_VALUES["temperature_celsius"].value),
        perturbations=perturbations,
        duration_hours=SOURCED_VALUES["treatment_hours"].value,
    )


def raw_mirror_dir(data_root: str | None = None) -> Path:
    """``$DATA_ROOT/torchcell-raw/<citation_key>/``, the canonical raw copy."""
    root = data_root if data_root is not None else os.environ["DATA_ROOT"]
    return Path(root) / "torchcell-raw" / CITATION_KEY


# --------------------------------------------------------------------------- #
# Typed rows and the build ledger
# --------------------------------------------------------------------------- #
class TableRow(BaseModel):
    """One Table S1 row: an ORF, three medians and two log2 ratios, None where NA."""

    model_config = ConfigDict(frozen=True)

    sheet_row: int
    orf: str
    abundance: dict[Condition, float | None]
    log2_ratio: dict[Treatment, float | None]
    replicate_id: str | None = None


class RatioAgreement(BaseModel):
    """How the printed log2 ratios of one drug relate to the printed medians."""

    model_config = ConfigDict(frozen=True)

    n_equal: int
    n_different: int
    n_without_both_medians: int
    max_abs_difference: float


class BuildLedger(BaseModel):
    """Every Table S1 cell, counted by what it became."""

    model_config = ConfigDict(frozen=True)

    n_source_rows: int
    n_distinct_orfs: int
    duplicated_orfs: dict[str, list[int]]
    n_abundance: dict[Condition, int]
    n_abundance_not_available: dict[Condition, int]
    n_log2_ratio: dict[Treatment, int]
    n_log2_ratio_not_available: dict[Treatment, int]
    ratio_agreement: dict[Treatment, RatioAgreement]
    released_and_not_stored: str = RELEASED_NOT_STORED


class ReleaseFormatError(ValueError):
    """Table S1 is not laid out as the pinned release is."""


def _text(value: Any) -> str:
    """A cell as stripped text; an empty or missing cell is the empty string."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return ""
    return str(value).strip()


def _number(value: Any, sheet_row: int, column: int) -> float | None:
    """A numeric cell as a float, ``NA`` as None; anything else is refused."""
    if isinstance(value, bool) or not isinstance(value, int | float):
        if _text(value) == NOT_AVAILABLE:
            return None
        raise ReleaseFormatError(
            f"Table S1 row {sheet_row} column {column} holds {value!r}, neither a "
            f"number nor {NOT_AVAILABLE!r}"
        )
    number = float(value)
    if not math.isfinite(number):
        raise ReleaseFormatError(
            f"Table S1 row {sheet_row} column {column} is not finite"
        )
    return number


def _check_header(frame: pd.DataFrame) -> None:
    """The title and the column header are exactly the pinned release's."""
    if frame.shape[1] != N_COLUMNS:
        raise ReleaseFormatError(
            f"Table S1 has {frame.shape[1]} columns, expected {N_COLUMNS}"
        )
    if _text(frame.iat[0, 0]) != TITLE:
        raise ReleaseFormatError(f"Table S1 title is {frame.iat[0, 0]!r}")
    for column in range(N_COLUMNS):
        expected = COLUMN_HEADER.get(column, "")
        found = _text(frame.iat[N_HEADER_ROWS - 1, column])
        if found != expected:
            raise ReleaseFormatError(
                f"Table S1 header column {column} is {found!r}, expected {expected!r}"
            )


def parse_table_s1(frame: pd.DataFrame) -> list[TableRow]:
    """Every data row of the headerless Table S1 frame, in release order."""
    _check_header(frame)
    parsed: list[TableRow] = []
    for index in range(N_HEADER_ROWS, frame.shape[0]):
        sheet_row = index + 1
        orf = _text(frame.iat[index, 0])
        if not orf:
            raise ReleaseFormatError(f"Table S1 row {sheet_row} has no ORF")
        parsed.append(
            TableRow(
                sheet_row=sheet_row,
                orf=orf,
                abundance={
                    condition: _number(frame.iat[index, column], sheet_row, column)
                    for condition, column in ABUNDANCE_COLUMN.items()
                },
                log2_ratio={
                    treatment: _number(frame.iat[index, column], sheet_row, column)
                    for treatment, column in RATIO_COLUMN.items()
                },
            )
        )
    times_printed = Counter(row.orf for row in parsed)
    return [
        (
            row.model_copy(update={"replicate_id": f"table_s1_row_{row.sheet_row}"})
            if times_printed[row.orf] > 1
            else row
        )
        for row in parsed
    ]


def read_table_s1(path: str | Path) -> list[TableRow]:
    """Read the pinned workbook's one sheet, every cell as released."""
    frame = pd.read_excel(
        path,
        sheet_name=SHEET_NAME,
        header=None,
        dtype=object,
        na_filter=False,
        engine="xlrd",
    )
    return parse_table_s1(frame)


def ratio_agreement(rows: Sequence[TableRow], treatment: Treatment) -> RatioAgreement:
    """Compare each printed log2 ratio with ``log2(drug / control)`` of its row."""
    n_equal = n_different = n_without = 0
    largest = 0.0
    for row in rows:
        ratio = row.log2_ratio[treatment]
        if ratio is None:
            continue
        drug, control = row.abundance[treatment], row.abundance["Control"]
        if drug is None or control is None:
            n_without += 1
            continue
        difference = abs(math.log2(drug / control) - ratio)
        largest = max(largest, difference)
        if difference <= RATIO_TOLERANCE:
            n_equal += 1
        else:
            n_different += 1
    return RatioAgreement(
        n_equal=n_equal,
        n_different=n_different,
        n_without_both_medians=n_without,
        max_abs_difference=largest,
    )


def build_ledger(rows: Sequence[TableRow]) -> BuildLedger:
    """Count every Table S1 cell: stored numbers, ``NA`` cells and repeated ORFs."""
    sheet_rows: dict[str, list[int]] = {}
    for row in rows:
        sheet_rows.setdefault(row.orf, []).append(row.sheet_row)
    return BuildLedger(
        n_source_rows=len(rows),
        n_distinct_orfs=len(sheet_rows),
        duplicated_orfs={
            orf: printed for orf, printed in sheet_rows.items() if len(printed) > 1
        },
        n_abundance={
            c: sum(row.abundance[c] is not None for row in rows) for c in CONDITIONS
        },
        n_abundance_not_available={
            c: sum(row.abundance[c] is None for row in rows) for c in CONDITIONS
        },
        n_log2_ratio={
            t: sum(row.log2_ratio[t] is not None for row in rows) for t in TREATMENTS
        },
        n_log2_ratio_not_available={
            t: sum(row.log2_ratio[t] is None for row in rows) for t in TREATMENTS
        },
        ratio_agreement={t: ratio_agreement(rows, t) for t in TREATMENTS},
    )


# --------------------------------------------------------------------------- #
# Records
# --------------------------------------------------------------------------- #
def genotype(row: TableRow) -> Genotype:
    """The row's ORF fused to GFP at its own locus, HIS3MX-selected."""
    return Genotype(
        perturbations=[
            MarkedAllelePerturbation(
                systematic_gene_name=row.orf,
                perturbed_gene_name=row.orf,
                gene_namespace=SGD_S288C_NAMESPACE,
                collection=SOURCED_VALUES["collection"].value,
                cassette=SOURCED_VALUES["selection_marker"].value,
                tag="GFP",
                allele_effect="not_stated",
            )
        ]
    )


def reference_genome() -> ReferenceGenome:
    """BY4741, written against the S288C R64 release."""
    return ReferenceGenome(
        species="Saccharomyces cerevisiae",
        strain=SOURCED_VALUES["background"].value,
        assembly_set=SGD_S288C_R64,
        assembly_accession=SGD_S288C_R64_GENBANK_ACCESSION,
    )


def publication() -> Publication:
    """The Nature Cell Biology article."""
    return Publication(doi=DOI, doi_url=f"https://doi.org/{DOI}")


def abundance_record(
    row: TableRow, condition: Condition, dataset_name: str
) -> tuple[ProteinAbundanceExperiment, ProteinAbundanceExperimentReference]:
    """The abundance experiment and reference of one (row, condition) median."""
    value = row.abundance[condition]
    if value is None:
        raise ValueError(
            f"Table S1 row {row.sheet_row} ({row.orf}) has no {condition} median"
        )
    env = environment(condition)
    phenotype = ProteinAbundancePhenotype(
        protein_abundance={row.orf: value},
        protein_abundance_se=None,
        n_replicates={row.orf: N_REPLICATES},
        measurement_type=ABUNDANCE_MEASUREMENT_TYPE,
        replicate_id=row.replicate_id,
        provenance_gaps=[ABUNDANCE_SE_GAP],
    )
    experiment = ProteinAbundanceExperiment(
        dataset_name=dataset_name,
        genotype=genotype(row),
        environment=env,
        phenotype=phenotype,
    )
    reference = ProteinAbundanceExperimentReference(
        dataset_name=dataset_name,
        genome_reference=reference_genome(),
        environment_reference=env.model_copy(),
        phenotype_reference=phenotype.model_copy(),
    )
    return experiment, reference


def _fold_change_phenotype(
    orf: str, log2_ratio: float, replicate_id: str | None
) -> ProteinFoldChangePhenotype:
    """One log2 ratio of drug over control; no error is released."""
    return ProteinFoldChangePhenotype(
        protein_fold_change={orf: log2_ratio},
        fold_change_scale=FoldChangeScale.log2,
        reference_basis=REFERENCE_BASIS,
        protein_fold_change_se=None,
        n_replicates={orf: N_REPLICATES},
        measurement_type=FOLD_CHANGE_MEASUREMENT_TYPE,
        replicate_id=replicate_id,
        provenance_gaps=[FOLD_CHANGE_SE_GAP],
    )


def fold_change_record(
    row: TableRow, treatment: Treatment, dataset_name: str
) -> tuple[ProteinFoldChangeExperiment, ProteinFoldChangeExperimentReference]:
    """The fold-change experiment and reference of one (row, drug) log2 ratio."""
    value = row.log2_ratio[treatment]
    if value is None:
        raise ValueError(
            f"Table S1 row {row.sheet_row} ({row.orf}) has no {treatment} log2 ratio"
        )
    experiment = ProteinFoldChangeExperiment(
        dataset_name=dataset_name,
        genotype=genotype(row),
        environment=environment(treatment),
        phenotype=_fold_change_phenotype(row.orf, value, row.replicate_id),
    )
    reference = ProteinFoldChangeExperimentReference(
        dataset_name=dataset_name,
        genome_reference=reference_genome(),
        environment_reference=environment("Control"),
        phenotype_reference=_fold_change_phenotype(
            row.orf, FoldChangeScale.log2.neutral_value, None
        ),
    )
    return experiment, reference


# --------------------------------------------------------------------------- #
# Datasets
# --------------------------------------------------------------------------- #
class _Tkach2012Base(ExperimentDataset):
    """Shared retrieval and build of the two Table S1 datasets."""

    organism = Organism.scerevisiae
    #: Released numbers this class stores, counted from the pinned file.
    expected_records: int = 0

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
    def raw_file_names(self) -> list[str]:
        """Supplementary Table S1, required before processing."""
        return [S1_FILENAME]

    def download(self) -> None:
        """Link Table S1 from the sha256-verified raw mirror."""
        os.makedirs(self.raw_dir, exist_ok=True)
        dest = osp.join(self.raw_dir, S1_FILENAME)
        if osp.exists(dest):
            return
        source = raw_mirror_dir() / S1_RELPATH
        if not source.exists():
            raise FileNotFoundError(
                f"raw mirror file {source} is absent; retrieve it with the command "
                f"recorded in the mirror manifest (source: {S1_SOURCE_URL})"
            )
        link_verified(source, dest, S1_SHA256)
        log.info("Linked %s from the raw mirror (sha256 verified)", S1_FILENAME)

    def records_of(self, row: TableRow) -> list[tuple[Experiment, ExperimentReference]]:
        """The records one Table S1 row gives this dataset, in column order."""
        raise NotImplementedError

    def create_experiment(  # type: ignore[override]
        self, row: TableRow
    ) -> list[tuple[Experiment, ExperimentReference, Publication]]:
        """Build every record of one Table S1 row."""
        pub = publication()
        return [(exp, ref, pub) for exp, ref in self.records_of(row)]

    def _build_store(self) -> None:
        """Verify the pin, parse Table S1, write the LMDB and the side files."""
        verify_raw_files(self.raw_dir, {S1_FILENAME: S1_SHA256})
        rows = read_table_s1(osp.join(self.raw_dir, S1_FILENAME))
        ledger = build_ledger(rows)
        os.makedirs(self.preprocess_dir, exist_ok=True)
        os.makedirs(self.processed_dir, exist_ok=True)

        env, interned_env = self._open_write_lmdb(osp.join(self.processed_dir, "lmdb"))
        index = 0
        # LIFO exit: the interned txn commits before the records txn (crash safety).
        with env.begin(write=True) as txn, interned_env.begin(write=True) as itxn:
            for row in rows:
                for experiment, reference, pub in self.create_experiment(row):
                    txn.put(
                        f"{index}".encode(),
                        self._intern_record(experiment, reference, pub, itxn),
                    )
                    index += 1
        env.close()
        interned_env.close()
        log.info(
            "%s: %d Table S1 rows -> %d records", self.name, ledger.n_source_rows, index
        )

        with open(osp.join(self.preprocess_dir, "build_ledger.json"), "w") as handle:
            handle.write(ledger.model_dump_json(indent=2))
        payload = {
            key: value.model_dump(mode="json")
            for key, value in sorted(SOURCED_VALUES.items())
        }
        with open(osp.join(self.preprocess_dir, "sourced_values.json"), "w") as handle:
            json.dump(payload, handle, indent=2, ensure_ascii=False)

    def preprocess_raw(self, df: Any, preprocess: dict[str, Any] | None = None) -> Any:
        """Preprocessing is handled inside process() for this dataset."""
        return df


@register_dataset
class ProteinAbundanceTkach2012Dataset(_Tkach2012Base):
    """Tkach 2012 median GFP fluorescence of the GFP collection: control, MMS, HU."""

    organism = Organism.scerevisiae
    expected_records = RELEASED_ABUNDANCE

    def __init__(
        self,
        root: str = "data/torchcell/protein_abundance_tkach2012",
        io_workers: int = 0,
        transform: Callable[..., Any] | None = None,
        pre_transform: Callable[..., Any] | None = None,
        genome: Any | None = None,
        **kwargs: Any,
    ) -> None:
        """Initialize the abundance dataset at its default root."""
        super().__init__(root, io_workers, transform, pre_transform, genome, **kwargs)

    @property
    def experiment_class(self) -> type[Experiment]:
        """Experiment schema class produced by this dataset."""
        return ProteinAbundanceExperiment

    @property
    def reference_class(self) -> type[ExperimentReference]:
        """Experiment-reference schema class produced by this dataset."""
        return ProteinAbundanceExperimentReference

    def records_of(self, row: TableRow) -> list[tuple[Experiment, ExperimentReference]]:
        """One record per condition whose median the row prints."""
        return [
            abundance_record(row, condition, self.name)
            for condition in CONDITIONS
            if row.abundance[condition] is not None
        ]

    @post_process
    def process(self) -> None:
        """Build the store; Table S1 is verified against its pin before it is read."""
        self._build_store()


@register_dataset
class ProteinFoldChangeTkach2012Dataset(_Tkach2012Base):
    """Tkach 2012 log2 ratio of GFP fluorescence, MMS or HU over control."""

    organism = Organism.scerevisiae
    expected_records = RELEASED_FOLD_CHANGE

    def __init__(
        self,
        root: str = "data/torchcell/protein_fold_change_tkach2012",
        io_workers: int = 0,
        transform: Callable[..., Any] | None = None,
        pre_transform: Callable[..., Any] | None = None,
        genome: Any | None = None,
        **kwargs: Any,
    ) -> None:
        """Initialize the fold-change dataset at its default root."""
        super().__init__(root, io_workers, transform, pre_transform, genome, **kwargs)

    @property
    def experiment_class(self) -> type[Experiment]:
        """Experiment schema class produced by this dataset."""
        return ProteinFoldChangeExperiment

    @property
    def reference_class(self) -> type[ExperimentReference]:
        """Experiment-reference schema class produced by this dataset."""
        return ProteinFoldChangeExperimentReference

    def records_of(self, row: TableRow) -> list[tuple[Experiment, ExperimentReference]]:
        """One record per drug whose log2 ratio the row prints."""
        return [
            fold_change_record(row, treatment, self.name)
            for treatment in TREATMENTS
            if row.log2_ratio[treatment] is not None
        ]

    @post_process
    def process(self) -> None:
        """Build the store; Table S1 is verified against its pin before it is read."""
        self._build_store()


# --------------------------------------------------------------------------- #
# Verification (what ``run_protein`` and ``build_dataset_lmdb --verify`` call)
# --------------------------------------------------------------------------- #
ABUNDANCE_STORE = "protein_abundance_tkach2012"
FOLD_CHANGE_STORE = "protein_fold_change_tkach2012"


def _drug_name(condition: Condition) -> str:
    """The compound an environment of ``condition`` carries, ``""`` for the control."""
    return "".join(
        str(perturbation.compound.name)
        for perturbation in environment(condition).perturbations
        if isinstance(perturbation, SmallMoleculePerturbation)
    )


def released_cells(
    rows: Sequence[TableRow], store: str
) -> list[tuple[str, str, float, str | None]]:
    """``(compound, ORF, number, replicate_id)`` of every cell ``store`` holds, row by
    row, then column by column.
    """
    cells: list[tuple[str, str, float, str | None]] = []
    for row in rows:
        printed: dict[Any, float | None] = dict(
            row.abundance if store == ABUNDANCE_STORE else row.log2_ratio
        )
        for condition in CONDITIONS:
            value = printed.get(condition)
            if value is not None:
                cells.append((_drug_name(condition), row.orf, value, row.replicate_id))
    return cells


def stored_cells(
    records: Sequence[dict[str, Any]], label_key: str
) -> list[tuple[str, str, float, str | None]]:
    """The same four-tuples read back from a built store, in the order given."""
    cells: list[tuple[str, str, float, str | None]] = []
    for record in records:
        experiment = record["experiment"]
        drug = "".join(
            str(perturbation["compound"]["name"])
            for perturbation in experiment["environment"]["perturbations"]
        )
        phenotype = experiment["phenotype"]
        for orf, value in phenotype[label_key].items():
            cells.append((drug, str(orf), float(value), phenotype.get("replicate_id")))
    return cells


def check_values_match_release(
    records: Sequence[dict[str, Any]], rows: Sequence[TableRow], store: str
) -> LevelResult:
    """L2: the stored numbers are exactly the Table S1 cells, nothing added and nothing
    missing.

    Compared as multisets of ``(compound, ORF, number, replicate_id)``: a store is read
    back in LMDB key order, which is not the build order, and the two YBR163W rows are
    kept apart by their ``replicate_id``.
    """
    label_key = (
        "protein_abundance" if store == ABUNDANCE_STORE else "protein_fold_change"
    )
    released = Counter(released_cells(rows, store))
    stored = Counter(stored_cells(records, label_key))
    n_missing = (released - stored).total()
    n_added = (stored - released).total()
    holds = n_missing == 0 and n_added == 0
    return LevelResult(
        level=Level.L2,
        name="stored_values_are_the_released_table_s1_cells",
        passed=holds,
        message=(
            f"all {stored.total()} stored numbers are the {released.total()} Table S1 "
            "cells"
            if holds
            else f"{n_missing} Table S1 cells are not stored and {n_added} stored "
            "numbers are not Table S1 cells"
        ),
        details={
            "n_released": released.total(),
            "n_stored": stored.total(),
            "n_missing": n_missing,
            "n_added": n_added,
        },
    )


def check_sgd_containment(
    records: Sequence[dict[str, Any]], sgd_genes: set[str]
) -> LevelResult:
    """L4, a finding and never a gate: the released ORFs that are S288C systematic names.

    The ORFs are stored as Table S1 prints them; one the annotation no longer carries
    is listed here and stays in the store.
    """
    orfs = {
        str(perturbation["systematic_gene_name"])
        for record in records
        for perturbation in record["experiment"]["genotype"]["perturbations"]
    }
    outside = sorted(orfs - sgd_genes)
    fraction = (len(orfs) - len(outside)) / len(orfs) if orfs else 0.0
    return LevelResult(
        level=Level.L4,
        name="gene_containment_sgd",
        passed=bool(orfs) and not outside,
        message=(
            f"{fraction:.4f} of {len(orfs)} released ORFs are S288C systematic names; "
            f"outside: {outside[:10]}"
        ),
        details={"n_orfs": len(orfs), "outside": outside},
    )


def verify_build(
    dataset_root: str, *, data_root: str | None = None
) -> VerificationReport:
    """L0-L4 report for whichever Tkach 2012 store ``dataset_root`` is.

    The family gate (``verify_protein_dataset`` for the medians,
    ``verify_protein_fold_change_dataset`` for the ratios), then every stored number
    against the pinned Table S1 bytes, then the S288C containment finding. The
    deletion-collection overlap ``run_protein`` adds to its generic entries is not run:
    these strains carry a GFP fusion, not a deletion.
    """
    from torchcell.verification.protein import verify_protein_dataset
    from torchcell.verification.protein_fold_change import (
        verify_protein_fold_change_dataset,
    )
    from torchcell.verification.runners import _sgd_gene_set, load_records

    store = osp.basename(osp.normpath(dataset_root))
    if store not in (ABUNDANCE_STORE, FOLD_CHANGE_STORE):
        raise ValueError(f"{dataset_root} is not a Tkach 2012 store")
    root = data_root if data_root is not None else os.environ["DATA_ROOT"]
    records = load_records(dataset_root)
    provenance = Provenance(
        source_uri=S1_SOURCE_URL,
        citation_key=CITATION_KEY,
        sha256=S1_SHA256,
        method=(
            ABUNDANCE_MEASUREMENT_TYPE
            if store == ABUNDANCE_STORE
            else FOLD_CHANGE_MEASUREMENT_TYPE
        ),
        page=f"Supplementary Table S1, sheet {SHEET_NAME!r}",
    )
    if store == ABUNDANCE_STORE:
        # One ORF gives up to three records (Control, MMS, HU), so the family's
        # one-record-per-ORF rule is informational here; the count and the cell-by-cell
        # comparison below are what prove completeness.
        report = verify_protein_dataset(
            records,
            dataset_name=store,
            provenance=provenance,
            expected_count=RELEASED_ABUNDANCE,
            allow_duplicate_orfs=True,
        )
    else:
        report = verify_protein_fold_change_dataset(
            records,
            dataset_name=store,
            provenance=provenance,
            expected_count=RELEASED_FOLD_CHANGE,
        )
    raw_dir = osp.join(dataset_root, "raw")
    verify_raw_files(raw_dir, {S1_FILENAME: S1_SHA256})
    rows = read_table_s1(osp.join(raw_dir, S1_FILENAME))
    report.add(check_values_match_release(records, rows, store))
    report.add(check_sgd_containment(records, _sgd_gene_set(root)))
    return report


def main() -> None:
    """Build both datasets under ``$DATA_ROOT`` and print their record counts."""
    from dotenv import load_dotenv

    load_dotenv()
    data_root = os.environ["DATA_ROOT"]
    for cls, name in (
        (ProteinAbundanceTkach2012Dataset, "protein_abundance_tkach2012"),
        (ProteinFoldChangeTkach2012Dataset, "protein_fold_change_tkach2012"),
    ):
        dataset = cls(root=osp.join(data_root, "data/torchcell", name))
        print(f"{name}: {len(dataset)} records")


if __name__ == "__main__":
    main()
