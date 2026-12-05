# torchcell/datasets/scerevisiae/chong2015
# [[torchcell.datasets.scerevisiae.chong2015]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/datasets/scerevisiae/chong2015
# Test file: tests/torchcell/datasets/scerevisiae/test_chong2015.py
"""Chong 2015 CYCLoPs: single-cell abundance and localization of the yeast proteome.

Chong, Koh et al. 2015 (Cell, doi 10.1016/j.cell.2015.04.051) imaged the yeast ORF-GFP
collection by high-throughput confocal microscopy in 18 screens: three wild-type
screens (WT1, WT2, WT3), three hydroxyurea time points (HU80, HU120, HU160), nine
rapamycin time points (RAP60 ... RAP700) and three ``rpd3Δ`` screens. Every strain
carries ONE GFP-tagged protein, so a record is one (ORF-GFP strain, screen) pair and
its phenotype maps that one ORF to the released number.

Four dataset classes, one per released quantity, each in its own root:

- ``ProteinAbundanceChong2015Dataset``: Table S1A mean GFP intensity ``Ig`` with the
  Table S1B standard deviation and the Table S1C cell count. One record per non-blank
  (protein, screen) cell: 70,086 of the 4,144 x 18 = 74,592 cells; the 4,506 blank
  cells are the release's own "NA" (fewer than 15 living cells) and carry no value.
  The released SD over cells is stored as ``SE = SD / sqrt(n_cells)`` beside
  ``n_replicates = n_cells``, so the SD is recoverable as ``SE * sqrt(n)``.
- ``ProteinMoleculesChong2015Dataset``: Table S1D molecules per cell, the authors'
  linear model ``295627 * Ig - 105`` applied where ``Log2(Ig) > -11``: 52,608
  non-blank cells. No dispersion is released for it (typed gap).
- ``ProteinFoldChangeChong2015Dataset``: Table S4 log2 ratios of abundance, treated
  over untreated, for 4,108 proteins in the 15 treated or mutant screens: 56,061
  non-blank cells.
- ``LocalizationChong2015Dataset``: Table S2A-R filtered LOC-scores, one record per
  row of each of the 18 sheets: 50,983 rows. The 15 wild-type and drug sheets score
  16 localization classes; the three ``rpd3Δ`` sheets release 15 (no ``Mitochondria``
  column) and are stored with the 15 they carry. The cell count behind a LOC-score
  is not in Table S2 (typed gap).

Identifiers are stored as released. The ``ORF`` column is the systematic name on a
``MarkedAllelePerturbation`` (tag ``GFP``); the ``Gene name`` cell is the gene name
when it holds text, and the ORF otherwise (469 blank cells, and one cell per sheet
that Excel turned into a date, for YKL134C). No genome or synonym table is consulted.
The ``rpd3Δ`` screens add a NatMX deletion of RPD3 under the ORF the release itself
pairs with that name (the Table S1 row ``YNL330C | RPD3``, checked at build time).

The reference of each abundance, molecule and localization record is the record's own
measurement: every strain is its own reporter, and the release has no untagged or
shared wild-type value to stand beside it. The between-screen contrast the authors
computed is Table S4, whose reference is the neutral log2 ratio 0 in the untreated
medium.

Not modeled per record, and stated here instead: the SGA query background shared by
every strain of a screen (Table S1E: ``CAN1pr::RPL39pr-tdTomato::CaURA3::can1Δ::
STE2pr-LEU2 lyp1Δ ura3Δ0 his3Δ1 leu2Δ0 met15Δ0``, with the NAT marker at ``hoΔ`` for
WT1 and at ``ura3Δ`` for WT2, WT3 and the drug screens). The strain name of each
screen is kept on ``SCREENS``.

Raw files are the publisher's supplementary tables in the raw mirror
(``$DATA_ROOT/torchcell-raw/chongYeastProteomeDynamics2015/si/``), sha256-pinned below.
"""

from __future__ import annotations

import logging
import math
import os
import os.path as osp
import pickle
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any, Literal, cast

import lmdb
import pandas as pd
from pydantic import BaseModel
from tqdm import tqdm

from torchcell.data import (
    ExperimentDataset,
    Organism,
    copy_verified,
    post_process,
    verify_raw_files,
)
from torchcell.datamodels.compound_identity import resolved_compound
from torchcell.datamodels.schema import (
    Concentration,
    ConcentrationUnit,
    CultureGrowthPhase,
    Environment,
    EnvironmentPerturbationType,
    Experiment,
    ExperimentReference,
    FoldChangeScale,
    GenePerturbationType,
    Genotype,
    MarkedAllelePerturbation,
    Media,
    MediaComponent,
    MediaComponentRole,
    NatMxDeletionPerturbation,
    Phenotype,
    ProteinAbundanceExperiment,
    ProteinAbundanceExperimentReference,
    ProteinAbundancePhenotype,
    ProteinFoldChangeExperiment,
    ProteinFoldChangeExperimentReference,
    ProteinFoldChangePhenotype,
    Publication,
    ReferenceGenome,
    SmallMoleculePerturbation,
    SubcellularLocalizationExperiment,
    SubcellularLocalizationExperimentReference,
    SubcellularLocalizationPhenotype,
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

CITATION_KEY = "chongYeastProteomeDynamics2015"
DOI = "10.1016/j.cell.2015.04.051"
TITLE = "Yeast Proteome Dynamics from Single Cell Imaging and Automated Analysis"
RAW_DIR_REL = f"torchcell-raw/{CITATION_KEY}"

# Raw files (publisher supplementary tables, raw mirror ``si/``).
S1_NAME = "si2.xls"  # Table S1A-E (mmc2.xls)
S1_SHA256 = "3547d6ccad23694772f5c0a4b4bc88b952bf8f367d818ea8bf8b200d0bcf820d"
S2_NAME = "si3.xlsx"  # Table S2A-R (mmc3.xlsx)
S2_SHA256 = "14d75350f7faf913607bcb7346909a0aa0bc8aba3d5fc383ea5ac3053c30cf41"
S4_NAME = "si4.xls"  # Table S4 (mmc4.xls)
S4_SHA256 = "cfd3e107c8ec986ce5efe126ab3b48893708910a6090f1345c90974b785debc4"

# OCR text the quotes below are pinned to (library mirror).
PAPER_MD = "paper.md"
PAPER_MD_SHA256 = "f33d1eaa688d873ff645cf48e9a56a6c8126c93f3502298782e748a9224ec4ad"
SI_MD = "si/si1.md"
SI_MD_SHA256 = "c781e1b3e263846ec6b6169a6adaebabf3a2e2fff71126686f752efb6a40d099"

GENE_NAMESPACE: Literal["scerevisiae_s288c_sgd_systematic"] = (
    "scerevisiae_s288c_sgd_systematic"
)
GFP_COLLECTION = "yeast GFP collection (Huh et al., 2003)"
RPD3_ORF = "YNL330C"
RPD3_NAME = "RPD3"

ABUNDANCE_MEASUREMENT_TYPE = "gfp_fusion_mean_integrated_intensity_per_cell_area"
MOLECULES_MEASUREMENT_TYPE = "gfp_fusion_molecules_per_cell_linear_model_of_intensity"
FOLD_CHANGE_MEASUREMENT_TYPE = "gfp_fusion_mean_intensity_log2_ratio"
LOC_SCORE_TYPE = "fraction_of_cells_assigned_to_class"

#: Table S4's own legend line, which names the denominator of the ratio.
S4_LEGEND = (
    "Log 2 ratios of abundance in treated over untreated conditions at each time "
    "point are shown."
)

#: Released counts: non-blank cells of Table S1A-C, S1D and S4, and rows of Table S2.
RELEASED_ABUNDANCE = 70086
RELEASED_MOLECULES = 52608
RELEASED_FOLD_CHANGE = 56061
RELEASED_LOCALIZATION = 50983

#: The 16 localization classes of Table S2, in the release's column order.
LOCALIZATION_CLASSES: tuple[str, ...] = (
    "Bud",
    "Budneck",
    "Budsite",
    "Cell Periphery",
    "Cortical Patches",
    "Cytoplasm",
    "ER",
    "Endosome",
    "Golgi",
    "Mitochondria",
    "Nuclear Periphery",
    "Nucleolus",
    "Nucleus",
    "Peroxisome",
    "Spindle Pole",
    "Vacuole/Vacuolar Membrane",
)


class Screen(BaseModel):
    """One of the 18 screens: its released label and what was done in it."""

    label: str
    strain: str
    treatment: Literal["rapamycin", "hydroxyurea"] | None = None
    minutes: int | None = None
    rpd3_deleted: bool = False


def _screens() -> tuple[Screen, ...]:
    wild_type = [
        Screen(label="WT1", strain="BY4872"),
        Screen(label="WT2", strain="BY4873"),
        Screen(label="WT3", strain="BY4873"),
    ]
    hydroxyurea = [
        Screen(label=f"HU{m}", strain="BY4873", treatment="hydroxyurea", minutes=m)
        for m in (80, 120, 160)
    ]
    rapamycin = [
        Screen(label=f"RAP{m}", strain="BY4873", treatment="rapamycin", minutes=m)
        for m in (60, 140, 220, 300, 380, 460, 540, 620, 700)
    ]
    rpd3 = [
        Screen(label=f"rpd3D_{i}", strain="BY4859", rpd3_deleted=True)
        for i in (1, 2, 3)
    ]
    return tuple(wild_type + hydroxyurea + rapamycin + rpd3)


#: The screens in Table S1's column order. ``strain`` is the Table S1E query strain.
SCREENS: tuple[Screen, ...] = _screens()
SCREEN_BY_LABEL: dict[str, Screen] = {screen.label: screen for screen in SCREENS}
SCREEN_LABELS: tuple[str, ...] = tuple(screen.label for screen in SCREENS)
#: Table S4 carries the 15 treated or mutant screens, in the same order.
S4_LABELS: tuple[str, ...] = SCREEN_LABELS[3:]
#: Table S2's sheet order differs from Table S1's column order.
S2_SHEETS: tuple[str, ...] = (
    *SCREEN_LABELS[:3],
    *SCREEN_LABELS[6:15],
    *SCREEN_LABELS[3:6],
    *SCREEN_LABELS[15:],
)

S1_SHEETS: dict[str, str] = {
    "A": "A. I(g) Intensity",
    "B": "B. Stddev(I(g))",
    "C": "C. Cell count",
    "D": "D. Molecules(I(g))",
}
S4_SHEET = "dPL with cutoffs"


# --------------------------------------------------------------------------- #
# Sourced values and typed gaps
# --------------------------------------------------------------------------- #
def _sourced(
    value: Any, quote: str, *, uri: str, page: str, note: str | None = None
) -> SourcedValue:
    """Bind a value to a verbatim quote in the sha256-pinned library mirror."""
    return SourcedValue(
        value=value,
        quote=quote,
        note=note,
        provenance=Provenance(
            source_uri=uri,
            citation_key=CITATION_KEY,
            sha256=PAPER_MD_SHA256 if uri == PAPER_MD else SI_MD_SHA256,
            method="MinerU OCR of the publisher PDF (torchcell-library mirror)",
            page=page,
        ),
    )


_SI_STRAINS = "Supplemental Experimental Procedures, I. Strain Preparation"

STRAINS = _sourced(
    GFP_COLLECTION,
    "Using a modified SGA protocol (Tong et al., 2001) RPL39pr-tdTomato and marked "
    "alleles were introduced into the arrayed yeast GFP collection (Huh et al., 2003).",
    uri=PAPER_MD,
    page="Experimental Procedures, Generation of Yeast Strains and Growth Conditions",
)
MEDIUM = _sourced(
    "low fluorescence synthetic medium",
    "Haploid MATa strains for imaging were inoculated into low fluorescence synthetic "
    "medium (Sheff and Thorn, 2004) with 1 mM methionine, 100  g/ml NAT and 2% glucose "
    "and grown to saturation in 96-well microplates with glass beads",
    uri=SI_MD,
    page=_SI_STRAINS,
    note="the OCR dropped the unit prefix of the NAT dose ('100  g/ml'), so the NAT "
    "component carries no concentration; methionine is 1 mM and glucose 2%",
)
GROWTH_PHASE = _sourced(
    "exponential",
    "Saturated cultures were diluted into 600 µl of medium in deep well blocks with "
    "glass beads and grown to early log phase.",
    uri=SI_MD,
    page=_SI_STRAINS,
)
DRUG_DOSES = _sourced(
    {"rapamycin": "200 ng/ml", "hydroxyurea": "0.2 M"},
    "Rapamycin (200ng/ml) and hydroxyurea (0.2M) were applied directly to cells prior "
    "to imaging.",
    uri=SI_MD,
    page=_SI_STRAINS,
    note="200 ng/ml is stored as 0.2 ug/mL, the schema's mass-per-volume unit",
)
SCREEN_MINUTES_RAPAMYCIN = _sourced(
    140,
    "after 140 min of rapamycin treatment (RAP140)",
    uri=PAPER_MD,
    page="Results, flux networks",
    note="the number in a screen label is the minutes of treatment; the other "
    "rapamycin and hydroxyurea labels are read the same way",
)
SCREEN_MINUTES_HYDROXYUREA = _sourced(
    120,
    "treated with 0.2 M HU for 120 minutes and imaged",
    uri=SI_MD,
    page="Supplemental Experimental Procedures, VII (Table S6A)",
    note="HU120, the screen the Table S6 comparison uses",
)
RAPAMYCIN_COURSE = _sourced(
    700,
    "the robotic arm alternated between the two plates over the course of 700 minutes",
    uri=SI_MD,
    page="Supplemental Experimental Procedures, II.A Image Acquisition",
)
ABUNDANCE_DEFINITION = _sourced(
    ABUNDANCE_MEASUREMENT_TYPE,
    "the mean GFP intensity $(I_{g})$ was taken as the mean of the ratio of "
    "integrated GFP intensity measured within the cell $M_{c}$ and segmented area of "
    "cell $A_{c}$",
    uri=SI_MD,
    page="Supplemental Experimental Procedures, III.C Defining Changes in Abundance",
)
FOLD_CHANGE_DEFINITION = _sourced(
    FOLD_CHANGE_MEASUREMENT_TYPE,
    "were calculated as the fold-change of $I_{g}$ of the treatment/mutant over "
    "wild-type (wt):",
    uri=SI_MD,
    page="Supplemental Experimental Procedures, III.C Defining Changes in Abundance",
)
MOLECULES_DEFINITION = _sourced(
    MOLECULES_MEASUREMENT_TYPE,
    "For each screen k, the model was applied to each protein i to convert the "
    "abundance measurements into an estimation of the concentration (Table S1D).",
    uri=SI_MD,
    page="Supplemental Experimental Procedures, III.E",
)
LOC_SCORE_DEFINITION = _sourced(
    LOC_SCORE_TYPE,
    "the LOC-score is the proportion of cells which are assigned to localization "
    "class j under condition k",
    uri=SI_MD,
    page="Supplemental Experimental Procedures, IV.D Calculation of LOC-Score",
)

SOURCED_VALUES: tuple[SourcedValue, ...] = (
    STRAINS,
    MEDIUM,
    GROWTH_PHASE,
    DRUG_DOSES,
    SCREEN_MINUTES_RAPAMYCIN,
    SCREEN_MINUTES_HYDROXYUREA,
    RAPAMYCIN_COURSE,
    ABUNDANCE_DEFINITION,
    FOLD_CHANGE_DEFINITION,
    MOLECULES_DEFINITION,
    LOC_SCORE_DEFINITION,
)


def _looked_in(uri: str, page: str) -> Provenance:
    return Provenance(
        source_uri=uri,
        citation_key=CITATION_KEY,
        sha256=PAPER_MD_SHA256 if uri == PAPER_MD else SI_MD_SHA256,
        page=page,
    )


TEMPERATURE_GAP = ProvenanceGap(
    field="temperature",
    reason=ProvenanceGapReason.not_reported_by_primary,
    looked_in=_looked_in(SI_MD, _SI_STRAINS),
    note="neither the Experimental Procedures nor the Supplemental Experimental "
    "Procedures state a growth or imaging temperature",
)
MOLECULES_SE_GAP = ProvenanceGap(
    field="protein_abundance_se",
    reason=ProvenanceGapReason.not_reported_by_primary,
    looked_in=_looked_in(SI_MD, "Supplemental Experimental Procedures, III.E"),
    note="Table S1D is a linear transform of the Table S1A mean and is released "
    "without a dispersion; the Table S1B SD is in intensity units",
)
FOLD_CHANGE_SE_GAP = ProvenanceGap(
    field="protein_fold_change_se",
    reason=ProvenanceGapReason.not_reported_by_primary,
    looked_in=_looked_in(SI_MD, "Supplemental Experimental Procedures, III.C"),
    note="Table S4 releases one log2 ratio per protein and screen, with no error",
)
LOC_N_CELLS_GAP = ProvenanceGap(
    field="n_cells",
    reason=ProvenanceGapReason.not_released_by_primary,
    looked_in=_looked_in(SI_MD, "Supplemental Experimental Procedures, IV.D"),
    note="the LOC-score denominator (cells assigned to a localization class) is not "
    "a column of Table S2; Table S1C counts the cells behind the intensity mean, "
    "which is blank for 200 Table S2 rows, so it is not substituted",
)


# --------------------------------------------------------------------------- #
# Reading the release
# --------------------------------------------------------------------------- #
class ReleaseFormatError(ValueError):
    """A pinned table does not have the layout this loader was written against."""


def _body(
    frame: pd.DataFrame, header_row: int, columns: tuple[str, ...], where: str
) -> pd.DataFrame:
    """The rows under ``header_row``, after checking the header reads ``columns``."""
    header = [str(cell).strip() for cell in frame.iloc[header_row, : len(columns)]]
    if tuple(header) != columns:
        raise ReleaseFormatError(f"{where}: header {header} is not {list(columns)}")
    body = frame.iloc[header_row + 1 :, : len(columns)].reset_index(drop=True)
    body.columns = pd.Index(columns)
    if body["ORF"].isna().any() or body["ORF"].duplicated().any():
        raise ReleaseFormatError(f"{where}: a blank or repeated ORF")
    return body


def read_table_s1(path: str | Path) -> dict[str, pd.DataFrame]:
    """Table S1A-D as four frames (``A`` mean, ``B`` SD, ``C`` cells, ``D`` molecules).

    Each has ``ORF``, ``Gene name`` and the 18 screen columns, in file order; the four
    sheets list the same ORFs in the same order (checked).
    """
    columns = ("ORF", "Gene name", *SCREEN_LABELS)
    tables = {
        key: _body(
            pd.read_excel(path, sheet_name=sheet, header=None, dtype=object),
            4,
            columns,
            f"Table S1{key}",
        )
        for key, sheet in S1_SHEETS.items()
    }
    for key in ("B", "C", "D"):
        if not tables[key]["ORF"].equals(tables["A"]["ORF"]):
            raise ReleaseFormatError(f"Table S1{key} lists other ORFs than Table S1A")
    return tables


def read_table_s2(path: str | Path) -> dict[str, pd.DataFrame]:
    """Table S2A-R: screen label -> LOC-score frame, in the workbook's sheet order."""
    sheets = pd.read_excel(path, sheet_name=None, header=None, dtype=object)
    if tuple(sheets) != S2_SHEETS:
        raise ReleaseFormatError(f"Table S2 sheets {list(sheets)} are not the screens")
    tables: dict[str, pd.DataFrame] = {}
    for label, frame in sheets.items():
        classes = tuple(
            name
            for name in LOCALIZATION_CLASSES
            if not (SCREEN_BY_LABEL[label].rpd3_deleted and name == "Mitochondria")
        )
        tables[label] = _body(
            frame, 3, ("ORF", "Gene name", *classes), f"Table S2 {label}"
        )
    return tables


def read_table_s4(path: str | Path) -> pd.DataFrame:
    """Table S4: ``ORF``, ``Gene name`` and the 15 treated or mutant screens."""
    frame = pd.read_excel(path, sheet_name=S4_SHEET, header=None, dtype=object)
    if str(frame.iloc[2, 0]).strip() != S4_LEGEND:
        raise ReleaseFormatError("Table S4: the legend line moved or changed")
    return _body(frame, 5, ("ORF", "Gene name", *S4_LABELS), "Table S4")


def _float(cell: object) -> float:
    """A numeric cell as a float."""
    return float(cast(float, cell))


def _int(cell: object) -> int:
    """A count cell as an int."""
    return int(cast(int, cell))


def released_gene_name(orf: str, cell: object) -> str:
    """The ``Gene name`` cell when it holds text, the ORF otherwise.

    Blank cells and the one cell per sheet that Excel stored as a date (YKL134C) hold
    no usable name, so the ORF stands in, as the release itself does for unnamed ORFs.
    """
    if isinstance(cell, str) and cell.strip():
        return cell.strip()
    return orf


# --------------------------------------------------------------------------- #
# Record parts
# --------------------------------------------------------------------------- #
def base_media() -> Media:
    """Low fluorescence synthetic medium with methionine, NAT and 2% glucose."""
    return Media(
        name="low fluorescence synthetic medium",
        state="liquid",
        is_synthetic=True,
        components=[
            MediaComponent(
                compound=resolved_compound("glucose"),
                role=MediaComponentRole.carbon_source,
                concentration=Concentration(value=2.0, unit=ConcentrationUnit.percent),
                provenance=[MEDIUM],
            ),
            MediaComponent(
                compound=resolved_compound("methionine"),
                role=MediaComponentRole.amino_acid,
                concentration=Concentration(
                    value=1.0, unit=ConcentrationUnit.millimolar
                ),
                provenance=[MEDIUM],
            ),
            MediaComponent(
                compound=resolved_compound("NAT"),
                role=MediaComponentRole.selection_agent,
                concentration=None,
                provenance=[MEDIUM],
                note="dose printed as '100  g/ml' in the OCR (unit prefix lost)",
            ),
        ],
    )


def environment(screen: Screen) -> Environment:
    """The medium, plus the screen's drug and minutes of treatment when it has one."""
    perturbations: list[EnvironmentPerturbationType] = []
    if screen.treatment == "rapamycin":
        perturbations.append(
            SmallMoleculePerturbation(
                compound=resolved_compound("rapamycin"),
                concentration=Concentration(
                    value=0.2, unit=ConcentrationUnit.ug_per_ml
                ),
            )
        )
    if screen.treatment == "hydroxyurea":
        perturbations.append(
            SmallMoleculePerturbation(
                compound=resolved_compound("hydroxyurea"),
                concentration=Concentration(value=0.2, unit=ConcentrationUnit.molar),
            )
        )
    return Environment(
        media=base_media(),
        temperature=None,
        perturbations=perturbations,
        duration_hours=None if screen.minutes is None else screen.minutes / 60.0,
        growth_phase=CultureGrowthPhase.exponential,
        provenance_gaps=[TEMPERATURE_GAP],
    )


def genotype(orf: str, gene_name: str, screen: Screen) -> Genotype:
    """The GFP-tagged allele of ``orf``, plus the RPD3 deletion in an rpd3 screen."""
    perturbations: list[GenePerturbationType] = [
        MarkedAllelePerturbation(
            systematic_gene_name=orf,
            perturbed_gene_name=gene_name,
            gene_namespace=GENE_NAMESPACE,
            tag="GFP",
            allele_effect="not_stated",
            collection=GFP_COLLECTION,
        )
    ]
    if screen.rpd3_deleted:
        perturbations.append(
            NatMxDeletionPerturbation(
                systematic_gene_name=RPD3_ORF,
                perturbed_gene_name=RPD3_NAME,
                gene_namespace=GENE_NAMESPACE,
            )
        )
    return Genotype(perturbations=perturbations)


def genome_reference() -> ReferenceGenome:
    """S288C, the assembly the collection's ORF names are written against."""
    return ReferenceGenome(
        species="Saccharomyces cerevisiae",
        strain="S288C",
        assembly_set=SGD_S288C_R64,
        assembly_accession=SGD_S288C_R64_GENBANK_ACCESSION,
    )


def publication() -> Publication:
    """The primary paper."""
    return Publication(doi=DOI, doi_url=f"https://doi.org/{DOI}")


def abundance_phenotype(
    orf: str, mean: float, sd: float, n_cells: int, label: str
) -> ProteinAbundancePhenotype:
    """Table S1A mean, Table S1B SD as ``SD / sqrt(n)``, Table S1C cell count."""
    return ProteinAbundancePhenotype(
        protein_abundance={orf: mean},
        protein_abundance_se={orf: sd / math.sqrt(n_cells)},
        n_replicates={orf: n_cells},
        measurement_type=ABUNDANCE_MEASUREMENT_TYPE,
        replicate_id=label,
    )


def molecules_phenotype(
    orf: str, molecules: float, n_cells: int, label: str
) -> ProteinAbundancePhenotype:
    """Table S1D molecules per cell over the Table S1C cell count; no dispersion."""
    return ProteinAbundancePhenotype(
        protein_abundance={orf: molecules},
        protein_abundance_se=None,
        n_replicates={orf: n_cells},
        measurement_type=MOLECULES_MEASUREMENT_TYPE,
        replicate_id=label,
        provenance_gaps=[MOLECULES_SE_GAP],
    )


def fold_change_phenotype(
    orf: str, log2_ratio: float, label: str | None
) -> ProteinFoldChangePhenotype:
    """One Table S4 log2 ratio; ``label`` None builds the untreated reference (0)."""
    return ProteinFoldChangePhenotype(
        protein_fold_change={orf: log2_ratio},
        fold_change_scale=FoldChangeScale.log2,
        reference_basis=S4_LEGEND,
        protein_fold_change_se=None,
        n_replicates={orf: 1},
        measurement_type=FOLD_CHANGE_MEASUREMENT_TYPE,
        replicate_id=label,
        provenance_gaps=[FOLD_CHANGE_SE_GAP],
    )


def localization_phenotype(
    orf: str, scores: dict[str, float], label: str
) -> SubcellularLocalizationPhenotype:
    """One Table S2 row: the LOC-score of every class the sheet carries."""
    return SubcellularLocalizationPhenotype(
        protein=orf,
        localization_score=scores,
        score_type=LOC_SCORE_TYPE,
        n_cells=None,
        replicate_id=label,
        provenance_gaps=[LOC_N_CELLS_GAP],
    )


class ReleasedCell(BaseModel):
    """One released measurement: which strain, which screen, and its phenotype."""

    model_config = {"arbitrary_types_allowed": True}

    orf: str
    gene_name: str
    label: str
    phenotype: Phenotype


def _check_rpd3(table: pd.DataFrame) -> None:
    """The release's own row pairs YNL330C with RPD3 (the rpd3 screens' deletion)."""
    names = table.loc[table["ORF"] == RPD3_ORF, "Gene name"].tolist()
    if names != [RPD3_NAME]:
        raise ReleaseFormatError(f"Table S1A: {RPD3_ORF} is named {names}")


def abundance_cells(tables: dict[str, pd.DataFrame]) -> Iterator[ReleasedCell]:
    """Every non-blank Table S1A cell with its SD and cell count, screen by screen."""
    _check_rpd3(tables["A"])
    mean, sd, count = tables["A"], tables["B"], tables["C"]
    for label in SCREEN_LABELS:
        for i, orf in enumerate(mean["ORF"]):
            cells = (mean.at[i, label], sd.at[i, label], count.at[i, label])
            blank = [pd.isna(cell) for cell in cells]
            if all(blank):
                continue
            if any(blank):
                raise ReleaseFormatError(
                    f"Table S1 {orf} {label}: mean, SD and cell count are not all set"
                )
            yield ReleasedCell(
                orf=str(orf),
                gene_name=released_gene_name(str(orf), mean.at[i, "Gene name"]),
                label=label,
                phenotype=abundance_phenotype(
                    str(orf), _float(cells[0]), _float(cells[1]), _int(cells[2]), label
                ),
            )


def molecules_cells(tables: dict[str, pd.DataFrame]) -> Iterator[ReleasedCell]:
    """Every non-blank Table S1D cell with its Table S1C cell count."""
    _check_rpd3(tables["A"])
    molecules, count = tables["D"], tables["C"]
    for label in SCREEN_LABELS:
        for i, orf in enumerate(molecules["ORF"]):
            value = molecules.at[i, label]
            if pd.isna(value):
                continue
            n_cells = count.at[i, label]
            if pd.isna(n_cells):
                raise ReleaseFormatError(
                    f"Table S1D {orf} {label}: a value with no Table S1C cell count"
                )
            yield ReleasedCell(
                orf=str(orf),
                gene_name=released_gene_name(str(orf), molecules.at[i, "Gene name"]),
                label=label,
                phenotype=molecules_phenotype(
                    str(orf), _float(value), _int(n_cells), label
                ),
            )


def fold_change_cells(table: pd.DataFrame) -> Iterator[ReleasedCell]:
    """Every non-blank Table S4 cell, screen by screen."""
    for label in S4_LABELS:
        for i, orf in enumerate(table["ORF"]):
            value = table.at[i, label]
            if pd.isna(value):
                continue
            yield ReleasedCell(
                orf=str(orf),
                gene_name=released_gene_name(str(orf), table.at[i, "Gene name"]),
                label=label,
                phenotype=fold_change_phenotype(str(orf), _float(value), label),
            )


def localization_cells(tables: dict[str, pd.DataFrame]) -> Iterator[ReleasedCell]:
    """Every Table S2 row, sheet by sheet."""
    for label, table in tables.items():
        classes = [name for name in table.columns if name not in ("ORF", "Gene name")]
        for i, orf in enumerate(table["ORF"]):
            scores = {name: _float(table.at[i, name]) for name in classes}
            yield ReleasedCell(
                orf=str(orf),
                gene_name=released_gene_name(str(orf), table.at[i, "Gene name"]),
                label=label,
                phenotype=localization_phenotype(str(orf), scores, label),
            )


class ReleaseAccounting(BaseModel):
    """The build's count proof: released measurements against stored records."""

    dataset: str
    source_records: int
    kept_records: int
    dropped_records: int
    rule: str


# --------------------------------------------------------------------------- #
# Datasets
# --------------------------------------------------------------------------- #
class _Chong2015Base(ExperimentDataset):
    """Shared build: one record per released (strain, screen) measurement."""

    #: ``{raw file name: sha256}`` this class reads.
    raw_pins: dict[str, str] = {}
    #: Released measurements this class stores, counted from the pinned files.
    expected_records: int = 0

    def __init__(
        self,
        root: str,
        io_workers: int = 0,
        transform: Callable[..., Any] | None = None,
        pre_transform: Callable[..., Any] | None = None,
        **kwargs: Any,
    ) -> None:
        """Initialize the dataset (no genome: every strain is stored as released)."""
        super().__init__(root, io_workers, transform, pre_transform, **kwargs)

    @property
    def raw_file_names(self) -> list[str]:
        """The supplementary tables this class reads."""
        return list(self.raw_pins)

    def download(self) -> None:
        """Copy the pinned tables from the raw mirror into ``raw_dir``."""
        os.makedirs(self.raw_dir, exist_ok=True)
        mirror = Path(os.environ["DATA_ROOT"]) / RAW_DIR_REL / "si"
        for name, sha256 in self.raw_pins.items():
            dest = osp.join(self.raw_dir, name)
            if not osp.exists(dest):
                copy_verified(mirror / name, dest, sha256)
                log.info("copied %s (sha256 %s)", dest, sha256)

    def released_cells(self) -> Iterator[ReleasedCell]:
        """The released measurements of this class, in build order."""
        raise NotImplementedError

    def reference_phenotype(self, cell: ReleasedCell) -> Phenotype:
        """The reference of one record: its own measurement (see module docstring)."""
        return cell.phenotype

    def reference_environment(self, env: Environment) -> Environment:
        """The reference environment: the record's own."""
        return env.model_copy()

    def _records(self) -> Iterator[dict[str, Any]]:
        environments = {screen.label: environment(screen) for screen in SCREENS}
        genome = genome_reference()
        pub_dump = publication().model_dump()
        for cell in self.released_cells():
            screen = SCREEN_BY_LABEL[cell.label]
            env = environments[cell.label]
            experiment = self.experiment_class(
                dataset_name=self.name,
                genotype=genotype(cell.orf, cell.gene_name, screen),
                environment=env,
                phenotype=cell.phenotype,
            )
            reference = self.reference_class(
                dataset_name=self.name,
                genome_reference=genome,
                environment_reference=self.reference_environment(env),
                phenotype_reference=self.reference_phenotype(cell),
            )
            yield {
                "experiment": experiment.model_dump(),
                "reference": reference.model_dump(),
                "publication": pub_dump,
            }

    @post_process
    def process(self) -> None:
        """Write one record per released measurement and prove the count."""
        verify_raw_files(self.raw_dir, self.raw_pins)
        os.makedirs(self.preprocess_dir, exist_ok=True)
        os.makedirs(self.processed_dir, exist_ok=True)
        lmdb_env = lmdb.open(osp.join(self.processed_dir, "lmdb"), map_size=int(1e11))
        n_records = 0
        with lmdb_env.begin(write=True) as txn:
            for record in tqdm(self._records(), desc=self.name):
                txn.put(f"{n_records}".encode(), pickle.dumps(record))
                n_records += 1
        lmdb_env.close()
        accounting = ReleaseAccounting(
            dataset=self.name,
            source_records=self.expected_records,
            kept_records=n_records,
            dropped_records=self.expected_records - n_records,
            rule="every released non-blank measurement is one record; none is dropped",
        )
        with open(osp.join(self.preprocess_dir, "dropped_records.json"), "w") as handle:
            handle.write(accounting.model_dump_json(indent=2))
        if n_records != self.expected_records:
            raise RuntimeError(
                f"{self.name}: wrote {n_records} records, the release carries "
                f"{self.expected_records}"
            )
        log.info("%s: wrote %d records", self.name, n_records)

    def preprocess_raw(self, df: Any, preprocess: dict[str, Any] | None = None) -> Any:
        """Preprocessing is handled inside process()."""
        return df

    def create_experiment(self) -> None:
        """Experiment construction is handled inline in process()."""
        raise NotImplementedError


@register_dataset
class ProteinAbundanceChong2015Dataset(_Chong2015Base):
    """Table S1A-C: mean GFP intensity, its SD and cell count, per protein and screen."""

    organism = Organism.scerevisiae
    raw_pins = {S1_NAME: S1_SHA256}
    expected_records = RELEASED_ABUNDANCE

    def __init__(
        self,
        root: str = "data/torchcell/protein_abundance_chong2015",
        io_workers: int = 0,
        transform: Callable[..., Any] | None = None,
        pre_transform: Callable[..., Any] | None = None,
        **kwargs: Any,
    ) -> None:
        """Initialize the dataset."""
        super().__init__(root, io_workers, transform, pre_transform, **kwargs)

    @property
    def experiment_class(self) -> type[Experiment]:
        """Experiment schema class produced by this dataset."""
        return ProteinAbundanceExperiment

    @property
    def reference_class(self) -> type[ExperimentReference]:
        """Experiment-reference schema class produced by this dataset."""
        return ProteinAbundanceExperimentReference

    def released_cells(self) -> Iterator[ReleasedCell]:
        """Non-blank Table S1A cells."""
        return abundance_cells(read_table_s1(osp.join(self.raw_dir, S1_NAME)))


@register_dataset
class ProteinMoleculesChong2015Dataset(_Chong2015Base):
    """Table S1D: estimated molecules per cell, per protein and screen."""

    organism = Organism.scerevisiae
    raw_pins = {S1_NAME: S1_SHA256}
    expected_records = RELEASED_MOLECULES

    def __init__(
        self,
        root: str = "data/torchcell/protein_molecules_chong2015",
        io_workers: int = 0,
        transform: Callable[..., Any] | None = None,
        pre_transform: Callable[..., Any] | None = None,
        **kwargs: Any,
    ) -> None:
        """Initialize the dataset."""
        super().__init__(root, io_workers, transform, pre_transform, **kwargs)

    @property
    def experiment_class(self) -> type[Experiment]:
        """Experiment schema class produced by this dataset."""
        return ProteinAbundanceExperiment

    @property
    def reference_class(self) -> type[ExperimentReference]:
        """Experiment-reference schema class produced by this dataset."""
        return ProteinAbundanceExperimentReference

    def released_cells(self) -> Iterator[ReleasedCell]:
        """Non-blank Table S1D cells."""
        return molecules_cells(read_table_s1(osp.join(self.raw_dir, S1_NAME)))


@register_dataset
class ProteinFoldChangeChong2015Dataset(_Chong2015Base):
    """Table S4: log2 abundance ratio, treated over untreated, per protein and screen."""

    organism = Organism.scerevisiae
    raw_pins = {S4_NAME: S4_SHA256}
    expected_records = RELEASED_FOLD_CHANGE

    def __init__(
        self,
        root: str = "data/torchcell/protein_fold_change_chong2015",
        io_workers: int = 0,
        transform: Callable[..., Any] | None = None,
        pre_transform: Callable[..., Any] | None = None,
        **kwargs: Any,
    ) -> None:
        """Initialize the dataset."""
        super().__init__(root, io_workers, transform, pre_transform, **kwargs)

    @property
    def experiment_class(self) -> type[Experiment]:
        """Experiment schema class produced by this dataset."""
        return ProteinFoldChangeExperiment

    @property
    def reference_class(self) -> type[ExperimentReference]:
        """Experiment-reference schema class produced by this dataset."""
        return ProteinFoldChangeExperimentReference

    def released_cells(self) -> Iterator[ReleasedCell]:
        """Non-blank Table S4 cells."""
        return fold_change_cells(read_table_s4(osp.join(self.raw_dir, S4_NAME)))

    def reference_phenotype(self, cell: ReleasedCell) -> Phenotype:
        """The untreated side of the ratio: log2 ratio 0."""
        return fold_change_phenotype(cell.orf, 0.0, None)

    def reference_environment(self, env: Environment) -> Environment:
        """The untreated medium: no drug, no treatment time."""
        return environment(SCREEN_BY_LABEL["WT1"])


@register_dataset
class LocalizationChong2015Dataset(_Chong2015Base):
    """Table S2A-R: filtered LOC-scores, one record per protein and screen."""

    organism = Organism.scerevisiae
    raw_pins = {S2_NAME: S2_SHA256}
    expected_records = RELEASED_LOCALIZATION

    def __init__(
        self,
        root: str = "data/torchcell/localization_chong2015",
        io_workers: int = 0,
        transform: Callable[..., Any] | None = None,
        pre_transform: Callable[..., Any] | None = None,
        **kwargs: Any,
    ) -> None:
        """Initialize the dataset."""
        super().__init__(root, io_workers, transform, pre_transform, **kwargs)

    @property
    def experiment_class(self) -> type[Experiment]:
        """Experiment schema class produced by this dataset."""
        return SubcellularLocalizationExperiment

    @property
    def reference_class(self) -> type[ExperimentReference]:
        """Experiment-reference schema class produced by this dataset."""
        return SubcellularLocalizationExperimentReference

    def released_cells(self) -> Iterator[ReleasedCell]:
        """Table S2 rows."""
        return localization_cells(read_table_s2(osp.join(self.raw_dir, S2_NAME)))


# --------------------------------------------------------------------------- #
# Verification (L0-L4) of a built store
# --------------------------------------------------------------------------- #
class Store(BaseModel):
    """One of the four stores: its class, the table it reads and how it is read."""

    model_config = {"arbitrary_types_allowed": True}

    dataset_class: type[_Chong2015Base]
    raw_name: str
    raw_sha256: str
    table: str
    method: str
    value_key: str


STORES: dict[str, Store] = {
    "protein_abundance_chong2015": Store(
        dataset_class=ProteinAbundanceChong2015Dataset,
        raw_name=S1_NAME,
        raw_sha256=S1_SHA256,
        table="Table S1A-C",
        method=(
            "one record per non-blank Table S1A cell: mean GFP intensity of one ORF-GFP "
            "strain in one screen, SE = Table S1B SD / sqrt(Table S1C cell count); the "
            "reference is the record's own measurement"
        ),
        value_key="protein_abundance",
    ),
    "protein_molecules_chong2015": Store(
        dataset_class=ProteinMoleculesChong2015Dataset,
        raw_name=S1_NAME,
        raw_sha256=S1_SHA256,
        table="Table S1D",
        method=(
            "one record per non-blank Table S1D cell: estimated molecules per cell of "
            "one ORF-GFP strain in one screen over the Table S1C cell count; no "
            "dispersion is released (typed gap); the reference is the record's own "
            "measurement"
        ),
        value_key="protein_abundance",
    ),
    "protein_fold_change_chong2015": Store(
        dataset_class=ProteinFoldChangeChong2015Dataset,
        raw_name=S4_NAME,
        raw_sha256=S4_SHA256,
        table="Table S4",
        method=(
            "one record per non-blank Table S4 cell: log2 abundance ratio of one "
            "ORF-GFP strain in one treated or rpd3 screen over the untreated wild "
            "type; the reference is the untreated medium at log2 ratio 0"
        ),
        value_key="protein_fold_change",
    ),
    "localization_chong2015": Store(
        dataset_class=LocalizationChong2015Dataset,
        raw_name=S2_NAME,
        raw_sha256=S2_SHA256,
        table="Table S2A-R",
        method=(
            "one record per Table S2 row: the LOC-score of every localization class "
            "the sheet carries for one ORF-GFP strain in one screen; the cell count is "
            "not released (typed gap); the reference is the record's own measurement"
        ),
        value_key="localization_score",
    ),
}


def read_store(dataset_root: str) -> list[dict[str, Any]]:
    """Every record of a built store in index order (keys ``"0"``..``"n-1"``)."""
    env = lmdb.open(
        osp.join(dataset_root, "processed", "lmdb"), readonly=True, lock=False
    )
    with env.begin() as txn:
        n = txn.stat()["entries"]
        records = []
        for i in range(n):
            stored = txn.get(f"{i}".encode())
            if stored is None:
                raise KeyError(f"record {i} of {n} missing from {dataset_root}")
            records.append(pickle.loads(stored))
    env.close()
    return records


def released_cells_of(name: str, raw_dir: str) -> Iterator[ReleasedCell]:
    """The released measurements of one store, re-read from its pinned raw table."""
    path = osp.join(raw_dir, STORES[name].raw_name)
    if name == "protein_abundance_chong2015":
        return abundance_cells(read_table_s1(path))
    if name == "protein_molecules_chong2015":
        return molecules_cells(read_table_s1(path))
    if name == "protein_fold_change_chong2015":
        return fold_change_cells(read_table_s4(path))
    return localization_cells(read_table_s2(path))


def _result(
    level: Level, name: str, passed: bool, message: str, **details: Any
) -> LevelResult:
    return LevelResult(
        level=level, name=name, passed=passed, message=message, details=details
    )


def _tagged_alleles(record: dict[str, Any]) -> list[dict[str, Any]]:
    """The GFP-tagged alleles of a record's genotype (a well-formed record has one).

    Found by its ``tag``, not by position: a genotype sorts its perturbations, so the
    RPD3 deletion precedes the tagged allele of any ORF that sorts after ``YNL330C``.
    """
    return [
        perturbation
        for perturbation in record["experiment"]["genotype"]["perturbations"]
        if perturbation.get("tag") == "GFP"
    ]


def _tagged_orf(record: dict[str, Any]) -> str:
    """The imaged ORF: the systematic name on the genotype's GFP-tagged allele."""
    (allele,) = _tagged_alleles(record)
    return str(allele["systematic_gene_name"])


def check_released_values(
    records: list[dict[str, Any]], cells: Iterator[ReleasedCell]
) -> LevelResult:
    """L2: record ``i`` is released measurement ``i``, phenotype and strain alike.

    The table is re-read from the pinned raw file, so this compares the store with
    the release, in the release's own order, and a dropped, added, reordered or altered
    measurement all fail it.
    """
    n_released = 0
    mismatched: list[int] = []
    for i, cell in enumerate(cells):
        n_released += 1
        if i >= len(records):
            continue
        record = records[i]
        if (
            record["experiment"]["phenotype"] != cell.phenotype.model_dump()
            or _tagged_orf(record) != cell.orf
        ):
            mismatched.append(i)
    holds = not mismatched and n_released == len(records)
    return _result(
        Level.L2,
        "stored_values_are_the_released_cells",
        holds,
        f"{len(records)} stored records vs {n_released} released measurements, "
        f"{len(mismatched)} differ",
        n_stored=len(records),
        n_released=n_released,
        mismatched=mismatched[:20],
    )


def check_screen_design(records: list[dict[str, Any]]) -> LevelResult:
    """L3: each record's genotype and environment are its screen's.

    The screen is the record's ``replicate_id``: an rpd3 screen carries the RPD3
    deletion beside the tagged allele and no other screen does; a drug screen carries
    exactly its drug and its minutes of treatment and an untreated screen carries none.
    """
    bad: list[int] = []
    for i, record in enumerate(records):
        experiment = record["experiment"]
        screen = SCREEN_BY_LABEL[experiment["phenotype"]["replicate_id"]]
        perturbations = experiment["genotype"]["perturbations"]
        deleted = [
            p["systematic_gene_name"] for p in perturbations if p.get("tag") != "GFP"
        ]
        env = experiment["environment"]
        drugs = [p["compound"]["name"] for p in env["perturbations"]]
        expected_drugs = [] if screen.treatment is None else [screen.treatment]
        hours = None if screen.minutes is None else screen.minutes / 60.0
        if (
            len(_tagged_alleles(record)) != 1
            or deleted != ([RPD3_ORF] if screen.rpd3_deleted else [])
            or drugs != expected_drugs
            or env["duration_hours"] != hours
        ):
            bad.append(i)
    return _result(
        Level.L3,
        "genotype_and_environment_are_the_screens",
        not bad,
        f"{len(records) - len(bad)}/{len(records)} records carry their screen's "
        "tagged allele, RPD3 state, drug and treatment time",
        n_bad=len(bad),
        bad=bad[:20],
    )


def check_reference(name: str, records: list[dict[str, Any]]) -> LevelResult:
    """L3: the reference is what the store's convention says it is.

    Fold change: the untreated medium at log2 ratio 0 for the same protein. The other
    three stores: the record's own phenotype and environment (an absolute measurement
    has no comparison arm in the release).
    """
    untreated = environment(SCREEN_BY_LABEL["WT1"]).model_dump()
    bad: list[int] = []
    for i, record in enumerate(records):
        experiment, reference = record["experiment"], record["reference"]
        if name == "protein_fold_change_chong2015":
            expected_phenotype = fold_change_phenotype(
                _tagged_orf(record), 0.0, None
            ).model_dump()
            expected_environment = untreated
        else:
            expected_phenotype = experiment["phenotype"]
            expected_environment = experiment["environment"]
        if (
            reference["phenotype_reference"] != expected_phenotype
            or reference["environment_reference"] != expected_environment
        ):
            bad.append(i)
    return _result(
        Level.L3,
        "reference_follows_the_store_convention",
        not bad,
        f"{len(records) - len(bad)}/{len(records)} references follow the convention",
        n_bad=len(bad),
        bad=bad[:20],
    )


def check_sourced(library_root: str) -> LevelResult:
    """L3: every quote is still a verbatim substring of its sha256-pinned mirror file."""
    from torchcell.verification.sourced import audit_sourced_value

    results = [audit_sourced_value(sv, library_root) for sv in SOURCED_VALUES]
    failed = [r.details for r in results if not r.passed]
    return _result(
        Level.L3,
        "sourced_quotes_verbatim",
        not failed,
        f"{len(results) - len(failed)}/{len(results)} quotes verbatim in the mirror",
        failed=failed,
    )


def check_sgd_containment(
    records: list[dict[str, Any]], sgd_genes: set[str]
) -> LevelResult:
    """L4 (report-class): how many released ORFs the S288C annotation names.

    A released name outside the annotation is stored as released and listed here; the
    genome never gates a record.
    """
    orfs = {_tagged_orf(record) for record in records}
    outside = sorted(orfs - sgd_genes)
    return _result(
        Level.L4,
        "gene_containment_sgd",
        not outside,
        f"{len(orfs) - len(outside)}/{len(orfs)} released ORFs are S288C systematic "
        f"names; outside: {outside[:10]}",
        n_orfs=len(orfs),
        outside=outside,
    )


def verify_build(
    dataset_root: str, *, data_root: str | None = None
) -> VerificationReport:
    """L0-L4 report for one built Chong 2015 store, chosen by the store root's name."""
    from torchcell.verification.levels import (
        l0_structural,
        l1_count,
        l2_value_fidelity,
        validate_by_type_tag,
    )
    from torchcell.verification.runners import _sgd_gene_set
    from torchcell.verification.sourced import l1_provenance_gaps

    name = osp.basename(osp.normpath(dataset_root))
    if name not in STORES:
        raise ValueError(f"{dataset_root} is not a Chong 2015 store: {sorted(STORES)}")
    store = STORES[name]
    root = data_root or os.environ["DATA_ROOT"]
    records = read_store(dataset_root)

    report = VerificationReport(
        dataset_name=name,
        provenance=Provenance(
            source_uri=f"$DATA_ROOT/{RAW_DIR_REL}/si/{store.raw_name}",
            citation_key=CITATION_KEY,
            sha256=store.raw_sha256,
            method=store.method,
            page=f"Cell 161:1413 (doi:{DOI}); {store.table}",
        ),
    )
    # by the record's own experiment_type: the undiscriminated union tries every
    # experiment class per record, minutes for a store of this size
    report.add(l0_structural((r["experiment"] for r in records), validate_by_type_tag))
    report.add(l1_count(len(records), store.dataset_class.expected_records))
    keys = [
        (_tagged_orf(r), r["experiment"]["phenotype"]["replicate_id"]) for r in records
    ]
    n_repeated = len(keys) - len(set(keys))
    report.add(
        _result(
            Level.L1,
            "strain_screen_census",
            True,
            f"{len(set(keys))} distinct (ORF, screen) pairs over {len(keys)} records; "
            f"{n_repeated} records repeat a pair the release itself repeats",
            n_pairs=len(set(keys)),
            n_repeated=n_repeated,
        )
    )
    report.add(l1_provenance_gaps(r["experiment"]["phenotype"] for r in records))
    report.add(
        check_released_values(
            records, released_cells_of(name, osp.join(dataset_root, "raw"))
        )
    )
    report.add(
        l2_value_fidelity(
            float(v)
            for r in records
            for v in r["experiment"]["phenotype"][store.value_key].values()
        )
    )
    if name == "protein_abundance_chong2015":
        se = l2_value_fidelity(
            (
                float(v)
                for r in records
                for v in r["experiment"]["phenotype"]["protein_abundance_se"].values()
            ),
            minimum=0.0,
        )
        report.add(se.model_copy(update={"name": "se_nonnegative"}))
    report.add(check_screen_design(records))
    report.add(check_reference(name, records))
    report.add(check_sourced(osp.join(root, "torchcell-library")))
    report.add(check_sgd_containment(records, _sgd_gene_set(root)))
    return report


def main() -> None:
    """Build or load the four datasets for interactive debugging."""
    from dotenv import load_dotenv

    load_dotenv()
    data_root = os.environ["DATA_ROOT"]
    for cls, slug in (
        (ProteinAbundanceChong2015Dataset, "protein_abundance_chong2015"),
        (ProteinMoleculesChong2015Dataset, "protein_molecules_chong2015"),
        (ProteinFoldChangeChong2015Dataset, "protein_fold_change_chong2015"),
        (LocalizationChong2015Dataset, "localization_chong2015"),
    ):
        dataset = cls(root=osp.join(data_root, "data/torchcell", slug))
        print(f"{slug}: {len(dataset)} records")


if __name__ == "__main__":
    main()
