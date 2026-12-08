# torchcell/datasets/pputida/werner2023.py
# [[torchcell.datasets.pputida.werner2023]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/datasets/pputida/werner2023.py
"""Werner 2023 beta-ketoadipate production titers in engineered *P. putida* KT2440.

Werner et al. (doi 10.1126/sciadv.adj0053) engineer KT2440 to convert the
lignin-related aromatic compounds p-coumarate and ferulate to beta-ketoadipate, and
release the per-sample time courses behind every main-text figure as Data S1
(``adj0053_Data_S1.xlsx``, in ``si/si2.zip`` of the publisher SI, mirrored in the
raw tree). Each released row is one culture sampled at one time, carrying the measured
beta-ketoadipate titer plus, in the bioreactor sheets, the molar yield on substrate and
the volumetric productivity. This loader stores one
:class:`~torchcell.datamodels.schema.ProductTiterExperiment` per released row.

The six time-course worksheets this loader reads (the G3 release inventory,
``experiments/database/scripts/werner2023_release_inventory.py``) are: the CJ263, the
AW299/AW311 p-coumarate, the ferulate, the mixed-feed and the lignin-extractive
bioreactor runs, and the eleven-strain shake-flask panel. Every one of their 549
sampled rows carries a numeric beta-ketoadipate titer and becomes a record. The seventh
data sheet, "Choice Adehyde Analysis", re-presents the same bioreactor samples to show
the aldehyde intermediates stayed near zero; it strips the time axis, so its
beta-ketoadipate numbers cannot be stated as distinct (strain, condition, time) records
and are the same measurements the main sheets already carry. It is held out (counted,
not stored), with its row count and reason in the build accounting.

Genotypes are stored under the released gene symbols, verbatim, with no genome lookup:
the deletions (``pcaIJ``, ``crc``, ``lvaE``, ``pobAR``, ``gacA``, ``gacS``) are
:class:`~torchcell.datamodels.schema.ReleasedIdentifierPerturbation` records
(``released_kind=deletion``), which key the record by the name the paper released and
consult no annotation; the two native-gene overexpression integrations (``vanAB``,
``pcaHG``) and the heterologous ``praI`` overexpression use the gene-addition leaves,
which take the released token verbatim. The genome never gates a record (constitution,
principle 2): a released name with no matching gene node simply has no gene edge
downstream.
"""

from __future__ import annotations

import logging
import os
import os.path as osp
from collections.abc import Callable, Hashable, Sequence
from pathlib import Path
from typing import Any, ClassVar, Literal

import openpyxl
import pandas as pd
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
from torchcell.datamodels.schema import (
    Compound,
    Concentration,
    ConcentrationUnit,
    CultureEnvironment,
    CultureFormat,
    EndpointRule,
    EnvironmentPhysicalPerturbation,
    Experiment,
    ExperimentReference,
    GeneIdNamespace,
    Genotype,
    HeterologousPathwayPerturbation,
    Localization,
    Media,
    MediaComponent,
    MediaComponentRole,
    PhysicalFactor,
    ProductivityUnit,
    ProductTiterExperiment,
    ProductTiterExperimentReference,
    ProductTiterPhenotype,
    ProductYieldUnit,
    PromoterDrivenGeneIntegrationPerturbation,
    Publication,
    ReleasedIdentifierPerturbation,
    ReleasedKind,
    SampleUnit,
    SmallMoleculePerturbation,
    Temperature,
)
from torchcell.datasets.bacteria_common import assembly_reference
from torchcell.datasets.dataset_registry import register_dataset
from torchcell.literature.manifest import Manifest
from torchcell.verification.levels import (
    l0_structural,
    l1_count,
    l2_value_fidelity,
    l3_convention,
    l4_cross_source,
)
from torchcell.verification.report import LevelResult, Provenance, VerificationReport
from torchcell.verification.sourced import (
    ProvenanceGap,
    ProvenanceGapReason,
    SourcedValue,
)

logging.basicConfig(level=logging.INFO)
log = logging.getLogger(__name__)

DOI = "10.1126/sciadv.adj0053"
TITLE = (
    "Lignin conversion to beta-ketoadipic acid by Pseudomonas putida via metabolic "
    "engineering and bioprocess development"
)
CITATION_KEY = "wernerLigninConversionVketoadipic2023"
RAW_DIR_REL = f"torchcell-raw/{CITATION_KEY}"

#: The released workbook, a member of ``si/si2.zip`` deposited into the raw mirror.
DATA_FILENAME = "adj0053_Data_S1.xlsx"
DATA_RELPATH = f"data/{DATA_FILENAME}"
DATA_SHA256 = "9f914a10607a4a6ba3340493c1a6849a445074de46ba97db7c9c4527e7caba92"

#: The OCR texts the sourced values quote, pinned by sha256.
PAPER_MD = "paper.md"
PAPER_MD_SHA256 = "206a08453feb71ecf33af608e950d560daa431547f1f0d5aa8b2ba5add1af5a4"

KT2440_NAMESPACE: GeneIdNamespace = "pputida_kt2440_locus_tag"
REFERENCE_STRAIN: Literal["KT2440"] = "KT2440"


# --------------------------------------------------------------------------- #
# Sourced values (every schema value that is not a released column)
# --------------------------------------------------------------------------- #
_PAPER = Provenance(
    source_uri=PAPER_MD, citation_key=CITATION_KEY, sha256=PAPER_MD_SHA256
)


def _sv(value: Any, quote: str, *, note: str | None = None) -> SourcedValue:
    """One value justified by a verbatim ``paper.md`` quote."""
    return SourcedValue(value=value, provenance=_PAPER, quote=quote, note=note)


Q_HOST = "All strains are derivatives of P. putida KT2440 ATCC 47054"
Q_TEMPERATURE = (
    "maintained at $30^{\\circ}\\mathrm{C}$ and pH 7 with an air flow rate of 0.3 "
    "liter/min"
)
Q_PTAC = (
    "the strong and constitutive tac promoter $(P_{tac})$ from the chromosome at the "
    "fpvA locus"
)
Q_PRAI = (
    "the native p-hydroxybenzoate-3-hydroxylase, pobA, with the heterologous "
    "$praI_{JJ-1b}$ from Paenibacillus sp. JJ-1b"
)
Q_VANAB = "native vanillate monooxygenase, vanAB"
Q_PCAHG = "chromosomally integrating $\\mathrm{P}_{t a c}$ upstream of pcaHG"
Q_SHAKE_M9 = (
    "M9 minimal media [Na<sub>2</sub>HPO<sub>4</sub> (6.78 g/liter), "
    "KH<sub>2</sub>PO<sub>4</sub> (3 g/liter), NaCl (0.5 g/liter), "
    "NH<sub>4</sub>Cl (1 g/liter), 100 mM CaCl<sub>2</sub>, and 18 mM FeSO<sub>4</sub>]"
)
Q_BIO_M9 = (
    "M9 media used consisted of glucose (2.7 or 5.4 g/liter) (15 or 30 mM, "
    "respectively), $\\mathrm{Na_{2}HPO_{4}}$ (13.5 g/liter), $\\mathrm{KH_{2}PO_{4}}$ "
    "(6 g/liter), NaCl (1 g/liter)"
)
Q_SHAKE_20MM = (
    "M9 minimal media supplemented with equimolar p-coumarate, ferulate, and glucose "
    "(20 mM each)"
)
Q_BIO_INDUCTION = (
    "single aromatic feed cultivations were induced with 2 mM corresponding aromatic "
    "compound"
)
Q_AEROBIC = "and pH 7 with an air flow rate of 0.3 liter/min"


# --------------------------------------------------------------------------- #
# Compounds
# --------------------------------------------------------------------------- #
def beta_ketoadipate() -> Compound:
    """The product, through the shared compound-identity layer (InChIKey keyed)."""
    return resolved_compound("beta-ketoadipate")


def _p_coumarate() -> Compound:
    return resolved_compound("p-coumaric acid")


def _ferulate() -> Compound:
    return resolved_compound("ferulic acid")


# --------------------------------------------------------------------------- #
# Media
# --------------------------------------------------------------------------- #
_SALT = MediaComponentRole.bulk_salt
_NSRC = MediaComponentRole.nitrogen_source
_GL = ConcentrationUnit.g_per_l
_MM = ConcentrationUnit.millimolar


def _component(
    name: str,
    role: MediaComponentRole,
    value: float,
    unit: ConcentrationUnit,
    quote: str,
) -> MediaComponent:
    """One medium component with its verbatim recipe quote."""
    return MediaComponent(
        compound=resolved_compound(name),
        role=role,
        concentration=Concentration(value=value, unit=unit),
        provenance=[_sv(f"{value} {unit.value}", quote)],
    )


M9_SHAKE_FLASK = Media(
    name="M9 minimal medium (shake flask), Werner 2023",
    state="liquid",
    is_synthetic=True,
    base_medium="M9",
    components=[
        _component("disodium hydrogen phosphate", _SALT, 6.78, _GL, Q_SHAKE_M9),
        _component("potassium dihydrogen phosphate", _SALT, 3.0, _GL, Q_SHAKE_M9),
        _component("sodium chloride", _SALT, 0.5, _GL, Q_SHAKE_M9),
        _component("ammonium chloride", _NSRC, 1.0, _GL, Q_SHAKE_M9),
    ],
    provenance=[_sv("shake-flask M9 salts", Q_SHAKE_M9)],
)
"""Werner 2023's shake-flask M9 salts (the carbon and aromatic additions are typed as
environment perturbations, since they are supplemented per experiment)."""

M9_BIOREACTOR = Media(
    name="M9 minimal medium (bioreactor), Werner 2023",
    state="liquid",
    is_synthetic=True,
    base_medium="M9",
    components=[
        _component("disodium hydrogen phosphate", _SALT, 13.5, _GL, Q_BIO_M9),
        _component("potassium dihydrogen phosphate", _SALT, 6.0, _GL, Q_BIO_M9),
        _component("sodium chloride", _SALT, 1.0, _GL, Q_BIO_M9),
    ],
    provenance=[_sv("bioreactor batch M9 salts", Q_BIO_M9)],
)
"""Werner 2023's bioreactor batch-phase M9 salts. The ammonium sulfate, magnesium and
trace salts of the full recipe are in the OCR but are not needed to identify the medium;
the carbon (glucose) and the fed aromatic are typed as environment perturbations."""


# --------------------------------------------------------------------------- #
# Genotype: one spec per strain, from Table S1 (verbatim released symbols)
# --------------------------------------------------------------------------- #
#: A promoter-driven overexpression integration the paper states for a strain.
class _OverexpressionSpec(BaseModel):
    """One Ptac-driven overexpression edit: a gene token, its origin, its site."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    token: str
    is_heterologous: bool
    source_organism: str
    integration_locus: str
    organism_quote: str


class _StrainSpec(BaseModel):
    """The deletions and overexpression integrations one strain carries, by symbol."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    deletions: tuple[str, ...]
    overexpressions: tuple[_OverexpressionSpec, ...] = ()


_PRAI = _OverexpressionSpec(
    token="praI",
    is_heterologous=True,
    source_organism="Paenibacillus sp. JJ-1b",
    integration_locus="fpvA",
    organism_quote=Q_PRAI,
)
_VANAB = _OverexpressionSpec(
    token="vanAB",
    is_heterologous=False,
    source_organism="Pseudomonas putida KT2440",
    integration_locus="fpvA",
    organism_quote=Q_VANAB,
)
_PCAHG = _OverexpressionSpec(
    token="pcaHG",
    is_heterologous=False,
    source_organism="Pseudomonas putida KT2440",
    integration_locus="pcaHG (native locus, Ptac integrated upstream)",
    organism_quote=Q_PCAHG,
)

#: The eleven strains the released data name, each from Table S1's genotype column.
STRAIN_SPECS: dict[str, _StrainSpec] = {
    "CJ263": _StrainSpec(deletions=("pcaIJ",)),
    "AW124": _StrainSpec(deletions=("pcaIJ", "crc")),
    "AW156": _StrainSpec(deletions=("pcaIJ", "lvaE")),
    "AW164": _StrainSpec(deletions=("pcaIJ",), overexpressions=(_PRAI, _VANAB)),
    "AW271": _StrainSpec(deletions=("pcaIJ", "pobAR"), overexpressions=(_PRAI, _VANAB)),
    "AW297": _StrainSpec(deletions=("pcaIJ",), overexpressions=(_PCAHG,)),
    "AW289": _StrainSpec(deletions=("pcaIJ", "gacA")),
    "AW287": _StrainSpec(deletions=("pcaIJ", "gacS")),
    "AW293": _StrainSpec(deletions=("pcaIJ", "gacA", "gacS")),
    "AW299": _StrainSpec(
        deletions=("pcaIJ", "pobAR", "lvaE", "crc"), overexpressions=(_PRAI, _VANAB)
    ),
    "AW311": _StrainSpec(
        deletions=("pcaIJ", "pobAR", "lvaE", "crc"),
        overexpressions=(_PRAI, _VANAB, _PCAHG),
    ),
}


def _placement_gap() -> ProvenanceGap:
    """No construct sequence is released: Table S3 names the plasmids, not their maps."""
    return ProvenanceGap(
        field="placement",
        reason=ProvenanceGapReason.not_released_by_primary,
        looked_in=Provenance(
            source_uri=PAPER_MD,
            citation_key=CITATION_KEY,
            sha256=PAPER_MD_SHA256,
            method="MinerU OCR of the published PDF (mirror), Table S1 and Table S3",
        ),
        note=(
            "the strain and plasmid tables (S1, S3) give construction details and part "
            "names, not the integrated cassette sequence; no construct map is released"
        ),
    )


def _deletion(symbol: str) -> ReleasedIdentifierPerturbation:
    """A deletion stored under the released gene symbol, nothing looked up.

    ``pcaIJ`` and ``pobAR`` are multi-gene operon labels the paper deletes as one lesion;
    ``ReleasedKind.deletion`` admits a multi-gene label (each listed gene is deleted), so
    the released token is stored verbatim rather than split by an annotation this loader
    does not consult.
    """
    return ReleasedIdentifierPerturbation(
        systematic_gene_name=symbol,
        perturbed_gene_name=symbol,
        gene_namespace=KT2440_NAMESPACE,
        identifier_kind="gene symbol",
        released_kind=ReleasedKind.deletion,
    )


def _overexpression(spec: _OverexpressionSpec) -> Any:
    """One Ptac-driven overexpression integration, as a gene-addition leaf.

    A heterologous gene (``praI``) is a
    :class:`~torchcell.datamodels.schema.HeterologousPathwayPerturbation`; a native gene
    re-expressed from Ptac (``vanAB`` at ``fpvA``; ``pcaHG`` with Ptac integrated
    upstream of its native locus) is a
    :class:`~torchcell.datamodels.schema.PromoterDrivenGeneIntegrationPerturbation`. Both
    take the released token verbatim and need no genome lookup.
    """
    if spec.is_heterologous:
        return HeterologousPathwayPerturbation(
            systematic_gene_name=spec.token,
            perturbed_gene_name=spec.token,
            gene_namespace=KT2440_NAMESPACE,
            pathway_name="p-coumarate and ferulate to beta-ketoadipate",
            source_organism=spec.source_organism,
            is_heterologous=True,
            localization=Localization.chromosomal_integration,
            integration_locus=spec.integration_locus,
            promoter_name="Ptac",
            copy_number=1.0,
            placement=None,
            provenance_gaps=[_placement_gap()],
        )
    return PromoterDrivenGeneIntegrationPerturbation(
        systematic_gene_name=spec.token,
        perturbed_gene_name=spec.token,
        gene_namespace=KT2440_NAMESPACE,
        source_organism=spec.source_organism,
        is_heterologous=False,
        localization=Localization.chromosomal_integration,
        integration_locus=spec.integration_locus,
        promoter_name="Ptac",
        is_inducible=False,
        placement=None,
        provenance_gaps=[_placement_gap()],
    )


def strain_genotype(strain: str) -> Genotype:
    """The genotype of one strain, as released symbols; no annotation is consulted."""
    spec = STRAIN_SPECS[strain]
    perturbations: list[Any] = [_deletion(symbol) for symbol in spec.deletions]
    perturbations.extend(_overexpression(ox) for ox in spec.overexpressions)
    return Genotype(perturbations=perturbations)


# --------------------------------------------------------------------------- #
# Worksheet reading
# --------------------------------------------------------------------------- #
#: A substrate context: the fed aromatic(s) and the vessel kind.
SUBSTRATE_PCA = "p-coumarate"
SUBSTRATE_FA = "ferulate"
SUBSTRATE_MIXED = "p-coumarate + ferulate (3:1)"
SUBSTRATE_LIGNIN = "APL extractives (lignin-related compounds)"
SUBSTRATE_SHAKE = "p-coumarate + ferulate (20 mM each)"


class TiterRow(BaseModel):
    """One released sample: a strain, a culture, a time, and its measured titer."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    sheet: str
    strain: str
    substrate: str
    vessel: str
    titer: float
    titer_unit: str
    time_h: float
    od600: float | None
    replicate_id: str
    product_yield: float | None
    productivity: float | None
    starting_glucose_mm: float | None


def _num(x: object) -> bool:
    """True for a real number (not a bool, not a string, not None)."""
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def _float_or_none(x: object) -> float | None:
    """A cell as a float, or None when it is blank or non-numeric (e.g. ``#DIV/0!``)."""
    return float(x) if _num(x) else None  # type: ignore[arg-type]


class _SheetConfig(BaseModel):
    """How to read one worksheet into :class:`TiterRow` records."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    sheet: str
    header_row: int
    strain_col: int
    time_col: int
    od_col: int
    titer_col: int
    titer_unit: str
    substrate: str
    vessel: str
    yield_col: int | None = None
    productivity_col: int | None = None
    glucose_col: int | None = None
    #: Columns whose values compose the per-row replicate id, in order, each as
    #: ``(label, column index)``. The time column is deliberately not among them.
    replicate_cols: tuple[tuple[str, int], ...] = ()


_VESSEL_BIOREACTOR = "bioreactor"
_VESSEL_SHAKE_FLASK = "shake flask"

SHEET_CONFIGS: tuple[_SheetConfig, ...] = (
    _SheetConfig(
        sheet="CJ263 p-coumarate",
        header_row=1,
        strain_col=4,
        time_col=7,
        od_col=8,
        titer_col=10,
        titer_unit="g/L",
        substrate=SUBSTRATE_PCA,
        vessel=_VESSEL_BIOREACTOR,
        yield_col=14,
        productivity_col=15,
        glucose_col=2,
        replicate_cols=(
            ("feed", 1),
            ("glc", 2),
            ("rep", 3),
            ("reactor", 5),
            ("sample", 6),
        ),
    ),
    _SheetConfig(
        sheet="AW299 and AW311 p-coumarate",
        header_row=1,
        strain_col=3,
        time_col=5,
        od_col=6,
        titer_col=8,
        titer_unit="g/L",
        substrate=SUBSTRATE_PCA,
        vessel=_VESSEL_BIOREACTOR,
        yield_col=12,
        productivity_col=13,
        glucose_col=2,
        replicate_cols=(("feed", 1), ("glc", 2), ("rep", 4)),
    ),
    _SheetConfig(
        sheet="CJ263, AW299 and AW311 ferulate",
        header_row=1,
        strain_col=0,
        time_col=5,
        od_col=6,
        titer_col=8,
        titer_unit="g/L",
        substrate=SUBSTRATE_FA,
        vessel=_VESSEL_BIOREACTOR,
        yield_col=12,
        productivity_col=13,
        glucose_col=3,
        replicate_cols=(("feed", 2), ("glc", 3), ("rep", 4)),
    ),
    _SheetConfig(
        sheet="AW299 and AW311 mixed feed",
        header_row=3,
        strain_col=0,
        time_col=5,
        od_col=6,
        titer_col=8,
        titer_unit="g/L",
        substrate=SUBSTRATE_MIXED,
        vessel=_VESSEL_BIOREACTOR,
        yield_col=14,
        productivity_col=15,
        glucose_col=3,
        replicate_cols=(("ratio", 1), ("feed", 2), ("glc", 3), ("rep", 4)),
    ),
    _SheetConfig(
        sheet="AW299 lignin",
        header_row=0,
        strain_col=0,
        time_col=1,
        od_col=2,
        titer_col=13,
        titer_unit="g/L",
        substrate=SUBSTRATE_LIGNIN,
        vessel=_VESSEL_BIOREACTOR,
        productivity_col=3,
        replicate_cols=(),
    ),
    _SheetConfig(
        sheet="Shake flasks",
        header_row=1,
        strain_col=0,
        time_col=3,
        od_col=11,
        titer_col=10,
        titer_unit="mM",
        substrate=SUBSTRATE_SHAKE,
        vessel=_VESSEL_SHAKE_FLASK,
        replicate_cols=(("biorep", 2),),
    ),
)

#: The seventh data sheet, re-presenting the same bioreactor samples without a time
#: axis to show the aldehyde intermediates; its beta-ketoadipate values are held out.
#: It has two blocks: a top pair of side-by-side tables (left BKA at col 6, right BKA at
#: col 15) and a bottom table (BKA at col 5), split at the second ``Strain`` header.
ALDEHYDE_SHEET = "Choice Adehyde Analysis"
ALDEHYDE_TOP_BKA_COLS: tuple[int, int] = (6, 15)
ALDEHYDE_BOTTOM_BKA_COL = 5


def _rows(sheet: Any) -> list[list[Any]]:
    """Every row of a worksheet as a list of lists (read-only, values only)."""
    return [list(r) for r in sheet.iter_rows(values_only=True)]


def read_titer_rows(path: str | Path) -> list[TiterRow]:
    """Every stored sample across the six time-course worksheets, in released order."""
    book = openpyxl.load_workbook(path, read_only=True, data_only=True)
    out: list[TiterRow] = []
    for cfg in SHEET_CONFIGS:
        rows = _rows(book[cfg.sheet])
        body = rows[cfg.header_row + 1 :]
        for row in body:
            strain = row[cfg.strain_col]
            time = row[cfg.time_col]
            if not (isinstance(strain, str) and strain and _num(time)):
                continue
            titer = row[cfg.titer_col]
            if not _num(titer):
                continue
            rep = ":".join(f"{label}={row[col]}" for label, col in cfg.replicate_cols)
            replicate_id = f"{cfg.sheet}|{rep}" if rep else cfg.sheet
            out.append(
                TiterRow(
                    sheet=cfg.sheet,
                    strain=strain,
                    substrate=cfg.substrate,
                    vessel=cfg.vessel,
                    titer=float(titer),
                    titer_unit=cfg.titer_unit,
                    time_h=float(time),
                    od600=_float_or_none(row[cfg.od_col]),
                    replicate_id=replicate_id,
                    product_yield=(
                        _float_or_none(row[cfg.yield_col])
                        if cfg.yield_col is not None
                        else None
                    ),
                    productivity=(
                        _float_or_none(row[cfg.productivity_col])
                        if cfg.productivity_col is not None
                        else None
                    ),
                    starting_glucose_mm=(
                        _glucose_mm(row[cfg.glucose_col])
                        if cfg.glucose_col is not None
                        else None
                    ),
                )
            )
    book.close()
    return out


def _glucose_mm(value: object) -> float | None:
    """Parse the ``Starting Glucose`` cell (``'15mM'`` / ``'30mM'``) to mM."""
    if value is None:
        return None
    text = str(value).strip().lower().replace("mm", "").strip()
    return float(text) if text else None


def count_held_out_aldehyde(path: str | Path) -> int:
    """Count the numeric beta-ketoadipate cells on the held-out aldehyde sheet.

    The top block's two tables carry BKA at columns 6 and 15; the bottom block (after
    the second ``Strain`` header) carries it at column 5, where columns 6 and 7 are the
    aldehyde readings, not BKA. Counting the blocks separately avoids reading the bottom
    table's 4-hydroxybenzaldehyde column as a titer.
    """
    book = openpyxl.load_workbook(path, read_only=True, data_only=True)
    rows = _rows(book[ALDEHYDE_SHEET])
    bottom_header = next(
        i
        for i, row in enumerate(rows)
        if i > 0
        and len(row) > ALDEHYDE_BOTTOM_BKA_COL
        and row[0] == "Strain"
        and row[ALDEHYDE_BOTTOM_BKA_COL] == "BKA"
    )
    held = 0
    for row in rows[1:bottom_header]:
        for col in ALDEHYDE_TOP_BKA_COLS:
            if col < len(row) and _num(row[col]):
                held += 1
    for row in rows[bottom_header + 1 :]:
        if len(row) > ALDEHYDE_BOTTOM_BKA_COL and _num(row[ALDEHYDE_BOTTOM_BKA_COL]):
            held += 1
    book.close()
    return held


# --------------------------------------------------------------------------- #
# Environment
# --------------------------------------------------------------------------- #
def _glucose_dose(mm: float) -> SmallMoleculePerturbation:
    """The batch glucose as a dosed carbon species at its released starting value."""
    return SmallMoleculePerturbation(
        compound=resolved_compound("D-glucose"),
        concentration=Concentration(value=mm, unit=ConcentrationUnit.millimolar),
    )


def _fed_aromatic(compound: Compound) -> EnvironmentPhysicalPerturbation:
    """A fed aromatic as the carbon source; the time-varying feed rate is not a dose."""
    return EnvironmentPhysicalPerturbation(
        factor=PhysicalFactor.carbon_source, agent=compound, magnitude=None
    )


def _temperature_gap() -> ProvenanceGap:
    """The shake-flask Methods state no temperature; every stated cultivation is 30 C."""
    return ProvenanceGap(
        field="temperature",
        reason=ProvenanceGapReason.not_reported_by_primary,
        looked_in=Provenance(
            source_uri=PAPER_MD, citation_key=CITATION_KEY, sha256=PAPER_MD_SHA256
        ),
        note=(
            "the 'Shake flask cultivations' Methods state no temperature; the seed and "
            "bioreactor cultivations the paper does state are at 30 C, but the shake "
            "flask temperature is not stated and is not guessed"
        ),
    )


def _aerobicity_gap() -> ProvenanceGap:
    """A shaken flask states no oxygen regime, so aerobicity is a typed absence."""
    return ProvenanceGap(
        field="aerobicity",
        reason=ProvenanceGapReason.not_reported_by_primary,
        looked_in=Provenance(
            source_uri=PAPER_MD, citation_key=CITATION_KEY, sha256=PAPER_MD_SHA256
        ),
        note=(
            "the shake-flask Methods state shaking but name no oxygen regime; the "
            "bioreactor runs control dissolved oxygen and are aerobic"
        ),
    )


def bioreactor_environment(row: TiterRow) -> CultureEnvironment:
    """The fed-batch bioreactor culture of one bioreactor row at its sampling time."""
    perturbations: list[Any] = []
    if row.starting_glucose_mm is not None:
        perturbations.append(_glucose_dose(row.starting_glucose_mm))
    if row.substrate in (SUBSTRATE_PCA, SUBSTRATE_MIXED):
        perturbations.append(_fed_aromatic(_p_coumarate()))
    if row.substrate in (SUBSTRATE_FA, SUBSTRATE_MIXED):
        perturbations.append(_fed_aromatic(_ferulate()))
    if row.substrate == SUBSTRATE_LIGNIN:
        perturbations.append(
            EnvironmentPhysicalPerturbation(
                factor=PhysicalFactor.carbon_source, agent=None, magnitude=None
            )
        )
    return CultureEnvironment(
        media=M9_BIOREACTOR,
        temperature=Temperature(value=30.0),
        culture_format=CultureFormat(
            vessel=row.vessel,
            endpoint=EndpointRule.fixed_duration,
            provenance=[_sv(row.vessel, Q_TEMPERATURE)],
        ),
        perturbations=perturbations,
        aerobicity="aerobic",
        duration_hours=row.time_h,
    )


def shake_flask_environment(row: TiterRow) -> CultureEnvironment:
    """The shake-flask culture of one shake-flask row at its sampling time."""
    perturbations: list[Any] = [
        SmallMoleculePerturbation(
            compound=_p_coumarate(),
            concentration=Concentration(value=20.0, unit=ConcentrationUnit.millimolar),
        ),
        SmallMoleculePerturbation(
            compound=_ferulate(),
            concentration=Concentration(value=20.0, unit=ConcentrationUnit.millimolar),
        ),
        SmallMoleculePerturbation(
            compound=resolved_compound("D-glucose"),
            concentration=Concentration(value=20.0, unit=ConcentrationUnit.millimolar),
        ),
    ]
    return CultureEnvironment(
        media=M9_SHAKE_FLASK,
        temperature=None,
        culture_format=CultureFormat(
            vessel=row.vessel,
            endpoint=EndpointRule.fixed_duration,
            provenance=[_sv(row.vessel, Q_SHAKE_20MM)],
        ),
        perturbations=perturbations,
        aerobicity=None,
        duration_hours=row.time_h,
        provenance_gaps=[_temperature_gap(), _aerobicity_gap()],
    )


def build_environment(row: TiterRow) -> CultureEnvironment:
    """The culture environment for one row, by its vessel kind."""
    if row.vessel == _VESSEL_SHAKE_FLASK:
        return shake_flask_environment(row)
    return bioreactor_environment(row)


# --------------------------------------------------------------------------- #
# Phenotype
# --------------------------------------------------------------------------- #
def _unit(name: str) -> ConcentrationUnit:
    """The typed titer unit for a sheet's released unit string."""
    return ConcentrationUnit.g_per_l if name == "g/L" else ConcentrationUnit.millimolar


def _no_uncertainty_gaps() -> list[ProvenanceGap]:
    """A per-culture, per-time record is one measurement: it has no dispersion."""
    note = (
        "this record is ONE culture sampled at ONE time; a single measurement has no "
        "dispersion, and the paper releases no per-sample uncertainty"
    )
    return [
        ProvenanceGap(
            field=field,
            reason=ProvenanceGapReason.not_applicable_single_measurement,
            note=note,
        )
        for field in ("titer_uncertainty", "titer_uncertainty_type")
    ]


def _yield_gaps() -> list[ProvenanceGap]:
    """The shake-flask and lignic rows release no molar yield."""
    return [
        ProvenanceGap(
            field=field,
            reason=ProvenanceGapReason.not_reported_by_primary,
            note="no molar yield on substrate is released for this row",
        )
        for field in ("product_yield", "product_yield_unit")
    ]


def _productivity_gaps() -> list[ProvenanceGap]:
    """The shake-flask rows release no volumetric productivity."""
    return [
        ProvenanceGap(
            field=field,
            reason=ProvenanceGapReason.not_reported_by_primary,
            note="no volumetric productivity is released for this row",
        )
        for field in ("productivity", "productivity_unit")
    ]


def build_phenotype(row: TiterRow) -> ProductTiterPhenotype:
    """One released titer, verbatim in its released unit, with the typed absences."""
    gaps: list[ProvenanceGap] = list(_no_uncertainty_gaps())
    product_yield = row.product_yield
    productivity = row.productivity
    if product_yield is None:
        gaps.extend(_yield_gaps())
    if productivity is None:
        gaps.extend(_productivity_gaps())
    return ProductTiterPhenotype(
        product=beta_ketoadipate(),
        titer=row.titer,
        titer_unit=_unit(row.titer_unit),
        titer_uncertainty=None,
        titer_uncertainty_type=None,
        n_samples=1,
        sample_unit=SampleUnit.biological_replicate,
        replicate_id=row.replicate_id,
        product_yield=product_yield,
        product_yield_unit=(
            ProductYieldUnit.mol_per_mol_substrate
            if product_yield is not None
            else None
        ),
        productivity=productivity,
        productivity_unit=(
            ProductivityUnit.g_per_l_per_h if productivity is not None else None
        ),
        quantification_method=None,
        provenance_gaps=gaps,
    )


def reference_phenotype(row: TiterRow) -> ProductTiterPhenotype:
    """The parent-strain context: no per-record parental titer was released."""
    return ProductTiterPhenotype(
        product=beta_ketoadipate(),
        titer=None,
        titer_unit=_unit(row.titer_unit),
        provenance_gaps=[
            ProvenanceGap(
                field="titer",
                reason=ProvenanceGapReason.not_released_by_primary,
                note=(
                    "the paper releases no parental-strain beta-ketoadipate titer as a "
                    "per-record denominator; wild-type KT2440 catabolizes "
                    "beta-ketoadipate (pcaIJ present), so it accumulates none"
                ),
            )
        ],
    )


# --------------------------------------------------------------------------- #
# The dataset
# --------------------------------------------------------------------------- #
def publication() -> Publication:
    """This paper, by DOI (the mirror records no PubMed id)."""
    return Publication(doi=DOI, doi_url=f"https://doi.org/{DOI}")


def _data_root() -> str:
    """``DATA_ROOT`` from the environment (the mirror and build tree live under it)."""
    return os.environ["DATA_ROOT"]


def raw_mirror_dir(data_root: str | None = None) -> Path:
    """``$DATA_ROOT/torchcell-raw/wernerLigninConversionVketoadipic2023``."""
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


def _link_mirror_files(raw_dir: str) -> None:
    """Link the pinned workbook into ``raw/`` after verifying it against the manifest."""
    data_root = _data_root()
    manifest = load_manifest(data_root)
    os.makedirs(raw_dir, exist_ok=True)
    check_manifest_pin(
        DATA_RELPATH, manifest_sha256(manifest, DATA_RELPATH), DATA_SHA256
    )
    src = raw_mirror_dir(data_root) / DATA_RELPATH
    if not src.exists():
        raise RuntimeError(f"required raw artifact missing from mirror: {src}")
    link_verified(str(src), osp.join(raw_dir, DATA_FILENAME), DATA_SHA256)


class BuildAccounting(BaseModel):
    """Released rows, stored records, and every difference with its count."""

    model_config = ConfigDict(extra="forbid")

    dataset: str
    released_rows: int
    stored_records: int
    held_out_aldehyde_rows: int
    notes: list[str]

    def check(self) -> None:
        """Stored plus held-out equals the counted release; nothing is silently lost."""
        total = self.stored_records + self.held_out_aldehyde_rows
        if self.released_rows != total:
            raise RuntimeError(
                f"accounting mismatch: released {self.released_rows} != stored "
                f"{self.stored_records} + held-out {self.held_out_aldehyde_rows}"
            )


EXPECTED_RECORDS = 549


@register_dataset
class BetaKetoadipateTiterWerner2023Dataset(ExperimentDataset):
    """Werner 2023 beta-ketoadipate production titers in engineered *P. putida* KT2440."""

    organism = Organism.pputida

    MIN_RESOLVED_FRACTION: ClassVar[float] = 1.0

    def __init__(
        self,
        root: str = "data/torchcell/beta_ketoadipate_titer_werner2023",
        io_workers: int = 0,
        transform: Callable[..., Any] | None = None,
        pre_transform: Callable[..., Any] | None = None,
        **kwargs: Any,
    ) -> None:
        """Initialize with the dataset's default dev-tree root."""
        super().__init__(root, io_workers, transform, pre_transform, **kwargs)

    @property
    def experiment_class(self) -> type[Experiment]:
        """Experiment schema class produced by this dataset."""
        return ProductTiterExperiment

    @property
    def reference_class(self) -> type[ExperimentReference]:
        """Experiment-reference schema class produced by this dataset."""
        return ProductTiterExperimentReference

    @property
    def raw_file_names(self) -> list[str]:
        """The deposited mirror file this dataset reads."""
        return [DATA_FILENAME]

    def download(self) -> None:
        """Link the pinned workbook into ``raw/`` after verifying it."""
        _link_mirror_files(self.raw_dir)

    @post_process
    def process(self) -> None:
        """Write one titer record per released sample; prove the counts."""
        verify_raw_files(self.raw_dir, {DATA_FILENAME: DATA_SHA256})
        path = osp.join(self.raw_dir, DATA_FILENAME)
        titer_rows = read_titer_rows(path)
        if len(titer_rows) != EXPECTED_RECORDS:
            raise RuntimeError(
                f"{self.name}: read {len(titer_rows)} rows, expected {EXPECTED_RECORDS}"
            )
        held_out = count_held_out_aldehyde(path)
        reference_genome = assembly_reference(REFERENCE_STRAIN)
        pub = publication()

        os.makedirs(self.preprocess_dir, exist_ok=True)
        os.makedirs(self.processed_dir, exist_ok=True)
        env, interned_env = self._open_write_lmdb(osp.join(self.processed_dir, "lmdb"))
        seen: set[tuple[str, str, float, str]] = set()
        ledger: list[dict[str, Any]] = []
        idx = 0
        with env.begin(write=True) as txn, interned_env.begin(write=True) as itxn:
            for row in tqdm(titer_rows, desc="werner2023-beta-ketoadipate-titer"):
                key = (row.strain, row.replicate_id, row.time_h, row.substrate)
                if key in seen:
                    raise RuntimeError(f"{self.name}: duplicate record identity {key}")
                seen.add(key)
                environment = build_environment(row)
                phenotype = build_phenotype(row)
                experiment = ProductTiterExperiment(
                    dataset_name=self.name,
                    genotype=strain_genotype(row.strain),
                    environment=environment,
                    phenotype=phenotype,
                )
                reference = ProductTiterExperimentReference(
                    dataset_name=self.name,
                    genome_reference=reference_genome,
                    environment_reference=environment,
                    phenotype_reference=reference_phenotype(row),
                )
                txn.put(
                    f"{idx}".encode(),
                    self._intern_record(experiment, reference, pub, itxn),
                )
                idx += 1
                ledger.append(
                    {
                        "sheet": row.sheet,
                        "strain": row.strain,
                        "substrate": row.substrate,
                        "vessel": row.vessel,
                        "time_h": row.time_h,
                        "od600": row.od600,
                        "titer": row.titer,
                        "titer_unit": row.titer_unit,
                        "product_yield": row.product_yield,
                        "productivity": row.productivity,
                        "starting_glucose_mm": row.starting_glucose_mm,
                        "replicate_id": row.replicate_id,
                    }
                )
        env.close()
        interned_env.close()

        pd.DataFrame(ledger).to_csv(
            osp.join(self.preprocess_dir, "titer_rows.csv"), index=False
        )
        accounting = BuildAccounting(
            dataset=self.name,
            released_rows=EXPECTED_RECORDS + held_out,
            stored_records=idx,
            held_out_aldehyde_rows=held_out,
            notes=[
                "stored: every sampled row of the six time-course worksheets carries a "
                "numeric beta-ketoadipate titer and is one record",
                f"held out: {held_out} beta-ketoadipate cells on the '{ALDEHYDE_SHEET}' "
                "sheet, which re-presents the same bioreactor samples without a time "
                "axis to show the aldehyde intermediates stayed near zero; they cannot "
                "be stated as distinct (strain, condition, time) records and are the "
                "same measurements the time-course sheets already carry",
                "no author withdrawal; no record dropped",
            ],
        )
        accounting.check()
        (Path(self.preprocess_dir) / "accounting.json").write_text(
            accounting.model_dump_json(indent=2)
        )
        log.info(
            "Werner2023 beta-ketoadipate titer: %d records stored, %d held out",
            idx,
            held_out,
        )

    def preprocess_raw(self, df: Any, preprocess: dict[str, Any] | None = None) -> Any:
        """Preprocessing is handled inline in process()."""
        return df

    def create_experiment(self) -> None:
        """Experiment construction is handled inline in process()."""
        raise NotImplementedError


# --------------------------------------------------------------------------- #
# Verification (L0 to L4)
# --------------------------------------------------------------------------- #
_Signature = tuple[tuple[str, str], ...]
_RowKey = tuple[str, str, float]


def _genotype_signature(perturbations: Sequence[Any]) -> _Signature:
    """The (released token, leaf) pairs of one genotype, order-free."""
    return tuple(
        sorted(
            (str(p["systematic_gene_name"]), str(p["perturbation_type"]))
            for p in perturbations
        )
    )


def _strain_by_signature() -> dict[_Signature, str]:
    """Each strain's genotype signature, asserted distinct across the strain table."""
    out: dict[_Signature, str] = {}
    for strain in STRAIN_SPECS:
        dumped = strain_genotype(strain).model_dump(mode="json")
        signature = _genotype_signature(dumped["perturbations"])
        if signature in out:
            raise AssertionError(
                f"{strain} and {out[signature]} hold the same genotype, so a stored "
                "record cannot be joined back to its released strain"
            )
        out[signature] = strain
    return out


def _workbook_l4(records: Sequence[dict[str, Any]], data_root: str) -> LevelResult:
    """L4: every stored number against the released workbook, re-read from the mirror.

    The mirror bytes are checked against the loader's sha256 first. The join key is the
    released identity ``(strain, replicate_id, time)``, which the build asserts unique;
    the strain is recovered from the stored genotype, whose signature is distinct for
    every strain of the table. The titer, the molar yield and the volumetric
    productivity are each joined.
    """
    mirror = raw_mirror_dir(data_root) / "data"
    verify_raw_files(str(mirror), {DATA_FILENAME: DATA_SHA256})
    released: dict[_RowKey, TiterRow] = {
        (row.strain, row.replicate_id, row.time_h): row
        for row in read_titer_rows(mirror / DATA_FILENAME)
    }
    strains = _strain_by_signature()
    shared: list[tuple[Hashable, float, float]] = []
    seen: set[_RowKey] = set()
    for record in records:
        experiment = record["experiment"]
        phenotype = experiment["phenotype"]
        key: _RowKey = (
            strains[_genotype_signature(experiment["genotype"]["perturbations"])],
            str(phenotype["replicate_id"]),
            float(experiment["environment"]["duration_hours"]),
        )
        if key not in released or key in seen:
            raise AssertionError(
                f"stored record {key} is not one distinct row of the released workbook"
            )
        seen.add(key)
        row = released[key]
        shared.append(((*key, "titer"), float(phenotype["titer"]), row.titer))
        for field, value in (
            ("product_yield", row.product_yield),
            ("productivity", row.productivity),
        ):
            stored = phenotype[field]
            if (stored is None) != (value is None):
                raise AssertionError(
                    f"{key}: {field} is stored as {stored} and released as {value}"
                )
            if value is not None:
                shared.append(((*key, field), float(stored), value))
    if seen != set(released):
        raise AssertionError(
            f"{len(set(released) - seen)} released rows have no stored record"
        )
    return l4_cross_source(shared, tol=0.0).model_copy(
        update={"name": "stored_values_vs_the_released_workbook"}
    )


def verify_build(dataset_root: str, data_root: str | None = None) -> VerificationReport:
    """Run L0 to L4 over a built tree and write ``preprocess/verification_report.json``.

    L4 joins every stored titer, yield and productivity to the sha256-checked Data S1
    workbook in the raw mirror. No rule here reads a genome: the genotypes are released
    symbols, and the family runner adds its report-class genome comparison on its own.
    """
    from torchcell.verification.runners import load_records

    root = data_root or _data_root()
    records = load_records(dataset_root)
    experiments = [record["experiment"] for record in records]
    phenotypes = [exp["phenotype"] for exp in experiments]
    units = sorted({str(p["titer_unit"]) for p in phenotypes})
    report = VerificationReport(
        dataset_name=BetaKetoadipateTiterWerner2023Dataset.__name__,
        provenance=Provenance(
            source_uri=DATA_RELPATH,
            citation_key=CITATION_KEY,
            sha256=DATA_SHA256,
            method=(
                "beta-ketoadipate titer per culture and sampling time, stored in the "
                "unit each Data S1 worksheet releases (g/L in the bioreactor sheets, "
                "mM in the shake-flask sheet), with the released molar yield and "
                "volumetric productivity where the sheet carries them"
            ),
        ),
    )
    report.add(l0_structural(experiments, ProductTiterExperiment.model_validate))
    report.add(l1_count(len(records), EXPECTED_RECORDS))
    report.add(l2_value_fidelity([p["titer"] for p in phenotypes], minimum=0.0))
    report.add(
        l3_convention(
            "every_titer_is_on_the_unit_its_worksheet_released",
            set(units)
            <= {ConcentrationUnit.g_per_l.value, ConcentrationUnit.millimolar.value},
            detail=f"units {units}; no released value was scaled",
        )
    )
    report.add(
        l3_convention(
            "every_record_is_one_culture_at_one_time_with_no_dispersion",
            all(
                p["n_samples"] == 1
                and p["titer_uncertainty"] is None
                and p["titer_uncertainty_type"] is None
                and {"titer_uncertainty", "titer_uncertainty_type"}
                <= {gap["field"] for gap in p["provenance_gaps"]}
                for p in phenotypes
            ),
            detail="a single measurement has no spread, so both uncertainty fields "
            "carry a typed gap",
        )
    )
    report.add(
        l3_convention(
            "an_absent_yield_or_productivity_is_a_typed_gap",
            all(
                (p[field] is not None and p[f"{field}_unit"] is not None)
                or {field, f"{field}_unit"}
                <= {gap["field"] for gap in p["provenance_gaps"]}
                for p in phenotypes
                for field in ("product_yield", "productivity")
            ),
            detail="the shake-flask sheet releases neither, the lignin sheet no yield",
        )
    )
    report.add(_workbook_l4(records, root))
    out = osp.join(dataset_root, "preprocess", "verification_report.json")
    with open(out, "w") as handle:
        handle.write(report.model_dump_json(indent=2))
    return report


def main() -> None:
    """Build the dataset under the dev tree for a manual run."""
    from dotenv import load_dotenv

    load_dotenv()
    dataset = BetaKetoadipateTiterWerner2023Dataset()
    log.info("built %d records", len(dataset))


if __name__ == "__main__":
    main()
