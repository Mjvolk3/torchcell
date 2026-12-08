# torchcell/datasets/ecoli/silvis2021
# [[torchcell.datasets.ecoli.silvis2021]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/datasets/ecoli/silvis2021
# Test file: tests/torchcell/datasets/ecoli/test_silvis2021.py
r"""Silvis 2021: cell shape of an arrayed E. coli CRISPRi essential-gene library.

Silvis, Rajendram, Shi, Osadnik, Gray, Cesar, Peters, Hearne, Kumar, Todor, Huang and
Gross 2021 (mBio 12:e02561-21, doi:10.1128/mbio.02561-21; citation_key
``silvisMorphologicalTranscriptionalResponses2021``) built an arrayed, chromosomally
encoded CRISPRi library targeting the essential genes of E. coli BW25113, each guide
under an IPTG-inducible promoter, and imaged every strain's cell shape at basal (no
IPTG) and full (1 mM IPTG) knockdown. :class:`MorphologySilvis2021Dataset` serves
Table S3's shape measurements as ``MorphologyExperiment`` records against the
``silvis2021`` morphology assay.

RECORD = one STRAIN (one guide) imaged in one induction condition. The release is
Table S3 (si7.xlsx), two sheets, one row per strain-condition:

- GENOTYPE: a ``CrisprInterferencePerturbation`` on the ``ecoli_k12_bw25113_locus_tag``
  namespace. The gene symbol is resolved to a BW25113 GenBank locus tag through
  ``bacteria_common.reconcile_locus_tags``; the guide's 20 nt spacer (Table S1,
  si1.xlsx) is inlined on the shared ``CrisprConstruct`` as ``guide_sequence`` with the
  ``dCas9`` effector, so two guides to one gene are two strains. The CRISPRi construct
  is in the cell in BOTH conditions; IPTG rides on the environment, not the genotype
  (the same choice Rachwalski 2024 and Rapp 2026 make for their inducible knockdowns).
- ENVIRONMENT: LB at 37 C, aerobic. The induced condition adds 1 mM IPTG as a
  ``SmallMoleculePerturbation`` and runs 5.5 h; the uninduced (basal) condition adds no
  inducer and runs 3.5 h. The two conditions also differ in plate format (uninduced
  imaged in 96-well plates with a plate-median correction, induced in 384-well plates),
  so they are two distinct environments and not a clean IPTG dose axis.
- PHENOTYPE: ``MorphologyPhenotype`` against the ``silvis2021`` assay: a robust MEDIAN
  cell length and width (µm) and a robust coefficient of variation of each, verbatim
  from Table S3. ``n_samples`` is the strain's ``cells.passing.threshold`` count with
  ``sample_unit=cell``; ``replicate_id`` is unset, since a strain is identified by
  its guide sequence and the release carries one row per strain-condition.

THE REFERENCE is the population median. The paper's own baseline for both figures is the
median over all imaged strains in that condition (Fig. 3A and Fig. 4A: "Solid red lines
indicate the median width and length"), so :class:`MorphologyExperimentReference` carries
the per-feature median over the stored strains of the matching condition, at
``sample_unit=biological_replicate``. The two conditions have two references.

n_samples IS ``cells.passing.threshold``, NOT ``total.cells``. Table S3 releases two
per-strain counts: ``total.cells`` (total cells imaged) and ``cells.passing.threshold``
(cells passing segmentation, over which the medians and CVs are computed, after a
0.6-2.0 µm width filter requiring at least 100 cells). The medians and CVs are a
statistic of the cells that passed, so ``cells.passing.threshold`` is the replicate
count the phenotype carries. ``total.cells`` is not a field of the phenotype; it is kept
per strain in ``preprocess/released_counts.json`` so no released number is lost.

RECORDS DROPPED (genome gate, reported not defended). A bacterial perturbation leaf
stores a locus tag of its declared namespace and nothing else, so a target label the
pinned BW25113 assembly cannot place has no writable ``systematic_gene_name``. Four
labels do not resolve (``C0614``, ``rfp``, ``sroE``, ``tpke11`` -- three small-RNA or
non-gene labels and the rfp reporter cassette), dropping 4 of the 346 uninduced rows and
2 of the 239 induced rows, 6 of 585 in all. This is a genome gate, which the 2026-10-12
owner rule retires in principle ("the genome never gates a record"); it survives here
only for want of a writable locus, and every dropped label is listed in
``preprocess/dropped_records.json``.

Arithmetic: 585 released rows (346 uninduced + 239 induced) - 6 unplaceable = 579
records (342 uninduced + 237 induced).

NOT LOADED HERE. Table S2 (si6.xlsx) releases pooled relative fitness and individually
measured growth rate and lag time for the same library; those are fitness and
growth-rate phenotypes of a different family and a separate dataset, not cell shape, so
this morphology loader does not read si6.xlsx. Table S1's contamination flag ("Strain
OK?") is uniformly True for all 585 shape strains (measured), so every stored strain is
an uncontaminated strain and no contamination discriminator is needed; the paper's
~30% cross-contamination concerns CRISPRi strains that were not imaged for shape.

DATA SOURCE: Table S3 (``si/si7.xlsx``, the shape measurements) and Table S1
(``si/si1.xlsx``, the guide spacer sequences and library positions) from the PMC Article
Datasets bucket, both deposited in
``$DATA_ROOT/torchcell-raw/silvisMorphologicalTranscriptionalResponses2021/`` with a
``manifest.json`` recording each one's retrieval and sha256.
"""

from __future__ import annotations

import json
import logging
import os
import os.path as osp
from collections import Counter
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, ClassVar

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
from torchcell.datamodels.media import LB
from torchcell.datamodels.morphology_features import (
    SILVIS2021_MORPHOLOGY_ASSAY as MORPHOLOGY_ASSAY,
)
from torchcell.datamodels.schema import (
    Concentration,
    ConcentrationUnit,
    CrisprConstruct,
    CrisprInterferencePerturbation,
    DerivedIdentifierMapping,
    DoseBasis,
    Environment,
    Experiment,
    ExperimentReference,
    Genotype,
    MorphologyExperiment,
    MorphologyExperimentReference,
    MorphologyPhenotype,
    Publication,
    SampleUnit,
    SmallMoleculePerturbation,
    Temperature,
)
from torchcell.datasets.bacteria_common import (
    STRAIN_GENE_NAMESPACES,
    assembly_reference,
    bacterial_genome,
    reconcile_locus_tags,
)
from torchcell.datasets.dataset_registry import register_dataset
from torchcell.literature.manifest import Manifest
from torchcell.sequence.genome.base import GeneNameStatus
from torchcell.sequence.genome.ecoli.k12 import (
    EcoliK12BW25113Genome,
    EcoliK12Genome,
    EcoliK12StrainName,
)
from torchcell.verification.report import Provenance, VerificationReport
from torchcell.verification.sourced import SourcedValue

log = logging.getLogger(__name__)

# --------------------------------------------------------------------------- #
# Provenance anchors
# --------------------------------------------------------------------------- #
DOI = "10.1128/mbio.02561-21"
PMID = "34634934"
PMCID = "PMC8510551"
TITLE = (
    "Morphological and Transcriptional Responses to CRISPRi Knockdown of Essential "
    "Genes in Escherichia coli"
)
CITATION_KEY = "silvisMorphologicalTranscriptionalResponses2021"
RAW_DIR_REL = f"torchcell-raw/{CITATION_KEY}"
DATASET_ROOT_REL = "data/torchcell/ecoli_morphology_silvis2021"

#: Table S3, the cell-shape measurements this loader serves.
SHAPE_REL = "si/si7.xlsx"
SHAPE_FILENAME = "si7.xlsx"
SHAPE_SHA256 = "b9ed7e0482f6c5bac254d92971cb1e89c257964c33e158a36a4096a5fd650995"
#: Table S1, read only for each guide's spacer sequence, library position and OK flag.
LIBRARY_REL = "si/si1.xlsx"
LIBRARY_FILENAME = "si1.xlsx"
LIBRARY_SHA256 = "ab2090e8ecd90ae97981be2729fd63d115b21b7f552ae3e56eef47859923c0ca"

PAPER_MD = "paper.md"
PAPER_MD_SHA256 = "5376614ae2433c2108fdcd245dcdc10f3b902ccd0070476581b6abb7aff6a945"

#: The sheets of Table S3: the induction condition each one measures.
UNINDUCED_SHEET = "Uninduced shape"
INDUCED_SHEET = "Induced shape"
#: Table S1's library sheet (trailing space in the workbook).
LIBRARY_SHEET = "E. coli CRISPRi library "
LIBRARY_HEADER_ROW = 4  # 0-based: rows 0-3 are the essentiality-category key

SHAPE_COLUMNS: tuple[str, ...] = (
    "Gene",
    "Spacer.ID",
    "length",
    "width",
    "length.CV",
    "width.CV",
    "total.cells",
    "cells.passing.threshold",
)
VALUE_SYMBOLS: tuple[str, ...] = ("length", "width")
CV_SYMBOLS: tuple[str, ...] = ("length.CV", "width.CV")

EFFECTOR = "dCas9"
TEMPERATURE_C = 37.0
BW25113_STRAIN: EcoliK12StrainName = "BW25113"
BW25113_NAMESPACE = STRAIN_GENE_NAMESPACES["BW25113"]

#: At least this fraction of the distinct target symbols must place in BW25113. Measured
#: fraction is 357/361 = 0.989; the threshold is set below it.
MIN_RESOLVED_FRACTION = 0.95

RELEASED_UNINDUCED = 346
RELEASED_INDUCED = 239
RELEASED_ROWS = RELEASED_UNINDUCED + RELEASED_INDUCED

DROP_NOT_IN_ANNOTATION = "label_is_not_in_the_bw25113_annotation"
DROP_MERGED_LOCUS = "label_is_a_fragment_of_a_merged_bw25113_locus"
DROP_AMBIGUOUS = "label_is_ambiguous_in_bw25113"


# --------------------------------------------------------------------------- #
# Sourced values
# --------------------------------------------------------------------------- #
def _paper(
    value: Any, quote: str, *, page: str, note: str | None = None
) -> SourcedValue:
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
            page=page,
        ),
    )


MEDIUM = _paper(
    "LB",
    "Escherichia coli strains were cultured in LB medium at 37°C.",
    page="Materials and Methods, 'Microbes'",
)
TEMPERATURE = _paper(
    TEMPERATURE_C,
    "Escherichia coli strains were cultured in LB medium at 37°C.",
    page="Materials and Methods, 'Microbes'",
)
UNINDUCED_DURATION = _paper(
    3.5,
    "we quantified the cellular dimensions of all strains in our library in the "
    "presence of basal CRISPRi knockdown after 3.5 h of growth in fresh LB.",
    page="Results, 'Morphological profiling identifies genes required for normal cell "
    "shape'",
)
INDUCED_DURATION = _paper(
    5.5,
    "we quantified the morphology of each strain after 5.5 h of growth in fresh LB with "
    "1 mM IPTG.",
    page="Results, 'Terminal morphologies reveal novel modulators of stress pathways'",
)
INDUCER = _paper(
    1.0,
    "we quantified the morphology of each strain after 5.5 h of growth in fresh LB with "
    "1 mM IPTG.",
    page="Results, 'Terminal morphologies reveal novel modulators of stress pathways'",
    note="1 mM IPTG, the full-induction condition; the uninduced (basal) condition adds "
    "no inducer",
)
MEDIAN_AND_CV = _paper(
    "median + robust CV",
    "For each strain, average cellular dimensions were estimated by first eliminating "
    "all cells with widths of ,0.6 mm or .2.0 mm (except for the mreB data in Fig. 5 "
    "and Fig. S5, where no width filtering was performed) and then, if at least 100 "
    "cells remained, calculating the median cell length and width. Coefficients of "
    "variation (CV) were estimated using the median absolute distance multiplied by "
    "1.4826 to robustly estimate the standard deviation.",
    page="Materials and Methods, 'Morphological analyses'",
    note="the OCR writes µm as 'mm'; length and width are the median over the cells "
    "passing the width filter, and each CV is a robust 1.4826 * MAD / median",
)
EFFECTOR_SOURCE = _paper(
    EFFECTOR,
    "sgRNAs targeting the 5' ends of all essential open reading frames (ORFs) and "
    "selected nonessential genes (Table S1) were integrated at the lambda att site of "
    "E. coli BW25113 under the control of an IPTG (isopropyl-b-D-thiogalactopyranoside)-"
    "inducible promoter",
    page="Results, 'A partial arrayed library of chromosomally encoded CRISPRi strains'",
    note="dcas9 was amplified from pdCas9-bacteria (Addgene number 44249); the dead-Cas9 "
    "effector is stored as 'dCas9'",
)

#: Every schema value the loader sets that is NOT a released Table S3 column: each bound
#: to a verbatim quote in the sha256-pinned paper OCR. Written into the build report so
#: the provenance of the medium, temperature, inducer, durations and the median/CV
#: definitions travels with the store.
SOURCED_VALUES: dict[str, SourcedValue] = {
    "medium": MEDIUM,
    "temperature_celsius": TEMPERATURE,
    "uninduced_duration_hours": UNINDUCED_DURATION,
    "induced_duration_hours": INDUCED_DURATION,
    "inducer_iptg_mM": INDUCER,
    "median_and_robust_cv": MEDIAN_AND_CV,
    "crispri_effector": EFFECTOR_SOURCE,
}


# --------------------------------------------------------------------------- #
# Conditions
# --------------------------------------------------------------------------- #
class Condition(BaseModel):
    """One induction condition: which Table S3 sheet it is and its environment."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    key: str
    sheet: str
    induced: bool
    duration_hours: float


UNINDUCED = Condition(
    key="uninduced", sheet=UNINDUCED_SHEET, induced=False, duration_hours=3.5
)
INDUCED = Condition(
    key="induced", sheet=INDUCED_SHEET, induced=True, duration_hours=5.5
)
CONDITIONS: tuple[Condition, ...] = (UNINDUCED, INDUCED)


def iptg_perturbation() -> SmallMoleculePerturbation:
    """1 mM IPTG, the inducer of the fully induced condition."""
    return SmallMoleculePerturbation(
        compound=resolved_compound("IPTG"),
        concentration=Concentration(
            value=1.0, unit=ConcentrationUnit.millimolar, basis=DoseBasis.fixed
        ),
    )


def environment(condition: Condition) -> Environment:
    """LB at 37 C, aerobic; 1 mM IPTG only in the induced condition."""
    return Environment(
        media=LB,
        temperature=Temperature(value=TEMPERATURE_C),
        perturbations=[iptg_perturbation()] if condition.induced else [],
        aerobicity="aerobic",
        duration_hours=condition.duration_hours,
    )


# --------------------------------------------------------------------------- #
# Readers
# --------------------------------------------------------------------------- #
class LibraryGuide(BaseModel):
    """One guide of Table S1: its position, target gene and 20 nt spacer."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    well: str
    gene: str
    spacer_sequence: str
    strain_ok: bool


def read_library(path: str | Path) -> dict[str, LibraryGuide]:
    """Map each Table S1 Spacer.ID to its library position, gene and spacer sequence."""
    workbook = openpyxl.load_workbook(path, read_only=True, data_only=True)
    sheet = workbook[LIBRARY_SHEET]
    rows = list(sheet.iter_rows(values_only=True))
    workbook.close()
    header = rows[LIBRARY_HEADER_ROW]
    index = {name: i for i, name in enumerate(header) if name is not None}
    for column in (
        "Library.StrainLocation",
        "Gene.Name",
        "Spacer.ID",
        "Spacer.Sequence",
        "Strain OK?",
    ):
        if column not in index:
            raise ValueError(f"{path}: Table S1 library sheet lacks column {column!r}")
    guides: dict[str, LibraryGuide] = {}
    for row in rows[LIBRARY_HEADER_ROW + 1 :]:
        spacer_id = row[index["Spacer.ID"]]
        if spacer_id is None:
            continue
        spacer_id = str(spacer_id)
        if spacer_id in guides:
            raise ValueError(f"{path}: Table S1 repeats Spacer.ID {spacer_id!r}")
        guides[spacer_id] = LibraryGuide(
            well=str(row[index["Library.StrainLocation"]]),
            gene=str(row[index["Gene.Name"]]),
            spacer_sequence=str(row[index["Spacer.Sequence"]]),
            strain_ok=bool(row[index["Strain OK?"]]),
        )
    return guides


class ShapeRow(BaseModel):
    """One strain-condition row of Table S3: the released shape values and cell counts."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    gene: str
    spacer_id: str
    length: float
    width: float
    length_cv: float
    width_cv: float
    total_cells: int
    cells_passing_threshold: int

    @property
    def values(self) -> dict[str, float]:
        """The two location features, keyed by the assay symbol."""
        return {"length": self.length, "width": self.width}

    @property
    def coefficients_of_variation(self) -> dict[str, float]:
        """The two robust CV features, keyed by the assay symbol."""
        return {"length.CV": self.length_cv, "width.CV": self.width_cv}


def read_shape_rows(path: str | Path, sheet_name: str) -> list[ShapeRow]:
    """Every data row of one Table S3 sheet, in the sheet's own order."""
    workbook = openpyxl.load_workbook(path, read_only=True, data_only=True)
    sheet = workbook[sheet_name]
    raw = list(sheet.iter_rows(values_only=True))
    workbook.close()
    header = tuple(raw[0])
    if header != SHAPE_COLUMNS:
        raise ValueError(f"{path}: {sheet_name} header {header} is not {SHAPE_COLUMNS}")
    rows: list[ShapeRow] = []
    for row in raw[1:]:
        if all(cell is None for cell in row):
            continue
        if any(row[i] is None for i in range(len(SHAPE_COLUMNS))):
            raise ValueError(f"{path}: {sheet_name} has a partial row {row}")
        rows.append(
            ShapeRow(
                gene=str(row[0]),
                spacer_id=str(row[1]),
                length=float(row[2]),
                width=float(row[3]),
                length_cv=float(row[4]),
                width_cv=float(row[5]),
                total_cells=int(row[6]),
                cells_passing_threshold=int(row[7]),
            )
        )
    return rows


# --------------------------------------------------------------------------- #
# Resolving target symbols to BW25113 locus tags
# --------------------------------------------------------------------------- #
def canonical_symbol(genome: EcoliK12BW25113Genome, tag: str) -> str:
    """The genome's own gene symbol for ``tag`` when it resolves back to ``tag``.

    One spelling per locus, so a locus named two ways does not split into two graph
    nodes. A locus with no symbol, or whose symbol resolves elsewhere, is named by its
    tag; the released spelling is never lost, it rides on ``identifier_mapping``.
    """
    symbol = genome.genbank.loci[tag].symbol
    if symbol is None:
        return tag
    return symbol if genome.resolve_gene_name(symbol).systematic_name == tag else tag


class Resolution(BaseModel):
    """Which target symbols can be written, and which rule removed the rest."""

    model_config = ConfigDict(extra="forbid")

    locus_by_label: dict[str, str]
    symbol_by_label: dict[str, str]
    unwritable: dict[str, list[str]]


def resolve_labels(labels: Sequence[str], genome: EcoliK12BW25113Genome) -> Resolution:
    """Map each distinct target symbol to a BW25113 locus tag, attributing failures."""
    distinct = sorted(set(labels))
    stored, reconciliation = reconcile_locus_tags(
        genome, pd.Series(distinct), label="silvis2021"
    )
    reconciliation.require_resolved(MIN_RESOLVED_FRACTION)
    unwritable = {
        DROP_NOT_IN_ANNOTATION: sorted(reconciliation.retired_kept),
        DROP_MERGED_LOCUS: sorted(reconciliation.kept_on_collision),
        DROP_AMBIGUOUS: sorted(reconciliation.ambiguous_kept),
    }
    removed = set().union(*unwritable.values())
    locus_by_label = {
        name: str(tag)
        for name, tag in zip(distinct, stored.tolist(), strict=True)
        if name not in removed
    }
    outside = sorted(
        name
        for name, tag in locus_by_label.items()
        if genome.resolve_gene_name(tag).status
        not in (GeneNameStatus.CURRENT, GeneNameStatus.NON_GENE_FEATURE)
    )
    if outside:
        raise RuntimeError(
            f"silvis2021: {len(outside)} kept tags are not loci of the pinned "
            f"assembly: {outside[:10]}"
        )
    return Resolution(
        locus_by_label=locus_by_label,
        symbol_by_label={
            name: canonical_symbol(genome, tag) for name, tag in locus_by_label.items()
        },
        unwritable=unwritable,
    )


# --------------------------------------------------------------------------- #
# Records
# --------------------------------------------------------------------------- #
def knockdown(
    row: ShapeRow, guide: LibraryGuide, locus_tag: str, symbol: str
) -> CrisprInterferencePerturbation:
    """The IPTG-inducible CRISPRi knockdown one strain carries, on its BW25113 locus."""
    return CrisprInterferencePerturbation(
        systematic_gene_name=locus_tag,
        perturbed_gene_name=symbol,
        gene_namespace=BW25113_NAMESPACE,
        identifier_mapping=DerivedIdentifierMapping(
            source_identifier=row.gene, route="gene_symbol"
        ),
        crispr=CrisprConstruct(
            effector=EFFECTOR, guide_sequence=guide.spacer_sequence, n_guides=1
        ),
    )


def morphology_phenotype(row: ShapeRow) -> MorphologyPhenotype:
    """One strain's shape profile; n_samples is the cells passing segmentation."""
    return MorphologyPhenotype(
        assay=MORPHOLOGY_ASSAY.name,
        morphology=row.values,
        morphology_coefficient_of_variation=row.coefficients_of_variation,
        n_samples=row.cells_passing_threshold,
        sample_unit=SampleUnit.cell,
        replicate_id=None,
    )


def median(values: Sequence[float]) -> float:
    """The sample median: the middle value, or the midpoint of the two middle ones."""
    ordered = sorted(values)
    n = len(ordered)
    if n == 0:
        raise ValueError("no values to take a median of")
    mid = n // 2
    if n % 2:
        return ordered[mid]
    return (ordered[mid - 1] + ordered[mid]) / 2.0


def reference_phenotype(rows: Sequence[ShapeRow]) -> MorphologyPhenotype:
    """The condition's baseline: the per-feature median over its stored strains.

    This is the paper's own reference line (Fig. 3A and Fig. 4A: "Solid red lines
    indicate the median width and length"), so the reference states a different
    statistic (a median across strains) from a record (one strain's median across its
    cells), and its sample unit is the biological replicate.
    """
    if not rows:
        raise ValueError("no stored strains: no morphology reference")
    return MorphologyPhenotype(
        assay=MORPHOLOGY_ASSAY.name,
        morphology={
            "length": median([r.length for r in rows]),
            "width": median([r.width for r in rows]),
        },
        morphology_coefficient_of_variation={
            "length.CV": median([r.length_cv for r in rows]),
            "width.CV": median([r.width_cv for r in rows]),
        },
        n_samples=len(rows),
        sample_unit=SampleUnit.biological_replicate,
    )


# --------------------------------------------------------------------------- #
# Raw mirror
# --------------------------------------------------------------------------- #
def _data_root() -> str:
    """``DATA_ROOT`` from the environment (the mirror and build tree live under it)."""
    return os.environ["DATA_ROOT"]


def raw_mirror_dir(data_root: str | None = None) -> Path:
    """``$DATA_ROOT/torchcell-raw/<citation_key>``."""
    return Path(data_root or _data_root()) / RAW_DIR_REL


def load_manifest(data_root: str | None = None) -> Manifest:
    """Read the raw mirror's ``manifest.json``."""
    path = raw_mirror_dir(data_root) / "manifest.json"
    return Manifest.model_validate_json(path.read_text())


def manifest_sha256(manifest: Manifest, relpath: str) -> str:
    """The sha256 the manifest records for ``relpath``."""
    for record in manifest.files:
        if record.path == relpath:
            return record.sha256
    raise KeyError(f"{relpath} is not in the raw manifest of {CITATION_KEY}")


# --------------------------------------------------------------------------- #
# Dataset
# --------------------------------------------------------------------------- #
@register_dataset
class MorphologySilvis2021Dataset(ExperimentDataset):
    """Silvis 2021 CRISPRi cell-shape profiles: one record per strain-condition.

    One ``MorphologyExperiment`` per Table S3 row that places in BW25113: a robust
    median length and width and a robust CV of each, against the ``silvis2021`` assay,
    for a strain at basal (uninduced) or full (1 mM IPTG) CRISPRi knockdown.
    """

    organism = Organism.ecoli

    #: The strain whose genome the build entry points inject as ``ecoli_genome``.
    REFERENCE_STRAIN: ClassVar[EcoliK12StrainName] = "BW25113"

    def __init__(
        self,
        root: str = DATASET_ROOT_REL,
        io_workers: int = 0,
        ecoli_genome: EcoliK12Genome | None = None,
        transform: Callable[..., Any] | None = None,
        pre_transform: Callable[..., Any] | None = None,
        **kwargs: Any,
    ) -> None:
        """Initialize the dataset; the BW25113 genome is injected or opened in process."""
        self.ecoli_genome = ecoli_genome
        super().__init__(root, io_workers, transform, pre_transform, **kwargs)

    @property
    def experiment_class(self) -> type[Experiment]:
        """Experiment schema class produced by this dataset."""
        return MorphologyExperiment

    @property
    def reference_class(self) -> type[ExperimentReference]:
        """Experiment-reference schema class produced by this dataset."""
        return MorphologyExperimentReference

    @property
    def raw_file_names(self) -> list[str]:
        """Table S3 (shape) and Table S1 (guide spacers), both mirrored."""
        return [SHAPE_FILENAME, LIBRARY_FILENAME]

    def download(self) -> None:
        """Link both mirror files into ``raw/`` after verifying their pinned sha256."""
        data_root = _data_root()
        manifest = load_manifest(data_root)
        mirror = raw_mirror_dir(data_root)
        wanted = (
            (SHAPE_REL, SHAPE_FILENAME, SHAPE_SHA256),
            (LIBRARY_REL, LIBRARY_FILENAME, LIBRARY_SHA256),
        )
        for relpath, _, sha256 in wanted:
            check_manifest_pin(relpath, manifest_sha256(manifest, relpath), sha256)
            src = mirror / relpath
            if not src.exists():
                raise RuntimeError(f"required raw artifact missing from mirror: {src}")
        os.makedirs(self.raw_dir, exist_ok=True)
        for relpath, filename, sha256 in wanted:
            link_verified(mirror / relpath, osp.join(self.raw_dir, filename), sha256)
        log.info(
            "Silvis 2021 Tables S3 + S1 linked into %s (sha256 verified)", self.raw_dir
        )

    def _genome(self) -> EcoliK12BW25113Genome:
        """The BW25113 genome, injected by a build or opened from its cache root."""
        if self.ecoli_genome is None:  # a direct run; the build entry points inject it
            self.ecoli_genome = bacterial_genome("ecoli", self.REFERENCE_STRAIN)
        genome = self.ecoli_genome
        if not isinstance(genome, EcoliK12BW25113Genome):
            raise TypeError(
                f"{self.name} needs the BW25113 genome, got {type(genome).__name__}"
            )
        return genome

    @post_process
    def process(self) -> None:
        """Parse Table S3 into one morphology record per placeable strain-condition."""
        verify_raw_files(
            self.raw_dir,
            {SHAPE_FILENAME: SHAPE_SHA256, LIBRARY_FILENAME: LIBRARY_SHA256},
        )
        shape_path = osp.join(self.raw_dir, SHAPE_FILENAME)
        library_path = osp.join(self.raw_dir, LIBRARY_FILENAME)
        guides = read_library(library_path)
        sheets = {c.key: read_shape_rows(shape_path, c.sheet) for c in CONDITIONS}
        self._check_released_counts(sheets)
        genome = self._genome()
        resolution = resolve_labels(
            [row.gene for rows in sheets.values() for row in rows], genome
        )
        publication = Publication(doi=DOI, doi_url=f"https://doi.org/{DOI}")

        os.makedirs(self.preprocess_dir, exist_ok=True)
        os.makedirs(self.processed_dir, exist_ok=True)
        lmdb_env, interned_env = self._open_write_lmdb(
            osp.join(self.processed_dir, "lmdb")
        )
        idx = 0
        stored: dict[str, int] = {}
        dropped_labels: Counter[str] = Counter()
        with lmdb_env.begin(write=True) as txn, interned_env.begin(write=True) as itxn:
            for condition in CONDITIONS:
                rows = sheets[condition.key]
                placeable = [
                    row for row in rows if row.gene in resolution.locus_by_label
                ]
                dropped_labels[condition.key] = len(rows) - len(placeable)
                env = environment(condition)
                reference = MorphologyExperimentReference(
                    dataset_name=self.name,
                    genome_reference=assembly_reference(self.REFERENCE_STRAIN),
                    environment_reference=env.model_copy(),
                    phenotype_reference=reference_phenotype(placeable),
                )
                stored[condition.key] = len(placeable)
                for row in tqdm(placeable, desc=f"silvis2021-{condition.key}"):
                    guide = guides[row.spacer_id]
                    locus_tag = resolution.locus_by_label[row.gene]
                    experiment = MorphologyExperiment(
                        dataset_name=self.name,
                        genotype=Genotype(
                            perturbations=[
                                knockdown(
                                    row,
                                    guide,
                                    locus_tag,
                                    resolution.symbol_by_label[row.gene],
                                )
                            ]
                        ),
                        environment=env,
                        phenotype=morphology_phenotype(row),
                    )
                    txn.put(
                        f"{idx}".encode(),
                        self._intern_record(experiment, reference, publication, itxn),
                    )
                    idx += 1
        lmdb_env.close()
        interned_env.close()

        self._write_reports(sheets, resolution, stored, idx)
        log.info(
            "Silvis2021 morphology: wrote %d records of %d released rows; dropped %s",
            idx,
            RELEASED_ROWS,
            resolution.unwritable,
        )

    @staticmethod
    def _check_released_counts(sheets: dict[str, list[ShapeRow]]) -> None:
        """The two sheets carry the counts the paper and the candidate state."""
        if len(sheets["uninduced"]) != RELEASED_UNINDUCED:
            raise RuntimeError(
                f"uninduced sheet has {len(sheets['uninduced'])} rows, not "
                f"{RELEASED_UNINDUCED}"
            )
        if len(sheets["induced"]) != RELEASED_INDUCED:
            raise RuntimeError(
                f"induced sheet has {len(sheets['induced'])} rows, not "
                f"{RELEASED_INDUCED}"
            )

    def _write_reports(
        self,
        sheets: dict[str, list[ShapeRow]],
        resolution: Resolution,
        stored: dict[str, int],
        kept_records: int,
    ) -> None:
        """Write the drop ledger and the per-strain released cell counts."""
        dropped = sum(len(v) for v in resolution.unwritable.values())
        out = Path(self.preprocess_dir)
        out.mkdir(parents=True, exist_ok=True)
        (out / "dropped_records.json").write_text(
            json.dumps(
                {
                    "dataset": self.name,
                    "released_rows": RELEASED_ROWS,
                    "released_by_condition": {
                        key: len(rows) for key, rows in sheets.items()
                    },
                    "kept_records": kept_records,
                    "kept_by_condition": stored,
                    "rules": [
                        {
                            "rule": DROP_NOT_IN_ANNOTATION,
                            "scope": "target_symbol",
                            "description": "a target the pinned BW25113 assembly cannot "
                            "place has no writable locus tag (a genome gate)",
                            "labels": resolution.unwritable[DROP_NOT_IN_ANNOTATION],
                        },
                        {
                            "rule": DROP_MERGED_LOCUS,
                            "scope": "target_symbol",
                            "description": "two released labels on one BW25113 locus",
                            "labels": resolution.unwritable[DROP_MERGED_LOCUS],
                        },
                        {
                            "rule": DROP_AMBIGUOUS,
                            "scope": "target_symbol",
                            "description": "a released label matching more than one "
                            "BW25113 locus",
                            "labels": resolution.unwritable[DROP_AMBIGUOUS],
                        },
                    ],
                    "dropped_target_symbols": dropped,
                },
                indent=2,
            )
        )
        (out / "sourced_values.json").write_text(
            json.dumps(
                {
                    name: sourced.model_dump(mode="json")
                    for name, sourced in SOURCED_VALUES.items()
                },
                indent=2,
            )
        )
        (out / "released_counts.json").write_text(
            json.dumps(
                {
                    "dataset": self.name,
                    "note": "total.cells is a released Table S3 column with no field "
                    "on MorphologyPhenotype (n_samples carries cells.passing.threshold); "
                    "it is kept here so no released number is lost",
                    "per_strain": {
                        key: [
                            {
                                "spacer_id": r.spacer_id,
                                "gene": r.gene,
                                "total_cells": r.total_cells,
                                "cells_passing_threshold": r.cells_passing_threshold,
                            }
                            for r in rows
                        ]
                        for key, rows in sheets.items()
                    },
                },
                indent=2,
            )
        )

    def preprocess_raw(self, df: Any, preprocess: dict[str, Any] | None = None) -> Any:
        """Preprocessing is handled inside process() for this dataset."""
        return df

    def create_experiment(self) -> None:
        """Experiment construction is handled inline in process() for this dataset."""
        raise NotImplementedError(
            "MorphologySilvis2021Dataset builds records in process()"
        )


# --------------------------------------------------------------------------- #
# Verification
# --------------------------------------------------------------------------- #
#: Records the real build stores: 585 released rows less the 6 whose target label has
#: no writable BW25113 locus (342 uninduced + 237 induced).
EXPECTED_RECORDS = 579

#: Table S3 releases all four shape columns for every row (a partial row is refused by
#: :func:`read_shape_rows`), so every stored record carries every assay symbol.
REQUIRED_FEATURES: frozenset[str] = frozenset(VALUE_SYMBOLS + CV_SYMBOLS)


def verify_build(
    dataset_root: str,
    *,
    genome: EcoliK12BW25113Genome | None = None,
    data_root: str | None = None,
    expected_count: int = EXPECTED_RECORDS,
) -> VerificationReport:
    """Run the bacterial-morphology L0-L4 verifier on a built tree and write its report.

    The entry point ``torchcell.database.build_dataset_lmdb --verify`` resolves for this
    module, as it does for the Campos 2018 morphology store. The gene universe and the
    canonical-name resolver come from the BW25113 assembly the records pin; the L4
    genome-reference rules are findings, never gates.
    """
    from torchcell.verification.bacterial_morphology import (
        verify_bacterial_morphology_dataset,
    )
    from torchcell.verification.runners import stream_records

    if genome is None:
        opened = bacterial_genome("ecoli", BW25113_STRAIN, data_root)
        if not isinstance(opened, EcoliK12BW25113Genome):
            raise TypeError(f"expected the BW25113 genome, got {type(opened).__name__}")
        genome = opened
    records: Sequence[Any] = list(stream_records(dataset_root))
    report = verify_bacterial_morphology_dataset(
        records,
        dataset_name=osp.basename(osp.normpath(dataset_root)),
        provenance=Provenance(
            source_uri=f"$DATA_ROOT/{RAW_DIR_REL}/{SHAPE_REL}",
            citation_key=CITATION_KEY,
            sha256=SHAPE_SHA256,
            method="Table S3 sheets 'Uninduced shape' and 'Induced shape', the four "
            "shape columns (length, width, length.CV, width.CV), joined on Spacer.ID "
            "to Table S1 for the guide spacer and library position; one "
            "MorphologyExperiment per released strain-condition row whose target "
            "label places in BW25113, against the silvis2021 assay vocabulary, "
            "n_samples = that strain's cells.passing.threshold",
            page=f"Table S3 ({SHAPE_FILENAME})",
        ),
        expected_count=expected_count,
        required_features=REQUIRED_FEATURES,
        sgd_genes=set(genome.genbank.loci),
        gene_universe_label=f"BW25113 ({genome.ASSEMBLY_SET})",
        resolve_gene_name=genome.resolve_gene_name,
    )
    preprocess = osp.join(dataset_root, "preprocess")
    os.makedirs(preprocess, exist_ok=True)
    with open(osp.join(preprocess, "verification_report.json"), "w") as handle:
        handle.write(report.model_dump_json(indent=2))
    return report
