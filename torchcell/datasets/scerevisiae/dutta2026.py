# torchcell/datasets/scerevisiae/dutta2026
# [[torchcell.datasets.scerevisiae.dutta2026]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/datasets/scerevisiae/dutta2026
# Test file: tests/torchcell/datasets/scerevisiae/test_dutta2026.py
"""Dutta 2026: pooled Bar-seq fitness of barcoded natural S. cerevisiae isolates.

Dutta et al. 2026 (Nat Commun, doi:10.1038/s41467-026-73532-z; citation key
``duttaPopulationscaleChemicalResponse2026``) put a 20-nucleotide barcode and a KanMX or
HphMX marker at the HO locus of isolates of the Peter 2018 1,011-genome collection,
pooled 495 of them, grew the pool for 24 h in 200 uL YPD with a compound, and read the
barcodes at 0 h and 24 h.

RELEASE. One workbook, ``data/si3.xlsx`` of the raw mirror (Supplementary data 1-12).
Two sheets carry per-record measurements:

- Supplementary data 2, the benchmarking experiment: 19,432 rows (449 strains, 45
  condition labels over 16 compound labels), columns ``strain, condition, cond, log2fc,
  compound, category``.
- Supplementary data 6A, the RIKEN NPDepo screen: 182,142 rows (444 strains, 455
  compounds), columns ``sub_lib, bc_id, strain, Fitness value, compound, comp_id,
  cluster``.

Supplementary data 1 (535 rows) is the strain table: released strain id, plate, row,
column, barcode and cassette (``KanMx`` or ``HphMx``). Supplementary data 8 names the 98
compounds the paper says it shares with Piotrowski 2017.

RECORD. One ``EnvironmentResponseExperiment`` per released row that the ontology can
state. The phenotype is ``MeasurementType.log2_ratio`` under
``AssayType.pooled_competitive_growth_barcode``: log2 of the strain's relative barcode
abundance at 24 h over its relative abundance in the matched 0 h pool, the released
number verbatim. The reference is that 0 h pool (log2 ratio 0). ``screen_id`` is the
sheet the row came from. Neither sheet releases a replicate count or a dispersion, so
``n_samples`` and ``environment_response_se`` are typed gaps.

GENOTYPE. The isolate's genotype from ``torchcell.sequence.natural_isolate`` (the module
every loader on the Peter panel shares) plus the barcode cassette at HO (YDL227C), which
the paper makes by "a PCR-mediated gene disruption strategy": a
``BarcodedKanMxDeletionPerturbation`` carrying the Supplementary data 1 barcode, plate,
row and column for a ``KanMx`` strain, and a ``MarkerDeletionPerturbation`` with
``marker='HphMx'`` for a ``HphMx`` strain. The schema has no barcode field outside the
KanMX leaf, so a HphMx strain's barcode stays in ``preprocess/strains.json`` and is not
on its records (follow-up: an additive ``barcode`` on ``MarkerDeletionPerturbation``). A
strain with two Supplementary data 1 rows ("Duplicate independent transformant") has two
candidate barcodes and the per-record sheets do not say which was pooled: its barcode is
a typed gap. An isolate Peter 2018 already marks HO-deleted keeps that
``DeletionPerturbation`` beside the cassette; both are what their sources state.

The release writes a panel isolate under its three-letter code (``YAA``) where the
1,011-genome files index 93 isolates as ``SACE_YAA``; ``panel_code`` reads the released
code, then that spelling. The released code stays on a KanMx record as the HO perturbation's
``construction.strain_accession``; ``strain_id`` on the HphMx leaf must be the panel
code (``Genotype`` checks it against the isolate), so for those strains the released
code is in ``preprocess/strains.json`` and ``preprocess/data.csv``.

ENVIRONMENT. Liquid YPD (the library ``YPD_LIQUID`` restated with the Methods' recipe) at
30 C for 24 h. A screen record adds one ``SmallMoleculePerturbation`` at 100 uM
(``SCREEN_DOSE``); no vehicle is stated (typed gap on ``solvent``) and no oxygen regime
(typed gap on ``aerobicity``).

COMPOUND IDENTITY (Supplementary data 6A). In order: a label with a curated
``compound_identity_table`` row takes it; a label that is a compound NAME (not a
registry code, ``_CODE_LABEL``) is stored under that name with the typed ``inchikey`` gap
``resolved_compound`` attaches; a registry code that Piotrowski 2017 Supplementary Data
Set 4 lists with a SMILES or an InChI takes that released structure
(``derive_from_inchi``), because both screens draw on the RIKEN NPDepo, the code is the
depository's own key, and Dutta 2026 says so ("98 compounds were shared", Supplementary
data 8 column ``compound`` = "Riken Ndepo compound ID"). The ledger marks which admitted
codes Supplementary data 8 names and which match by code alone.

RECORDS NOT STORED. Every released row is counted once, in this rule order, in
``preprocess/release_ledger.json``; the build raises unless stored plus held out equals
released, per sheet. Measured on the release: of 201,574 rows, 62,062 are stored (424
of Supplementary data 2, 61,638 of Supplementary data 6A over 153 compounds: 3 curated,
5 named, 145 by Piotrowski structure, 98 of which Supplementary data 8 names) and
139,512 are held out (18,986 + 120,504 + 3 + 19, in the order below).

- ``dose_unit_not_stated`` (Supplementary data 2): the condition label carries a number
  and no unit (``4nqo_1``, ``CAF10``, ``NaCl05``), most compound labels are
  abbreviations the paper never expands, and neither the paper nor the workbook states
  either. ``SmallMoleculePerturbation.concentration`` cannot hold a number without a unit
  and is not a gap carrier, so 44 of the 45 conditions cannot be stated. The one stored
  condition is ``ypd``, the unsupplemented medium whose recipe the Methods give.
- ``compound_identity_not_released`` (Supplementary data 6A): the compound is a registry
  code with no curated row and no released structure. Supplementary data 4 gives each
  code a formula, a molecular weight and a structure drawn as an embedded picture, which
  is not an identifier (database constitution, "Representability precedes storage";
  Piotrowski 2017 and Hoepfner 2014 hold such codes out the same way). The ledger lists
  every such code with its rows: it is the request list, and a public label-to-structure
  release admits them without a schema change.
- ``strain_not_in_supplementary_data_1``: the released strain label has no row in the
  strain table (``CQA-2``, ``YAP-2``, ``YBF-1``), so its cassette is not stated.
- ``strain_has_no_panel_genome``: the strain is in the strain table and outside the
  1,011-genome panel (``FY4``, ``CEN.PK``, ``RM-11``, ...), so no isolate genotype can
  be built from the genomes tier. The minimal criterion for a record is a host with a
  sequence; this is a hold-out for the owner to decide, not a withdrawal.

RAW MIRROR. ``$DATA_ROOT/torchcell-raw/duttaPopulationscaleChemicalResponse2026/``
(``pmc_cloud`` retrieval). The Piotrowski workbook is read from its own raw mirror under
the pin that loader declares.
"""

from __future__ import annotations

import json
import logging
import math
import os
import os.path as osp
import pickle
import re
from collections import Counter
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

import lmdb
import openpyxl
import pandas as pd
from pydantic import BaseModel, ConfigDict, model_validator
from tqdm import tqdm

from torchcell.data import (
    ExperimentDataset,
    Organism,
    check_manifest_pin,
    compute_sha256_hash,
    link_verified,
    post_process,
    verify_raw_files,
)
from torchcell.data.experiment_dataset import canonical_json
from torchcell.datamodels.compound_identity import (
    resolve_compound_identity,
    resolved_compound,
)
from torchcell.datamodels.media import YPD_LIQUID, restated
from torchcell.datamodels.schema import (
    AssayType,
    BarcodedKanMxDeletionPerturbation,
    Compound,
    Concentration,
    ConcentrationUnit,
    DeletionPerturbation,
    DoseBasis,
    Environment,
    EnvironmentPerturbationType,
    EnvironmentResponseExperiment,
    EnvironmentResponseExperimentReference,
    EnvironmentResponsePhenotype,
    Experiment,
    ExperimentReference,
    Genotype,
    MarkerDeletionPerturbation,
    MeasurementType,
    Media,
    NaturalGeneAbsencePerturbation,
    NaturalGenePresencePerturbation,
    NaturalIsolateDescriptor,
    NaturalLossOfFunctionPerturbation,
    Publication,
    ReferenceGenome,
    SequenceVariantPerturbation,
    SmallMoleculePerturbation,
    StrainConstruction,
    Temperature,
)
from torchcell.datasets.dataset_registry import register_dataset
from torchcell.datasets.scerevisiae import piotrowski2017
from torchcell.literature.manifest import Manifest
from torchcell.sequence import GeneSet
from torchcell.sequence.genome.registry import (
    PETER2018_1011,
    SGD_S288C_R64,
    SGD_S288C_R64_GENBANK_ACCESSION,
    load_genome_manifest,
)
from torchcell.sequence.natural_isolate import (
    GENOTYPE_FILES,
    HO_SYSTEMATIC_NAME,
    NaturalIsolateGenotypes,
    genotype_isolate,
    link_genotype_files,
    panel_isolates,
)
from torchcell.verification.report import (
    Level,
    LevelResult,
    Provenance,
    VerificationReport,
    sha256_file,
)
from torchcell.verification.sourced import (
    ProvenanceGap,
    ProvenanceGapReason,
    SourcedValue,
)

logging.basicConfig(level=logging.INFO)
log = logging.getLogger(__name__)

# --------------------------------------------------------------------------- #
# Provenance anchors
# --------------------------------------------------------------------------- #
CITATION_KEY = "duttaPopulationscaleChemicalResponse2026"
PAPER_DOI = "10.1038/s41467-026-73532-z"
PAPER_TITLE = (
    "Population-scale chemical response revealed by a barcoded yeast collection"
)
RAW_DIR_REL = f"torchcell-raw/{CITATION_KEY}"

XLSX_NAME = "si3.xlsx"
XLSX_REL = f"data/{XLSX_NAME}"
XLSX_SHA256 = "850e398d9cdef77c2215f097a9e7d9cea487e621ca5e253f26acecdaef459fc4"
PAPER_MD = "paper.md"
PAPER_MD_SHA256 = "4c0241dbef3d7a0bc9980b77d0edbcd6bbfd996f9cc634c3872e95ccd1c0157d"

#: Piotrowski 2017 Supplementary Data Set 4, the public label-to-structure release the
#: RIKEN NPDepo codes are read from, under the pin its own loader declares.
PIOTROWSKI_KEY = piotrowski2017.CITATION_KEY
PIOTROWSKI_CONDITIONS_NAME = piotrowski2017.CONDITIONS.filename
PIOTROWSKI_CONDITIONS_REL = piotrowski2017.CONDITIONS.mirror_rel
PIOTROWSKI_CONDITIONS_SHA256 = piotrowski2017.CONDITIONS.sha256

STRAIN_SHEET = "Supplementary data 1"
BENCHMARK_SHEET = "Supplementary data 2"
SCREEN_SHEET = "Supplementary data 6"
SHARED_SHEET = "Supplementary data 8"
#: ``screen_id`` of a record: the release's own name for the table it came from.
BENCHMARK_SCREEN_ID = "Supplementary data 2"
SCREEN_SCREEN_ID = "Supplementary data 6A"

STRAIN_HEADER = ("Strain_id", "###", "Plate_id", "Row", "Column", "Barcode", "Cassette")
BENCHMARK_HEADER = ("strain", "condition", "cond", "log2fc", "compound", "category")
SCREEN_HEADER = (
    "sub_lib",
    "bc_id",
    "strain",
    "Fitness value",
    "compound",
    "comp_id",
    "cluster",
)
SHARED_HEADER = ("compound", "n_pos", "n_neg", "n_total")

#: Rows the release carries, counted from the workbook (never from the paper's prose).
BENCHMARK_ROWS_RELEASED = 19432
SCREEN_ROWS_RELEASED = 182142
RECORDS_RELEASED = BENCHMARK_ROWS_RELEASED + SCREEN_ROWS_RELEASED
#: Records the loader stores, per sheet, measured on the release with ``account``.
BENCHMARK_ROWS_STORED = 424
SCREEN_ROWS_STORED = 61638
EXPECTED_RECORDS = BENCHMARK_ROWS_STORED + SCREEN_ROWS_STORED  # 62,062

#: The one Supplementary data 2 condition whose environment the paper states in full.
BENCHMARK_UNSUPPLEMENTED = "ypd"
ASSAY_TEMPERATURE_C = 30.0
ASSAY_HOURS = 24.0
SCREEN_DOSE_UM = 100.0
KANMX_CASSETTE = "KanMx"
HPHMX_CASSETTE = "HphMx"
PANEL_PREFIX = "SACE_"

#: The classes an isolate genotype holds, built in ``torchcell.sequence.natural_isolate``.
#: Named here because the schema-impact closure of this loader is read from this file's
#: own imports: a change to any of them must re-stale this store.
GENOTYPE_CLASSES = (
    SequenceVariantPerturbation,
    NaturalGenePresencePerturbation,
    NaturalGeneAbsencePerturbation,
    DeletionPerturbation,
    NaturalLossOfFunctionPerturbation,
    NaturalIsolateDescriptor,
)

HoldOutRule = Literal[
    "dose_unit_not_stated",
    "compound_identity_not_released",
    "strain_not_in_supplementary_data_1",
    "strain_has_no_panel_genome",
]
CompoundRoute = Literal[
    "curated_table", "released_name", "piotrowski_structure", "held_out"
]


def _paper(
    value: object, quote: str, line: int, note: str | None = None
) -> SourcedValue:
    """A SourcedValue pinned to the mirrored ``paper.md`` (MinerU OCR), by line."""
    return SourcedValue(
        value=value,
        provenance=Provenance(
            source_uri=PAPER_MD,
            citation_key=CITATION_KEY,
            sha256=PAPER_MD_SHA256,
            page=f"paper.md line {line}",
        ),
        quote=quote,
        note=note,
    )


def _cell(
    value: object, quote: str, sheet: str, cell: str, note: str | None = None
) -> SourcedValue:
    """A SourcedValue on one cell of the released workbook."""
    return SourcedValue(
        value=value,
        provenance=Provenance(
            source_uri=XLSX_REL,
            citation_key=CITATION_KEY,
            sha256=XLSX_SHA256,
            page=f"sheet '{sheet}' cell {cell}",
        ),
        quote=quote,
        note=note,
    )


FITNESS_DEFINITION = _paper(
    "log2_ratio",
    "Fitness for strain under a compound was defined as the log<sub>2</sub> "
    "fold-change in relative abundance between the 24 h timepoint and the matched 0 h "
    "reference pool.",
    195,
)
RELATIVE_ABUNDANCE = _paper(
    "relative barcode abundance",
    "Barcode counts were used as measures of strain abundance and were normalized "
    "within each sample by the total number of mapped barcode reads to obtain relative "
    "abundances.",
    195,
)
ZERO_COUNTS_EXCLUDED = _paper(
    "zero-count measurements are not released",
    "Strain–compound measurements with zero counts at either timepoint were excluded "
    "prior to downstream analyses",
    195,
    note="the authors' own exclusion, upstream of the release: such a pair has no row",
)
COMPOUNDS_EXCLUDED = _paper(
    {"complete_growth_inhibition": 120, "failed_quality_control": 58},
    "Compounds were excluded if they caused complete growth inhibition at 24 h "
    "(n = 120) or failed data quality-control criteria (n = 58)",
    195,
    note="why Supplementary data 6A carries 455 of the 633 screened compounds",
)
POOL = _paper(
    495,
    "Equal volumes of independent saturated cultures of the 495 barcoded isolates were "
    "pooled after 48 h. This pooled cultured formed the initial 0 h timepoint.",
    181,
)
INOCULATION = _paper(
    "200 uL YPD with compound",
    "Initial pool was inoculated into 200 uL YPD media supplemented with compounds or "
    "YP-galactose/ glycerol (Supplementary data 2, 4)",
    181,
)
TEMPERATURE_AND_DURATION = _paper(
    {"temperature_c": ASSAY_TEMPERATURE_C, "duration_hours": ASSAY_HOURS},
    "The pooled cultures were propagated at $30^{\\circ}\\mathrm{C}$ and harvested at "
    "24 h timepoint for DNA extraction and sequencing.",
    181,
)
YPD_RECIPE = _paper(
    "YPD: yeast extract 1%, peptone 2%, dextrose 2%",
    "YPD (yeast extract 1%, peptone 2%, dextrose 2%)",
    173,
)
SCREEN_DOSE = _paper(
    SCREEN_DOSE_UM,
    "whereas our barcoded collection was screened at 100 μM",
    89,
    note="the one dose statement for the NPDepo screen; unit micromolar",
)
SCREEN_LIBRARY = _paper(
    633,
    "we deployed this highthroughput platform to screen a library of 633 naturally "
    "derived compounds from the RIKEN Natural Product Depository (NPDepo)",
    83,
)
STRUCTURES_IN_DATA_4 = _paper(
    "Supplementary data 4",
    "A full description of the compounds and their structures can be found in "
    "Supplementary data 4.",
    83,
    note="the sheet gives Well, Name, Formula and MW as cells and the structure as an "
    "embedded picture (631 EMF images); it carries no SMILES, InChI or other identifier",
)
SHARED_WITH_PIOTROWSKI = _paper(
    98,
    "In total, 98 compounds were shared between Piotrowski et al",
    89,
    note="Supplementary data 8 lists the 98 under their RIKEN NPDepo codes",
)
SHARED_COLUMN = _cell(
    "RIKEN NPDepo compound id",
    "Riken Ndepo compound ID",
    SHARED_SHEET,
    "L7",
    note="the workbook's own description of the Supplementary data 8 'compound' column",
)
BENCHMARK = _paper(
    {"conditions": 45, "compounds": 16},
    "we conducted a proof-of-concept experiment using the Bar-seq strategy across 45 "
    "conditions encompassing 16 compounds",
    43,
)
BENCHMARK_REPLICATES = _paper(
    "replicates exist; their number is not stated",
    "Fitness estimates were highly reproducible among replicates",
    45,
    note="the only statement that replicates exist; Supplementary data 2 releases one "
    "value per (strain, condition). The Fig. 2 legend (paper.md line 77) reads 'across "
    "the 16 conditions (n = 3 for each condition)' for panel C, which compares the "
    "variance of Bar-seq and colony-size phenotypes; Supplementary data 2 gives 2 or 3 "
    "levels for each of its 16 compound labels (45 conditions), so that n can be read "
    "as levels per compound as well as replicates, and n_samples stays a typed gap",
)
STRAINS_FROM_PANEL = _paper(
    "Peter 2018 1,011 collection",
    "The S. cerevisiae strains used in this study are described in Supplementary data "
    "1 as per 1,011 S. cerevisiae collection",
    173,
)
STRAIN_CODE = _cell(
    "Peter 2018 three-letter code",
    "The unique identifier of each\xa0S. cerevisiae\xa0isolate (strain ID, standardized "
    "3 letter code as per Peter et al. 2018). Each row corresponds to one strain.",
    "Supplementary data 7",
    "L6",
)
DISRUPTION_STRATEGY = _paper(
    "PCR-mediated gene disruption",
    "We generated a systematically barcoded collection of Saccharomyces cerevisiae "
    "natural isolates using a PCR-mediated gene disruption strategy",
    177,
)
HO_LOCUS = _paper(
    HO_SYSTEMATIC_NAME,
    "A barcode integration cassette was designed for targeted insertion at the neutral "
    "HO locus via homologous recombination.",
    177,
    note="HO is YDL227C; the paper names the locus by its gene symbol",
)
CASSETTE_MARKERS = _paper(
    ["KanMX", "HphMX"],
    "The construct contained a selectable marker, either KanMX or HphMX, conferring "
    "resistance to geneticin or hygromycin, respectively, flanked by unique "
    "20-nucleotide barcode sequences serving as molecular identifiers for individual "
    "strains.",
    177,
)
BARCODE_READ = _paper(
    "Sanger, forward barcode",
    "Barcode sequences were determined by Sanger sequencing of the forward barcode "
    "region.",
    177,
    note="Supplementary data 1 'Barcode' is that forward barcode",
)

SOURCED_VALUES: list[SourcedValue] = [
    FITNESS_DEFINITION,
    RELATIVE_ABUNDANCE,
    ZERO_COUNTS_EXCLUDED,
    COMPOUNDS_EXCLUDED,
    POOL,
    INOCULATION,
    TEMPERATURE_AND_DURATION,
    YPD_RECIPE,
    SCREEN_DOSE,
    SCREEN_LIBRARY,
    STRUCTURES_IN_DATA_4,
    SHARED_WITH_PIOTROWSKI,
    SHARED_COLUMN,
    BENCHMARK,
    BENCHMARK_REPLICATES,
    STRAINS_FROM_PANEL,
    STRAIN_CODE,
    DISRUPTION_STRATEGY,
    HO_LOCUS,
    CASSETTE_MARKERS,
    BARCODE_READ,
]

DUTTA_YPD: Media = restated(YPD_LIQUID, YPD_RECIPE, INOCULATION)

UNITS = (
    "log2 fold-change of the strain's relative barcode abundance (barcode reads over "
    "all mapped barcode reads of the sample) at 24 h over the matched 0 h pool; pooled "
    "competitive growth, so the value is relative to the pool"
)
REFERENCE_UNITS = "the same strain in the matched 0 h pool: log2 ratio 0 by definition"

_N_SAMPLES_NOTE = (
    "the release carries one value per (strain, condition); the paper states that "
    "replicates exist for the benchmarking experiment ('highly reproducible among "
    "replicates') without their number, and states none for the NPDepo screen"
)
_SE_NOTE = (
    "no dispersion, replicate value or read count is released for a (strain, "
    "condition); only the log2 fold-change"
)
_AEROBICITY_NOTE = (
    "200 uL pooled cultures 'propagated at 30 C'; the Methods state no shaking, "
    "aeration or oxygen regime"
)
_SOLVENT_NOTE = (
    "the paper states the screening dose only; no stock solvent or vehicle is given in "
    "the Methods or in Supplementary data 4"
)
_BARCODE_NOTE = (
    "Supplementary data 1 lists this strain twice ('Duplicate independent "
    "transformant (Either can be excluded)') with two barcodes, and the per-record "
    "sheets do not say which transformant was pooled"
)
HO_DESCRIPTION = (
    "Barcode cassette at the HO locus, made by 'a PCR-mediated gene disruption "
    "strategy' with 'targeted insertion at the neutral HO locus via homologous "
    "recombination' (Dutta 2026 Methods); the marker is the Supplementary data 1 "
    "'Cassette' cell"
)

#: A RIKEN NPDepo registry code (``NPD145``, ``FSL0530``, ``HRT-0077``,
#: ``NPL20198-01``): capitals, an optional hyphen, digits, an optional ``-NN`` suffix or
#: one trailing capital. A compound NAME (``SHIKONIN``, ``TANSHINONE I``,
#: ``(S)-(+)-CAMPTOTHECIN``) does not match.
_CODE_LABEL = re.compile(r"^[A-Z]{1,4}-?\d+(-\d+)?[A-Z]?$")


# --------------------------------------------------------------------------- #
# Reading the release
# --------------------------------------------------------------------------- #
class ReleaseShapeError(ValueError):
    """The workbook is not the pinned release (a sheet, header or cell type moved)."""


class BarcodedStrain(BaseModel):
    """One Supplementary data 1 row: a barcoded transformant, verbatim."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    strain: str
    plate: str
    row: int
    column: int
    barcode: str
    cassette: str


class BenchmarkRow(BaseModel):
    """One Supplementary data 2 row, verbatim."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    strain: str
    condition: str
    cond: str
    log2fc: float
    compound: str
    category: str


class ScreenRow(BaseModel):
    """One Supplementary data 6A row, verbatim."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    sub_lib: str
    bc_id: str
    strain: str
    fitness: float
    compound: str
    comp_id: str
    cluster: int


def iter_table(
    path: str | Path, sheet: str, header: Sequence[str]
) -> Iterator[tuple[Any, ...]]:
    """The rows under ``header`` in ``sheet``, each cut to the header's columns.

    The header is found by its first cell and must then match cell for cell; a row whose
    cells are all empty is skipped (the sheets carry a second, shorter table beside the
    first, so a row can be empty in these columns).
    """
    workbook = openpyxl.load_workbook(path, read_only=True, data_only=True)
    if sheet not in workbook.sheetnames:
        raise ReleaseShapeError(f"no sheet {sheet!r} in {path}")
    rows = workbook[sheet].iter_rows(values_only=True)
    start: int | None = None
    for cells in rows:
        if header[0] in cells:
            start = cells.index(header[0])
            found = tuple(cells[start : start + len(header)])
            if found != tuple(header):
                raise ReleaseShapeError(f"{sheet} header changed: {found!r}")
            break
    if start is None:
        raise ReleaseShapeError(f"no header {header[0]!r} in {sheet}")
    for cells in rows:
        cut = tuple(cells[start : start + len(header)])
        if any(c is not None for c in cut):
            yield cut
    workbook.close()


def _number(value: Any, what: str, strain: Any) -> float:
    """A released numeric cell as a float (a whole number reads back as an int)."""
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ReleaseShapeError(f"non-numeric {what} {value!r} for {strain!r}")
    return float(value)


def read_strains(path: str | Path) -> dict[str, list[BarcodedStrain]]:
    """Supplementary data 1 as ``{released strain id: its rows}`` (three ids have two)."""
    strains: dict[str, list[BarcodedStrain]] = {}
    for sid, _, plate, row, column, barcode, cassette in iter_table(
        path, STRAIN_SHEET, STRAIN_HEADER
    ):
        if cassette not in (KANMX_CASSETTE, HPHMX_CASSETTE):
            raise ReleaseShapeError(f"unknown cassette {cassette!r} for {sid!r}")
        strains.setdefault(str(sid), []).append(
            BarcodedStrain(
                strain=str(sid),
                plate=str(plate),
                row=int(row),
                column=int(column),
                barcode=str(barcode),
                cassette=str(cassette),
            )
        )
    return strains


def read_benchmark(path: str | Path) -> list[BenchmarkRow]:
    """Every Supplementary data 2 row, in sheet order."""
    out: list[BenchmarkRow] = []
    for strain, condition, cond, log2fc, compound, category in iter_table(
        path, BENCHMARK_SHEET, BENCHMARK_HEADER
    ):
        out.append(
            BenchmarkRow(
                strain=str(strain),
                condition=str(condition),
                cond=str(cond),
                log2fc=_number(log2fc, "log2fc", strain),
                compound=str(compound),
                category=str(category),
            )
        )
    return out


def read_screen(path: str | Path) -> list[ScreenRow]:
    """Every Supplementary data 6A row, in sheet order."""
    out: list[ScreenRow] = []
    for sub_lib, bc_id, strain, fitness, compound, comp_id, cluster in iter_table(
        path, SCREEN_SHEET, SCREEN_HEADER
    ):
        out.append(
            ScreenRow(
                sub_lib=str(sub_lib),
                bc_id=str(bc_id),
                strain=str(strain),
                fitness=_number(fitness, "fitness", strain),
                compound=str(compound),
                comp_id=str(comp_id),
                cluster=int(cluster),
            )
        )
    return out


def read_shared_compounds(path: str | Path) -> frozenset[str]:
    """The Supplementary data 8 codes: the compounds the paper shares with Piotrowski."""
    return frozenset(
        str(cells[0]) for cells in iter_table(path, SHARED_SHEET, SHARED_HEADER)
    )


class ReleasedStructure(BaseModel):
    """The structure strings Piotrowski 2017 Data Set 4 releases for one NPDepo code."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    label: str
    smiles: str | None
    inchi: str | None
    condition_ids: tuple[str, ...]


def read_piotrowski_structures(path: str | Path) -> dict[str, ReleasedStructure]:
    """``{Data Set 4 Name: its released structure}`` for every Name that has one.

    A Name released as several conditions must carry one structure across them; two
    different structures under one code would make the code ambiguous, which raises.
    """
    by_label: dict[str, list[piotrowski2017.ConditionRow]] = {}
    for row in piotrowski2017.read_conditions(path).values():
        if row.smiles is not None or row.inchi is not None:
            by_label.setdefault(row.name, []).append(row)
    out: dict[str, ReleasedStructure] = {}
    for label, rows in by_label.items():
        strings = {(r.smiles, r.inchi) for r in rows}
        if len(strings) != 1:
            raise ReleaseShapeError(
                f"Piotrowski Data Set 4 gives {label!r} {len(strings)} structures"
            )
        smiles, inchi = next(iter(strings))
        out[label] = ReleasedStructure(
            label=label,
            smiles=smiles,
            inchi=inchi,
            condition_ids=tuple(sorted(r.condition_id for r in rows)),
        )
    return out


# --------------------------------------------------------------------------- #
# Identity: compounds and strains
# --------------------------------------------------------------------------- #
def is_code_label(label: str) -> bool:
    """Whether a released compound label is a registry code rather than a name."""
    return _CODE_LABEL.match(label) is not None


def compound_route(
    label: str, structures: Mapping[str, ReleasedStructure]
) -> CompoundRoute:
    """How a Supplementary data 6A compound label gets its identity (module docstring)."""
    if resolve_compound_identity(name=label).curated:
        return "curated_table"
    if not is_code_label(label):
        return "released_name"
    if label in structures:
        return "piotrowski_structure"
    return "held_out"


def screen_compound(
    label: str, structures: Mapping[str, ReleasedStructure]
) -> Compound:
    """The ``Compound`` of a stored screen label, by its route."""
    route = compound_route(label, structures)
    if route == "held_out":
        raise ValueError(f"{label!r} has no released identity and is held out")
    if route == "piotrowski_structure":
        released = structures[label]
        return resolved_compound(
            label, smiles=released.smiles, inchi=released.inchi, derive_from_inchi=True
        )
    return resolved_compound(label)


def panel_code(strain: str, panel: frozenset[str] | set[str]) -> str | None:
    """The 1,011-genome panel code of a released strain id, or ``None`` if outside it.

    The release writes three-letter codes; the genome files index 93 isolates with a
    ``SACE_`` prefix (``natural_isolate.isolate_and_symbol``), so the released code is
    read as written and then under that spelling.
    """
    if strain in panel:
        return strain
    if PANEL_PREFIX + strain in panel:
        return PANEL_PREFIX + strain
    return None


def ho_perturbation(
    rows: Sequence[BarcodedStrain], isolate: str
) -> BarcodedKanMxDeletionPerturbation | MarkerDeletionPerturbation:
    """The barcode cassette at HO of one released strain, from its strain-table rows.

    ``isolate`` is the strain's panel code: ``Genotype`` requires every ``strain_id`` on
    a natural isolate's perturbations to be that isolate's own code, so the HphMx leaf
    carries it (``SACE_YAA`` for the released ``YAA``).
    """
    cassettes = {r.cassette for r in rows}
    if len(cassettes) != 1:
        raise ReleaseShapeError(
            f"{rows[0].strain!r} has {len(cassettes)} cassettes in Supplementary data 1"
        )
    first = rows[0]
    if first.cassette == HPHMX_CASSETTE:
        return MarkerDeletionPerturbation(
            systematic_gene_name=HO_SYSTEMATIC_NAME,
            perturbed_gene_name="HO",
            description=HO_DESCRIPTION,
            marker=HPHMX_CASSETTE,
            strain_id=isolate,
        )
    if len(rows) > 1:
        return BarcodedKanMxDeletionPerturbation(
            systematic_gene_name=HO_SYSTEMATIC_NAME,
            perturbed_gene_name="HO",
            description=HO_DESCRIPTION,
            cassette=KANMX_CASSETTE,
            barcode=None,
            construction=StrainConstruction(strain_accession=first.strain),
            provenance_gaps=[
                ProvenanceGap(
                    field="barcode",
                    reason=ProvenanceGapReason.not_reported_by_primary,
                    note=_BARCODE_NOTE,
                )
            ],
        )
    return BarcodedKanMxDeletionPerturbation(
        systematic_gene_name=HO_SYSTEMATIC_NAME,
        perturbed_gene_name="HO",
        description=HO_DESCRIPTION,
        cassette=KANMX_CASSETTE,
        barcode=first.barcode,
        construction=StrainConstruction(
            strain_accession=first.strain,
            plate=first.plate,
            well=f"Row {first.row}, Column {first.column}",
        ),
    )


def barcoded_genotype(isolate: Genotype, rows: Sequence[BarcodedStrain]) -> Genotype:
    """The isolate's genotype plus the barcode cassette at HO."""
    code = rows[0].strain
    if isolate.natural_isolate is not None:
        code = isolate.natural_isolate.isolate
    return Genotype(
        perturbations=[*isolate.perturbations, ho_perturbation(rows, code)],
        natural_isolate=isolate.natural_isolate,
    )


# --------------------------------------------------------------------------- #
# Accounting: every released row is stored or held out under one rule
# --------------------------------------------------------------------------- #
class Release(BaseModel):
    """The four tables the loader reads, plus the Piotrowski structures."""

    model_config = ConfigDict(extra="forbid")

    strains: dict[str, list[BarcodedStrain]]
    benchmark: list[BenchmarkRow]
    screen: list[ScreenRow]
    shared: frozenset[str]
    structures: dict[str, ReleasedStructure]


def read_release(xlsx: str | Path, piotrowski_conditions: str | Path) -> Release:
    """Read the workbook and the Piotrowski structure table."""
    return Release(
        strains=read_strains(xlsx),
        benchmark=read_benchmark(xlsx),
        screen=read_screen(xlsx),
        shared=read_shared_compounds(xlsx),
        structures=read_piotrowski_structures(piotrowski_conditions),
    )


def strain_rule(
    strain: str, release: Release, panel: frozenset[str] | set[str]
) -> HoldOutRule | None:
    """The rule that holds a strain out, or ``None`` when its genotype can be built."""
    if strain not in release.strains:
        return "strain_not_in_supplementary_data_1"
    if panel_code(strain, panel) is None:
        return "strain_has_no_panel_genome"
    return None


def benchmark_rule(
    row: BenchmarkRow, release: Release, panel: frozenset[str] | set[str]
) -> HoldOutRule | None:
    """The first rule that holds a Supplementary data 2 row out, or ``None``."""
    if row.condition != BENCHMARK_UNSUPPLEMENTED:
        return "dose_unit_not_stated"
    return strain_rule(row.strain, release, panel)


def screen_rule(
    row: ScreenRow,
    routes: Mapping[str, CompoundRoute],
    release: Release,
    panel: frozenset[str] | set[str],
) -> HoldOutRule | None:
    """The first rule that holds a Supplementary data 6A row out, or ``None``."""
    if routes[row.compound] == "held_out":
        return "compound_identity_not_released"
    return strain_rule(row.strain, release, panel)


class SheetLedger(BaseModel):
    """One sheet's rows: released, stored, and held out by rule."""

    model_config = ConfigDict(extra="forbid")

    sheet: str
    rows_released: int
    rows_stored: int
    held_out: dict[str, int]

    @model_validator(mode="after")
    def _accounted(self) -> SheetLedger:
        if self.rows_stored + sum(self.held_out.values()) != self.rows_released:
            raise ValueError(f"{self.sheet}: stored + held out must equal released")
        return self


class CompoundLedger(BaseModel):
    """One Supplementary data 6A compound: its release metadata, route and rows."""

    model_config = ConfigDict(extra="forbid")

    compound: str
    comp_id: str
    sub_lib: str
    cluster: int
    route: CompoundRoute
    in_supplementary_data_8: bool
    piotrowski_condition_ids: list[str]
    rows_released: int
    rows_stored: int


class ConditionLedger(BaseModel):
    """One Supplementary data 2 condition: its labels and rows."""

    model_config = ConfigDict(extra="forbid")

    condition: str
    cond: str
    compound: str
    rows_released: int
    rows_stored: int


class ReleaseLedger(BaseModel):
    """Every released row, accounted for (``preprocess/release_ledger.json``)."""

    model_config = ConfigDict(extra="forbid")

    xlsx_sha256: str
    piotrowski_conditions_sha256: str
    benchmark: SheetLedger
    screen: SheetLedger
    records_released: int
    records_stored: int
    compound_routes: dict[str, int]
    compounds: list[CompoundLedger]
    conditions: list[ConditionLedger]
    strains_held_out: dict[str, list[str]]

    @model_validator(mode="after")
    def _totals(self) -> ReleaseLedger:
        if self.records_released != (
            self.benchmark.rows_released + self.screen.rows_released
        ):
            raise ValueError("records_released must be the sum of the two sheets")
        if self.records_stored != self.benchmark.rows_stored + self.screen.rows_stored:
            raise ValueError("records_stored must be the sum of the two sheets")
        return self


def account(release: Release, panel: frozenset[str] | set[str]) -> ReleaseLedger:
    """Apply the hold-out rules to every released row and count the outcome."""
    routes = {
        c: compound_route(c, release.structures)
        for c in sorted({r.compound for r in release.screen})
    }
    bench_rules = [benchmark_rule(r, release, panel) for r in release.benchmark]
    screen_rules = [screen_rule(r, routes, release, panel) for r in release.screen]
    held_strains: dict[str, set[str]] = {}
    for strain, rule in [
        *((r.strain, x) for r, x in zip(release.benchmark, bench_rules, strict=True)),
        *((s.strain, x) for s, x in zip(release.screen, screen_rules, strict=True)),
    ]:
        if rule in ("strain_not_in_supplementary_data_1", "strain_has_no_panel_genome"):
            held_strains.setdefault(rule, set()).add(strain)

    released_c = Counter(r.compound for r in release.screen)
    stored_c = Counter(
        r.compound
        for r, x in zip(release.screen, screen_rules, strict=True)
        if x is None
    )
    meta: dict[str, ScreenRow] = {}
    for row in release.screen:
        held = meta.setdefault(row.compound, row)
        if (held.comp_id, held.sub_lib, held.cluster) != (
            row.comp_id,
            row.sub_lib,
            row.cluster,
        ):
            raise ReleaseShapeError(f"{row.compound!r} has two comp_id/sub_lib/cluster")
    compounds = [
        CompoundLedger(
            compound=c,
            comp_id=meta[c].comp_id,
            sub_lib=meta[c].sub_lib,
            cluster=meta[c].cluster,
            route=routes[c],
            in_supplementary_data_8=c in release.shared,
            piotrowski_condition_ids=list(release.structures[c].condition_ids)
            if c in release.structures
            else [],
            rows_released=released_c[c],
            rows_stored=stored_c[c],
        )
        for c in sorted(routes)
    ]
    released_k = Counter((r.condition, r.cond, r.compound) for r in release.benchmark)
    stored_k = Counter(
        (r.condition, r.cond, r.compound)
        for r, x in zip(release.benchmark, bench_rules, strict=True)
        if x is None
    )
    conditions = [
        ConditionLedger(
            condition=k[0],
            cond=k[1],
            compound=k[2],
            rows_released=n,
            rows_stored=stored_k[k],
        )
        for k, n in sorted(released_k.items())
    ]

    def sheet(name: str, rules: Sequence[HoldOutRule | None]) -> SheetLedger:
        return SheetLedger(
            sheet=name,
            rows_released=len(rules),
            rows_stored=sum(x is None for x in rules),
            held_out=dict(sorted(Counter(x for x in rules if x is not None).items())),
        )

    bench = sheet(BENCHMARK_SCREEN_ID, bench_rules)
    screen = sheet(SCREEN_SCREEN_ID, screen_rules)
    return ReleaseLedger(
        xlsx_sha256=XLSX_SHA256,
        piotrowski_conditions_sha256=PIOTROWSKI_CONDITIONS_SHA256,
        benchmark=bench,
        screen=screen,
        records_released=bench.rows_released + screen.rows_released,
        records_stored=bench.rows_stored + screen.rows_stored,
        compound_routes=dict(sorted(Counter(routes.values()).items())),
        compounds=compounds,
        conditions=conditions,
        strains_held_out={k: sorted(v) for k, v in sorted(held_strains.items())},
    )


# --------------------------------------------------------------------------- #
# Record parts
# --------------------------------------------------------------------------- #
def _aerobicity_gap() -> ProvenanceGap:
    return ProvenanceGap(
        field="aerobicity",
        reason=ProvenanceGapReason.not_reported_by_primary,
        note=_AEROBICITY_NOTE,
    )


def assay_environment(compound: Compound | None) -> Environment:
    """The 24 h pooled culture: YPD at 30 C, with the screen compound at 100 uM if any."""
    perturbations: list[EnvironmentPerturbationType] = []
    if compound is not None:
        perturbations.append(
            SmallMoleculePerturbation(
                compound=compound,
                concentration=Concentration(
                    value=SCREEN_DOSE_UM,
                    unit=ConcentrationUnit.micromolar,
                    basis=DoseBasis.fixed,
                ),
                provenance_gaps=[
                    ProvenanceGap(
                        field="solvent",
                        reason=ProvenanceGapReason.not_reported_by_primary,
                        note=_SOLVENT_NOTE,
                    )
                ],
            )
        )
    return Environment(
        media=DUTTA_YPD,
        temperature=Temperature(value=ASSAY_TEMPERATURE_C),
        perturbations=perturbations,
        aerobicity=None,
        duration_hours=ASSAY_HOURS,
        provenance_gaps=[_aerobicity_gap()],
    )


def reference_environment() -> Environment:
    """The matched 0 h pool: the inoculum in YPD at the start of the assay."""
    return Environment(
        media=DUTTA_YPD,
        temperature=Temperature(value=ASSAY_TEMPERATURE_C),
        aerobicity=None,
        duration_hours=0.0,
        provenance_gaps=[_aerobicity_gap()],
    )


def fitness_phenotype(value: float, screen_id: str) -> EnvironmentResponsePhenotype:
    """One released log2 fold-change."""
    return EnvironmentResponsePhenotype(
        measurement_type=MeasurementType.log2_ratio,
        assay_type=AssayType.pooled_competitive_growth_barcode,
        environment_response=value,
        units=UNITS,
        screen_id=screen_id,
        provenance_gaps=[
            ProvenanceGap(
                field="n_samples",
                reason=ProvenanceGapReason.not_reported_by_primary,
                note=_N_SAMPLES_NOTE,
            ),
            ProvenanceGap(
                field="environment_response_se",
                reason=ProvenanceGapReason.not_reported_by_primary,
                note=_SE_NOTE,
            ),
        ],
    )


def shared_reference(dataset_name: str) -> EnvironmentResponseExperimentReference:
    """The one reference: S288C coordinates, the 0 h pool, log2 ratio 0."""
    return EnvironmentResponseExperimentReference(
        dataset_name=dataset_name,
        genome_reference=ReferenceGenome(
            species="Saccharomyces cerevisiae",
            strain="S288C",
            assembly_set=SGD_S288C_R64,
            assembly_accession=SGD_S288C_R64_GENBANK_ACCESSION,
        ),
        environment_reference=reference_environment(),
        phenotype_reference=EnvironmentResponsePhenotype(
            measurement_type=MeasurementType.log2_ratio,
            assay_type=AssayType.pooled_competitive_growth_barcode,
            environment_response=0.0,
            units=REFERENCE_UNITS,
        ),
    )


def publication() -> Publication:
    """The Nature Communications paper."""
    return Publication(doi=PAPER_DOI, doi_url=f"https://doi.org/{PAPER_DOI}")


# --------------------------------------------------------------------------- #
# Raw mirror
# --------------------------------------------------------------------------- #
def _data_root() -> str:
    from dotenv import load_dotenv

    load_dotenv()
    return os.environ["DATA_ROOT"]


def raw_mirror_dir(data_root: str | None = None) -> Path:
    """``$DATA_ROOT/torchcell-raw/duttaPopulationscaleChemicalResponse2026``."""
    return Path(data_root or _data_root()) / RAW_DIR_REL


def piotrowski_mirror_dir(data_root: str | None = None) -> Path:
    """The Piotrowski 2017 raw mirror, where Supplementary Data Set 4 lives."""
    return Path(data_root or _data_root()) / piotrowski2017.RAW_DIR_REL


def manifest_sha256(mirror: Path, relpath: str) -> str:
    """The sha256 a raw mirror's ``manifest.json`` records for one of its files."""
    manifest = Manifest.model_validate_json((mirror / "manifest.json").read_text())
    for record in manifest.files:
        if record.path == relpath:
            return record.sha256
    raise KeyError(f"{relpath} is not in the raw-mirror manifest of {mirror}")


# --------------------------------------------------------------------------- #
# Dataset
# --------------------------------------------------------------------------- #
@register_dataset
class IsolateBarseqDutta2026Dataset(ExperimentDataset):
    """Dutta 2026: one record per stored (barcoded isolate, condition) row."""

    organism = Organism.scerevisiae

    def __init__(
        self,
        root: str = "data/torchcell/isolate_barseq_dutta2026",
        io_workers: int = 0,
        transform: Any | None = None,
        pre_transform: Any | None = None,
        **kwargs: Any,
    ) -> None:
        """Build or load the store under ``root``."""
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
        """The workbook, the Piotrowski structure table and the six genomes-tier files."""
        return [XLSX_NAME, PIOTROWSKI_CONDITIONS_NAME, *GENOTYPE_FILES]

    def download(self) -> None:
        """Link the two workbooks and the genomes-tier files, each sha256-verified.

        Each workbook is checked against its module pin, and its raw-mirror manifest
        must record that same digest (``ManifestPinMismatchError`` otherwise).
        """
        data_root = _data_root()
        mirror = raw_mirror_dir(data_root)
        check_manifest_pin(XLSX_REL, manifest_sha256(mirror, XLSX_REL), XLSX_SHA256)
        other = piotrowski_mirror_dir(data_root)
        check_manifest_pin(
            PIOTROWSKI_CONDITIONS_REL,
            manifest_sha256(other, PIOTROWSKI_CONDITIONS_REL),
            PIOTROWSKI_CONDITIONS_SHA256,
        )
        os.makedirs(self.raw_dir, exist_ok=True)
        link_verified(mirror / XLSX_REL, osp.join(self.raw_dir, XLSX_NAME), XLSX_SHA256)
        link_verified(
            other / PIOTROWSKI_CONDITIONS_REL,
            osp.join(self.raw_dir, PIOTROWSKI_CONDITIONS_NAME),
            PIOTROWSKI_CONDITIONS_SHA256,
        )
        link_genotype_files(self.raw_dir, data_root)
        log.info("Dutta 2026 raw files linked into %s (sha256 verified)", self.raw_dir)

    # ---- build ---------------------------------------------------------------
    @post_process
    def process(self) -> None:
        """Build the stored rows strain-major, interning each strain's genotype."""
        data_root = _data_root()
        peter = load_genome_manifest(PETER2018_1011, data_root)
        verify_raw_files(
            self.raw_dir,
            {
                XLSX_NAME: XLSX_SHA256,
                PIOTROWSKI_CONDITIONS_NAME: PIOTROWSKI_CONDITIONS_SHA256,
                **{name: peter.record(name).sha256 for name in GENOTYPE_FILES},
            },
        )
        os.makedirs(self.preprocess_dir, exist_ok=True)
        release = read_release(
            osp.join(self.raw_dir, XLSX_NAME),
            osp.join(self.raw_dir, PIOTROWSKI_CONDITIONS_NAME),
        )
        panel = panel_isolates(self.raw_dir)
        ledger = account(release, panel)
        expected = (
            (ledger.benchmark.rows_released, BENCHMARK_ROWS_RELEASED),
            (ledger.screen.rows_released, SCREEN_ROWS_RELEASED),
            (ledger.benchmark.rows_stored, BENCHMARK_ROWS_STORED),
            (ledger.screen.rows_stored, SCREEN_ROWS_STORED),
        )
        if any(measured != pinned for measured, pinned in expected):
            raise ValueError(f"release counts moved (measured, pinned): {expected}")

        routes = {c.compound: c.route for c in ledger.compounds}
        rows_of: dict[str, list[tuple[str, str | None, float]]] = {}
        for bench in release.benchmark:
            if benchmark_rule(bench, release, panel) is None:
                rows_of.setdefault(bench.strain, []).append(
                    (BENCHMARK_SCREEN_ID, None, bench.log2fc)
                )
        for row in release.screen:
            if screen_rule(row, routes, release, panel) is None:
                rows_of.setdefault(row.strain, []).append(
                    (SCREEN_SCREEN_ID, row.compound, row.fitness)
                )
        strains = sorted(rows_of)
        codes = {s: panel_code(s, panel) or "" for s in strains}
        genotypes = NaturalIsolateGenotypes(
            self.raw_dir, self.preprocess_dir, codes.values(), data_root
        )
        environments: dict[str | None, Environment] = {None: assay_environment(None)}
        for compound, route in sorted(routes.items()):
            if route != "held_out":
                environments[compound] = assay_environment(
                    screen_compound(compound, release.structures)
                )
        reference = shared_reference(self.name)
        pub = publication()

        env, interned_env = self._open_write_lmdb(osp.join(self.processed_dir, "lmdb"))
        idx = 0
        gene_names: set[str] = set()
        with env.begin(write=True) as txn, interned_env.begin(write=True) as itxn:
            for strain in tqdm(strains, desc="strains"):
                genotype = barcoded_genotype(
                    genotypes.genotype(codes[strain]), release.strains[strain]
                )
                gene_names.update(genotype.systematic_gene_names)
                pointer = self._intern_genotype(genotype, strain, itxn)
                for screen_id, label, value in rows_of[strain]:
                    experiment = EnvironmentResponseExperiment(
                        dataset_name=self.name,
                        genotype=genotype,
                        environment=environments[label],
                        phenotype=fitness_phenotype(value, screen_id),
                    )
                    txn.put(
                        f"{idx}".encode(),
                        self._record_bytes(experiment, pointer, reference, pub, itxn),
                    )
                    idx += 1
        env.close()
        interned_env.close()
        if idx != ledger.records_stored:
            raise ValueError(f"wrote {idx} records, expected {ledger.records_stored}")
        self._gene_names = gene_names
        with open(osp.join(self.preprocess_dir, "release_ledger.json"), "w") as handle:
            handle.write(ledger.model_dump_json(indent=2))
        with open(osp.join(self.preprocess_dir, "strains.json"), "w") as handle:
            json.dump(
                {
                    s: {
                        "panel_code": codes[s],
                        "rows": [r.model_dump() for r in release.strains[s]],
                    }
                    for s in strains
                },
                handle,
                indent=2,
            )
        pd.DataFrame(
            {"strain_id": strains, "panel_code": [codes[s] for s in strains]}
        ).to_csv(osp.join(self.preprocess_dir, "data.csv"), index=False)
        log.info("Wrote %d Dutta 2026 records over %d strains", idx, len(strains))

    @staticmethod
    def _intern_genotype(genotype: Genotype, strain: str, itxn: Any) -> dict[str, str]:
        """Intern one strain's genotype once; return the pointer its records carry.

        The digest and stored bytes are exactly what ``_maybe_intern`` would write
        (sha256 of the canonical JSON, the python-mode dump pickled), computed once per
        strain instead of once per record.
        """
        digest = compute_sha256_hash(canonical_json(genotype))
        if itxn.get(digest.encode()) is None:
            itxn.put(digest.encode(), pickle.dumps(genotype.model_dump()))
        return {"$ref": digest, "name": strain}

    def _record_bytes(
        self,
        experiment: EnvironmentResponseExperiment,
        genotype_pointer: dict[str, str],
        reference: ExperimentReference,
        publication: Publication,
        itxn: Any,
    ) -> bytes:
        """Serialize one record with the genotype pointer and the interned constants."""
        exp = experiment.model_dump(exclude={"genotype"})
        exp["genotype"] = dict(genotype_pointer)
        rec: dict[str, Any] = {
            "experiment": exp,
            "reference": reference.model_dump(),
            "publication": publication.model_dump(),
        }
        self._maybe_intern(
            rec["experiment"],
            "environment",
            experiment.environment,
            experiment.environment.media.name,
            itxn,
        )
        self._maybe_intern(rec, "reference", reference, reference.dataset_name, itxn)
        self._maybe_intern(rec, "publication", publication, PAPER_DOI, itxn)
        return pickle.dumps(rec)

    # ---- gene set --------------------------------------------------------------
    def compute_gene_set(self) -> GeneSet:
        """Systematic names over the interned genotypes, one read per strain."""
        names: set[str] | None = getattr(self, "_gene_names", None)
        if names is None:
            names = set()
            self._load_interned()
            interned = self._interned or {}
            seen: set[str] = set()
            env = lmdb.open(
                osp.join(self.processed_dir, "lmdb"), readonly=True, lock=False
            )
            with env.begin() as txn:
                for _, value in txn.cursor():
                    ref = pickle.loads(value)["experiment"]["genotype"]["$ref"]
                    if ref in seen:
                        continue
                    seen.add(ref)
                    names.update(self.extract_systematic_gene_names(interned[ref]))
            env.close()
        return GeneSet(names)

    def preprocess_raw(
        self, df: pd.DataFrame, preprocess: dict[str, Any] | None = None
    ) -> pd.DataFrame:
        """Preprocessing happens inside process() for this dataset."""
        return df

    def create_experiment(self) -> None:
        """Records are assembled inside process()."""
        raise NotImplementedError(
            "IsolateBarseqDutta2026Dataset builds its records in process()"
        )


# --------------------------------------------------------------------------- #
# Verification (the gate ``build_dataset_lmdb --verify`` and ``run_natural_isolate`` run)
# --------------------------------------------------------------------------- #
#: The share of distinct sequence-variant genes that are current S288C genes, reported
#: with its statistic and never a gate (Peter 2018's gene files predate R64-4-1).
MIN_VARIANT_GENE_CONTAINMENT = 0.9

#: One stored or released row as the verifier compares it: panel code, ``screen_id``,
#: the environment's JSON and the value.
RowKey = tuple[str, str, str, float]


def _result(
    level: Level, name: str, passed: bool, message: str, **details: Any
) -> LevelResult:
    return LevelResult(
        level=level, name=name, passed=passed, message=message, details=details
    )


def released_rows(
    release: Release, ledger: ReleaseLedger, panel: frozenset[str] | set[str]
) -> tuple[Counter[RowKey], dict[str, str]]:
    """The rows the hold-out rules admit, as a multiset, and panel code -> released id.

    Read from the release with the same rules and the same environment builders the
    build uses, and not from the store, so a record the build dropped, repeated or
    altered shows as a difference.
    """
    routes = {c.compound: c.route for c in ledger.compounds}
    unsupplemented = assay_environment(None).model_dump_json()
    environments = {
        compound: assay_environment(
            screen_compound(compound, release.structures)
        ).model_dump_json()
        for compound, route in routes.items()
        if route != "held_out"
    }
    rows: Counter[RowKey] = Counter()
    released_id: dict[str, str] = {}
    for bench in release.benchmark:
        if benchmark_rule(bench, release, panel) is None:
            code = panel_code(bench.strain, panel) or ""
            released_id[code] = bench.strain
            rows[(code, BENCHMARK_SCREEN_ID, unsupplemented, bench.log2fc)] += 1
    for row in release.screen:
        if screen_rule(row, routes, release, panel) is None:
            code = panel_code(row.strain, panel) or ""
            released_id[code] = row.strain
            rows[(code, SCREEN_SCREEN_ID, environments[row.compound], row.fitness)] += 1
    return rows, released_id


def verify_build(
    dataset_root: str, *, data_root: str | None = None
) -> VerificationReport:
    """L0-L4 for the Dutta 2026 store under ``dataset_root``.

    - L0 ``structural``: every record validates as its experiment, reference and
      publication class; a genotype shared by a strain's records is validated once.
    - L1 ``count`` (stored records equal the rows the hold-out rules admit),
      ``release_accounting`` (the four per-sheet counts re-measured on the workbook
      equal the module's), ``isolates_in_peter_panel``.
    - L2 ``released_value_fidelity`` (the stored (strain, sheet, environment, value)
      rows are the admitted released rows as a multiset, so each stored number is its
      released cell and nothing is repeated or missing), ``finite_values``,
      ``ho_cassette_matches_supplementary_data_1`` (each genotype holds exactly the
      cassette its strain-table rows state).
    - L3 ``measurement_type_consistent``, ``reference_zero`` (the 0 h pool, log2 ratio
      0), ``sourced_quotes_are_verbatim``, and the shared gap, compound and media rules.
    - The four isolate-genotype rules every natural-isolate store shares
      (``natural_isolate_genotype.IsolateGenotypeAudit``), on each genotype with its
      cassette set aside: the rest must equal the isolate's re-derivation.
    - L4 ``s288c_gene_containment``: the share of sequence-variant genes that are
      current S288C genes, a finding and never a gate.
    """
    from torchcell.verification.common import SharedRecordRules
    from torchcell.verification.natural_isolate_genotype import IsolateGenotypeAudit
    from torchcell.verification.runners import _sgd_gene_set, stream_records
    from torchcell.verification.sourced import audit_sourced_value

    data_root = data_root or _data_root()
    raw_dir = osp.join(dataset_root, "raw")
    release = read_release(
        osp.join(raw_dir, XLSX_NAME), osp.join(raw_dir, PIOTROWSKI_CONDITIONS_NAME)
    )
    panel = panel_isolates(raw_dir)
    ledger = account(release, panel)
    expected, released_id = released_rows(release, ledger, panel)
    report = VerificationReport(
        dataset_name=osp.basename(osp.normpath(dataset_root)),
        provenance=Provenance(
            source_uri=f"$DATA_ROOT/{RAW_DIR_REL}/{XLSX_REL}",
            citation_key=CITATION_KEY,
            sha256=XLSX_SHA256,
            method="Supplementary data 2 and 6A of the Supplementary data workbook (raw "
            "mirror); genotype per isolate from Peter 2018's gene-keyed stores in the "
            "genomes tier plus the Supplementary data 1 cassette at HO",
            page="Nat Commun (doi:10.1038/s41467-026-73532-z), Supplementary data 1-12",
        ),
    )
    library_root = osp.join(data_root, "torchcell-library")
    audit = IsolateGenotypeAudit(
        NaturalIsolateGenotypes(
            raw_dir,
            osp.join(dataset_root, "preprocess"),
            sorted(released_id),
            data_root,
        ),
        library_root,
    )
    shared = SharedRecordRules()
    validated: dict[int, Any] = {}
    isolate_of: dict[int, str | None] = {}
    environment_json: dict[int, str] = {}
    stored: Counter[RowKey] = Counter()
    variant_genes: set[str] = set()
    l0_failures: list[dict[str, Any]] = []
    off_panel: list[str] = []
    bad_cassette: list[str] = []
    bad_values: list[dict[str, Any]] = []
    bad_reference: list[int] = []
    measurement_types: set[str] = set()
    zero_reference = reference_environment().model_dump()
    n = 0
    for record in stream_records(dataset_root):
        n += 1
        experiment = record["experiment"]
        genotype = experiment["genotype"]
        gid = id(genotype)
        first_of_strain = gid not in validated
        if first_of_strain:
            validated[gid] = Genotype.model_validate(genotype)
            isolate = genotype_isolate(genotype)
            isolate_of[gid] = isolate
            perturbations = genotype["perturbations"]
            rows = release.strains.get(released_id.get(str(isolate), ""), [])
            cassette = (
                ho_perturbation(rows, str(isolate)).model_dump() if rows else None
            )
            rest = [p for p in perturbations if p != cassette]
            if cassette is None or len(rest) != len(perturbations) - 1:
                bad_cassette.append(str(isolate))
            audit.add({**genotype, "perturbations": rest})
            variant_genes.update(
                p["systematic_gene_name"]
                for p in rest
                if p["perturbation_type"] == "sequence_variant"
            )
        try:
            EnvironmentResponseExperiment.model_validate(
                {**experiment, "genotype": validated[gid]}
            )
            reference = record["reference"]
            if id(reference) not in validated:
                validated[id(reference)] = (
                    EnvironmentResponseExperimentReference.model_validate(reference)
                )
            Publication.model_validate(record["publication"])
        except (ValueError, TypeError) as err:
            l0_failures.append({"index": n - 1, "error": str(err)[:300]})
        shared.add(
            record
            if first_of_strain
            else {
                **record,
                "experiment": {**experiment, "genotype": {"perturbations": []}},
            }
        )
        strain = isolate_of[gid]
        if strain is None or strain not in panel:
            off_panel.append(str(strain))
        environment = experiment["environment"]
        eid = id(environment)
        if eid not in environment_json:
            environment_json[eid] = Environment.model_validate(
                environment
            ).model_dump_json()
        phenotype = experiment["phenotype"]
        value = float(phenotype["environment_response"])
        if not math.isfinite(value):
            bad_values.append({"index": n - 1, "value": repr(value)})
        stored[
            (str(strain), str(phenotype["screen_id"]), environment_json[eid], value)
        ] += 1
        measurement_types.add(str(phenotype["measurement_type"]))
        reference = record["reference"]
        if (
            reference["phenotype_reference"]["environment_response"] != 0.0
            or reference["environment_reference"] != zero_reference
        ):
            bad_reference.append(n - 1)

    report.add(
        _result(
            Level.L0,
            "structural",
            not l0_failures,
            f"{n} records validated ({len(isolate_of)} genotypes validated once each)"
            if not l0_failures
            else f"{len(l0_failures)}/{n} records failed schema validation",
            failures=l0_failures[:20],
        )
    )
    n_expected = sum(expected.values())
    held_out = ledger.records_released - ledger.records_stored
    report.add(
        _result(
            Level.L1,
            "count",
            n == n_expected,
            f"observed {n}, expected {n_expected} released rows the hold-out rules "
            f"admit ({ledger.records_released} released, {held_out} held out)",
            observed=n,
            expected=n_expected,
            released=ledger.records_released,
            held_out=held_out,
        )
    )
    measured = {
        "benchmark_rows_released": ledger.benchmark.rows_released,
        "screen_rows_released": ledger.screen.rows_released,
        "benchmark_rows_stored": ledger.benchmark.rows_stored,
        "screen_rows_stored": ledger.screen.rows_stored,
    }
    declared = {
        "benchmark_rows_released": BENCHMARK_ROWS_RELEASED,
        "screen_rows_released": SCREEN_ROWS_RELEASED,
        "benchmark_rows_stored": BENCHMARK_ROWS_STORED,
        "screen_rows_stored": SCREEN_ROWS_STORED,
    }
    report.add(
        _result(
            Level.L1,
            "release_accounting",
            measured == declared,
            f"per-sheet rows re-measured on the workbook: {measured}"
            if measured == declared
            else f"re-measured {measured}, declared {declared}",
            measured=measured,
            declared=declared,
        )
    )
    report.add(
        _result(
            Level.L1,
            "isolates_in_peter_panel",
            not off_panel,
            f"every record's genotype names one isolate of Peter's {len(panel)}-isolate "
            f"panel ({len({k[0] for k in stored})} isolates)"
            if not off_panel
            else f"{len(off_panel)} records name no single panel isolate",
            examples=off_panel[:20],
        )
    )
    extra = stored - expected
    missing = expected - stored
    report.add(
        _result(
            Level.L2,
            "released_value_fidelity",
            not extra and not missing,
            f"the {n} stored rows are the admitted released rows, value for value"
            if not extra and not missing
            else f"{sum(extra.values())} stored rows are not released rows; "
            f"{sum(missing.values())} admitted released rows are not stored",
            not_released=[list(k[:2]) + [k[3]] for k in sorted(extra)[:20]],
            not_stored=[list(k[:2]) + [k[3]] for k in sorted(missing)[:20]],
        )
    )
    report.add(
        _result(
            Level.L2,
            "finite_values",
            not bad_values,
            f"{n - len(bad_values)} of {n} values finite",
            failures=bad_values[:20],
        )
    )
    report.add(
        _result(
            Level.L2,
            "ho_cassette_matches_supplementary_data_1",
            not bad_cassette,
            f"{len(isolate_of)} genotypes each hold exactly the HO cassette their "
            "Supplementary data 1 rows state"
            if not bad_cassette
            else f"{len(bad_cassette)} genotypes do not hold their released cassette",
            examples=bad_cassette[:20],
        )
    )
    types = sorted(measurement_types)
    report.add(
        _result(
            Level.L3,
            "measurement_type_consistent",
            types == [MeasurementType.log2_ratio.value],
            f"measurement types {types}",
            measurement_types=types,
        )
    )
    report.add(
        _result(
            Level.L3,
            "reference_zero",
            not bad_reference,
            "every reference is the matched 0 h pool at log2 ratio 0"
            if not bad_reference
            else f"{len(bad_reference)} records carry another reference",
            examples=bad_reference[:20],
        )
    )
    audits = [
        _audit_workbook_cell(sv, raw_mirror_dir(data_root))
        if sv.provenance.source_uri == XLSX_REL
        else audit_sourced_value(sv, library_root)
        for sv in SOURCED_VALUES
    ]
    failed = [a.message for a in audits if not a.passed]
    report.add(
        _result(
            Level.L3,
            "sourced_quotes_are_verbatim",
            not failed,
            f"{len(audits)} quotes re-read against their sha256-pinned mirror files; "
            f"{len(failed)} failed",
            failed=failed[:20],
        )
    )
    for result in shared.results():
        report.add(result)
    for result in audit.results():
        report.add(result)
    genes = _sgd_gene_set(data_root)
    inside = len(variant_genes & genes)
    share = inside / len(variant_genes) if variant_genes else 0.0
    report.add(
        _result(
            Level.L4,
            "s288c_gene_containment",
            share >= MIN_VARIANT_GENE_CONTAINMENT,
            f"{share:.3f} of {len(variant_genes)} sequence-variant genes are SGD "
            f"R64-4-1 genes (>= {MIN_VARIANT_GENE_CONTAINMENT}); a finding, never a gate",
            n_genes=len(variant_genes),
            n_inside=inside,
            outside_examples=sorted(variant_genes - genes)[:20],
        )
    )
    return report


def _audit_workbook_cell(sv: SourcedValue, mirror: Path) -> LevelResult:
    """Re-read a workbook-cell quote from the sha256-pinned workbook in the raw mirror.

    An xlsx is a zip, so its quote cannot be text-searched; the cell the provenance
    names is read and compared with the quote.
    """
    path = mirror / XLSX_REL
    found = re.fullmatch(r"sheet '(.+)' cell ([A-Z]+[0-9]+)", sv.provenance.page or "")
    if found is None:
        raise ReleaseShapeError(
            f"cell provenance page not parseable: {sv.provenance.page!r}"
        )
    sha_ok = sha256_file(path) == sv.provenance.sha256
    present = False
    if sha_ok:
        workbook = openpyxl.load_workbook(path, read_only=True, data_only=True)
        present = sv.quote in str(workbook[found.group(1)][found.group(2)].value)
    return LevelResult(
        level=Level.L3,
        name="provenance_audit",
        passed=sha_ok and present,
        message=f"workbook cell {found.group(2)} of {found.group(1)!r}: "
        f"sha256_ok={sha_ok}, quote_present={present}",
        details={"sha256_ok": sha_ok, "quote_present": present},
    )


def main() -> None:
    """Print the release accounting measured on the mirrored workbook."""
    data_root = _data_root()
    release = read_release(
        raw_mirror_dir(data_root) / XLSX_REL,
        piotrowski_mirror_dir(data_root) / PIOTROWSKI_CONDITIONS_REL,
    )
    from torchcell.sequence.genome.registry import assembly_set_dir

    ledger = account(
        release, panel_isolates(assembly_set_dir(PETER2018_1011, data_root))
    )
    print(ledger.model_dump_json(indent=1, exclude={"compounds", "conditions"}))


if __name__ == "__main__":
    main()
