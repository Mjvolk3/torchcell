# torchcell/datasets/scerevisiae/yu2021
# [[torchcell.datasets.scerevisiae.yu2021]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/datasets/scerevisiae/yu2021
# Test file: tests/torchcell/datasets/scerevisiae/test_yu2021.py
"""Yu 2021, absolute proteome and intracellular amino acids of CEN.PK113-7D chemostats.

Yu et al. 2021 (eLife 10:e65722, doi:10.7554/eLife.65722) grew the unedited
*S. cerevisiae* CEN.PK113-7D in 14 steady-state chemostat conditions, each in
biological triplicate (42 cultures), varying the dilution rate (GR experiments) or the
nitrogen source and the limiting nutrient (NM experiments). The whole release is one
workbook, eLife Supplementary file 1 (sheets a to e), pinned by sha256 in the raw
mirror.

TWO STORES, ONE RECORD PER RELEASED CULTURE, NO VALUE AVERAGED.

- :class:`ProteomeYu2021Dataset`: sheet 1b ``prot.1`` .. ``prot.42``, one
  ``ProteinAbundanceExperiment`` per culture (42 records), each carrying that culture's
  absolute abundance (fmol/mgDW) of all 3,127 released protein rows. A released 0 is a
  value and is kept verbatim (3,697 cells).
- :class:`AminoAcidYu2021Dataset`: sheet 1d, one ``MetaboliteExperiment`` per culture
  the sheet carries (27 of the 42: samples 4 to 9 and 22 to 42), each holding that
  culture's intracellular amino acid abundances (µmol/gDW) for the 18 released amino
  acids. A cell the release writes as ``NA`` (19 cells) is a key absent from that
  record, never a 0.

PROTEIN KEYS ARE THE RELEASED UNIPROT ACCESSIONS (the Messner 2023 precedent). Sheet 1b
identifies a row by ``Accession`` and ``Gene``; the accession is unique over the 3,127
rows, and the ``Gene`` cell of ``P35999`` is an Excel date (2020-10-01) in the released
bytes. The loader stores the accession verbatim and writes both released cells to
``protein_identifiers.csv``; joining an accession to a gene is a modeling-time step. No
annotation or synonym table is read.

EVERY RECORD IS WILD TYPE. The genotype is empty and the reference genome is the
deposited CEN.PK113-7D assembly, the strain the paper names. What differs between
records is the environment: the chemostat feed (glucose.H2O and nitrogen source, both
released per culture in sheet 1a, on the base the Methods state) and the dilution rate.
The 14 conditions are 14 distinct environments.

THE REFERENCE IS A SUMMARY, AND IT SAYS SO. The paper designates no control culture.
The reference used here is the carbon-limited, NH4, 0.1 /h condition (samples 4, 5, 6),
the one condition the paper says duplicates the Xia chemostats. ``phenotype_reference``
is the arithmetic mean of those three cultures with ``n_replicates = 3`` and
``replicate_id = None``; the three cultures are themselves records. No standard error
is stored on it (a typed gap): the release states none, and one computed here would be
a loader statistic.

WHAT THE WORKBOOK CARRIES THAT IS NOT STORED (counted in ``release_accounting.json``):

- sheet 1b ``RNA.1`` .. ``RNA.42``: absolute mRNA abundance (fmol/mgDW) of the same
  3,127 rows in the same 42 cultures. No served leaf states an absolute mRNA
  concentration from spike-calibrated RNA-seq (``RNASeqExpressionPhenotype`` is TPM), so
  storing it needs an additive schema leaf, which is the owner's decision.
- sheet 1e: 13 measured exchange rates (mmol/gDW/h) of the 42 cultures.
  ``FluxPhenotype`` is the fitted net flux of a 13C-MFA network, a different physical
  measurement, so these also wait on a leaf.
- sheet 1a ``total RNA content`` and ``total protein content`` (g/gDW) of the 42
  cultures: no leaf states a biomass composition fraction.
- sheet 1c: 2,235 rows by 9 dilution rates of protein and mRNA abundance "mined from
  Xia et al", another paper's data re-released here; it belongs to that source.
- sheet 1b cluster and correlation columns: the paper's analyses over the stored
  values, not measurements.
"""

from __future__ import annotations

import datetime
import json
import logging
import os
import os.path as osp
import pickle
import statistics
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, ClassVar

import openpyxl
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field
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
    ComponentDefinition,
    Compound,
    Concentration,
    ConcentrationUnit,
    Environment,
    Experiment,
    ExperimentReference,
    Genotype,
    Media,
    MediaComponent,
    MediaComponentRole,
    MetaboliteExperiment,
    MetaboliteExperimentReference,
    MetabolitePhenotype,
    ProteinAbundanceExperiment,
    ProteinAbundanceExperimentReference,
    ProteinAbundancePhenotype,
    Publication,
    ReferenceGenome,
    Temperature,
)
from torchcell.datasets.dataset_registry import register_dataset
from torchcell.literature.manifest import Manifest
from torchcell.sequence import GeneSet
from torchcell.sequence.genome.registry import (
    SCEREVISIAE_CENPK113_7D,
    SCEREVISIAE_CENPK113_7D_GENBANK_ACCESSION,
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

log = logging.getLogger(__name__)

# --------------------------------------------------------------------------- #
# Pins
# --------------------------------------------------------------------------- #
CITATION_KEY = "yuQuantifyingAbsoluteGene2021"
PAPER_DOI = "10.7554/eLife.65722"
RAW_DIR_REL = f"torchcell-raw/{CITATION_KEY}"
LIBRARY_DIR_REL = f"torchcell-library/{CITATION_KEY}"

DATA_FILENAME = "elife-65722-supp1-v2.xlsx"
DATA_MIRROR_RELPATH = f"data/{DATA_FILENAME}"
DATA_SHA256 = "353b11a6b8d75df9ab59a541e45788006e5a75263f8335f7096e9b1db53c0413"
DATA_SOURCE_URL = (
    "https://cdn.elifesciences.org/articles/65722/elife-65722-supp1-v2.xlsx"
)
PAPER_MD = "paper.md"
PAPER_MD_SHA256 = "aaa89d4d407baab84a88d4740348a6058088873d382c39853426d46b8b92cb52"

PROTEOME_ROOT_REL = "data/torchcell/proteome_yu2021"
AMINO_ACID_ROOT_REL = "data/torchcell/amino_acid_yu2021"

SHEET_CONDITIONS = "Supplementary File 1a"
SHEET_ABUNDANCE = "Supplementary File 1b"
SHEET_XIA = "Supplementary File 1c"
SHEET_AMINO_ACIDS = "Supplementary File 1d"
SHEET_FLUXES = "Supplementary File 1e"

#: Sheet 1a's header row, verbatim. The reader refuses any other.
CONDITION_HEADER: tuple[str, ...] = (
    "Sample",
    "Nitrogen source",
    "dilution rate (/h)",
    "glucose.H2O concentration (g/L)",
    "nitrogen source concentration (g/L)",
    "limiting nutrient",
    "C/N ratio",
    "experiment subset",
    "total RNA content (g/gDW)",
    "total protein content (g/gDW)",
    "extra notes",
)
ABUNDANCE_ID_HEADER: tuple[str, ...] = ("Accession", "Gene", "protein length")
#: Sheet 1b's trailing analysis columns, verbatim; not measurements, not stored.
ANALYSIS_HEADER: tuple[str, ...] = (
    "GR.cluster",
    "NM.cluster",
    "GR.Pearson.r",
    "NM.Pearson.r",
    "all.Pearson.r",
    "GR.Spearman.rho",
    "NM.Spearman.rho",
    "all.Spearman.rho",
)
NOT_AVAILABLE = "NA"

N_CULTURES = 42
N_AMINO_ACID_CULTURES = 27
N_CONDITIONS = 14
EXPECTED_PROTEOME_RECORDS = N_CULTURES
EXPECTED_AMINO_ACID_RECORDS = N_AMINO_ACID_CULTURES
#: The reference condition's three cultures: carbon-limited, NH4, 0.1 /h.
REFERENCE_SAMPLES: tuple[int, int, int] = (4, 5, 6)

PROTEIN_MEASUREMENT_TYPE = "absolute_protein_fmol_per_mgdw_tmt_ibaq_ups2_anchored"
AMINO_ACID_MEASUREMENT_TYPE = "intracellular_amino_acid_umol_per_gdw_atraq_lc_ms"

# --------------------------------------------------------------------------- #
# Quotes, verbatim from the pinned artifacts
# --------------------------------------------------------------------------- #
_Q_STRAIN = (
    "The yeast S. cerevisiae CEN.PK113-7D (MATa, MAL2-8c, SUC2) was used for all "
    "experiments."
)
_Q_CHEMOSTAT = "Chemostat experiments were carried out at 30˚C, pH 5, working vol"
_Q_AERATION = (
    "tion 1 vvm, $\\mathrm{pO}_2 > 30\\%$ and agitation speed 800 rpm. The glucose "
    "and nitrogen source concentrations are in Supplementary file 1a."
)
_Q_BASE_SALTS = (
    "$\\mathrm{KH_{2}PO_{4},~3~g~L^{-1}}$ "
    "$\\mathrm{MgSO_{4}\\cdot7H_{2}O,~0.5~g~L^{-1};}$"
)
_Q_SOLUTIONS = (
    "trace metals solution, 1 mL $L^{-1};$ vitamin solution, 1 mL $L^{-1};$ and "
    "antifoam, 0.1 mL $L^{-1}$"
)
_Q_TRACE_METALS = (
    "The trace metal solution contained: EDTA (sodium salt), 15.0 g L$^{-1}$"
)
_Q_TRIPLICATES = "of these chemostat cultures in biological triplicates"
_Q_RELEASE_SHAPE = (
    "generating a multi-omics dataset containing 3127 transcript–protein pairs across "
    "14 conditions (Supplementary file 1b)"
)
_Q_PROTEIN_ABSOLUTE = (
    "For proteomics, linear regression was calculated between the known log10 UPS2 "
    "concentrations and the log10 IBAQ abundances for the corresponding proteins. The "
    "resulting regression coefficients were used to estimate the absolute "
    "concentrations of all detected yeast proteins."
)
_Q_SEARCH_DATABASE = (
    "reference proteome database was downloaded from Uniprot (February 2018, 6049 "
    "sequences)"
)
_Q_AMINO_ACID_ASSAY = "Samples were analyzed using a SCIEX QTRAP 6500+ system"
_Q_XIA_MINED = (
    "We further mined absolute-quantitative transcriptomics and proteomics data from "
    "Xia, 2019a; Xia, 2019b (XIA experiments)"
)
_Q_XIA_DUPLICATE = "was duplicated in the chemostats that we performed (Figure 1A)"
_Q_MRNA_ABSOLUTE = (
    "The calculated mRNA abundance was then scaled to the total RNA content measured "
    "by Qubit RNA HS Assay Kit"
)
_Q_FLUXES = (
    "The measured nutrient fluxes in all chemostats are given in Supplementary file 1e."
)

#: Cell A1 of each sheet, verbatim: the release's own statement of what a sheet holds.
_Q_SHEET_1A = "Supplementary File 1a. Chemostat culture conditions and sample ID."
_Q_SHEET_1B = (
    "Supplementary File 1b. Absolute protein and mRNA abundances (fmol/mgDW) in yeast "
    "chemostat cultures (see Supplementary File 1a for culture conditions and sample "
    "ID); cluster information; and protein-mRNA correlations (Pearson and Spearman). "
)
_Q_SHEET_1C = (
    "Supplementary File 1c. Absolute protein and mRNA abundances (fmol/mgDW) mined "
    "from Xia et al; and cluster information. "
)
_Q_SHEET_1D = (
    "Supplementary File 1d. Intracellular amino acid (AA) abundance (µmol/gDW) in "
    "yeast chemostat cultures (see Supplementary File 1a for culture conditions and "
    "sample ID). "
)
_Q_SHEET_1E = (
    "Supplementary File 1e. Measured metabolic fluxes in yeast chemostat cultures (see "
    "Supplementary File 1a for culture conditions and sample ID). "
)

PAPER = Provenance(
    source_uri=PAPER_MD, citation_key=CITATION_KEY, sha256=PAPER_MD_SHA256
)
DATA_SOURCE = Provenance(
    source_uri=DATA_MIRROR_RELPATH, citation_key=CITATION_KEY, sha256=DATA_SHA256
)

#: Quotes whose provenance is ``paper.md``; the tests assert each is a substring of the
#: pinned bytes.
PAPER_QUOTES: dict[str, str] = {
    "strain": _Q_STRAIN,
    "chemostat": _Q_CHEMOSTAT,
    "aeration": _Q_AERATION,
    "base_salts": _Q_BASE_SALTS,
    "solutions": _Q_SOLUTIONS,
    "trace_metals": _Q_TRACE_METALS,
    "triplicates": _Q_TRIPLICATES,
    "release_shape": _Q_RELEASE_SHAPE,
    "protein_absolute": _Q_PROTEIN_ABSOLUTE,
    "search_database": _Q_SEARCH_DATABASE,
    "amino_acid_assay": _Q_AMINO_ACID_ASSAY,
    "xia_mined": _Q_XIA_MINED,
    "xia_duplicate": _Q_XIA_DUPLICATE,
    "mrna_absolute": _Q_MRNA_ABSOLUTE,
    "fluxes": _Q_FLUXES,
}
#: Quotes whose provenance is the workbook: cell A1 of each sheet, by sheet name.
SHEET_TITLES: dict[str, str] = {
    SHEET_CONDITIONS: _Q_SHEET_1A,
    SHEET_ABUNDANCE: _Q_SHEET_1B,
    SHEET_XIA: _Q_SHEET_1C,
    SHEET_AMINO_ACIDS: _Q_SHEET_1D,
    SHEET_FLUXES: _Q_SHEET_1E,
}


def _paper(value: object, quote: str, *, note: str | None = None) -> SourcedValue:
    """A ``SourcedValue`` quoting the pinned ``paper.md``."""
    return SourcedValue(value=value, provenance=PAPER, quote=quote, note=note)


def _data(value: object, quote: str, *, note: str | None = None) -> SourcedValue:
    """A ``SourcedValue`` quoting a cell of the pinned workbook."""
    return SourcedValue(value=value, provenance=DATA_SOURCE, quote=quote, note=note)


SOURCED_VALUES: dict[str, SourcedValue] = {
    "strain": _paper("CEN.PK113-7D", _Q_STRAIN),
    "temperature_c": _paper(30.0, _Q_CHEMOSTAT),
    "ph": _paper(5.0, _Q_CHEMOSTAT),
    "aerobicity": _paper(
        "aerobic",
        _Q_AERATION,
        note="aeration at 1 vvm with dissolved oxygen held above 30 percent",
    ),
    "replicate_kind": _paper("biological", _Q_TRIPLICATES),
    "release_shape": _paper("3127 rows x 14 conditions", _Q_RELEASE_SHAPE),
    "protein_unit": _data("fmol/mgDW", _Q_SHEET_1B),
    "protein_quantification": _paper(
        "TMT relative quantification anchored to UPS2-calibrated IBAQ",
        _Q_PROTEIN_ABSOLUTE,
    ),
    "protein_identifier_space": _paper(
        "UniProt S. cerevisiae S288c reference proteome", _Q_SEARCH_DATABASE
    ),
    "amino_acid_unit": _data("µmol/gDW", _Q_SHEET_1D),
    "amino_acid_assay": _paper("aTRAQ-labeled LC-MS/MS", _Q_AMINO_ACID_ASSAY),
    "sample_ids": _data("sheet 1a Sample", _Q_SHEET_1A),
    "reference_condition": _paper(
        "carbon-limited, NH4, 0.1 /h (samples 4, 5, 6)",
        _Q_XIA_DUPLICATE,
        note="the paper designates no control; this is the one condition it says "
        "duplicates the Xia chemostats, and the choice of it as reference is the "
        "loader's, stated in the module docstring",
    ),
    "xia_is_another_source": _paper("sheet 1c is not stored", _Q_XIA_MINED),
    "mrna_not_stored": _paper("sheet 1b RNA columns are not stored", _Q_MRNA_ABSOLUTE),
    "fluxes_not_stored": _paper("sheet 1e is not stored", _Q_FLUXES),
}

#: The typed absence on a record's SE map: one culture has no dispersion.
RECORD_PROTEIN_SE_GAP = ProvenanceGap(
    field="protein_abundance_se",
    reason=ProvenanceGapReason.not_applicable_single_measurement,
    note="one culture's one released abundance per protein",
)
RECORD_AMINO_ACID_SE_GAP = ProvenanceGap(
    field="metabolite_level_se",
    reason=ProvenanceGapReason.not_applicable_single_measurement,
    note="one culture's one released abundance per amino acid",
)
_REFERENCE_SE_NOTE = (
    "the reference is the mean of the three released cultures of the reference "
    "condition (samples 4, 5, 6), each of them a record; the release states no "
    "dispersion for it"
)
REFERENCE_PROTEIN_SE_GAP = ProvenanceGap(
    field="protein_abundance_se",
    reason=ProvenanceGapReason.not_reported_by_primary,
    note=_REFERENCE_SE_NOTE,
)
REFERENCE_AMINO_ACID_SE_GAP = ProvenanceGap(
    field="metabolite_level_se",
    reason=ProvenanceGapReason.not_reported_by_primary,
    note=_REFERENCE_SE_NOTE,
)


# --------------------------------------------------------------------------- #
# Reading the workbook
# --------------------------------------------------------------------------- #
class Sample(BaseModel):
    """One chemostat culture: a row of sheet 1a, every cell as released."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    sample_id: int
    nitrogen_source: str
    dilution_rate_per_hour: float
    glucose_monohydrate_g_per_l: float
    nitrogen_source_g_per_l: float
    limiting_nutrient: str
    c_n_ratio: float
    experiment_subset: str
    total_rna_g_per_gdw: float
    total_protein_g_per_gdw: float
    extra_notes: str | None

    @property
    def condition_key(self) -> tuple[str, float, float, float]:
        """What makes two cultures the same condition: the feed and the dilution rate."""
        return (
            self.nitrogen_source,
            self.dilution_rate_per_hour,
            self.glucose_monohydrate_g_per_l,
            self.nitrogen_source_g_per_l,
        )


class ProteinRow(BaseModel):
    """One row of sheet 1b: the released identifiers and the 42 protein cells."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    row_number: int = Field(description="1-based worksheet row")
    accession: str
    gene_released: str = Field(
        description="the Gene cell as released; an Excel date cell reads as its ISO date"
    )
    gene_cell_is_date: bool
    protein_length: int
    abundance: dict[int, float] = Field(description="sample id -> fmol/mgDW")


class Release(BaseModel):
    """Everything the loader reads from the workbook, plus counts of what it does not."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    samples: tuple[Sample, ...]
    proteins: tuple[ProteinRow, ...]
    amino_acids: dict[str, dict[int, float]] = Field(
        description="released amino acid label -> sample id -> µmol/gDW (NA absent)"
    )
    amino_acid_samples: tuple[int, ...]
    amino_acid_columns: dict[int, str] = Field(
        description="sample id -> the sheet 1d column label it was read from"
    )
    amino_acid_na_cells: int
    rna_columns: int
    xia_rows: int
    xia_value_columns: int
    flux_rows: int
    flux_columns: int


def _rows(workbook: Any, sheet: str) -> list[list[Any]]:
    """Every row of ``sheet`` as cached values, after checking its title cell."""
    rows = [list(row) for row in workbook[sheet].iter_rows(values_only=True)]
    if rows[0][0] != SHEET_TITLES[sheet]:
        raise RuntimeError(
            f"{sheet} cell A1 reads {rows[0][0]!r}, not the pinned title"
        )
    return rows


def _number(value: Any, where: str) -> float:
    """A released numeric cell as a float; anything else is refused by location."""
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise RuntimeError(f"{where}: expected a number, read {value!r}")
    return float(value)


def _read_samples(rows: Sequence[Sequence[Any]]) -> tuple[Sample, ...]:
    """Sheet 1a: one :class:`Sample` per culture row."""
    if tuple(rows[1]) != CONDITION_HEADER:
        raise RuntimeError(f"sheet 1a header is {rows[1]!r}")
    samples = []
    for offset, row in enumerate(rows[2:]):
        where = f"sheet 1a row {offset + 3}"
        samples.append(
            Sample(
                sample_id=int(_number(row[0], where)),
                nitrogen_source=str(row[1]),
                dilution_rate_per_hour=_number(row[2], where),
                glucose_monohydrate_g_per_l=_number(row[3], where),
                nitrogen_source_g_per_l=_number(row[4], where),
                limiting_nutrient=str(row[5]),
                c_n_ratio=_number(row[6], where),
                experiment_subset=str(row[7]),
                total_rna_g_per_gdw=_number(row[8], where),
                total_protein_g_per_gdw=_number(row[9], where),
                extra_notes=None if row[10] is None else str(row[10]),
            )
        )
    ids = [sample.sample_id for sample in samples]
    if ids != list(range(1, len(ids) + 1)):
        raise RuntimeError(f"sheet 1a sample ids are not 1..{len(ids)}: {ids}")
    return tuple(samples)


def _read_proteins(
    rows: Sequence[Sequence[Any]], sample_ids: Sequence[int]
) -> tuple[tuple[ProteinRow, ...], int]:
    """Sheet 1b: every row's identifiers and protein cells, and the RNA column count."""
    header = [str(cell) for cell in rows[1]]
    protein_columns = [f"prot.{sample}" for sample in sample_ids]
    rna_columns = [f"RNA.{sample}" for sample in sample_ids]
    expected = [*ABUNDANCE_ID_HEADER, *protein_columns, *rna_columns, *ANALYSIS_HEADER]
    if header != expected:
        raise RuntimeError("sheet 1b header is not the pinned layout")
    first = len(ABUNDANCE_ID_HEADER)
    proteins = []
    for offset, row in enumerate(rows[2:]):
        row_number = offset + 3
        gene = row[1]
        is_date = isinstance(gene, datetime.datetime)
        if not is_date and not isinstance(gene, str):
            raise RuntimeError(f"sheet 1b row {row_number}: Gene cell is {gene!r}")
        proteins.append(
            ProteinRow(
                row_number=row_number,
                accession=str(row[0]),
                gene_released=gene.date().isoformat() if is_date else gene,
                gene_cell_is_date=is_date,
                protein_length=int(_number(row[2], f"sheet 1b row {row_number}")),
                abundance={
                    sample: _number(
                        row[first + position],
                        f"sheet 1b row {row_number} prot.{sample}",
                    )
                    for position, sample in enumerate(sample_ids)
                },
            )
        )
    accessions = [protein.accession for protein in proteins]
    if len(set(accessions)) != len(accessions):
        raise RuntimeError("sheet 1b repeats an accession; the key would collide")
    return tuple(proteins), len(rna_columns)


def _read_amino_acids(
    rows: Sequence[Sequence[Any]], sample_ids: Sequence[int]
) -> tuple[dict[str, dict[int, float]], dict[int, str], int]:
    """Sheet 1d: amino acid -> sample -> value, the column labels, and the NA count."""
    header = [str(cell) for cell in rows[1]]
    if header[0] != "AA":
        raise RuntimeError(f"sheet 1d header starts {header[0]!r}")
    columns: dict[int, str] = {}
    for label in header[1:]:
        if not (label.startswith("X") and label[1:].isdigit()):
            raise RuntimeError(f"sheet 1d column {label!r} is not X<sample id>")
        columns[int(label[1:])] = label
    unknown = sorted(set(columns) - set(sample_ids))
    if unknown or len(columns) != len(header) - 1:
        raise RuntimeError(
            f"sheet 1d columns do not map to sheet 1a samples: {unknown}"
        )
    levels: dict[str, dict[int, float]] = {}
    na_cells = 0
    for offset, row in enumerate(rows[2:]):
        name = str(row[0])
        if name in levels:
            raise RuntimeError(f"sheet 1d repeats the amino acid {name!r}")
        levels[name] = {}
        for sample, cell in zip(columns, row[1:], strict=True):
            if cell == NOT_AVAILABLE:
                na_cells += 1
                continue
            levels[name][sample] = _number(cell, f"sheet 1d row {offset + 3} {name}")
    return levels, columns, na_cells


def read_release(path: str | Path) -> Release:
    """Read the workbook once: the stored sheets in full, the others as counts."""
    workbook = openpyxl.load_workbook(path, read_only=True, data_only=True)
    samples = _read_samples(_rows(workbook, SHEET_CONDITIONS))
    sample_ids = [sample.sample_id for sample in samples]
    proteins, rna_columns = _read_proteins(_rows(workbook, SHEET_ABUNDANCE), sample_ids)
    amino_acids, columns, na_cells = _read_amino_acids(
        _rows(workbook, SHEET_AMINO_ACIDS), sample_ids
    )
    xia = _rows(workbook, SHEET_XIA)
    fluxes = _rows(workbook, SHEET_FLUXES)
    workbook.close()
    return Release(
        samples=samples,
        proteins=proteins,
        amino_acids=amino_acids,
        amino_acid_samples=tuple(columns),
        amino_acid_columns=columns,
        amino_acid_na_cells=na_cells,
        rna_columns=rna_columns,
        xia_rows=len(xia) - 2,
        xia_value_columns=sum(
            1 for cell in xia[1] if str(cell).startswith(("RNA.", "prot."))
        ),
        flux_rows=len(fluxes) - 2,
        flux_columns=len(fluxes[1]) - 1,
    )


def check_design(release: Release) -> None:
    """The release has the stated design, and the reference cultures are what we say."""
    samples = release.samples
    if len(samples) != N_CULTURES:
        raise RuntimeError(
            f"{len(samples)} cultures in sheet 1a, expected {N_CULTURES}"
        )
    conditions = {sample.condition_key for sample in samples}
    if len(conditions) != N_CONDITIONS:
        raise RuntimeError(f"{len(conditions)} conditions, expected {N_CONDITIONS}")
    if len(release.amino_acid_samples) != N_AMINO_ACID_CULTURES:
        raise RuntimeError(
            f"{len(release.amino_acid_samples)} cultures in sheet 1d, expected "
            f"{N_AMINO_ACID_CULTURES}"
        )
    by_id = {sample.sample_id: sample for sample in samples}
    for sample_id in REFERENCE_SAMPLES:
        sample = by_id[sample_id]
        stated = (
            sample.nitrogen_source,
            sample.limiting_nutrient,
            sample.dilution_rate_per_hour,
        )
        if stated != ("NH4", "C", 0.1):
            raise RuntimeError(
                f"reference sample {sample_id} is {stated}, not carbon-limited NH4 "
                "at 0.1 /h"
            )


# --------------------------------------------------------------------------- #
# Environment
# --------------------------------------------------------------------------- #
_GL = ConcentrationUnit.g_per_l
_VV = ConcentrationUnit.percent_v_v
_DEFERRED = ComponentDefinition.composition_deferred
_L_READING_NOTE = (
    "sheet 1a writes the three-letter code; the proteinogenic L enantiomer is the "
    "reading used, the source does not state the stereochemistry"
)
#: Sheet 1a ``Nitrogen source`` label -> the compound-table name it is read as. ``NH4``
#: is absent on purpose: the weighed ammonium salt is not named, so it is not a single
#: identified substance (the Hackett 2020 phosphate precedent).
NITROGEN_SOURCE_COMPOUNDS: dict[str, str] = {
    "Gln": "L-glutamine",
    "Phe": "L-phenylalanine",
    "Ile": "L-isoleucine",
}
AMMONIUM_LABEL = "NH4"


def _solution(
    name: str, role: MediaComponentRole, percent_v_v: float, quote: str
) -> MediaComponent:
    """A stock solution dosed by volume, its composition stated in the Methods."""
    return MediaComponent(
        compound=Compound(name=name),
        role=role,
        concentration=Concentration(value=percent_v_v, unit=_VV),
        definition=_DEFERRED,
        provenance=[
            _paper(
                f"{percent_v_v * 10:g} mL/L",
                _Q_SOLUTIONS,
                note="stated per litre; 1 mL/L is 0.1 percent v/v",
            ),
            _paper(name, quote),
        ],
        note="the Methods list the stock's composition; it is not expanded into "
        "final concentrations here",
    )


def _salt(name: str, g_per_l: float) -> MediaComponent:
    """A base salt at the concentration the Methods state."""
    return MediaComponent(
        compound=resolved_compound(name),
        role=MediaComponentRole.bulk_salt,
        concentration=Concentration(value=g_per_l, unit=_GL),
        provenance=[_paper(g_per_l, _Q_BASE_SALTS)],
    )


def base_components() -> list[MediaComponent]:
    """The feed components every culture shares, from the Culture conditions section."""
    return [
        _salt("potassium dihydrogen phosphate", 3.0),
        _salt("magnesium sulfate heptahydrate", 0.5),
        _solution(
            "trace metals solution (Yu 2021)",
            MediaComponentRole.trace_element,
            0.1,
            _Q_TRACE_METALS,
        ),
        _solution(
            "vitamin solution (Yu 2021)", MediaComponentRole.vitamin, 0.1, _Q_SOLUTIONS
        ),
        _solution("antifoam (Yu 2021)", MediaComponentRole.other, 0.01, _Q_SOLUTIONS),
    ]


def nitrogen_component(sample: Sample) -> MediaComponent:
    """The culture's nitrogen source at the released g/L."""
    concentration = Concentration(value=sample.nitrogen_source_g_per_l, unit=_GL)
    provenance = [
        _data(
            sample.nitrogen_source_g_per_l,
            CONDITION_HEADER[4],
            note="sheet 1a column header; the value is the culture's cell",
        )
    ]
    if sample.nitrogen_source == AMMONIUM_LABEL:
        return MediaComponent(
            compound=Compound(
                name="NH4, weighed ammonium salt not named (Yu 2021 Supplementary "
                "file 1a)"
            ),
            role=MediaComponentRole.nitrogen_source,
            concentration=concentration,
            definition=_DEFERRED,
            provenance=provenance,
            note="sheet 1a gives g/L of 'NH4' and the paper never names the salt it "
            "was weighed as, so the amount is the released number and the reagent's "
            "identity is open",
        )
    return MediaComponent(
        compound=resolved_compound(NITROGEN_SOURCE_COMPOUNDS[sample.nitrogen_source]),
        role=MediaComponentRole.nitrogen_source,
        concentration=concentration,
        provenance=provenance,
        note=_L_READING_NOTE,
    )


def build_media(sample: Sample) -> Media:
    """The culture's chemostat feed: the shared base plus its two released amounts."""
    carbon = MediaComponent(
        compound=resolved_compound("glucose monohydrate"),
        role=MediaComponentRole.carbon_source,
        concentration=Concentration(value=sample.glucose_monohydrate_g_per_l, unit=_GL),
        provenance=[
            _data(
                sample.glucose_monohydrate_g_per_l,
                CONDITION_HEADER[3],
                note="sheet 1a column header; the value is the culture's cell",
            )
        ],
        note="released as g/L of glucose.H2O, the monohydrate, and stored on that "
        "basis",
    )
    return Media(
        name=(
            f"mineral chemostat feed, glucose.H2O {sample.glucose_monohydrate_g_per_l:g}"
            f" g/L, {sample.nitrogen_source} {sample.nitrogen_source_g_per_l:g} g/L "
            "(Yu 2021), liquid"
        ),
        state="liquid",
        is_synthetic=True,
        base_medium="CHEMOSTAT_MINERAL_YU2021",
        components=[carbon, nitrogen_component(sample), *base_components()],
        provenance=[
            SOURCED_VALUES["ph"],
            _data("feed composition per culture", _Q_SHEET_1A),
        ],
    )


def build_environment(sample: Sample) -> Environment:
    """The culture's environment: its feed, 30 C, aerobic, at its dilution rate."""
    return Environment(
        media=build_media(sample),
        temperature=Temperature(value=float(SOURCED_VALUES["temperature_c"].value)),
        aerobicity=str(SOURCED_VALUES["aerobicity"].value),
        dilution_rate_per_hour=sample.dilution_rate_per_hour,
    )


def reference_genome() -> ReferenceGenome:
    """The deposited CEN.PK113-7D assembly: the strain is the reference itself."""
    return ReferenceGenome(
        species="Saccharomyces cerevisiae",
        strain=str(SOURCED_VALUES["strain"].value),
        ploidy="haploid",
        assembly_set=SCEREVISIAE_CENPK113_7D,
        assembly_accession=SCEREVISIAE_CENPK113_7D_GENBANK_ACCESSION,
    )


def publication() -> Publication:
    """The paper, by DOI."""
    return Publication(doi=PAPER_DOI, doi_url=f"https://doi.org/{PAPER_DOI}")


# --------------------------------------------------------------------------- #
# Phenotypes
# --------------------------------------------------------------------------- #
def protein_phenotype(
    proteins: Sequence[ProteinRow], sample_id: int
) -> ProteinAbundancePhenotype:
    """One culture's released protein abundances, verbatim: n = 1, no SE."""
    abundance = {
        protein.accession: protein.abundance[sample_id] for protein in proteins
    }
    return ProteinAbundancePhenotype(
        protein_abundance=abundance,
        protein_abundance_se=None,
        n_replicates=dict.fromkeys(abundance, 1),
        measurement_type=PROTEIN_MEASUREMENT_TYPE,
        replicate_id=str(sample_id),
        provenance_gaps=[RECORD_PROTEIN_SE_GAP],
    )


def protein_reference_phenotype(
    proteins: Sequence[ProteinRow],
) -> ProteinAbundancePhenotype:
    """The mean of the three reference cultures, each of which is also a record."""
    abundance = {
        protein.accession: statistics.fmean(
            protein.abundance[sample] for sample in REFERENCE_SAMPLES
        )
        for protein in proteins
    }
    return ProteinAbundancePhenotype(
        protein_abundance=abundance,
        protein_abundance_se=None,
        n_replicates=dict.fromkeys(abundance, len(REFERENCE_SAMPLES)),
        measurement_type=PROTEIN_MEASUREMENT_TYPE,
        replicate_id=None,
        provenance_gaps=[REFERENCE_PROTEIN_SE_GAP],
    )


def amino_acid_phenotype(
    levels: Mapping[str, Mapping[int, float]], sample_id: int
) -> MetabolitePhenotype:
    """One culture's released amino acid abundances; an ``NA`` cell is an absent key."""
    level = {
        name: by_sample[sample_id]
        for name, by_sample in levels.items()
        if sample_id in by_sample
    }
    return MetabolitePhenotype(
        metabolite_level=level,
        metabolite_level_se=None,
        n_replicates=dict.fromkeys(level, 1),
        measurement_type=AMINO_ACID_MEASUREMENT_TYPE,
        target_metabolite_ids=None,
        replicate_id=str(sample_id),
        provenance_gaps=[RECORD_AMINO_ACID_SE_GAP],
    )


def amino_acid_reference_phenotype(
    levels: Mapping[str, Mapping[int, float]], keys: Sequence[str]
) -> MetabolitePhenotype:
    """The reference cultures' mean over ``keys``, each over the cultures that have it.

    An amino acid the release writes ``NA`` in all three reference cultures has no
    reference value and is left out; one measured in fewer than three states that
    count in ``n_replicates``.
    """
    level: dict[str, float] = {}
    n_replicates: dict[str, int] = {}
    for name in keys:
        values = [
            levels[name][sample]
            for sample in REFERENCE_SAMPLES
            if sample in levels[name]
        ]
        if values:
            level[name] = statistics.fmean(values)
            n_replicates[name] = len(values)
    return MetabolitePhenotype(
        metabolite_level=level,
        metabolite_level_se=None,
        n_replicates=n_replicates,
        measurement_type=AMINO_ACID_MEASUREMENT_TYPE,
        target_metabolite_ids=None,
        replicate_id=None,
        provenance_gaps=[REFERENCE_AMINO_ACID_SE_GAP],
    )


def release_accounting(release: Release) -> dict[str, Any]:
    """Released versus stored, per sheet, with the reason for every difference."""
    cultures = len(release.samples)
    return {
        "source": {"file": DATA_MIRROR_RELPATH, "sha256": DATA_SHA256},
        "stored": {
            "proteome_records": cultures,
            "proteome_protein_rows": len(release.proteins),
            "proteome_cells": cultures * len(release.proteins),
            "proteome_zero_cells": sum(
                1 for p in release.proteins for v in p.abundance.values() if v == 0.0
            ),
            "amino_acid_records": len(release.amino_acid_samples),
            "amino_acid_rows": len(release.amino_acids),
            "amino_acid_cells": sum(len(v) for v in release.amino_acids.values()),
        },
        "not_stored": [
            {
                "what": "sheet 1b RNA.<sample> absolute mRNA abundance (fmol/mgDW)",
                "culture_profiles": release.rna_columns,
                "rows": len(release.proteins),
                "reason": "no served leaf states an absolute mRNA concentration; "
                "needs an additive schema leaf (owner decision)",
            },
            {
                "what": "sheet 1e measured exchange rates (mmol/gDW/h)",
                "culture_profiles": release.flux_rows,
                "columns": release.flux_columns,
                "reason": "FluxPhenotype is a fitted 13C-MFA net flux, a different "
                "physical measurement; needs an additive schema leaf (owner decision)",
            },
            {
                "what": "sheet 1a total RNA and total protein content (g/gDW)",
                "culture_profiles": cultures,
                "columns": 2,
                "reason": "no served leaf states a biomass composition fraction",
            },
            {
                "what": "sheet 1c protein and mRNA abundance mined from Xia et al",
                "culture_profiles": release.xia_value_columns,
                "rows": release.xia_rows,
                "reason": "another paper's data re-released here; it belongs to "
                "that source",
            },
            {
                "what": "sheet 1d NA cells",
                "cells": release.amino_acid_na_cells,
                "reason": "the release writes NA; stored as an absent key",
            },
            {
                "what": "sheet 1b cluster and correlation columns",
                "columns": len(ANALYSIS_HEADER),
                "reason": "the paper's analyses over the stored values, not "
                "measurements",
            },
        ],
    }


# --------------------------------------------------------------------------- #
# Mirror access
# --------------------------------------------------------------------------- #
def raw_mirror_dir(data_root: str) -> Path:
    """``$DATA_ROOT/torchcell-raw/yuQuantifyingAbsoluteGene2021``."""
    return Path(data_root) / RAW_DIR_REL


def manifest_sha256(data_root: str, relpath: str) -> str:
    """The sha256 the raw mirror's manifest records for one file."""
    path = raw_mirror_dir(data_root) / "manifest.json"
    manifest = Manifest.model_validate_json(path.read_text())
    for record in manifest.files:
        if record.path == relpath:
            return record.sha256
    raise KeyError(f"{relpath} is not in the raw-mirror manifest")


# --------------------------------------------------------------------------- #
# The datasets
# --------------------------------------------------------------------------- #
class _Yu2021Dataset(ExperimentDataset):
    """Shared retrieval, ledger and bookkeeping of the two Yu 2021 stores."""

    def __init__(
        self,
        root: str,
        io_workers: int = 0,
        transform: Callable[..., Any] | None = None,
        pre_transform: Callable[..., Any] | None = None,
        **kwargs: Any,
    ) -> None:
        """Initialize; the loader reads no annotation."""
        super().__init__(root, io_workers, transform, pre_transform, **kwargs)

    @property
    def raw_file_names(self) -> list[str]:
        """The one consumed file, linked from the raw mirror."""
        return [DATA_FILENAME]

    def download(self) -> None:
        """Link the mirrored workbook into ``raw/`` after checking manifest and sha256."""
        data_root = os.environ["DATA_ROOT"]
        check_manifest_pin(
            DATA_MIRROR_RELPATH,
            manifest_sha256(data_root, DATA_MIRROR_RELPATH),
            DATA_SHA256,
        )
        src = raw_mirror_dir(data_root) / DATA_MIRROR_RELPATH
        if not src.exists():
            raise RuntimeError(f"required raw artifact missing from mirror: {src}")
        os.makedirs(self.raw_dir, exist_ok=True)
        link_verified(src, osp.join(self.raw_dir, DATA_FILENAME), DATA_SHA256)

    def _read(self) -> Release:
        """Verify the pin, read the workbook, check the design."""
        verify_raw_files(self.raw_dir, {DATA_FILENAME: DATA_SHA256})
        release = read_release(osp.join(self.raw_dir, DATA_FILENAME))
        check_design(release)
        return release

    def _write_ledgers(
        self, release: Release, records: Sequence[Mapping[str, Any]]
    ) -> None:
        """``records.csv`` and ``release_accounting.json`` beside the store."""
        os.makedirs(self.preprocess_dir, exist_ok=True)
        pd.DataFrame(list(records)).to_csv(
            osp.join(self.preprocess_dir, "records.csv"), index=False
        )
        with open(osp.join(self.preprocess_dir, "release_accounting.json"), "w") as f:
            json.dump(release_accounting(release), f, indent=2)

    @staticmethod
    def _record_row(sample: Sample, n_keys: int) -> dict[str, Any]:
        """One ledger row: the culture's released sheet 1a cells and its key count."""
        return {
            **sample.model_dump(),
            "is_reference_condition": sample.sample_id in REFERENCE_SAMPLES,
            "n_keys": n_keys,
        }

    def preprocess_raw(self, df: Any, preprocess: dict[str, Any] | None = None) -> Any:
        """Preprocessing is handled inside process() for this dataset."""
        return df

    def create_experiment(self) -> None:
        """Experiment construction is handled inline in process() for this dataset."""
        raise NotImplementedError


@register_dataset
class ProteomeYu2021Dataset(_Yu2021Dataset):
    """Absolute CEN.PK113-7D proteome (fmol/mgDW), one record per chemostat culture."""

    organism = Organism.scerevisiae

    def __init__(self, root: str = PROTEOME_ROOT_REL, **kwargs: Any) -> None:
        """Initialize at the proteome store's root."""
        super().__init__(root, **kwargs)

    @property
    def experiment_class(self) -> type[Experiment]:
        """Experiment schema class produced by this dataset."""
        return ProteinAbundanceExperiment

    @property
    def reference_class(self) -> type[ExperimentReference]:
        """Experiment-reference schema class produced by this dataset."""
        return ProteinAbundanceExperimentReference

    def compute_gene_set(self) -> GeneSet:
        """The released accessions the stored profiles are keyed by.

        Every record is wild type, so no genotype names a gene; the dataset's
        identifiers are the proteins it measures (the Schmidt 2016 precedent).
        """
        if self.env is None:
            self._init_db()
        genes = GeneSet()
        with self.env.begin() as txn:
            for _, value in txn.cursor():
                record = pickle.loads(value)
                genes.update(record["experiment"]["phenotype"]["protein_abundance"])
        self.close_lmdb()
        return genes

    @post_process
    def process(self) -> None:
        """Build one abundance record per culture and write the LMDB."""
        release = self._read()
        reference = ProteinAbundanceExperimentReference(
            dataset_name=self.name,
            genome_reference=reference_genome(),
            environment_reference=build_environment(
                release.samples[REFERENCE_SAMPLES[0] - 1]
            ),
            phenotype_reference=protein_reference_phenotype(release.proteins),
        )
        pub = publication()
        os.makedirs(self.processed_dir, exist_ok=True)
        env, interned_env = self._open_write_lmdb(osp.join(self.processed_dir, "lmdb"))
        records: list[dict[str, Any]] = []
        with env.begin(write=True) as txn, interned_env.begin(write=True) as itxn:
            for index, sample in enumerate(tqdm(release.samples, desc="yu2021 1b")):
                phenotype = protein_phenotype(release.proteins, sample.sample_id)
                experiment = ProteinAbundanceExperiment(
                    dataset_name=self.name,
                    genotype=Genotype(perturbations=[]),
                    environment=build_environment(sample),
                    phenotype=phenotype,
                )
                txn.put(
                    f"{index}".encode(),
                    self._intern_record(experiment, reference, pub, itxn),
                )
                records.append(
                    self._record_row(sample, len(phenotype.protein_abundance))
                )
        env.close()
        interned_env.close()
        if len(records) != EXPECTED_PROTEOME_RECORDS:
            raise RuntimeError(
                f"{len(records)} records, the module states {EXPECTED_PROTEOME_RECORDS}"
            )
        self._write_ledgers(release, records)
        pd.DataFrame(
            [protein.model_dump(exclude={"abundance"}) for protein in release.proteins]
        ).to_csv(osp.join(self.preprocess_dir, "protein_identifiers.csv"), index=False)
        log.info(
            "Yu 2021 sheet 1b: %d culture records x %d protein rows",
            len(records),
            len(release.proteins),
        )


@register_dataset
class AminoAcidYu2021Dataset(_Yu2021Dataset):
    """Intracellular amino acids (µmol/gDW), one record per chemostat culture."""

    organism = Organism.scerevisiae
    #: Every record is the unedited strain and the phenotype is keyed by amino acid,
    #: so the gene set is legitimately empty.
    has_gene_perturbations: ClassVar[bool] = False

    def __init__(self, root: str = AMINO_ACID_ROOT_REL, **kwargs: Any) -> None:
        """Initialize at the amino acid store's root."""
        super().__init__(root, **kwargs)

    @property
    def experiment_class(self) -> type[Experiment]:
        """Experiment schema class produced by this dataset."""
        return MetaboliteExperiment

    @property
    def reference_class(self) -> type[ExperimentReference]:
        """Experiment-reference schema class produced by this dataset."""
        return MetaboliteExperimentReference

    @post_process
    def process(self) -> None:
        """Build one amino acid record per culture of sheet 1d and write the LMDB."""
        release = self._read()
        by_id = {sample.sample_id: sample for sample in release.samples}
        genome = reference_genome()
        reference_environment = build_environment(by_id[REFERENCE_SAMPLES[0]])
        pub = publication()
        os.makedirs(self.processed_dir, exist_ok=True)
        env, interned_env = self._open_write_lmdb(osp.join(self.processed_dir, "lmdb"))
        records: list[dict[str, Any]] = []
        with env.begin(write=True) as txn, interned_env.begin(write=True) as itxn:
            for index, sample_id in enumerate(
                tqdm(release.amino_acid_samples, desc="yu2021 1d")
            ):
                sample = by_id[sample_id]
                phenotype = amino_acid_phenotype(release.amino_acids, sample_id)
                experiment = MetaboliteExperiment(
                    dataset_name=self.name,
                    genotype=Genotype(perturbations=[]),
                    environment=build_environment(sample),
                    phenotype=phenotype,
                )
                reference = MetaboliteExperimentReference(
                    dataset_name=self.name,
                    genome_reference=genome,
                    environment_reference=reference_environment,
                    phenotype_reference=amino_acid_reference_phenotype(
                        release.amino_acids, list(phenotype.metabolite_level)
                    ),
                )
                txn.put(
                    f"{index}".encode(),
                    self._intern_record(experiment, reference, pub, itxn),
                )
                records.append(
                    {
                        **self._record_row(sample, len(phenotype.metabolite_level)),
                        "sheet_1d_column": release.amino_acid_columns[sample_id],
                    }
                )
        env.close()
        interned_env.close()
        if len(records) != EXPECTED_AMINO_ACID_RECORDS:
            raise RuntimeError(
                f"{len(records)} records, the module states "
                f"{EXPECTED_AMINO_ACID_RECORDS}"
            )
        self._write_ledgers(release, records)
        log.info(
            "Yu 2021 sheet 1d: %d culture records x %d amino acids, %d NA cells",
            len(records),
            len(release.amino_acids),
            release.amino_acid_na_cells,
        )


# --------------------------------------------------------------------------- #
# Verification of a built store
# --------------------------------------------------------------------------- #
#: Store basename -> the phenotype value map of the two stores this module builds.
STORE_LABEL_KEYS: dict[str, str] = {
    osp.basename(PROTEOME_ROOT_REL): "protein_abundance",
    osp.basename(AMINO_ACID_ROOT_REL): "metabolite_level",
}
VERIFY_METHODS: dict[str, str] = {
    "protein_abundance": (
        "TMT-labeled MS intensities scaled to absolute fmol/mgDW (iBAQ, UPS2-anchored); "
        "one record per chemostat culture of sheet 1b keyed by the released UniProt "
        "accessions, vs the mean of the three carbon-limited NH4 0.1 /h cultures"
    ),
    "metabolite_level": (
        "aTRAQ LC-MS intracellular amino acids (umol/gDW); one record per chemostat "
        "culture of sheet 1d, an NA cell an absent key, vs the mean of the three "
        "carbon-limited NH4 0.1 /h cultures"
    ),
}


def _released_values(release: Release, label_key: str) -> dict[int, dict[str, float]]:
    """Sample id -> the released value map of the store's sheet."""
    if label_key == "protein_abundance":
        return {
            sample.sample_id: dict(
                protein_phenotype(release.proteins, sample.sample_id).protein_abundance
            )
            for sample in release.samples
        }
    return {
        sample_id: dict(
            amino_acid_phenotype(release.amino_acids, sample_id).metabolite_level
        )
        for sample_id in release.amino_acid_samples
    }


def _reference_values(
    release: Release, label_key: str, keys: Sequence[str]
) -> dict[str, float]:
    """The reference cultures' mean the loader states for a record with ``keys``."""
    if label_key == "protein_abundance":
        return dict(protein_reference_phenotype(release.proteins).protein_abundance)
    return dict(
        amino_acid_reference_phenotype(release.amino_acids, keys).metabolite_level
    )


def check_values_match_release(
    records: Sequence[Mapping[str, Any]], release: Release, label_key: str
) -> list[LevelResult]:
    """L1-L3 against the workbook: cultures, cells, environments, the reference mean."""
    released = _released_values(release, label_key)
    by_id = {sample.sample_id: sample for sample in release.samples}
    stored_ids = [
        int(rec["experiment"]["phenotype"]["replicate_id"]) for rec in records
    ]
    cultures_hold = sorted(stored_ids) == sorted(released)
    n_cells = 0
    bad_cells = 0
    bad_environments = 0
    bad_references = 0
    perturbed = 0
    for rec, sample_id in zip(records, stored_ids, strict=True):
        if sample_id not in released:
            continue
        stored = rec["experiment"]["phenotype"][label_key]
        n_cells += len(stored)
        if stored != released[sample_id]:
            bad_cells += 1
        environment = Environment.model_validate(rec["experiment"]["environment"])
        if environment != build_environment(by_id[sample_id]):
            bad_environments += 1
        reference = rec["reference"]["phenotype_reference"][label_key]
        if reference != _reference_values(release, label_key, list(stored)):
            bad_references += 1
        if rec["experiment"]["genotype"]["perturbations"]:
            perturbed += 1
    n_released_cells = sum(len(values) for values in released.values())
    return [
        LevelResult(
            level=Level.L1,
            name="one_record_per_released_culture",
            passed=cultures_hold,
            message=(
                f"{len(stored_ids)} records, {len(released)} released cultures; the "
                "sample ids "
                + ("are the same set, one record each" if cultures_hold else "differ")
            ),
            details={"n_records": len(stored_ids), "n_released": len(released)},
        ),
        LevelResult(
            level=Level.L2,
            name="values_match_release",
            passed=bad_cells == 0 and n_cells == n_released_cells,
            message=(
                f"{n_cells} stored cells against {n_released_cells} released; "
                f"{bad_cells} records differ from their released column"
            ),
            details={
                "n_stored_cells": n_cells,
                "n_released_cells": n_released_cells,
                "n_bad_records": bad_cells,
            },
        ),
        LevelResult(
            level=Level.L3,
            name="environment_is_the_released_culture_condition",
            passed=bad_environments == 0,
            message=(
                f"{bad_environments} records whose environment is not the sheet 1a "
                "feed and dilution rate of their culture"
            ),
            details={"n_bad": bad_environments},
        ),
        LevelResult(
            level=Level.L3,
            name="reference_is_the_reference_culture_mean",
            passed=bad_references == 0,
            message=(
                f"{bad_references} records whose reference is not the mean of cultures "
                f"{list(REFERENCE_SAMPLES)}"
            ),
            details={"n_bad": bad_references},
        ),
        LevelResult(
            level=Level.L3,
            name="every_genotype_is_the_unedited_strain",
            passed=perturbed == 0,
            message=f"{perturbed} records carry a perturbation; the release has none",
            details={"n_perturbed": perturbed},
        ),
    ]


def check_paired_cultures(
    records: Sequence[Mapping[str, Any]], sibling: Sequence[Mapping[str, Any]]
) -> LevelResult:
    """L4: a culture both stores hold is one culture, with one environment.

    The proteome and the amino acids were measured on the same chemostat cultures, so
    a sample id the two stores share must carry the same environment in both.
    """

    def environments(rows: Sequence[Mapping[str, Any]]) -> dict[str, str]:
        return {
            str(rec["experiment"]["phenotype"]["replicate_id"]): json.dumps(
                rec["experiment"]["environment"], sort_keys=True, default=str
            )
            for rec in rows
        }

    ours, theirs = environments(records), environments(sibling)
    shared = sorted(set(ours) & set(theirs), key=int)
    differing = [sample for sample in shared if ours[sample] != theirs[sample]]
    return LevelResult(
        level=Level.L4,
        name="paired_store_cultures_agree",
        passed=bool(shared) and not differing,
        message=(
            f"{len(shared)} cultures are in both Yu 2021 stores; {len(differing)} "
            "carry different environments"
        ),
        details={"n_shared": len(shared), "differing": differing},
    )


def verify_build(
    dataset_root: str, *, data_root: str | None = None
) -> VerificationReport:
    """L0-L4 report for a built Yu 2021 store, chosen by the root's basename.

    L4 compares the store with its sibling (the other sheet of the same cultures) and
    is added when the sibling is built beside it. No rule reads an annotation: every
    record is the unedited strain and the proteome is keyed by released accessions, so
    ``data_root`` (the parameter every ``verify_build`` takes) is not read.
    """
    from torchcell.verification.metabolite import verify_metabolite_dataset
    from torchcell.verification.protein import verify_protein_dataset
    from torchcell.verification.runners import load_records

    name = osp.basename(osp.normpath(dataset_root))
    if name not in STORE_LABEL_KEYS:
        raise ValueError(
            f"{dataset_root} is not a Yu 2021 store ({sorted(STORE_LABEL_KEYS)})"
        )
    label_key = STORE_LABEL_KEYS[name]
    records = load_records(dataset_root)
    provenance = Provenance(
        source_uri=DATA_SOURCE_URL,
        citation_key=CITATION_KEY,
        sha256=DATA_SHA256,
        method=VERIFY_METHODS[label_key],
        page=f"eLife 10:e65722; Supplementary File 1 ({DATA_FILENAME})",
    )
    if label_key == "protein_abundance":
        report = verify_protein_dataset(
            records,
            dataset_name=name,
            provenance=provenance,
            expected_count=EXPECTED_PROTEOME_RECORDS,
        )
    else:
        report = verify_metabolite_dataset(
            records,
            dataset_name=name,
            provenance=provenance,
            expected_count=EXPECTED_AMINO_ACID_RECORDS,
            reference_centered=False,
            environment_keyed=True,
        )
    verify_raw_files(osp.join(dataset_root, "raw"), {DATA_FILENAME: DATA_SHA256})
    release = read_release(osp.join(dataset_root, "raw", DATA_FILENAME))
    for result in check_values_match_release(records, release, label_key):
        report.add(result)
    (sibling_name,) = set(STORE_LABEL_KEYS) - {name}
    sibling_root = osp.join(osp.dirname(osp.normpath(dataset_root)), sibling_name)
    if osp.exists(osp.join(sibling_root, "processed", "lmdb")):
        report.add(check_paired_cultures(records, load_records(sibling_root)))
    return report
