# torchcell/datasets/ecoli/taniguchi2010
# [[torchcell.datasets.ecoli.taniguchi2010]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/datasets/ecoli/taniguchi2010
# Test file: tests/torchcell/datasets/ecoli/test_taniguchi2010.py
"""Taniguchi 2010 single-cell protein copy numbers of a YFP-fusion library.

Taniguchi et al. 2010 (Science 329:533, doi 10.1126/science.1188308, citation key
``taniguchiQuantifyingColiProteome2010``) converted the C-terminal affinity tags of an
existing chromosomally tagged E. coli library to Venus (YFP) translational fusions and
imaged 1,018 sequence-confirmed strains with single-molecule sensitivity. One dataset
class, :class:`ProteinCopyNumberTaniguchi2010Dataset`, serves every row of Table S6 as
a :class:`ProteinFluorescenceExperiment`.

WHAT A RECORD IS. One library strain: the gene named by Table S6's ``B Number`` carries
a C-terminal Venus fusion with a chloramphenicol-resistance cassette at its own
chromosomal locus (a :class:`MarkedAllelePerturbation`), grown in M9 glucose with amino
acids and vitamins at 30 C. The phenotype stores three released numbers of that
strain's live-cell protein distribution:

- ``Mean_Protein`` -> ``protein_fluorescence``: the mean of the single-cell
  distribution, in YFP copies per average cell volume (integrated fluorescence
  normalized by cell volume, autofluorescence deconvolved, divided by the
  single-molecule fluorescence count).
- ``SD_Protein`` -> ``protein_fluorescence_uncertainty`` with type ``sample_sd`` and
  ``sample_unit = cell``: the standard deviation of the same single-cell distribution.
- ``Mean err_Protein`` -> ``protein_fluorescence_se``: the bootstrap error of the mean
  the source prints, stored as released and not derived from the SD, because the number
  of cells behind each strain is not released (the SOM gives only "500-20,000 cells"),
  which is a typed gap on ``n_samples``.

It is ``ProteinFluorescencePhenotype`` and not ``ProteinAbundancePhenotype`` because
the physical measurement is the fluorescence of a fluorescent-protein fusion read by
microscopy, which that leaf holds whatever the calibration; the calibration to copies
is stated in ``signal_units``.

THE GENOME NEVER GATES A RECORD. Identifiers are stored as released: the b-number in
``systematic_gene_name`` under the MG1655 b-number namespace the release writes them
in, and the ``Gene Name`` cell verbatim (84 rows repeat the b-number there). The
strains are DY330 derivatives (W3110 plus edits); no annotation is read to decide
whether a row exists or how it is keyed.

COUNTS. Table S6 holds 1,018 data rows and 1,018 distinct b-numbers; 1,018 records are
stored. Nothing is dropped.

WHAT THE RELEASE CARRIES THAT THIS CLASS DOES NOT STORE, with counts, because a
held-out value is never silent. All are further columns of the same 1,018 Table S6
rows or other tables, each a different measurement that would be its own loader:

- Protein noise parameters, 1,018 strains: ``SD err``, ``Noise`` (sigma^2/mu^2),
  ``A``, ``B`` (gamma-distribution parameters) with their errors and ``p(Gamma)``.
  A distribution-shape measurement, not a level; the closest schema symbol is the
  ``ProteinNoisePhenotype`` of open pull request #1388, which holds a coefficient of
  variation and would need a squared-CV scale and gamma-parameter fields.
- Localization, 1,018 strains: ``Edge/Inside`` and ``Spot%`` with their deviations.
  Two scores of different kinds, which ``SubcellularLocalizationPhenotype`` (one
  ``score_type`` per record, no deviation field) does not hold as released.
- Single-molecule FISH of the yfp mRNA, 137 strains: mean, noise and Fano factor with
  errors; the fixed-cell protein mean and noise of the same 137 strains (the table
  states neither the unit of the fixed-cell column nor the kind of its error); and
  the single-cell mRNA-protein correlation of the same 137.
- RNA-seq of the untagged DY330 strain: mean mRNA level for 841 genes, and mRNA
  lifetime with the derived ``A`` and ``B`` for 585. The reads are GEO GSE21341, a
  separate deposit.
- Table S1 (4,431 genes, the list of strains measured, no measurement), Table S2 (25
  parameter-by-parameter correlations) and Table S3 (446 rows of per-category
  medians and Z scores): analyses over genes, not per-strain measurements. Table S4
  (three strains' real-time burst parameters, printed in the SOM text). Table S5
  (740 genetic interactions republished from Butland 2008 beside ``Mean_Protein``).
- The ``Class`` (essentiality, from a cited annotation) and ``Description`` columns:
  annotation text, not a measurement.

THE REFERENCE is the fluorophore-free control whose autofluorescence distribution the
authors deconvolved from every strain's distribution. Its distribution is not
released; on the released scale (YFP copies, autofluorescence removed) a strain with
no YFP reads zero by construction, which is the value the reference phenotype states.
"""

from __future__ import annotations

import logging
import os
import os.path as osp
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, ClassVar, Final, Literal

import xlrd
from dotenv import load_dotenv
from pydantic import BaseModel, ConfigDict

from torchcell.data import (
    ExperimentDataset,
    Organism,
    link_verified,
    post_process,
    verify_raw_files,
)
from torchcell.datamodels.compound_identity import resolved_compound
from torchcell.datamodels.media import M9
from torchcell.datamodels.schema import (
    BacterialGeneNamespace,
    ComponentDefinition,
    Compound,
    Concentration,
    ConcentrationUnit,
    Environment,
    Experiment,
    ExperimentReference,
    Genotype,
    MarkedAllelePerturbation,
    Media,
    MediaComponent,
    MediaComponentRole,
    ProteinFluorescenceExperiment,
    ProteinFluorescenceExperimentReference,
    ProteinFluorescencePhenotype,
    ProteinFluorescenceQuantity,
    Publication,
    ReferenceGenome,
    ReporterReadout,
    SampleUnit,
    StrainBackground,
    Temperature,
    UncertaintyType,
)
from torchcell.datasets.bacteria_common import assembly_reference
from torchcell.datasets.dataset_registry import register_dataset
from torchcell.verification.report import Provenance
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
CITATION_KEY: Final = "taniguchiQuantifyingColiProteome2010"
DOI: Final = "10.1126/science.1188308"
TITLE: Final = (
    "Quantifying E. coli Proteome and Transcriptome with Single-Molecule Sensitivity "
    "in Single Cells"
)

RAW_DIR_REL: Final = f"torchcell-raw/{CITATION_KEY}"
DATASET_SLUG: Final = "protein_copy_number_taniguchi2010"
DEV_TREE_RELPATH: Final = f"data/torchcell/{DATASET_SLUG}"

#: Table S6 as deposited (``1188308_supp_tables.zip`` member, unpacked under
#: ``si/si2/``; manual_browser provenance in the mirror's ``si/DEPOSIT.md``).
TABLE_S6_FILE: Final = "si/si2/TableS6.xls"
TABLE_S6_SHA256: Final = (
    "c170d9b14e9d6e446eb05602b7d8b7f9dbb3686b29718b037a92878ba495b197"
)
RAW_PINS: Final = {TABLE_S6_FILE: TABLE_S6_SHA256}
EXPECTED_RECORDS: Final = 1018

#: The OCR texts every quote below is a verbatim substring of.
PAPER_MD: Final = "paper.md"
PAPER_MD_SHA256: Final = (
    "f2a69dffa58b3dc98e807681e400af389a9daee71ad8626c8b0dabeae1fd10e3"
)
SOM_MD: Final = "si/si1.md"
SOM_MD_SHA256: Final = (
    "df8a03bbfa48458a0c52d9ef6f7e49f602630931eb8739378d1f9c85c4e61e74"
)

#: The release writes b-numbers, the MG1655 annotation's identifiers; they are stored
#: in the namespace they are written in, whatever the host.
NAMESPACE: BacterialGeneNamespace = "ecoli_k12_mg1655_bnumber"
REFERENCE_STRAIN: Literal["W3110"] = "W3110"
ASSEMBLY_SET: Final = "ecoli_K12_W3110_ASM1024v1"
HOST_STRAIN: Final = "DY330"

REPORTER: Final = "Venus"
CASSETTE: Final = "CAM"
COLLECTION: Final = "chromosomal YFP fusion library"
TEMPERATURE_C: Final = 30.0
GLUCOSE_PERCENT: Final = 0.4

#: The released columns this class reads, by their Table S6 header.
COL_GENE_NAME: Final = "Gene Name"
COL_B_NUMBER: Final = "B Number"
COL_MEAN: Final = "Mean_Protein"
COL_MEAN_ERR: Final = "Mean err_Protein"
COL_SD: Final = "SD_Protein"
READ_COLUMNS: Final = (COL_GENE_NAME, COL_B_NUMBER, COL_MEAN, COL_MEAN_ERR, COL_SD)
#: Table S6 has 35 columns; the header row is checked for this width.
N_COLUMNS: Final = 35

SIGNAL_UNITS: Final = (
    "YFP (Venus) protein copies per average cell volume: the mean of the strain's "
    "single-cell distribution of integrated fluorescence normalized by cell volume, "
    "with autofluorescence removed by deconvolution, divided by the single-molecule "
    "fluorescence count (Table S6 column 'Mean_Protein'); the uncertainty is the "
    "standard deviation of the same distribution ('SD_Protein') and the standard "
    "error is the released bootstrap error of the mean ('Mean err_Protein')"
)


# --------------------------------------------------------------------------- #
# Verbatim source quotes (audit anchors)
# --------------------------------------------------------------------------- #
def _quote(
    value: Any, source: Literal["paper", "som"], quote: str, note: str | None = None
) -> SourcedValue:
    """A value justified by a verbatim substring of the pinned paper or SOM text."""
    uri, sha = (
        (PAPER_MD, PAPER_MD_SHA256) if source == "paper" else (SOM_MD, SOM_MD_SHA256)
    )
    return SourcedValue(
        value=value,
        provenance=Provenance(source_uri=uri, citation_key=CITATION_KEY, sha256=sha),
        quote=quote,
        note=note,
    )


Q_LIBRARY: Final = _quote(
    EXPECTED_RECORDS,
    "paper",
    "Out of the 1400 strains attempted, 1018 strains were confirmed by sequencing and "
    "showed no significant growth defects.",
)
Q_FUSION: Final = _quote(
    "C",
    "paper",
    "We converted the C-terminal tags of an existing chromosomally affinity-tagged "
    "$E$ coli library (19, 20) to yfp translational fusions using λ-RED "
    "recombination (21)",
    note="the OCR text writes the genus abbreviation as '$E$ coli'",
)
Q_PARENT_LIBRARY: Final = _quote(
    "affinity-tagged library of refs. 19 and 20",
    "paper",
    "We converted the C-terminal tags of an existing chromosomally affinity-tagged",
    note="refs. 19 and 20 are Butland 2005 and Hu 2009, whose tagged strains were "
    "built in DY330 (W3110 background); neither is mirrored, and the host gate "
    "(torchcell/candidates/gates.py, W3110 token) records their statements",
)
Q_VENUS: Final = _quote(
    REPORTER,
    "paper",
    "the yellow fluorescent protein used in the paper is the Venus variant",
)
Q_UNITS: Final = _quote(
    "copies per average cell volume",
    "paper",
    "to determine the protein concentration (copy numbers per average cell volume)",
)
Q_CASSETTE: Final = _quote(
    CASSETTE, "som", "(CAM) resistence cassette was prepared with Platinum PCR Supermix"
)
Q_HOST: Final = _quote(
    HOST_STRAIN,
    "som",
    "DY330 cells were grown in M9 media",
    note="the SOM names DY330 as the untagged strain grown for RNA-seq under the "
    "library's condition",
)
Q_MEDIUM: Final = _quote(
    "M9 + 0.4% glucose + amino acids + vitamins",
    "som",
    "inoculated into M9 media supplemented with 0.4 % glucose, amino acids and "
    "vitamin with 1:400 dilution",
)
Q_TEMPERATURE: Final = _quote(
    TEMPERATURE_C, "som", r"The cells were incubated at $30^{\circ}\mathrm{C}$"
)
Q_AERATION: Final = _quote(
    "aerobic",
    "som",
    "were placed on the side in a shaker to provide sufficient aeration",
)
Q_CELLS: Final = _quote(
    "500-20,000 cells",
    "som",
    "Typically, 10 sets of image were acquired per channel, resulting in 500-20,000 "
    "cells observation.",
)
Q_INTEGRATED: Final = _quote(
    ProteinFluorescenceQuantity.total_intensity_per_cell.value,
    "som",
    "The integrated fluorescence intensity within the entire cell area was obtained "
    "for each cell and was normalized by cell volume",
)
Q_AUTOFLUORESCENCE: Final = _quote(
    "autofluorescence deconvolved",
    "som",
    "The auto-fluorescence distribution, obtained from cells lacking fluorophore, was "
    "deconvoluted from the resulting fluorescence distribution to provide the true "
    "protein fluorescence distribution",
)
Q_COPIES: Final = _quote(
    "copy numbers",
    "som",
    "We divided the obtained fluorescence count by the single molecule fluorescence, "
    "measured as described in Supplementary data section 1, to obtain copy numbers.",
)
Q_BOOTSTRAP: Final = _quote(
    UncertaintyType.bootstrap_se.value,
    "som",
    "The errors of these parameters were provided by a bootstrap resampling method "
    "with 1,000 samples.",
)
Q_SEM: Final = _quote(
    "SEM by bootstrap",
    "som",
    "Error bars represent SEM, which are calculated by bootstrapping for the data "
    "analysis procedure.",
)
Q_TABLE_S6: Final = _quote(
    "Table S6",
    "som",
    "**Table S6. List of a and b values and other parameters determined in this "
    "work.**",
)

#: Every sourced statement of this loader, keyed for the dataset note and the tests.
SOURCED_VALUES: Final[dict[str, SourcedValue]] = {
    "library": Q_LIBRARY,
    "fusion": Q_FUSION,
    "parent_library": Q_PARENT_LIBRARY,
    "reporter": Q_VENUS,
    "units": Q_UNITS,
    "cassette": Q_CASSETTE,
    "host": Q_HOST,
    "medium": Q_MEDIUM,
    "temperature": Q_TEMPERATURE,
    "aerobicity": Q_AERATION,
    "cells_per_strain": Q_CELLS,
    "quantity": Q_INTEGRATED,
    "autofluorescence": Q_AUTOFLUORESCENCE,
    "copies": Q_COPIES,
    "error": Q_BOOTSTRAP,
    "error_is_sem": Q_SEM,
    "table": Q_TABLE_S6,
}


# --------------------------------------------------------------------------- #
# Reading Table S6
# --------------------------------------------------------------------------- #
class StrainRow(BaseModel):
    """One Table S6 row: a library strain's identity and live-cell protein level."""

    model_config = ConfigDict(frozen=True)

    gene_name: str
    b_number: str
    mean: float
    mean_err: float
    sd: float


def sheet_rows(path: str | Path) -> list[list[Any]]:
    """Every row of the workbook's one sheet, header first, as cell values."""
    book = xlrd.open_workbook(str(path))
    sheet = book.sheet_by_index(0)
    return [sheet.row_values(i) for i in range(sheet.nrows)]


def parse_rows(rows: Sequence[Sequence[Any]]) -> list[StrainRow]:
    """Parse the header and every data row of Table S6, in file order.

    The columns are found by header name, never by position. A row is refused, not
    skipped, when an identity or value cell is empty: the release has none such, so one
    appearing means the file is not the pinned table.
    """
    header = [str(cell).strip() for cell in rows[0]]
    if len(header) != N_COLUMNS:
        raise RuntimeError(f"Table S6 header has {len(header)} columns, not 35")
    index = {name: header.index(name) for name in READ_COLUMNS}
    out: list[StrainRow] = []
    for number, cells in enumerate(rows[1:], start=2):
        gene_name = cells[index[COL_GENE_NAME]]
        b_number = cells[index[COL_B_NUMBER]]
        values = [cells[index[name]] for name in (COL_MEAN, COL_MEAN_ERR, COL_SD)]
        if not all(isinstance(cell, str) and cell for cell in (gene_name, b_number)):
            raise RuntimeError(f"Table S6 row {number}: an identity cell is empty")
        if not all(isinstance(value, float) for value in values):
            raise RuntimeError(f"Table S6 row {number}: a value cell is not a number")
        out.append(
            StrainRow(
                gene_name=gene_name,
                b_number=b_number,
                mean=values[0],
                mean_err=values[1],
                sd=values[2],
            )
        )
    return out


def read_table(path: str | Path) -> list[StrainRow]:
    """The 1,018 released strains of Table S6; any other count is refused."""
    rows = parse_rows(sheet_rows(path))
    if len(rows) != EXPECTED_RECORDS:
        raise RuntimeError(
            f"Table S6 read {len(rows)} rows, not the {EXPECTED_RECORDS} released"
        )
    return rows


def released_triplets(
    rows: Sequence[StrainRow],
) -> dict[tuple[str, str, str, str], list[tuple[float, float | None, int | None]]]:
    """Every released (mean, SD, cell count) of Table S6, keyed as the verifier keys.

    The key is (b-number, per-cell quantity, signal units, growth-environment
    signature); the cell count is None on every row because the release has none.
    """
    from torchcell.verification.protein_fluorescence import environment_signature

    signature = environment_signature(environment().model_dump())
    quantity = ProteinFluorescenceQuantity.total_intensity_per_cell.value
    out: dict[
        tuple[str, str, str, str], list[tuple[float, float | None, int | None]]
    ] = {}
    for row in rows:
        key = (row.b_number, quantity, SIGNAL_UNITS, signature)
        out.setdefault(key, []).append((row.mean, row.sd, None))
    return out


# --------------------------------------------------------------------------- #
# Record construction (no genome tier is read here)
# --------------------------------------------------------------------------- #
def genotype(row: StrainRow) -> Genotype:
    """The strain's one edit: a C-terminal Venus fusion with the CAM cassette.

    ``allele_effect`` is ``not_stated``: the paper says the confirmed strains "showed
    no significant growth defects", a statement about growth of the set, not about each
    fusion protein's function.
    """
    return Genotype(
        perturbations=[
            MarkedAllelePerturbation(
                systematic_gene_name=row.b_number,
                perturbed_gene_name=row.gene_name,
                gene_namespace=NAMESPACE,
                cassette=CASSETTE,
                tag=REPORTER,
                terminus="C",
                allele_effect="not_stated",
                collection=COLLECTION,
            )
        ]
    )


def _unstated_mix(name: str, role: MediaComponentRole) -> MediaComponent:
    """A supplement the SOM names as a group, with no members and no amounts."""
    return MediaComponent(
        compound=Compound(name=name),
        role=role,
        definition=ComponentDefinition.composition_deferred,
        provenance=[Q_MEDIUM],
        note="the SOM names the supplement only as a group and cites no recipe, so "
        "neither its members nor their amounts are stated",
    )


def medium() -> Media:
    """M9 with 0.4% glucose, amino acids and vitamins, as the SOM states it."""
    return Media(
        name="M9 with 0.4% glucose, amino acids and vitamins, amounts of the salts "
        "and supplements not stated (Taniguchi 2010), liquid",
        state="liquid",
        is_synthetic=True,
        base_medium="M9",
        components=[
            *(
                MediaComponent(
                    compound=component.compound,
                    role=component.role,
                    concentration=None,
                    provenance=[Q_MEDIUM],
                    note="an M9 salt; the SOM writes 'M9 media' and prints no amount, "
                    "so none is asserted here",
                )
                for component in M9.components
            ),
            MediaComponent(
                compound=resolved_compound("D-glucose"),
                role=MediaComponentRole.carbon_source,
                concentration=Concentration(
                    value=GLUCOSE_PERCENT, unit=ConcentrationUnit.percent_w_v
                ),
                provenance=[Q_MEDIUM],
                note="the SOM writes 0.4 % with no w/v or v/v marker and glucose is a "
                "solid, so it is read as w/v",
            ),
            _unstated_mix("amino acids", MediaComponentRole.amino_acid),
            _unstated_mix("vitamin", MediaComponentRole.vitamin),
        ],
        provenance=[Q_MEDIUM],
    )


def environment() -> Environment:
    """The one growth condition of every library strain: M9 glucose at 30 C, aerated."""
    return Environment(
        media=medium(),
        temperature=Temperature(value=TEMPERATURE_C),
        aerobicity="aerobic",
    )


def _cell_count_gap() -> ProvenanceGap:
    """The number of cells behind each strain's distribution is not released."""
    return ProvenanceGap(
        field="n_samples",
        reason=ProvenanceGapReason.not_released_by_primary,
        looked_in=Provenance(
            source_uri=SOM_MD,
            citation_key=CITATION_KEY,
            sha256=SOM_MD_SHA256,
            method="Scanning measurement; Parameters obtained from the automated "
            "image analysis; the 35 columns of Table S6",
        ),
        note="the image analysis determined the 'Number of analyzed cells' per strain "
        "but Table S6 has no such column; the SOM states only the range '500-20,000 "
        "cells' per channel, so the standard error is the released bootstrap error of "
        "the mean rather than a value derived from the SD",
    )


def phenotype(row: StrainRow) -> ProteinFluorescencePhenotype:
    """The strain's released mean, cell-to-cell SD and bootstrap error of the mean."""
    return ProteinFluorescencePhenotype(
        protein_fluorescence=row.mean,
        protein_fluorescence_se=row.mean_err,
        protein_fluorescence_uncertainty=row.sd,
        protein_fluorescence_uncertainty_type=UncertaintyType.sample_sd,
        n_samples=None,
        sample_unit=SampleUnit.cell,
        quantity=ProteinFluorescenceQuantity.total_intensity_per_cell,
        tagged_protein=row.b_number,
        reporter_gene=REPORTER,
        readout=ReporterReadout.microscopy_fluorescence,
        signal_units=SIGNAL_UNITS,
        provenance_gaps=[_cell_count_gap()],
    )


def reference_phenotype() -> ProteinFluorescencePhenotype:
    """The fluorophore-free control: zero YFP copies on the released scale.

    The control's autofluorescence distribution was deconvolved from every strain's
    distribution and is not released. The released scale is YFP copies after that
    removal, on which a strain carrying no YFP is zero by construction; its spread and
    cell count are typed gaps.
    """
    return ProteinFluorescencePhenotype(
        protein_fluorescence=0.0,
        quantity=ProteinFluorescenceQuantity.total_intensity_per_cell,
        tagged_protein=None,
        reporter_gene=REPORTER,
        readout=ReporterReadout.microscopy_fluorescence,
        signal_units=SIGNAL_UNITS
        + "; this record is the fluorophore-free control, whose autofluorescence was "
        "deconvolved from every strain, so it is zero YFP copies by construction",
        provenance_gaps=[
            ProvenanceGap(
                field=field,
                reason=ProvenanceGapReason.not_released_by_primary,
                looked_in=Provenance(
                    source_uri=SOM_MD,
                    citation_key=CITATION_KEY,
                    sha256=SOM_MD_SHA256,
                    method="Determination of protein copy number distribution",
                ),
                note="the autofluorescence distribution 'obtained from cells lacking "
                "fluorophore' is used for the deconvolution and not released",
            )
            for field in (
                "protein_fluorescence_uncertainty",
                "protein_fluorescence_uncertainty_type",
                "protein_fluorescence_se",
                "n_samples",
                "sample_unit",
            )
        ],
    )


def host_background() -> StrainBackground:
    """DY330, the W3110 derivative the tagged library was built in.

    No allele is typed and no genotype string is stored: the papers that state DY330's
    genotype (Yu 2000, Hu 2009) are not mirrored, and the genome never gates a record.
    """
    return StrainBackground(
        name=HOST_STRAIN,
        reference_strain=REFERENCE_STRAIN,
        assembly_set=ASSEMBLY_SET,
        parents=["W3110"],
        construction=(
            "lambda-Red recombineering strain in which the affinity-tagged library of "
            "Butland 2005 and Hu 2009 was built; each tag was converted here to a "
            "C-terminal Venus fusion"
        ),
        alleles=[],
        provenance=[Q_HOST, Q_PARENT_LIBRARY],
    )


def host_reference(data_root: str | None = None) -> ReferenceGenome:
    """The DY330 background pinned to the W3110 assembly."""
    return assembly_reference(
        REFERENCE_STRAIN, background=host_background(), data_root=data_root
    )


def experiment(dataset_name: str, row: StrainRow) -> ProteinFluorescenceExperiment:
    """One library strain's record: fusion genotype, growth condition, protein level."""
    return ProteinFluorescenceExperiment(
        dataset_name=dataset_name,
        genotype=genotype(row),
        environment=environment(),
        phenotype=phenotype(row),
    )


def reference(
    dataset_name: str, data_root: str | None = None
) -> ProteinFluorescenceExperimentReference:
    """The shared reference: DY330 on W3110, the same medium, the YFP-free control."""
    return ProteinFluorescenceExperimentReference(
        dataset_name=dataset_name,
        genome_reference=host_reference(data_root),
        environment_reference=environment(),
        phenotype_reference=reference_phenotype(),
    )


class BuildAccounting(BaseModel):
    """What the build read, what it kept and what it declined, written to preprocess."""

    dataset: str
    source_rows: int
    kept_records: int
    dropped_records: int
    distinct_b_numbers: int
    notes: list[str]

    def check(self) -> None:
        """Every Table S6 row is a record; nothing is dropped."""
        if self.kept_records + self.dropped_records != self.source_rows:
            raise RuntimeError(
                f"{self.kept_records} kept + {self.dropped_records} dropped is not the "
                f"{self.source_rows} source rows"
            )
        if self.dropped_records != 0:
            raise RuntimeError("this build declines no released row")


def _link_mirror_files(raw_dir: str, data_root: str | None = None) -> None:
    """Link each pinned file into ``raw/`` after verifying its sha256."""
    root = Path(data_root or os.environ["DATA_ROOT"]) / RAW_DIR_REL
    for name, sha in RAW_PINS.items():
        dest = osp.join(raw_dir, name)
        os.makedirs(osp.dirname(dest), exist_ok=True)
        link_verified(root / name, dest, sha)


@register_dataset
class ProteinCopyNumberTaniguchi2010Dataset(ExperimentDataset):
    """Taniguchi 2010 live-cell protein copy numbers of 1,018 YFP-fusion strains."""

    organism = Organism.ecoli

    REFERENCE_STRAIN: ClassVar[Literal["W3110"]] = REFERENCE_STRAIN

    def __init__(
        self,
        root: str = DEV_TREE_RELPATH,
        io_workers: int = 0,
        transform: Callable[..., Any] | None = None,
        pre_transform: Callable[..., Any] | None = None,
        **kwargs: Any,
    ) -> None:
        """Initialize; no genome is read, the released b-numbers are stored as released."""
        super().__init__(root, io_workers, transform, pre_transform, **kwargs)

    @property
    def experiment_class(self) -> type[Experiment]:
        """Experiment schema class produced by this dataset."""
        return ProteinFluorescenceExperiment

    @property
    def reference_class(self) -> type[ExperimentReference]:
        """Experiment-reference schema class produced by this dataset."""
        return ProteinFluorescenceExperimentReference

    @property
    def raw_file_names(self) -> list[str]:
        """The deposited Table S6 workbook."""
        return list(RAW_PINS)

    def download(self) -> None:
        """Link the pinned table into ``raw/`` after verifying its sha256."""
        _link_mirror_files(self.raw_dir)
        log.info("Taniguchi 2010 Table S6 linked into %s", self.raw_dir)

    @post_process
    def process(self) -> None:
        """Build one protein-fluorescence record per Table S6 row; write the LMDB."""
        verify_raw_files(self.raw_dir, RAW_PINS)
        rows = read_table(osp.join(self.raw_dir, TABLE_S6_FILE))
        shared_reference = reference(self.name)
        pub = Publication(doi=DOI, doi_url=f"https://doi.org/{DOI}")

        os.makedirs(self.preprocess_dir, exist_ok=True)
        os.makedirs(self.processed_dir, exist_ok=True)
        env, interned_env = self._open_write_lmdb(osp.join(self.processed_dir, "lmdb"))
        idx = 0
        with env.begin(write=True) as txn, interned_env.begin(write=True) as itxn:
            for row in rows:
                record = experiment(self.name, row)
                txn.put(
                    f"{idx}".encode(),
                    self._intern_record(record, shared_reference, pub, itxn),
                )
                idx += 1
        env.close()
        interned_env.close()

        accounting = BuildAccounting(
            dataset=self.name,
            source_rows=len(rows),
            kept_records=idx,
            dropped_records=len(rows) - idx,
            distinct_b_numbers=len({row.b_number for row in rows}),
            notes=[
                "nothing is dropped: every Table S6 row is one record under its "
                "released b-number and gene name",
                "stored per record: Mean_Protein, SD_Protein (sample SD over cells) "
                "and Mean err_Protein (released bootstrap error of the mean); the "
                "number of cells per strain is not released and is a typed gap",
                "not stored by this class, each a different measurement: the noise "
                "and gamma parameters and localization scores of the same 1,018 rows, "
                "the FISH, fixed-cell and correlation columns of 137 rows, the "
                "RNA-seq columns (841 and 585 rows), and Tables S1 to S5",
            ],
        )
        accounting.check()
        with open(
            osp.join(self.preprocess_dir, "build_accounting.json"), "w"
        ) as handle:
            handle.write(accounting.model_dump_json(indent=2))
        log.info("Taniguchi2010 protein copy numbers: %d records", idx)

    def preprocess_raw(self, df: Any, preprocess: dict[str, Any] | None = None) -> Any:
        """Preprocessing is handled inside process() for this dataset."""
        return df

    def create_experiment(self) -> None:
        """Experiment construction is handled inline in process() for this dataset."""
        raise NotImplementedError


def _build(data_root: str | None = None) -> None:
    """Build the dataset into ``$DATA_ROOT`` and print its record count."""
    load_dotenv()
    root = osp.join(data_root or os.environ["DATA_ROOT"], DEV_TREE_RELPATH)
    dataset = ProteinCopyNumberTaniguchi2010Dataset(root=root)
    log.info("built %d records at %s", len(dataset), root)
    dataset.close_lmdb()


if __name__ == "__main__":
    _build()
