# torchcell/datasets/scerevisiae/flynn2020
# [[torchcell.datasets.scerevisiae.flynn2020]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/datasets/scerevisiae/flynn2020
# Test file: tests/torchcell/datasets/scerevisiae/test_flynn2020.py
"""Flynn 2020 Hsp90 deep mutational scan across six environments.

Flynn, Rossouw, Cote-Hammarlof, Fragata, Mavor, Hollins, Bank & Bolon 2020 (eLife
9:e53810, doi:10.7554/eLife.53810; PMC7069724) saturated the yeast Hsp90 gene (hsp82)
with single amino-acid substitutions on a low-copy plasmid, transformed the barcoded
library into the DBY288 Hsp90 shutoff strain, and competed the pool in bulk under
six conditions. Selection coefficients were fitted from barcode read-count
trajectories with empiricIST and released per (position, amino acid) in two workbooks:

- Figure 1-source data 1 (``si/si1.xlsx``): sheet ``Selection coefficients`` with
  ``s (Standard rep1)`` and ``s (Standard rep2)``.
- Figure 2-source data 1 (``si/si3.xlsx``): sheet ``Selection coefficients`` with
  ``s (Nitrogen Depletion)``, ``s (Salt)``, ``s (Ethanol)``, ``s (Diamide)`` and
  ``s (37°C)``.

RECORD = one released selection coefficient: one (WT aa, position, mutation) row of one
``s (...)`` column, as an ``EnvironmentResponseExperiment``. The two standard-condition
columns are two bulk competitions the release keeps apart, so each is its own record
with ``replicate_id`` ``rep1`` / ``rep2`` (never a mean).

- GENOTYPE: the plasmid-borne Hsp90 allele as a ``GeneAdditionPerturbation`` on an
  episomal replicon, ``variant`` = WT aa + position + mutation exactly as the three
  released cells write them (``A2W``; a stop is ``A2*``; a row whose mutation equals
  the WT residue, the release's wild-type synonyms, is ``A2A``). No construct sequence
  is deposited, so ``placement`` is a typed gap. PLUS the three edits of the DBY288
  shutoff strain every record and the comparator carry, under the names the strain
  genotype releases (no genome is consulted): ``hsp82::leu2`` and ``hsc82::leu2`` as
  ``ReleasedIdentifierPerturbation`` deletions, and ``ho::pgals-hsp82-his3`` as a
  ``PromoterDrivenGeneIntegrationPerturbation``. They are a constant background
  (``BACKGROUND_GENES``).
- ENVIRONMENT: SD-W ("synthetic dextrose lacking tryptophan"), built as the shared
  ``SC`` with tryptophan dropped. The paper states no SD-W recipe; the base is SC
  because a named-nutrient dropout is defined against a synthetic complete medium, and
  that inference is recorded on the medium. One typed edit per stress: 0.8 M NaCl,
  7.5% ethanol, 0.85 mM diamide, ammonium sulfate reduced to 0.0125%, or 37 C in place
  of 30 C. Cultures were kept in log phase.
- PHENOTYPE: ``measurement_type=relative_fitness`` (a growth rate fitted from
  read-count trajectories, relative to a stated reference),
  ``assay_type=pooled_competitive_growth_barcode``. The released ``s`` is stored
  verbatim: 0 = the wild-type sequence, -1 = the average stop codon of that condition
  (``UNITS``). No uncertainty is released. Reference = the wild-type Hsp90 sequence in
  the same strain and condition, ``s = 0`` by the estimator's definition.

COUNTS (``RELEASED_VALUES``, pinned by the data-marked test): 14,868 variant rows per
workbook (708 positions x 21 residues) x 7 columns = 104,076 cells, of which 102,259
hold a number and are stored, and 1,817 hold the string `` --`` and carry no value
("selection coefficients were not calculated for variants with less than 100 reads at
the 0 time point"). A `` --`` cell is counted in ``preprocess/dropped_records.json`` as
a cell with no released value, never as a dropped measurement. The 149 trailing rows
whose first cell is the empty string are spreadsheet padding (and, in ``si3.xlsx``,
eight stray ``COUNTIF`` formula cells in columns X and Y), not data.

NOT STORED, stated so it is never silent: the seven ``Counts - ...`` sheets hold the
codon-level barcode read counts per time point from which the authors fitted ``s``
(44,045 codon rows per sheet; 1,450,335 numeric count cells across the seven sheets).
They are the raw input of the released measurement, not a per-genotype phenotype, and
no served phenotype class holds a read-count trajectory. The second standard replicate
is stored as released for every position, including 679-709, which the authors
"chose ... to exclude ... from analyses that include the second replicate of standard
conditions" without withdrawing the released values. The other figure source-data
workbooks (``si5``, ``si6``, ``si7``) repeat per-variant coefficients of these two cell
for cell, and ``si2`` and ``si4`` are per-position averages
(``experiments/database/scripts/flynn2020_derived_workbooks.py``).

HOST: the paper names the strain ``DBY288`` and gives its genotype but no parent
strain name; the candidate gate resolved the host assembly to S288C R64, which is what
``ReferenceGenome`` carries with ``strain="DBY288"``.
"""

from __future__ import annotations

import json
import logging
import os
import os.path as osp
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import openpyxl
from pydantic import BaseModel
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
from torchcell.datamodels.media import SC, dropout
from torchcell.datamodels.pydant import ModelStrict
from torchcell.datamodels.schema import (
    SGD_S288C_NAMESPACE,
    AssayType,
    Concentration,
    ConcentrationUnit,
    CultureGrowthPhase,
    DoseBasis,
    Environment,
    EnvironmentPerturbationType,
    EnvironmentPhysicalPerturbation,
    EnvironmentResponseExperiment,
    EnvironmentResponseExperimentReference,
    EnvironmentResponsePhenotype,
    Experiment,
    ExperimentReference,
    GeneAdditionPerturbation,
    Genotype,
    Localization,
    MeasurementType,
    Media,
    PhysicalFactor,
    PromoterDrivenGeneIntegrationPerturbation,
    Publication,
    ReferenceGenome,
    ReleasedIdentifierPerturbation,
    ReleasedKind,
    SampleUnit,
    SmallMoleculePerturbation,
    Temperature,
)
from torchcell.datasets.dataset_registry import register_dataset
from torchcell.literature.manifest import Manifest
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

DOI = "10.7554/eLife.53810"
CITATION_KEY = "flynnComprehensiveFitnessMaps2020"
RAW_DIR_REL = f"torchcell-raw/{CITATION_KEY}"
LIBRARY_DIR_REL = f"torchcell-library/{CITATION_KEY}"

#: Figure 1-source data 1 (``elife-53810-fig1-data1.xlsx``): the two standard replicates.
SI1_FILENAME = "si1.xlsx"
SI1_REL = "si/si1.xlsx"
SI1_SHA256 = "8dcee7489a1b76e9dfc15f240e25bb4fde493e3bf4563d55119e10b4002ee8bf"
#: Figure 2-source data 1 (``elife-53810-fig2-data1.xlsx``): the five stress conditions.
SI3_FILENAME = "si3.xlsx"
SI3_REL = "si/si3.xlsx"
SI3_SHA256 = "dd7a1e6329a33833e3479eee994aba1078214714398e722c7cfdc0337fa80e2b"

#: The MinerU OCR of the article in the literature mirror, which every quote is read from.
PAPER_MD = "paper.md"
PAPER_MD_SHA256 = "ff771c550be71e1912e794b7541c02e54097b6e2d70ee7d2ccf2e94d800f32ad"

SHEET = "Selection coefficients"
ID_HEADER = ("WT aa", "position", "mutation")
#: The string the release writes in a cell whose selection coefficient was not computed.
NO_VALUE = " --"
GENE = "hsp82"
STRAIN = "DBY288"
PLASMID = "p414ADH Δter"


def _paper(
    value: Any, quote: str, page: str, *, note: str | None = None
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


_COMPETITION = "Materials and methods, 'Bulk growth competitions'"
_SELECTION = "Materials and methods, 'Determination of selection coefficient'"
_ANALYSIS = "Materials and methods, 'Analysis of bulk competition sequencing data'"

_CONDITIONS_QUOTE = (
    "Standard (SD-W, 30˚C), Nitrogen depletion (SD-W with limiting amounts of "
    "ammonium sulfate, 0.0125%, 30˚C), Salt (SD-W with 0.8 M NaCl, 30˚C), Ethanol "
    "(SD-W with 7.5% ethanol, 30˚C), Diamide (SD-W with 0.85 mM diamide, 30˚C), or "
    "high temperature (SD-W, 37˚C)"
)

MEDIUM = _paper(
    "SD-W",
    "resuspension in 300 mL of synthetic dextrose lacking tryptophan (SD-W) for 12 hr "
    "at 30˚C",
    _COMPETITION,
    note="the paper states no SD-W recipe; stored as SC with tryptophan dropped "
    "because a named-nutrient dropout is defined against a synthetic complete medium",
)
STANDARD_TEMPERATURE_C = _paper(30.0, _CONDITIONS_QUOTE, _COMPETITION)
HIGH_TEMPERATURE_C = _paper(37.0, _CONDITIONS_QUOTE, _COMPETITION)
AMMONIUM_SULFATE_PERCENT = _paper(
    0.0125,
    _CONDITIONS_QUOTE,
    _COMPETITION,
    note="the paper gives the percentage without saying w/v or w/w",
)
NACL_MOLAR = _paper(0.8, _CONDITIONS_QUOTE, _COMPETITION)
ETHANOL_PERCENT = _paper(
    7.5,
    _CONDITIONS_QUOTE,
    _COMPETITION,
    note="the paper gives the percentage without saying v/v or w/v",
)
DIAMIDE_MILLIMOLAR = _paper(0.85, _CONDITIONS_QUOTE, _COMPETITION)
LOG_PHASE = _paper(
    CultureGrowthPhase.exponential.value,
    "Cultures were maintained in log phase by regular dilution with fresh media "
    "every 6–10 hr",
    _COMPETITION,
)
STRAIN_GENOTYPE = _paper(
    "can1-100 ade2-1 his3-11,15 leu2-3, 12 trp1-1, ura3-1 hsp82::leu2 hsc82::leu2 "
    "ho::pgals-hsp82-his3",
    "The plasmid library was transformed using the lithium acetate procedure into the "
    "DBY288 Hsp90 shutoff strain of S. cerevisiae which has both genomic paralogs of "
    "Hsp90 (hsp82 and hsc82) deleted and a chromosomal copy of hsp82 under a "
    "galactose-dependent promoter inserted (can1-100 ade2-1 his3-11,15 leu2-3, 12 "
    "trp1-1, ura3-1 hsp82::leu2 hsc82::leu2 ho::pgals-hsp82-his3)",
    _COMPETITION,
)
PLASMID_REPLICON = _paper(
    "a low copy number plasmid with the trp1 selectable marker",
    "a low copy number plasmid with the trp1 selectable marker",
    "Materials and methods, 'Generating mutant libraries'",
)
STANDARD_DUPLICATES = _paper(
    2,
    "from the standard condition were conducted in technical duplicates from the "
    "frozen yeast library.",
    _COMPETITION,
)
ESTIMATOR = _paper(
    "empiricIST",
    "Selection coefficients were estimated using empiricIST (Fragata et al., 2018)",
    _SELECTION,
)
RELATIVE_TO_WILD_TYPE = _paper(
    0.0,
    "we estimated individual growth rates and initial population sizes relative to "
    "the wild-type sequence simultaneously, based on a model of exponential growth "
    "and multinomial sampling of sequencing reads independently at each time point",
    _SELECTION,
)
NULL_SCALE = _paper(
    -1.0,
    "Subsequently, selection coefficients (s) were scaled so that the average stop "
    "codon in each environmental condition represented a null allele (s =",
    _SELECTION,
    note="the OCR drops the minus sign of 's = -1' at the end of this sentence",
)
MINIMUM_READS = _paper(
    100,
    "To reduce experimental noise, selection coefficients were not calculated for "
    "variants with less than 100 reads at the 0 time point (Boucher et al., 2014).",
    _ANALYSIS,
)
AMINO_ACID_SUM = _paper(
    "summed over barcodes",
    "To generate a cumulative count for each codon and amino acid variant in the "
    "library, the counts of each associated barcode were summed.",
    _ANALYSIS,
)
REP2_C_TERMINUS = _paper(
    "positions 679-709 of the second standard replicate are released and stored",
    "chose to normalize to wild-type synonyms from 1 to 678 for this condition and to "
    "exclude positions 679–709 from analyses that include the second replicate of "
    "standard conditions",
    _SELECTION,
    note="an analysis exclusion by the authors, not a withdrawal of released values",
)

SOURCED_VALUES: list[SourcedValue] = [
    MEDIUM,
    STANDARD_TEMPERATURE_C,
    HIGH_TEMPERATURE_C,
    AMMONIUM_SULFATE_PERCENT,
    NACL_MOLAR,
    ETHANOL_PERCENT,
    DIAMIDE_MILLIMOLAR,
    LOG_PHASE,
    STRAIN_GENOTYPE,
    PLASMID_REPLICON,
    STANDARD_DUPLICATES,
    ESTIMATOR,
    RELATIVE_TO_WILD_TYPE,
    NULL_SCALE,
    MINIMUM_READS,
    AMINO_ACID_SUM,
    REP2_C_TERMINUS,
]

UNITS = (
    "selection coefficient s (empiricIST growth rate from barcode read-count "
    "trajectories, relative to the wild-type Hsp90 sequence in the same bulk "
    "competition); 0 = wild type, -1 = the average stop codon of that condition"
)

SD_W: Media = dropout(
    SC,
    "L-tryptophan",
    name="SD-W (synthetic dextrose lacking tryptophan; TRP1 plasmid selection)",
    provenance=[MEDIUM],
)
"""SC with tryptophan dropped, the medium of every bulk competition."""


class Condition(ModelStrict):
    """One released ``s (...)`` column: its workbook, its header and what it states."""

    file: str
    column: str
    key: str
    replicate_id: str | None
    released_values: int
    no_value_cells: int


#: Every released column in file order, with its counted numeric and `` --`` cells
#: (each column has 14,868 variant rows). The counts are pins for the real-data test.
CONDITIONS: list[Condition] = [
    Condition(
        file=SI1_FILENAME,
        column="s (Standard rep1)",
        key="standard",
        replicate_id="rep1",
        released_values=14_599,
        no_value_cells=269,
    ),
    Condition(
        file=SI1_FILENAME,
        column="s (Standard rep2)",
        key="standard",
        replicate_id="rep2",
        released_values=14_609,
        no_value_cells=259,
    ),
    Condition(
        file=SI3_FILENAME,
        column="s (Nitrogen Depletion)",
        key="nitrogen_depletion",
        replicate_id=None,
        released_values=14_536,
        no_value_cells=332,
    ),
    Condition(
        file=SI3_FILENAME,
        column="s (Salt)",
        key="salt",
        replicate_id=None,
        released_values=14_615,
        no_value_cells=253,
    ),
    Condition(
        file=SI3_FILENAME,
        column="s (Ethanol)",
        key="ethanol",
        replicate_id=None,
        released_values=14_626,
        no_value_cells=242,
    ),
    Condition(
        file=SI3_FILENAME,
        column="s (Diamide)",
        key="diamide",
        replicate_id=None,
        released_values=14_600,
        no_value_cells=268,
    ),
    Condition(
        file=SI3_FILENAME,
        column="s (37°C)",
        key="high_temperature",
        replicate_id=None,
        released_values=14_674,
        no_value_cells=194,
    ),
]

VARIANT_ROWS = 14_868  # 708 positions (2-709) x 21 residues, in each workbook
RELEASED_VALUES = sum(c.released_values for c in CONDITIONS)  # 102,259
NO_VALUE_CELLS = sum(c.no_value_cells for c in CONDITIONS)  # 1,817

#: The released names of the constant shutoff-strain background, for the verifier entry.
BACKGROUND_GENES = frozenset({"hsp82", "hsc82"})

_KEY_RESOURCES = (
    "Materials and methods, Key resources table; 'Generating mutant libraries'"
)


def _placement_gap(note: str) -> ProvenanceGap:
    """The typed absence of a construct sequence."""
    return ProvenanceGap(
        field="placement",
        reason=ProvenanceGapReason.not_released_by_primary,
        looked_in=Provenance(
            source_uri=PAPER_MD,
            citation_key=CITATION_KEY,
            sha256=PAPER_MD_SHA256,
            method="MinerU OCR of the publisher PDF (torchcell-library mirror)",
            page=_KEY_RESOURCES,
        ),
        note=note,
    )


def background_perturbations() -> list[
    ReleasedIdentifierPerturbation | PromoterDrivenGeneIntegrationPerturbation
]:
    """The three DBY288 edits every record carries, under their released names."""
    kind = "gene name, as the DBY288 strain genotype writes it"
    return [
        ReleasedIdentifierPerturbation(
            systematic_gene_name="hsp82",
            gene_namespace=SGD_S288C_NAMESPACE,
            perturbed_gene_name="hsp82",
            identifier_kind=kind,
            strain_label="hsp82::leu2",
            released_kind=ReleasedKind.deletion,
        ),
        ReleasedIdentifierPerturbation(
            systematic_gene_name="hsc82",
            gene_namespace=SGD_S288C_NAMESPACE,
            perturbed_gene_name="hsc82",
            identifier_kind=kind,
            strain_label="hsc82::leu2",
            released_kind=ReleasedKind.deletion,
        ),
        PromoterDrivenGeneIntegrationPerturbation(
            systematic_gene_name=GENE,
            gene_namespace=SGD_S288C_NAMESPACE,
            perturbed_gene_name=GENE,
            source_organism="Saccharomyces cerevisiae",
            is_heterologous=False,
            localization=Localization.chromosomal_integration,
            construct_name="ho::pgals-hsp82-his3",
            integration_locus="ho",
            placement=None,
            promoter_name="pgals",
            is_inducible=True,
            provenance_gaps=[
                _placement_gap(
                    "the strain genotype names the integration "
                    "(ho::pgals-hsp82-his3) and defers its construction to Jiang et "
                    "al., 2013; no sequence of the cassette is released"
                )
            ],
        ),
    ]


def plasmid_allele(wt: str, position: int, mutation: str) -> GeneAdditionPerturbation:
    """The plasmid-borne Hsp90 allele of one released (WT aa, position, mutation) row."""
    return GeneAdditionPerturbation(
        systematic_gene_name=GENE,
        gene_namespace=SGD_S288C_NAMESPACE,
        perturbed_gene_name=GENE,
        source_organism="Saccharomyces cerevisiae",
        is_heterologous=False,
        localization=Localization.episomal_replicon,
        replicon_statement=PLASMID_REPLICON.value,
        construct_name=PLASMID,
        placement=None,
        variant=f"{wt}{position}{mutation}",
        provenance_gaps=[
            _placement_gap(
                "the Key resources table lists the 'Barcoded Hsp90 plasmid library' "
                "and the 'p414ADH Δter plasmid' by name with no accession; no "
                "sequence of the destination vector or of any library member is "
                "released, so the allele is the released amino-acid statement only"
            )
        ],
    )


def environment_for(key: str) -> Environment:
    """The culture condition one released column names."""
    temperature = STANDARD_TEMPERATURE_C.value
    perturbations: list[EnvironmentPerturbationType] = []
    if key == "high_temperature":
        temperature = HIGH_TEMPERATURE_C.value
    elif key == "nitrogen_depletion":
        perturbations.append(
            EnvironmentPhysicalPerturbation(
                factor=PhysicalFactor.nitrogen_source,
                magnitude=Concentration(
                    value=AMMONIUM_SULFATE_PERCENT.value,
                    unit=ConcentrationUnit.percent,
                    basis=DoseBasis.reduced_from_standard,
                ),
                agent=resolved_compound("ammonium sulfate"),
            )
        )
    elif key == "salt":
        perturbations.append(
            SmallMoleculePerturbation(
                compound=resolved_compound("NaCl"),
                concentration=Concentration(
                    value=NACL_MOLAR.value, unit=ConcentrationUnit.molar
                ),
            )
        )
    elif key == "ethanol":
        perturbations.append(
            SmallMoleculePerturbation(
                compound=resolved_compound("ethanol"),
                concentration=Concentration(
                    value=ETHANOL_PERCENT.value, unit=ConcentrationUnit.percent
                ),
            )
        )
    elif key == "diamide":
        perturbations.append(
            SmallMoleculePerturbation(
                compound=resolved_compound("diamide"),
                concentration=Concentration(
                    value=DIAMIDE_MILLIMOLAR.value, unit=ConcentrationUnit.millimolar
                ),
            )
        )
    elif key != "standard":
        raise ValueError(f"unknown Flynn 2020 condition {key!r}")
    return Environment(
        media=SD_W,
        temperature=Temperature(value=temperature),
        perturbations=perturbations,
        growth_phase=CultureGrowthPhase(LOG_PHASE.value),
    )


def phenotype_for(
    value: float, replicate_id: str | None
) -> EnvironmentResponsePhenotype:
    """One released selection coefficient, verbatim."""
    return EnvironmentResponsePhenotype(
        measurement_type=MeasurementType.relative_fitness,
        assay_type=AssayType.pooled_competitive_growth_barcode,
        environment_response=value,
        n_samples=1,
        sample_unit=SampleUnit.pooled,
        units=UNITS,
        replicate_id=replicate_id,
    )


class VariantRow(BaseModel):
    """One variant row of a ``Selection coefficients`` sheet, cells as released."""

    wt: str
    position: int
    mutation: str
    cells: dict[str, float | None]


def read_selection_coefficients(
    path: str | Path, columns: list[str]
) -> list[VariantRow]:
    """Read every variant row of the ``Selection coefficients`` sheet, in file order.

    The header must be exactly the three identity columns followed by ``columns``. A
    row whose first cell is empty ends the data (the release pads the sheet below the
    last variant). A value cell holds a number or the string `` --``; anything else
    raises, so a cell this loader does not understand is never read as "no value".
    """
    workbook = openpyxl.load_workbook(path, read_only=True)
    sheet = workbook[SHEET]
    width = len(ID_HEADER) + len(columns)
    rows = sheet.iter_rows(values_only=True)
    header = tuple(next(rows)[:width])
    if header != (*ID_HEADER, *columns):
        raise ValueError(f"{path}: unexpected header {header!r}")
    variants: list[VariantRow] = []
    for row in rows:
        wt, position, mutation = row[:3]
        if wt is None or wt == "":
            break
        if not (
            isinstance(wt, str)
            and isinstance(position, int)
            and isinstance(mutation, str)
        ):
            raise ValueError(f"{path}: malformed variant row {row[:3]!r}")
        cells: dict[str, float | None] = {}
        for column, cell in zip(columns, row[3:width], strict=True):
            if cell == NO_VALUE:
                cells[column] = None
            elif isinstance(cell, float):
                cells[column] = cell
            else:
                raise ValueError(
                    f"{path}: {wt}{position}{mutation} {column!r} holds {cell!r}, "
                    f"neither a number nor {NO_VALUE!r}"
                )
        variants.append(
            VariantRow(wt=wt, position=position, mutation=mutation, cells=cells)
        )
    workbook.close()
    return variants


def _data_root() -> str:
    """``DATA_ROOT`` from the environment (the mirror and the build tree live under it)."""
    return os.environ["DATA_ROOT"]


def raw_mirror_dir(data_root: str | None = None) -> Path:
    """``$DATA_ROOT/torchcell-raw/flynnComprehensiveFitnessMaps2020``."""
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


class DropLog(BaseModel):
    """The build's accounting of released cells against stored records."""

    dataset: str
    source_records: int
    kept_records: int
    dropped_records: int
    rules: list[dict[str, Any]]


@register_dataset
class DmsHsp90Flynn2020Dataset(ExperimentDataset):
    """Flynn 2020 Hsp90 deep mutational scan: one record per released selection coefficient."""

    organism = Organism.scerevisiae

    def __init__(
        self,
        root: str = "data/torchcell/dms_hsp90_flynn2020",
        io_workers: int = 0,
        transform: Callable[..., Any] | None = None,
        pre_transform: Callable[..., Any] | None = None,
        **kwargs: Any,
    ) -> None:
        """Initialize; every allele is stored as the release states it."""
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
        """The two source-data workbooks that hold the selection coefficients."""
        return [SI1_FILENAME, SI3_FILENAME]

    def download(self) -> None:
        """Link the mirror workbooks into ``raw/`` after verifying each against its pin.

        ``SI1_SHA256`` and ``SI3_SHA256`` are the pins; the manifest is the retrieval
        record and must carry the same digests, else ``ManifestPinMismatchError`` names
        both.
        """
        data_root = _data_root()
        manifest = load_manifest(data_root)
        os.makedirs(self.raw_dir, exist_ok=True)
        for relpath, name, expected in (
            (SI1_REL, SI1_FILENAME, SI1_SHA256),
            (SI3_REL, SI3_FILENAME, SI3_SHA256),
        ):
            check_manifest_pin(relpath, manifest_sha256(manifest, relpath), expected)
            src = raw_mirror_dir(data_root) / relpath
            if not src.exists():
                raise RuntimeError(f"required raw artifact missing from mirror: {src}")
            link_verified(src, osp.join(self.raw_dir, name), expected)
        log.info("Flynn 2020 workbooks linked into %s (sha256 verified)", self.raw_dir)

    def reference_for(
        self, environment: Environment
    ) -> EnvironmentResponseExperimentReference:
        """The wild-type Hsp90 sequence in the same strain and condition (``s = 0``)."""
        return EnvironmentResponseExperimentReference(
            dataset_name=self.name,
            genome_reference=ReferenceGenome(
                species="Saccharomyces cerevisiae",
                strain=STRAIN,
                assembly_set=SGD_S288C_R64,
                assembly_accession=SGD_S288C_R64_GENBANK_ACCESSION,
            ),
            environment_reference=environment.model_copy(),
            phenotype_reference=phenotype_for(RELATIVE_TO_WILD_TYPE.value, None),
        )

    def iter_released(self) -> Iterator[tuple[Condition, VariantRow]]:
        """Every (column, variant row) cell of both workbooks, file then row then column."""
        for file in self.raw_file_names:
            conditions = [c for c in CONDITIONS if c.file == file]
            rows = read_selection_coefficients(
                osp.join(self.raw_dir, file), [c.column for c in conditions]
            )
            for row in rows:
                for condition in conditions:
                    yield condition, row

    @post_process
    def process(self) -> None:
        """Write one record per numeric selection-coefficient cell; account for the rest."""
        verify_raw_files(
            self.raw_dir, {SI1_FILENAME: SI1_SHA256, SI3_FILENAME: SI3_SHA256}
        )
        publication = Publication(doi=DOI, doi_url=f"https://doi.org/{DOI}")
        environments = {
            key: environment_for(key) for key in {c.key for c in CONDITIONS}
        }
        references = {key: self.reference_for(env) for key, env in environments.items()}
        background = background_perturbations()

        os.makedirs(self.preprocess_dir, exist_ok=True)
        os.makedirs(self.processed_dir, exist_ok=True)
        env, interned_env = self._open_write_lmdb(osp.join(self.processed_dir, "lmdb"))
        idx = 0
        cells = 0
        no_value: dict[str, int] = {c.column: 0 for c in CONDITIONS}
        with env.begin(write=True) as txn, interned_env.begin(write=True) as itxn:
            for condition, row in tqdm(self.iter_released(), desc="flynn2020"):
                cells += 1
                value = row.cells[condition.column]
                if value is None:
                    no_value[condition.column] += 1
                    continue
                experiment = EnvironmentResponseExperiment(
                    dataset_name=self.name,
                    genotype=Genotype(
                        perturbations=[
                            plasmid_allele(row.wt, row.position, row.mutation),
                            *background,
                        ]
                    ),
                    environment=environments[condition.key],
                    phenotype=phenotype_for(value, condition.replicate_id),
                )
                txn.put(
                    f"{idx}".encode(),
                    self._intern_record(
                        experiment, references[condition.key], publication, itxn
                    ),
                )
                idx += 1
        env.close()
        interned_env.close()

        drop_log = DropLog(
            dataset=self.name,
            source_records=cells,
            kept_records=idx,
            dropped_records=cells - idx,
            rules=[
                {
                    "rule": "no_value_released",
                    "scope": "cell",
                    "description": (
                        f"the cell holds the string {NO_VALUE!r}: the release states "
                        "no selection coefficient for that variant in that column "
                        f"({MINIMUM_READS.quote}). Nothing measured is dropped"
                    ),
                    "n_records": sum(no_value.values()),
                    "items": [
                        {"column": column, "n_cells": n}
                        for column, n in no_value.items()
                    ],
                }
            ],
        )
        with open(osp.join(self.preprocess_dir, "dropped_records.json"), "w") as handle:
            handle.write(drop_log.model_dump_json(indent=2))
        if drop_log.dropped_records != sum(no_value.values()):
            raise RuntimeError(
                f"{cells} released cells, {idx} records and "
                f"{sum(no_value.values())} cells without a value do not add up"
            )
        log.info("Wrote %d Flynn 2020 Hsp90 selection-coefficient records to LMDB", idx)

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
    root = osp.join(data_root, "data/torchcell/dms_hsp90_flynn2020")
    dataset = DmsHsp90Flynn2020Dataset(root=root)
    print(f"len = {len(dataset)}")
    print(json.dumps(dataset[0]["experiment"], indent=2, default=str)[:3000])


if __name__ == "__main__":
    main()
