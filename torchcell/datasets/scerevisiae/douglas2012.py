# torchcell/datasets/scerevisiae/douglas2012.py
# [[torchcell.datasets.scerevisiae.douglas2012]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/datasets/scerevisiae/douglas2012.py
# Test file: tests/torchcell/datasets/scerevisiae/test_douglas2012.py
"""Douglas 2012 barFLEX: barcoded galactose-induced ORF overexpression, in pools.

Douglas AC, Smith AM, Sharifpoor S, et al. "Functional Analysis With a Barcoder Yeast
Gene Overexpression System". G3 2012;2:1279-1289. doi:10.1534/g3.112.003400.

SOURCE = seven supplementary workbooks of the G3 article, mirrored from the PMC
open-data bucket under ``$DATA_ROOT/torchcell-raw/<CITATION_KEY>/si/`` and pinned by
sha256 (``RAW_TABLES``): Tables S10, S11 and S14 to S18.

Three dataset classes, split by the physical measurement:

``Douglas2012BarflexOverexpressionDataset`` (5,256 records)
    One record per released pooled barcode-microarray log2 ratio CELL. Table S10 gives
    the barFLEX pool (4,246 strains). Tables S14 to S18 give hit lists with two
    measured columns each: the ``dun1D::NATMX`` or ``ura3D::NATMX`` pool, with or
    without MMS (104 + 394 + 270 + 152 + 90 cells; two Table S17 cells are empty).
    ``screen_id`` is ``"<table>: <column header>"`` verbatim, so a cell is traceable and
    a comparator value two tables repeat (57 ``WT standard`` cells are value-identical
    in Tables S15 and S16, 8 ``Dun1 (Standard)`` cells in S17 and S18) stays one
    record per released cell: nothing is deduplicated, because the release does not
    say they are one measurement.

``Douglas2012BarflexColonySizeDataset`` (422 records)
    Table S11: the arrayed colony-size difference on galactose versus glucose plates.

``Douglas2012Dun1SdlConfirmationDataset`` (84 records)
    Table S14's secondary assays of the dun1 hits: 51 liquid growth-curve fitness
    scores with their standard deviation and 33 serial spot-dilution calls.

GENOTYPE. Every strain carries (1) a FLEX plasmid ORF under the GAL1/10 promoter, a
``GeneAdditionPerturbation`` named by the ORF the table releases (the text before
``::`` of a probe id, or the ORF column), on the "URA3-based CEN plasmid pBY011"; and
(2) the Barcoder cassette, a barcoded kanMX replacing ``ho``, stored as a
``ReleasedIdentifierPerturbation`` whose ``strain_label`` is the released probe id
(``YDR524W-A::BFLEX``, ``::BFLEX2`` and ``::BFLEX3`` are three strains of one ORF).
The query pools add ``dun1D::NATMX`` or ``ura3D::NATMX`` under the names Table S1
writes. No genome, annotation or synonym table is consulted.

WHAT THE SOURCE LEAVES OPEN (stored as released, flagged here, never guessed):

- Sign. Methods and the Table S10 title define log2(galactose/glucose), depleted
  strains negative. Table S14 lists its 52 hits with POSITIVE values in both pools
  (Figure 5 prints the same numbers), while Tables S17 and S18 list the dun1 pool's
  ``Standard`` column on the negative-is-depleted side, with other magnitudes for the
  ORFs they share with S14. Every value is stored as released and ``units`` carries the
  table and column, so the orientation of a Table S14 number is not asserted.
- Replicates. "Replicates of this experiment correlated well" gives no count and the
  tables do not say whether a value is one array or a mean: ``n_samples`` is a gap.
- Temperature of the pooled cultures and of the colony-size plates is not stated.
- Media recipes are deferred by the paper to Tong and Boone 2006; only the carbon
  source, its 2% and the two dropouts are stated.
- MMS timing. MMS was added after five generations in galactose; the schema's
  ``duration_generations`` holds the stated total of 20 and the treatment length is in
  ``screen_id`` through the table's own header and in ``units``.
- Whether the glucose controls of the MMS screens contained MMS is not stated; the
  reference environment asserts none.

NOT STORED (counted in the PR): the derived columns (``dun1-WT(standard)``,
``WT standard - WT with MMS``, ``dun1(MMS)-dun1 (standard)``, ``Raw fitness defect
(1-fitness)``), each an exact arithmetic function of stored cells; Table S11's
``Calibrated P (Believability)``, which the paper never defines and no schema field
holds without asserting it is a p-value; and Tables S1 to S9, S12 and S13 (strain and
barcode lists, detection summaries, a false-positive summary, a gene overlap list),
which carry no genotype-by-environment measurement.
"""

from __future__ import annotations

import json
import logging
import os
import os.path as osp
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

from openpyxl import load_workbook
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
from torchcell.datamodels.schema import (
    SGD_S288C_NAMESPACE,
    AssayType,
    ComponentDefinition,
    Compound,
    Concentration,
    ConcentrationUnit,
    Environment,
    EnvironmentPerturbationType,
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
    MediaComponent,
    MediaComponentRole,
    Publication,
    ReferenceGenome,
    ReleasedIdentifierPerturbation,
    ReleasedKind,
    ResponseCategory,
    SampleUnit,
    SmallMoleculePerturbation,
    Temperature,
    UncertaintyType,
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

DOI = "10.1534/g3.112.003400"
PMID = "23050238"
CITATION_KEY = "douglasFunctionalAnalysisBarcoder2012"
RAW_DIR_REL = f"torchcell-raw/{CITATION_KEY}"

#: MinerU OCR of the article in ``$DATA_ROOT/torchcell-library/<CITATION_KEY>/``.
PAPER_MD = "paper.md"
PAPER_MD_SHA256 = "830e8ec2bfd6f271b266763dfabd8c62454b134d80eff1a3c37447adfbc6165b"


# --------------------------------------------------------------------------- #
# Raw tables
# --------------------------------------------------------------------------- #
class RawTable(BaseModel):
    """One pinned supplementary workbook: its mirror path, pin, title and header."""

    table: str
    filename: str
    sha256: str
    title: str
    header: tuple[str, ...]
    n_rows: int

    @property
    def relpath(self) -> str:
        """Path of the workbook inside the raw mirror."""
        return f"si/{self.filename}"


S10 = RawTable(
    table="Table S10",
    filename="si15.xlsx",
    sha256="7c2915144f057f07c28cfbe96d4268675d67c3f3f5b188cce198b20a14fe6738",
    title=(
        "Table S10- Log2 ratio (Gal versus Glu) of all genes on the b-FLEX at "
        "20generations of growth."
    ),
    header=("Probe ID", "Log2 Ratio (20Gen)", "gene"),
    n_rows=4246,
)
S11 = RawTable(
    table="Table S11",
    filename="si16.xlsx",
    sha256="9705fcefbe24e89428a10546d42c4282207bbb509c1393c130e58514ec79d011",
    title=(
        "Table S11- List of toxic genes on the b-FLEX array using colony fitness as "
        "a proxy for fitness"
    ),
    header=(
        "Orf Name",
        "Gene Name",
        "Calibrated P (Believability) ",
        "Difference in mean colony size",
        "valid Spots",
    ),
    n_rows=422,
)
S14 = RawTable(
    table="Table S14",
    filename="si19.xlsx",
    sha256="a28290a337938bb9b1a76ff747f182cd6f9a402a44b09648c7916ac441b817a2",
    title="Table S14- Dun1 SDL hits in standard growth condition",
    header=(
        "ORF",
        "Gene",
        "Dun1 (log2 ratio)",
        "WT (log2 ratio)",
        "dun1-WT(standard)",
        "Confirmed by spot assays? (Yes/ No/ not tested)",
        "Confirmed by growth curves? (Yes/ No/ not tested)",
        "Average fitness score normalized to control growth curves (where control "
        "strain fitness=1.0)",
        "Raw fitness defect (1-fitness)",
        "Standard Deviation",
    ),
    n_rows=52,
)
S15 = RawTable(
    table="Table S15",
    filename="si20.xlsx",
    sha256="046295e7c8e788cf22acb8dc43d825d7ee96d8dbf061adeccee75869477f8b90",
    title=(
        "Table S15- Wild type toxic list in the presence of 0.001% MMS (for 5 "
        "generations of treatment)"
    ),
    header=(
        "ORF::B-FLEX",
        "WT+0.001% MMS (Log 2 Ratio)",
        "WT standard (Log2 Ratio)",
        "WT standard - WT with MMS",
        "Gene",
    ),
    n_rows=197,
)
S16 = RawTable(
    table="Table S16",
    filename="si21.xlsx",
    sha256="811955cd69136f12778b6f41fe5cb820b1e550e61772ccdb73ad39c6389cc13a",
    title=(
        "Table S16- Wild type toxic list in the presence of 0.0001% MMS (for 15 "
        "generations of treatment)"
    ),
    header=(
        "ORF::B-FLEX",
        "WT+0.0001% MMS (Log 2 Ratio)",
        "WT standard (Log2 Ratio)",
        "WT standard - WT with MMS",
        "Gene",
    ),
    n_rows=135,
)
S17 = RawTable(
    table="Table S17",
    filename="si22.xlsx",
    sha256="3a59c971b6c2ee8df949b939b3c409f2b224b01763ca59bf43e2bbc171491894",
    title=(
        "Table S17- Conditional Dun1 SDL hits in 0.001% MMS (5 Generations of "
        "treatment)"
    ),
    header=(
        "ORF::B-FLEX",
        "Dun1 (0.001 MS)-Log2 Ratio",
        "Dun1 (Standard)- Log2 Ratio",
        "dun1(MMS)-dun1 (standard)",
        "Gene",
    ),
    n_rows=77,
)
S18 = RawTable(
    table="Table S18",
    filename="si23.xlsx",
    sha256="41c6b66dea8d10ec8bfaba7a3881c0911c1efc4475595b700abbc53802cd74d3",
    title=(
        "Table S18- Conditional Dun1 SDL hits in 0.0001% MMS (15 Generation of "
        "treatment)"
    ),
    header=(
        "ORF::B-FLEX",
        "Dun1 (0.0001 MMS)-Log2 Ratio",
        "Dun1 (Standard)- Log2 Ratio",
        "dun1(MMS)-dun1 (standard)",
        "Gene",
    ),
    n_rows=45,
)

RAW_TABLES: tuple[RawTable, ...] = (S10, S11, S14, S15, S16, S17, S18)
POOLED_TABLES: tuple[RawTable, ...] = (S10, S14, S15, S16, S17, S18)

#: ``{raw file name: pin}`` per dataset class, the mapping ``process()`` verifies.
POOLED_PINS: dict[str, str] = {t.filename: t.sha256 for t in POOLED_TABLES}
COLONY_PINS: dict[str, str] = {S11.filename: S11.sha256}
CONFIRMATION_PINS: dict[str, str] = {S14.filename: S14.sha256}

#: The label written beside the green-filled block of Table S10 (cell F3).
TOXIC_LABEL = "Toxic set in liquid"
PROBE_SEPARATOR = "::"


def read_table(path: str | Path, table: RawTable) -> list[tuple[Any, ...]]:
    """The data rows of one workbook, after its title, header and row count check.

    Row 1 is the table title and row 2 the header; both must equal the pinned
    strings, and the number of data rows must equal ``table.n_rows``, so a shifted
    or edited sheet stops the build instead of producing misaligned records.
    """
    sheet = load_workbook(path, data_only=True).worksheets[0]
    rows = [tuple(row) for row in sheet.iter_rows(values_only=True)]
    if rows[0][0] != table.title:
        raise ValueError(f"{table.table}: title is {rows[0][0]!r}")
    width = len(table.header)
    if rows[1][:width] != table.header:
        raise ValueError(f"{table.table}: header is {rows[1][:width]!r}")
    data = [row[:width] for row in rows[2:]]
    if len(data) != table.n_rows:
        raise ValueError(f"{table.table}: {len(data)} data rows, not {table.n_rows}")
    return data


def read_toxic_fill(path: str | Path) -> list[bool]:
    """Whether each Table S10 data row's probe cell carries the toxic-set fill.

    The SI index describes the table as "with the TOXIC genes highlighted" and cell F3
    labels the fill ``Toxic set in liquid``; the call is released only as a cell
    format, so it is read from the format.
    """
    sheet = load_workbook(path).worksheets[0]
    if sheet.cell(row=3, column=6).value != TOXIC_LABEL:
        raise ValueError("Table S10: the toxic-set label is not in cell F3")
    return [
        sheet.cell(row=index, column=1).fill.fill_type is not None
        for index in range(3, 3 + S10.n_rows)
    ]


# --------------------------------------------------------------------------- #
# Sourced values
# --------------------------------------------------------------------------- #
def _provenance(page: str) -> Provenance:
    """Provenance of a statement in the sha256-pinned paper OCR."""
    return Provenance(
        source_uri=PAPER_MD,
        citation_key=CITATION_KEY,
        sha256=PAPER_MD_SHA256,
        method="MinerU OCR of the publisher PDF (torchcell-library mirror)",
        page=page,
    )


def _paper(
    value: Any, quote: str, page: str, *, note: str | None = None
) -> SourcedValue:
    """Bind a value to a verbatim quote in the sha256-pinned paper OCR."""
    return SourcedValue(
        value=value, quote=quote, note=note, provenance=_provenance(page)
    )


def _table_sv(value: Any, table: RawTable, quote: str) -> SourcedValue:
    """Bind a value to a verbatim title or header cell of a pinned workbook."""
    return SourcedValue(
        value=value,
        quote=quote,
        provenance=Provenance(
            source_uri=table.relpath,
            citation_key=CITATION_KEY,
            sha256=table.sha256,
            method="openpyxl read of the supplementary workbook (raw mirror)",
            page=f"{table.table}, title and header rows",
        ),
    )


_POOLED = "Materials and Methods, 'Pooled growth experiments'"
_QUERY = "Materials and Methods, 'Kinase deletion screens'"

POOL_MEDIA = _paper(
    "SG-URA-LEU",
    "Cultures were then diluted to OD 0.06 in either SD-URA-LEU or SG-URA-LEU "
    "liquid and grown for 20 generations.",
    _POOLED,
)
GENERATIONS = _paper(20.0, POOL_MEDIA.quote, _POOLED)
SYNTHETIC = _paper(
    True,
    "synthetic minimal media supplemented with glucose but lacking uracil (SD-URA)",
    "Materials and Methods, 'Assembly of the yeast FLEX array'",
    note="the paper's own expansion of the SD-<dropout> shorthand",
)
CARBON_PERCENT = _paper(
    2.0,
    "we grew the pool in either 2% glucose or 2% galactose for 20 generations",
    "Results, 'Characterization of the barFLEX array'",
    note="the basis of the percentage (w/v) is not written",
)
RECIPE_DEFERRAL = _paper(
    "Tong and Boone 2006",
    "The media used throughout SGA were prepared as described previously (Tong and "
    "Boone 2006).",
    "Materials and Methods, 'Assembly of the yeast FLEX array'",
)
LOG2_DEFINITION = _paper(
    "log2(galactose/glucose)",
    "The signal from the growth in glucose was compared with the growth in "
    "galactose, and the resulting Log<sub>2</sub> ratios (treatment/control) were "
    "used for analysis. Therefore, strains with decreased abundance in the pool show "
    "negative ratios.",
    _POOLED,
)
READOUT = _paper(
    "TAG4 barcode microarray",
    "the PCR product was hybridized to the TAG4 microarray (Pierce et al. 2006)",
    _POOLED,
)
ONE_TAG = _paper(
    "one of the two barcodes per strain",
    "Only one of the two barcodes for each strain was used for analysis based on "
    "which tag gave the best signal intensity and number of reads.",
    _POOLED,
)
MMS_DOSES = _paper(
    (0.001, 0.0001),
    "Pooled experiments in the presence of methyl methanesulfonate (MMS; "
    "Sigma-Aldrich) were performed by including either 0.001% or 0.0001% MMS in the "
    "growth medium.",
    _POOLED,
    note="the basis of the percentage is not written",
)
SDL_GENERATIONS = _paper(
    20.0,
    "in glucose- or galactose-containing medium for a total of 20 generations",
    "Results, 'Using the barFLEX collection for SDL screening in a pooled format'",
)
MMS_GENERATIONS = _paper(
    20.0,
    "throughout 20 generations of growth in three different conditions",
    "Results, 'Using the barFLEX collection for SDL screening in a pooled format'",
)
PLASMID = _paper(
    "pBY011",
    "-based CEN plasmid pBY011 (Hu et al. 2007)",
    "Results, 'Construction of the yeast FLEX array (SGA-FLEX)'",
    note="the sentence opens 'is expressed from the galactose-inducible GAL1/10 "
    "promoter on the URA3'; the quote starts after the OCR's hyperlink markup",
)
BARCODER = _paper(
    "kanMX",
    "PCR products carrying 2 unique barcodes flanking the kanMX resistance cassette "
    "were transformed into the BY4741 strain background as described previously (Yan "
    "et al. 2008).",
    "Materials and Methods, 'Expansion of the Barcoder collection'",
)
QUERY_BACKGROUND = _paper(
    "BY4741",
    "were created in the BY4741 background to cross to the barFLEX array.",
    _QUERY,
)
QUERY_MARKER = _paper(
    "natMX",
    "The deletion alleles were marked with natMX providing resistance to "
    "nourseothricin (NAT).",
    _QUERY,
)
REPLICATES_UNCOUNTED = _paper(
    None,
    "Replicates of this experiment correlated well (r = 0.7897)",
    "Results, 'Detecting overexpression toxicity using pooled cultures derived from "
    "barFLEX'",
    note="the only statement about replication of the pooled assay; no count",
)
COLONY_ASSAY = _paper(
    "colony size on glucose and galactose plates",
    "The barFLEX array was pinned in a 1536 strain format onto glucose- and "
    "galactose-containing plates and colony size was assessed using an automated "
    "colony scoring method (Tong et al. 2004).",
    "Results, 'Detecting overexpression toxicity using pooled cultures derived from "
    "barFLEX'",
)
SPOT_ASSAY = _paper(
    72.0,
    "Five microliters of the dilutions was plated on glucose and galactose using a "
    "Biotek Precision 2000 robot and grown at 30",
    "Materials and Methods, 'Yeast serial spot dilutions'",
    note="the sentence continues 'for 2 and 3 d, respectively, before imaging': "
    "galactose plates for 3 d (72 h). The degree glyph after 30 is the control "
    "character 0x01 in the OCR, so the quote stops before it",
)
GROWTH_CURVE_MEDIA = _paper(
    "minimal galactose media",
    "Cultures were grown in minimal glucose media to saturation then diluted with a "
    "96-well pin tool in minimal galacose media and grown at 30",
    "Materials and Methods, 'Liquid growth curve assays'",
    note="'galacose' is the article's spelling; the degree glyph after 30 is the "
    "control character 0x01 in the OCR, so the quote stops before it",
)
GROWTH_CURVE_HOURS = _paper(
    48.0,
    "Optical density measurements were recorded every 15 min, while shaking for 2 d.",
    "Materials and Methods, 'Liquid growth curve assays'",
)
TRIPLICATE = _paper(
    3,
    "Cultures were grown in triplicate and the average G measurements were recorded.",
    "Materials and Methods, 'Liquid growth curve assays'",
)
FITNESS_DEFINITION = _paper(
    "average G normalized to the dun1D::natMX FLEX-HIS3 control",
    "The raw fitness defect caused by overexpression was measured by normalizing "
    "average G values to the negative control",
    "Materials and Methods, 'Liquid growth curve assays'",
)
HO_LOCUS = _paper(
    "ho",
    "carry a unique oligonucleotide identifier integrated at a neutral locus "
    "([ho](http://www.yeastgenome.org/cgi-bin/locus.fpl?dbid=S000002386))",
    "Introduction",
    note="the Barcoder cassette's locus; the quote keeps the OCR's hyperlink markup",
)
ASSAY_TEMPERATURE = _paper(
    30.0,
    "in minimal galacose media and grown at 30",
    "Materials and Methods, 'Liquid growth curve assays'",
    note="30 is also stated for the spot dilutions (``SPOT_ASSAY``); the degree glyph "
    "after 30 is the control character 0x01 in the OCR, so the quote stops before it",
)
ASSAY_TEMPERATURE_C: float = ASSAY_TEMPERATURE.value

SOURCED_VALUES: tuple[SourcedValue, ...] = (
    POOL_MEDIA,
    GENERATIONS,
    SYNTHETIC,
    CARBON_PERCENT,
    RECIPE_DEFERRAL,
    LOG2_DEFINITION,
    READOUT,
    ONE_TAG,
    MMS_DOSES,
    SDL_GENERATIONS,
    MMS_GENERATIONS,
    PLASMID,
    BARCODER,
    QUERY_BACKGROUND,
    QUERY_MARKER,
    REPLICATES_UNCOUNTED,
    COLONY_ASSAY,
    SPOT_ASSAY,
    GROWTH_CURVE_MEDIA,
    GROWTH_CURVE_HOURS,
    TRIPLICATE,
    FITNESS_DEFINITION,
    HO_LOCUS,
    ASSAY_TEMPERATURE,
)


def _gap(field: str, page: str, note: str) -> ProvenanceGap:
    """A value the article and its supplement do not report."""
    return ProvenanceGap(
        field=field,
        reason=ProvenanceGapReason.not_reported_by_primary,
        looked_in=_provenance(page),
        note=note,
    )


# --------------------------------------------------------------------------- #
# Media and environments
# --------------------------------------------------------------------------- #
#: The shared-library family both liquid media group under. The article names the
#: medium by this label itself: SD is its "synthetic minimal media supplemented with
#: glucose" (``SYNTHETIC``), SG the same base on galactose, and the growth curves run
#: in "minimal glucose media" and "minimal galactose media" (``GROWTH_CURVE_MEDIA``).
#: ``base_medium`` is a grouping label only: the stored components stay the ones the
#: article states (the deferred base, the sugar, the dropouts), not the library recipe.
SD_BASE = "SD"


def _deferred_base() -> MediaComponent:
    """The synthetic base whose recipe the paper defers to Tong and Boone 2006."""
    return MediaComponent(
        compound=Compound(
            name="synthetic medium base (recipe deferred to Tong and Boone 2006)"
        ),
        role=MediaComponentRole.other,
        definition=ComponentDefinition.composition_deferred,
        provenance=[RECIPE_DEFERRAL, SYNTHETIC],
        note="the paper prints no recipe; nitrogen source, vitamins, salts and the "
        "amino-acid supplement are inside this deferred line, and Tong and Boone 2006 "
        "is not mirrored under this key",
        defers_to=["Tong and Boone 2006, Methods Mol Biol 313:171-192"],
    )


def _carbon(name: str, *, percent: bool) -> MediaComponent:
    """The stated carbon source, at 2% where the paper gives the amount."""
    return MediaComponent(
        compound=resolved_compound(name),
        role=MediaComponentRole.carbon_source,
        concentration=(
            Concentration(value=CARBON_PERCENT.value, unit=ConcentrationUnit.percent)
            if percent
            else None
        ),
        provenance=[CARBON_PERCENT] if percent else [],
    )


def pool_medium(carbon: str) -> Media:
    """SG-URA-LEU (``galactose``) or SD-URA-LEU (``D-glucose``), liquid."""
    label = "SG-URA-LEU" if carbon == "galactose" else "SD-URA-LEU"
    return Media(
        name=f"{label} (synthetic, 2% {carbon}, minus uracil and leucine), liquid",
        state="liquid",
        is_synthetic=SYNTHETIC.value,
        base_medium=SD_BASE,
        components=[_deferred_base(), _carbon(carbon, percent=True)],
        dropouts=[resolved_compound("uracil"), resolved_compound("leucine")],
        provenance=[POOL_MEDIA],
    )


def plate_medium(carbon: str, source: SourcedValue) -> Media:
    """The agar plates of the colony-size and spot assays: only the sugar is stated."""
    page = source.provenance.page or ""
    return Media(
        name=f"{carbon}-containing plates (recipe not stated)",
        state="solid",
        is_synthetic=None,
        components=[_carbon(carbon, percent=False)],
        provenance=[source],
        provenance_gaps=[
            _gap(
                "is_synthetic",
                page,
                "the plates are named only by their sugar; no base medium is given",
            )
        ],
    )


def growth_curve_medium(carbon: str) -> Media:
    """The 'minimal' glucose or galactose medium of the TECAN growth curves."""
    return Media(
        name=f"minimal {carbon} media (recipe not stated), liquid",
        state="liquid",
        is_synthetic=True,
        base_medium=SD_BASE,
        components=[_deferred_base(), _carbon(carbon, percent=False)],
        provenance=[GROWTH_CURVE_MEDIA],
    )


_TEMPERATURE_NOTE = (
    "no incubation temperature is given for the pooled cultures or the colony-size "
    "plates; 30 is stated only for the spot dilutions and the growth curves"
)


def pool_environment(carbon: str, mms_percent: float | None) -> Environment:
    """The pooled culture: 20 generations in liquid, with or without MMS."""
    perturbations: list[EnvironmentPerturbationType] = []
    if mms_percent is not None:
        if mms_percent not in MMS_DOSES.value:
            raise ValueError(f"{mms_percent} is not a dose the paper states")
        perturbations.append(
            SmallMoleculePerturbation(
                compound=resolved_compound("methyl methanesulfonate"),
                concentration=Concentration(
                    value=mms_percent, unit=ConcentrationUnit.percent
                ),
            )
        )
    return Environment(
        media=pool_medium(carbon),
        perturbations=perturbations,
        duration_generations=GENERATIONS.value,
        provenance_gaps=[_gap("temperature", _POOLED, _TEMPERATURE_NOTE)],
    )


def colony_environment(carbon: str) -> Environment:
    """The 1536-format agar plates of the colony-size comparison."""
    return Environment(
        media=plate_medium(carbon, COLONY_ASSAY),
        provenance_gaps=[
            _gap("temperature", COLONY_ASSAY.provenance.page or "", _TEMPERATURE_NOTE)
        ],
    )


def spot_environment() -> Environment:
    """Serial spot dilutions at 30 C; galactose plates were imaged after 3 d."""
    return Environment(
        media=plate_medium("galactose", SPOT_ASSAY),
        temperature=Temperature(value=ASSAY_TEMPERATURE_C),
        duration_hours=SPOT_ASSAY.value,
    )


def growth_curve_environment() -> Environment:
    """TECAN growth curves in galactose at 30 C, read every 15 min for 2 d."""
    return Environment(
        media=growth_curve_medium("galactose"),
        temperature=Temperature(value=ASSAY_TEMPERATURE_C),
        duration_hours=GROWTH_CURVE_HOURS.value,
    )


# --------------------------------------------------------------------------- #
# Genotype
# --------------------------------------------------------------------------- #
#: Table S1 (strain list), the source of the strain numbers and the collection label
#: below. It is not read by a build; ``test_table_s1_states_the_strains`` re-reads
#: the pinned workbook and checks every value here against its cells.
TABLE_S1_RELPATH = "si/si6.xlsx"
TABLE_S1_SHA256 = "1d68425a6e17fe9d8c3af077f637788e79913ed5614a0e983fd8c68a23725579"
#: Table S1's ``Description`` of BY4741, verbatim.
BARCODER_COLLECTION = "Barcoders v2"

#: Query alleles as Table S1 writes them: ``column label -> (gene, strain)``.
#: BY4923 is ``ura3D (Control)``, ``ura3D::NATMX``; BY4924 is ``dun1D``,
#: ``dun1D::NATMX``.
QUERY_STRAINS: dict[str, tuple[str, str]] = {
    "dun1": ("dun1", "BY4924"),
    "ura3": ("ura3", "BY4923"),
}


def _placement_gap() -> ProvenanceGap:
    """The typed absence of a construct sequence for the FLEX plasmids."""
    return ProvenanceGap(
        field="placement",
        reason=ProvenanceGapReason.not_released_by_primary,
        looked_in=_provenance("Results, 'Construction of the yeast FLEX array'"),
        note="the FLEX plasmids are cited to Hu et al. 2007 (Genome Res 17:536) and "
        "the Harvard Institute of Proteomics; this article releases no plasmid map "
        "or ORF sequence",
    )


def orf_of(identifier: str) -> str:
    """The ORF of a released probe id (``YPL137C::BFLEX`` -> ``YPL137C``).

    An ``ORF`` or ``Orf Name`` cell carries no separator and is returned unchanged.
    """
    return identifier.split(PROBE_SEPARATOR, 1)[0]


def genotype(identifier: str, gene: str | None, query: str | None) -> Genotype:
    """Plasmid ORF + Barcoder cassette (+ the query deletion), all as released.

    ``identifier`` is the row's first cell: a probe id (``<ORF>::BFLEX``,
    ``::BFLEX2``, ``::BFLEX3``) in Tables S10 and S15 to S18, a bare ORF in S11 and
    S14. The probe id is the strain label of the Barcoder cassette, since the barcode
    is what the probe reads; a bare ORF releases no strain label. ``gene`` is the
    row's gene cell verbatim (``YNL186w`` stays lowercase), or the ORF when the cell
    is empty.
    """
    orf = orf_of(identifier)
    perturbations: list[Any] = [
        GeneAdditionPerturbation(
            systematic_gene_name=orf,
            gene_namespace=SGD_S288C_NAMESPACE,
            perturbed_gene_name=gene if gene is not None else orf,
            source_organism="Saccharomyces cerevisiae",
            is_heterologous=False,
            localization=Localization.episomal_replicon,
            replicon_statement="URA3-based CEN plasmid pBY011",
            construct_name=f"FLEX {PLASMID.value} GAL1/10pr-{orf}",
            placement=None,
            provenance_gaps=[_placement_gap()],
        ),
        ReleasedIdentifierPerturbation(
            systematic_gene_name=HO_LOCUS.value,
            gene_namespace=SGD_S288C_NAMESPACE,
            perturbed_gene_name=HO_LOCUS.value,
            identifier_kind="locus symbol, as the paper writes it",
            released_kind=ReleasedKind.deletion,
            strain_label=identifier if PROBE_SEPARATOR in identifier else None,
            cassette=BARCODER.value,
            collection=BARCODER_COLLECTION,
            strain_id=QUERY_BACKGROUND.value,
        ),
    ]
    if query is not None:
        name, strain = QUERY_STRAINS[query]
        perturbations.append(
            ReleasedIdentifierPerturbation(
                systematic_gene_name=name,
                gene_namespace=SGD_S288C_NAMESPACE,
                perturbed_gene_name=name,
                identifier_kind="gene symbol, as Table S1 writes the allele",
                released_kind=ReleasedKind.deletion,
                cassette=QUERY_MARKER.value,
                strain_id=strain,
            )
        )
    return Genotype(perturbations=perturbations)


def genome_reference() -> ReferenceGenome:
    """BY4741, the background of the Barcoders and of both query strains."""
    return ReferenceGenome(
        species="Saccharomyces cerevisiae",
        strain=QUERY_BACKGROUND.value,
        assembly_set=SGD_S288C_R64,
        assembly_accession=SGD_S288C_R64_GENBANK_ACCESSION,
    )


# --------------------------------------------------------------------------- #
# Pooled log2 ratios
# --------------------------------------------------------------------------- #
class PooledColumn(BaseModel):
    """One measured log2-ratio column: where it is and what pool and dose it is."""

    table: RawTable
    column: int
    gene_column: int
    query: str | None
    mms_percent: float | None

    @property
    def screen_id(self) -> str:
        """``"<table>: <column header>"``, the released identity of the column."""
        return f"{self.table.table}: {self.table.header[self.column]}"


POOLED_COLUMNS: tuple[PooledColumn, ...] = (
    PooledColumn(table=S10, column=1, gene_column=2, query=None, mms_percent=None),
    PooledColumn(table=S14, column=2, gene_column=1, query="dun1", mms_percent=None),
    PooledColumn(table=S14, column=3, gene_column=1, query="ura3", mms_percent=None),
    PooledColumn(table=S15, column=1, gene_column=4, query="ura3", mms_percent=0.001),
    PooledColumn(table=S15, column=2, gene_column=4, query="ura3", mms_percent=None),
    PooledColumn(table=S16, column=1, gene_column=4, query="ura3", mms_percent=0.0001),
    PooledColumn(table=S16, column=2, gene_column=4, query="ura3", mms_percent=None),
    PooledColumn(table=S17, column=1, gene_column=4, query="dun1", mms_percent=0.001),
    PooledColumn(table=S17, column=2, gene_column=4, query="dun1", mms_percent=None),
    PooledColumn(table=S18, column=1, gene_column=4, query="dun1", mms_percent=0.0001),
    PooledColumn(table=S18, column=2, gene_column=4, query="dun1", mms_percent=None),
)

#: Released measured cells per column, in ``POOLED_COLUMNS`` order (5,256 in all);
#: Table S17's MMS column has two empty cells (YLR018C and YHR039C-A).
POOLED_CELLS: tuple[int, ...] = (4246, 52, 52, 197, 197, 135, 135, 75, 77, 45, 45)
POOLED_RECORDS = sum(POOLED_CELLS)
POOLED_EMPTY_CELLS = 2

_N_SAMPLES_NOTE = (
    "the article says replicates correlated (r = 0.7897) without a count, and no "
    "table says whether a value is one hybridization or a mean"
)


def pooled_units(column: PooledColumn) -> str:
    """The human-readable definition of one column's number, with its source."""
    return (
        "log2 ratio of barcode signal intensity (TAG4 microarray), galactose versus "
        f"glucose; value as released in {column.screen_id!r} of "
        f"{column.table.title!r}"
    )


def pooled_phenotype(
    value: float, column: PooledColumn, toxic: bool
) -> EnvironmentResponsePhenotype:
    """One released log2 ratio; Table S10's highlighted rows carry the toxic call."""
    return EnvironmentResponsePhenotype(
        measurement_type=MeasurementType.log2_ratio,
        assay_type=AssayType.pooled_competitive_growth_barcode,
        environment_response=value,
        category=ResponseCategory.sensitive if toxic else None,
        category_label=TOXIC_LABEL if toxic else None,
        units=pooled_units(column),
        screen_id=column.screen_id,
        provenance_gaps=[_gap("n_samples", _POOLED, _N_SAMPLES_NOTE)],
    )


def pooled_reference(dataset_name: str) -> EnvironmentResponseExperimentReference:
    """The same pool grown in glucose (not induced): log2 ratio 0 by construction."""
    return EnvironmentResponseExperimentReference(
        dataset_name=dataset_name,
        genome_reference=genome_reference(),
        environment_reference=pool_environment("D-glucose", None),
        phenotype_reference=EnvironmentResponsePhenotype(
            measurement_type=MeasurementType.log2_ratio,
            assay_type=AssayType.pooled_competitive_growth_barcode,
            environment_response=0.0,
            units=(
                "log2 ratio of barcode signal intensity (TAG4 microarray), galactose "
                "versus glucose; the glucose culture is the denominator"
            ),
            provenance_gaps=[_gap("n_samples", _POOLED, _N_SAMPLES_NOTE)],
        ),
    )


def pooled_experiments(
    tables: dict[str, list[tuple[Any, ...]]], toxic: list[bool], dataset_name: str
) -> Iterator[EnvironmentResponseExperiment]:
    """Every released log2-ratio cell, column by column in ``POOLED_COLUMNS`` order.

    ``tables`` maps a table label to its data rows and ``toxic`` is the Table S10
    fill, row-aligned. An empty cell is not a measurement and yields nothing.
    """
    for column in POOLED_COLUMNS:
        environment = pool_environment("galactose", column.mms_percent)
        for index, row in enumerate(tables[column.table.table]):
            value = row[column.column]
            if value is None:
                continue
            yield EnvironmentResponseExperiment(
                dataset_name=dataset_name,
                genotype=genotype(row[0], row[column.gene_column], column.query),
                environment=environment,
                phenotype=pooled_phenotype(
                    float(value), column, column.table is S10 and toxic[index]
                ),
            )


# --------------------------------------------------------------------------- #
# Colony size (Table S11)
# --------------------------------------------------------------------------- #
COLONY_RECORDS = S11.n_rows
COLONY_UNITS = (
    "'Difference in mean colony size' of Table S11, galactose versus glucose plates; "
    "the direction and normalization of the difference are not defined in the article"
)


def valid_spots(cell: str) -> int:
    """The smaller of the two ``valid Spots`` counts (``'4;3'`` -> 3).

    The column holds two counts whose order (glucose and galactose) is not defined;
    the smaller is the conservative number of colonies behind the difference.
    """
    return min(int(part) for part in cell.split(";"))


def colony_experiments(
    rows: list[tuple[Any, ...]], dataset_name: str
) -> Iterator[EnvironmentResponseExperiment]:
    """One record per Table S11 row."""
    environment = colony_environment("galactose")
    for orf, gene, _believability, difference, spots in rows:
        yield EnvironmentResponseExperiment(
            dataset_name=dataset_name,
            genotype=genotype(orf, gene, None),
            environment=environment,
            phenotype=EnvironmentResponsePhenotype(
                measurement_type=MeasurementType.colony_size,
                assay_type=AssayType.colony_size_array,
                environment_response=float(difference),
                n_samples=valid_spots(spots),
                sample_unit=SampleUnit.colony,
                units=COLONY_UNITS,
                screen_id=f"{S11.table}: {S11.header[3]}",
            ),
        )


def colony_reference(dataset_name: str) -> EnvironmentResponseExperimentReference:
    """The same array on glucose plates: a difference of 0 by construction."""
    return EnvironmentResponseExperimentReference(
        dataset_name=dataset_name,
        genome_reference=genome_reference(),
        environment_reference=colony_environment("D-glucose"),
        phenotype_reference=EnvironmentResponsePhenotype(
            measurement_type=MeasurementType.colony_size,
            assay_type=AssayType.colony_size_array,
            environment_response=0.0,
            units=COLONY_UNITS,
            provenance_gaps=[
                _gap(
                    "n_samples",
                    COLONY_ASSAY.provenance.page or "",
                    "the reference is the comparison's own glucose arm; its colony "
                    "count is one of the two undefined 'valid Spots' numbers",
                )
            ],
        ),
    )


# --------------------------------------------------------------------------- #
# dun1 confirmation assays (Table S14)
# --------------------------------------------------------------------------- #
#: The two answers that are a call; ``not tested`` is no measurement.
CONFIRMATION_CALLS: dict[str, ResponseCategory] = {
    "yes": ResponseCategory.sensitive,
    "no": ResponseCategory.no_change,
}
NOT_TESTED = "not tested"
NOT_AVAILABLE = "#N/A"
GROWTH_CURVE_RECORDS = 51
SPOT_RECORDS = 33
CONFIRMATION_RECORDS = GROWTH_CURVE_RECORDS + SPOT_RECORDS
FITNESS_CONTROL = _table_sv(1.0, S14, S14.header[7])
GROWTH_CURVE_UNITS = (
    "average G (log-phase slope of the growth curve) normalized to the control, "
    "dun1D::natMX carrying FLEX-HIS3 (control = 1.0)"
)
SPOT_UNITS = (
    "serial spot dilution on galactose: is the dun1D::natMX strain's growth defect "
    "confirmed against the control (Table S14 'yes' or 'no')"
)


def growth_curve_phenotype(
    fitness: float, sd: float, call: str
) -> EnvironmentResponsePhenotype:
    """A triplicate growth-curve fitness score, its SD and the article's call.

    ``sample_unit`` is ``technical_replicate``: the article says only "Cultures were
    grown in triplicate", which does not state independent colonies, so the label
    that claims less is used.
    """
    return EnvironmentResponsePhenotype(
        measurement_type=MeasurementType.relative_growth_rate,
        assay_type=AssayType.liquid_od_growth,
        environment_response=fitness,
        environment_response_uncertainty=sd,
        environment_response_uncertainty_type=UncertaintyType.sample_sd,
        n_samples=TRIPLICATE.value,
        sample_unit=SampleUnit.technical_replicate,
        category=CONFIRMATION_CALLS[call],
        category_label=call,
        units=GROWTH_CURVE_UNITS,
        screen_id=f"{S14.table}: {S14.header[7]}",
    )


def spot_phenotype(call: str) -> EnvironmentResponsePhenotype:
    """A serial spot-dilution confirmation call (``yes`` or ``no``)."""
    return EnvironmentResponsePhenotype(
        measurement_type=MeasurementType.categorical,
        assay_type=AssayType.spot_dilution,
        category=CONFIRMATION_CALLS[call],
        category_label=call,
        units=SPOT_UNITS,
        screen_id=f"{S14.table}: {S14.header[5]}",
        provenance_gaps=[
            _gap(
                "n_samples",
                SPOT_ASSAY.provenance.page or "",
                "no replicate count is given for the spot dilutions",
            )
        ],
    )


def confirmation_references(
    dataset_name: str,
) -> dict[AssayType, EnvironmentResponseExperimentReference]:
    """The control strain of each assay: fitness 1.0, or the unaffected spot call."""
    return {
        AssayType.liquid_od_growth: EnvironmentResponseExperimentReference(
            dataset_name=dataset_name,
            genome_reference=genome_reference(),
            environment_reference=growth_curve_environment(),
            phenotype_reference=EnvironmentResponsePhenotype(
                measurement_type=MeasurementType.relative_growth_rate,
                assay_type=AssayType.liquid_od_growth,
                environment_response=FITNESS_CONTROL.value,
                units=GROWTH_CURVE_UNITS,
                provenance_gaps=[
                    _gap(
                        "n_samples",
                        "Materials and Methods, 'Liquid growth curve assays'",
                        "the control's own replicate count is not stated",
                    )
                ],
            ),
        ),
        AssayType.spot_dilution: EnvironmentResponseExperimentReference(
            dataset_name=dataset_name,
            genome_reference=genome_reference(),
            environment_reference=spot_environment(),
            phenotype_reference=EnvironmentResponsePhenotype(
                measurement_type=MeasurementType.categorical,
                assay_type=AssayType.spot_dilution,
                category=ResponseCategory.no_change,
                units=SPOT_UNITS,
                provenance_gaps=[
                    _gap(
                        "n_samples",
                        SPOT_ASSAY.provenance.page or "",
                        "no replicate count is given for the spot dilutions",
                    )
                ],
            ),
        ),
    }


def confirmation_experiments(
    rows: list[tuple[Any, ...]], dataset_name: str
) -> Iterator[EnvironmentResponseExperiment]:
    """Growth-curve records (Table S14 row order), then spot-dilution records.

    A growth-curve record needs the released fitness score: the one row whose three
    growth-curve cells are ``#N/A`` (YHR087W, ``not tested``) yields none. A spot
    record needs a ``yes`` or ``no``: the 19 ``not tested`` rows yield none.
    """
    growth = growth_curve_environment()
    for row in rows:
        if row[7] == NOT_AVAILABLE:
            continue
        yield EnvironmentResponseExperiment(
            dataset_name=dataset_name,
            genotype=genotype(row[0], row[1], "dun1"),
            environment=growth,
            phenotype=growth_curve_phenotype(float(row[7]), float(row[9]), row[6]),
        )
    spot = spot_environment()
    for row in rows:
        if row[5] == NOT_TESTED:
            continue
        yield EnvironmentResponseExperiment(
            dataset_name=dataset_name,
            genotype=genotype(row[0], row[1], "dun1"),
            environment=spot,
            phenotype=spot_phenotype(row[5]),
        )


# --------------------------------------------------------------------------- #
# Raw mirror
# --------------------------------------------------------------------------- #
def _data_root() -> str:
    """``DATA_ROOT`` from the environment (the mirror and build tree live under it)."""
    return os.environ["DATA_ROOT"]


def raw_mirror_dir(data_root: str | None = None) -> Path:
    """``$DATA_ROOT/torchcell-raw/douglasFunctionalAnalysisBarcoder2012``."""
    return Path(data_root or _data_root()) / RAW_DIR_REL


def load_manifest(data_root: str | None = None) -> Manifest:
    """Read the raw mirror's ``manifest.json`` (the retrieval record)."""
    path = raw_mirror_dir(data_root) / "manifest.json"
    return Manifest.model_validate_json(path.read_text())


def manifest_sha256(manifest: Manifest, relpath: str) -> str:
    """The recorded sha256 of one mirror file."""
    for record in manifest.files:
        if record.path == relpath:
            return record.sha256
    raise KeyError(f"{relpath} is not in the raw-mirror manifest")


def link_raw(raw_dir: str, tables: tuple[RawTable, ...]) -> None:
    """Link the pinned workbooks into ``raw/``, each verified against its pin.

    The module constant is the pin; the manifest is the retrieval record and must
    carry the same digest, else ``ManifestPinMismatchError`` names both.
    """
    data_root = _data_root()
    manifest = load_manifest(data_root)
    os.makedirs(raw_dir, exist_ok=True)
    for table in tables:
        check_manifest_pin(
            table.relpath, manifest_sha256(manifest, table.relpath), table.sha256
        )
        src = raw_mirror_dir(data_root) / table.relpath
        if not src.exists():
            raise RuntimeError(f"required raw artifact missing from mirror: {src}")
        link_verified(src, osp.join(raw_dir, table.filename), table.sha256)


class ReleaseAccounting(BaseModel):
    """Released measurements against stored records, written beside the store."""

    dataset: str
    released_measurements: int
    stored_records: int
    not_a_measurement: dict[str, int]
    notes: list[str]


def _publication() -> Publication:
    return Publication(
        pubmed_id=PMID,
        pubmed_url=f"https://pubmed.ncbi.nlm.nih.gov/{PMID}/",
        doi=DOI,
        doi_url=f"https://doi.org/{DOI}",
    )


def _write_store(
    dataset: ExperimentDataset,
    records: Iterator[tuple[Experiment, ExperimentReference]],
    expected: int,
    accounting: ReleaseAccounting,
) -> None:
    """Write the records to the LMDB and the accounting beside it; check the count."""
    publication = _publication()
    os.makedirs(dataset.preprocess_dir, exist_ok=True)
    os.makedirs(dataset.processed_dir, exist_ok=True)
    env, interned_env = dataset._open_write_lmdb(
        osp.join(dataset.processed_dir, "lmdb")
    )
    idx = 0
    with env.begin(write=True) as txn, interned_env.begin(write=True) as itxn:
        for experiment, reference in tqdm(records, desc=dataset.name, total=expected):
            txn.put(
                f"{idx}".encode(),
                dataset._intern_record(experiment, reference, publication, itxn),
            )
            idx += 1
    env.close()
    interned_env.close()
    if idx != expected:
        raise RuntimeError(f"{dataset.name}: wrote {idx} records, expected {expected}")
    with open(osp.join(dataset.preprocess_dir, "release_accounting.json"), "w") as out:
        json.dump(accounting.model_dump(), out, indent=2)
    log.info("Wrote %d %s records to LMDB", idx, dataset.name)


# --------------------------------------------------------------------------- #
# Dataset classes
# --------------------------------------------------------------------------- #
@register_dataset
class Douglas2012BarflexOverexpressionDataset(ExperimentDataset):
    """Pooled barFLEX log2 ratios, one record per released cell (5,256)."""

    organism = Organism.scerevisiae

    def __init__(
        self,
        root: str = "data/torchcell/barflex_overexpression_douglas2012",
        io_workers: int = 0,
        transform: Callable[..., Any] | None = None,
        pre_transform: Callable[..., Any] | None = None,
        **kwargs: Any,
    ) -> None:
        """Initialize; every ORF is stored under the identifier its table releases."""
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
        """Tables S10 and S14 to S18."""
        return list(POOLED_PINS)

    def download(self) -> None:
        """Link the six workbooks from the raw mirror, sha256 verified."""
        link_raw(self.raw_dir, POOLED_TABLES)

    @post_process
    def process(self) -> None:
        """Build one record per released log2-ratio cell; write the LMDB."""
        verify_raw_files(self.raw_dir, POOLED_PINS)
        tables = {
            table.table: read_table(osp.join(self.raw_dir, table.filename), table)
            for table in POOLED_TABLES
        }
        toxic = read_toxic_fill(osp.join(self.raw_dir, S10.filename))
        reference = pooled_reference(self.name)
        _write_store(
            self,
            ((e, reference) for e in pooled_experiments(tables, toxic, self.name)),
            POOLED_RECORDS,
            ReleaseAccounting(
                dataset=self.name,
                released_measurements=POOLED_RECORDS,
                stored_records=POOLED_RECORDS,
                not_a_measurement={
                    "empty cells of Table S17 'Dun1 (0.001 MS)-Log2 Ratio'": (
                        POOLED_EMPTY_CELLS
                    )
                },
                notes=[
                    "one record per released log2-ratio cell of Tables S10 and S14 "
                    "to S18; the difference columns are arithmetic on stored cells "
                    "and are not stored",
                    "the two rows with an empty Table S17 MMS cell (YLR018C::BFLEX, "
                    "YHR039C-A::BFLEX) carry a 'dun1(MMS)-dun1 (standard)' value equal "
                    "to minus their stored standard value (-1.737, -1.7): the empty "
                    "cell read as 0, so the difference holds no MMS measurement",
                ],
            ),
        )

    def preprocess_raw(self, df: Any, preprocess: dict[str, Any] | None = None) -> Any:
        """Preprocessing is handled inside process() for this dataset."""
        return df

    def create_experiment(self) -> None:
        """Experiment construction is handled inline in process() for this dataset."""
        raise NotImplementedError


@register_dataset
class Douglas2012BarflexColonySizeDataset(ExperimentDataset):
    """Table S11 colony-size differences on galactose plates (422 records)."""

    organism = Organism.scerevisiae

    def __init__(
        self,
        root: str = "data/torchcell/barflex_colony_size_douglas2012",
        io_workers: int = 0,
        transform: Callable[..., Any] | None = None,
        pre_transform: Callable[..., Any] | None = None,
        **kwargs: Any,
    ) -> None:
        """Initialize; every ORF is stored under the name Table S11 releases."""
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
        """Table S11."""
        return list(COLONY_PINS)

    def download(self) -> None:
        """Link the workbook from the raw mirror, sha256 verified."""
        link_raw(self.raw_dir, (S11,))

    @post_process
    def process(self) -> None:
        """Build one record per Table S11 row; write the LMDB."""
        verify_raw_files(self.raw_dir, COLONY_PINS)
        rows = read_table(osp.join(self.raw_dir, S11.filename), S11)
        reference = colony_reference(self.name)
        _write_store(
            self,
            ((e, reference) for e in colony_experiments(rows, self.name)),
            COLONY_RECORDS,
            ReleaseAccounting(
                dataset=self.name,
                released_measurements=COLONY_RECORDS,
                stored_records=COLONY_RECORDS,
                not_a_measurement={},
                notes=[
                    "the 'Calibrated P (Believability)' column (422 cells) is not "
                    "stored: the article does not define it and no schema field "
                    "holds it without asserting it is a p-value"
                ],
            ),
        )

    def preprocess_raw(self, df: Any, preprocess: dict[str, Any] | None = None) -> Any:
        """Preprocessing is handled inside process() for this dataset."""
        return df

    def create_experiment(self) -> None:
        """Experiment construction is handled inline in process() for this dataset."""
        raise NotImplementedError


@register_dataset
class Douglas2012Dun1SdlConfirmationDataset(ExperimentDataset):
    """Table S14 growth-curve fitness (51) and spot-dilution calls (33)."""

    organism = Organism.scerevisiae

    def __init__(
        self,
        root: str = "data/torchcell/dun1_sdl_confirmation_douglas2012",
        io_workers: int = 0,
        transform: Callable[..., Any] | None = None,
        pre_transform: Callable[..., Any] | None = None,
        **kwargs: Any,
    ) -> None:
        """Initialize; every ORF is stored under the name Table S14 releases."""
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
        """Table S14."""
        return list(CONFIRMATION_PINS)

    def download(self) -> None:
        """Link the workbook from the raw mirror, sha256 verified."""
        link_raw(self.raw_dir, (S14,))

    @post_process
    def process(self) -> None:
        """Build the growth-curve and spot-dilution records; write the LMDB."""
        verify_raw_files(self.raw_dir, CONFIRMATION_PINS)
        rows = read_table(osp.join(self.raw_dir, S14.filename), S14)
        references = confirmation_references(self.name)
        _write_store(
            self,
            (
                (e, references[e.phenotype.assay_type])  # type: ignore[index]
                for e in confirmation_experiments(rows, self.name)
            ),
            CONFIRMATION_RECORDS,
            ReleaseAccounting(
                dataset=self.name,
                released_measurements=CONFIRMATION_RECORDS,
                stored_records=CONFIRMATION_RECORDS,
                not_a_measurement={
                    "growth-curve cells '#N/A' (YHR087W, not tested)": (
                        S14.n_rows - GROWTH_CURVE_RECORDS
                    ),
                    "spot-assay cells 'not tested'": S14.n_rows - SPOT_RECORDS,
                },
                notes=[
                    "'Raw fitness defect (1-fitness)' is 1 minus the stored fitness "
                    "score and is not stored"
                ],
            ),
        )

    def preprocess_raw(self, df: Any, preprocess: dict[str, Any] | None = None) -> Any:
        """Preprocessing is handled inside process() for this dataset."""
        return df

    def create_experiment(self) -> None:
        """Experiment construction is handled inline in process() for this dataset."""
        raise NotImplementedError


#: Registry name (``ENVIRONMENT_RESPONSE_DATASETS`` key) of each store, by root basename.
REGISTRY_NAMES: tuple[str, ...] = (
    "barflex_overexpression_douglas2012",
    "barflex_colony_size_douglas2012",
    "dun1_sdl_confirmation_douglas2012",
)


def verify_build(dataset_root: str, data_root: str | None = None) -> Any:
    """The environment-response family's L0-L4 gate for one of the three stores.

    What ``build_dataset_lmdb --verify`` calls. The store is picked from the root's
    basename, and a root that is none of this module's stores is refused.
    """
    from torchcell.verification.runners import verify_environment_response_entry

    name = osp.basename(osp.normpath(dataset_root))
    if name not in REGISTRY_NAMES:
        raise ValueError(
            f"{dataset_root} is not a Douglas 2012 store: {REGISTRY_NAMES}"
        )
    return verify_environment_response_entry(name, data_root or _data_root())


def main() -> None:
    """Build/load the three datasets for interactive debugging."""
    from dotenv import load_dotenv

    load_dotenv()
    data_root = os.environ["DATA_ROOT"]
    for cls, slug in (
        (Douglas2012BarflexOverexpressionDataset, "barflex_overexpression"),
        (Douglas2012BarflexColonySizeDataset, "barflex_colony_size"),
        (Douglas2012Dun1SdlConfirmationDataset, "dun1_sdl_confirmation"),
    ):
        dataset = cls(root=osp.join(data_root, f"data/torchcell/{slug}_douglas2012"))
        print(f"{cls.__name__}: len = {len(dataset)}")
        print(json.dumps(dataset[0]["experiment"], indent=2, default=str)[:1500])


if __name__ == "__main__":
    main()
