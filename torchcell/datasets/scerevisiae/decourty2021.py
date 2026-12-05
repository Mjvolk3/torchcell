# torchcell/datasets/scerevisiae/decourty2021
# [[torchcell.datasets.scerevisiae.decourty2021]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/datasets/scerevisiae/decourty2021
# Test file: tests/torchcell/datasets/scerevisiae/test_decourty2021.py
"""Decourty 2021 genetic interaction mapping (GIM) screens of RNA-metabolism mutants.

Decourty et al. 2021 (Nucleic Acids Res, doi:10.1093/nar/gkab680; PMID 34358317; PMC8421204,
the PMID from the NCBI id converter for that PMCID) ran 154 GIM screens: a MAT-alpha query mutant is mated to a POOL of barcoded
target mutants (the gene deletion collection plus a DAmP collection for essential
genes), haploid double mutants are selected in liquid culture, and the two barcodes of
every target are read on a microarray against a reference population. The released
value is the log2 of the query/reference ratio, log2(Q/R), averaged over at least two
independent screens.

TWO STORES, one per released matrix (both 5,063 target rows x 154 screen columns):

- ``DmiDecourty2021Dataset``: Supplementary Table S3, sheet ``raw_results``, the
  paper's "primary table of 730 139 ratios". The description sheet of S3 is titled
  "Pleiotropy corrected average log2(Q/R) values", which contradicts the paper's text
  and the arithmetic below; the sheet name and the paper decide.
- ``DmiPleiotropyCorrectedDecourty2021Dataset``: Supplementary Table S5, sheet
  ``table``, the same cells multiplied by ``(1 - PI)^3`` with PI the target's
  pleiotropy index of Supplementary Table S4. MEASURED on the release: S5 equals
  ``S3 * (1 - PI)^3`` to 1e-9 in 730,138 of 730,139 numeric cells. The one exception
  is target YDR155C (CPR1) in screen ``YMR300C_ADE4_DEL``: S3 holds 1.1831, S5 holds
  the integer -25201 (PI = 0). It is stored AS RELEASED and named here for modeling
  time.

RECORD = one numeric cell = one (target mutant x query screen)
``GeneInteractionExperiment``:

- GENOTYPE: two perturbations, named as released. No genome is consulted.
  The TARGET is the row: ``Name`` / ``Gene`` (S3) or ``Systematic name`` / ``Gene
  name`` (S5), with the row's type label. ``DEL`` is a
  ``BarcodedKanMxDeletionPerturbation`` (the barcodes are the read-out; the release
  carries no barcode sequence), ``DAMP`` a ``ConditionalAllelePerturbation`` of class
  ``damp``.
  The QUERY is the column. The column header (``YMR184W_ADD37_DEL``) is joined to
  Supplementary Table S2, whose ``Sample name`` minus the replicate suffix is the same
  label, and the query is named by S2's ``Screen ORF`` and ``Screen gene``. Three S3/S5
  headers print ``.`` where S2 prints ``-`` (``YML058W.A`` for ``YML058W-A``); the
  header is kept verbatim on ``phenotype.screen_id`` and the join compares the S2
  label with ``-`` written as ``.``. ``DEL`` is a ``NatMxDeletionPerturbation`` (the
  KanMX cassette replaced by the MAT-alpha-specific nourseothricin cassette), ``DAMP``
  a ``ConditionalAllelePerturbation`` of class ``damp``, ``TETO2`` one of class
  ``promoter_replacement`` (tetO2 placed upstream of the coding sequence; doxycycline
  is on the environment). The 15 snoRNA queries carry S2 names that are not ORF-shaped
  (``snR3``), so each is a ``ReleasedIdentifierPerturbation`` of kind ``deletion``.
  A column whose query gene is also the row's gene is stored like every other cell.
- ENVIRONMENT: the haploid double-mutant selection culture. Liquid YPD at the paper's
  own recipe (1% Bactopeptone, so a loader-local medium with ``base_medium == "YPD"``),
  G418 at 0.2 mg/ml, nourseothricin, and for the four TETO2 screens doxycycline at
  10 ug/ml. The nourseothricin dose is stored as ``DoseBasis.fixed`` with no number:
  the mirror OCR prints it as ``20 g/ml`` with a control byte (0x03) for the prefix,
  so the number has no readable unit and is flagged for review rather than guessed. ``temperature`` and ``aerobicity`` are typed gaps: the paper states 30 C
  for the pool recovery and the diploid culture and no temperature or oxygen regime
  for the selection culture, deferring the protocol to its references 8 and 29, which
  are not mirrored. ``duration_hours`` takes the conservative lower end of each
  stated range (45 of "45-60 h"; 16 of "16-24 h" for the TETO2 screens).
- PHENOTYPE: ``GeneInteractionPhenotype`` with ``gene_interaction`` the released
  log2(Q/R) (S3) or adjusted log2(Q/R) (S5), ``graph_level="edge"``, ``screen_id`` the
  released column header (S3 headers without their ``_mean`` suffix, so one screen
  carries the same id in both stores), ``n_samples = 2`` screens. The source says each value
  combines "at least two independent screens"; S2 lists 2 replicates for 139 screens,
  3 for 12 and 4 for 3, and no released column says how many replicates carried a
  given target, so the conservative lower end is stored. No p-value and no dispersion
  is released: typed gaps.

COUNTS (per store; ``preprocess/release_accounting.json`` is the accounting): 5,063 x
154 = 779,702 cells, of which 730,139 are numeric and stored and 49,563 hold the
string ``NA`` (the release's own missing-value marker, no measurement) and are not
records. Nothing else is left out.

NOT STORED from this release, deliberately: S4 (the pleiotropy index, one value per
target, a property of the screen set and not an experiment), S6 and S9 (profile
correlations and RECAP links, derived analyses over these same cells), S7 and S8
(literature clusters and their GO annotation), S1, S10 and S11 (query, oligonucleotide
and validation strain lists). S1 labels the MTQ2 query ``DEL`` where S2 and the S3/S5
headers label it ``DAMP``; the headers of the stored tables are used. The per-screen
microarray data of the 326 replicate screens are in GEO (GSE119174) and ArrayExpress
(E-MTAB-7191), not in this release's supplementary zip, and are not loaded here.

DATA SOURCE: ``gkab680_supplemental_files.zip`` in the raw mirror
``$DATA_ROOT/torchcell-raw/decourtyInvestigationRNAMetabolism2021/`` (PMC open-data
bucket), pinned by ``ZIP_SHA256``. The loader reads members ``S2_Table.xlsx``,
``S3_Table.xlsx`` and ``S5_Table.xlsx`` from the verified container.
"""

from __future__ import annotations

import io
import logging
import os
import os.path as osp
import re
import zipfile
from collections.abc import Callable
from pathlib import Path
from typing import Any, ClassVar

import pandas as pd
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
from torchcell.datamodels.media import YPD_LIQUID
from torchcell.datamodels.schema import (
    SGD_S288C_NAMESPACE,
    BarcodedKanMxDeletionPerturbation,
    Concentration,
    ConcentrationUnit,
    ConditionalAlleleClass,
    ConditionalAllelePerturbation,
    DoseBasis,
    Environment,
    EnvironmentPerturbationType,
    Experiment,
    ExperimentReference,
    GeneInteractionExperiment,
    GeneInteractionExperimentReference,
    GeneInteractionPhenotype,
    GenePerturbationType,
    Genotype,
    Media,
    NatMxDeletionPerturbation,
    Publication,
    ReferenceGenome,
    ReleasedIdentifierPerturbation,
    ReleasedKind,
    SampleUnit,
    SmallMoleculePerturbation,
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

DOI = "10.1093/nar/gkab680"
PMID = "34358317"
PMCID = "PMC8421204"

CITATION_KEY = "decourtyInvestigationRNAMetabolism2021"
RAW_DIR_REL = f"torchcell-raw/{CITATION_KEY}"

ZIP_FILENAME = "gkab680_supplemental_files.zip"
ZIP_REL = f"data/{ZIP_FILENAME}"
ZIP_SHA256 = "77f975276afb6d82be2e282c90eec89c0d2f2308a7bf3d785b2401110e09f613"

PAPER_MD = "paper.md"
PAPER_MD_SHA256 = "fd9745c28513040446a892365879fc29ce4b1950c9e0b372945832c349434b3c"

#: Zip members and sheets the loader reads.
S2_MEMBER = "S2_Table.xlsx"
S2_SHEET = "table"
S3_MEMBER = "S3_Table.xlsx"
S3_SHEET = "raw_results"
S5_MEMBER = "S5_Table.xlsx"
S5_SHEET = "table"

#: S2 columns the query join reads.
S2_GENE_COL = "Screen gene"
S2_ORF_COL = "Screen ORF"
S2_SAMPLE_COL = "Sample name"

#: The release's missing-value marker in S3 and S5.
MISSING_MARKER = "NA"
#: Leading non-value columns of S3 and S5 (name, gene, type, one annotation column).
N_ANNOTATION_COLS = 4
#: S3 column headers carry this suffix; S5 headers and S2 sample names do not.
S3_HEADER_SUFFIX = "_mean"

TYPE_DELETION = "DEL"
TYPE_DAMP = "DAMP"
TYPE_TETO2 = "TETO2"

_SYSTEMATIC_RE = re.compile(r"^Y[A-P][LR]\d{3}[WC](-[A-Z])?$")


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


_GIM_SCREENS = "Materials and Methods, 'GIM screens'"
_STRAINS = "Materials and Methods, 'Strains and plasmids'"

_SELECTION_QUOTE = (
    "After sporulation, cells were recovered in YPD medium (2% glucose, 1% Difco yeast "
    "extract, 1% Difco Bactopeptone), incubated for 6 hours without antibiotics and "
    "grown for 45\u201360 h in the presence of 0.2 mg/ml G418 and 20 \x03g/ml "
    "nourseothricin."
)
_DOXYCYCLINE_QUOTE = (
    "For Tet-off query strains and screens, doxycyclin at 10 \u03bcg/ml was included in "
    "the dual antibiotic haploid selection step for 16\u201324 h in liquid culture."
)

YPD_RECIPE = _paper(
    {"D-glucose": 2.0, "yeast extract": 1.0, "peptone": 1.0},
    _SELECTION_QUOTE,
    _GIM_SCREENS,
    note="percent, read as w/v; 1% Bactopeptone, where the shared YPD_LIQUID states 2%",
)
G418_G_PER_L = _paper(
    0.2, _SELECTION_QUOTE, _GIM_SCREENS, note="0.2 mg/ml is 0.2 g/L; number unchanged"
)
NOURSEOTHRICIN_PRESENT = _paper(
    "nourseothricin",
    _SELECTION_QUOTE,
    _GIM_SCREENS,
    note="the OCR prints the dose as '20 g/ml' with a control byte (0x03) for the unit "
    "prefix, so the number is not stored and the dose is DoseBasis.fixed; flagged "
    "for review against the publisher PDF",
)
SELECTION_HOURS = _paper(
    45.0,
    _SELECTION_QUOTE,
    _GIM_SCREENS,
    note="the source gives a RANGE (45-60 h) and no per-screen value; no companion "
    "statistic permits a back-solve, so the conservative lower end is stored",
)
DOXYCYCLINE_UG_PER_ML = _paper(10.0, _DOXYCYCLINE_QUOTE, _GIM_SCREENS)
DOXYCYCLINE_HOURS = _paper(
    16.0,
    _DOXYCYCLINE_QUOTE,
    _GIM_SCREENS,
    note="the source gives a RANGE (16-24 h) for the Tet-off selection step; the "
    "conservative lower end is stored",
)
N_SCREENS = _paper(
    2,
    "Finally, results from at least two independent screens were expressed as the "
    "log<sub>2</sub> of the ratio between the screen of interest and the reference "
    "(Q/R) and combined to obtain GI estimates.",
    _GIM_SCREENS,
    note="'at least two': Supplementary Table S2 lists 2 replicate screens for 139 "
    "queries, 3 for 12 and 4 for 3, and no released column says how many replicates "
    "carried a given target, so the conservative lower end is stored for every record",
)
NO_INTERACTION_VALUE = _paper(
    0.0,
    "null values indicate no interaction",
    "Results, 'Correcting for pleiotropic behavior improves the specificity of GIs'",
    note="the reference phenotype: log2(Q/R) = 0 is the stated no-interaction value",
)
PLEIOTROPY_CORRECTION = _paper(
    "(1 - PI)^3",
    "Each initial log<sub>2</sub>(Q/R) value was multiplied with "
    "$(1 - \\mathrm{PI})^{3}$ to decrease the weight of mutants showing a response in "
    "most screens.",
    _GIM_SCREENS,
    note="what Supplementary Table S5 holds relative to S3; measured on the release, "
    "730,138 of 730,139 numeric cells satisfy it to 1e-9",
)
PRIMARY_TABLE = _paper(
    730139,
    "to obtain a primary table of 730 139 ratios between the levels of a mutant in a "
    "given screen and its levels in a control population (log<sub>2</sub> transformed "
    "values, Supplementary Table S3)",
    "Results, 'Correcting for pleiotropic behavior improves the specificity of GIs'",
    note="equals the numeric cells counted in S3 sheet raw_results",
)
QUERY_DELETION_CASSETTE = _paper(
    "NatMX",
    "Briefly, MAT- query strains were obtained by replacing the KanMX resistance "
    "cassette in strains from the gene deletion collection (30) with a Pr--Nat cassette "
    "that expresses the nourseothricin resistance gene only in the context of a haploid "
    "MAT- strain.",
    _GIM_SCREENS,
    note="the query deletion carries a nourseothricin resistance cassette; the OCR "
    "dropped the alpha of 'MAT-alpha' and 'Pr-alpha-Nat'",
)
QUERY_TETO2 = _paper(
    ConditionalAlleleClass.promoter_replacement,
    "For the Tet-off strains, we used the pCM224 vector (38) to amplify the G418 "
    "resistance cassette and place the tetO2 sequence upstream the start position for "
    "the coding sequence of selected genes.",
    _STRAINS,
)
TARGET_DELETION_COLLECTION = _paper(
    "gene deletion collection",
    "The tested targets included the gene deletion collection and 900 strains in which "
    "essential genes were affected by mRNA destabilization (DAmP).",
    "Abstract",
)
TARGET_DAMP_COLLECTION = _paper(
    "DAmP strains collection",
    "The generation and details of the DAmP strains collection were previously "
    "published (18).",
    _STRAINS,
)
BARCODE_READOUT = _paper(
    "barcode microarray",
    "Barcode DNA relative levels were measured using custom microarrays",
    _GIM_SCREENS,
)

_PAPER_LOOKED_IN = Provenance(
    source_uri=PAPER_MD,
    citation_key=CITATION_KEY,
    sha256=PAPER_MD_SHA256,
    page=_GIM_SCREENS,
)
_RELEASE_LOOKED_IN = Provenance(
    source_uri=ZIP_REL, citation_key=CITATION_KEY, sha256=ZIP_SHA256
)

#: Typed absences on every phenotype: the release carries one averaged value per cell.
PHENOTYPE_GAPS = [
    ProvenanceGap(
        field=field,
        reason=ProvenanceGapReason.not_reported_by_primary,
        looked_in=_RELEASE_LOOKED_IN,
        note="Supplementary Tables S3 and S5 release one averaged log2(Q/R) per "
        "(target, screen) and no test or dispersion of it",
    )
    for field in (
        "gene_interaction_p_value",
        "gene_interaction_uncertainty",
        "gene_interaction_uncertainty_type",
    )
]

#: Typed absences on the selection-culture environment.
ENVIRONMENT_GAPS = [
    ProvenanceGap(
        field=field,
        reason=ProvenanceGapReason.deferred_pending_source_review,
        looked_in=_PAPER_LOOKED_IN,
        note="the paper states 30 C for the pool recovery and the diploid culture and "
        "nothing for the haploid selection culture; it defers the protocol to its "
        "references 8 (Decourty 2008) and 29, which are not mirrored",
    )
    for field in ("temperature", "aerobicity")
]


def decourty_ypd() -> Media:
    """Liquid YPD at the paper's recipe: the shared object with 1% peptone.

    ``base_medium`` stays ``"YPD"``, so the medium joins the YPD family as a derived
    member; the peptone row states this paper's percentage and every component carries
    this paper's sentence beside the library's.
    """
    percents: dict[str, float] = YPD_RECIPE.value
    components = []
    for component in YPD_LIQUID.components:
        name = component.compound.name
        components.append(
            component.model_copy(
                update={
                    "concentration": Concentration(
                        value=percents[name], unit=ConcentrationUnit.percent_w_v
                    ),
                    "provenance": [YPD_RECIPE],
                }
            )
        )
    return Media.model_validate(
        {
            **YPD_LIQUID.model_dump(),
            "name": "YPD (2% glucose, 1% yeast extract, 1% Bactopeptone), liquid",
            "components": [component.model_dump() for component in components],
            "provenance": [YPD_RECIPE.model_dump()],
        }
    )


def selection_environment(query_type: str) -> Environment:
    """The haploid selection culture of a screen, by the query's type label."""
    perturbations: list[EnvironmentPerturbationType] = [
        SmallMoleculePerturbation(
            compound=resolved_compound("G418"),
            concentration=Concentration(
                value=G418_G_PER_L.value, unit=ConcentrationUnit.g_per_l
            ),
        ),
        SmallMoleculePerturbation(
            compound=resolved_compound(NOURSEOTHRICIN_PRESENT.value),
            concentration=Concentration(basis=DoseBasis.fixed),
        ),
    ]
    duration = SELECTION_HOURS.value
    if query_type == TYPE_TETO2:
        perturbations.append(
            SmallMoleculePerturbation(
                compound=resolved_compound("doxycycline"),
                concentration=Concentration(
                    value=DOXYCYCLINE_UG_PER_ML.value, unit=ConcentrationUnit.ug_per_ml
                ),
            )
        )
        duration = DOXYCYCLINE_HOURS.value
    return Environment(
        media=decourty_ypd(),
        temperature=None,
        perturbations=perturbations,
        aerobicity=None,
        duration_hours=duration,
        provenance_gaps=ENVIRONMENT_GAPS,
    )


# --------------------------------------------------------------------------- #
# Raw mirror
# --------------------------------------------------------------------------- #
def _data_root() -> str:
    """``DATA_ROOT`` from the environment (the mirror + build tree live under it)."""
    return os.environ["DATA_ROOT"]


def raw_mirror_dir(data_root: str | None = None) -> Path:
    """``$DATA_ROOT/torchcell-raw/decourtyInvestigationRNAMetabolism2021``."""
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


def read_sheet(zip_path: str | Path, member: str, sheet: str) -> pd.DataFrame:
    """One worksheet of one workbook inside the container, every cell as released.

    ``keep_default_na=False`` keeps the string ``NA`` a string, so a missing-value
    marker is told apart from a blank cell.
    """
    with zipfile.ZipFile(zip_path) as container:
        payload = container.read(member)
    return pd.read_excel(
        io.BytesIO(payload),
        sheet_name=sheet,
        engine="openpyxl",
        dtype=object,
        keep_default_na=False,
    )


# --------------------------------------------------------------------------- #
# Released identities
# --------------------------------------------------------------------------- #
class UnknownMutantTypeError(ValueError):
    """A type label that is not DEL, DAMP or TETO2: no perturbation class is stated."""


class ScreenNotInS2Error(ValueError):
    """A screen column whose label Supplementary Table S2 does not list."""


class UnreadableCellError(ValueError):
    """A value cell that is neither a number nor the release's ``NA`` marker."""


class QueryScreen(BaseModel):
    """One screen column: its released header and the query S2 names for it."""

    header: str
    orf: str
    gene: str
    mutant_type: str
    n_replicate_screens: int


class ReleaseAccounting(BaseModel):
    """Released cells against stored records for one store."""

    dataset: str
    member: str
    sheet: str
    target_rows: int
    screen_columns: int
    cells: int
    numeric_cells: int
    missing_marker_cells: int
    stored_records: int


def s2_queries(s2: pd.DataFrame) -> dict[str, QueryScreen]:
    """``screen label -> query`` from Supplementary Table S2, one entry per screen.

    The label is the ``Sample name`` minus its replicate suffix; the type is the
    label's last token. The S2 mapping is keyed with ``-`` written as ``.`` because
    that is how three S3/S5 headers print it (``YML058W.A_HUG1_DEL``).
    """
    queries: dict[str, QueryScreen] = {}
    for sample, orf, gene in zip(
        s2[S2_SAMPLE_COL], s2[S2_ORF_COL], s2[S2_GENE_COL], strict=True
    ):
        label = str(sample).rsplit("_", 1)[0]
        key = label.replace("-", ".")
        previous = queries.get(key)
        queries[key] = QueryScreen(
            header=key,
            orf=str(orf).strip(),
            gene=str(gene).strip(),
            mutant_type=label.rsplit("_", 1)[1],
            n_replicate_screens=1
            if previous is None
            else previous.n_replicate_screens + 1,
        )
    return queries


def screen_columns(
    table: pd.DataFrame, queries: dict[str, QueryScreen]
) -> list[tuple[str, QueryScreen]]:
    """``(table column, query)`` for every value column, in released order.

    The ``_mean`` suffix of an S3 header is removed to get the screen label. A label
    S2 does not list raises ``ScreenNotInS2Error``: the query's released name comes
    from S2, and a screen without one cannot be named.
    """
    columns: list[tuple[str, QueryScreen]] = []
    for column in list(table.columns)[N_ANNOTATION_COLS:]:
        label = str(column).removesuffix(S3_HEADER_SUFFIX)
        if label not in queries:
            raise ScreenNotInS2Error(
                f"screen column {column!r} has no row in Supplementary Table S2"
            )
        columns.append(
            (str(column), queries[label].model_copy(update={"header": label}))
        )
    return columns


def _released_identifier(
    systematic: str, name: str, mutant_type: str, label: str
) -> ReleasedIdentifierPerturbation:
    """A mutant whose released identifier is not ORF-shaped (the snoRNA queries)."""
    if mutant_type != TYPE_DELETION:
        raise UnknownMutantTypeError(
            f"{label!r}: type {mutant_type!r} on the non-ORF identifier {systematic!r}"
        )
    return ReleasedIdentifierPerturbation(
        systematic_gene_name=systematic,
        perturbed_gene_name=name,
        gene_namespace=SGD_S288C_NAMESPACE,
        identifier_kind="feature name as released (not an ORF systematic name)",
        strain_label=label,
        released_kind=ReleasedKind.deletion,
    )


def query_perturbation(query: QueryScreen) -> GenePerturbationType:
    """The query mutant of a screen, named by S2's ``Screen ORF`` and ``Screen gene``."""
    if not _SYSTEMATIC_RE.match(query.orf):
        return _released_identifier(
            query.orf, query.gene, query.mutant_type, query.header
        )
    if query.mutant_type == TYPE_DELETION:
        return NatMxDeletionPerturbation(
            systematic_gene_name=query.orf, perturbed_gene_name=query.gene
        )
    if query.mutant_type == TYPE_DAMP:
        return ConditionalAllelePerturbation(
            systematic_gene_name=query.orf,
            perturbed_gene_name=query.gene,
            allele_class=ConditionalAlleleClass.damp,
        )
    if query.mutant_type == TYPE_TETO2:
        return ConditionalAllelePerturbation(
            systematic_gene_name=query.orf,
            perturbed_gene_name=query.gene,
            allele_class=QUERY_TETO2.value,
            allele_name="tetO2",
        )
    raise UnknownMutantTypeError(
        f"screen {query.header!r} has type {query.mutant_type!r}"
    )


def target_perturbation(
    systematic: str, name: str, mutant_type: str
) -> GenePerturbationType:
    """The target mutant of a row, named by the row's own name, gene and type cells."""
    if not _SYSTEMATIC_RE.match(systematic):
        return _released_identifier(systematic, name, mutant_type, systematic)
    if mutant_type == TYPE_DELETION:
        return BarcodedKanMxDeletionPerturbation(
            systematic_gene_name=systematic,
            perturbed_gene_name=name,
            collection=TARGET_DELETION_COLLECTION.value,
        )
    if mutant_type == TYPE_DAMP:
        return ConditionalAllelePerturbation(
            systematic_gene_name=systematic,
            perturbed_gene_name=name,
            allele_class=ConditionalAlleleClass.damp,
            collection=TARGET_DAMP_COLLECTION.value,
        )
    raise UnknownMutantTypeError(f"target {systematic!r} has type {mutant_type!r}")


def cell_value(cell: Any, where: str) -> float | None:
    """A released value cell as a float; ``None`` for the release's ``NA`` marker."""
    if isinstance(cell, bool) or not isinstance(cell, (int, float, str)):
        raise UnreadableCellError(f"{where}: cell {cell!r} is not a number or 'NA'")
    if isinstance(cell, str):
        if cell == MISSING_MARKER:
            return None
        raise UnreadableCellError(f"{where}: cell {cell!r} is not a number or 'NA'")
    return float(cell)


class _Decourty2021Dataset(ExperimentDataset):
    """Shared build of one released (target x screen) log2(Q/R) matrix."""

    organism = Organism.scerevisiae

    #: The matrix this store reads: zip member and worksheet.
    MEMBER: ClassVar[str]
    SHEET: ClassVar[str]

    def __init__(
        self,
        root: str,
        io_workers: int = 0,
        transform: Callable[..., Any] | None = None,
        pre_transform: Callable[..., Any] | None = None,
        **kwargs: Any,
    ) -> None:
        """Initialize the dataset (no genome: every mutant is stored as released)."""
        super().__init__(root, io_workers, transform, pre_transform, **kwargs)

    @property
    def experiment_class(self) -> type[Experiment]:
        """Experiment schema class produced by this dataset."""
        return GeneInteractionExperiment

    @property
    def reference_class(self) -> type[ExperimentReference]:
        """Experiment-reference schema class produced by this dataset."""
        return GeneInteractionExperimentReference

    @property
    def raw_file_names(self) -> list[str]:
        """The mirrored supplementary zip (S2, S3 and S5 are members)."""
        return [ZIP_FILENAME]

    def download(self) -> None:
        """Link the mirror zip into ``raw/`` after verifying it against ``ZIP_SHA256``.

        The mirror plus the ``ZIP_SHA256`` pin is canonical; the PMC open-data URL is
        retrieval metadata in the mirror's manifest, never a live build dependency. The
        manifest must carry the pin, else ``ManifestPinMismatchError`` names both.
        """
        data_root = _data_root()
        manifest = load_manifest(data_root)
        check_manifest_pin(ZIP_REL, manifest_sha256(manifest, ZIP_REL), ZIP_SHA256)
        src = raw_mirror_dir(data_root) / ZIP_REL
        if not src.exists():
            raise RuntimeError(f"required raw artifact missing from mirror: {src}")
        os.makedirs(self.raw_dir, exist_ok=True)
        link_verified(src, osp.join(self.raw_dir, ZIP_FILENAME), ZIP_SHA256)
        log.info("Decourty 2021 zip linked into %s (sha256 verified)", self.raw_dir)

    def _reference(
        self, environment: Environment
    ) -> GeneInteractionExperimentReference:
        """The reference population in the same culture: log2(Q/R) of zero."""
        return GeneInteractionExperimentReference(
            dataset_name=self.name,
            genome_reference=ReferenceGenome(
                species="Saccharomyces cerevisiae",
                strain="S288C",
                assembly_set=SGD_S288C_R64,
                assembly_accession=SGD_S288C_R64_GENBANK_ACCESSION,
            ),
            environment_reference=environment.model_copy(),
            phenotype_reference=GeneInteractionPhenotype(
                gene_interaction=NO_INTERACTION_VALUE.value, graph_level="edge"
            ),
        )

    @post_process
    def process(self) -> None:
        """Write one record per numeric (target, screen) cell of the matrix."""
        verify_raw_files(self.raw_dir, {ZIP_FILENAME: ZIP_SHA256})
        zip_path = osp.join(self.raw_dir, ZIP_FILENAME)
        queries = s2_queries(read_sheet(zip_path, S2_MEMBER, S2_SHEET))
        table = read_sheet(zip_path, self.MEMBER, self.SHEET)
        columns = screen_columns(table, queries)
        name_col, gene_col, type_col = list(table.columns)[:3]
        publication = Publication(
            pubmed_id=PMID,
            pubmed_url=f"https://pubmed.ncbi.nlm.nih.gov/{PMID}/",
            doi=DOI,
            doi_url=f"https://doi.org/{DOI}",
        )
        environments = {
            mutant_type: selection_environment(mutant_type)
            for mutant_type in sorted({query.mutant_type for _, query in columns})
        }
        references = {
            mutant_type: self._reference(environment)
            for mutant_type, environment in environments.items()
        }
        query_perturbations = [query_perturbation(query) for _, query in columns]
        values = [table[column].tolist() for column, _ in columns]

        os.makedirs(self.preprocess_dir, exist_ok=True)
        os.makedirs(self.processed_dir, exist_ok=True)
        env, interned_env = self._open_write_lmdb(osp.join(self.processed_dir, "lmdb"))
        idx = 0
        n_missing = 0
        with env.begin(write=True) as txn, interned_env.begin(write=True) as itxn:
            for row, (systematic, gene, mutant_type) in enumerate(
                tqdm(
                    zip(table[name_col], table[gene_col], table[type_col], strict=True),
                    total=len(table),
                    desc=type(self).__name__,
                )
            ):
                target = target_perturbation(
                    str(systematic).strip(), str(gene).strip(), str(mutant_type)
                )
                for col, (column, query) in enumerate(columns):
                    value = cell_value(values[col][row], f"{systematic} x {column}")
                    if value is None:
                        n_missing += 1
                        continue
                    experiment = GeneInteractionExperiment(
                        dataset_name=self.name,
                        genotype=Genotype(
                            perturbations=[query_perturbations[col], target]
                        ),
                        environment=environments[query.mutant_type],
                        phenotype=GeneInteractionPhenotype(
                            gene_interaction=value,
                            graph_level="edge",
                            screen_id=query.header,
                            n_samples=N_SCREENS.value,
                            sample_unit=SampleUnit.screen,
                            provenance_gaps=PHENOTYPE_GAPS,
                        ),
                    )
                    txn.put(
                        f"{idx}".encode(),
                        self._intern_record(
                            experiment, references[query.mutant_type], publication, itxn
                        ),
                    )
                    idx += 1
        env.close()
        interned_env.close()

        cells = len(table) * len(columns)
        accounting = ReleaseAccounting(
            dataset=self.name,
            member=self.MEMBER,
            sheet=self.SHEET,
            target_rows=len(table),
            screen_columns=len(columns),
            cells=cells,
            numeric_cells=cells - n_missing,
            missing_marker_cells=n_missing,
            stored_records=idx,
        )
        with open(
            osp.join(self.preprocess_dir, "release_accounting.json"), "w"
        ) as handle:
            handle.write(accounting.model_dump_json(indent=2))
        log.info(
            "%s: wrote %d records from %d targets x %d screens (%d 'NA' cells)",
            type(self).__name__,
            idx,
            len(table),
            len(columns),
            n_missing,
        )

    def preprocess_raw(self, df: Any, preprocess: dict[str, Any] | None = None) -> Any:
        """Preprocessing is handled inside process() for this dataset."""
        return df

    def create_experiment(self) -> None:
        """Experiment construction is handled inline in process() for this dataset."""
        raise NotImplementedError


@register_dataset
class DmiDecourty2021Dataset(_Decourty2021Dataset):
    """Supplementary Table S3: the average log2(Q/R) of each (target, screen)."""

    organism = Organism.scerevisiae
    MEMBER = S3_MEMBER
    SHEET = S3_SHEET

    def __init__(
        self,
        root: str = "data/torchcell/dmi_decourty2021",
        io_workers: int = 0,
        transform: Callable[..., Any] | None = None,
        pre_transform: Callable[..., Any] | None = None,
        **kwargs: Any,
    ) -> None:
        """Initialize the S3 store."""
        super().__init__(root, io_workers, transform, pre_transform, **kwargs)


@register_dataset
class DmiPleiotropyCorrectedDecourty2021Dataset(_Decourty2021Dataset):
    """Supplementary Table S5: the pleiotropy-adjusted log2(Q/R) of each cell."""

    organism = Organism.scerevisiae
    MEMBER = S5_MEMBER
    SHEET = S5_SHEET

    def __init__(
        self,
        root: str = "data/torchcell/dmi_pleiotropy_corrected_decourty2021",
        io_workers: int = 0,
        transform: Callable[..., Any] | None = None,
        pre_transform: Callable[..., Any] | None = None,
        **kwargs: Any,
    ) -> None:
        """Initialize the S5 store."""
        super().__init__(root, io_workers, transform, pre_transform, **kwargs)


def main() -> None:
    """Build/load both stores for interactive debugging."""
    from dotenv import load_dotenv

    load_dotenv()
    data_root = os.environ["DATA_ROOT"]
    for cls, folder in (
        (DmiDecourty2021Dataset, "dmi_decourty2021"),
        (
            DmiPleiotropyCorrectedDecourty2021Dataset,
            "dmi_pleiotropy_corrected_decourty2021",
        ),
    ):
        dataset = cls(root=osp.join(data_root, "data/torchcell", folder))
        print(f"{cls.__name__}: len = {len(dataset)}")
        print(dataset[0])


if __name__ == "__main__":
    main()
