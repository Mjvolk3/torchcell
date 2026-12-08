# torchcell/datasets/scerevisiae/deutschbauer2005
# [[torchcell.datasets.scerevisiae.deutschbauer2005]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/datasets/scerevisiae/deutschbauer2005
# Test file: tests/torchcell/datasets/scerevisiae/test_deutschbauer2005.py
"""Deutschbauer 2005 haploinsufficiency profile: deletion strain x medium -> fitness.

Deutschbauer et al. 2005 (Genetics 169:1915; doi:10.1534/genetics.104.036871; citation
key ``deutschbauerMechanismsHaploinsufficiencyRevealed2005``) grew the pooled
heterozygous and homozygous diploid yeast deletion collections for 20 generations in
YPD and in minimal medium and read the molecular bar codes on the Affymetrix TAG3
array. The web supplement the paper names (chemogenomics.stanford.edu/supplements/01yfh,
mirrored from the Internet Archive) releases two tables, and each is one dataset:

- ``OrfGeneData.txt`` -> ``FitnessDeutschbauer2005Dataset``: 5,922 ORF rows with eight
  fitness columns (heterozygous pools A and B in YPD and their average ``HET_AV``,
  homozygous pools C and D in YPD and their average ``HOM_AV``, heterozygous pool B and
  homozygous pool D in minimal medium). One record per (ORF, column) cell that holds a
  number: 41,665 records.
- ``TagData.txt`` -> ``TagFitnessDeutschbauer2005Dataset``: 23,578 tag rows (the array
  features of each strain's uptag and downtag, sense and antisense) with six fitness
  columns and the F-statistic probability of each. One record per (tag, column) cell
  that holds a number: 105,832 records.

Both tables are stored because both are released: the strain values are the authors'
averages of the tag values, and only the tag table carries the per-tag test.

WHAT IS NOT A RECORD. A cell that reads ``ND`` ("All values marked "ND" stand for Not
Determined", both ReadMe files) is no measurement and makes no record; :func:`cell_accounting`
counts those cells per column. The annotation columns of ``OrfGeneData.txt`` (the three
GO columns and ``essential``) are annotations, not measurements, and are not stored.

PHENOTYPE. ``EnvironmentResponsePhenotype`` with
``assay_type=pooled_competitive_growth_barcode`` (the family the other TAG-array pooled
screens are in, Hillenmeyer 2008 and Hoepfner 2014) and
``measurement_type=relative_growth_rate``: the released number is one plus the
regression slope of a tag's normalized hybridization intensity on generations, and
each array is normalized to the mean intensity of its pool, so 1.0 is the pool mean and
a value below 1 is a growth defect. The reference states 1.0. The tag probability is
``environment_response_p_value``; a released ``0`` is stored as 0. ``screen_id`` is the
released column the value came from, and on a tag record ``replicate_id`` is the
released tag identity ``<TAG_coordinate>:<up_down>:<sense_anti>``.

The authors' slow-growth calls (``slow_ypd_het``, ``slow_ypd_hom``, ``slow_mm_het``,
``slow_mm_hom``) ride on the strain record they call: the two YPD calls on the
``HET_AV`` and ``HOM_AV`` records, the two minimal-medium calls on the ``het_mm_B`` and
``hom_mm_D`` records. ``category_label`` is the released token verbatim (``yes``,
``no``, ``YES``, ``NO``) and ``category`` its typed call. A call on a row whose value is
``ND`` (including every ``Essential`` token of the homozygous columns) has no
measurement to ride on and is counted, not stored.

GENOTYPE. The released ORF is stored verbatim. An ORF in the SGD systematic form is a
``HeterozygousDeletionPerturbation`` (heterozygous columns) or a
``BarcodedKanMxDeletionPerturbation`` (homozygous columns). Five released ORF names are
not in that form (``YAL034W-a``, ``YML009c``, ``YMR169c``, ``YMR174c``, ``YMR175w``)
and are stored as released on a ``ReleasedIdentifierPerturbation`` whose
``released_kind`` states the same edit. No annotation is consulted. The released gene
column is stored as released, including the spreadsheet-mangled ``37165`` of YKL134C.

BACKGROUND. The paper names the background only as "the S288C background (Brachmann et
al. 1998)" and both collections as diploid; the strain name BY4743, its alleles, its
mating type and its parents are in Brachmann 1998, which is not mirrored, so the name
is the designation of that paper and every allele is a ``deferred_pending_source_review``
gap naming it.
"""

from __future__ import annotations

import csv
import json
import logging
import math
import os
import os.path as osp
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any, Literal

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
from torchcell.datamodels.media import SD, YPD_LIQUID, restated
from torchcell.datamodels.schema import (
    SGD_S288C_NAMESPACE,
    AssayType,
    BarcodedKanMxDeletionPerturbation,
    CultureEnvironment,
    CultureFormat,
    EnvironmentResponsePhenotype,
    EukaryoticStrainBackground,
    Experiment,
    ExperimentReference,
    Genotype,
    HeterozygousDeletionPerturbation,
    MeasurementType,
    Media,
    MediaComponent,
    MediaComponentRole,
    PreCulture,
    PreCultureSource,
    Publication,
    ReleasedIdentifierPerturbation,
    ReleasedKind,
    ResponseCategory,
    SampleUnit,
    StrainEnvironmentResponseExperiment,
    StrainEnvironmentResponseExperimentReference,
    StrainReferenceGenome,
    _namespace_of_identifier,
)
from torchcell.datamodels.strain_background import (
    BRACHMANN_1998,
    GIAEVER_2002,
    KANMX4_CASSETTE,
    pending_source_review,
    standard_background,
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

# --------------------------------------------------------------------------- #
# Provenance anchors
# --------------------------------------------------------------------------- #
CITATION_KEY = "deutschbauerMechanismsHaploinsufficiencyRevealed2005"
DOI = "10.1534/genetics.104.036871"
RAW_DIR_REL = f"torchcell-raw/{CITATION_KEY}"
#: The web supplement the paper names. The host no longer resolves; the raw-mirror
#: manifest records the Internet Archive retrieval of each file.
SUPPLEMENT_URL = "http://chemogenomics.stanford.edu/supplements/01yfh/"

#: MinerU OCR of the article in the literature mirror; every paper quote below is a
#: literal substring of it.
PAPER_MD = "paper.md"
PAPER_MD_SHA256 = "32d927d8276cceeb32b5ba006a7ef89c7740ff2f3d7faf2401f3428ae8353645"

ORF_FILENAME = "OrfGeneData.txt"
ORF_REL = f"data/{ORF_FILENAME}"
ORF_SHA256 = "e6674be3ff7899f1ee042d882203b4d16af08f84c0cd46f3d5c847aab022d79e"
TAG_FILENAME = "TagData.txt"
TAG_REL = f"data/{TAG_FILENAME}"
TAG_SHA256 = "2d24b494d88a84ec2ab7437cfd7c720a648af06e543511ff99b2f3a8a011a91f"
#: The two column descriptions of the release: quoted, not parsed.
ORF_README_REL = "data/OrfGeneData_ReadMe.txt"
ORF_README_SHA256 = "0aa5cd13d2121e8dece7f057b2a86a5d7bd691e29c9b5507479634ede9dbb363"
TAG_README_REL = "data/TagData_ReadMe.txt"
TAG_README_SHA256 = "4e77323821315feb4c94efd03cc7911132b3a26d202967d55573fe18ca995b47"

#: The released token of a cell with no measurement.
NOT_DETERMINED = "ND"

ORF_HEADER: tuple[str, ...] = (
    "orf",
    "gene",
    "go_process",
    "go_function",
    "go_component",
    "essential",
    "het_ypd_A",
    "het_ypd_B",
    "HET_AV",
    "slow_ypd_het",
    "hom_ypd_C",
    "hom_ypd_D",
    "HOM_AV",
    "slow_ypd_hom",
    "het_mm_B",
    "slow_mm_het",
    "hom_mm_D",
    "slow_mm_hom",
)
TAG_HEADER: tuple[str, ...] = (
    "TAG_coordinate",
    "orf",
    "gene",
    "up_down",
    "sense_anti",
    "essential",
    "ypd_HET_poolA_fit",
    "ypd_HET_poolA_prob",
    "ypd_HET_poolB_fit",
    "ypd_HET_poolB_prob",
    "ypd_HOM_poolC_fit",
    "ypd_HOM_poolC_prob",
    "ypd_HOM_poolD_fit",
    "ypd_HOM_poolD_prob",
    "mm_HET_poolB_fit",
    "mm_HET_poolB_prob",
    "mm_HOM_poolD_fit",
    "mm_HOM_poolD_prob",
)

_PAPER_PROVENANCE = Provenance(
    source_uri=PAPER_MD,
    citation_key=CITATION_KEY,
    sha256=PAPER_MD_SHA256,
    method="MinerU OCR of the publisher PDF (torchcell-library mirror)",
)


def _paper(value: Any, quote: str, note: str | None = None) -> SourcedValue:
    """A value sourced to the pinned article OCR (``paper.md``)."""
    return SourcedValue(
        value=value, provenance=_PAPER_PROVENANCE, quote=quote, note=note
    )


def _readme(
    value: Any, rel: str, sha256: str, quote: str, note: str | None = None
) -> SourcedValue:
    """A value sourced to a ReadMe of the release (``data/<name>`` of the raw key)."""
    return SourcedValue(
        value=value,
        provenance=Provenance(
            source_uri=rel,
            citation_key=CITATION_KEY,
            sha256=sha256,
            method=f"raw mirror $DATA_ROOT/{RAW_DIR_REL}/{rel}",
        ),
        quote=quote,
        note=note,
    )


# Verbatim sentences: literal substrings of the pinned paper.md or of a ReadMe.
QUOTE_BACKGROUND = (
    "Yeast deletion strains were constructed by an international consortium in the "
    "S288C background (Brachmann et al. 1998)."
)
QUOTE_DIPLOID = (
    "two independent pools (C and D) of the homozygous diploid deletion collection"
)
QUOTE_MEDIA = (
    "Yeast extract/peptone/dextrose (YPD) and minimal media were prepared as "
    "described (Guthrie and Fink 1991)."
)
QUOTE_POOL_DEFERRAL = (
    "Deletion pool construction and pool growth were as described (Giaever et al. "
    "2002) with the following modifications of growth conditions."
)
QUOTE_INOCULUM = (
    "Frozen aliquots of the two independently constructed heterozygous and "
    "homozygous pools were diluted in YPD or minimal media to an "
    "$\\mathrm{OD}_{600}$ of 0.0625, and 0.7 ml was pipetted into a well of a "
    "48-well microplate."
)
QUOTE_GENERATIONS = (
    "Over the course of 20 generations of growth, cells were saved every 5 generations"
)
QUOTE_ARRAY = "chip hybridization to the Affymetrix (Santa Clara, CA) TAG3 array"
QUOTE_NORMALIZATION = (
    "each array was normalized to have a standard mean intensity across all tags in "
    "the corresponding pool"
)
QUOTE_TAG_FITNESS = (
    "We added 1 to the tag regression slope to obtain a relative tag fitness"
)
QUOTE_F_STATISTIC = (
    "We interpret the results of the ANCOVA as a linear regression where the "
    "F-statistic provides P-values."
)
QUOTE_STRAIN_FITNESS = "We averaged individual tag fitness values for each deletion strain in a given pool."
QUOTE_AVERAGE = (
    "To calculate the HET\\_AV fitness measure for each gene, we averaged the fitness "
    "values from all present molecular tags across both the A and B heterozygous pools."
)
QUOTE_YPD_REPLICATES = (
    "each experiment was replicated 6 times per pool across 5 time points"
)
QUOTE_MM_REPLICATES = (
    "We calculated het\\_mm\\_B and hom\\_mm\\_D values for each strain on the basis of "
    "two replicate experiments in minimal media supplemented with histidine, leucine, "
    "and uracil."
)
QUOTE_YPD_SLOW = (
    "at least one tag for that gene had to be statistically significant "
    "$(P < 0.05)$ in both pools as determined by the ANCOVA"
)
QUOTE_MM_SLOW = (
    "We identified heterozygous and homozygous slow-growth strains as those with "
    "het\\_mm\\_B or hom\\_mm\\_D, respectively"
)
QUOTE_ND = 'All values marked "ND" \nstand for Not Determined.'
QUOTE_ORF_COLUMN = "Orf - the systematic S. cerevisiae open reading frame designation"
QUOTE_SLOW_CALL = (
    '*Our "slow growth" criteria as described in the manuscript are not based \n'
    "solely on the calculated fitness values."
)
QUOTE_TAG_ROWS = (
    "Each deletion strain is typically represented by four tags (both uptag and \n"
    "downtag, each with a sense and antisense strand the complements of which are \n"
    "contained on the array)."
)
QUOTE_TAG_COORDINATE = (
    "Tag_coordinate - position of the tag on the Affymetrix TAG3 array"
)
QUOTE_TAG_PROB = (
    "Ypd_HET/HOM_pool$_prob - probability of fitness significant from the pool mean \n"
    "                         as determined by an F-statistic"
)

#: Every value this loader hardcodes from the article or the release's ReadMe files.
SOURCED_VALUES: dict[str, SourcedValue] = {
    "background": _paper(
        "S288C",
        QUOTE_BACKGROUND,
        note="the paper names the background only by its S288C lineage and the "
        "Brachmann 1998 citation; the diploid of that paper is BY4743, a name this "
        "paper does not print",
    ),
    "diploid": _paper("diploid", QUOTE_DIPLOID),
    "media": _paper(
        "YPD; minimal media",
        QUOTE_MEDIA,
        note="no recipe is printed; Guthrie and Fink 1991 is not mirrored, so the "
        "library YPD and SD compositions are carried",
    ),
    "pool_deferral": _paper("Giaever 2002", QUOTE_POOL_DEFERRAL),
    "inoculum": _paper(
        {"vessel": "48-well microplate", "volume_ml": 0.7, "od600": 0.0625},
        QUOTE_INOCULUM,
    ),
    "generations": _paper(20.0, QUOTE_GENERATIONS),
    "array": _paper("Affymetrix TAG3 array", QUOTE_ARRAY),
    "normalization": _paper(
        1.0,
        QUOTE_NORMALIZATION,
        note="with every array at one mean intensity over the pool's tags, the pool "
        "mean has regression slope 0, so its relative fitness is 1 by construction",
    ),
    "tag_fitness": _paper(
        "1 + regression slope",
        QUOTE_TAG_FITNESS,
        note="the sentence goes on to say that values below 1 indicate a fitness "
        "defect; the OCR text holds a control character where the PDF prints '<', so "
        "the quote stops before it",
    ),
    "f_statistic": _paper("ANCOVA F-statistic P-value", QUOTE_F_STATISTIC),
    "strain_fitness": _paper(
        "mean of the pool's tag fitness values", QUOTE_STRAIN_FITNESS
    ),
    "average": _paper("mean of the tag fitness values of both pools", QUOTE_AVERAGE),
    "ypd_replicates": _paper(6, QUOTE_YPD_REPLICATES),
    "mm_replicates": _paper(2, QUOTE_MM_REPLICATES),
    "supplements": _paper(
        ["histidine", "leucine", "uracil"],
        QUOTE_MM_REPLICATES,
        note="no concentration is stated",
    ),
    "ypd_slow_rule": _paper(
        "both pools below a fitness threshold and a significant tag in both",
        QUOTE_YPD_SLOW,
        note="the rule behind slow_ypd_het and slow_ypd_hom; the calls are stored as "
        "released and the rule is never re-applied",
    ),
    "mm_slow_rule": _paper(
        "a fitness threshold and at least one significant tag",
        QUOTE_MM_SLOW,
        note="the rule behind slow_mm_het and slow_mm_hom; the calls are stored as "
        "released and the rule is never re-applied",
    ),
    "not_determined": _readme(
        NOT_DETERMINED, ORF_README_REL, ORF_README_SHA256, QUOTE_ND
    ),
    "orf_column": _readme(
        "systematic S. cerevisiae open reading frame designation",
        ORF_README_REL,
        ORF_README_SHA256,
        QUOTE_ORF_COLUMN,
    ),
    "slow_call": _readme(
        "curated call", ORF_README_REL, ORF_README_SHA256, QUOTE_SLOW_CALL
    ),
    "tag_rows": _readme(4, TAG_README_REL, TAG_README_SHA256, QUOTE_TAG_ROWS),
    "tag_coordinate": _readme(
        "TAG3 array position", TAG_README_REL, TAG_README_SHA256, QUOTE_TAG_COORDINATE
    ),
    "tag_prob": _readme(
        "F-statistic probability against the pool mean",
        TAG_README_REL,
        TAG_README_SHA256,
        QUOTE_TAG_PROB,
    ),
}

BACKGROUND_STRAIN = "BY4743"
YPD_REPLICATES: int = SOURCED_VALUES["ypd_replicates"].value
MM_REPLICATES: int = SOURCED_VALUES["mm_replicates"].value
DURATION_GENERATIONS: float = SOURCED_VALUES["generations"].value
#: What an unaffected strain scores: the pool mean of a mean-normalized array.
REFERENCE_FITNESS: float = SOURCED_VALUES["normalization"].value

HET_COLLECTION = "heterozygous deletion collection"
HOM_COLLECTION = "homozygous deletion collection"
IDENTIFIER_KIND: str = SOURCED_VALUES["orf_column"].value

UNITS = (
    "relative fitness, dimensionless: 1 + the ANCOVA regression slope of a tag's "
    "normalized TAG3 hybridization intensity on generations (0, 5, 10, 15, 20), each "
    "array normalized to the mean intensity of its pool's tags; 1 = the pool mean, "
    "below 1 = a growth defect"
)
STRAIN_UNITS = (
    UNITS + "; this value is the authors' mean over the strain's present tags"
)
TAG_UNITS = (
    UNITS + "; this value is one tag's; environment_response_p_value is the release's "
    "'probability of fitness significant from the pool mean as determined by an "
    "F-statistic'"
)

Arm = Literal["het", "hom"]
Medium = Literal["ypd", "mm"]


class ScreenSpec(BaseModel):
    """One released fitness column: its arm, medium, pools and replicate count.

    ``n_samples`` is the number of replicate time series behind the column: 6 per pool
    in YPD, 2 in minimal medium, and 12 for a ``*_AV`` column (two pools of 6).
    ``prob_column`` is the tag table's probability column and ``call_column`` the ORF
    table's slow-growth call that the column's records carry; ``None`` when none does.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    column: str
    arm: Arm
    medium: Medium
    pools: tuple[str, ...]
    n_samples: int
    prob_column: str | None = None
    call_column: str | None = None


def _screen(
    column: str,
    arm: Arm,
    medium: Medium,
    pools: str,
    prob_column: str | None = None,
    call_column: str | None = None,
) -> ScreenSpec:
    per_pool = YPD_REPLICATES if medium == "ypd" else MM_REPLICATES
    return ScreenSpec(
        column=column,
        arm=arm,
        medium=medium,
        pools=tuple(pools),
        n_samples=per_pool * len(pools),
        prob_column=prob_column,
        call_column=call_column,
    )


#: The eight fitness columns of ``OrfGeneData.txt``, in file order.
STRAIN_SCREENS: tuple[ScreenSpec, ...] = (
    _screen("het_ypd_A", "het", "ypd", "A"),
    _screen("het_ypd_B", "het", "ypd", "B"),
    _screen("HET_AV", "het", "ypd", "AB", call_column="slow_ypd_het"),
    _screen("hom_ypd_C", "hom", "ypd", "C"),
    _screen("hom_ypd_D", "hom", "ypd", "D"),
    _screen("HOM_AV", "hom", "ypd", "CD", call_column="slow_ypd_hom"),
    _screen("het_mm_B", "het", "mm", "B", call_column="slow_mm_het"),
    _screen("hom_mm_D", "hom", "mm", "D", call_column="slow_mm_hom"),
)
#: The six fitness columns of ``TagData.txt``, in file order, each with its probability.
_TAG_COLUMNS: tuple[tuple[str, Arm, Medium, str], ...] = (
    ("ypd_HET_poolA", "het", "ypd", "A"),
    ("ypd_HET_poolB", "het", "ypd", "B"),
    ("ypd_HOM_poolC", "hom", "ypd", "C"),
    ("ypd_HOM_poolD", "hom", "ypd", "D"),
    ("mm_HET_poolB", "het", "mm", "B"),
    ("mm_HOM_poolD", "hom", "mm", "D"),
)
TAG_SCREENS: tuple[ScreenSpec, ...] = tuple(
    _screen(f"{stem}_fit", arm, medium, pool, prob_column=f"{stem}_prob")
    for stem, arm, medium, pool in _TAG_COLUMNS
)

#: The released slow-growth tokens that are a call, and the typed call of each. A
#: binary call scores no severity, so "slow" is the ungraded hit member.
SLOW_CALLS: dict[str, ResponseCategory] = {
    "yes": ResponseCategory.sensitive,
    "YES": ResponseCategory.sensitive,
    "no": ResponseCategory.no_change,
    "NO": ResponseCategory.no_change,
}
#: The homozygous call columns' token for an essential gene, which has no homozygous
#: strain: never beside a value.
ESSENTIAL_TOKEN = "Essential"


# --------------------------------------------------------------------------- #
# Raw mirror
# --------------------------------------------------------------------------- #
def _data_root() -> str:
    """``DATA_ROOT`` from the repo-root ``.env``."""
    from dotenv import load_dotenv

    load_dotenv()
    return os.environ["DATA_ROOT"]


def raw_mirror_dir(data_root: str | None = None) -> Path:
    """``$DATA_ROOT/torchcell-raw/<citation key>``."""
    return Path(data_root or _data_root()) / RAW_DIR_REL


def load_manifest(data_root: str | None = None) -> Manifest:
    """Read the raw mirror's ``manifest.json``."""
    return Manifest.model_validate_json(
        (raw_mirror_dir(data_root) / "manifest.json").read_text()
    )


def manifest_sha256(manifest: Manifest, relpath: str) -> str:
    """The recorded sha256 of one mirror file."""
    for record in manifest.files:
        if record.path == relpath:
            return record.sha256
    raise KeyError(f"{relpath} is not in the Deutschbauer 2005 raw-mirror manifest")


# --------------------------------------------------------------------------- #
# Reading the release
# --------------------------------------------------------------------------- #
def read_table(path: str | Path, header: tuple[str, ...]) -> list[dict[str, str]]:
    """Every row of a released table as ``{column: cell}``, cells stripped of padding.

    The header must be exactly ``header`` and every row must have its width: a shifted
    or short row raises instead of being read into the wrong column.
    """
    with open(path, encoding="ascii", newline="") as handle:
        reader = csv.reader(handle, delimiter="\t", quoting=csv.QUOTE_NONE)
        found = tuple(next(reader))
        if found != header:
            raise ValueError(f"{path}: header {found!r} is not the released {header!r}")
        rows: list[dict[str, str]] = []
        for line_number, cells in enumerate(reader, start=2):
            if len(cells) != len(header):
                raise ValueError(
                    f"{path} line {line_number}: {len(cells)} cells, expected "
                    f"{len(header)}"
                )
            rows.append(
                {name: cell.strip() for name, cell in zip(header, cells, strict=True)}
            )
    return rows


def released_number(cell: str, column: str) -> float | None:
    """A released cell as a number; ``None`` for ``ND``. Anything else raises."""
    if cell == NOT_DETERMINED:
        return None
    value = float(cell)
    if not math.isfinite(value):
        raise ValueError(f"non-finite released value {cell!r} in column {column!r}")
    return value


class ColumnCells(BaseModel):
    """The cells of one released fitness column, by what each holds."""

    model_config = ConfigDict(extra="forbid")

    column: str
    n_values: int
    n_not_determined: int
    calls_with_value: dict[str, int]
    calls_without_value: dict[str, int]


def cell_accounting(
    rows: list[dict[str, str]], screens: tuple[ScreenSpec, ...]
) -> list[ColumnCells]:
    """Per fitness column: cells with a number (one record each) and ``ND`` cells.

    The slow-growth call tokens of a column are split by whether the row's value is a
    number (the call is stored on that record) or ``ND`` (counted here, not stored).
    """
    ledger: list[ColumnCells] = []
    for spec in screens:
        with_value: dict[str, int] = {}
        without_value: dict[str, int] = {}
        n_values = 0
        for row in rows:
            has_value = released_number(row[spec.column], spec.column) is not None
            n_values += has_value
            if spec.call_column is not None:
                target = with_value if has_value else without_value
                token = row[spec.call_column]
                target[token] = target.get(token, 0) + 1
        ledger.append(
            ColumnCells(
                column=spec.column,
                n_values=n_values,
                n_not_determined=len(rows) - n_values,
                calls_with_value=dict(sorted(with_value.items())),
                calls_without_value=dict(sorted(without_value.items())),
            )
        )
    return ledger


# --------------------------------------------------------------------------- #
# Background, genotype
# --------------------------------------------------------------------------- #
def deutschbauer_background() -> EukaryoticStrainBackground:
    """The diploid deletion-collection background, every allele pending Brachmann 1998.

    The paper sources the S288C lineage, the Brachmann 1998 citation and the ploidy.
    The alleles, the mating type, the parents and the construction of the diploids are
    stated by no mirrored source and are typed gaps.
    """
    alleles = standard_background(
        BACKGROUND_STRAIN,
        resolve_with=BRACHMANN_1998,
        note="the paper cites Brachmann 1998 for the background and prints no "
        "genotype; BY4743 is that paper's diploid",
    ).alleles
    return EukaryoticStrainBackground(
        reference_strain="S288C",
        assembly_set=SGD_S288C_R64,
        name=BACKGROUND_STRAIN,
        parents=None,
        construction=None,
        mating_type=None,
        ploidy="diploid",
        alleles=alleles,
        provenance=[
            SOURCED_VALUES["background"],
            SOURCED_VALUES["diploid"],
            SOURCED_VALUES["pool_deferral"],
        ],
        provenance_gaps=[
            pending_source_review(
                "mating_type",
                BRACHMANN_1998,
                "BY4743 is MATa/MATalpha in the literature-standard genotype; the "
                "paper does not state it",
            ),
            pending_source_review(
                "parents", BRACHMANN_1998, "BY4741 x BY4742, not in a mirrored source"
            ),
            pending_source_review(
                "construction",
                GIAEVER_2002,
                "how the heterozygous and homozygous diploids were made is deferred to "
                "Giaever 2002, not mirrored",
            ),
        ],
    )


def marker_loci(background: EukaryoticStrainBackground) -> frozenset[str]:
    """Loci where the background carries a non-R64 allele (the BY marker loci)."""
    return frozenset(allele.systematic_gene_name for allele in background.alleles)


def _barcode_gaps() -> list[ProvenanceGap]:
    """Typed absences of the UPTAG / DNTAG sequences (not in the release)."""
    note = (
        "the release identifies a tag by its TAG3 array coordinate, not its sequence; "
        "the tag sequences are in the deletion-collection strain tables (Giaever "
        "2002), not mirrored"
    )
    return [
        pending_source_review("barcode", GIAEVER_2002, note),
        pending_source_review("downtag_barcode", GIAEVER_2002, note),
    ]


StrainPerturbation = (
    HeterozygousDeletionPerturbation
    | BarcodedKanMxDeletionPerturbation
    | ReleasedIdentifierPerturbation
)


def strain_perturbation(
    arm: Arm, orf: str, gene: str, markers: frozenset[str]
) -> StrainPerturbation:
    """The deletion one released ORF row names, in the heterozygous or homozygous arm.

    ``orf`` and ``gene`` are the released cells. An ORF in the SGD systematic form goes
    on the placed leaf of its arm (at a BY marker locus, which allele the cassette
    replaced, or what the homozygote physically lacks, is a typed gap). Any other
    spelling is stored as released on ``ReleasedIdentifierPerturbation`` with the arm's
    kind; the form of the name is the only thing read, never an annotation.
    """
    collection = HET_COLLECTION if arm == "het" else HOM_COLLECTION
    if _namespace_of_identifier(orf) != SGD_S288C_NAMESPACE:
        return ReleasedIdentifierPerturbation(
            systematic_gene_name=orf,
            perturbed_gene_name=gene,
            gene_namespace=SGD_S288C_NAMESPACE,
            identifier_kind=IDENTIFIER_KIND,
            released_kind=(
                ReleasedKind.heterozygous_deletion
                if arm == "het"
                else ReleasedKind.deletion
            ),
            collection=collection,
        )
    gaps = _barcode_gaps()
    marker = orf in markers
    if arm == "het":
        if marker:
            gaps.append(
                pending_source_review(
                    "replaced_allele",
                    GIAEVER_2002,
                    f"{orf} is a BY4743 marker locus; which background allele the "
                    "cassette replaced is not stated in a mirrored source",
                )
            )
        return HeterozygousDeletionPerturbation(
            systematic_gene_name=orf,
            perturbed_gene_name=gene,
            cassette=KANMX4_CASSETTE.value,
            collection=collection,
            construction=None,
            constructed_orf=None,
            replaced_allele=None,
            barcode=None,
            downtag_barcode=None,
            provenance_gaps=gaps,
        )
    if marker:
        gaps.append(
            pending_source_review(
                "constructed_orf",
                GIAEVER_2002,
                f"{orf} is a BY4743 marker locus already edited in a parent haploid; "
                "what the homozygous strain physically lacks there is not stated in a "
                "mirrored source",
            )
        )
    return BarcodedKanMxDeletionPerturbation(
        systematic_gene_name=orf,
        perturbed_gene_name=gene,
        cassette=KANMX4_CASSETTE.value,
        collection=collection,
        construction=None,
        constructed_orf=None,
        barcode=None,
        downtag_barcode=None,
        provenance_gaps=gaps,
    )


# --------------------------------------------------------------------------- #
# Environment
# --------------------------------------------------------------------------- #
def _supplement(name: str, role: MediaComponentRole) -> MediaComponent:
    return MediaComponent(
        compound=resolved_compound(name),
        role=role,
        concentration=None,
        provenance=[SOURCED_VALUES["supplements"]],
        note="the paper names the supplement and states no concentration",
    )


def medium(name: Medium) -> Media:
    """The library YPD or SD object with the paper's own medium sentence appended."""
    return restated(YPD_LIQUID if name == "ypd" else SD, SOURCED_VALUES["media"])


def build_environment(name: Medium) -> CultureEnvironment:
    """The pooled culture of one medium: 20 generations from a frozen pool aliquot.

    Temperature and the oxygen regime are not stated by the paper, which defers pool
    growth to Giaever 2002 (not mirrored): typed gaps. The minimal medium carries the
    three supplements the paper names; YPD carries none.
    """
    return CultureEnvironment(
        media=medium(name),
        temperature=None,
        perturbations=[],
        aerobicity=None,
        duration_generations=DURATION_GENERATIONS,
        culture_format=CultureFormat(
            vessel="48-well microplate",
            working_volume_ul=700.0,
            inoculum_od600=0.0625,
            provenance=[SOURCED_VALUES["inoculum"], SOURCED_VALUES["generations"]],
        ),
        pre_culture=PreCulture(
            source=PreCultureSource.frozen_stock,
            source_label="Frozen aliquots",
            provenance=[SOURCED_VALUES["inoculum"]],
        ),
        auxotroph_supplements=(
            []
            if name == "ypd"
            else [
                _supplement("L-histidine", MediaComponentRole.amino_acid),
                _supplement("L-leucine", MediaComponentRole.amino_acid),
                _supplement("uracil", MediaComponentRole.nucleobase),
            ]
        ),
        provenance_gaps=[
            ProvenanceGap(
                field="temperature",
                reason=ProvenanceGapReason.deferred_pending_source_review,
                looked_in=_PAPER_PROVENANCE,
                resolve_with=GIAEVER_2002,
                note="the paper states no growth temperature and defers pool growth "
                "to Giaever 2002, which is not mirrored",
            ),
            ProvenanceGap(
                field="aerobicity",
                reason=ProvenanceGapReason.deferred_pending_source_review,
                looked_in=_PAPER_PROVENANCE,
                resolve_with=GIAEVER_2002,
                note="the paper states no oxygen regime or shaking for the microplate "
                "cultures and defers pool growth to Giaever 2002, which is not mirrored",
            ),
        ],
    )


# --------------------------------------------------------------------------- #
# Phenotype, reference
# --------------------------------------------------------------------------- #
def _no_dispersion_gaps() -> list[ProvenanceGap]:
    """The release carries no dispersion of a fitness value, strain or tag."""
    return [
        ProvenanceGap(
            field=field,
            reason=ProvenanceGapReason.not_reported_by_primary,
            note="the release carries one fitness value per cell and no standard "
            "deviation or standard error of it; the tag table's probability is a test "
            "of the value and is stored as environment_response_p_value",
        )
        for field in (
            "environment_response_uncertainty",
            "environment_response_uncertainty_type",
        )
    ]


def build_phenotype(
    spec: ScreenSpec,
    value: float,
    units: str,
    *,
    p_value: float | None = None,
    replicate_id: str | None = None,
    call: str | None = None,
) -> EnvironmentResponsePhenotype:
    """One released fitness cell, verbatim, with its probability and call when it has one.

    ``call`` is the released slow-growth token of the row; it must be one of
    :data:`SLOW_CALLS` (an ``Essential`` token beside a number would contradict the
    release and raises).
    """
    return EnvironmentResponsePhenotype(
        measurement_type=MeasurementType.relative_growth_rate,
        assay_type=AssayType.pooled_competitive_growth_barcode,
        environment_response=value,
        category=None if call is None else SLOW_CALLS[call],
        category_label=call,
        n_samples=spec.n_samples,
        sample_unit=SampleUnit.biological_replicate,
        environment_response_uncertainty=None,
        environment_response_uncertainty_type=None,
        environment_response_p_value=p_value,
        units=units,
        screen_id=spec.column,
        replicate_id=replicate_id,
        provenance_gaps=_no_dispersion_gaps(),
    )


def build_reference(
    dataset_name: str,
    spec: ScreenSpec,
    units: str,
    background: EukaryoticStrainBackground,
) -> StrainEnvironmentResponseExperimentReference:
    """The pool mean one column's values are relative to: fitness 1 by construction."""
    return StrainEnvironmentResponseExperimentReference(
        dataset_name=dataset_name,
        genome_reference=StrainReferenceGenome(
            species="Saccharomyces cerevisiae",
            strain=BACKGROUND_STRAIN,
            ploidy="diploid",
            background=background,
            assembly_set=SGD_S288C_R64,
            assembly_accession=SGD_S288C_R64_GENBANK_ACCESSION,
        ),
        environment_reference=build_environment(spec.medium),
        phenotype_reference=EnvironmentResponsePhenotype(
            measurement_type=MeasurementType.relative_growth_rate,
            assay_type=AssayType.pooled_competitive_growth_barcode,
            environment_response=REFERENCE_FITNESS,
            n_samples=spec.n_samples,
            sample_unit=SampleUnit.biological_replicate,
            screen_id=spec.column,
            units=(
                f"the mean of deletion pool(s) {', '.join(spec.pools)} in column "
                f"{spec.column!r}: every array is normalized to one mean intensity "
                "over the pool's tags, so the pool mean has regression slope 0 and "
                f"relative fitness 1 by construction, not by measurement. {units}"
            ),
        ),
    )


# --------------------------------------------------------------------------- #
# Records
# --------------------------------------------------------------------------- #
def tag_replicate_id(row: dict[str, str]) -> str:
    """The released identity of one tag row: ``<TAG_coordinate>:<up_down>:<sense_anti>``."""
    return f"{row['TAG_coordinate']}:{row['up_down']}:{row['sense_anti']}"


def iter_records(
    dataset_name: str,
    rows: list[dict[str, str]],
    screens: tuple[ScreenSpec, ...],
    units: str,
    background: EukaryoticStrainBackground,
) -> Iterator[tuple[StrainEnvironmentResponseExperiment, str]]:
    """Every record of a table: (experiment, column), row by row then column by column.

    One record per cell that holds a number. A row with a ``TAG_coordinate`` is a tag
    row and its records carry the tag identity and the probability.
    """
    markers = marker_loci(background)
    environments: dict[Medium, CultureEnvironment] = {
        "ypd": build_environment("ypd"),
        "mm": build_environment("mm"),
    }
    for row in rows:
        genotypes: dict[str, Genotype] = {}
        replicate_id = tag_replicate_id(row) if "TAG_coordinate" in row else None
        for spec in screens:
            value = released_number(row[spec.column], spec.column)
            if value is None:
                continue
            if spec.arm not in genotypes:
                genotypes[spec.arm] = Genotype(
                    perturbations=[
                        strain_perturbation(spec.arm, row["orf"], row["gene"], markers)
                    ]
                )
            p_value = None
            if spec.prob_column is not None:
                p_value = released_number(row[spec.prob_column], spec.prob_column)
                if p_value is None:
                    raise ValueError(
                        f"{row['orf']} {spec.column}: a fitness value with no "
                        "probability beside it"
                    )
            call = None if spec.call_column is None else row[spec.call_column]
            yield (
                StrainEnvironmentResponseExperiment(
                    dataset_name=dataset_name,
                    genotype=genotypes[spec.arm],
                    environment=environments[spec.medium],
                    phenotype=build_phenotype(
                        spec,
                        value,
                        units,
                        p_value=p_value,
                        replicate_id=replicate_id,
                        call=call,
                    ),
                ),
                spec.column,
            )


# --------------------------------------------------------------------------- #
# Datasets
# --------------------------------------------------------------------------- #
class _Deutschbauer2005Base(ExperimentDataset):
    """Shared loader of one released table; a concrete subclass names the table."""

    _filename: str = ""
    _rel: str = ""
    _sha256: str = ""
    _header: tuple[str, ...] = ()
    _screens: tuple[ScreenSpec, ...] = ()
    _units: str = ""

    def __init__(
        self,
        root: str,
        io_workers: int = 0,
        transform: Callable[..., Any] | None = None,
        pre_transform: Callable[..., Any] | None = None,
        **kwargs: Any,
    ) -> None:
        """Initialize the dataset (no genome: the loader stores what was released)."""
        super().__init__(root, io_workers, transform, pre_transform, **kwargs)

    @property
    def experiment_class(self) -> type[Experiment]:
        """Experiment schema class produced by this dataset."""
        return StrainEnvironmentResponseExperiment

    @property
    def reference_class(self) -> type[ExperimentReference]:
        """Experiment-reference schema class produced by this dataset."""
        return StrainEnvironmentResponseExperimentReference

    @property
    def raw_file_names(self) -> list[str]:
        """The one mirrored table this dataset reads."""
        return [self._filename]

    def download(self) -> None:
        """Link the mirror table into ``raw/`` after verifying it against the pin.

        The manifest is the retrieval record and must carry the module's pin, else
        ``ManifestPinMismatchError`` names both digests.
        """
        data_root = _data_root()
        manifest = load_manifest(data_root)
        check_manifest_pin(
            self._rel, manifest_sha256(manifest, self._rel), self._sha256
        )
        src = raw_mirror_dir(data_root) / self._rel
        if not src.exists():
            raise RuntimeError(f"required raw artifact missing from mirror: {src}")
        os.makedirs(self.raw_dir, exist_ok=True)
        link_verified(src, osp.join(self.raw_dir, self._filename), self._sha256)
        log.info(
            "Deutschbauer 2005 %s linked into %s (sha256 verified)",
            self._filename,
            self.raw_dir,
        )

    @post_process
    def process(self) -> None:
        """Build one record per released cell that holds a number."""
        verify_raw_files(self.raw_dir, {self._filename: self._sha256})
        rows = read_table(osp.join(self.raw_dir, self._filename), self._header)
        ledger = cell_accounting(rows, self._screens)
        background = deutschbauer_background()
        references = {
            spec.column: build_reference(self.name, spec, self._units, background)
            for spec in self._screens
        }
        publication = Publication(doi=DOI, doi_url=f"https://doi.org/{DOI}")

        os.makedirs(self.preprocess_dir, exist_ok=True)
        os.makedirs(self.processed_dir, exist_ok=True)
        env, interned_env = self._open_write_lmdb(osp.join(self.processed_dir, "lmdb"))
        idx = 0
        txn = env.begin(write=True)
        itxn = interned_env.begin(write=True)
        for experiment, column in tqdm(
            iter_records(self.name, rows, self._screens, self._units, background),
            desc=f"Deutschbauer2005 {self._filename}",
        ):
            txn.put(
                f"{idx}".encode(),
                self._intern_record(experiment, references[column], publication, itxn),
            )
            idx += 1
        itxn.commit()
        txn.commit()
        env.close()
        interned_env.close()

        n_values = sum(cells.n_values for cells in ledger)
        if idx != n_values:
            raise RuntimeError(
                f"{self._filename}: stored {idx} records but the table holds "
                f"{n_values} numeric fitness cells"
            )
        report = {
            "file": self._filename,
            "sha256": self._sha256,
            "released_rows": len(rows),
            "numeric_fitness_cells": n_values,
            "not_determined_cells": sum(c.n_not_determined for c in ledger),
            "records_stored": idx,
            "columns": [cells.model_dump() for cells in ledger],
        }
        with open(osp.join(self.preprocess_dir, "cell_accounting.json"), "w") as out:
            json.dump(report, out, indent=2)
        log.info(
            "Wrote %d Deutschbauer 2005 records from %s (%d rows, %d ND cells)",
            idx,
            self._filename,
            len(rows),
            report["not_determined_cells"],
        )

    def preprocess_raw(self, df: Any, preprocess: dict[str, Any] | None = None) -> Any:
        """Preprocessing is handled inside process() for this dataset."""
        return df

    def create_experiment(self) -> None:
        """Experiment construction is handled inline in process() for this dataset."""
        raise NotImplementedError(
            "Deutschbauer2005 builds its records in process(); see iter_records"
        )


@register_dataset
class FitnessDeutschbauer2005Dataset(_Deutschbauer2005Base):
    """Strain-level relative fitness of the het and hom deletion pools (OrfGeneData)."""

    organism = Organism.scerevisiae

    _filename = ORF_FILENAME
    _rel = ORF_REL
    _sha256 = ORF_SHA256
    _header = ORF_HEADER
    _screens = STRAIN_SCREENS
    _units = STRAIN_UNITS

    def __init__(
        self,
        root: str = "data/torchcell/fitness_deutschbauer2005",
        io_workers: int = 0,
        transform: Callable[..., Any] | None = None,
        pre_transform: Callable[..., Any] | None = None,
        **kwargs: Any,
    ) -> None:
        """Initialize the strain-level dataset."""
        super().__init__(root, io_workers, transform, pre_transform, **kwargs)


@register_dataset
class TagFitnessDeutschbauer2005Dataset(_Deutschbauer2005Base):
    """Tag-level relative fitness with its F-statistic probability (TagData)."""

    organism = Organism.scerevisiae

    _filename = TAG_FILENAME
    _rel = TAG_REL
    _sha256 = TAG_SHA256
    _header = TAG_HEADER
    _screens = TAG_SCREENS
    _units = TAG_UNITS

    def __init__(
        self,
        root: str = "data/torchcell/tag_fitness_deutschbauer2005",
        io_workers: int = 0,
        transform: Callable[..., Any] | None = None,
        pre_transform: Callable[..., Any] | None = None,
        **kwargs: Any,
    ) -> None:
        """Initialize the tag-level dataset."""
        super().__init__(root, io_workers, transform, pre_transform, **kwargs)


def main() -> None:
    """Build/load both datasets for interactive debugging."""
    data_root = _data_root()
    for cls, sub in (
        (FitnessDeutschbauer2005Dataset, "fitness"),
        (TagFitnessDeutschbauer2005Dataset, "tag_fitness"),
    ):
        root = osp.join(data_root, f"data/torchcell/{sub}_deutschbauer2005")
        dataset = cls(root=root)
        print(f"{sub}: len = {len(dataset)}")
        print(dataset[0])


if __name__ == "__main__":
    main()
