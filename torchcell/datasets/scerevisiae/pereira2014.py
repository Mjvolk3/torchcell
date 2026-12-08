# torchcell/datasets/scerevisiae/pereira2014
# [[torchcell.datasets.scerevisiae.pereira2014]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/datasets/scerevisiae/pereira2014
# Test file: tests/torchcell/datasets/scerevisiae/test_pereira2014.py
r"""Pereira 2014 wheat-straw / synthetic hydrolysate susceptibility screen.

Pereira et al. 2014 (J Ind Microbiol Biotechnol 41:1753, doi:10.1007/s10295-014-1519-z)
spotted the EUROSCARF BY4741 haploid single-deletion collection onto two solid media and
scored each mutant against the parental strain after 72 h at 30 C:

- **WSH**, an industrial wheat straw hydrolysate (the hemicellulosic liquor of a 180 C
  autohydrolysis, pH adjusted to 4.5 with NaOH, plus glucose and the four auxotrophy
  supplements), and
- **SH**, a synthetic hydrolysate (the MM4 minimal medium plus 30 mM acetic acid, 4.5 mM
  furfural and 0.67 mM HMF, the concentrations HPLC found in the WSH).

RELEASE -- two supplementary spreadsheets, each ONE sheet listing only the susceptible
mutants, grouped under functional-category header rows: Table S1 (``si1.xlsx``, WSH,
241 scored rows: 199 ``-`` and 42 ``--``) and Table S2 (``si2.xlsx``, SH, 216 scored
rows: 183 ``-`` and 33 ``--``). 457 scored rows in all, and 457 records: one per scored
row. The strains that showed no inhibition are not released (the paper gives only
"approximately 5,100 mutants"), so no ``n.i`` record exists and none is invented. The
abstract and Results say 242 WSH determinants; the sheet carries 241 scored rows (240
distinct tokens), and the file is what is stored.

READOUT -- an ORDINAL susceptibility grade, stored as ``MeasurementType.ordinal`` on the
served ``EnvironmentResponsePhenotype`` exactly as the Mota 2024 screen from the same
group is: the rank rides on ``environment_response`` (``-`` = 1.0, ``--`` = 2.0), the
shared call on ``category`` (``reduced`` / ``severely_reduced``, ``_SCORING``) and the
source's own symbol on ``category_label``. The reference is the PARENTAL BY4741 on the
same plate, whose call the paper writes ``n.i`` (no inhibition, ``_NO_INHIBITION``):
rank 0.0, ``no_change``. No schema symbol is added.

ENVIRONMENT -- two loader-local media, composition sourced sentence by sentence.
``PEREIRA_WSH_AGAR`` is natural and undefined at its core (the liquor is one
``intrinsically_undefined`` component), with the stated supplements, the 2 % agar and the
three inhibitors the paper measured in it as components; its pH 4.5 is a typed
``EnvironmentPhysicalPerturbation(factor=ph, agent=sodium hydroxide)``.
``PEREIRA_MM4_AGAR`` is the defined MM4 base with agar, and on it the three SH
inhibitors are ``SmallMoleculePerturbation`` at their stated millimolar doses. The paper
states no pH for the SH plates (pH 4.5 is stated for the liquid MM4 pre-culture and for
the WSH), so the SH environment carries no pH perturbation. Both perturbation sets ride
on the treated AND the reference environment: the comparator is the parental strain on
the same medium (``_COMPARATOR``).

REPLICATES -- "At least two independent replicates" gives a lower bound and no
per-record count, and a single call carries no companion statistic to back-solve from,
so ``n_samples`` is the conservative lower end, 2 (``_REPLICATES``).

GENE IDENTITY -- every scored row is one record under its ``Gene/ORF name`` cell,
verbatim after stripping surrounding whitespace (17 cells of Table S2 carry a leading
or trailing space). A token in the S288C systematic form goes on
``KanMxDeletionPerturbation``; any other token (a gene symbol, or the sheets'
lower-case-strand spellings such as ``YDL009c``) goes on
``ReleasedIdentifierPerturbation`` as released. No genome is consulted and nothing is
renamed, merged or dropped.

SOURCE REPETITIONS stored as released: ``PPT2`` is listed twice in each table, once
under "Mitochondrial function" and once under "Intracellular traficking and protein
sorting", with the same description and the same grade (``-``). The two rows are one
measurement printed under two categories, so they are two stored records with one
content. The ledger beside ``processed/`` lists them.

NOT STORED, because it is not a measurement: the "Cellular function" description
column and the functional-category header rows (20 in Table S1, 19 in Table S2),
which are the
authors' SGD-derived annotation of the gene. ``si3.pdf`` (Figure S1, a Venn diagram)
carries no per-record data and is not consumed.

DATA SOURCE -- the Springer ESM spreadsheets, held in
``$DATA_ROOT/torchcell-raw/pereiraGenomewideScreeningSaccharomyces2014/si/`` and
sha256-pinned here. A build reads the mirror and falls to the ESM URL only when the
mirror does not hold the file.
"""

import logging
import os
import os.path as osp
import pickle
import re
from collections.abc import Callable
from typing import Any

import lmdb
import openpyxl
from pydantic import BaseModel, Field
from tqdm import tqdm

from torchcell.data import (
    ExperimentDataset,
    Organism,
    copy_verified,
    post_process,
    verify_raw_files,
    write_verified,
)
from torchcell.datamodels.compound_identity import resolved_compound
from torchcell.datamodels.schema import (
    AssayType,
    ComponentDefinition,
    Compound,
    Concentration,
    ConcentrationUnit,
    Environment,
    EnvironmentPhysicalPerturbation,
    EnvironmentResponseExperiment,
    EnvironmentResponseExperimentReference,
    EnvironmentResponsePhenotype,
    Experiment,
    ExperimentReference,
    Genotype,
    KanMxDeletionPerturbation,
    MeasurementType,
    Media,
    MediaComponent,
    MediaComponentRole,
    PhysicalFactor,
    Publication,
    ReferenceGenome,
    ReleasedIdentifierPerturbation,
    ReleasedKind,
    ResponseCategory,
    SampleUnit,
    SmallMoleculePerturbation,
    Temperature,
)
from torchcell.datasets.dataset_registry import register_dataset
from torchcell.sequence.genome.registry import (
    SGD_S288C_R64,
    SGD_S288C_R64_GENBANK_ACCESSION,
)
from torchcell.verification.report import Provenance
from torchcell.verification.sourced import SourcedValue

logging.basicConfig(level=logging.INFO)
log = logging.getLogger(__name__)

DOI = "10.1007/s10295-014-1519-z"
CITATION_KEY = "pereiraGenomewideScreeningSaccharomyces2014"

_PAPER_MD = "paper.md"
_PAPER_MD_SHA256 = "92492a662c56e60a10ad90a930c7926cc222267bd431f7947af5b6c5100e23ff"

_ESM_URL = (
    "https://static-content.springer.com/esm/"
    "art%3A10.1007%2Fs10295-014-1519-z/MediaObjects/"
    "10295_2014_1519_MOESM{n}_ESM.xlsx"
)

RAW_MIRROR_REL = f"torchcell-raw/{CITATION_KEY}"
_LEDGER_FILENAME = "dropped_records.json"

_GENE_HEADER = "Gene/ORF name"
_SCORE_HEADER = "Susceptibility level"
#: 0-based column of the "Susceptibility level" header (sheet column K).
_SCORE_COL = 10

#: Per-medium source spec: the mirror's file name, its pin and the ESM index.
_TABLE_SPECS: list[dict[str, Any]] = [
    {
        "medium": "WSH",
        "n": 1,
        "filename": "si1.xlsx",
        "sha256": "c2f9673aa36a97735599b7dd193c3605b3fc7a503bc78dcc5439a219743f6eee",
    },
    {
        "medium": "SH",
        "n": 2,
        "filename": "si2.xlsx",
        "sha256": "bbebf38759db762e100a1363c2df1760f1cc09f0a42fefee3ebaeed954fcf8c0",
    },
]


def _sv(value: Any, quote: str, note: str | None = None) -> SourcedValue:
    """A value sourced from the mirrored OCR of the paper."""
    return SourcedValue(
        value=value,
        quote=quote,
        note=note,
        provenance=Provenance(
            source_uri=_PAPER_MD,
            citation_key=CITATION_KEY,
            sha256=_PAPER_MD_SHA256,
            method="MinerU OCR of the publisher PDF (library mirror)",
            page="J Ind Microbiol Biotechnol 2014 41:1753, Methods and Results",
        ),
    )


_BACKGROUND = _sv(
    "BY4741",
    "S. cerevisiae BY4741 strain (MATα his3Δ1 leu2Δ0 met15Δ0 ura3Δ0) and the EUROSCARF "
    "collection of BY4741-derived haploid mutant strains, with all non-essential open "
    "reading frames (ORFs) individually deleted",
    note="the paper prints the mating type as MATα; BY4741 is MATa in the EUROSCARF "
    "catalog. Stored as the named strain, with the paper's own spelling kept in the "
    "quote",
)

_MM4_RECIPE = _sv(
    "per liter: 1.7 g YNB without amino acids or NH4+, 20 g glucose, 2.65 g ammonium "
    "sulfate, 20 mg methionine, 20 mg histidine, 60 mg leucine, 20 mg uracil",
    "Batch cultures of yeast were pre-grown in liquid minimal medium (MM4) that "
    "contains, per liter, 1.7 g yeast nitrogen base without amino acids or NH4+ and 20 "
    "g glucose, 2.65 g $(\\mathrm{NH}_{4})_{2}\\mathrm{SO}_{4},$ 20 mg methionine, 20 mg "
    "histidine, 60 mg leucine and 20 mg uracil.",
)

_MM4_AGAR = _sv(
    "2 % (w/v) agar",
    "Solid YPD and MM4 growth media were obtained by supplementing the liquid medium "
    "with 2 % (w/v) agar.",
)

_SH_RECIPE = _sv(
    {"acetic acid": 30.0, "furfural": 4.5, "5-hydroxymethylfurfural": 0.67},
    "A synthetic hydrolysate was also used to test the susceptibility of yeast cells to "
    "the inhibitors found in industrial WSH containing the same nutritional base of MM4 "
    "medium (see composition above) and supplemented or not with 30 mM acetic acid, 4.5 "
    "mM furfural and 0.67 mM HMF.",
    note="millimolar. HMF is 5-hydroxymethyl-2-furaldehyde, as the Introduction spells "
    "it out. The paper states no pH for the SH plates",
)

_WSH_LIQUOR = _sv(
    "hemicellulosic liquor of a 180 C, 30 min wheat straw autohydrolysis",
    "and water were mixed to obtain a ratio 10:1 liquid/solid and treated for 30 min in "
    "a 3.75 L stainless steel reactor, at 180 °C for autohydrolysis. After hydrolysis, "
    "the liquid phase (hemicellulosic liquor) was collected by filtration and stored at "
    "−20 °C.",
    note="the preparation defers to Ruiz et al. 2011 (the paper's ref. 31, "
    "doi:10.1007/s12010-011-9163-9); the liquor itself is an undefined natural "
    "preparation",
)

_WSH_PLATE = _sv(
    (2.0, 4.5, "sodium hydroxide"),
    "Prior to its use for yeast growth, the hemicellulosic liquor was centrifuged for "
    "10 min at 9,000 rpm (4 °C) to remove the solid fraction, supplemented with 2 % "
    "(w/v) agar, the pH was adjusted to 4.5 (NaOH 1 M) and then sterilized at 121 °C "
    "during 20 min.",
    note="value = (agar percent w/v, pH, adjusting agent). The pH is not folded into "
    "the medium: it is the typed EnvironmentPhysicalPerturbation(factor=ph)",
)

_WSH_SUPPLEMENTS = _sv(
    "20 g/L glucose, 20 mg/L methionine, 20 mg/L histidine, 60 mg/L leucine, 20 mg/L "
    "uracil",
    "Afterward, the hemicellulosic liquor at $55^{\\circ}\\mathrm{C}$ was supplemented "
    "with glucose and aminoacids to a final concentration of 20 g/L glucose, 20 mg/L "
    "methionine, 20 mg/L histidine, 60 mg/L leucine and 20 mg/L uracil to account for "
    "the auxotrophies of the BY4741 parental strain and its derived single deletion "
    "strains tested.",
)

_WSH_INHIBITORS = _sv(
    {"furfural": 4.5, "acetic acid": 30.0, "5-hydroxymethylfurfural": 0.67},
    "Indeed, using HPLC analysis it was possible to assess that the concentration of "
    "furfural, acetic acid and HMF was of 4.5, 30 and 0.67, respectively.",
    note="this sentence prints no unit. The unit is millimolar by the paper's own "
    "chain: the SH was made with 'the exact same concentrations' (_WSH_SH_SAME) and "
    "the Methods give those as 30 mM, 4.5 mM and 0.67 mM (_SH_RECIPE)",
)

_WSH_SH_SAME = _sv(
    "SH inhibitor concentrations equal those measured in the WSH",
    "SH was devised, based on the supplementation of minimal YNB-derived medium with "
    "the exact same concentrations of furfural, HMF and acetic acid found in the used "
    "industrial WSH.",
)

_ASSAY = _sv(
    AssayType.spot_dilution,
    "After 12 h of growth, a 96-pin replica platter was used to spot these cells onto "
    "the surface of WSH, YPD and SH with either 0 or the cocktail inhibitor described "
    "above.",
    note="a single-density 96-pin stamp read as spot growth; spot_dilution is the "
    "closest AssayType member (the Mota 2024 precedent) and the distinction is "
    "recorded here. The spots sit on the plate surface in air, which is the "
    "environment's aerobicity",
)

_TEMPERATURE = _sv(
    30.0,
    "Susceptibility phenotypes were registered after incubation at "
    "$30^{\\circ}\\mathrm{C}$ for 2 and 3 days, depending on the severity of growth "
    "inhibition.",
)

_DURATION = _sv(
    72.0,
    "The inhibition phenotype in WSH and SH was scored as (-), if the strain showed a "
    "residual growth after 72 h; and (--), if the strain showed no growth after 72 h "
    "(see Fig. 1).",
    note="RULE: duration_hours is the time at which the STORED call was made. Both "
    "grades are defined at 72 h; the '2 and 3 days' of the preceding sentence is when "
    "phenotypes were registered",
)

_SCORING = _sv(
    {"-": ResponseCategory.reduced, "--": ResponseCategory.severely_reduced},
    "The inhibition phenotype in WSH and SH was scored as (-), if the strain showed a "
    "residual growth after 72 h; and (--), if the strain showed no growth after 72 h "
    "(see Fig. 1).",
)

_NO_INHIBITION = _sv(
    ResponseCategory.no_change,
    "the growth phenotype of the other single gene deletion strains was considered "
    "“n.i”, no inhibition)",
    note="Fig. 1 caption. 'n.i' is the source's symbol for the call the parental "
    "strain defines: rank 0.0, ResponseCategory.no_change",
)

_COMPARATOR = _sv(
    "parental BY4741 on the same medium",
    "Two levels of inhibition were considered [(-) and (--)] based on increasing levels "
    "of growth deficiency of the deletion mutants tested in WSH, compared to the "
    "parental strain (Table S1).",
    note="the comparator is the parental strain on the same plate, so the reference "
    "environment keeps the medium and its perturbations. Growth on YPD was a hit "
    "filter ('Only the mutants that present normal growth in control media (YPD) "
    "comparatively to parental strain have been considered susceptible'), not the "
    "comparator",
)

_REPLICATES = _sv(
    2,
    "At least two independent replicates were conducted for each set of mutants.",
    note="a lower bound with no per-record count and no companion statistic to "
    "back-solve from, so the conservative lower end is stored",
)

#: The ordinal scale, in the source's own symbols. The spacing between ranks means
#: nothing, which is what ``MeasurementType.ordinal`` records.
_RANK = {"n.i": 0.0, "-": 1.0, "--": 2.0}
_REFERENCE_SYMBOL = "n.i"

MEASUREMENT_UNITS = (
    "ordinal spot-growth susceptibility grade vs the parental BY4741 strain on the same "
    "solid medium after 72 h at 30 C: 0 = (n.i) no inhibition, 1 = (-) residual growth, "
    "2 = (--) no growth. The rank is an ORDER, not a quantity: the spacing between "
    "grades has no meaning"
)

RETENTION_RULE = (
    "one record per scored row (a row with a 'Gene/ORF name' cell and a 'Susceptibility "
    "level' cell) under the released token verbatim (surrounding whitespace stripped): "
    "a systematic name on KanMxDeletionPerturbation, any other token on "
    "ReleasedIdentifierPerturbation; no genome is consulted, nothing is renamed, merged "
    "or dropped, and a token a table lists twice is two records"
)

#: An S288C systematic name, the form that goes on the placed deletion leaf.
_SYSTEMATIC_RE = re.compile(
    r"^(Y[A-P][LR]\d{3}[WC](-[A-Z])?|Q\d{4}|YNC[A-Q]\d{4}[WC])$"
)

_GL = ConcentrationUnit.g_per_l
#: The paper writes mg/L; ug/mL is the same unit (1 mg/L = 1 ug/mL) and is the
#: ``ConcentrationUnit`` member that states it, so the number is stored unchanged.
_MGL = ConcentrationUnit.ug_per_ml
_MM = ConcentrationUnit.millimolar


def _component(
    name: str,
    role: MediaComponentRole,
    value: float,
    unit: ConcentrationUnit,
    *sources: SourcedValue,
) -> MediaComponent:
    """A single-substance component resolved through the shared identity table."""
    return MediaComponent(
        compound=resolved_compound(name),
        role=role,
        concentration=Concentration(value=value, unit=unit),
        provenance=list(sources),
    )


def _supplements(source: SourcedValue) -> list[MediaComponent]:
    """Glucose plus the four auxotrophy supplements, the same amounts in both media."""
    return [
        _component("D-glucose", MediaComponentRole.carbon_source, 20.0, _GL, source),
        _component("L-methionine", MediaComponentRole.amino_acid, 20.0, _MGL, source),
        _component("L-histidine", MediaComponentRole.amino_acid, 20.0, _MGL, source),
        _component("L-leucine", MediaComponentRole.amino_acid, 60.0, _MGL, source),
        _component("uracil", MediaComponentRole.nucleobase, 20.0, _MGL, source),
    ]


def _agar(source: SourcedValue) -> MediaComponent:
    return _component(
        "agar",
        MediaComponentRole.gelling_agent,
        2.0,
        ConcentrationUnit.percent_w_v,
        source,
    )


PEREIRA_MM4_AGAR: Media = Media(
    name="MM4 minimal medium (YNB without amino acids or ammonium, ammonium sulfate, "
    "glucose, Met/His/Leu/Ura), solid, 2% agar",
    state="solid",
    is_synthetic=True,
    components=[
        MediaComponent(
            compound=Compound(
                name="yeast nitrogen base (w/o amino acids and ammonium sulfate)"
            ),
            role=MediaComponentRole.other,
            definition=ComponentDefinition.composition_deferred,
            concentration=Concentration(value=1.7, unit=_GL),
            provenance=[_MM4_RECIPE],
        ),
        _component(
            "ammonium sulfate",
            MediaComponentRole.nitrogen_source,
            2.65,
            _GL,
            _MM4_RECIPE,
        ),
        *_supplements(_MM4_RECIPE),
        _agar(_MM4_AGAR),
    ],
    provenance=[_MM4_RECIPE, _MM4_AGAR, _SH_RECIPE],
)
"""The nutritional base of the synthetic hydrolysate (SH) plates."""

PEREIRA_WSH_AGAR: Media = Media(
    name="wheat straw hydrolysate (WSH; autohydrolysis hemicellulosic liquor + glucose "
    "+ Met/His/Leu/Ura), solid, 2% agar",
    state="solid",
    is_synthetic=False,
    components=[
        MediaComponent(
            compound=Compound(name="wheat straw autohydrolysis hemicellulosic liquor"),
            role=MediaComponentRole.complex_ingredient,
            definition=ComponentDefinition.intrinsically_undefined,
            provenance=[_WSH_LIQUOR],
            note="the bulk of the medium; the three inhibitors listed beside it are "
            "what the paper measured IN this liquor, not additions to it",
        ),
        *_supplements(_WSH_SUPPLEMENTS),
        _agar(_WSH_PLATE),
        *[
            _component(
                name,
                MediaComponentRole.other,
                millimolar,
                _MM,
                _WSH_INHIBITORS,
                _WSH_SH_SAME,
                _SH_RECIPE,
            )
            for name, millimolar in _WSH_INHIBITORS.value.items()
        ],
    ],
    provenance=[_WSH_LIQUOR, _WSH_PLATE, _WSH_SUPPLEMENTS, _WSH_INHIBITORS],
)
"""The industrial wheat straw hydrolysate plates."""


def raw_mirror_dir(data_root: str | None = None) -> str:
    """``$DATA_ROOT/torchcell-raw/pereiraGenomewideScreeningSaccharomyces2014``."""
    return osp.join(data_root or os.environ["DATA_ROOT"], RAW_MIRROR_REL)


class RepeatedToken(BaseModel):
    """One token a table lists more than once, with every grade it carries."""

    medium: str
    token: str = Field(description="the 'Gene/ORF name' cell, stripped")
    scores: list[str] = Field(description="the grade symbols in sheet order")


class TableCount(BaseModel):
    """What one sheet holds below its header row."""

    medium: str
    filename: str
    n_scored_rows: int
    n_category_header_rows: int = Field(
        description="rows with a first-column label and no grade: the functional "
        "category headings, which are annotation and not records"
    )
    n_by_grade: dict[str, int]


class Ledger(BaseModel):
    """The build's accounting, written beside ``processed/``: nothing is dropped."""

    dataset: str
    rule: str
    n_raw_rows: int
    n_kept_records: int
    n_dropped_records: int
    n_under_systematic_name: int
    n_under_released_symbol: int
    tables: list[TableCount]
    repeated: list[RepeatedToken] = Field(default_factory=list)


def _released_deletion(
    token: str,
) -> KanMxDeletionPerturbation | ReleasedIdentifierPerturbation:
    """The deletion under the token the table releases."""
    if _SYSTEMATIC_RE.match(token):
        return KanMxDeletionPerturbation(
            systematic_gene_name=token, perturbed_gene_name=token
        )
    return ReleasedIdentifierPerturbation(
        systematic_gene_name=token,
        gene_namespace="scerevisiae_s288c_sgd_systematic",
        perturbed_gene_name=token,
        identifier_kind="gene or ORF name, as the table lists it",
        released_kind=ReleasedKind.deletion,
        cassette="KanMX",
    )


def parse_table(path: str) -> tuple[list[tuple[str, str]], int]:
    """Parse one sheet into ``([(released token, grade symbol)], category rows)``.

    One entry per scored row in sheet order. A row with a first-column label and no
    grade is a functional-category heading and is counted, not stored. A grade with no
    token, a grade outside ``-`` / ``--`` and a sheet without the two header cells each
    refuse the build, so a row can never vanish uncounted.
    """
    name = osp.basename(path)
    workbook = openpyxl.load_workbook(path, read_only=True)
    sheet = workbook[workbook.sheetnames[0]]
    rows = [
        tuple(row) + (None,) * (_SCORE_COL + 1 - len(row))
        for row in sheet.iter_rows(values_only=True)
    ]
    workbook.close()
    header_idx = next(
        (
            i
            for i, row in enumerate(rows)
            if row[0] == _GENE_HEADER and row[_SCORE_COL] == _SCORE_HEADER
        ),
        None,
    )
    if header_idx is None:
        raise RuntimeError(
            f"{name}: no row carries the {_GENE_HEADER!r} header in column A and "
            f"{_SCORE_HEADER!r} in column K of the first sheet"
        )
    scored: list[tuple[str, str]] = []
    n_category = 0
    for row in rows[header_idx + 1 :]:
        token = "" if row[0] is None else str(row[0]).replace("\xa0", " ").strip()
        score = "" if row[_SCORE_COL] is None else str(row[_SCORE_COL]).strip()
        if not token and not score:
            continue
        if not score:
            n_category += 1
            continue
        if not token:
            raise RuntimeError(f"{name}: a grade {score!r} sits on a row with no token")
        if score not in _SCORING.value:
            raise RuntimeError(
                f"{name}: grade {score!r} for {token!r} is not one of the symbols "
                f"{sorted(_SCORING.value)}"
            )
        scored.append((token, score))
    return scored, n_category


@register_dataset
class EnvChemgenPereira2014Dataset(ExperimentDataset):
    """Wheat-straw and synthetic hydrolysate env x geno -> ordinal susceptibility."""

    organism = Organism.scerevisiae

    def __init__(
        self,
        root: str = "data/torchcell/env_chemgen_pereira2014",
        io_workers: int = 0,
        transform: Callable[..., Any] | None = None,
        pre_transform: Callable[..., Any] | None = None,
        **kwargs: Any,
    ) -> None:
        """Initialize the dataset; every scored row is stored under its released token."""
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
        """The two supplementary spreadsheets required before processing."""
        return [spec["filename"] for spec in _TABLE_SPECS]

    def download(self) -> None:
        """Take the two spreadsheets from the raw mirror; verify each pinned sha256.

        The mirror is the source of record. The Springer ESM CDN is used only when the
        mirror does not hold the file, so a rebuild does not depend on a live URL.
        """
        import urllib.request

        os.makedirs(self.raw_dir, exist_ok=True)
        for spec in _TABLE_SPECS:
            dest = osp.join(self.raw_dir, spec["filename"])
            if osp.exists(dest):
                continue
            mirror = osp.join(raw_mirror_dir(), "si", spec["filename"])
            if osp.exists(mirror):
                copy_verified(mirror, dest, spec["sha256"])
                continue
            url = _ESM_URL.format(n=spec["n"])
            log.info("raw mirror missing %s; fetching %s", spec["filename"], url)
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=180) as resp:
                data = resp.read()
            write_verified(data, dest, spec["sha256"], url)

    def _environment(self, medium: str) -> Environment:
        """The WSH or SH plate: 30 C, 72 h, in air."""
        perturbations: list[Any]
        if medium == "WSH":
            _, ph, agent = _WSH_PLATE.value
            media = PEREIRA_WSH_AGAR
            perturbations = [
                EnvironmentPhysicalPerturbation(
                    factor=PhysicalFactor.ph,
                    magnitude=Concentration(value=ph, unit=ConcentrationUnit.ph),
                    agent=resolved_compound(agent),
                )
            ]
        else:
            media = PEREIRA_MM4_AGAR
            perturbations = [
                SmallMoleculePerturbation(
                    compound=resolved_compound(name),
                    concentration=Concentration(value=millimolar, unit=_MM),
                )
                for name, millimolar in _SH_RECIPE.value.items()
            ]
        return Environment(
            media=media,
            temperature=Temperature(value=_TEMPERATURE.value),
            perturbations=perturbations,
            aerobicity="aerobic",
            duration_hours=_DURATION.value,
        )

    def _phenotype(self, symbol: str) -> EnvironmentResponsePhenotype:
        """The ordinal grade under the source's symbol, with its typed call."""
        category = (
            _NO_INHIBITION.value
            if symbol == _REFERENCE_SYMBOL
            else _SCORING.value[symbol]
        )
        return EnvironmentResponsePhenotype(
            measurement_type=MeasurementType.ordinal,
            assay_type=_ASSAY.value,
            environment_response=_RANK[symbol],
            category=category,
            category_label=symbol,
            n_samples=_REPLICATES.value,
            sample_unit=SampleUnit.biological_replicate,
            units=MEASUREMENT_UNITS,
        )

    def _reference(
        self, environment: Environment
    ) -> EnvironmentResponseExperimentReference:
        """Parental BY4741 on the SAME plate: the source's own call ``n.i``."""
        return EnvironmentResponseExperimentReference(
            dataset_name=self.name,
            genome_reference=ReferenceGenome(
                species="Saccharomyces cerevisiae",
                strain=_BACKGROUND.value,
                assembly_set=SGD_S288C_R64,
                assembly_accession=SGD_S288C_R64_GENBANK_ACCESSION,
            ),
            environment_reference=environment.model_copy(),
            phenotype_reference=self._phenotype(_REFERENCE_SYMBOL),
        )

    def _experiment(
        self, *, token: str, score: str, environment: Environment
    ) -> EnvironmentResponseExperiment:
        """Build one env x geno -> ordinal-susceptibility experiment."""
        return EnvironmentResponseExperiment(
            dataset_name=self.name,
            genotype=Genotype(perturbations=[_released_deletion(token)]),
            environment=environment,
            phenotype=self._phenotype(score),
        )

    @post_process
    def process(self) -> None:
        """Parse both spreadsheets into ordinal records; write the LMDB and ledger."""
        verify_raw_files(
            self.raw_dir, {spec["filename"]: spec["sha256"] for spec in _TABLE_SPECS}
        )
        pub_dump = Publication(doi=DOI, doi_url=f"https://doi.org/{DOI}").model_dump()

        # Parse every sheet BEFORE the store exists: a refusal must not leave an empty
        # ``processed/lmdb`` that a retry would serve as a built dataset.
        parsed = [
            (spec, *parse_table(osp.join(self.raw_dir, spec["filename"])))
            for spec in _TABLE_SPECS
        ]

        os.makedirs(self.preprocess_dir, exist_ok=True)
        os.makedirs(self.processed_dir, exist_ok=True)
        env = lmdb.open(osp.join(self.processed_dir, "lmdb"), map_size=int(1e11))
        idx = 0
        n_systematic = 0
        tables: list[TableCount] = []
        repeated: list[RepeatedToken] = []
        with env.begin(write=True) as txn:
            for spec, scored, n_category in parsed:
                environment = self._environment(spec["medium"])
                ref_dump = self._reference(environment).model_dump()
                by_token: dict[str, list[str]] = {}
                for token, score in scored:
                    by_token.setdefault(token, []).append(score)
                repeated.extend(
                    RepeatedToken(medium=spec["medium"], token=token, scores=scores)
                    for token, scores in by_token.items()
                    if len(scores) > 1
                )
                tables.append(
                    TableCount(
                        medium=spec["medium"],
                        filename=spec["filename"],
                        n_scored_rows=len(scored),
                        n_category_header_rows=n_category,
                        n_by_grade={
                            symbol: sum(score == symbol for _, score in scored)
                            for symbol in _SCORING.value
                        },
                    )
                )
                for token, score in tqdm(scored, desc=spec["medium"]):
                    n_systematic += bool(_SYSTEMATIC_RE.match(token))
                    experiment = self._experiment(
                        token=token, score=score, environment=environment
                    )
                    txn.put(
                        f"{idx}".encode(),
                        pickle.dumps(
                            {
                                "experiment": experiment.model_dump(),
                                "reference": ref_dump,
                                "publication": pub_dump,
                            }
                        ),
                    )
                    idx += 1
        env.close()

        ledger = Ledger(
            dataset=self.name,
            rule=RETENTION_RULE,
            n_raw_rows=idx,
            n_kept_records=idx,
            n_dropped_records=0,
            n_under_systematic_name=n_systematic,
            n_under_released_symbol=idx - n_systematic,
            tables=tables,
            repeated=repeated,
        )
        with open(osp.join(self.root, _LEDGER_FILENAME), "w") as handle:
            handle.write(ledger.model_dump_json(indent=2))
        log.info(
            "Wrote %d Pereira2014 environment-response experiments to LMDB (%d under a "
            "systematic name, %d under a released symbol, %d repeated tokens)",
            idx,
            n_systematic,
            idx - n_systematic,
            len(repeated),
        )

    def preprocess_raw(self, df: Any, preprocess: dict[str, Any] | None = None) -> Any:
        """Preprocessing is handled inside process() for this dataset."""
        return df

    def create_experiment(self) -> None:
        """Experiment construction is handled inline in process() for this dataset."""
        raise NotImplementedError
