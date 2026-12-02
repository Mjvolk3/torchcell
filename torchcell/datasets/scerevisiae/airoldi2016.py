# torchcell/datasets/scerevisiae/airoldi2016
# [[torchcell.datasets.scerevisiae.airoldi2016]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/datasets/scerevisiae/airoldi2016
# Test file: tests/torchcell/datasets/scerevisiae/test_airoldi2016.py
"""Airoldi 2016: wild-type transcriptomes under steady-state and pulsed nitrogen.

Airoldi et al. 2016 (Mol Biol Cell 27:1383, doi:10.1091/mbc.e14-05-1013; citation key
``airoldiSteadystateDynamicGene2016``) grew the prototrophic haploid FY4 in
nitrogen-limited chemostats on six nitrogen sources at four dilution rates, pulsed
ammonium-limited chemostats with glutamine, proline or both, pulsed a proline batch
culture with glutamine, and hybridized each sample (Cy5) against a common reference
(Cy3) on two-color Agilent arrays.

RELEASE. GEO GSE57293, the only per-array data the paper names ("DNA microarray data
are available through gene expression omnibus (GEO) GSE57293"): 102 arrays on four
platforms, 6,256 values each, 638,112 values, none null.

- ``GSE57293-GPL7293_series_matrix.txt.gz``: 42 arrays (24 steady-state, 18 pulse)
- ``GSE57293-GPL9294_series_matrix.txt.gz``: 46 arrays (pulse)
- ``GSE57293-GPL11382_series_matrix.txt.gz``: 8 arrays (pulse, seconds scale)
- ``GSE57293-GPL16244_series_matrix.txt.gz``: 6 arrays (batch pulse)
- ``GSE57293_family.soft.gz``: the same 102 sample tables (all 638,112 values equal the
  matrices as text), the four platform tables and the ``VALUE`` column definition.

RECORD. One ``MicroarrayExpressionRatioExperiment`` per array (102). Nothing is dropped,
filtered or averaged.

KEYS (the data is the data). ``expression_log2_ratio`` is keyed by the released
``ID_REF`` verbatim: the Agilent probe name (``A_06_P1001``) on GPL7293, GPL9294 and
GPL16244 (94 arrays) and the ORF name (``Q0010``) on GPL11382 (8 arrays), which is what
each platform's ID column holds. No probe is renamed to an ORF at load time: the four
platform tables disagree on the ORF of a probe (GPL7293 leaves 22 of the 6,256 released
probes without an ORF and names 15 ORFs twice; GPL9294 has no ORF column; GPL16244 and
GPL11382 differ on 7 probes), so choosing one is name resolution, a downstream step. The
platform tables are written verbatim to ``preprocess/platform_<GPL>.tsv`` for that step.

GENOTYPE. No perturbation: every culture is the wild-type FY4 (MATa, prototrophic),
recorded as a ``StrainReferenceGenome`` background on S288C R64.

ENVIRONMENT. ``CultureEnvironment``, read from the released sample title:

- steady state (``Allantoin D=0.06``): the nitrogen-limited medium on that source,
  the dilution rate of the title, no duration.
- chemostat pulse (``400uM Glutamine Pulse t=5 min``): the ammonium-limited chemostat
  at 0.12 /h, the pulsed compound(s) as ``SmallMoleculePerturbation`` at the titled
  concentration, ``duration_hours`` = the titled time after the pulse.
- batch pulse (``Batch 400uM Gln pulse t=1 min``): the proline batch culture, glutamine
  400 uM, the titled time.

The release does not say whether a ``t=0`` sample was taken before or after the bolus;
it is stored as the titled pulse at duration 0.

The medium is the GEO treatment protocol's recipe as stated. The nitrogen source is
stated on a nitrogen basis ("800µM nitrogen regardless of the molecular form"), so the
compound's own molarity is not recorded; trace metals and vitamins defer to Brauer 2008
and Boer 2010, whose mirrored text lists neither.

TITLE VERSUS CHARACTERISTIC. On five GPL7293 samples (GSM1378709, 713, 717, 721, 725)
the GEO ``nutrient limitation or pulse`` characteristic is the previous block's value
(``Proline D=0.06`` carries ``Arginine``). The title is used: it follows the paper's
six sources by four rates, and the sample's own supplementary file name repeats it
(``GSM1378709_Proline_D_0.06.txt.gz``). ``preprocess/release_accounting.json`` lists
the five.

REFERENCE. The Cy3 channel as each sample's GEO channel 2 names it: the ammonium-limited
chemostat at D = 0.12 for 96 arrays, ``Proline batch media`` for the six batch arrays.
The series-wide ``VALUE`` definition names the ammonium chemostat for all 102; the six
batch arrays are stored under their own channel-2 statement and the contradiction is
written here, not resolved. The reference record carries the neutral 0 for every key.

``n_replicates`` is a typed gap: neither the paper nor GEO states how many features
stand behind a probe's value.

NOT LOADED: Supplemental Table S6 ("the entire data set of processed log2 ratios") and
Table S7 are not in the mirror; the RNA-seq of SRA PRJNA246199 is a different assay.
"""

from __future__ import annotations

import gzip
import json
import logging
import os
import os.path as osp
import re
from collections.abc import Callable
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
from torchcell.datamodels.schema import (
    ComponentDefinition,
    Compound,
    Concentration,
    ConcentrationUnit,
    CultureEnvironment,
    CultureFormat,
    EndpointRule,
    EukaryoticStrainBackground,
    Experiment,
    ExperimentReference,
    Genotype,
    MatingType,
    Media,
    MediaComponent,
    MediaComponentRole,
    MicroarrayExpressionRatioExperiment,
    MicroarrayExpressionRatioExperimentReference,
    MicroarrayExpressionRatioPhenotype,
    Publication,
    SmallMoleculePerturbation,
    StrainReferenceGenome,
    Temperature,
)
from torchcell.datasets.dataset_registry import register_dataset
from torchcell.literature.manifest import ROLE_RAW_DATA, Manifest, sha256_file
from torchcell.sequence.genome.registry import (
    SGD_S288C_R64,
    SGD_S288C_R64_GENBANK_ACCESSION,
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

logging.basicConfig(level=logging.INFO)
log = logging.getLogger(__name__)

# --------------------------------------------------------------------------- #
# Provenance anchors
# --------------------------------------------------------------------------- #
CITATION_KEY = "airoldiSteadystateDynamicGene2016"
DOI = "10.1091/mbc.e14-05-1013"
TITLE = (
    "Steady-state and dynamic gene expression programs in Saccharomyces cerevisiae in "
    "response to variation in environmental nitrogen"
)
RAW_DIR_REL = f"torchcell-raw/{CITATION_KEY}"
LIBRARY_REL = f"torchcell-library/{CITATION_KEY}"
DATASET_ROOT = "data/torchcell/microarray_ratio_airoldi2016"

GEO_SERIES = "GSE57293"
GEO_FTP = f"https://ftp.ncbi.nlm.nih.gov/geo/series/GSE57nnn/{GEO_SERIES}"

PAPER_MD = "paper.md"
PAPER_MD_SHA256 = "84a65778552af2a6226a463260dc0aaad05acfed2f0a28c86de18b5b71d64724"

#: The cited base-medium papers, both mirrored; neither lists the trace metals or the
#: vitamins in its text.
BRAUER2008 = "brauerCoordinationGrowthRate2008"
BOER2010 = "boerGrowthlimitingIntracellularMetabolites2010"


class RawFile(BaseModel):
    """One file of the raw mirror: its pinned bytes and where it was retrieved."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    relpath: str
    role: str
    sha256: str
    source_url: str

    @property
    def name(self) -> str:
        """The file name the loader links into ``raw/``."""
        return osp.basename(self.relpath)


def _matrix(platform: str, sha256: str) -> RawFile:
    name = f"{GEO_SERIES}-{platform}_series_matrix.txt.gz"
    return RawFile(
        relpath=f"data/{name}",
        role=ROLE_RAW_DATA,
        sha256=sha256,
        source_url=f"{GEO_FTP}/matrix/{name}",
    )


#: The four per-platform series matrices, in GEO accession order of their first sample.
MATRICES: dict[str, RawFile] = {
    "GPL7293": _matrix(
        "GPL7293", "62c410807d8d9c995e62b22944d573e3322d3b5ee718d321ab9919474ccb02aa"
    ),
    "GPL9294": _matrix(
        "GPL9294", "11164dfdb5d105961648a334a6a228dce2a34f05aa637de9072e8b599987f5a4"
    ),
    "GPL11382": _matrix(
        "GPL11382", "a7a2fed72a126796b252c51670423b8e0f642322b3af55c1bbf16bac1d0135ed"
    ),
    "GPL16244": _matrix(
        "GPL16244", "0c67657cbbfa82803c9f37589b7192c00344e5c9a04b762bb48dc0a3657ccbf1"
    ),
}
SOFT = RawFile(
    relpath=f"data/{GEO_SERIES}_family.soft.gz",
    role=ROLE_RAW_DATA,
    sha256="b5ba13f52874327b23ddec2659c5d414aaf7f9eb3ae2d9d5a684baf2ad4834b0",
    source_url=f"{GEO_FTP}/soft/{GEO_SERIES}_family.soft.gz",
)
RAW_FILES: tuple[RawFile, ...] = (*MATRICES.values(), SOFT)

#: Release shape, counted from the pinned files.
N_ARRAYS = 102
N_IDS_PER_ARRAY = 6256
ARRAYS_BY_PLATFORM: dict[str, int] = {
    "GPL7293": 42,
    "GPL9294": 46,
    "GPL11382": 8,
    "GPL16244": 6,
}

TEMPERATURE_C = 30.0
STIR_RPM = 400.0
CHEMOSTAT_VOLUME_UL = 300_000.0
BATCH_VOLUME_UL = 100_000.0
REFERENCE_DILUTION_RATE = 0.12
PULSED_CHEMOSTAT_SOURCE = "Ammonium"
BATCH_SOURCE = "Proline"


# --------------------------------------------------------------------------- #
# Verbatim quotes
# --------------------------------------------------------------------------- #
def _sv(
    value: object,
    quote: str,
    *,
    uri: str = PAPER_MD,
    sha: str = PAPER_MD_SHA256,
    page: str | None = None,
    note: str | None = None,
) -> SourcedValue:
    """A SourcedValue pinned to a mirrored Airoldi 2016 artifact (quote + sha256)."""
    return SourcedValue(
        value=value,
        provenance=Provenance(
            source_uri=uri, citation_key=CITATION_KEY, sha256=sha, page=page
        ),
        quote=quote,
        note=note,
    )


def _geo_sv(
    value: object, quote: str, raw: RawFile, note: str | None = None
) -> SourcedValue:
    """A SourcedValue on a deposited GEO file (gzip; the quote is in its text)."""
    return _sv(
        value, quote, uri=f"{RAW_DIR_REL}/{raw.relpath}", sha=raw.sha256, note=note
    )


_STEADY_MATRIX = MATRICES["GPL7293"]
_BATCH_MATRIX = MATRICES["GPL16244"]

Q_STRAIN = (
    "We used the prototrophic haploid strain FY4 (MATa), which is isogenic to the "
    "S288c reference strain, for all experiments."
)
Q_BASE_MEDIUM = (
    "We used minimal defined media for all experiments, using a common base medium "
    "for nitrogen limitation, as described previously (Brauer et al., 2008; Boer "
    "et al., 2010)."
)
Q_BATCH = (
    "Batch culture experiments were performed in 30°C shaking incubators using "
    "100-ml cultures."
)
Q_CHEMOSTAT = (
    "Continuous culturing in chemostats using Sixfors bioreactors (Infors, Laurel, "
    "MD) was performed as described (Brauer et al., 2008; Boer et al., 2010) using a "
    "300-ml working volume."
)
Q_COMMON_REFERENCE = (
    "We used a common reference obtained from a sample growing in an ammonium "
    "sulfate–limited chemostat at a dilution rate of 0.12 h<sup>−1</sup> for all "
    "hybridization experiments"
)
Q_PULSED_CHEMOSTAT = (
    "We studied the response of ammonium-limited chemostats growing at 0.12 V/h "
    "(i.e., a doubling time of 5.9 h) to a pulse of glutamine, proline, or a mixture "
    "of both."
)
Q_BATCH_PULSE = (
    "we added a pulse of glutamine to cells growing in batch cultures containing "
    "proline as a sole nitrogen source and measured genome-wide gene expression"
)
Q_DATA = (
    "DNA microarray data are available through gene expression omnibus (GEO) GSE57293."
)
Q_GEO_MEDIUM = (
    "All nitrogen-limiting media contained 800µM nitrogen regardless of the molecular "
    "form of the nitrogen and 1 g/L CaCl2-2H2O, 1 g/L of NaCl, 5 g/L of MgSO4-7H2O, "
    "10 g/L KH2PO4, 2% glucose and trace metals and vitamins"
)
Q_GEO_GROWTH = (
    "Chemostat cultures were maintained in aerobic Sixfors fermentors (Infors) at "
    "30°C using constant stirring at 400rpm"
)
Q_GEO_PROCESSING = (
    "Probe intensities were determined using the Agilent Feature Exractor software "
    "and normalized between the Cy5 and Cy3 channel using a linear-loess normalization"
)
Q_GEO_REFERENCE_SOURCE = "Ammonium limited chemostat D=0.12"
Q_GEO_BATCH_REFERENCE_SOURCE = "Proline batch media"
Q_GEO_VALUE = (
    "#VALUE = normalized log2 ratio (Cy5/Cy3) of mRNA abundance in the specified "
    "condition versus mRNA abundance in the same strain growing in an "
    "ammonium-limited chemostat at a dilution rate of D=0.12 /hr"
)

STRAIN = _sv("FY4", Q_STRAIN, page="Materials and Methods, 'Strains and culturing'")
BASE_MEDIUM = _sv(
    "common nitrogen-limitation base medium of Brauer 2008 and Boer 2010",
    Q_BASE_MEDIUM,
    page="Materials and Methods, 'Strains and culturing conditions'",
)
BATCH_CULTURE = _sv(
    "30 C shaking incubator, 100 ml",
    Q_BATCH,
    page="Materials and Methods, 'Strains and culturing conditions'",
)
CHEMOSTAT_CULTURE = _sv(
    "Sixfors bioreactor, 300 ml working volume",
    Q_CHEMOSTAT,
    page="Materials and Methods, 'Strains and culturing conditions'",
)
COMMON_REFERENCE = _sv(
    "ammonium sulfate-limited chemostat, D = 0.12 /h, common to every hybridization",
    Q_COMMON_REFERENCE,
    page="Materials and Methods, 'RNA analysis'",
)
PULSED_CHEMOSTAT = _sv(
    REFERENCE_DILUTION_RATE,
    Q_PULSED_CHEMOSTAT,
    page="Results, 'Rapid physiological and transcriptional response'",
    note="every chemostat pulse was added to an ammonium-limited chemostat at 0.12 /h",
)
BATCH_PULSE = _sv(
    "glutamine pulse into a proline batch culture",
    Q_BATCH_PULSE,
    page="Results, 'Accelerated degradation of mRNAs'",
)
DATA_AVAILABILITY = _sv(GEO_SERIES, Q_DATA, page="Materials and Methods, 'Data'")
GEO_MEDIUM = _geo_sv(
    "800 uM nitrogen; CaCl2-2H2O 1 g/L, NaCl 1 g/L, MgSO4-7H2O 5 g/L, KH2PO4 10 g/L, "
    "glucose 2%, trace metals, vitamins",
    Q_GEO_MEDIUM,
    _STEADY_MATRIX,
    note="!Sample_treatment_protocol_ch1, identical on all 102 samples",
)
GEO_GROWTH = _geo_sv(
    "aerobic, 30 C, stirred at 400 rpm",
    Q_GEO_GROWTH,
    _STEADY_MATRIX,
    note="!Sample_growth_protocol_ch1, identical on all 102 samples (the six batch "
    "samples carry the same chemostat sentence)",
)
GEO_PROCESSING = _geo_sv(
    "Agilent Feature Extractor intensities, linear-loess normalized between Cy5 and Cy3",
    Q_GEO_PROCESSING,
    _STEADY_MATRIX,
    note="!Sample_data_processing; 'Exractor' is the release's spelling",
)
GEO_REFERENCE_SOURCE = _geo_sv(
    "channel 2 (Cy3) of the 96 chemostat arrays",
    Q_GEO_REFERENCE_SOURCE,
    _STEADY_MATRIX,
    note="!Sample_source_name_ch2",
)
GEO_BATCH_REFERENCE_SOURCE = _geo_sv(
    "channel 2 (Cy3) of the six batch arrays",
    Q_GEO_BATCH_REFERENCE_SOURCE,
    _BATCH_MATRIX,
    note="!Sample_source_name_ch2; the series-wide VALUE definition names the "
    "ammonium-limited chemostat for these six too, a contradiction inside the release",
)
GEO_VALUE = _geo_sv(
    "log2(Cy5/Cy3), sample over reference",
    Q_GEO_VALUE,
    SOFT,
    note="the VALUE column definition of every one of the 102 sample tables",
)

SOURCED_VALUES: tuple[SourcedValue, ...] = (
    STRAIN,
    BASE_MEDIUM,
    BATCH_CULTURE,
    CHEMOSTAT_CULTURE,
    COMMON_REFERENCE,
    PULSED_CHEMOSTAT,
    BATCH_PULSE,
    DATA_AVAILABILITY,
    GEO_MEDIUM,
    GEO_GROWTH,
    GEO_PROCESSING,
    GEO_REFERENCE_SOURCE,
    GEO_BATCH_REFERENCE_SOURCE,
    GEO_VALUE,
)

MEASUREMENT_TYPE = (
    "agilent_feature_extraction_linear_loess_normalized_log2_ratio_cy5_over_cy3"
)

N_REPLICATES_GAP = ProvenanceGap(
    field="n_replicates",
    reason=ProvenanceGapReason.not_reported_by_primary,
    note="GEO GSE57293 releases one value per probe per array; neither the paper nor "
    "the GEO protocols state how many array features stand behind it",
)


# --------------------------------------------------------------------------- #
# Release readers
# --------------------------------------------------------------------------- #
class ReleaseShapeError(ValueError):
    """The pinned release does not have the shape this loader was written against."""


class MatrixSample(BaseModel):
    """One array of a series matrix: its released metadata and its value column."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    gsm: str
    title: str
    platform: str
    characteristics_ch1: tuple[str, ...]
    source_name_ch2: str
    characteristics_ch2: tuple[str, ...]
    values: dict[str, float]


def read_series_matrix(path: str | Path) -> list[MatrixSample]:
    """Every sample of one GEO series matrix, in the file's column order.

    A value is read with ``float``: the release carries no null, and an unparsable
    cell raises instead of becoming a missing key.
    """
    meta: dict[str, list[list[str]]] = {}
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        lines = handle.read().split("\n")
    begin = lines.index("!series_matrix_table_begin")
    end = lines.index("!series_matrix_table_end")
    for line in lines[:begin]:
        if line.startswith("!Sample_"):
            key, *cells = line.split("\t")
            meta.setdefault(key, []).append([cell.strip('"') for cell in cells])
    gsms = [cell.strip('"') for cell in lines[begin + 1].split("\t")[1:]]
    if gsms != meta["!Sample_geo_accession"][0]:
        raise ReleaseShapeError(f"{path}: table header is not the sample accessions")
    columns: list[dict[str, float]] = [{} for _ in gsms]
    for line in lines[begin + 2 : end]:
        probe, *cells = line.split("\t")
        if len(cells) != len(gsms):
            raise ReleaseShapeError(f"{path}: row {probe} is not {len(gsms)} wide")
        for column, cell in zip(columns, cells, strict=True):
            column[probe.strip('"')] = float(cell)
    return [
        MatrixSample(
            gsm=gsm,
            title=meta["!Sample_title"][0][i],
            platform=meta["!Sample_platform_id"][0][i],
            characteristics_ch1=tuple(
                row[i] for row in meta["!Sample_characteristics_ch1"]
            ),
            source_name_ch2=meta["!Sample_source_name_ch2"][0][i],
            characteristics_ch2=tuple(
                row[i] for row in meta["!Sample_characteristics_ch2"]
            ),
            values=columns[i],
        )
        for i, gsm in enumerate(gsms)
    ]


class Platform(BaseModel):
    """One GEO platform of the family SOFT file: its title and its table, verbatim."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    accession: str
    title: str
    header: tuple[str, ...]
    rows: tuple[tuple[str, ...], ...]

    @property
    def ids(self) -> frozenset[str]:
        """The platform's ID column."""
        return frozenset(row[0] for row in self.rows)


class SoftRelease(BaseModel):
    """What the loader reads from the family SOFT file."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    platforms: dict[str, Platform]
    value_definitions: tuple[str, ...]


def read_soft(path: str | Path) -> SoftRelease:
    """The platform tables and the distinct ``#VALUE`` definitions of the samples."""
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        lines = handle.read().split("\n")
    platforms: dict[str, Platform] = {}
    definitions: list[str] = []
    accession = ""
    title = ""
    i = 0
    while i < len(lines):
        line = lines[i]
        if line.startswith("^PLATFORM = "):
            accession = line.removeprefix("^PLATFORM = ")
        elif line.startswith("!Platform_title = "):
            title = line.removeprefix("!Platform_title = ")
        elif line == "!platform_table_begin":
            end = lines.index("!platform_table_end", i)
            platforms[accession] = Platform(
                accession=accession,
                title=title,
                header=tuple(lines[i + 1].split("\t")),
                rows=tuple(tuple(row.split("\t")) for row in lines[i + 2 : end]),
            )
            i = end
        elif line.startswith("#VALUE = ") and line not in definitions:
            definitions.append(line)
        i += 1
    return SoftRelease(platforms=platforms, value_definitions=tuple(definitions))


# --------------------------------------------------------------------------- #
# Conditions, read from the released sample title
# --------------------------------------------------------------------------- #
ConditionKind = Literal["steady_state", "chemostat_pulse", "batch_pulse"]

#: Title token of a nitrogen source -> the compound table's name for it. The release
#: writes the amino acids without a stereo descriptor; the L-form is recorded.
NITROGEN_COMPOUND: dict[str, str] = {
    "Allantoin": "allantoin",
    "Arginine": "L-arginine",
    "Proline": "L-proline",
    "Glutamine": "L-glutamine",
    "Gln": "L-glutamine",
    "Urea": "urea",
    "Glutamate": "L-glutamic acid",
    "Ammonium": "ammonium sulfate",
}

_STEADY = re.compile(
    r"^(Allantoin|Arginine|Proline|Glutamine|Urea|Glutamate) D=(\d+(?:\.\d+)?)$"
)
_PULSE = re.compile(r"^(\d+)uM (Glutamine|Proline) Pulse t= ?(\d+) ?(min|seconds)$")
_MIXED_PULSE = re.compile(
    r"^(\d+)uM (Glutamine), (\d+)uM (Proline) Pulse t=(\d+) ?(min)$"
)
_BATCH_PULSE = re.compile(r"^Batch (\d+)uM (Gln) pulse t=(\d+) (min)$")
_SECONDS_PER_UNIT = {"min": 60.0, "seconds": 1.0}


class Pulse(BaseModel):
    """One pulsed compound: the title's token and micromolar concentration."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    token: str
    micromolar: float


class Condition(BaseModel):
    """The culture one sample title states."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    kind: ConditionKind
    nitrogen_source: str
    dilution_rate_per_hour: float | None
    pulses: tuple[Pulse, ...]
    seconds: float | None


def parse_title(title: str) -> Condition:
    """The condition a released sample title states; an unread title raises."""
    if m := _STEADY.match(title):
        return Condition(
            kind="steady_state",
            nitrogen_source=m[1],
            dilution_rate_per_hour=float(m[2]),
            pulses=(),
            seconds=None,
        )
    if m := _PULSE.match(title):
        return Condition(
            kind="chemostat_pulse",
            nitrogen_source=PULSED_CHEMOSTAT_SOURCE,
            dilution_rate_per_hour=REFERENCE_DILUTION_RATE,
            pulses=(Pulse(token=m[2], micromolar=float(m[1])),),
            seconds=float(m[3]) * _SECONDS_PER_UNIT[m[4]],
        )
    if m := _MIXED_PULSE.match(title):
        return Condition(
            kind="chemostat_pulse",
            nitrogen_source=PULSED_CHEMOSTAT_SOURCE,
            dilution_rate_per_hour=REFERENCE_DILUTION_RATE,
            pulses=(
                Pulse(token=m[2], micromolar=float(m[1])),
                Pulse(token=m[4], micromolar=float(m[3])),
            ),
            seconds=float(m[5]) * _SECONDS_PER_UNIT[m[6]],
        )
    if m := _BATCH_PULSE.match(title):
        return Condition(
            kind="batch_pulse",
            nitrogen_source=BATCH_SOURCE,
            dilution_rate_per_hour=None,
            pulses=(Pulse(token=m[2], micromolar=float(m[1])),),
            seconds=float(m[3]) * _SECONDS_PER_UNIT[m[4]],
        )
    raise ReleaseShapeError(f"sample title not understood: {title!r}")


_CHARACTERISTIC_PREFIX = "nutrient limitation or pulse: "


def title_limitation(title: str) -> str:
    """The title with its dilution rate or time removed, in the characteristic's form.

    ``Allantoin D=0.06`` -> ``Allantoin``; ``20uM Glutamine, 40uM Proline Pulse t=0
    min`` -> ``20uM Glutamine + 40uM Proline``; ``Batch 400uM Gln pulse t=1 min`` ->
    ``Batch 400uM Gln``.
    """
    stem = re.split(r" D=| [Pp]ulse t", title, maxsplit=1)[0]
    return stem.replace(", ", " + ")


def characteristic_disagrees(sample: MatrixSample) -> bool:
    """True when the GEO nutrient characteristic is not the one the title states."""
    stated = [
        c.removeprefix(_CHARACTERISTIC_PREFIX)
        for c in sample.characteristics_ch1
        if c.startswith(_CHARACTERISTIC_PREFIX)
    ]
    return stated != [title_limitation(sample.title)]


# --------------------------------------------------------------------------- #
# Schema objects
# --------------------------------------------------------------------------- #
_GL = ConcentrationUnit.g_per_l


def _salt(name: str, grams_per_liter: float) -> MediaComponent:
    return MediaComponent(
        compound=resolved_compound(name),
        role=MediaComponentRole.bulk_salt,
        concentration=Concentration(value=grams_per_liter, unit=_GL),
        provenance=[GEO_MEDIUM],
    )


def nitrogen_medium(source: str) -> Media:
    """The nitrogen-limited medium on one nitrogen source, as GEO states the recipe."""
    return Media(
        name=f"nitrogen-limited minimal medium, {source.lower()} at 800 uM nitrogen "
        "(Airoldi 2016), liquid",
        state="liquid",
        is_synthetic=True,
        components=[
            MediaComponent(
                compound=resolved_compound(NITROGEN_COMPOUND[source]),
                role=MediaComponentRole.nitrogen_source,
                concentration=None,
                provenance=[GEO_MEDIUM],
                note="the growth-limiting nutrient and sole nitrogen source, stated on "
                "a nitrogen basis (800 uM nitrogen whatever the molecular form); the "
                "compound's own molarity is not stated and is not derived here",
            ),
            MediaComponent(
                compound=resolved_compound("D-glucose"),
                role=MediaComponentRole.carbon_source,
                concentration=Concentration(value=2.0, unit=ConcentrationUnit.percent),
                provenance=[GEO_MEDIUM],
                note="the release writes '2% glucose' with no w/v or v/v basis",
            ),
            _salt("calcium chloride dihydrate", 1.0),
            _salt("sodium chloride", 1.0),
            _salt("magnesium sulfate heptahydrate", 5.0),
            _salt("potassium dihydrogen phosphate", 10.0),
            MediaComponent(
                compound=Compound(name="trace metals and vitamins (Airoldi 2016)"),
                role=MediaComponentRole.other,
                definition=ComponentDefinition.composition_deferred,
                provenance=[GEO_MEDIUM, BASE_MEDIUM],
                defers_to=[BRAUER2008, BOER2010],
                note="named without a composition; the paper defers the base medium "
                "to Brauer 2008 and Boer 2010, whose mirrored text lists neither the "
                "trace metals nor the vitamins",
            ),
        ],
        provenance=[GEO_MEDIUM, BASE_MEDIUM],
    )


def chemostat_format(kind: ConditionKind) -> CultureFormat:
    """The Sixfors chemostat: 300 ml, stirred at 400 rpm."""
    return CultureFormat(
        vessel="Sixfors bioreactor (Infors) chemostat",
        working_volume_ul=CHEMOSTAT_VOLUME_UL,
        shaking_rpm=STIR_RPM,
        endpoint=None if kind == "steady_state" else EndpointRule.fixed_duration,
        provenance=[CHEMOSTAT_CULTURE, GEO_GROWTH],
    )


def batch_format(*, pulsed: bool) -> CultureFormat:
    """The 100 ml batch culture in a shaking incubator; no shaking speed is stated."""
    return CultureFormat(
        vessel="100-ml batch culture, shaking incubator",
        working_volume_ul=BATCH_VOLUME_UL,
        shaking_rpm=None,
        endpoint=EndpointRule.fixed_duration if pulsed else None,
        provenance=[BATCH_CULTURE],
    )


def pulse_perturbation(pulse: Pulse) -> SmallMoleculePerturbation:
    """One pulsed nitrogen compound at the titled micromolar concentration."""
    return SmallMoleculePerturbation(
        compound=resolved_compound(NITROGEN_COMPOUND[pulse.token]),
        concentration=Concentration(
            value=pulse.micromolar, unit=ConcentrationUnit.micromolar
        ),
        provenance_gaps=[
            ProvenanceGap(
                field="solvent",
                reason=ProvenanceGapReason.not_reported_by_primary,
                note="the Methods add the compounds 'from 100 mM stock' and name no "
                "solvent",
            )
        ],
    )


def environment(condition: Condition) -> CultureEnvironment:
    """The culture a sample title states."""
    batch = condition.kind == "batch_pulse"
    return CultureEnvironment(
        media=nitrogen_medium(condition.nitrogen_source),
        temperature=Temperature(value=TEMPERATURE_C),
        perturbations=[pulse_perturbation(pulse) for pulse in condition.pulses],
        duration_hours=(
            None if condition.seconds is None else condition.seconds / 3600.0
        ),
        dilution_rate_per_hour=condition.dilution_rate_per_hour,
        culture_format=(
            batch_format(pulsed=True) if batch else chemostat_format(condition.kind)
        ),
    )


def reference_environment(sample: MatrixSample) -> CultureEnvironment:
    """The Cy3 culture as the sample's GEO channel 2 names it."""
    if sample.source_name_ch2 == Q_GEO_REFERENCE_SOURCE:
        return CultureEnvironment(
            media=nitrogen_medium(PULSED_CHEMOSTAT_SOURCE),
            temperature=Temperature(value=TEMPERATURE_C),
            dilution_rate_per_hour=REFERENCE_DILUTION_RATE,
            culture_format=chemostat_format("steady_state"),
        )
    if sample.source_name_ch2 == Q_GEO_BATCH_REFERENCE_SOURCE:
        return CultureEnvironment(
            media=nitrogen_medium(BATCH_SOURCE),
            temperature=Temperature(value=TEMPERATURE_C),
            culture_format=batch_format(pulsed=False),
        )
    raise ReleaseShapeError(
        f"{sample.gsm}: unknown reference channel {sample.source_name_ch2!r}"
    )


def reference_basis(sample: MatrixSample) -> str:
    """The denominator in the release's own terms: channel 2 of the sample."""
    return (
        f"{sample.source_name_ch2} (GEO channel 2, Cy3; "
        f"{'; '.join(sample.characteristics_ch2)})"
    )


def array_platform(platform: Platform) -> str:
    """The array as GEO names it."""
    return f"GEO {platform.accession}: {platform.title}"


def phenotype(
    sample: MatrixSample, platform: Platform, *, reference: bool = False
) -> MicroarrayExpressionRatioPhenotype:
    """The released log2(Cy5/Cy3) per ``ID_REF``; the reference is the neutral 0."""
    return MicroarrayExpressionRatioPhenotype(
        expression_log2_ratio=(
            dict.fromkeys(sample.values, 0.0) if reference else dict(sample.values)
        ),
        measurement_type=MEASUREMENT_TYPE,
        reference_basis=reference_basis(sample),
        array_platform=array_platform(platform),
        n_replicates=None,
        provenance_gaps=[N_REPLICATES_GAP],
    )


def fy4_background() -> EukaryoticStrainBackground:
    """FY4: the prototrophic MATa haploid isogenic to S288C."""
    return EukaryoticStrainBackground(
        name=STRAIN.value,
        reference_strain="S288C",
        assembly_set=SGD_S288C_R64,
        genotype_statement="MATa",
        mating_type=MatingType.a,
        ploidy="haploid",
        alleles=[],
        provenance=[STRAIN],
    )


def genome_reference() -> StrainReferenceGenome:
    """FY4 on the S288C R64 coordinate system."""
    return StrainReferenceGenome(
        species="Saccharomyces cerevisiae",
        strain=STRAIN.value,
        ploidy="haploid",
        background=fy4_background(),
        assembly_set=SGD_S288C_R64,
        assembly_accession=SGD_S288C_R64_GENBANK_ACCESSION,
    )


def publication() -> Publication:
    """The primary paper."""
    return Publication(doi=DOI, doi_url=f"https://doi.org/{DOI}", title=TITLE)


# --------------------------------------------------------------------------- #
# Raw mirror
# --------------------------------------------------------------------------- #
def _data_root() -> str:
    """``DATA_ROOT`` from the environment (the mirror and the build tree live there)."""
    return os.environ["DATA_ROOT"]


def raw_mirror_dir(data_root: str | None = None) -> Path:
    """``$DATA_ROOT/torchcell-raw/airoldiSteadystateDynamicGene2016``."""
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


# --------------------------------------------------------------------------- #
# Dataset
# --------------------------------------------------------------------------- #
@register_dataset
class MicroarrayRatioAiroldi2016Dataset(ExperimentDataset):
    """Airoldi 2016 nitrogen transcriptomes as released: one record per array."""

    organism = Organism.scerevisiae
    #: every culture is the unperturbed wild type, so the gene set is empty by design
    has_gene_perturbations = False

    def __init__(
        self,
        root: str = DATASET_ROOT,
        io_workers: int = 0,
        transform: Callable[..., Any] | None = None,
        pre_transform: Callable[..., Any] | None = None,
        **kwargs: Any,
    ) -> None:
        """Initialize the dataset; it keys every value by its released ID, so it
        reads no genome.
        """
        super().__init__(root, io_workers, transform, pre_transform, **kwargs)

    @property
    def experiment_class(self) -> type[Experiment]:
        """Experiment schema class produced by this dataset."""
        return MicroarrayExpressionRatioExperiment

    @property
    def reference_class(self) -> type[ExperimentReference]:
        """Experiment-reference schema class produced by this dataset."""
        return MicroarrayExpressionRatioExperimentReference

    @property
    def raw_file_names(self) -> list[str]:
        """The four series matrices and the family SOFT file."""
        return [raw.name for raw in RAW_FILES]

    def download(self) -> None:
        """Link the mirror files into ``raw/`` after verifying their sha256 pins."""
        data_root = _data_root()
        manifest = load_manifest(data_root)
        os.makedirs(self.raw_dir, exist_ok=True)
        for raw in RAW_FILES:
            check_manifest_pin(
                raw.relpath, manifest_sha256(manifest, raw.relpath), raw.sha256
            )
            src = raw_mirror_dir(data_root) / raw.relpath
            if not src.exists():
                raise RuntimeError(f"required raw artifact missing from mirror: {src}")
            link_verified(src, osp.join(self.raw_dir, raw.name), raw.sha256)

    @post_process
    def process(self) -> None:
        """Build one record per released array; write the LMDB and the ledgers."""
        verify_raw_files(self.raw_dir, {raw.name: raw.sha256 for raw in RAW_FILES})
        soft = read_soft(osp.join(self.raw_dir, SOFT.name))
        samples: list[MatrixSample] = []
        for accession, raw in MATRICES.items():
            of_platform = read_series_matrix(osp.join(self.raw_dir, raw.name))
            self._check_platform(accession, of_platform, soft)
            samples.extend(of_platform)
        if len(samples) != N_ARRAYS:
            raise ReleaseShapeError(f"{len(samples)} arrays released, not {N_ARRAYS}")

        genome = genome_reference()
        paper = publication()
        os.makedirs(self.preprocess_dir, exist_ok=True)
        os.makedirs(self.processed_dir, exist_ok=True)
        env, interned_env = self._open_write_lmdb(osp.join(self.processed_dir, "lmdb"))
        idx = 0
        with env.begin(write=True) as txn, interned_env.begin(write=True) as itxn:
            for sample in tqdm(samples, desc="airoldi2016"):
                platform = soft.platforms[sample.platform]
                experiment = MicroarrayExpressionRatioExperiment(
                    dataset_name=self.name,
                    genotype=Genotype(perturbations=[]),
                    environment=environment(parse_title(sample.title)),
                    phenotype=phenotype(sample, platform),
                )
                reference = MicroarrayExpressionRatioExperimentReference(
                    dataset_name=self.name,
                    genome_reference=genome,
                    environment_reference=reference_environment(sample),
                    phenotype_reference=phenotype(sample, platform, reference=True),
                )
                txn.put(
                    f"{idx}".encode(),
                    self._intern_record(experiment, reference, paper, itxn),
                )
                idx += 1
        env.close()
        interned_env.close()
        self._write_ledgers(soft, samples, idx)

    @staticmethod
    def _check_platform(
        accession: str, samples: list[MatrixSample], soft: SoftRelease
    ) -> None:
        """One matrix is its platform's arrays, each keyed by IDs of that platform."""
        if len(samples) != ARRAYS_BY_PLATFORM[accession]:
            raise ReleaseShapeError(
                f"{accession}: {len(samples)} arrays, not "
                f"{ARRAYS_BY_PLATFORM[accession]}"
            )
        ids = soft.platforms[accession].ids
        for sample in samples:
            if sample.platform != accession:
                raise ReleaseShapeError(f"{sample.gsm} is on {sample.platform}")
            if len(sample.values) != N_IDS_PER_ARRAY:
                raise ReleaseShapeError(
                    f"{sample.gsm}: {len(sample.values)} values, not {N_IDS_PER_ARRAY}"
                )
            if not ids.issuperset(sample.values):
                raise ReleaseShapeError(
                    f"{sample.gsm}: an ID_REF is not in the {accession} table"
                )

    def _write_ledgers(
        self, soft: SoftRelease, samples: list[MatrixSample], stored: int
    ) -> None:
        """Write the count accounting, the sample table and the platform tables."""
        for accession, platform in soft.platforms.items():
            table = ["\t".join(platform.header)]
            table.extend("\t".join(row) for row in platform.rows)
            Path(self.preprocess_dir, f"platform_{accession}.tsv").write_text(
                "\n".join(table) + "\n", encoding="utf-8"
            )
        accounting = {
            "citation_key": CITATION_KEY,
            "geo_series": GEO_SERIES,
            "arrays_released": len(samples),
            "values_released": sum(len(s.values) for s in samples),
            "records_stored": stored,
            "arrays_not_stored": len(samples) - stored,
            "arrays_by_platform": {
                accession: sum(s.platform == accession for s in samples)
                for accession in MATRICES
            },
            "arrays_by_kind": {
                kind: sum(parse_title(s.title).kind == kind for s in samples)
                for kind in ("steady_state", "chemostat_pulse", "batch_pulse")
            },
            "value_definitions": list(soft.value_definitions),
            "title_characteristic_disagreements": [
                {
                    "gsm": s.gsm,
                    "title": s.title,
                    "characteristics_ch1": list(s.characteristics_ch1),
                }
                for s in samples
                if characteristic_disagrees(s)
            ],
            "samples": [
                {
                    "gsm": s.gsm,
                    "title": s.title,
                    "platform": s.platform,
                    "reference": s.source_name_ch2,
                    **parse_title(s.title).model_dump(mode="json"),
                }
                for s in samples
            ],
        }
        Path(self.preprocess_dir, "release_accounting.json").write_text(
            json.dumps(accounting, indent=2) + "\n", encoding="utf-8"
        )
        log.info(
            "airoldi2016: %d arrays released, %d records stored", len(samples), stored
        )

    def preprocess_raw(self, df: Any, preprocess: dict[str, Any] | None = None) -> Any:
        """Preprocessing is handled inside process() for this dataset."""
        return df

    def create_experiment(self) -> None:
        """Experiment construction is handled inline in process() for this dataset."""
        raise NotImplementedError


# --------------------------------------------------------------------------- #
# Verification
# --------------------------------------------------------------------------- #
VERIFICATION_PROVENANCE = Provenance(
    source_uri=f"https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc={GEO_SERIES}",
    citation_key=CITATION_KEY,
    method=(
        f"{GEO_SERIES} series matrices ({', '.join(MATRICES)}): the released "
        "log2(Cy5/Cy3) per platform ID, one record per array"
    ),
    page="Mol Biol Cell 27:1383, Materials and Methods",
)


def sourced_value_text(sv: SourcedValue, data_root: str | Path) -> str:
    """The text of the pinned file a quote was taken from, after its sha256 check.

    The paper quotes sit in the OCR markdown of the literature mirror; the GEO quotes
    sit in a gzip file of the raw mirror, so they are read through ``gzip``.
    """
    uri = sv.provenance.source_uri
    in_raw_mirror = uri.startswith(RAW_DIR_REL)
    path = Path(data_root, uri) if in_raw_mirror else Path(data_root, LIBRARY_REL, uri)
    actual = sha256_file(path)
    if actual != sv.provenance.sha256:
        raise ValueError(f"{path}: sha256 {actual}, pinned {sv.provenance.sha256}")
    if in_raw_mirror:
        with gzip.open(path, "rt", encoding="utf-8") as handle:
            return handle.read()
    return path.read_text(encoding="utf-8")


def _l3_provenance_audit(data_root: str | Path) -> LevelResult:
    """L3: every sourced quote is still verbatim in its sha256-pinned mirror file."""
    missing = [
        str(sv.value)
        for sv in SOURCED_VALUES
        if sv.quote not in sourced_value_text(sv, data_root)
    ]
    return LevelResult(
        level=Level.L3,
        name="sourced_value_audit",
        passed=not missing,
        message=(
            f"{len(SOURCED_VALUES)} sourced values backed by verbatim quotes"
            if not missing
            else f"{len(missing)}/{len(SOURCED_VALUES)} quotes not in their file"
        ),
        details={"n_sourced": len(SOURCED_VALUES), "failed": missing},
    )


def verify_build(dataset_root: str, data_root: str | None = None) -> VerificationReport:
    """L0-L3 for a built store, re-reading the released bytes from the raw mirror.

    The family gate (:mod:`torchcell.verification.expression_ratio`), then the exact
    comparison of the stored value columns with the four pinned series matrices and
    the sourced-quote audit. No genome is read, and no second source measured these
    cultures, so the report carries no L4 row.
    """
    from torchcell.verification.expression_ratio import (
        l2_released_ratio_fidelity,
        verify_expression_ratio_dataset,
    )
    from torchcell.verification.runners import load_records

    data_root = data_root or _data_root()
    records = load_records(dataset_root)
    report = verify_expression_ratio_dataset(
        records,
        dataset_name="microarray_ratio_airoldi2016",
        provenance=VERIFICATION_PROVENANCE,
        expected_count=N_ARRAYS,
    )
    mirror = raw_mirror_dir(data_root)
    released: list[dict[str, float]] = []
    for raw in MATRICES.values():
        path = mirror / raw.relpath
        actual = sha256_file(path)
        if actual != raw.sha256:
            raise ValueError(f"{path}: sha256 {actual}, pinned {raw.sha256}")
        released.extend(sample.values for sample in read_series_matrix(path))
    report.add(l2_released_ratio_fidelity(records, released))
    report.add(_l3_provenance_audit(data_root))
    return report


def main() -> None:
    """Build the dataset and print its first record and its count accounting."""
    from dotenv import load_dotenv

    load_dotenv()
    root = osp.join(os.environ["DATA_ROOT"], DATASET_ROOT)
    dataset = MicroarrayRatioAiroldi2016Dataset(root=root)
    print(f"len = {len(dataset)}")
    print(dataset[0])
    accounting = json.loads(
        Path(root, "preprocess", "release_accounting.json").read_text()
    )
    print({k: v for k, v in accounting.items() if k != "samples"})


if __name__ == "__main__":
    main()
