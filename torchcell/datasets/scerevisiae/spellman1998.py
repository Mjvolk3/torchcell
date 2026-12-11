# torchcell/datasets/scerevisiae/spellman1998
# [[torchcell.datasets.scerevisiae.spellman1998]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/datasets/scerevisiae/spellman1998
# Test file: tests/torchcell/datasets/scerevisiae/test_spellman1998.py
"""Spellman 1998: the yeast cell-cycle transcriptome on two-color spotted arrays.

Spellman et al. 1998 (Mol Biol Cell 9:3273, doi:10.1091/mbc.9.12.3273; citation key
``spellmanComprehensiveIdentificationCell1998``) synchronized cultures three ways (a
pheromone block and release, centrifugal elutriation, and release from a ``cdc15-2``
arrest), sampled each through the cell cycle and hybridized every sample (Cy5) against
an asynchronous control (Cy3) on spotted ORF arrays. A fourth series induces the
cyclins Cln3p and Clb2p in arrested cells.

RELEASE. The Stanford Microarray Database deposit in GEO, four series, 60 arrays:

- ``GSE22_family.soft.gz``: alpha-factor block-release, 18 arrays (GPL59, GPL60)
- ``GSE23_family.soft.gz``: cdc15 block-release, 25 arrays (GPL62)
- ``GSE24_family.soft.gz``: elutriation time course, 14 arrays (GPL59)
- ``GSE25_family.soft.gz``: cyclin overexpression, 3 arrays (GPL61)

Each sample table carries one row per printed spot (7,680, 8,832 or 7,744) with the
ScanAlyze columns; ``VALUE`` is the normalized log2(channel 2 / channel 1) with the
submitter's flagged spots removed ("same as UNF_VALUE but with flagged values
removed"), and the paper states the removal ("Spots of poor quality (as assayed by
visual inspection) were removed from further consideration"). Three tables (GSM852,
GSM853, GSM1110) carry no ``UNF_VALUE`` column and define ``VALUE`` as the ratio
itself; ``measurement_type`` names which definition an array's table states.

RECORD. One ``MicroarrayExpressionRatioExperiment`` per array. 57 of the 60 released
arrays are stored: the three synchronization time courses. The three arrays of the
cyclin series are held out, each with its count and reason in
``preprocess/release_accounting.json``:

- GSM899 and GSM1111 (CLN3 induction): strain #31 (DBY8725), whose strain background
  neither the paper nor a mirrored source states (candidate gate ruling, 2026-12-11).
- GSM1110 (CLB2 induction): the release does not state what its reference channel is.
  Its own title reads "CLB2 induction 40minutes (possible against CLB5 0min)", and no
  CLB5 sample belongs to any experiment the paper describes.

KEYS (the data is the data). ``expression_log2_ratio`` is keyed by the released
``ID_REF`` verbatim, the platform's "unique spot identifier". A spot is not renamed
to an ORF at load time: an ORF is printed up to five times on one array and the
control spots (genomic DNA, 3XSSC, empty) carry no ORF, so one value per ORF would
mean averaging or dropping released spots. The four platform tables are written
verbatim to ``preprocess/platform_<GPL>.tsv`` for that downstream step. A spot whose
``VALUE`` the release left empty is not a key. Every key is one spot on one array, so
``n_replicates`` is 1 for every key.

WHAT IS NOT STORED. The other ScanAlyze columns of each spot (channel intensities,
backgrounds, pixel correlation, the flag, the spot's pixel box) and ``UNF_VALUE``,
the ratio before the flagged spots were removed. The accounting counts, per array,
the flagged spots and the ``UNF_VALUE`` entries that have no ``VALUE``.

GENOTYPE AND REFERENCE GENOME.

- alpha factor: DBY8724 (``MATa GAL2 ura3 bar1::URA3``), an S288C-background strain;
  ``bar1::URA3`` is a ``MarkerDeletionPerturbation`` and the strain's own genotype
  string is kept on its ``StrainReferenceGenome`` background.
- elutriation: DBY7286 (``MATa GAL2 ura3``), S288C background, no designed edit.
- cdc15: ``W303a cdc15-2ts`` (DBY8728), a ``NamedAllelePerturbation`` of CDC15. The
  W303 assembly in the genomes tier is not a schema ``AssemblySet`` member, so these
  records carry a plain ``ReferenceGenome`` named ``W303a`` pinned to the S288C
  release the array's ORF names are written in (the served Xiao 2014 form).

ENVIRONMENT. The culture at the moment of sampling: YEP with the series' carbon
source, the stated temperature, and ``duration_hours`` as the time since release that
the released sample title states (cdc15: minutes after the shift to 23 C;
elutriation: hours after collection). The synchronization itself (the pheromone
block, the 37 C hold, the elutriation) happened before time zero and has no field on
``Environment``; it is named in ``reference_basis`` and in the accounting. The
alpha-factor titles carry a sample number (``sample013`` to ``sample030``) and no
time, and no source maps the numbers to minutes, so ``duration_hours`` is a typed gap
there; the paper states no temperature for that culture either (a typed gap).

REFERENCE CHANNEL. Cy5 is the sample and Cy3 the control in every series ("using Cy3
... for all controls and Cy5 ... for all experimental samples"), and ``VALUE`` is
log2(channel 2 / channel 1) with channel 1 the control, so the stored orientation is
log2(sample / reference). The reference record carries the neutral 0 for every key.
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
from torchcell.datamodels.media import YP, YPD_LIQUID, restated
from torchcell.datamodels.schema import (
    Concentration,
    ConcentrationUnit,
    Environment,
    EnvironmentPhysicalPerturbation,
    EukaryoticStrainBackground,
    Experiment,
    ExperimentReference,
    Genotype,
    MarkerDeletionPerturbation,
    MatingType,
    Media,
    MediaComponent,
    MediaComponentRole,
    MicroarrayExpressionRatioExperiment,
    MicroarrayExpressionRatioExperimentReference,
    MicroarrayExpressionRatioPhenotype,
    NamedAllelePerturbation,
    PhysicalFactor,
    Publication,
    ReferenceGenome,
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
CITATION_KEY = "spellmanComprehensiveIdentificationCell1998"
DOI = "10.1091/mbc.9.12.3273"
TITLE = (
    "Comprehensive Identification of Cell Cycle-regulated Genes of the Yeast "
    "Saccharomyces cerevisiae by Microarray Hybridization"
)
RAW_DIR_REL = f"torchcell-raw/{CITATION_KEY}"
LIBRARY_ROOT_REL = "torchcell-library"
DATASET_ROOT = "data/torchcell/microarray_ratio_spellman1998"
DATASET_NAME = "microarray_ratio_spellman1998"
SPECIES = "Saccharomyces cerevisiae"
SOFT_ENCODING = "latin-1"

PAPER_MD = "paper.md"
PAPER_MD_SHA256 = "53d95092e97ccfb0adaf3559796350a34c8f435bada18de7a425aa1b317c9af4"

#: Hose et al. 2015 (eLife 4:e05462), the mirrored paper that places DBY7286 on S288C.
HOSE2015 = "hoseDosageCompensationCan2015"
HOSE2015_SHA256 = "5efe8123623127705bc04c4311fae712e93d27083c41524cf557f3232e357e54"

SeriesKey = Literal["alpha_factor", "cdc15", "elutriation", "cyclin"]
StrainKey = Literal["DBY8724", "DBY7286", "cdc15-2"]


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


def _family(series: int, sha256: str) -> RawFile:
    name = f"GSE{series}_family.soft.gz"
    return RawFile(
        relpath=f"data/{name}",
        role=ROLE_RAW_DATA,
        sha256=sha256,
        source_url=f"https://ftp.ncbi.nlm.nih.gov/geo/series/GSEnnn/GSE{series}/soft/"
        f"{name}",
    )


#: The four GEO family SOFT files, by series, pinned to the raw mirror's bytes.
SERIES_FILES: dict[SeriesKey, RawFile] = {
    "alpha_factor": _family(
        22, "1370cf3f8380da08a534415e02172850a74125669dfaf4a544e69468f46c8faf"
    ),
    "cdc15": _family(
        23, "5d62ec5b1d64baf57094f8f0cfa881c54f611ce4e2b70e9a87e2d9c4141af9ce"
    ),
    "elutriation": _family(
        24, "81502be90de70c56953cb13b37e0d1c981f1b5616e8c42aabc3e36b91887aa9e"
    ),
    "cyclin": _family(
        25, "e47aa6287569cd93dece7e44f529928e127c1f35011e2a278d72b89028ac5567"
    ),
}
RAW_FILES: tuple[RawFile, ...] = tuple(SERIES_FILES.values())

#: Release shape, counted from the pinned files (arrays and non-empty ``VALUE`` cells).
ARRAYS_BY_SERIES: dict[SeriesKey, int] = {
    "alpha_factor": 18,
    "cdc15": 25,
    "elutriation": 14,
    "cyclin": 3,
}
VALUES_BY_SERIES: dict[SeriesKey, int] = {
    "alpha_factor": 129_376,
    "cdc15": 185_096,
    "elutriation": 104_067,
    "cyclin": 22_111,
}
N_ARRAYS = sum(ARRAYS_BY_SERIES.values())
N_VALUES = sum(VALUES_BY_SERIES.values())
N_HELD_OUT = ARRAYS_BY_SERIES["cyclin"]
N_HELD_OUT_VALUES = VALUES_BY_SERIES["cyclin"]
N_STORED = N_ARRAYS - N_HELD_OUT
N_STORED_VALUES = N_VALUES - N_HELD_OUT_VALUES

#: ``VALUE`` as each sample table defines it, and the statistic name stored for it.
#: 57 of the 60 tables define the flag-filtered column; GSM852, GSM853 and GSM1110
#: carry no ``UNF_VALUE`` column and define ``VALUE`` as the unfiltered ratio.
_LOG_RAT2N = "scanalyze_log_rat2n_mean_normalized_log2_ratio"
MEASUREMENT_TYPES: dict[str, str] = {
    "same as UNF_VALUE but with flagged values removed": (
        f"{_LOG_RAT2N}_flagged_values_removed"
    ),
    "aka LOG_RAT2N_MEAN, or log2 of ratio of CH2DN_MEAN and CH1DN_MEAN": _LOG_RAT2N,
}


# --------------------------------------------------------------------------- #
# Verbatim quotes
# --------------------------------------------------------------------------- #
def _sv(
    value: object,
    quote: str,
    *,
    page: str | None = None,
    note: str | None = None,
    uri: str = PAPER_MD,
    sha: str = PAPER_MD_SHA256,
    key: str = CITATION_KEY,
) -> SourcedValue:
    """A SourcedValue pinned to a mirrored artifact (quote + sha256)."""
    return SourcedValue(
        value=value,
        provenance=Provenance(source_uri=uri, citation_key=key, sha256=sha, page=page),
        quote=quote,
        note=note,
    )


def _geo(
    series: SeriesKey, value: object, quote: str, note: str | None = None
) -> SourcedValue:
    """A SourcedValue on a line of one series' family SOFT file in the raw mirror."""
    raw = SERIES_FILES[series]
    return _sv(
        value, quote, uri=f"{RAW_DIR_REL}/{raw.relpath}", sha=raw.sha256, note=note
    )


_T2 = "Table 2"
_MM = "MATERIALS AND METHODS"

STRAIN_DBY8724 = _sv(
    "DBY8724", "| DBY8724 | MATa GAL2 ura3 bar1::URA3 | This study |", page=_T2
)
STRAIN_DBY7286 = _sv("DBY7286", "| DBY7286 | MATa GAL2 ura3 | This study |", page=_T2)
STRAIN_W303A = _sv(
    "W303a",
    "| W303a | MATa ade2-1 trp1-1 leu2-3,112 his3-11, 15 ura3 can1-100 "
    "[psi<sup>1</sup>] | Thomas et al., 1989 |",
    page=_T2,
)
STRAIN_CDC15 = _sv(
    "cdc15-2", "| cdc15-2 | W303a cdc15-2<sup>ts</sup> | Fitch et al., 1992 |", page=_T2
)
STRAIN_31 = _sv(
    "#31",
    "| #31 | MATa leu2 ura3 cln1::HIS3 cln2::TRP1 cdc34-2<sup>ts</sup> ura3-GAL-CLN3 "
    "| Schneider et al., 1996 |",
    page=_T2,
    note="Table 2 states no strain background for #31 (DBY8725)",
)
BACKGROUNDS = _sv(
    "S288C and W303",
    "two different yeast strain backgrounds were used (S288C and W303)",
    page="RESULTS, 'Synchronized Cultures'",
    note="Table 2 labels the W303 strains by name; the two DBY strains of the "
    "synchronization series are the S288C ones. Shapira, Segal and Botstein 2004 (Mol "
    "Biol Cell 15:5659, not mirrored) lists DBY8724 among strains that 'share the "
    "S288C genetic background' (torchcell/candidates/gates.py)",
)
DBY7286_S288C = _sv(
    "S288C",
    "the S288c-derived DBY7286",
    uri=PAPER_MD,
    sha=HOSE2015_SHA256,
    key=HOSE2015,
)
YEP = _sv(
    "YEP + 2% (wt/vol) carbon source",
    "YEP medium (Sherman, 1991) was used in all experiments, supplemented with an "
    "appropriate carbon source. Carbon sources are indicated in the descriptions of "
    "each experiment and were used at a final concentration of 2% (wt/vol) , unless "
    "otherwise noted.",
    page=f"{_MM}, 'Media and Growth Conditions'",
)
ALPHA_PH = _sv(
    5.5,
    "The pH of the YEP for the a factor experiment was adjusted to 5.5 before use.",
    page=f"{_MM}, 'Media and Growth Conditions'",
    note="the OCR text prints the Greek alpha of 'alpha factor' as 'a'",
)
SHAKING = _sv(
    "shaken at 250-300 rpm",
    "Cultures of yeast were shaken at 250 –300 rpm, in a volume no more than 25% of "
    "the vessel maximum at the temperature specified in the description of each "
    "experiment.",
    page=f"{_MM}, 'Media and Growth Conditions'",
)
ALPHA_CULTURE = _sv(
    "YEP glucose",
    "in YEP glucose, an asynchronous sample was taken, and a factor",
    page=f"{_MM}, 'Factor-based Synchronization'",
)
ALPHA_SAMPLING = _sv(
    "every 7 min",
    "Every 7 min, for the next 140 min, 25-ml samples were taken for RNA",
    page=f"{_MM}, 'Factor-based Synchronization'",
    note="21 sampling times are described and 18 arrays are released, titled "
    "sample013 to sample030; no source maps a sample number to a time",
)
ELUTRIATION_CULTURE = _sv(
    "YEP ethanol (2%, vol/vol) at 25 C",
    "Nine liters of yeast strain DBY7286 were grown in YEP ethanol (2%, vol/vol) at "
    "25°C",
    page=f"{_MM}, 'Size-based Synchronization'",
)
ELUTRIATION_SAMPLING = _sv(
    25.0,
    "grown at 25°C. Samples were take every 30 min for the next 6.5 h",
    page=f"{_MM}, 'Size-based Synchronization'",
)
CDC15_CULTURE = _sv(
    "YEP glucose at 23 C, then 37 C for 3.5 h",
    "cells/ml in YEP glucose medium at 23°C. The culture was then shifted to an air "
    "incubator at 37°C and held at that temperature for 3.5 h.",
    page=f"{_MM}, 'Cdc15-based Synchronization'",
)
CDC15_STRAIN = _sv(
    "DBY8728",
    "The cdc15-2 (DBY8728) strain was grown to",
    page=f"{_MM}, 'Cdc15-based Synchronization'",
)
CDC15_RELEASE = _sv(
    23.0,
    "The cells were then released from the cdc15 arrest by shifting the culture to a "
    "23°C water bath. Samples were taken every 10 min for 300 min, starting at the "
    "time of the shift to the 23°C water bath.",
    page=f"{_MM}, 'Cdc15-based Synchronization'",
)
CDC15_CONTROL = _sv(
    23.0,
    "Part of the same original culture was grown at 23°C to",
    page=f"{_MM}, 'Cdc15-based Synchronization'",
    note="the sentence ends 'and cells were harvested for extraction of the control "
    "mRNA.'",
)
CONTROL = _sv(
    "asynchronous culture of the same cells",
    "as well as from a control sample (asynchronous cultures of the same cells "
    "growing exponentially at the same temperature in the same medium).",
    page="RESULTS, 'Synchronized Cultures'",
)
DYE_ORIENTATION = _sv(
    "log2(Cy5 sample / Cy3 control)",
    "The ratio of experimental (red) to control (green) cDNA was measured by "
    "scanning laser microscopy",
    page="RESULTS, 'Synchronized Cultures'",
)
FLAG_REMOVAL = _sv(
    "flagged spots removed",
    "Spots of poor quality (as assayed by visual inspection) were removed from "
    "further consideration.",
    page=f"{_MM}, 'Data Acquisition and Processing'",
)
ONLINE_DATA_SET = _sv(
    "www.molbiolcell.org",
    "A complete data set for this article is available at www.molbiolcell.org.",
    page="title page footnote",
    note="the journal's online data set is not mirrored; it is where the alpha-factor "
    "sample times would be read",
)
CLN3_STRAIN = _sv(
    "DBY8725",
    "For the Cln3 experiment strain 31 (DBY8725) was grown in YEP "
    "raffinose/galactose (1% each) at 23°C",
    page=f"{_MM}, 'Cln3 and Clb2 Experiments'",
)
GEO_VALUE = _geo(
    "alpha_factor",
    "VALUE",
    "#VALUE = same as UNF_VALUE but with flagged values removed",
)
GEO_UNF_VALUE = _geo(
    "alpha_factor",
    "log2(CH2DN_MEAN / CH1DN_MEAN)",
    "#UNF_VALUE = aka LOG_RAT2N_MEAN, or log2 of ratio of CH2DN_MEAN and CH1DN_MEAN",
)
GEO_VALUE_UNFILTERED = _geo(
    "alpha_factor",
    "VALUE (GSM852, GSM853)",
    "#VALUE = aka LOG_RAT2N_MEAN, or log2 of ratio of CH2DN_MEAN and CH1DN_MEAN",
    note="the two alpha-factor tables with no UNF_VALUE column define VALUE as the "
    "ratio itself; their flagged spots keep a value, stored as released",
)
GEO_SPOT = _geo(
    "alpha_factor",
    1,
    "#ID = unique spot identifier",
    note="each ID_REF is one printed spot on one array, so one measurement stands "
    "behind each released ratio",
)
GEO_ALPHA_SUMMARY = _geo(
    "alpha_factor",
    "alpha-factor block-release",
    "Samples were taken every 7 minutes as the cells went through the cell cycle.",
)
GEO_CDC15_SUMMARY = _geo(
    "cdc15",
    "cdc15 block-release",
    "The culture was then shifted to permissive temperature (25oC), and released "
    "into the cell cycle.",
    note="the GEO summary writes 25 C for the release; the paper's Methods write "
    "23 C twice, and the paper's value is the one stored",
)
GEO_ELUTRIATION_REFERENCE = _geo(
    "elutriation", "Ref Pool", "!Sample_source_name_ch1 = Ref Pool"
)
GEO_CLB2_TITLE = _geo(
    "cyclin",
    "GSM1110",
    "!Sample_title = CLB2 induction 40minutes (possible against CLB5 0min)",
)

SOURCED_VALUES: tuple[SourcedValue, ...] = (
    STRAIN_DBY8724,
    STRAIN_DBY7286,
    STRAIN_W303A,
    STRAIN_CDC15,
    STRAIN_31,
    BACKGROUNDS,
    DBY7286_S288C,
    YEP,
    ALPHA_PH,
    SHAKING,
    ALPHA_CULTURE,
    ALPHA_SAMPLING,
    ELUTRIATION_CULTURE,
    ELUTRIATION_SAMPLING,
    CDC15_CULTURE,
    CDC15_STRAIN,
    CDC15_RELEASE,
    CDC15_CONTROL,
    CONTROL,
    DYE_ORIENTATION,
    FLAG_REMOVAL,
    ONLINE_DATA_SET,
    CLN3_STRAIN,
    GEO_VALUE,
    GEO_UNF_VALUE,
    GEO_VALUE_UNFILTERED,
    GEO_SPOT,
    GEO_ALPHA_SUMMARY,
    GEO_CDC15_SUMMARY,
    GEO_ELUTRIATION_REFERENCE,
    GEO_CLB2_TITLE,
)


# --------------------------------------------------------------------------- #
# The release: GEO family SOFT
# --------------------------------------------------------------------------- #
class ReleaseShapeError(ValueError):
    """A family SOFT file is not the shape the loader was written against."""


class Platform(BaseModel):
    """One GEO platform table, verbatim."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    accession: str
    title: str
    header: tuple[str, ...]
    rows: tuple[tuple[str, ...], ...]

    @property
    def ids(self) -> frozenset[str]:
        """The platform's spot identifiers (its first column)."""
        return frozenset(row[0] for row in self.rows)


class Sample(BaseModel):
    """One released array: its GEO metadata and its non-empty ``VALUE`` cells."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    accession: str
    title: str
    platform: str
    source_ch1: str
    source_ch2: str
    value_definition: str
    n_rows: int
    n_flagged: int
    n_unfiltered_only: int
    values: dict[str, float]


class SoftSeries(BaseModel):
    """One GEO series as its family SOFT file carries it."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    accession: str
    title: str
    platforms: dict[str, Platform]
    samples: tuple[Sample, ...]


def _one(meta: dict[str, list[str]], key: str, entity: str) -> str:
    values = meta.get(key, [])
    if len(values) != 1:
        raise ReleaseShapeError(f"{entity}: expected one {key}, found {values}")
    return values[0]


def _sample(accession: str, meta: dict[str, list[str]], table: list[str]) -> Sample:
    """One sample from its attribute lines and its table lines (header first)."""
    header = table[0].split("\t")
    if header[0] != "ID_REF" or "VALUE" not in header or "FLAG" not in header:
        raise ReleaseShapeError(f"{accession}: sample table header is {header}")
    value_at = header.index("VALUE")
    flag_at = header.index("FLAG")
    unfiltered_at = header.index("UNF_VALUE") if "UNF_VALUE" in header else None
    values: dict[str, float] = {}
    n_flagged = 0
    n_unfiltered_only = 0
    for line in table[1:]:
        cells = line.split("\t")
        cells.extend([""] * (len(header) - len(cells)))
        spot = cells[0]
        if spot in values:
            raise ReleaseShapeError(f"{accession}: ID_REF {spot} is released twice")
        if cells[flag_at] not in ("", "0"):
            n_flagged += 1
        if cells[value_at] != "":
            values[spot] = float(cells[value_at])
        elif unfiltered_at is not None and cells[unfiltered_at] != "":
            n_unfiltered_only += 1
    return Sample(
        accession=accession,
        title=_one(meta, "!Sample_title", accession),
        platform=_one(meta, "!Sample_platform_id", accession),
        source_ch1=_one(meta, "!Sample_source_name_ch1", accession),
        source_ch2=_one(meta, "!Sample_source_name_ch2", accession),
        value_definition=_one(meta, "#VALUE", accession),
        n_rows=len(table) - 1,
        n_flagged=n_flagged,
        n_unfiltered_only=n_unfiltered_only,
        values=values,
    )


def read_soft(path: str | Path) -> SoftSeries:
    """Read one family SOFT file: the series, its platform tables and its samples."""
    with gzip.open(path, "rt", encoding=SOFT_ENCODING) as handle:
        lines = handle.read().split("\n")
    series: dict[str, list[str]] = {}
    platforms: dict[str, Platform] = {}
    samples: list[Sample] = []
    kind = ""
    accession = ""
    meta: dict[str, list[str]] = {}
    i = 0
    while i < len(lines):
        line = lines[i]
        if line.startswith("^"):
            kind, _, accession = line[1:].partition(" = ")
            meta = series if kind == "SERIES" else {}
        elif line in ("!platform_table_begin", "!sample_table_begin"):
            end = lines.index(line.replace("_begin", "_end"), i)
            table = lines[i + 1 : end]
            if kind == "PLATFORM":
                platforms[accession] = Platform(
                    accession=accession,
                    title=_one(meta, "!Platform_title", accession),
                    header=tuple(table[0].split("\t")),
                    rows=tuple(tuple(row.split("\t")) for row in table[1:]),
                )
            else:
                samples.append(_sample(accession, meta, table))
            i = end
        elif line.startswith(("!", "#")) and " = " in line:
            key, _, value = line.partition(" = ")
            meta.setdefault(key, []).append(value)
        i += 1
    return SoftSeries(
        accession=_one(series, "!Series_geo_accession", str(path)),
        title=_one(series, "!Series_title", str(path)),
        platforms=platforms,
        samples=tuple(samples),
    )


# --------------------------------------------------------------------------- #
# Arrays, read from the released sample title
# --------------------------------------------------------------------------- #
class ArraySpec(BaseModel):
    """What one stored array is, as its series and its released title state."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    series: SeriesKey
    accession: str
    title: str
    strain: StrainKey
    hours: float | None
    sample_number: int | None = None
    repeat: bool = False


class HeldOut(BaseModel):
    """A released array the loader does not store, with the source's statement."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    accession: str
    title: str
    reason: str
    source: SourcedValue


HELD_OUT: tuple[HeldOut, ...] = (
    HeldOut(
        accession="GSM899",
        title="CLN3 induction 40 minutes",
        reason="strain #31 (DBY8725): Table 2 and the Methods state no strain "
        "background, and its source, Schneider et al. 1996, is not mirrored, so the "
        "host has no reference the record could be written against",
        source=STRAIN_31,
    ),
    HeldOut(
        accession="GSM1111",
        title="CLN3 induction 30 minutes",
        reason="strain #31 (DBY8725): Table 2 and the Methods state no strain "
        "background, and its source, Schneider et al. 1996, is not mirrored, so the "
        "host has no reference the record could be written against",
        source=STRAIN_31,
    ),
    HeldOut(
        accession="GSM1110",
        title="CLB2 induction 40minutes (possible against CLB5 0min)",
        reason="the release does not state the identity of the reference channel: its "
        "own title says the array is possibly against a CLB5 0 min sample, and no "
        "CLB5 sample belongs to an experiment the paper describes",
        source=GEO_CLB2_TITLE,
    ),
)
_HELD_OUT: dict[str, HeldOut] = {rule.accession: rule for rule in HELD_OUT}

_ALPHA = re.compile(r"^alpha factor release sample(\d{3})$")
_CDC15 = re.compile(r"^cdc ?15 (\d{3}) min( repeat)?$")
_ELUTRIATION = re.compile(r"^Elutriation2:Sample2:Time(\d\.\d)hrs$")


def held_out(sample: Sample) -> HeldOut | None:
    """The hold-out rule of a released array, or None when it is stored."""
    rule = _HELD_OUT.get(sample.accession)
    if rule is not None and rule.title != sample.title:
        raise ReleaseShapeError(
            f"{sample.accession}: held out as {rule.title!r}, released as "
            f"{sample.title!r}"
        )
    return rule


def parse_sample(series: SeriesKey, sample: Sample) -> ArraySpec:
    """Read a stored array's strain and time from its series and released title."""
    if series == "alpha_factor" and (m := _ALPHA.match(sample.title)):
        return ArraySpec(
            series=series,
            accession=sample.accession,
            title=sample.title,
            strain="DBY8724",
            hours=None,
            sample_number=int(m.group(1)),
        )
    if series == "cdc15" and (m := _CDC15.match(sample.title)):
        return ArraySpec(
            series=series,
            accession=sample.accession,
            title=sample.title,
            strain="cdc15-2",
            hours=int(m.group(1)) / 60.0,
            repeat=m.group(2) is not None,
        )
    if series == "elutriation" and (m := _ELUTRIATION.match(sample.title)):
        return ArraySpec(
            series=series,
            accession=sample.accession,
            title=sample.title,
            strain="DBY7286",
            hours=float(m.group(1)),
        )
    raise ReleaseShapeError(
        f"{sample.accession}: no rule reads the {series} title {sample.title!r}"
    )


# --------------------------------------------------------------------------- #
# Environment
# --------------------------------------------------------------------------- #
def yep_glucose(statement: SourcedValue) -> Media:
    """YEP with 2% (wt/vol) glucose: the library's liquid YPD, restated by the paper."""
    return restated(YPD_LIQUID, YEP, statement)


def yep_ethanol() -> Media:
    """YEP with 2% (vol/vol) ethanol, the elutriation culture's medium."""
    return Media(
        name="YEP + 2% (v/v) ethanol, liquid",
        state="liquid",
        is_synthetic=False,
        base_medium="YP",
        components=[
            *YP.components,
            MediaComponent(
                compound=resolved_compound("ethanol"),
                role=MediaComponentRole.carbon_source,
                concentration=Concentration(
                    value=2.0, unit=ConcentrationUnit.percent_v_v
                ),
                provenance=[ELUTRIATION_CULTURE],
            ),
        ],
        provenance=[YEP, ELUTRIATION_CULTURE],
    )


def _alpha_gap(field: str, reason: ProvenanceGapReason, note: str) -> ProvenanceGap:
    return ProvenanceGap(
        field=field, reason=reason, looked_in=ALPHA_SAMPLING.provenance, note=note
    )


def environment(series: SeriesKey, hours: float | None) -> Environment:
    """The culture of one series at ``hours`` after its release (None: unstated).

    The reference culture of a series is the same call with ``hours=None`` for the
    cdc15 and elutriation series (an asynchronous culture has no release time); for
    the alpha-factor series every array's time is a typed gap, so the sample and the
    reference differ only in ``reference_basis``.
    """
    if series == "alpha_factor":
        return Environment(
            media=yep_glucose(ALPHA_CULTURE),
            temperature=None,
            perturbations=[
                EnvironmentPhysicalPerturbation(
                    factor=PhysicalFactor.ph,
                    magnitude=Concentration(
                        value=float(str(ALPHA_PH.value)), unit=ConcentrationUnit.ph
                    ),
                )
            ],
            duration_hours=None,
            provenance_gaps=[
                _alpha_gap(
                    "temperature",
                    ProvenanceGapReason.not_reported_by_primary,
                    "the Methods state no temperature for the alpha-factor culture "
                    "(the paper was searched for every degree sign)",
                ),
                _alpha_gap(
                    "duration_hours",
                    ProvenanceGapReason.deferred_pending_source_review,
                    "the released titles carry a sample number (sample013 to "
                    "sample030) and no time; neither GEO nor the paper text maps a "
                    "sample number to minutes after release. The paper's online data "
                    "set (footnote: 'A complete data set for this article is available "
                    "at www.molbiolcell.org.') is not mirrored and is the source to "
                    "read; it is a manual download from "
                    "https://doi.org/10.1091/mbc.9.12.3273. The asynchronous "
                    "reference has no release time at all",
                ),
            ],
        )
    if series == "cdc15":
        return Environment(
            media=yep_glucose(CDC15_CULTURE),
            temperature=Temperature(value=float(str(CDC15_RELEASE.value))),
            duration_hours=hours,
        )
    if series == "elutriation":
        return Environment(
            media=yep_ethanol(),
            temperature=Temperature(value=float(str(ELUTRIATION_SAMPLING.value))),
            duration_hours=hours,
        )
    raise KeyError(f"no environment for series {series!r}")


_BASIS: dict[SeriesKey, str] = {
    "alpha_factor": "asynchronous culture of the same strain, sampled before the "
    "pheromone was added (Cy3); the sample is the culture after a 120 min alpha-factor "
    "block and release",
    "cdc15": "asynchronous culture of the same strain, part of the same original "
    "culture grown at 23 C (Cy3); the sample is the culture after a 3.5 h hold at "
    "37 C and the shift back to 23 C",
    "elutriation": "asynchronous culture of the same cells in the same medium at the "
    "same temperature (Cy3); the sample is the small unbudded daughter cells "
    "collected by centrifugal elutriation",
}


def reference_basis(spec: ArraySpec, sample: Sample) -> str:
    """The denominator in the source's terms, then the array's released identity."""
    return (
        f"{_BASIS[spec.series]} [released {sample.accession}: title "
        f"{sample.title!r}, channel 1 {sample.source_ch1!r}, channel 2 "
        f"{sample.source_ch2!r}]"
    )


def array_platform(platform: Platform) -> str:
    """The array as GEO names it."""
    return f"{platform.title} ({platform.accession}), spotted yeast ORF DNA microarray"


# --------------------------------------------------------------------------- #
# Genotype and reference genome
# --------------------------------------------------------------------------- #
BAR1 = ("YIL015W", "BAR1")
CDC15 = ("YAR019C", "CDC15")
_STATEMENT: dict[str, tuple[str, SourcedValue]] = {
    "DBY8724": ("MATa GAL2 ura3 bar1::URA3", STRAIN_DBY8724),
    "DBY7286": ("MATa GAL2 ura3", STRAIN_DBY7286),
}


def genotype(strain: StrainKey) -> Genotype:
    """The designed edit a strain carries, as Table 2 states it."""
    if strain == "DBY7286":
        return Genotype(perturbations=[])
    if strain == "DBY8724":
        return Genotype(
            perturbations=[
                MarkerDeletionPerturbation(
                    systematic_gene_name=BAR1[0],
                    perturbed_gene_name=BAR1[1],
                    marker="URA3",
                    strain_id="DBY8724",
                )
            ]
        )
    if strain == "cdc15-2":
        return Genotype(
            perturbations=[
                NamedAllelePerturbation(
                    systematic_gene_name=CDC15[0],
                    perturbed_gene_name=CDC15[1],
                    allele_name="cdc15-2",
                    strain_id=str(STRAIN_W303A.value),
                )
            ]
        )
    raise KeyError(f"no genotype mapping for strain {strain!r}")


def genome_reference(strain: StrainKey) -> ReferenceGenome:
    """The reference a strain's ORF names and edits are written against.

    The two DBY strains carry their Table 2 genotype string on an S288C background.
    The cdc15-2 strain is a plain reference named ``W303a`` pinned to the S288C
    release, because W303's own assembly is not a schema ``AssemblySet`` member.
    """
    if strain == "cdc15-2":
        return ReferenceGenome(
            species=SPECIES,
            strain=str(STRAIN_W303A.value),
            ploidy="haploid",
            assembly_set=SGD_S288C_R64,
            assembly_accession=SGD_S288C_R64_GENBANK_ACCESSION,
        )
    statement, row = _STATEMENT[strain]
    provenance = [row, BACKGROUNDS]
    if strain == "DBY7286":
        provenance.append(DBY7286_S288C)
    return StrainReferenceGenome(
        species=SPECIES,
        strain=strain,
        ploidy="haploid",
        background=EukaryoticStrainBackground(
            name=strain,
            reference_strain="S288C",
            assembly_set=SGD_S288C_R64,
            genotype_statement=statement,
            mating_type=MatingType.a,
            ploidy="haploid",
            alleles=[],
            provenance=provenance,
        ),
        assembly_set=SGD_S288C_R64,
        assembly_accession=SGD_S288C_R64_GENBANK_ACCESSION,
    )


def phenotype(
    sample: Sample, spec: ArraySpec, platform: Platform, *, reference: bool = False
) -> MicroarrayExpressionRatioPhenotype:
    """The released log2(Cy5/Cy3) per spot; the reference is the neutral 0."""
    return MicroarrayExpressionRatioPhenotype(
        expression_log2_ratio=(
            dict.fromkeys(sample.values, 0.0) if reference else dict(sample.values)
        ),
        measurement_type=MEASUREMENT_TYPES[sample.value_definition],
        reference_basis=reference_basis(spec, sample),
        array_platform=array_platform(platform),
        n_replicates=dict.fromkeys(sample.values, int(str(GEO_SPOT.value))),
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
    """``$DATA_ROOT/torchcell-raw/spellmanComprehensiveIdentificationCell1998``."""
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


def read_release(raw_dir: str | Path) -> dict[SeriesKey, SoftSeries]:
    """The four series, read from the family SOFT files in ``raw_dir``."""
    return {
        key: read_soft(Path(raw_dir) / raw.name) for key, raw in SERIES_FILES.items()
    }


StoredArray = tuple[Sample, ArraySpec, Platform]


def stored_arrays(release: dict[SeriesKey, SoftSeries]) -> list[StoredArray]:
    """Every released array the loader stores, in release order, with its spec."""
    return [
        (sample, parse_sample(key, sample), series.platforms[sample.platform])
        for key, series in release.items()
        for sample in series.samples
        if held_out(sample) is None
    ]


def check_shape(release: dict[SeriesKey, SoftSeries]) -> None:
    """The release is the pinned files' shape: arrays, values, hold-outs, spot ids."""
    held = [s for series in release.values() for s in series.samples if held_out(s)]
    shape: dict[str, tuple[object, object]] = {
        "arrays by series": (
            {key: len(series.samples) for key, series in release.items()},
            ARRAYS_BY_SERIES,
        ),
        "values by series": (
            {
                key: sum(len(s.values) for s in series.samples)
                for key, series in release.items()
            },
            VALUES_BY_SERIES,
        ),
        "held-out arrays": (len(held), N_HELD_OUT),
        "held-out values": (sum(len(s.values) for s in held), N_HELD_OUT_VALUES),
    }
    off = {k: v for k, v in shape.items() if v[0] != v[1]}
    if off:
        raise ReleaseShapeError(f"release shape (found, pinned) is off: {off}")
    for series in release.values():
        for sample in series.samples:
            if not sample.values:
                raise ReleaseShapeError(f"{sample.accession}: no released value")
            unknown = set(sample.values) - series.platforms[sample.platform].ids
            if unknown:
                raise ReleaseShapeError(
                    f"{sample.accession}: {len(unknown)} ID_REF not on "
                    f"{sample.platform}"
                )


# --------------------------------------------------------------------------- #
# Dataset
# --------------------------------------------------------------------------- #
@register_dataset
class MicroarrayRatioSpellman1998Dataset(ExperimentDataset):
    """Spellman 1998 cell-cycle arrays as released: one record per stored array."""

    organism = Organism.scerevisiae

    def __init__(
        self,
        root: str = DATASET_ROOT,
        io_workers: int = 0,
        transform: Callable[..., Any] | None = None,
        pre_transform: Callable[..., Any] | None = None,
        **kwargs: Any,
    ) -> None:
        """Initialize the dataset; it keys every value by its released spot id, so it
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
        """The four family SOFT files."""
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
        """Build one record per stored array; write the LMDB and the ledgers."""
        verify_raw_files(self.raw_dir, {raw.name: raw.sha256 for raw in RAW_FILES})
        release = read_release(self.raw_dir)
        check_shape(release)
        stored = stored_arrays(release)

        paper = publication()
        os.makedirs(self.preprocess_dir, exist_ok=True)
        os.makedirs(self.processed_dir, exist_ok=True)
        env, interned_env = self._open_write_lmdb(osp.join(self.processed_dir, "lmdb"))
        idx = 0
        with env.begin(write=True) as txn, interned_env.begin(write=True) as itxn:
            for sample, spec, platform in tqdm(stored, desc="spellman1998"):
                experiment = MicroarrayExpressionRatioExperiment(
                    dataset_name=self.name,
                    genotype=genotype(spec.strain),
                    environment=environment(spec.series, spec.hours),
                    phenotype=phenotype(sample, spec, platform),
                )
                reference = MicroarrayExpressionRatioExperimentReference(
                    dataset_name=self.name,
                    genome_reference=genome_reference(spec.strain),
                    environment_reference=environment(spec.series, None),
                    phenotype_reference=phenotype(
                        sample, spec, platform, reference=True
                    ),
                )
                txn.put(
                    f"{idx}".encode(),
                    self._intern_record(experiment, reference, paper, itxn),
                )
                idx += 1
        env.close()
        interned_env.close()
        self._write_ledgers(release, stored, idx)

    def _write_ledgers(
        self,
        release: dict[SeriesKey, SoftSeries],
        stored: list[StoredArray],
        n_stored: int,
    ) -> None:
        """Write the count accounting and the platform tables, verbatim."""
        for series in release.values():
            for platform in series.platforms.values():
                table = ["\t".join(platform.header)]
                table.extend("\t".join(row) for row in platform.rows)
                Path(
                    self.preprocess_dir, f"platform_{platform.accession}.tsv"
                ).write_text("\n".join(table) + "\n", encoding=SOFT_ENCODING)
        samples = [s for series in release.values() for s in series.samples]
        held = [(s, rule) for s in samples if (rule := held_out(s)) is not None]
        accounting = {
            "citation_key": CITATION_KEY,
            "release": {raw.relpath: raw.sha256 for raw in RAW_FILES},
            "arrays_released": len(samples),
            "spot_rows_released": sum(s.n_rows for s in samples),
            "values_released": sum(len(s.values) for s in samples),
            "records_stored": n_stored,
            "values_stored": sum(len(s.values) for s, _, _ in stored),
            "arrays_held_out": len(held),
            "values_held_out": sum(len(s.values) for s, _ in held),
            "held_out": [
                {
                    "accession": s.accession,
                    "title": s.title,
                    "values": len(s.values),
                    "reason": rule.reason,
                    "quote": rule.source.quote,
                }
                for s, rule in held
            ],
            "flagged_spots": sum(s.n_flagged for s in samples),
            "unfiltered_values_without_a_value": sum(
                s.n_unfiltered_only for s in samples
            ),
            "flag_removal_quote": FLAG_REMOVAL.quote,
            "arrays_by_series": {
                key: len(series.samples) for key, series in release.items()
            },
            "arrays": [
                {
                    "record": i,
                    "platform": sample.platform,
                    "spot_rows": sample.n_rows,
                    "values": len(sample.values),
                    "flagged_spots": sample.n_flagged,
                    "unfiltered_values_without_a_value": sample.n_unfiltered_only,
                    "channel_1": sample.source_ch1,
                    "channel_2": sample.source_ch2,
                    "value_definition": sample.value_definition,
                    **spec.model_dump(mode="json"),
                }
                for i, (sample, spec, _) in enumerate(stored)
            ],
        }
        Path(self.preprocess_dir, "release_accounting.json").write_text(
            json.dumps(accounting, indent=2) + "\n", encoding="utf-8"
        )
        log.info(
            "spellman1998: %d arrays released, %d records stored, %d held out",
            len(samples),
            n_stored,
            len(held),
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
    source_uri="https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE22",
    citation_key=CITATION_KEY,
    method=(
        "GEO GSE22, GSE23 and GSE24 family SOFT files: the released VALUE "
        "(log2 Cy5/Cy3, flagged spots removed) per spot, one record per array"
    ),
    page="Mol Biol Cell 9:3273, Materials and Methods",
)


def sourced_value_text(sv: SourcedValue, data_root: str | Path) -> str:
    """The text of the pinned file a quote was taken from, after its sha256 check.

    A quote sits in a family SOFT file of the raw mirror or in the OCR markdown of the
    literature mirror under the quote's own citation key (this paper, or Hose 2015
    for DBY7286's S288C derivation).
    """
    uri = sv.provenance.source_uri
    in_raw = uri.startswith(RAW_DIR_REL)
    if in_raw:
        path = Path(data_root, uri)
    else:
        path = Path(data_root, LIBRARY_ROOT_REL, str(sv.provenance.citation_key), uri)
    actual = sha256_file(path)
    if actual != sv.provenance.sha256:
        raise ValueError(f"{path}: sha256 {actual}, pinned {sv.provenance.sha256}")
    if in_raw:
        with gzip.open(path, "rt", encoding=SOFT_ENCODING) as handle:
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
    comparison of the stored values with the pinned release and the sourced-quote
    audit. No genome is read, and no second source measured these cultures, so the
    report carries no L4 row.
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
        dataset_name=DATASET_NAME,
        provenance=VERIFICATION_PROVENANCE,
        expected_count=N_STORED,
    )
    mirror = raw_mirror_dir(data_root)
    for raw in RAW_FILES:
        actual = sha256_file(mirror / raw.relpath)
        if actual != raw.sha256:
            raise ValueError(f"{raw.relpath}: sha256 {actual}, pinned {raw.sha256}")
    released = [
        sample.values for sample, _, _ in stored_arrays(read_release(mirror / "data"))
    ]
    report.add(l2_released_ratio_fidelity(records, released))
    report.add(_l3_provenance_audit(data_root))
    return report


def main() -> None:
    """Build the dataset and print its first record and its count accounting."""
    from dotenv import load_dotenv

    load_dotenv()
    root = osp.join(os.environ["DATA_ROOT"], DATASET_ROOT)
    dataset = MicroarrayRatioSpellman1998Dataset(root=root)
    print(f"len = {len(dataset)}")
    print(dataset[0])
    accounting = json.loads(
        Path(root, "preprocess", "release_accounting.json").read_text()
    )
    print({k: v for k, v in accounting.items() if k != "arrays"})


if __name__ == "__main__":
    main()
