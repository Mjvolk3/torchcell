# torchcell/datasets/scerevisiae/smith2008
# [[torchcell.datasets.scerevisiae.smith2008]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/datasets/scerevisiae/smith2008
# Test file: tests/torchcell/datasets/scerevisiae/test_smith2008.py
"""Smith and Kruglyak 2008: two-colour expression of BY, RM and their segregants.

Smith EN, Kruglyak L. "Gene-Environment Interaction in Yeast Gene Expression." PLoS
Biol 6(4): e83 (2008), doi 10.1371/journal.pbio.0060083. Two parental strains and 109
segregants of their cross were grown in glucose and in ethanol and hybridized on
Agilent two-colour arrays against one common reference RNA.

RELEASE. Two processed matrices of log2(experimental/reference):

- Dataset S1 (``si/si1.xls``, sheet ``parents_022707_dyecorrected.txt``): 24 parental
  arrays (BY and RM, glucose and ethanol, six replicates each) by 4,342 transcripts,
  every cell numeric (104,208 values). Five header rows name the array, strain,
  condition, replicate and dye.
- Dataset S2 (``si/si2.xls``, sheet ``Sheet1``): 218 segregant arrays (109 segregants
  in each condition) by 4,482 Agilent probes; 973,116 numeric cells and 3,960 blanks.

STORED: the 24 parental arrays, one record per array (the release carries each
replicate, so none is averaged). The phenotype is the served ratio-only two-channel
leaf, ``MicroarrayExpressionRatioPhenotype``, keyed by the release's own ``Name`` column
(a systematic ORF name on every row).

HELD OUT: the 218 segregant arrays of Dataset S2. A segregant's genotype is its
haplotype mosaic, and this release does not carry it: "Genotypes have been previously
characterized [21]" (Brem and Kruglyak 2005, not mirrored), and the 2,894-marker map the
paper refined from it is not among the supporting files. A record whose perturbation
the release does not state is held out (constitution principle 2), counted in the
ledger (``smith2008_ledger.json``) with every array header, so mirroring the marker
matrix admits them later through a segregant experiment class without re-reading the
paper. Dataset S2 is still pinned, verified and counted on every build.

GENOTYPE. Dataset S1 names the strains ``BY`` and ``RM``; Table S2 (``si/si10.xls``)
gives the genotypes.

- RM is RM11-1a, the only RM strain Table S2 lists ("MATa leu2D0 ura3D0"). It is isolate
  ``AAA`` of the Peter 2018 panel (the id the Bloom 2019 release gives for its RM
  parent, ``bloom2019.PARENT_PETER_ID``), so its genotype is the shared natural-isolate
  ``Genotype`` of ``torchcell.sequence.natural_isolate``: the same object the Peter,
  Caudal, De Chiara and Muenzner stores carry for AAA. That genotype already states
  LEU2 and URA3 absent and HO deleted, so no engineered allele is added on top.
- BY is S288C-derived. Table S2 lists two BY strains, BY4716 ("MATalpha lys2D0") and
  BY4724 ("MATa lys2D0 ura3D0"), and neither the paper nor Dataset S1 says which one
  was arrayed as the parent (BY4724 is the background of the paper's allele
  replacements; the cross parent is named only in the cited Brem and Kruglyak 2005).
  The genotype states what both rows state, the ``lys2D0`` deletion, as a
  ``DeletionPerturbation`` of YBR115C on the S288C reference; ``ura3D0`` and the mating
  type differ between the two rows and are not asserted. The ledger keeps both rows.

REFERENCE. One common reference for every array: "equal amounts of RNA from both
parents (BY and RM) grown in both conditions (glucose and ethanol)". It is a pool of two
strains and two media, so no single strain or culture is its material: the reference
record sits on the S288C coordinate system the ORF names are written in, its medium is
the base both cultures share (named as the pool it is), and its phenotype is the neutral
log2 ratio 0 for every released transcript.

VALUES. "Log2 ratios (experimental/reference) values for all parental replicates. Data
have been processed according to Materials and Methods, and only good data are
reported." Positive is higher in the sample, the orientation of the served leaf. The
number of spots behind a transcript's ratio is not stated ("with some duplicated
spots"), so ``n_replicates`` is a typed gap. The array's sample dye (Cy3 or Cy5) and
replicate number are release columns with no schema field; they are written to
``preprocess/data.csv`` and the ledger beside each record index.
"""

from __future__ import annotations

import logging
import math
import os
import os.path as osp
import pickle
import re
from collections import Counter
from pathlib import Path
from typing import Any

import lmdb
import pandas as pd
from pydantic import BaseModel, ConfigDict, model_validator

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
    DeletionPerturbation,
    Environment,
    Experiment,
    ExperimentReference,
    Genotype,
    Media,
    MediaComponent,
    MediaComponentRole,
    MicroarrayExpressionRatioExperiment,
    MicroarrayExpressionRatioExperimentReference,
    MicroarrayExpressionRatioPhenotype,
    Publication,
    ReferenceGenome,
    Temperature,
)
from torchcell.datasets.dataset_registry import register_dataset
from torchcell.literature.manifest import Manifest
from torchcell.sequence.genome.registry import (
    PETER2018_1011,
    SGD_S288C_R64,
    SGD_S288C_R64_GENBANK_ACCESSION,
    load_genome_manifest,
)
from torchcell.sequence.natural_isolate import (
    GENOTYPE_FILES,
    NaturalIsolateGenotypes,
    link_genotype_files,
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
    audit_sourced_value,
)

logging.basicConfig(level=logging.INFO)
log = logging.getLogger(__name__)

# --------------------------------------------------------------------------- #
# Provenance anchors
# --------------------------------------------------------------------------- #
CITATION_KEY = "smithGeneEnvironmentInteraction2008"
PAPER_DOI = "10.1371/journal.pbio.0060083"
RAW_DIR_REL = f"torchcell-raw/{CITATION_KEY}"

#: MinerU OCR of the article in the library mirror.
PAPER_MD = "paper.md"
PAPER_MD_SHA256 = "954ce0b56ae47ea7c93bde1dcac213e1d88fa8b856f8776042a6f4f4500680ee"

#: Dataset S1, the parental matrix (PLOS ``pbio.0060083.sd001.xls``).
PARENTAL_NAME = "si1.xls"
PARENTAL_REL = f"si/{PARENTAL_NAME}"
PARENTAL_SHA256 = "af693c6842ccdc3b0721fdbc70e21a801987b1f5cf647dd87d56007d1ea9b16b"
PARENTAL_SHEET = "parents_022707_dyecorrected.txt"
#: Dataset S2, the segregant matrix (PLOS ``pbio.0060083.sd002.xls``).
SEGREGANT_NAME = "si2.xls"
SEGREGANT_REL = f"si/{SEGREGANT_NAME}"
SEGREGANT_SHA256 = "f9e409ff040d7df091ce6a0153efd1d7c5176826010e519d60e6f97c0014a1dd"
SEGREGANT_SHEET = "Sheet1"
#: Table S2, the strain table (PLOS ``pbio.0060083.st002.xls``).
STRAINS_NAME = "si10.xls"
STRAINS_REL = f"si/{STRAINS_NAME}"
STRAINS_SHEET = "Sheet1"
STRAINS_SHA256 = "ce20c172ffda9ed768883df4c4d2d94f8d348f0375648e7487a618cfff3a94a0"

#: Raw-mirror relative path of each paper file linked into ``raw/``.
RAW_RELPATHS: dict[str, str] = {
    PARENTAL_NAME: PARENTAL_REL,
    SEGREGANT_NAME: SEGREGANT_REL,
    STRAINS_NAME: STRAINS_REL,
}
RAW_SHA256: dict[str, str] = {
    PARENTAL_NAME: PARENTAL_SHA256,
    SEGREGANT_NAME: SEGREGANT_SHA256,
    STRAINS_NAME: STRAINS_SHA256,
}
#: The three paper files plus the six Peter-tier files RM11-1a's genotype is built from.
RAW_FILES = [*RAW_SHA256, *GENOTYPE_FILES]
#: What the RM11-1a isolate genotype of this build carries, counted.
GENOTYPE_LEDGER = "natural_isolate_genotype_ledger.json"
LEDGER_NAME = "smith2008_ledger.json"

# --------------------------------------------------------------------------- #
# Release shape, counted from the pinned bytes
# --------------------------------------------------------------------------- #
PARENTAL_HEADER_LABELS = ("Name", "Strain", "Cond", "Replicate", "Dye")
N_PARENTAL_ARRAYS = 24
N_PARENTAL_TRANSCRIPTS = 4342
N_PARENTAL_VALUES = N_PARENTAL_ARRAYS * N_PARENTAL_TRANSCRIPTS  # 104,208
SEGREGANT_HEADER_LABELS = ("Agilent_Probe", "NAME")
N_SEGREGANT_ARRAYS = 218
N_SEGREGANTS = 109
N_SEGREGANT_PROBES = 4482
N_SEGREGANT_VALUES = 973_116
N_SEGREGANT_BLANKS = 3960
#: ``<array><E|g> <segregant> <condition>``, e.g. ``100E 20_4_c ethanol``.
SEGREGANT_HEADER = re.compile(r"^(\d+)([Eg]) (\S+) (ethanol|glucose)$")
CONDITIONS = ("glucose", "ethanol")
STRAINS = ("BY", "RM")

#: RM11-1a in the Peter 2018 panel (``bloom2019.PARENT_PETER_ID['RMx']``).
RM_PETER_ID = "AAA"
RM_TABLE_STRAIN = "RM11-1a"
BY_TABLE_STRAINS = ("BY4716", "BY4724")
#: The Table S2 genotype cells the loader reads, verbatim (the source's Symbol-font
#: delta survives in the workbook as ``D``).
TABLE_S2_GENOTYPES: dict[str, str] = {
    "BY4716": "MATalpha lys2D0",
    "BY4724": "MATa lys2D0 ura3D0",
    "RM11-1a": "MATa leu2D0 ura3D0",
}
LYS2_SYSTEMATIC = "YBR115C"

TEMPERATURE_C = 30.0
MEASUREMENT_TYPE = "agilent_feature_extraction_dye_corrected_log2_ratio"
ARRAY_PLATFORM = "Agilent 11k yeast array (two-color, 60-mer oligo)"
REFERENCE_BASIS = (
    "common reference: equal amounts of RNA from both parents (BY and RM) grown in "
    "both conditions (glucose and ethanol), pooled"
)


class ReleaseShapeError(ValueError):
    """A release file does not have the layout or the counts this loader was written for."""


# --------------------------------------------------------------------------- #
# Sourced values (verbatim quotes of the mirrored OCR text and workbook cells)
# --------------------------------------------------------------------------- #
def _sv(
    value: object,
    quote: str,
    *,
    uri: str = PAPER_MD,
    sha: str = PAPER_MD_SHA256,
    note: str | None = None,
) -> SourcedValue:
    """A SourcedValue pinned to a mirrored Smith 2008 artifact (quote + sha256)."""
    return SourcedValue(
        value=value,
        provenance=Provenance(source_uri=uri, citation_key=CITATION_KEY, sha256=sha),
        quote=quote,
        note=note,
    )


def _strain_sv(strain: str, note: str | None = None) -> SourcedValue:
    """The Table S2 genotype cell of ``strain``, pinned to the workbook bytes."""
    return _sv(
        strain,
        TABLE_S2_GENOTYPES[strain],
        uri=STRAINS_REL,
        sha=STRAINS_SHA256,
        note=note or f"Table S2, row '{strain}', column 'Genotype'",
    )


Q_MEDIA = (
    "Yeast strains were grown in media consisting of $6 . 7 \\mathrm { g } / 1$ Yeast "
    "Nitrogen Base (Sigma Y0626), $1 0 0 ~ \\mathrm { m g / l }$ leucine, "
    "$1 0 0 ~ \\mathrm { m g / l }$ lysine, $2 0 ~ \\mathrm { m g / l }$ uracil, and one "
    "of the following: $1 \\%$ (v/v) ethanol or $2 \\%$ (w/v) glucose."
)
Q_TEMPERATURE = (
    "All growth was performed at $\\mathrm { ~ 3 0 ~ } ^ { \\circ } \\mathrm { C }$ ."
)
Q_HARVEST = (
    "Cells were harvested at an optical density at $6 0 \\dot { 0 } \\ \\mathrm { n m }$ "
    "$\\mathrm { ( O D _ { 6 0 0 } ) }$ between 0.36 and 0.40."
)
Q_REFERENCE = (
    "All samples were hybridized against the same common reference consisting of equal "
    "amounts of RNA from both parents (BY and RM) grown in both conditions (glucose and "
    "ethanol)."
)
Q_ARRAY = (
    "Samples were hybridized to Agilent 11k yeast arrays, which are two-color, 60-mer "
    "oligo arrays with two arrays per slide, each containing spots for 6,256 "
    "transcripts, with some duplicated spots."
)
Q_FEATURE_EXTRACTION = (
    "the arrays were scanned using an Agilent scanner and analyzed with Agilent’s "
    "Feature Extraction software (versions 8.0–9.5)."
)
Q_GOOD_DATA = (
    "Spots were considered good data if intensity was well above background and the "
    "feature was not a nonuniformity outlier."
)
Q_RETAINED = (
    "We ultimately used 4,342 transcripts for the parental analysis and 4,482 "
    "transcripts for the segregant analysis."
)
Q_PARENTAL_DESIGN = (
    "Six replicates of each parent (BY and RM) in each condition (glucose and ethanol) "
    "were grown, expression profiled, and labeled (half with Cy3 and half with Cy5)."
)
Q_DATASET_S1 = (
    "Log2 ratios (experimental/reference) values for all parental replicates."
)
Q_DATASET_S2 = (
    "Log2 ratios (experimental/reference) of segregant glucose and ethanol expression "
    "values."
)
Q_PROCESSED = (
    "Data have been processed according to Materials and Methods, and only good data "
    "are reported."
)
Q_SEGREGANT_ARRAYS = (
    "Segregants were grown and expression profiled in both conditions, resulting in a "
    "total of 218 segregant arrays: 109 segregants each in glucose and ethanol."
)
Q_CROSS = (
    "we measured transcript expression in 109 segregants derived from a cross between "
    "BY and RM [21]."
)
Q_GENOTYPES_DEFERRED = (
    "Genotypes have been previously characterized [21], but we further refined the map "
    "by removing a set of 62 markers, corresponding to 13 Affymetrix gene regions, that "
    "were artificially inflating the map."
)

_BY_NOTE = (
    "Dataset S1 names the strain 'BY'. Table S2 lists BY4716 ('MATalpha lys2D0') and "
    "BY4724 ('MATa lys2D0 ura3D0') and no mirrored text says which was arrayed as the "
    "parent, so the genotype asserts the allele both rows carry (lys2D0) and neither "
    "the mating type nor ura3D0"
)

SOURCED_VALUES: dict[str, SourcedValue] = {
    "media": _sv("YNB 6.7 g/l, leucine, lysine, uracil, one carbon source", Q_MEDIA),
    "temperature": _sv(TEMPERATURE_C, Q_TEMPERATURE),
    "harvest_od600": _sv("0.36 to 0.40", Q_HARVEST),
    "reference_basis": _sv(REFERENCE_BASIS, Q_REFERENCE),
    "array_platform": _sv(ARRAY_PLATFORM, Q_ARRAY),
    "feature_extraction": _sv(
        "Agilent Feature Extraction 8.0 to 9.5", Q_FEATURE_EXTRACTION
    ),
    "good_data_rule": _sv("good spots only", Q_GOOD_DATA),
    "n_transcripts": _sv(
        {"parental": N_PARENTAL_TRANSCRIPTS, "segregant": N_SEGREGANT_PROBES},
        Q_RETAINED,
    ),
    "parental_design": _sv(
        "6 replicates per strain and condition, 3 per dye", Q_PARENTAL_DESIGN
    ),
    "dataset_s1": _sv("log2(experimental/reference)", Q_DATASET_S1),
    "dataset_s2": _sv("log2(experimental/reference)", Q_DATASET_S2),
    "processed": _sv("processed, good data only", Q_PROCESSED),
    "segregant_arrays": _sv(
        {"arrays": N_SEGREGANT_ARRAYS, "segregants": N_SEGREGANTS}, Q_SEGREGANT_ARRAYS
    ),
    "cross": _sv("BY x RM, citing reference 21", Q_CROSS),
    "genotypes_deferred": _sv(
        "segregant genotypes are in reference 21 (Brem and Kruglyak 2005)",
        Q_GENOTYPES_DEFERRED,
    ),
    "by4716_genotype": _strain_sv("BY4716", _BY_NOTE),
    "by4724_genotype": _strain_sv("BY4724", _BY_NOTE),
    "rm11_1a_genotype": _strain_sv(
        "RM11-1a",
        "Table S2's only RM strain; Peter 2018 isolate AAA, whose genotype states "
        "LEU2 and URA3 absent and HO deleted",
    ),
}


# --------------------------------------------------------------------------- #
# Media and environments
# --------------------------------------------------------------------------- #
_MG_PER_L_NOTE = "the source writes mg/l; 1 mg/l is 1 ug/mL"


def _supplement(name: str, role: MediaComponentRole, mg_per_l: float) -> MediaComponent:
    return MediaComponent(
        compound=resolved_compound(name),
        role=role,
        concentration=Concentration(value=mg_per_l, unit=ConcentrationUnit.ug_per_ml),
        provenance=[SOURCED_VALUES["media"]],
        note=_MG_PER_L_NOTE,
    )


def base_components() -> list[MediaComponent]:
    """The four components both cultures share (everything but the carbon source)."""
    return [
        MediaComponent(
            compound=Compound(name="Yeast Nitrogen Base (Sigma Y0626)"),
            role=MediaComponentRole.other,
            concentration=Concentration(value=6.7, unit=ConcentrationUnit.g_per_l),
            definition=ComponentDefinition.composition_deferred,
            provenance=[SOURCED_VALUES["media"]],
            note="the paper gives the catalogue number only; the Sigma Y0626 "
            "composition is not in the mirror",
        ),
        _supplement("L-leucine", MediaComponentRole.amino_acid, 100.0),
        _supplement("L-lysine", MediaComponentRole.amino_acid, 100.0),
        _supplement("uracil", MediaComponentRole.nucleobase, 20.0),
    ]


_BASE_NAME = "YNB (Sigma Y0626) + leucine + lysine + uracil"
_CARBON: dict[str, tuple[str, str, float, ConcentrationUnit]] = {
    "glucose": ("D-glucose", "2% (w/v) glucose", 2.0, ConcentrationUnit.percent_w_v),
    "ethanol": ("ethanol", "1% (v/v) ethanol", 1.0, ConcentrationUnit.percent_v_v),
}


def media(condition: str) -> Media:
    """The phenotyping medium of one condition: the shared base plus its carbon source."""
    compound, label, value, unit = _CARBON[condition]
    return Media(
        name=f"{_BASE_NAME} + {label}",
        state="liquid",
        is_synthetic=True,
        base_medium="YNB",
        components=[
            *base_components(),
            MediaComponent(
                compound=resolved_compound(compound),
                role=MediaComponentRole.carbon_source,
                concentration=Concentration(value=value, unit=unit),
                provenance=[SOURCED_VALUES["media"]],
            ),
        ],
        provenance=[SOURCED_VALUES["media"]],
    )


def environment(condition: str) -> Environment:
    """One culture condition at 30 C."""
    return Environment(
        media=media(condition), temperature=Temperature(value=TEMPERATURE_C)
    )


def reference_environment() -> Environment:
    """The environment of the pooled reference RNA.

    The pool mixes RNA of glucose and ethanol cultures, so its medium is the base the
    two share, named as the pool it is; no carbon component is listed because the pool
    has no single one.
    """
    return Environment(
        media=Media(
            name=f"{_BASE_NAME}; reference RNA pooled from the 2% (w/v) glucose and "
            "the 1% (v/v) ethanol cultures",
            state="liquid",
            is_synthetic=True,
            base_medium="YNB",
            components=base_components(),
            provenance=[SOURCED_VALUES["media"], SOURCED_VALUES["reference_basis"]],
        ),
        temperature=Temperature(value=TEMPERATURE_C),
    )


# --------------------------------------------------------------------------- #
# Release readers
# --------------------------------------------------------------------------- #
class ParentalArray(BaseModel):
    """One column of Dataset S1: its five header cells."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    array_id: str
    strain: str
    condition: str
    replicate: int
    dye: str


class SegregantArray(BaseModel):
    """One column header of Dataset S2, verbatim and parsed."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    header: str
    array_id: str
    segregant: str
    condition: str


class HeldOutSegregants(BaseModel):
    """Dataset S2 as counted: the arrays this build holds out."""

    model_config = ConfigDict(extra="forbid")

    arrays: list[SegregantArray]
    n_probes: int
    n_segregants: int
    n_numeric_cells: int
    n_blank_cells: int


def _rows(path: str | Path, name: str) -> list[list[Any]]:  # cells are str or number
    """Every row of one worksheet, cells as read (no header, no NA inference)."""
    with pd.ExcelFile(path) as book:
        if name not in book.sheet_names:
            raise ReleaseShapeError(f"{Path(path).name}: no sheet named {name!r}")
        frame = book.parse(name, header=None, dtype=object, na_filter=False)
    rows: list[list[Any]] = frame.to_numpy().tolist()
    return rows


def _is_number(cell: object) -> bool:
    return (
        isinstance(cell, (int, float))
        and not isinstance(cell, bool)
        and math.isfinite(cell)
    )


def _is_blank(cell: object) -> bool:
    return cell is None or cell == "" or (isinstance(cell, float) and math.isnan(cell))


def read_parental(
    path: str | Path,
) -> tuple[list[ParentalArray], dict[str, dict[str, float]]]:
    """Dataset S1: the 24 arrays and each array's ``{ORF: log2 ratio}``.

    Every cell of the matrix must be a number: the release reports only transcripts
    with good data in every parental array.
    """
    rows = _rows(path, PARENTAL_SHEET)
    labels = tuple(str(row[0]) for row in rows[:5])
    if labels != PARENTAL_HEADER_LABELS:
        raise ReleaseShapeError(f"Dataset S1 header rows are {labels}")
    header = [row[1:] for row in rows[:5]]
    arrays = [
        ParentalArray(
            array_id=str(name),
            strain=str(strain),
            condition=str(condition),
            replicate=int(replicate),
            dye=str(dye),
        )
        for name, strain, condition, replicate, dye in zip(*header)
    ]
    if len(arrays) != N_PARENTAL_ARRAYS or len({a.array_id for a in arrays}) != len(
        arrays
    ):
        raise ReleaseShapeError(f"Dataset S1 has {len(arrays)} array columns")
    unknown = sorted(
        {a.strain for a in arrays if a.strain not in STRAINS}
        | {a.condition for a in arrays if a.condition not in CONDITIONS}
    )
    if unknown:
        raise ReleaseShapeError(
            f"Dataset S1 names unknown strain or condition {unknown}"
        )
    values: dict[str, dict[str, float]] = {a.array_id: {} for a in arrays}
    names: list[str] = []
    for row in rows[5:]:
        name = str(row[0])
        names.append(name)
        for array, cell in zip(arrays, row[1:], strict=True):
            if not _is_number(cell):
                raise ReleaseShapeError(
                    f"Dataset S1 {name} / {array.array_id}: {cell!r} is not a number"
                )
            values[array.array_id][name] = float(cell)
    if len(names) != N_PARENTAL_TRANSCRIPTS or len(set(names)) != len(names):
        raise ReleaseShapeError(
            f"Dataset S1 has {len(names)} transcript rows, {len(set(names))} distinct"
        )
    return arrays, values


def read_segregants(path: str | Path) -> HeldOutSegregants:
    """Dataset S2, counted: every array header parsed, every cell a number or blank."""
    rows = _rows(path, SEGREGANT_SHEET)
    head = [str(v) for v in rows[0]]
    if tuple(head[:2]) != SEGREGANT_HEADER_LABELS:
        raise ReleaseShapeError(f"Dataset S2 header starts {head[:2]}")
    arrays: list[SegregantArray] = []
    for text in head[2:]:
        match = SEGREGANT_HEADER.match(text)
        if match is None:
            raise ReleaseShapeError(f"Dataset S2 array header {text!r} is not parsed")
        number, letter, segregant, condition = match.groups()
        if (letter == "E") != (condition == "ethanol"):
            raise ReleaseShapeError(f"Dataset S2 array header {text!r} disagrees")
        arrays.append(
            SegregantArray(
                header=text,
                array_id=f"{number}{letter}",
                segregant=segregant,
                condition=condition,
            )
        )
    numeric = blank = 0
    probes: set[str] = set()
    for r, row in enumerate(rows[1:], start=1):
        probes.add(str(row[0]))
        for cell in row[2:]:
            if _is_number(cell):
                numeric += 1
            elif _is_blank(cell):
                blank += 1
            else:
                raise ReleaseShapeError(f"Dataset S2 row {r + 1}: unexpected {cell!r}")
    held = HeldOutSegregants(
        arrays=arrays,
        n_probes=len(probes),
        n_segregants=len({a.segregant for a in arrays}),
        n_numeric_cells=numeric,
        n_blank_cells=blank,
    )
    per_condition = {
        c: len({a.segregant for a in arrays if a.condition == c}) for c in CONDITIONS
    }
    expected = (
        N_SEGREGANT_ARRAYS,
        N_SEGREGANT_PROBES,
        N_SEGREGANTS,
        N_SEGREGANT_VALUES,
        N_SEGREGANT_BLANKS,
    )
    found = (
        len(arrays),
        held.n_probes,
        held.n_segregants,
        held.n_numeric_cells,
        held.n_blank_cells,
    )
    if (
        found != expected
        or len(rows) - 1 != held.n_probes
        or set(per_condition.values()) != {held.n_segregants}
    ):
        raise ReleaseShapeError(
            f"Dataset S2 counts {found} (arrays, probes, segregants, numeric, blank), "
            f"expected {expected}; segregants per condition {per_condition}"
        )
    return held


def read_strain_table(path: str | Path) -> dict[str, str]:
    """Table S2: ``{strain: genotype cell}``, checked against the quoted cells."""
    rows = _rows(path, STRAINS_SHEET)
    if [str(v) for v in rows[0]] != ["Strain", "Description", "Genotype", "Reference"]:
        raise ReleaseShapeError(f"Table S2 header is {rows[0]}")
    table = {str(row[0]): str(row[2]) for row in rows[1:]}
    for strain, genotype in TABLE_S2_GENOTYPES.items():
        if table.get(strain) != genotype:
            raise ReleaseShapeError(
                f"Table S2 {strain}: genotype {table.get(strain)!r}, quoted {genotype!r}"
            )
    rm_rows = [s for s in table if s.startswith("RM")]
    by_rows = [s for s in table if re.fullmatch(r"BY\d+", s)]
    if rm_rows != [RM_TABLE_STRAIN] or tuple(by_rows) != BY_TABLE_STRAINS:
        raise ReleaseShapeError(f"Table S2 lists RM {rm_rows} and BY {by_rows}")
    return table


# --------------------------------------------------------------------------- #
# Genotype, phenotype, reference
# --------------------------------------------------------------------------- #
def by_genotype() -> Genotype:
    """BY: the ``lys2D0`` deletion both BY rows of Table S2 state, on S288C."""
    return Genotype(
        perturbations=[
            DeletionPerturbation(
                systematic_gene_name=LYS2_SYSTEMATIC,
                perturbed_gene_name="LYS2",
                description="lys2D0 as Smith 2008 Table S2 writes it for both BY "
                "strains (BY4716, BY4724); the source names no cassette",
            )
        ]
    )


def _n_replicates_gap() -> ProvenanceGap:
    return ProvenanceGap(
        field="n_replicates",
        reason=ProvenanceGapReason.not_reported_by_primary,
        note="one released value per transcript and array; the arrays carry 'spots for "
        "6,256 transcripts, with some duplicated spots' and neither the paper nor "
        "Dataset S1 states how many good spots are behind a transcript's ratio",
    )


def phenotype(ratios: dict[str, float]) -> MicroarrayExpressionRatioPhenotype:
    """One array's released log2(experimental/reference), keyed by the ``Name`` column."""
    return MicroarrayExpressionRatioPhenotype(
        expression_log2_ratio=ratios,
        measurement_type=MEASUREMENT_TYPE,
        reference_basis=REFERENCE_BASIS,
        array_platform=ARRAY_PLATFORM,
        n_replicates=None,
        provenance_gaps=[_n_replicates_gap()],
    )


GENOME_REFERENCE = ReferenceGenome(
    species="Saccharomyces cerevisiae",
    strain="S288C",
    assembly_set=SGD_S288C_R64,
    assembly_accession=SGD_S288C_R64_GENBANK_ACCESSION,
)


def reference(
    dataset_name: str, transcripts: list[str]
) -> MicroarrayExpressionRatioExperimentReference:
    """The common reference RNA: log2 ratio 0 for every released transcript."""
    return MicroarrayExpressionRatioExperimentReference(
        dataset_name=dataset_name,
        genome_reference=GENOME_REFERENCE,
        environment_reference=reference_environment(),
        phenotype_reference=phenotype(dict.fromkeys(transcripts, 0.0)),
    )


def publication() -> Publication:
    """The PLoS Biology paper."""
    return Publication(doi=PAPER_DOI, doi_url=f"https://doi.org/{PAPER_DOI}")


# --------------------------------------------------------------------------- #
# Ledger: released versus stored, with the held-out arrays
# --------------------------------------------------------------------------- #
class StoredArray(BaseModel):
    """One stored record: its index and the release columns no schema field holds."""

    model_config = ConfigDict(extra="forbid")

    index: int
    array_id: str
    strain: str
    condition: str
    replicate: int
    dye: str
    n_transcripts: int


class ReleaseLedger(BaseModel):
    """Every released array accounted for: stored or held out, with the reason."""

    model_config = ConfigDict(extra="forbid")

    citation_key: str = CITATION_KEY
    n_released_arrays: int
    n_stored_records: int
    n_held_out_arrays: int
    n_released_values: int
    n_stored_values: int
    n_held_out_values: int
    stored: list[StoredArray]
    held_out_reason: str = "genotype_not_in_release"
    held_out_rule: str = (
        "a segregant's genotype is its haplotype mosaic; the release defers it to "
        "Brem and Kruglyak 2005 (reference 21, not mirrored) and carries no marker "
        "matrix, so the perturbation is not stated (constitution principle 2)"
    )
    held_out_quote: SourcedValue = SOURCED_VALUES["genotypes_deferred"]
    held_out: HeldOutSegregants
    by_table_rows: dict[str, str]
    by_note: str = _BY_NOTE

    @model_validator(mode="after")
    def _accounted(self) -> ReleaseLedger:
        """Released equals stored plus held out, in arrays and in values."""
        if self.n_released_arrays != self.n_stored_records + self.n_held_out_arrays:
            raise ValueError("released arrays != stored + held out")
        if self.n_released_values != self.n_stored_values + self.n_held_out_values:
            raise ValueError("released values != stored + held out")
        if len(self.stored) != self.n_stored_records or len(self.held_out.arrays) != (
            self.n_held_out_arrays
        ):
            raise ValueError("ledger lists disagree with their counts")
        return self


# --------------------------------------------------------------------------- #
# Raw mirror
# --------------------------------------------------------------------------- #
def _env_data_root() -> str:
    from dotenv import load_dotenv

    load_dotenv()
    return os.environ["DATA_ROOT"]


def raw_mirror_dir(data_root: str | None = None) -> Path:
    """``$DATA_ROOT/torchcell-raw/smithGeneEnvironmentInteraction2008``."""
    return Path(data_root or _env_data_root()) / RAW_DIR_REL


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
class MicroarrayRatioSmith2008Dataset(ExperimentDataset):
    """Smith 2008 parental arrays: one record per array, 24 records.

    BY and RM11-1a in glucose and in ethanol, six replicates each, as the log2 ratio
    against the common reference RNA. The 218 segregant arrays of Dataset S2 are held
    out and counted in ``preprocess/smith2008_ledger.json`` (module docstring).
    """

    organism = Organism.scerevisiae

    def __init__(
        self,
        root: str = "data/torchcell/microarray_ratio_smith2008",
        io_workers: int = 0,
        transform: Any | None = None,
        pre_transform: Any | None = None,
        **kwargs: Any,
    ) -> None:
        """Build or load the store under ``root``."""
        super().__init__(root, io_workers, transform, pre_transform, **kwargs)

    def _data_root(self) -> str:
        """Return ``$DATA_ROOT`` (mirror, genomes tier and build trees live under it)."""
        return _env_data_root()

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
        """Datasets S1 and S2, Table S2 and Peter's six genotype files."""
        return list(RAW_FILES)

    def download(self) -> None:
        """Link the paper files (raw mirror) and Peter's files (genomes tier) into ``raw/``.

        Each paper file's manifest record must equal its module pin; each Peter file is
        verified against the genomes tier's manifest. ``process`` re-verifies all nine.
        """
        data_root = self._data_root()
        os.makedirs(self.raw_dir, exist_ok=True)
        manifest = load_manifest(data_root)
        for name, relpath in RAW_RELPATHS.items():
            check_manifest_pin(
                relpath, manifest_sha256(manifest, relpath), RAW_SHA256[name]
            )
            link_verified(
                raw_mirror_dir(data_root) / relpath,
                osp.join(self.raw_dir, name),
                RAW_SHA256[name],
            )
        link_genotype_files(self.raw_dir, data_root)
        log.info("Smith 2008 raw files linked into %s", self.raw_dir)

    def _verify_raw(self, data_root: str) -> None:
        """Verify all nine raw files before any is read."""
        peter = load_genome_manifest(PETER2018_1011, data_root)
        verify_raw_files(
            self.raw_dir,
            {
                **RAW_SHA256,
                **{name: peter.record(name).sha256 for name in GENOTYPE_FILES},
            },
        )

    @post_process
    def process(self) -> None:
        """Build one record per parental array, in the release's column order."""
        data_root = self._data_root()
        self._verify_raw(data_root)
        os.makedirs(self.preprocess_dir, exist_ok=True)
        table = read_strain_table(osp.join(self.raw_dir, STRAINS_NAME))
        arrays, values = read_parental(osp.join(self.raw_dir, PARENTAL_NAME))
        held_out = read_segregants(osp.join(self.raw_dir, SEGREGANT_NAME))

        isolates = NaturalIsolateGenotypes(
            self.raw_dir, self.preprocess_dir, [RM_PETER_ID], data_root
        )
        isolates.write_ledger(osp.join(self.preprocess_dir, GENOTYPE_LEDGER))
        genotype_of = {"BY": by_genotype(), "RM": isolates.genotype(RM_PETER_ID)}
        environment_of = {c: environment(c) for c in CONDITIONS}
        transcripts = sorted(values[arrays[0].array_id])
        reference_dump = reference(self.name, transcripts).model_dump()
        publication_dump = publication().model_dump()

        stored: list[StoredArray] = []
        env = lmdb.open(osp.join(self.processed_dir, "lmdb"), map_size=int(2e11))
        with env.begin(write=True) as txn:
            for idx, array in enumerate(arrays):
                experiment = MicroarrayExpressionRatioExperiment(
                    dataset_name=self.name,
                    genotype=genotype_of[array.strain],
                    environment=environment_of[array.condition],
                    phenotype=phenotype(values[array.array_id]),
                )
                txn.put(
                    f"{idx}".encode(),
                    pickle.dumps(
                        {
                            "experiment": experiment.model_dump(),
                            "reference": reference_dump,
                            "publication": publication_dump,
                        }
                    ),
                )
                stored.append(
                    StoredArray(
                        index=idx,
                        n_transcripts=len(values[array.array_id]),
                        **array.model_dump(),
                    )
                )
        env.close()

        n_stored_values = sum(s.n_transcripts for s in stored)
        ledger = ReleaseLedger(
            n_released_arrays=len(arrays) + len(held_out.arrays),
            n_stored_records=len(stored),
            n_held_out_arrays=len(held_out.arrays),
            n_released_values=n_stored_values + held_out.n_numeric_cells,
            n_stored_values=n_stored_values,
            n_held_out_values=held_out.n_numeric_cells,
            stored=stored,
            held_out=held_out,
            by_table_rows={s: table[s] for s in BY_TABLE_STRAINS},
        )
        with open(osp.join(self.preprocess_dir, LEDGER_NAME), "w") as f:
            f.write(ledger.model_dump_json(indent=2))
        pd.DataFrame([s.model_dump() for s in stored]).to_csv(
            osp.join(self.preprocess_dir, "data.csv"), index=False
        )
        log.info(
            "Wrote %d Smith 2008 parental records; %d segregant arrays held out",
            len(stored),
            len(held_out.arrays),
        )

    def preprocess_raw(
        self, df: pd.DataFrame, preprocess: dict[str, Any] | None = None
    ) -> pd.DataFrame:
        """Preprocessing happens inside ``process()``."""
        return df

    def create_experiment(self) -> None:
        """Records are built inside ``process()``."""
        raise NotImplementedError("records are built inside process()")


# --------------------------------------------------------------------------- #
# Verification (L0-L4) of a built store against the released workbook
# --------------------------------------------------------------------------- #
STORE_NAME = "microarray_ratio_smith2008"


def _result(
    level: Level, name: str, passed: bool, message: str, **details: Any
) -> LevelResult:
    return LevelResult(
        level=level, name=name, passed=passed, message=message, details=details
    )


def _sgd_genes(data_root: str) -> set[str]:
    """The S288C systematic-name universe the yeast expression L4 uses."""
    from torchcell.verification.runners import _sgd_gene_set

    return _sgd_gene_set(data_root)


def _profile_key(strain: str, condition: str, ratios: dict[str, float]) -> str:
    """One array's identity in the store: strain, condition and every value."""
    return repr((strain, condition, sorted(ratios.items())))


def verify_build(dataset_root: str, data_root: str | None = None) -> VerificationReport:
    """L0-L4 for a built Smith 2008 store, re-reading Dataset S1 from ``raw/``.

    - L0: every record validates as its experiment, reference and publication class.
    - L1: one record per released Dataset S1 column; every record is BY or RM in
      glucose or ethanol; each (strain, condition) holds its released array count.
    - L2: the stored profiles equal the released columns, value for value. A record
      carries no array name, so the comparison is between the two multisets of
      (strain, condition, values).
    - L3: one measurement type, reference basis and platform; the reference is log2
      ratio 0 for every released transcript; every sourced quote is verbatim in its
      pinned mirror file; the shared media, compound, gap and gene-name rules (the RM
      genotype set aside, since the isolate rules below own it).
    - L4: the share of released transcript names that are SGD systematic names, a
      finding that never gates the store.
    - The four isolate-genotype rules every natural-isolate store shares, on RM.
    """
    from pydantic import TypeAdapter

    from torchcell.sequence.natural_isolate import genotype_isolate
    from torchcell.verification.common import SharedRecordRules
    from torchcell.verification.natural_isolate_genotype import IsolateGenotypeAudit
    from torchcell.verification.runners import load_records

    data_root = data_root or _env_data_root()
    raw_dir = osp.join(dataset_root, "raw")
    workbook = osp.join(raw_dir, PARENTAL_NAME)
    verify_raw_files(raw_dir, {PARENTAL_NAME: RAW_SHA256[PARENTAL_NAME]})
    arrays, values = read_parental(workbook)
    released = Counter(
        _profile_key(a.strain, a.condition, values[a.array_id]) for a in arrays
    )
    design = Counter((a.strain, a.condition) for a in arrays)
    transcripts = sorted(values[arrays[0].array_id])
    report = VerificationReport(
        dataset_name=STORE_NAME,
        provenance=Provenance(
            source_uri=f"$DATA_ROOT/{RAW_DIR_REL}/{PARENTAL_REL}",
            citation_key=CITATION_KEY,
            sha256=RAW_SHA256[PARENTAL_NAME],
            method="Dataset S1 (raw mirror), one record per parental array column; "
            "RM genotype from Peter 2018's gene-keyed stores in the genomes tier",
            page="PLoS Biol 6:e83, Materials and Methods; Dataset S1; Table S2",
        ),
    )

    library_root = osp.join(data_root, "torchcell-library")
    audit = IsolateGenotypeAudit(
        NaturalIsolateGenotypes(
            raw_dir, osp.join(dataset_root, "preprocess"), [RM_PETER_ID], data_root
        ),
        library_root,
    )
    by_dump = by_genotype().model_dump()
    condition_of = {environment(c).model_dump_json(): c for c in CONDITIONS}
    reference_phenotype = phenotype(dict.fromkeys(transcripts, 0.0)).model_dump()
    validate_publication = TypeAdapter(Publication).validate_python
    shared = SharedRecordRules()
    records = load_records(dataset_root)
    l0_failures: list[dict[str, Any]] = []
    unplaced: list[int] = []
    stored: Counter[str] = Counter()
    stored_design: Counter[tuple[str, str]] = Counter()
    statistics: set[tuple[str, str, str]] = set()
    bad_reference: list[int] = []
    audited_rm = False
    for index, record in enumerate(records):
        experiment = record["experiment"]
        try:
            MicroarrayExpressionRatioExperiment.model_validate(experiment)
            MicroarrayExpressionRatioExperimentReference.model_validate(
                record["reference"]
            )
            validate_publication(record["publication"])
        except (ValueError, TypeError) as err:
            l0_failures.append({"index": index, "error": str(err)[:300]})
        genotype = experiment["genotype"]
        is_rm = genotype_isolate(genotype) == RM_PETER_ID
        if is_rm and not audited_rm:
            audit.add(genotype)
            audited_rm = True
        strain = "RM" if is_rm else "BY" if genotype == by_dump else None
        condition = condition_of.get(
            Environment.model_validate(experiment["environment"]).model_dump_json()
        )
        if strain is None or condition is None:
            unplaced.append(index)
            continue
        stored_phenotype = experiment["phenotype"]
        stored[
            _profile_key(
                strain, condition, dict(stored_phenotype["expression_log2_ratio"])
            )
        ] += 1
        stored_design[(strain, condition)] += 1
        statistics.add(
            (
                str(stored_phenotype["measurement_type"]),
                str(stored_phenotype["reference_basis"]),
                str(stored_phenotype["array_platform"]),
            )
        )
        if record["reference"]["phenotype_reference"] != reference_phenotype:
            bad_reference.append(index)
        shared.add(
            {
                "experiment": experiment
                if strain == "BY"
                else {**experiment, "genotype": {"perturbations": []}},
                "reference": record["reference"],
            }
        )

    n = len(records)
    report.add(
        _result(
            Level.L0,
            "structural",
            not l0_failures,
            f"{n} records validated"
            if not l0_failures
            else f"{len(l0_failures)}/{n} records failed schema validation",
            failures=l0_failures[:20],
        )
    )
    report.add(
        _result(
            Level.L1,
            "count",
            n == len(arrays),
            f"observed {n}, expected {len(arrays)} released Dataset S1 columns",
            observed=n,
            expected=len(arrays),
        )
    )
    report.add(
        _result(
            Level.L1,
            "strain_and_condition_placed",
            not unplaced,
            "every record is BY or RM in glucose or ethanol"
            if not unplaced
            else f"{len(unplaced)} records match no released strain and condition",
            indices=unplaced[:20],
        )
    )
    report.add(
        _result(
            Level.L1,
            "arrays_per_strain_and_condition",
            stored_design == design,
            f"stored {sorted(stored_design.items())}, released {sorted(design.items())}",
            stored={f"{s}|{c}": k for (s, c), k in sorted(stored_design.items())},
            released={f"{s}|{c}": k for (s, c), k in sorted(design.items())},
        )
    )
    n_missing = sum((released - stored).values())
    n_extra = sum((stored - released).values())
    report.add(
        _result(
            Level.L2,
            "released_value_fidelity",
            n_missing == 0 and n_extra == 0,
            f"every stored profile equals one released Dataset S1 column "
            f"({len(arrays)} columns x {len(transcripts)} transcripts)"
            if n_missing == 0 and n_extra == 0
            else f"{n_missing} released columns are not stored; {n_extra} stored "
            "profiles equal no released column",
            n_missing=n_missing,
            n_extra=n_extra,
        )
    )
    expected_statistic = (MEASUREMENT_TYPE, REFERENCE_BASIS, ARRAY_PLATFORM)
    report.add(
        _result(
            Level.L3,
            "measurement_type_consistent",
            statistics == {expected_statistic},
            f"{len(statistics)} (measurement type, reference basis, platform) triple(s)",
            statistics=[list(s) for s in sorted(statistics)],
        )
    )
    report.add(
        _result(
            Level.L3,
            "reference_is_the_pooled_rna_at_zero",
            not bad_reference,
            f"every reference is log2 ratio 0 for the {len(transcripts)} released "
            "transcripts"
            if not bad_reference
            else f"{len(bad_reference)} records carry another reference phenotype",
            indices=bad_reference[:20],
        )
    )
    audits = [audit_sourced_value(sv, library_root) for sv in SOURCED_VALUES.values()]
    failed = [a.details["source"] for a in audits if not a.passed]
    report.add(
        _result(
            Level.L3,
            "sourced_quotes_are_verbatim",
            not failed,
            f"{len(audits)} quotes re-read against their sha256-pinned mirror files; "
            f"{len(failed)} failed",
            failed=failed,
        )
    )
    for result in shared.results():
        report.add(result)
    for result in audit.results():
        report.add(result)
    genes = _sgd_genes(data_root)
    outside = sorted(set(transcripts) - genes)
    share = 1.0 - len(outside) / len(transcripts)
    report.add(
        _result(
            Level.L4,
            "feature_containment",
            not outside,
            f"{share:.4f} of {len(transcripts)} released transcript names are SGD "
            "R64 systematic names; the names are stored as released whatever this "
            "reads",
            share=share,
            n_outside=len(outside),
            examples=outside[:20],
        )
    )
    return report


def main() -> None:
    """Build the dev store under ``$DATA_ROOT``."""
    dataset = MicroarrayRatioSmith2008Dataset(
        root=osp.join(_env_data_root(), "data/torchcell/microarray_ratio_smith2008")
    )
    print(dataset, len(dataset))


if __name__ == "__main__":
    main()
