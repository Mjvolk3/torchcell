# torchcell/datasets/scerevisiae/keren2013
# [[torchcell.datasets.scerevisiae.keren2013]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/datasets/scerevisiae/keren2013
# Test file: tests/torchcell/datasets/scerevisiae/test_keren2013.py
"""Keren 2013 promoter activity of 859 native yeast promoters in ten conditions.

One record is ONE promoter strain's released promoter activity in ONE growth condition:
a native promoter integrated upstream of a yellow fluorescent reporter at one fixed
chromosomal locus of a common master strain, read on a plate fluorometer along the
growth curve. The genotype is the reporter the strain carries
(``PromoterDrivenGeneIntegrationPerturbation``: the measured Venus reporter with the
strain's promoter, and the constant TEF2-driven mCherry every strain shares) and the
phenotype is a ``PromoterActivityPhenotype``.

RELEASE, and what this loader consumes
--------------------------------------
``msb201359-s2.xlsx`` (the paper's supplementary tables, PMC3817408, sha256
``df8963a1...``), two sheets:

- ``Table S3``: 859 promoter rows by 10 condition columns, 8,590 cells. 8,413 cells are
  numbers and 177 are the verbatim string ``NaN``. One record per numeric cell, so
  8,413 records. A ``NaN`` cell is the release saying it holds no value for that strain
  in that condition; ``PromoterActivityPhenotype.promoter_activity`` is a required
  finite float on a served class, so those 177 cells are not records here and are
  written, one row each, to ``preprocess/unmeasured_cells.csv``.
- ``Table S1``: the library, 859 strains with the authors' ``internalID`` and the
  promoter sequence (``Seq``). It joins to Table S3 on the released ``ORF`` column, and
  the join is exact (859 = 859, the ``Alias`` column agrees on every row). 847
  sequences are upper-case ACGT and are stored on the genotype; 12 are not (two read
  ``NoSeq``, ten carry ``N`` or another non-ACGT character) and for those
  ``promoter_sequence`` is ``None`` beside a typed gap, with the released string kept
  verbatim in ``preprocess/promoters.csv``.

Values are stored as released. The release floors a value at its condition's detection
level ("If this average was below the detection level, we set the promoter activity to
the detection level."), so each condition's minimum repeats many times (0.0115 on 137
glucose cells); four cells are exactly 0 (``YDR026C`` and ``YKL222C`` in fructose and
in 1 M sorbitol), below any floor, and are stored as 0.

What the release carries that is not stored: the ``Cluster`` column of Table S3 (an
analysis output, not a measurement), the three annotation columns of Table S1 taken
from other sources (``TFIID/SAGA``, ``OPN/DPN``, ``Divergent/Unique``), the primers,
the eight promoters that failed construction (no measurement exists), and Table S9, the
E. coli promoter activities, which belong to another host and another loader.

Typed absences
--------------
- The uncertainty: "Values from 1 to 6 replicate experiments were averaged to extract
  final promoter activities and standard deviations." The standard deviations are not
  in the release.
- ``n_samples``: the replicate count is a range (1 to 6) with no per-cell column and no
  companion statistic to back-solve it from.
- ``placement``: the master-strain construct is described in words and deferred to
  Zeevi 2011; no construct sequence is deposited with this paper.

Conditions
----------
Table S2 lists the ten media. Its ``Name`` column does not match Table S3's headers on
two rows (``AA starvation`` for ``Glucose lacking amino acids``; a second ``Sorbitol
1M`` whose description is the galactose medium lacking amino acids), so the join is on
the DESCRIPTION, written out in :data:`CONDITIONS`, with each description quoted
verbatim.

The reference of a record restates the record's own reading on the pinned strain: the
release names no control arm (each of the ten conditions is a condition in its own
right, and no reading of the promoterless master strain is released).
"""

from __future__ import annotations

import logging
import math
import os
import os.path as osp
import pickle
import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Any, Final

import lmdb
import openpyxl
import pandas as pd
from pydantic import BaseModel
from tqdm import tqdm

from torchcell.data import ExperimentDataset, Organism, post_process, verify_raw_files
from torchcell.datamodels.compound_identity import resolved_compound
from torchcell.datamodels.schema import (
    ComponentDefinition,
    Compound,
    Concentration,
    ConcentrationUnit,
    Environment,
    EnvironmentPerturbationType,
    Experiment,
    ExperimentReference,
    Genotype,
    Localization,
    Media,
    MediaComponent,
    MediaComponentRole,
    PromoterActivityExperiment,
    PromoterActivityExperimentReference,
    PromoterActivityPhenotype,
    PromoterDrivenGeneIntegrationPerturbation,
    Publication,
    ReferenceGenome,
    ReporterReadout,
    SmallMoleculePerturbation,
    Temperature,
)
from torchcell.datasets.dataset_registry import register_dataset
from torchcell.literature.manifest import sha256_file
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

log = logging.getLogger(__name__)

CITATION_KEY = "kerenPromotersMaintainTheir2013"
PAPER_DOI = "10.1038/msb.2013.59"
PAPER_TITLE = (
    "Promoters maintain their relative activity levels under different growth "
    "conditions"
)
DATASET_ROOT_REL = "data/torchcell/promoter_reporter_keren2013"

#: The supplementary workbook as the raw mirror holds it, and its recorded source.
TABLES_NAME = "si2.xlsx"
TABLES_REL = f"si/{TABLES_NAME}"
TABLES_SHA256 = "df8963a15f24b4f0892fb72c28f00524ca13108f40998e8d8d35df2cdf8359cc"
TABLES_URL = "https://pmc-oa-opendata.s3.amazonaws.com/PMC3817408.1/msb201359-s2.xlsx"

#: The raw files the loader reads, with the sha256 each build verifies.
RAW_FILES: dict[str, str] = {TABLES_NAME: TABLES_SHA256}

LIBRARY_SHEET = "Table S1"
MEDIA_SHEET = "Table S2"
ACTIVITY_SHEET = "Table S3"
LIBRARY_HEADER = (
    "ORF",
    "internalID",
    "Alias",
    "TFIID/SAGA*",
    "OPN/DPN**",
    "Divergent/Unique***",
    "Seq",
    "Fw primer",
    "Rv primer",
)
ACTIVITY_ID_HEADER = ("Alias", "ORF")
#: The cell the release writes where it holds no value.
RELEASED_ABSENT_CELL = "NaN"

EXPECTED_PROMOTERS = 859
EXPECTED_CELLS = 8590
EXPECTED_RECORDS = 8413
EXPECTED_UNMEASURED_CELLS = 177

STRAIN = "Y8205"
REPORTER_GENE = "Venus"
CONTROL_REPORTER_GENE = "mCherry"
CONTROL_PROMOTER = "TEF2"
INTEGRATION_LOCUS = "HIS3 locus"
CONSTRUCT_NAME = (
    "ADH1 terminator - mCherry - TEF2 promoter - Venus - ADH1 terminator - Nat1"
)
#: Venus and mCherry are engineered fluorescent proteins; the paper names no organism.
REPORTER_SOURCE_ORGANISM = "synthetic construct"
GENE_NAMESPACE: Final = "scerevisiae_s288c_sgd_systematic"
READOUT = ReporterReadout.plate_reader_fluorescence
ACTIVITY_UNITS = (
    "YFP fluorescence production per OD unit in the window of maximal growth "
    "(background-subtracted, arbitrary fluorescence units), scaled per plate to the "
    "RPL3 calibration strain and averaged over replicate plates; a value below the "
    "condition's detection level is released as the detection level. The paper "
    "defines the rate per second and the supplement also describes a per-doubling-"
    "time form; Table S3 does not say which of the two it tabulates"
)

_PAPER = Provenance(
    source_uri="paper.md",
    citation_key=CITATION_KEY,
    sha256="0f9b0d960e17a01e2852ddc416ef0140c58076377ec6285f006c468de96d1dff",
    method="MinerU OCR of the published PDF (mirror)",
)
_SI = Provenance(
    source_uri="si/si1.md",
    citation_key=CITATION_KEY,
    sha256="db0884efb5028f06b108ce35ddc8a382012f06340fef55958299a1c4d79df672",
    method="MinerU OCR of the Supplementary Information PDF (mirror)",
)


def _tables(page: str) -> Provenance:
    """A cell of the supplementary workbook, in the raw mirror."""
    return Provenance(
        source_uri=TABLES_REL,
        citation_key=CITATION_KEY,
        sha256=TABLES_SHA256,
        method="cell text read with openpyxl from the raw-mirror workbook",
        page=page,
    )


#: Every schema value this loader hardcodes, each with the verbatim quote behind it.
SOURCED_VALUES: dict[str, SourcedValue] = {
    "strain": SourcedValue(
        value=STRAIN,
        provenance=_SI,
        quote=(
            "we used a master strain, based on Y8205, containing a construct of ADH1 "
            "terminator - mCherry - TEF2 promoter - Venus - ADH1 terminator - Nat1 on "
            "chromosome 15"
        ),
        note="the host, the reporter (Venus) and the construct every strain carries",
    ),
    "integration_locus": SourcedValue(
        value=INTEGRATION_LOCUS,
        provenance=_PAPER,
        quote=(
            "Every promoter is integrated into the HIS3 locus upstream of a yellow "
            "fluorescent reporter (YFP)"
        ),
        note="HIS3 is on chromosome XV, the chromosome the supplement names",
    ),
    "control_reporter": SourcedValue(
        value=f"{CONTROL_REPORTER_GENE} driven by the {CONTROL_PROMOTER} promoter",
        provenance=_SI,
        quote=(
            "A second mCherry reporter, driven by the constitutive TEF2 promoter was "
            "integrated to the same genomic location"
        ),
    ),
    "promoter_source": SourcedValue(
        value="BY4741 genomic DNA",
        provenance=_SI,
        quote=(
            "Desired promoters were amplified by PCR from genomic DNA of BY4741 yeast "
            "strain, linked to a URA3 selection marker and integrated into the genome "
            "by homologous recombination"
        ),
        note="the promoter bases are BY4741's; the URA3 marker rides with the insert",
    ),
    "promoter_definition": SourcedValue(
        value="TrSS to the end of the upstream gene, truncated to 1 kbp",
        provenance=_SI,
        quote=(
            "Promoter sequences were defined as the genomic region located between the "
            "translation start site (TrSS) and the end of the upstream neighboring "
            "gene. Sequences larger than 1 kbp were truncated to 1 kbp to facilitate "
            "cloning."
        ),
    ),
    "library_size": SourcedValue(
        value=EXPECTED_PROMOTERS,
        provenance=_SI,
        quote=(
            "In total, 867 strains were designed, and 859 were successfully "
            "constructed and measured"
        ),
    ),
    "temperature": SourcedValue(
        value=30.0,
        provenance=_SI,
        quote=(
            "were grown at $30^{\\circ}\\mathrm{C}$ for at least 16 hours in 96-well "
            "plates while being measured"
        ),
        note="every condition except 'Growth at 39o', whose Table S2 row states 39",
    ),
    "readout": SourcedValue(
        value=READOUT.value,
        provenance=_SI,
        quote=(
            "Measurements were carried out every 20 minutes using a robotic system "
            "(Tecan Freedom EVO) with a plate reader (Tecan Infinite F500)"
        ),
    ),
    "activity_units": SourcedValue(
        value="YFP production rate per OD unit per second",
        provenance=_PAPER,
        quote="calculate the YFP production rate per OD unit per second",
    ),
    "activity_units_doubling_time": SourcedValue(
        value="per OD per doubling time",
        provenance=_SI,
        quote=(
            "To obtain promoter activities per OD per doubling time, values were "
            "multiplied by the average doubling time."
        ),
        note="the second form the supplement describes; Table S3 names neither",
    ),
    "averaging": SourcedValue(
        value="mean over measurement plates",
        provenance=_SI,
        quote=(
            "For each strain in every condition, we took the final promoter activity "
            "levels to be the average of the strain across all measurement plates."
        ),
    ),
    "detection_floor": SourcedValue(
        value="values below the detection level are set to it",
        provenance=_SI,
        quote=(
            "If this average was below the detection level, we set the promoter "
            "activity to the detection level."
        ),
    ),
    "replicate_range": SourcedValue(
        value="1-6",
        provenance=_SI,
        quote=(
            "Measurements of each plate at every growth conditions were repeated 1-6 "
            "times."
        ),
        note="a range with no per-cell column, so n_samples is a typed gap",
    ),
    "uncertainty_computed_not_released": SourcedValue(
        value="standard deviations were computed",
        provenance=_PAPER,
        quote=(
            "Values from 1 to 6 replicate experiments were averaged to extract final "
            "promoter activities and standard deviations."
        ),
        note="Table S3 carries the averages only",
    ),
}


# --------------------------------------------------------------------------- #
# Conditions: Table S3's ten columns, each joined to its Table S2 description
# --------------------------------------------------------------------------- #
_PCT = ConcentrationUnit.percent
_GL = ConcentrationUnit.g_per_l
_PERCENT_NOTE = "the source writes '%' with no w/v or v/v basis"

_SCD_DESCRIPTION = (
    "Synthetic complete media (6.9 g/L yeast nitrogen base (YNB), 1.6 g/L amino "
    "acids) with 2% glucose"
)


class Condition(BaseModel):
    """One Table S3 column and the Table S2 row that describes its medium."""

    header: str
    media_name: str
    description: str
    carbon: str
    synthetic_complete: bool = True
    supplement: str | None = None
    temperature_c: float = 30.0


CONDITIONS: tuple[Condition, ...] = (
    Condition(
        header="Glucose",
        media_name="Glucose (SCD)",
        description=_SCD_DESCRIPTION,
        carbon="glucose",
    ),
    Condition(
        header="Fructose",
        media_name="Fructose",
        description="Synthetic complete media with 2% fructose",
        carbon="fructose",
    ),
    Condition(
        header="Sorbitol 1M",
        media_name="Sorbitol 1M",
        description=(
            "Synthetic complete media with 2% glucose, supplemented with sorbitol to "
            "a final concentration of 1M"
        ),
        carbon="glucose",
        supplement="sorbitol",
    ),
    Condition(
        header="Growth at 39o",
        media_name="Growth at 39oC",
        description=(
            "Synthetic complete media with 2% glucose. Cells were grown at 39oc"
        ),
        carbon="glucose",
        temperature_c=39.0,
    ),
    Condition(
        header="NaCl 1M",
        media_name="NaCl 1M",
        description=(
            "Synthetic complete media with 2% glucose, supplemented with NaCl to a "
            "final concentration of 1M"
        ),
        carbon="glucose",
        supplement="NaCl",
    ),
    Condition(
        header="Glucose lacking amino acids",
        media_name="AA starvation",
        description="YNB supplemented with leucine and histidine, with 2% glucose.",
        carbon="glucose",
        synthetic_complete=False,
    ),
    Condition(
        header="Galactose lacking amino acids",
        media_name="Sorbitol 1M",
        description="YNB supplemented with leucine and histidine, with 2% galactose.",
        carbon="galactose",
        synthetic_complete=False,
    ),
    Condition(
        header="Galactose",
        media_name="Galactose",
        description="Synthetic complete media with 2% galactose",
        carbon="galactose",
    ),
    Condition(
        header="Glycerol",
        media_name="Glycerol",
        description="Synthetic complete media with 2% glycerol",
        carbon="glycerol",
    ),
    Condition(
        header="Ethanol",
        media_name="Ethanol",
        description="Synthetic complete media with 2% ethanol",
        carbon="ethanol",
    ),
)
CONDITION_HEADERS: tuple[str, ...] = tuple(c.header for c in CONDITIONS)


def _stated(condition: Condition) -> SourcedValue:
    """The condition's own Table S2 description, verbatim."""
    return SourcedValue(
        value=condition.header,
        provenance=_tables(f"{MEDIA_SHEET}, row named {condition.media_name!r}"),
        quote=condition.description,
        note=f"Table S3 column {condition.header!r}, joined on the description",
    )


_SCD_RECIPE = SourcedValue(
    value="YNB 6.9 g/L, amino acids 1.6 g/L",
    provenance=_tables(f"{MEDIA_SHEET}, row named 'Glucose (SCD)'"),
    quote=_SCD_DESCRIPTION,
    note="the one row that prints the synthetic complete recipe; the other rows "
    "name the medium 'Synthetic complete media' or 'YNB' and state no amounts",
)


def _mixture(
    name: str, role: MediaComponentRole, grams: float | None
) -> MediaComponent:
    """A preparation the source names by its bottle, with the amount when stated."""
    return MediaComponent(
        compound=Compound(name=name),
        role=role,
        concentration=None if grams is None else Concentration(value=grams, unit=_GL),
        definition=ComponentDefinition.composition_deferred,
        provenance=[_SCD_RECIPE],
        note=None
        if grams is not None
        else "named in this row without an amount; the amount is printed only for "
        "synthetic complete medium",
    )


def condition_media(condition: Condition) -> Media:
    """The medium of one condition, built from what its Table S2 row states."""
    stated = _stated(condition)
    carbon = MediaComponent(
        compound=resolved_compound(condition.carbon),
        role=MediaComponentRole.carbon_source,
        concentration=Concentration(value=2.0, unit=_PCT),
        provenance=[stated],
        note=_PERCENT_NOTE,
    )
    if condition.synthetic_complete:
        return Media(
            name=f"Keren 2013 synthetic complete, 2% {condition.carbon}",
            state="liquid",
            is_synthetic=True,
            base_medium="SC",
            components=[
                _mixture("yeast nitrogen base (YNB)", MediaComponentRole.other, 6.9),
                _mixture("amino acids", MediaComponentRole.amino_acid, 1.6),
                carbon,
            ],
            provenance=[_SCD_RECIPE, stated],
        )
    return Media(
        name=f"Keren 2013 YNB + leucine + histidine, 2% {condition.carbon}",
        state="liquid",
        is_synthetic=True,
        base_medium="YNB",
        components=[
            _mixture("yeast nitrogen base (YNB)", MediaComponentRole.other, None),
            *(
                MediaComponent(
                    compound=resolved_compound(amino_acid),
                    role=MediaComponentRole.amino_acid,
                    concentration=None,
                    provenance=[stated],
                    note="named without an amount",
                )
                for amino_acid in ("leucine", "histidine")
            ),
            carbon,
        ],
        provenance=[stated],
    )


def condition_environment(condition: Condition) -> Environment:
    """The medium, the temperature and the 1 M osmolyte when the row states one."""
    perturbations: list[EnvironmentPerturbationType] = (
        []
        if condition.supplement is None
        else [
            SmallMoleculePerturbation(
                compound=resolved_compound(condition.supplement),
                concentration=Concentration(value=1.0, unit=ConcentrationUnit.molar),
            )
        ]
    )
    return Environment(
        media=condition_media(condition),
        temperature=Temperature(value=condition.temperature_c),
        perturbations=perturbations,
    )


# --------------------------------------------------------------------------- #
# Reading the workbook
# --------------------------------------------------------------------------- #
class SheetLayoutError(ValueError):
    """The workbook is not laid out the way the pinned release is."""


def raw_mirror_dir(data_root: str | None = None) -> Path:
    """``$DATA_ROOT/torchcell-raw/<citation key>/``, the deposit this loader reads."""
    base = data_root or os.environ["DATA_ROOT"]
    return Path(base) / "torchcell-raw" / CITATION_KEY


def _sheet_rows(path: str | Path, sheet: str) -> list[tuple[Any, ...]]:
    workbook = openpyxl.load_workbook(path, read_only=True)
    rows = list(workbook[sheet].iter_rows(values_only=True))
    workbook.close()
    return rows


def read_library(path: str | Path) -> pd.DataFrame:
    """Table S1: one row per constructed strain, every cell verbatim.

    The strain block starts on the third row and ends at the first blank row; what
    follows it (the promoters that failed construction, the footnotes) is not a strain.
    ``internalID`` is an integer cell on some rows and a string on others, and is kept
    as its string form.
    """
    rows = _sheet_rows(path, LIBRARY_SHEET)
    header = tuple(rows[1][: len(LIBRARY_HEADER)])
    if header != LIBRARY_HEADER:
        raise SheetLayoutError(f"{LIBRARY_SHEET} header is {header!r}")
    records: list[dict[str, str]] = []
    for row in rows[2:]:
        if row[0] is None:
            break
        if row[1] is None or row[2] is None or row[6] is None:
            raise SheetLayoutError(f"{LIBRARY_SHEET} row {row[0]!r} has a blank cell")
        records.append(
            {
                "orf": str(row[0]),
                "internal_id": str(row[1]),
                "alias": str(row[2]),
                "released_sequence": str(row[6]),
            }
        )
    library = pd.DataFrame.from_records(records)
    for column in ("orf", "internal_id"):
        if library[column].duplicated().any():
            raise SheetLayoutError(f"{LIBRARY_SHEET} repeats a value of {column}")
    return library


def read_activities(path: str | Path) -> pd.DataFrame:
    """Table S3 in long form: one row per (promoter, condition) cell, in sheet order.

    ``activity`` is the released number, or NaN where the cell is the verbatim string
    :data:`RELEASED_ABSENT_CELL`. Any other cell content raises.
    """
    rows = _sheet_rows(path, ACTIVITY_SHEET)
    width = 2 + len(CONDITION_HEADERS)
    header = tuple(rows[1][:width])
    if header != (*ACTIVITY_ID_HEADER, *CONDITION_HEADERS):
        raise SheetLayoutError(f"{ACTIVITY_SHEET} header is {header!r}")
    records: list[dict[str, Any]] = []
    for row in rows[2:]:
        if row[0] is None or row[1] is None:
            raise SheetLayoutError(f"{ACTIVITY_SHEET} has a row with no promoter")
        for header_name, cell in zip(CONDITION_HEADERS, row[2:width], strict=True):
            if isinstance(cell, bool) or not isinstance(cell, int | float | str):
                raise SheetLayoutError(
                    f"{ACTIVITY_SHEET} {row[1]!r} / {header_name!r} holds {cell!r}"
                )
            if isinstance(cell, str):
                if cell != RELEASED_ABSENT_CELL:
                    raise SheetLayoutError(
                        f"{ACTIVITY_SHEET} {row[1]!r} / {header_name!r} holds {cell!r}"
                    )
                value = math.nan
            else:
                value = float(cell)
            records.append(
                {
                    "alias": str(row[0]),
                    "orf": str(row[1]),
                    "condition": header_name,
                    "activity": value,
                }
            )
    activities = pd.DataFrame.from_records(records)
    if activities.duplicated(["orf", "condition"]).any():
        raise SheetLayoutError(f"{ACTIVITY_SHEET} repeats an ORF")
    return activities


def read_release(path: str | Path) -> pd.DataFrame:
    """Table S3's cells with each strain's Table S1 identifier and sequence.

    The two sheets must list the same ORFs under the same aliases; a strain in one and
    not the other raises, because a silent inner join would lose its cells.
    """
    library = read_library(path)
    activities = read_activities(path)
    measured = activities[["orf", "alias"]].drop_duplicates()
    paired = measured.merge(library, on="orf", how="outer", suffixes=("", "_library"))
    if len(paired) != len(library) or paired.isna().any(axis=None):
        raise SheetLayoutError(
            f"{LIBRARY_SHEET} and {ACTIVITY_SHEET} do not list the same ORFs"
        )
    if (paired["alias"] != paired["alias_library"]).any():
        raise SheetLayoutError(
            f"{LIBRARY_SHEET} and {ACTIVITY_SHEET} disagree on an alias"
        )
    release = activities.merge(
        library[["orf", "internal_id", "released_sequence"]],
        on="orf",
        how="left",
        validate="many_to_one",
    )
    counts = (
        release["orf"].nunique(),
        len(release),
        int(release["activity"].notna().sum()),
        int(release["activity"].isna().sum()),
    )
    expected = (
        EXPECTED_PROMOTERS,
        EXPECTED_CELLS,
        EXPECTED_RECORDS,
        EXPECTED_UNMEASURED_CELLS,
    )
    if counts != expected:
        raise SheetLayoutError(
            f"release counts (promoters, cells, numeric, {RELEASED_ABSENT_CELL}) are "
            f"{counts}, expected {expected}"
        )
    return release


# --------------------------------------------------------------------------- #
# Records
# --------------------------------------------------------------------------- #
def placement_gap() -> ProvenanceGap:
    """The typed absence of a construct sequence for the integrated reporter."""
    return ProvenanceGap(
        field="placement",
        reason=ProvenanceGapReason.deferred_pending_source_review,
        looked_in=_SI,
        note=(
            "the supplement describes the master-strain construct in words ('ADH1 "
            "terminator - mCherry - TEF2 promoter - Venus - ADH1 terminator - Nat1 on "
            "chromosome 15') and defers strain construction to Zeevi et al, 2011; no "
            "construct sequence is deposited with this paper, so closing the gap "
            "means sourcing it from that cited paper"
        ),
    )


def sequence_gap(released: str) -> ProvenanceGap:
    """The typed absence of a storable promoter sequence for one strain."""
    if released == "NoSeq":
        reason = ProvenanceGapReason.not_released_by_primary
        note = "Table S1 writes 'NoSeq' in this strain's Seq cell"
    else:
        reason = ProvenanceGapReason.deferred_pending_source_review
        other = sorted(set(released) - set("ACGT"))
        note = (
            f"Table S1 releases a {len(released)}-character Seq carrying "
            f"{other} beside ACGT; promoter_sequence holds unambiguous upper-case "
            "DNA only, so the released string is kept verbatim in "
            "preprocess/promoters.csv and not on the record"
        )
    return ProvenanceGap(
        field="promoter_sequence",
        reason=reason,
        looked_in=_tables(f"{LIBRARY_SHEET}, column Seq"),
        note=note,
    )


def storable_sequence(released: str) -> str | None:
    """The released sequence when it is upper-case ACGT, otherwise ``None``."""
    return released if released and not set(released) - set("ACGT") else None


def control_reporter() -> PromoterDrivenGeneIntegrationPerturbation:
    """The TEF2-driven mCherry every library strain carries beside the reporter."""
    return PromoterDrivenGeneIntegrationPerturbation(
        systematic_gene_name=CONTROL_REPORTER_GENE,
        perturbed_gene_name=CONTROL_REPORTER_GENE,
        gene_namespace=GENE_NAMESPACE,
        source_organism=REPORTER_SOURCE_ORGANISM,
        is_heterologous=True,
        localization=Localization.chromosomal_integration,
        construct_name=CONSTRUCT_NAME,
        integration_locus=INTEGRATION_LOCUS,
        placement=None,
        provenance_gaps=[placement_gap()],
        promoter_name=CONTROL_PROMOTER,
    )


def reporter_genotype(alias: str, released_sequence: str) -> Genotype:
    """The strain: Venus driven by this promoter, and the shared mCherry control."""
    sequence = storable_sequence(released_sequence)
    gaps = [placement_gap()]
    if sequence is None:
        gaps.append(sequence_gap(released_sequence))
    return Genotype(
        perturbations=[
            PromoterDrivenGeneIntegrationPerturbation(
                systematic_gene_name=REPORTER_GENE,
                perturbed_gene_name=REPORTER_GENE,
                gene_namespace=GENE_NAMESPACE,
                source_organism=REPORTER_SOURCE_ORGANISM,
                is_heterologous=True,
                localization=Localization.chromosomal_integration,
                construct_name=CONSTRUCT_NAME,
                integration_locus=INTEGRATION_LOCUS,
                placement=None,
                provenance_gaps=gaps,
                promoter_name=alias,
                promoter_sequence=sequence,
            ),
            control_reporter(),
        ]
    )


_UNCERTAINTY_GAP_NOTE = (
    "the paper says the replicate values 'were averaged to extract final promoter "
    "activities and standard deviations'; Table S3 releases the averages only"
)
_SAMPLE_GAP_NOTE = (
    "'Measurements of each plate at every growth conditions were repeated 1-6 times': "
    "a range, with no per-cell replicate count in the release and no companion "
    "statistic to back-solve one from"
)


def phenotype_gaps() -> list[ProvenanceGap]:
    """The typed absences every record carries: the uncertainty and the replicates."""
    return [
        ProvenanceGap(
            field="promoter_activity_uncertainty",
            reason=ProvenanceGapReason.not_released_by_primary,
            looked_in=_PAPER,
            note=_UNCERTAINTY_GAP_NOTE,
        ),
        ProvenanceGap(
            field="promoter_activity_uncertainty_type",
            reason=ProvenanceGapReason.not_released_by_primary,
            looked_in=_PAPER,
            note=_UNCERTAINTY_GAP_NOTE,
        ),
        ProvenanceGap(
            field="n_samples",
            reason=ProvenanceGapReason.not_reported_by_primary,
            looked_in=_SI,
            note=_SAMPLE_GAP_NOTE,
        ),
        ProvenanceGap(
            field="sample_unit",
            reason=ProvenanceGapReason.not_reported_by_primary,
            looked_in=_SI,
            note=_SAMPLE_GAP_NOTE,
        ),
    ]


def reading_id(condition: str, internal_id: str) -> str:
    """The release's own identifier of one reading: its condition and library strain.

    The release averages a strain over its measurement plates, so no plate well
    survives; the strain's Table S1 ``internalID`` is the authors' own identifier of the
    library position, and with the condition it names one Table S3 cell.
    """
    return f"{condition}|{internal_id}"


def activity_phenotype(
    value: float, alias: str, orf: str, condition: str, internal_id: str
) -> PromoterActivityPhenotype:
    """One Table S3 cell, as released."""
    return PromoterActivityPhenotype(
        promoter_activity=value,
        promoter_name=alias,
        promoter_gene=orf,
        readout=READOUT,
        reporter_gene=REPORTER_GENE,
        activity_units=ACTIVITY_UNITS,
        well_id=reading_id(condition, internal_id),
        provenance_gaps=phenotype_gaps(),
    )


@register_dataset
class PromoterReporterKeren2013Dataset(ExperimentDataset):
    """Keren 2013 promoter activity of 859 native yeast promoters in ten conditions."""

    organism = Organism.scerevisiae

    def __init__(
        self,
        root: str = DATASET_ROOT_REL,
        io_workers: int = 0,
        transform: Callable[..., Any] | None = None,
        pre_transform: Callable[..., Any] | None = None,
        **kwargs: Any,
    ) -> None:
        """Initialize the dataset; no genome is needed (names are stored as released)."""
        super().__init__(root, io_workers, transform, pre_transform, **kwargs)

    @property
    def experiment_class(self) -> type[Experiment]:
        """Experiment schema class produced by this dataset."""
        return PromoterActivityExperiment

    @property
    def reference_class(self) -> type[ExperimentReference]:
        """Experiment-reference schema class produced by this dataset."""
        return PromoterActivityExperimentReference

    @property
    def raw_file_names(self) -> list[str]:
        """The supplementary workbook."""
        return list(RAW_FILES)

    def download(self) -> None:
        """Copy the workbook from the raw mirror into ``raw_dir`` and verify its sha256."""
        os.makedirs(self.raw_dir, exist_ok=True)
        dest = Path(self.raw_dir) / TABLES_NAME
        if dest.exists():
            return
        src = raw_mirror_dir() / TABLES_REL
        if not src.exists():
            raise RuntimeError(
                f"raw mirror file not found: {src} (recorded source {TABLES_URL})"
            )
        if sha256_file(src) != RAW_FILES[TABLES_NAME]:
            raise RuntimeError(f"{src} does not have the recorded sha256")
        shutil.copy2(src, dest)
        log.info("copied %s (sha256 %s)", dest, RAW_FILES[TABLES_NAME])

    @post_process
    def process(self) -> None:
        """Build one record per numeric Table S3 cell and write the LMDB."""
        verify_raw_files(self.raw_dir, RAW_FILES)
        release = read_release(Path(self.raw_dir) / TABLES_NAME)
        measured = release[release["activity"].notna()].reset_index(drop=True)
        unmeasured = release[release["activity"].isna()]

        publication = Publication(doi=PAPER_DOI, doi_url=f"https://doi.org/{PAPER_DOI}")
        genome_reference = ReferenceGenome(
            species="Saccharomyces cerevisiae",
            strain=STRAIN,
            assembly_set=SGD_S288C_R64,
            assembly_accession=SGD_S288C_R64_GENBANK_ACCESSION,
        )
        environments = {c.header: condition_environment(c) for c in CONDITIONS}
        pub_dump = publication.model_dump()

        os.makedirs(self.preprocess_dir, exist_ok=True)
        os.makedirs(self.processed_dir, exist_ok=True)
        lmdb_env = lmdb.open(osp.join(self.processed_dir, "lmdb"), map_size=int(1e12))
        with lmdb_env.begin(write=True) as txn:
            for index, row in enumerate(
                tqdm(
                    measured.itertuples(index=False),
                    total=len(measured),
                    desc="keren2013",
                )
            ):
                condition = str(row.condition)
                env = environments[condition]
                reading = activity_phenotype(
                    float(row.activity),  # type: ignore[arg-type]
                    str(row.alias),
                    str(row.orf),
                    condition,
                    str(row.internal_id),
                )
                experiment = PromoterActivityExperiment(
                    dataset_name=self.name,
                    genotype=reporter_genotype(
                        str(row.alias), str(row.released_sequence)
                    ),
                    environment=env,
                    phenotype=reading,
                )
                reference = PromoterActivityExperimentReference(
                    dataset_name=self.name,
                    genome_reference=genome_reference,
                    environment_reference=env.model_copy(),
                    phenotype_reference=reading,
                )
                txn.put(
                    f"{index}".encode(),
                    pickle.dumps(
                        {
                            "experiment": experiment.model_dump(),
                            "reference": reference.model_dump(),
                            "publication": pub_dump,
                        }
                    ),
                )
        lmdb_env.close()

        columns = ["orf", "alias", "internal_id", "condition", "activity"]
        measured[columns].to_csv(osp.join(self.preprocess_dir, "data.csv"), index=False)
        unmeasured[columns[:-1]].to_csv(
            osp.join(self.preprocess_dir, "unmeasured_cells.csv"), index=False
        )
        promoters = release.drop_duplicates("orf")[
            ["orf", "alias", "internal_id", "released_sequence"]
        ]
        promoters.assign(
            sequence_stored=[
                storable_sequence(s) is not None for s in promoters["released_sequence"]
            ]
        ).to_csv(osp.join(self.preprocess_dir, "promoters.csv"), index=False)
        log.info(
            "Wrote %d Keren 2013 promoter-activity records to LMDB; %d %s cells",
            len(measured),
            len(unmeasured),
            RELEASED_ABSENT_CELL,
        )

    def preprocess_raw(
        self, df: pd.DataFrame, preprocess: dict[str, Any] | None = None
    ) -> pd.DataFrame:
        """Preprocessing happens inside ``process`` for this dataset."""
        return df

    def create_experiment(self) -> None:
        """Experiment construction is inline in ``process`` for this dataset."""
        raise NotImplementedError


def run_verification(data_root: str | None = None) -> Any:
    """Run the promoter-activity verifier (L0-L4) on the built dev LMDB."""
    from torchcell.verification.runners import (
        _write_report,
        verify_promoter_activity_dataset,
    )

    base = data_root or os.environ["DATA_ROOT"]
    root = osp.join(base, DATASET_ROOT_REL)
    report = verify_promoter_activity_dataset(
        "promoter_reporter_keren2013", base, abs_root=root
    )
    _write_report(report, osp.join(root, "preprocess"))
    return report
