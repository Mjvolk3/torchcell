# torchcell/datasets/scerevisiae/handfield2013
# [[torchcell.datasets.scerevisiae.handfield2013]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/datasets/scerevisiae/handfield2013
# Test file: tests/torchcell/datasets/scerevisiae/test_handfield2013.py
"""Handfield 2013: per-object image features of the RFP-marked yeast GFP collection.

Handfield, Chong, Simmons, Andrews and Moses 2013 (PLoS Comput Biol 9:e1003085, doi
10.1371/journal.pcbi.1003085) imaged the yeast ORF-GFP collection, each strain also
carrying an RFP cell marker, by confocal microscopy, segmented every image on the RFP
channel with their own pipeline, and measured the GFP signal of every identified
object. The paper's supplementary tables hold analysis outputs only (class-profile
distances, enrichment P-values, a 95-protein annotation list); the measurements are
the "Complete Cell Feature Table" the Data and code availability section points to on
the authors' lab page.

One dataset class, ``ObjectFeaturesHandfield2013Dataset``: one record per row of that
table, that is one identified object of one well.

- Released: 4,015 well files, 1,818,979 object rows, 103 columns each. The authors'
  ``Table_Summary.txt`` names the strain of each well and counts its objects by class,
  and the per-class counts of every well file equal its summary row (checked at build
  time): 406,351 mother-bud pairs (406,351 ``m`` and 406,351 ``b`` rows), 298,166 lone
  cells, 197,688 daughter cells and 510,423 artifacts.
- Stored: 1,815,851 records, the rows of the 4,006 wells whose strain the summary
  names (4,005 distinct ORFs; YBR163W is in two wells and both are kept).
- Held out: 3,128 rows of 9 wells whose ``ORF`` and ``Name`` cells are ``-------``.
  The release does not state which protein is tagged there, so the perturbation has
  no identity (constitution principle 2). The wells and their row counts are written
  to ``preprocess/dropped_records.json``.

Artifact rows (``Cell_type`` ``a``) are stored: they are released rows of a named
strain, and the class the pipeline gave them is on the record (``object_class``), so
a consumer filters them the way the authors' own "Artifact Filtered Feature Table"
does, and nothing is filtered here.

A record's phenotype is a ``MorphologyPhenotype`` of the assay
``handfield2013_gfp_collection_object_features``: 100 of the 103 columns keyed by
their released header, with ``FrameID``, ``CellID`` and ``Cell_type`` as the record's
identity (``replicate_id`` is ``<PlateId>:<FrameID>:<CellID>``, ``object_class`` the
cell type). A ``nan`` cell is a feature the pipeline did not determine for that object
(the bud-neck distances of an unbudded cell are the bulk of them) and is absent from
the record rather than stored; ``inf`` and ``-inf`` are released numbers and are kept.
The header repeats ``Ramanujan``; the second is keyed ``Ramanujan.1``.

Identifiers are stored as released: the ``ORF`` cell is the systematic name and the
``Name`` cell the gene name on a ``MarkedAllelePerturbation`` with tag ``GFP``. No
genome or synonym table is consulted.

The reference is one object for the whole dataset and its phenotype is a typed gap:
every imaged strain carries a GFP fusion and no untagged strain was imaged, so no
measurement exists to stand beside a tagged object.

Not modeled per record, and stated here instead: the RFP marker every strain carries
("a tdTomato [53] fluorescent protein from the constitutive RPL39 promoter, integrated
at the HO locus"), the same choice the Chong 2015 loader makes for the same marker.
The paper states no growth medium, growth phase or temperature; each is a typed gap.

Raw files are Internet Archive captures of the authors' lab-page files (the lab host
answers HTTP 404), in ``$DATA_ROOT/torchcell-raw/<citation key>/data/`` with their
retrieval records in that mirror's ``manifest.json``, sha256-pinned below.
"""

from __future__ import annotations

import logging
import os
import os.path as osp
import pickle
import re
import tarfile
from collections import Counter
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any, Literal

import lmdb
from pydantic import BaseModel
from tqdm import tqdm

from torchcell.data import (
    ExperimentDataset,
    Organism,
    copy_verified,
    post_process,
    verify_raw_files,
)
from torchcell.datamodels.morphology_features import (
    HANDFIELD2013_OBJECT_ASSAY,
    HANDFIELD2013_SECOND_RAMANUJAN,
)
from torchcell.datamodels.schema import (
    Environment,
    Experiment,
    ExperimentReference,
    Genotype,
    MarkedAllelePerturbation,
    Media,
    MorphologyExperiment,
    MorphologyExperimentReference,
    MorphologyPhenotype,
    Publication,
    ReferenceGenome,
    SampleUnit,
)
from torchcell.datasets.dataset_registry import register_dataset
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

CITATION_KEY = "handfieldUnsupervisedClusteringSubcellular2013"
DOI = "10.1371/journal.pcbi.1003085"
TITLE = (
    "Unsupervised Clustering of Subcellular Protein Expression Patterns in "
    "High-Throughput Microscopy Images Reveals Protein Complexes and Functional "
    "Relationships between Proteins"
)
RAW_DIR_REL = f"torchcell-raw/{CITATION_KEY}"
#: The authors' lab page, named by the paper; every raw file is a capture of a file
#: under it.
LAB_PAGE = "http://www.moseslab.csb.utoronto.ca/louis-f/unsupervised/"

# Raw files (Internet Archive captures, raw mirror ``data/``).
FEATURES_NAME = "HOwtdata.tar.gz"  # "Complete Cell Feature Table (.tar.gz) 680 Mb"
FEATURES_SHA256 = "188ae630984ac24296392e0787d8e9d604ef983c808cfe2e610c2b458624e03b"
SUMMARY_NAME = "Table_Summary.txt"  # "Summary Table (.txt) 148 Kb"
SUMMARY_SHA256 = "19a73af232078768082d82995cbfee4ea1eb82e55f82ae3730a6c168b616ac97"
#: The deposit's description file; read for the meaning of the object classes only.
READ_ME = "data/read_me.txt"
READ_ME_SHA256 = "97950ac601138caab09f37ca6c809ba4e1bd556686b05aae1bcb99ea62e3626f"

# OCR text the paper quotes below are pinned to (library mirror).
PAPER_MD = "paper.md"
PAPER_MD_SHA256 = "c51fee0cdbc0019ee2b714f81cdaa8b5dd87beba4c634468cd2eefd533d33361"

GENE_NAMESPACE: Literal["scerevisiae_s288c_sgd_systematic"] = (
    "scerevisiae_s288c_sgd_systematic"
)
GFP_COLLECTION = "yeast GFP collection (Huh et al., 2003) with an RFP cell marker"
ASSAY = HANDFIELD2013_OBJECT_ASSAY

# Counted from the pinned files by a full pass over the archive, and re-proved
# by every build: ``process`` raises when the archive disagrees).
RELEASED_WELLS = 4015
RELEASED_OBJECTS = 1_818_979
HELD_OUT_WELLS = 9
HELD_OUT_OBJECTS = 3128
STORED_OBJECTS = RELEASED_OBJECTS - HELD_OUT_OBJECTS  # 1,815,851

#: What the summary writes in ``ORF`` and ``Name`` for a well whose strain it does not
#: state.
UNNAMED = "-------"
#: The 3 AppleDouble resource forks (``._<file>``) the archive carries beside its data
#: files: macOS metadata, 82 bytes each, no measurements.
APPLEDOUBLE_MEMBERS = 3

SUMMARY_HEADER: tuple[str, ...] = (
    "PlateId",
    "ORF",
    "Name",
    "Mother-bud_pair",
    "Lone_Cells",
    "Daugther_Cells",
    "Artifacts",
)
FRAME_COLUMN = "FrameID"
OBJECT_COLUMN = "CellID"
CLASS_COLUMN = "Cell_type"


def _released_header() -> tuple[str, ...]:
    """The 103 column names of every well file, in released order."""
    names = [
        "Ramanujan"
        if feature.symbol == HANDFIELD2013_SECOND_RAMANUJAN
        else feature.name
        for feature in ASSAY.features
    ]
    # FrameID and CellID lead; Cell_type follows Red_Green_Correlation.
    at = names.index("Red_Green_Correlation") + 1
    return (FRAME_COLUMN, OBJECT_COLUMN, *names[:at], CLASS_COLUMN, *names[at:])


RELEASED_HEADER: tuple[str, ...] = _released_header()
CLASS_INDEX = RELEASED_HEADER.index(CLASS_COLUMN)
#: ``(column index, feature symbol)`` for the 100 feature columns.
FEATURE_COLUMNS: tuple[tuple[int, str], ...] = tuple(
    zip(
        (i for i in range(len(RELEASED_HEADER)) if i not in (0, 1, CLASS_INDEX)),
        (feature.symbol for feature in ASSAY.features),
        strict=True,
    )
)
WELL_FILE = re.compile(r"^\./tocomp/HOwt_plate(\d{2}_\d{6})_feat_dataA\.txt$")
APPLEDOUBLE_FILE = re.compile(r"^\./tocomp/\._HOwt_plate\d{2}_\d{6}_feat_dataA\.txt$")


# --------------------------------------------------------------------------- #
# Sourced values and typed gaps
# --------------------------------------------------------------------------- #
def _provenance(uri: str, page: str) -> Provenance:
    return Provenance(
        source_uri=uri,
        citation_key=CITATION_KEY,
        sha256=PAPER_MD_SHA256 if uri == PAPER_MD else READ_ME_SHA256,
        method=(
            "MinerU OCR of the publisher PDF (torchcell-library mirror)"
            if uri == PAPER_MD
            else "Internet Archive capture of the authors' file (torchcell-raw mirror)"
        ),
        page=page,
    )


def _sourced(
    value: Any, quote: str, *, uri: str, page: str, note: str | None = None
) -> SourcedValue:
    """Bind a value to a verbatim quote in a sha256-pinned mirror file."""
    return SourcedValue(
        value=value, quote=quote, note=note, provenance=_provenance(uri, page)
    )


_IMAGE_DATASET = "Methods, High-resolution yeast image dataset"

STRAINS = _sourced(
    GFP_COLLECTION,
    "Starting with a collection of 4004 strains where each protein has been "
    "systematically tagged with green fluorescent protein (GFP) [14], a "
    "red-fluorescent protein (RFP) which appears everywhere in the cell was "
    "introduced into each strain using SGA [23].",
    uri=PAPER_MD,
    page="Results, Model-based identification of yeast cells",
    note="the paper counts 4004 strains; Table_Summary.txt names a strain in 4,006 "
    "wells (4,005 distinct ORFs)",
)
RFP_MARKER = _sourced(
    "RPL39pr-tdTomato at the HO locus",
    "In this new collection, a highly expressed RFP (a tdTomato [53] fluorescent "
    "protein from the constitutive RPL39 promoter), integrated at the HO locus, was "
    "introduced into the GFP collection to mark the cell in order to facilitate "
    "automated image analysis.",
    uri=PAPER_MD,
    page=_IMAGE_DATASET,
)
MICROSCOPE = _sourced(
    "confocal microscope (Opera, PerkinElmer)",
    "Micrographs were acquired using a confocal microscope (Opera, PerkinElmer).",
    uri=PAPER_MD,
    page=_IMAGE_DATASET,
)
DATA_LOCATION = _sourced(
    LAB_PAGE,
    "Hierarchical clusters are available to be browsed online at: "
    "http://www.moseslab.csb.utoronto.ca/louis-f/unsupervised/. In addition, the "
    "source code for the cell identification and feature measurements, the set of 17 "
    "images in which 4305 ellipses corresponding to cells and 139 ellipses "
    "corresponding to artifacts were manually drawn, as well as a table of feature "
    "measurements for all 400 K mother-buds pairs are available.",
    uri=PAPER_MD,
    page="Methods, Data and code availability",
)
CELL_TYPES = _sourced(
    "mother, bud, lone",
    "We therefore assigned a ‘type’ to each object: either artifact or one of three "
    "cell types (‘mother’, ‘bud’ or ‘lone’ cell).",
    uri=PAPER_MD,
    page="Results, Model-based identification of yeast cells",
    note="the release's Cell_type column carries a fifth letter, 'd', which the "
    "deposit's read_me defines (OBJECT_CLASS_LETTERS)",
)
OBJECT_CLASS_LETTERS = _sourced(
    dict(ASSAY.object_classes),
    "OBJ_TYPE: Object type ('m' mother, 'b' bud, 'd' daughter, 'l' lone, 'a' artifact)",
    uri=READ_ME,
    page="all_JSimmons_ellipses.txt, Table Attributes",
    note="the read_me defines the letters for the manually drawn ellipse table; the "
    "feature table's Cell_type column uses the same five letters, and "
    "Table_Summary.txt counts the same classes per well",
)
DAUGHTER_CLASS = _sourced(
    "daughter",
    "Daughter (unbudded cell, assested to be still adjacent to its originating "
    "Budded Cell)",
    uri=READ_ME,
    page="JSimmons_ellipses.tar.gz, Color code",
)

SOURCED_VALUES: tuple[SourcedValue, ...] = (
    STRAINS,
    RFP_MARKER,
    MICROSCOPE,
    DATA_LOCATION,
    CELL_TYPES,
    OBJECT_CLASS_LETTERS,
    DAUGHTER_CLASS,
)

_GROWTH_SILENCE = (
    "the paper's Methods open at strain construction and image acquisition; no "
    "section, figure legend or supporting-information legend states the growth "
    "medium, its physical state, the growth phase or a temperature"
)
_LOOKED_IN = _provenance(PAPER_MD, _IMAGE_DATASET)

MEDIA_GAPS: tuple[ProvenanceGap, ...] = tuple(
    ProvenanceGap(
        field=field,
        reason=ProvenanceGapReason.not_reported_by_primary,
        looked_in=_LOOKED_IN,
        note=_GROWTH_SILENCE,
    )
    for field in ("name", "state", "is_synthetic")
)
TEMPERATURE_GAP = ProvenanceGap(
    field="temperature",
    reason=ProvenanceGapReason.not_reported_by_primary,
    looked_in=_LOOKED_IN,
    note=_GROWTH_SILENCE,
)
REFERENCE_PHENOTYPE_GAP = ProvenanceGap(
    field="morphology",
    reason=ProvenanceGapReason.not_reported_by_primary,
    looked_in=_provenance(
        PAPER_MD, "Results, Model-based identification of yeast cells"
    ),
    note="every imaged strain carries a GFP fusion and the release holds no untagged "
    "or wild-type object, so no measurement exists to stand as the reference of a "
    "tagged object",
)


# --------------------------------------------------------------------------- #
# Reading the release
# --------------------------------------------------------------------------- #
class ReleaseFormatError(ValueError):
    """The pinned release does not have the layout this loader reads."""


class Well(BaseModel):
    """One row of ``Table_Summary.txt``: a well, its strain and its object counts."""

    plate_id: str
    orf: str
    name: str
    mother_bud_pairs: int
    lone_cells: int
    daughter_cells: int
    artifacts: int

    @property
    def named(self) -> bool:
        """Whether the summary states which strain is in the well."""
        return self.orf != UNNAMED

    @property
    def class_counts(self) -> dict[str, int]:
        """The object rows the summary promises, by ``Cell_type`` letter."""
        return {
            "m": self.mother_bud_pairs,
            "b": self.mother_bud_pairs,
            "l": self.lone_cells,
            "d": self.daughter_cells,
            "a": self.artifacts,
        }

    @property
    def n_objects(self) -> int:
        """Object rows of the well: two per mother-bud pair, one per other object."""
        return sum(self.class_counts.values())


class ReleasedObject(BaseModel):
    """One released row: an identified object of a well, with its determined values."""

    well: Well
    frame_id: str
    object_id: str
    object_class: str
    values: dict[str, float]
    n_undetermined: int


def read_summary(path: str | Path) -> dict[str, Well]:
    """``Table_Summary.txt`` as ``{PlateId: Well}``, in released order."""
    with open(path, encoding="ascii") as handle:
        lines = handle.read().split("\n")
    if tuple(lines[0].split("\t")) != SUMMARY_HEADER:
        raise ReleaseFormatError(f"summary header is {lines[0]!r}")
    wells: dict[str, Well] = {}
    for line in lines[1:]:
        if not line:
            continue
        cells = line.split("\t")
        if len(cells) != len(SUMMARY_HEADER):
            raise ReleaseFormatError(f"summary row has {len(cells)} cells: {line!r}")
        if cells[0] in wells:
            raise ReleaseFormatError(f"summary repeats well {cells[0]}")
        if (cells[1] == UNNAMED) != (cells[2] == UNNAMED):
            raise ReleaseFormatError(f"well {cells[0]} names half a strain: {line!r}")
        wells[cells[0]] = Well(
            plate_id=cells[0],
            orf=cells[1],
            name=cells[2],
            mother_bud_pairs=int(cells[3]),
            lone_cells=int(cells[4]),
            daughter_cells=int(cells[5]),
            artifacts=int(cells[6]),
        )
    return wells


def parse_row(well: Well, line: str) -> ReleasedObject:
    """One tab-separated object row of a well file."""
    cells = line.split("\t")
    if len(cells) != len(RELEASED_HEADER):
        raise ReleaseFormatError(
            f"well {well.plate_id}: a row has {len(cells)} cells, the header "
            f"{len(RELEASED_HEADER)}"
        )
    values: dict[str, float] = {}
    n_undetermined = 0
    for index, symbol in FEATURE_COLUMNS:
        value = float(cells[index])
        if value != value:  # the release's "nan": not determined for this object
            n_undetermined += 1
        else:
            values[symbol] = value
    return ReleasedObject(
        well=well,
        frame_id=cells[0],
        object_id=cells[1],
        object_class=cells[CLASS_INDEX],
        values=values,
        n_undetermined=n_undetermined,
    )


def well_objects(well: Well, text: str) -> list[ReleasedObject]:
    """Every object row of one well file, checked against the well's summary row."""
    lines = text.split("\n")
    if tuple(lines[0].split("\t")) != RELEASED_HEADER:
        raise ReleaseFormatError(f"well {well.plate_id}: unexpected header")
    objects = [parse_row(well, line) for line in lines[1:] if line]
    counts = Counter(obj.object_class for obj in objects)
    if dict(counts) != {k: v for k, v in well.class_counts.items() if v}:
        raise ReleaseFormatError(
            f"well {well.plate_id}: file holds {dict(counts)}, the summary states "
            f"{well.class_counts}"
        )
    labels = {(obj.frame_id, obj.object_id) for obj in objects}
    if len(labels) != len(objects):
        raise ReleaseFormatError(
            f"well {well.plate_id}: a FrameID, CellID pair repeats"
        )
    return objects


def released_wells(
    archive: str | Path, wells: dict[str, Well]
) -> Iterator[tuple[Well, list[ReleasedObject]]]:
    """Every well file of the archive, in archive order, with its object rows.

    Raises unless the archive holds exactly one file per summary well, plus nothing
    but its directory entry and the AppleDouble forks.
    """
    seen: set[str] = set()
    forks = 0
    with tarfile.open(archive, "r:gz") as tar:
        for member in tar:
            if member.isdir():
                continue
            if APPLEDOUBLE_FILE.match(member.name):
                forks += 1
                continue
            matched = WELL_FILE.match(member.name)
            if matched is None or not member.isfile():
                raise ReleaseFormatError(f"unexpected archive member {member.name!r}")
            plate_id = matched.group(1)
            if plate_id not in wells or plate_id in seen:
                raise ReleaseFormatError(f"well file {plate_id} is unknown or repeated")
            seen.add(plate_id)
            handle = tar.extractfile(member)
            if handle is None:
                raise ReleaseFormatError(f"{member.name!r} has no content")
            yield wells[plate_id], well_objects(wells[plate_id], handle.read().decode())
    if seen != set(wells):
        raise ReleaseFormatError(
            f"{len(set(wells) - seen)} summary wells have no file in the archive"
        )
    log.info("%d well files, %d AppleDouble forks skipped", len(seen), forks)


# --------------------------------------------------------------------------- #
# Records
# --------------------------------------------------------------------------- #
def media() -> Media:
    """The growth medium: unstated, so every label field is a typed gap."""
    return Media(
        name=None, state=None, is_synthetic=None, provenance_gaps=list(MEDIA_GAPS)
    )


def environment() -> Environment:
    """The one environment of the screen; medium and temperature are typed gaps."""
    return Environment(
        media=media(), temperature=None, provenance_gaps=[TEMPERATURE_GAP]
    )


def genotype(well: Well) -> Genotype:
    """The GFP-tagged allele of the well's ORF, under the released names."""
    return Genotype(
        perturbations=[
            MarkedAllelePerturbation(
                systematic_gene_name=well.orf,
                perturbed_gene_name=well.name,
                gene_namespace=GENE_NAMESPACE,
                tag="GFP",
                allele_effect="not_stated",
                collection=GFP_COLLECTION,
            )
        ]
    )


def genome_reference() -> ReferenceGenome:
    """S288C, the assembly the collection's ORF names are written against."""
    return ReferenceGenome(
        species="Saccharomyces cerevisiae",
        strain="S288C",
        assembly_set=SGD_S288C_R64,
        assembly_accession=SGD_S288C_R64_GENBANK_ACCESSION,
    )


def publication() -> Publication:
    """The primary paper."""
    return Publication(doi=DOI, doi_url=f"https://doi.org/{DOI}")


def replicate_id(obj: ReleasedObject) -> str:
    """The source's own label of one object: well, frame and object number."""
    return f"{obj.well.plate_id}:{obj.frame_id}:{obj.object_id}"


def phenotype(obj: ReleasedObject) -> MorphologyPhenotype:
    """One object's determined feature values, its class and its label."""
    return MorphologyPhenotype(
        assay=ASSAY.name,
        morphology=obj.values,
        n_samples=1,
        sample_unit=SampleUnit.cell,
        replicate_id=replicate_id(obj),
        object_class=obj.object_class,
    )


def reference_phenotype() -> MorphologyPhenotype:
    """The reference of every record: unmeasured, a typed gap (module docstring)."""
    return MorphologyPhenotype(
        assay=ASSAY.name, morphology=None, provenance_gaps=[REFERENCE_PHENOTYPE_GAP]
    )


class HeldOutWell(BaseModel):
    """A well whose rows are not stored, with the count and the rule."""

    plate_id: str
    released_orf: str
    released_name: str
    objects: int


class ReleaseAccounting(BaseModel):
    """What the build read, wrote and held out, counted from the pinned files."""

    dataset: str
    source_records: int
    kept_records: int
    dropped_records: int
    rule: str
    wells_released: int
    wells_stored: int
    held_out_wells: list[HeldOutWell]
    objects_by_class: dict[str, int]
    feature_cells_stored: int
    feature_cells_undetermined: int
    feature_cells_non_finite: int


HELD_OUT_RULE = (
    "every released object row of a well whose strain Table_Summary.txt names is one "
    "record; the rows of a well whose ORF and Name cells are '-------' are held out, "
    "because the release does not state which protein is tagged there (the "
    "perturbation has no identity)"
)


# --------------------------------------------------------------------------- #
# Dataset
# --------------------------------------------------------------------------- #
@register_dataset
class ObjectFeaturesHandfield2013Dataset(ExperimentDataset):
    """One record per identified object of the RFP-marked GFP collection images."""

    organism = Organism.scerevisiae
    #: ``{raw file name: sha256}`` this class reads.
    raw_pins: dict[str, str] = {
        FEATURES_NAME: FEATURES_SHA256,
        SUMMARY_NAME: SUMMARY_SHA256,
    }
    #: Released object rows this class stores, and holds out, counted from the pins.
    expected_records: int = STORED_OBJECTS
    expected_held_out: int = HELD_OUT_OBJECTS
    #: Records per LMDB write transaction.
    commit_every: int = 50_000

    def __init__(
        self,
        root: str = "data/torchcell/object_features_handfield2013",
        io_workers: int = 0,
        transform: Callable[..., Any] | None = None,
        pre_transform: Callable[..., Any] | None = None,
        **kwargs: Any,
    ) -> None:
        """Initialize the dataset (no genome: every strain is stored as released)."""
        super().__init__(root, io_workers, transform, pre_transform, **kwargs)

    @property
    def experiment_class(self) -> type[Experiment]:
        """Experiment schema class produced by this dataset."""
        return MorphologyExperiment

    @property
    def reference_class(self) -> type[ExperimentReference]:
        """Experiment-reference schema class produced by this dataset."""
        return MorphologyExperimentReference

    @property
    def raw_file_names(self) -> list[str]:
        """The feature-table archive and the summary table."""
        return list(self.raw_pins)

    def download(self) -> None:
        """Copy the pinned files from the raw mirror into ``raw_dir``."""
        os.makedirs(self.raw_dir, exist_ok=True)
        mirror = Path(os.environ["DATA_ROOT"]) / RAW_DIR_REL / "data"
        for name, sha256 in self.raw_pins.items():
            dest = osp.join(self.raw_dir, name)
            if not osp.exists(dest):
                copy_verified(mirror / name, dest, sha256)
                log.info("copied %s (sha256 %s)", dest, sha256)

    @post_process
    def process(self) -> None:
        """Write one record per object of a named well and prove the counts."""
        verify_raw_files(self.raw_dir, self.raw_pins)
        os.makedirs(self.preprocess_dir, exist_ok=True)
        os.makedirs(self.processed_dir, exist_ok=True)
        wells = read_summary(osp.join(self.raw_dir, SUMMARY_NAME))
        env = environment()
        env_dump = env.model_dump()
        reference_dump = MorphologyExperimentReference(
            dataset_name=self.name,
            genome_reference=genome_reference(),
            environment_reference=env.model_copy(),
            phenotype_reference=reference_phenotype(),
        ).model_dump()
        publication_dump = publication().model_dump()

        held_out: list[HeldOutWell] = []
        by_class: Counter[str] = Counter()
        n_records = n_released = n_stored_wells = 0
        n_values = n_undetermined = n_non_finite = 0
        lmdb_env = lmdb.open(osp.join(self.processed_dir, "lmdb"), map_size=int(1e11))
        txn = lmdb_env.begin(write=True)
        archive = osp.join(self.raw_dir, FEATURES_NAME)
        for well, objects in tqdm(released_wells(archive, wells), desc=self.name):
            n_released += len(objects)
            if not well.named:
                held_out.append(
                    HeldOutWell(
                        plate_id=well.plate_id,
                        released_orf=well.orf,
                        released_name=well.name,
                        objects=len(objects),
                    )
                )
                continue
            n_stored_wells += 1
            genotype_dump = genotype(well).model_dump()
            for obj in objects:
                experiment = MorphologyExperiment(
                    dataset_name=self.name,
                    genotype=genotype(well),
                    environment=env,
                    phenotype=phenotype(obj),
                ).model_dump()
                experiment["genotype"] = genotype_dump
                experiment["environment"] = env_dump
                record = {
                    "experiment": experiment,
                    "reference": reference_dump,
                    "publication": publication_dump,
                }
                txn.put(f"{n_records}".encode(), pickle.dumps(record))
                n_records += 1
                by_class[obj.object_class] += 1
                n_values += len(obj.values)
                n_undetermined += obj.n_undetermined
                n_non_finite += sum(
                    1 for v in obj.values.values() if v in (float("inf"), -float("inf"))
                )
                if n_records % self.commit_every == 0:
                    txn.commit()
                    txn = lmdb_env.begin(write=True)
        txn.commit()
        lmdb_env.close()

        n_held_out = sum(well.objects for well in held_out)
        accounting = ReleaseAccounting(
            dataset=self.name,
            source_records=n_released,
            kept_records=n_records,
            dropped_records=n_held_out,
            rule=HELD_OUT_RULE,
            wells_released=len(wells),
            wells_stored=n_stored_wells,
            held_out_wells=held_out,
            objects_by_class=dict(sorted(by_class.items())),
            feature_cells_stored=n_values,
            feature_cells_undetermined=n_undetermined,
            feature_cells_non_finite=n_non_finite,
        )
        with open(osp.join(self.preprocess_dir, "dropped_records.json"), "w") as handle:
            handle.write(accounting.model_dump_json(indent=2))
        if (n_records, n_held_out) != (self.expected_records, self.expected_held_out):
            raise RuntimeError(
                f"{self.name}: wrote {n_records} records and held out {n_held_out}; "
                f"the release carries {self.expected_records} and "
                f"{self.expected_held_out}"
            )
        log.info("%s: wrote %d records", self.name, n_records)

    def preprocess_raw(self, df: Any, preprocess: dict[str, Any] | None = None) -> Any:
        """Preprocessing is handled inside process()."""
        return df

    def create_experiment(self) -> None:
        """Experiment construction is handled inline in process()."""
        raise NotImplementedError


def released_object_counts(summary_path: str | Path) -> dict[tuple[str, str], int]:
    """``{(PlateId, Cell_type letter): objects}`` of the named wells of the summary."""
    return {
        (well.plate_id, letter): count
        for well in read_summary(summary_path).values()
        if well.named
        for letter, count in well.class_counts.items()
    }


def well_of(label: str) -> str:
    """The ``PlateId`` of a record's ``replicate_id`` (``replicate_id`` above)."""
    return label.split(":", 1)[0]


def verify_build(dataset_root: str, data_root: str | None = None) -> Any:
    """L0-L4 report for a built store (``build_dataset_lmdb --verify`` calls this)."""
    from torchcell.verification import runners

    return runners.verify_object_morphology_dataset(
        "object_features_handfield2013",
        data_root or os.environ["DATA_ROOT"],
        abs_root=dataset_root,
    )


def main() -> None:
    """Build or load the dataset for interactive debugging."""
    from dotenv import load_dotenv

    load_dotenv()
    root = osp.join(
        os.environ["DATA_ROOT"], "data/torchcell/object_features_handfield2013"
    )
    dataset = ObjectFeaturesHandfield2013Dataset(root=root)
    print(f"object_features_handfield2013: {len(dataset)} records")


if __name__ == "__main__":
    main()
