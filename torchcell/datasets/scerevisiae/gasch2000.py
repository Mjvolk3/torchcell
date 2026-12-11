# torchcell/datasets/scerevisiae/gasch2000
# [[torchcell.datasets.scerevisiae.gasch2000]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/datasets/scerevisiae/gasch2000
# Test file: tests/torchcell/datasets/scerevisiae/test_gasch2000.py
"""Gasch 2000: the environmental stress response arrays, one record per array.

Gasch et al. 2000 (Mol Biol Cell 11:4241, doi:10.1091/mbc.11.12.4241; citation key
``gaschGenomicExpressionPrograms2000``) followed yeast through temperature shifts,
oxidants, a reductant, osmotic shifts, starvation, stationary phase, carbon sources and
three regulator strains on spotted two-color DNA microarrays.

RELEASE. ``data/complete_dataset.txt`` of the authors' web supplement (the "Complete
Dataset" link of ``data.shtml``; Wayback capture, sha256-pinned in the raw mirror): one
header row, 6,152 gene rows, the columns ``UID``, ``NAME``, ``GWEIGHT`` and 173 array
columns. 1,032,274 of the 1,064,296 array cells carry a value; the rest are blank.

RECORD. One ``MicroarrayExpressionRatioExperiment`` per array column: 165 stored of 173
released, 984,363 of 1,032,274 values. A blank cell is not a key, never a 0. Nothing is
filtered, averaged or "zero transformed".

HELD OUT, 8 columns, 47,911 values (``HELD_OUT``; each is listed with its count in
``preprocess/release_accounting.json``). They are arrays of another publication that
the release re-carries, and neither the paper nor its supplement states their strain,
culture or reference:

- 7 diauxic-shift columns (41,898 values). The paper's only statement about them is
  that the clustered set was analyzed "along with previously-published data (DeRisi et
  al., 1997)"; its Methods and the supplement describe no diauxic-shift experiment.
- ``YAP1 overexpression`` (6,013 values). Figure 7: "The effects on these genes of
  overexpression of MSN2, MSN4 (this study), and YAP1 (DeRisi et al., 1997) are also
  shown." The Methods and Table 1 describe the MSN2 and MSN4 constructs only.

DeRisi et al. 1997 (Science 278:680) is not in the literature mirror. Those arrays
belong to a loader of that paper, sourced from its own release.

KEYS (the data is the data). ``expression_log2_ratio`` is keyed by the released ``UID``
verbatim (6,152 distinct names). No name is resolved against an annotation at load
time. The ``NAME`` and ``GWEIGHT`` columns are written verbatim to
``preprocess/gene_annotations.tsv``.

VALUES. The data page: "The normalized, relative transcript levels (R/G ratios)" are
"represented in log2 space (RAT2N)", red (Cy5) over green (Cy3). The supplement labels
the stressed sample with Cy5 and the reference with Cy3 "unless otherwise noted", so
positive is higher in the sample, the orientation of the schema leaf.

GENOTYPE. The reference genome is DBY7286 ("MATa ura3-52 GAL2", Table 1) on S288C R64;
the S288C derivation is stated by Hose 2015 ("derived from S288c (DBY7286)", mirrored).
Its ``ura3-52`` and ``GAL2`` are kept in the verbatim genotype statement and not typed
as alleles (a Ty insertion and a functional allele of a gene S288C carries as gal2 have
no ``AlleleEdit``). Three regulator strains are perturbations on it:

- ``yap1`` (DBY9434, "MATa ura3-52 yap1:KANMX4 GAL2"): a KanMX deletion of YML007W.
- ``msn2 msn4`` (DBY9435, "MATa msn2::KANMX4 msn4::URA3 GAL2", "A DBY7286
  derivative"): a KanMX deletion of YMR037C and a URA3 marker deletion of YKL062W.
- MSN2 or MSN4 overexpression (DBY9440 "DBY7286 harboring pTS1", DBY9441 "DBY7286
  harboring pTS2"): a plasmid-borne extra copy. No plasmid sequence is released and the
  Methods name no promoter, so the construct placement is a typed gap.

The wild-type series whose Methods say only "cells" or "wild type" are stored as
DBY7286, the strain the Methods name wherever they name one ("a YPD culture of
DBY7286", "an overnight culture of DBY7286", "Wild-type DBY7286 cells") and the release
header names for the regulator controls (``DBY7286 37degree heat - 20 min``). Table 1
also lists the diploid DBY8768 and assigns it to no experiment.

ENVIRONMENT. Read from the released column header (the time, the temperatures, the
dose and the carbon source it prints), on the medium and default temperature the
Methods state. ``duration_hours`` is the header's time since the change. Where the
header and the Methods disagree the header is stored and the disagreement is listed in
``HEADER_NOTES`` (hs-1 labels 60 and 80 min where the Methods list 50 and 60; the
stationary-phase series ypd-1 runs to 28 d where the Methods stop at 5 d; the H2O2 and
menadione series each carry a 160 min array the Methods do not list; car-1 and car-2
carry mannose, which the Methods' carbon list omits).

REFERENCE, by what the Cy3 channel was (``ArraySpec.reference_kind``):

- ``same_culture_before_change`` (121 columns): the same culture before the shift or
  the addition. The reference environment is that culture.
- ``other_culture`` (8): the culture grown at 33 C for ct-1, DBY7286 carrying the
  empty vector pRS416 for the two overexpression arrays, and the 30 C comparator the
  header ``33C vs. 30C - 90 minutes`` names.
- ``reference_pool`` (35): an equal-mass pool of every sample of the series (hs-2,
  dtt-2, car-1, car-2, ct-2). The release carries these against the pool, not "zero
  transformed" (the time-zero arrays of those series are not 0). A pool has no single
  culture, so its reference environment is the base the pooled cultures share, named
  as the pool it is, with a typed gap on the temperature when the pooled cultures
  differ in it (the Smith 2008 precedent).
- ``unstated`` (1): ``steady-state 1M sorbitol``. Neither the header, the array list
  ("hypo-osmotic steady-state") nor the Methods name its reference, so the reference
  environment is a medium, temperature and oxygen regime of typed gaps.

For a regulator-strain array the reference is that same strain before the change; the
reference record's genome stays DBY7286 and ``reference_basis`` says so. The reference
record carries the neutral 0 for every key of its array. ``reference_basis`` ends with
the released column index and header, which is the array's released identity (two
columns are both named ``Heat Shock 000 minutes  hs-2``).

``n_replicates`` is a typed gap: the release has one column per array and no source
states how many spots stand behind a gene's ratio.
"""

from __future__ import annotations

import csv
import json
import logging
import os
import os.path as osp
import re
from collections.abc import Callable
from functools import partial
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
from torchcell.datamodels.media import SC, SC_URA, YNB, YPD_LIQUID, restated
from torchcell.datamodels.schema import (
    SGD_S288C_NAMESPACE,
    Concentration,
    ConcentrationUnit,
    Environment,
    EukaryoticStrainBackground,
    Experiment,
    ExperimentReference,
    GeneAdditionPerturbation,
    Genotype,
    KanMxDeletionPerturbation,
    Localization,
    MarkerDeletionPerturbation,
    MatingType,
    Media,
    MediaComponent,
    MediaComponentRole,
    MicroarrayExpressionRatioExperiment,
    MicroarrayExpressionRatioExperimentReference,
    MicroarrayExpressionRatioPhenotype,
    Publication,
    SmallMoleculePerturbation,
    Solvent,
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
CITATION_KEY = "gaschGenomicExpressionPrograms2000"
DOI = "10.1091/mbc.11.12.4241"
TITLE = (
    "Genomic expression programs in the response of yeast cells to environmental "
    "changes"
)
RAW_DIR_REL = f"torchcell-raw/{CITATION_KEY}"
LIBRARY_ROOT_REL = "torchcell-library"
DATASET_ROOT = "data/torchcell/microarray_ratio_gasch2000"
DATASET_NAME = "microarray_ratio_gasch2000"
_WAYBACK = "http://web.archive.org/web"
_SITE = "http://genome-www.stanford.edu/yeast_stress"

PAPER_MD = "paper.md"
PAPER_MD_SHA256 = "e22b3e01f5664a00b9a6fdcd4c78bacd5803e5c31f285f45b98c47a871a98fbb"
#: MinerU OCR of the web supplement's Materials and Methods (``materials.pdf``).
SI_MD = "si/si1.md"
SI_MD_SHA256 = "6c87e73b038c18c6a3f6125a735748298632afc03f9e95207561325aa72452b1"
#: The authors' data page and array list, deposited in the raw mirror as retrieved.
DATA_PAGE = "si/data.shtml"
DATA_PAGE_SHA256 = "61e6e743e1ec757f7fa755feb21f746956c525fd29c9c7db56cb040f0d340c47"
#: The mirrored paper that states the S288C derivation of DBY7286.
HOSE2015 = "hoseDosageCompensationCan2015"
HOSE2015_SHA256 = "5efe8123623127705bc04c4311fae712e93d27083c41524cf557f3232e357e54"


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


RELEASE = RawFile(
    relpath="data/complete_dataset.txt",
    role=ROLE_RAW_DATA,
    sha256="3050664e0deba976b70b954676675cce74d3288198d850abb6fb123bac58daa7",
    source_url=f"{_WAYBACK}/20060110024849id_/{_SITE}/data/rawdata/complete_dataset.txt",
)
RAW_FILES: tuple[RawFile, ...] = (RELEASE,)

#: Release shape, counted from the pinned file.
LEADING_COLUMNS = ("UID", "NAME", "GWEIGHT")
N_ARRAYS = 173
N_GENES = 6152
N_VALUES = 1_032_274
N_HELD_OUT = 8
N_HELD_OUT_VALUES = 47_911
N_STORED = N_ARRAYS - N_HELD_OUT
N_STORED_VALUES = N_VALUES - N_HELD_OUT_VALUES

DEFAULT_TEMPERATURE_C = 30.0
MEASUREMENT_TYPE = "scanalyze_rat2n_normalized_log2_ratio"
ARRAY_PLATFORM = (
    "spotted yeast genome DNA microarray (Brown laboratory; GenePix 4000 scan, "
    "ScanAlyze)"
)


# --------------------------------------------------------------------------- #
# Verbatim quotes
# --------------------------------------------------------------------------- #
def _sv(
    value: object,
    quote: str,
    *,
    uri: str = SI_MD,
    sha: str = SI_MD_SHA256,
    key: str = CITATION_KEY,
    page: str | None = None,
    note: str | None = None,
) -> SourcedValue:
    """A SourcedValue pinned to a mirrored artifact (quote + sha256)."""
    return SourcedValue(
        value=value,
        provenance=Provenance(source_uri=uri, citation_key=key, sha256=sha, page=page),
        quote=quote,
        note=note,
    )


def _paper(
    value: object, quote: str, page: str, note: str | None = None
) -> SourcedValue:
    return _sv(value, quote, uri=PAPER_MD, sha=PAPER_MD_SHA256, page=page, note=note)


def _page(value: object, quote: str, note: str | None = None) -> SourcedValue:
    """A SourcedValue on the authors' data page in the raw mirror."""
    return _sv(
        value, quote, uri=f"{RAW_DIR_REL}/{DATA_PAGE}", sha=DATA_PAGE_SHA256, note=note
    )


_T1 = "Table 1"
STRAIN = _paper(
    "DBY7286",
    "<td>DBY7286</td><td>MATa ura3-52 GAL2</td><td>Ferea et al., 1999</td>",
    _T1,
)
STRAIN_S288C = _sv(
    "S288C",
    "Haploid strains (derived from S288c (DBY7286), oak strain YPS163 or vineyard "
    "strain KCY40)",
    uri=PAPER_MD,
    sha=HOSE2015_SHA256,
    key=HOSE2015,
    note="Gasch 2000 states no background for DBY7286 and its cited source, Ferea et "
    "al. 1999, is not mirrored; Hose 2015 states the derivation",
)
YAP1_STRAIN = _paper(
    "DBY9434",
    "<td>DBY9434</td><td>MATa ura3-52 yap1:KANMX4 GAL2</td><td>This study</td>",
    _T1,
)
YAP1_CONSTRUCTION = _sv(
    "KanMX4 replacement of the YAP1 open reading frame",
    "The yap1 deletion strain was constructed by homologous recombination using G418 "
    "resistance as a selectable marker.",
)
MSN_STRAIN = _paper(
    "DBY9435",
    "<td>DBY9435</td><td>MATa msn2::KANMX4 msn4::URA3 GAL2</td><td>DeRisi</td>",
    _T1,
)
MSN_STRAIN_ORIGIN = _sv(
    "a DBY7286 derivative",
    "A DBY7286 derivative in which MSN2 and MSN4 had been deleted was received from J. "
    "DeRisi (Mata msn2::KanMX msn4::URA3 GAL2).",
)
VECTOR_STRAIN = _paper(
    "DBY9439",
    "<td>DBY9439</td><td>DBY7286 harboring pRS416</td><td>Tae Bum Shin</td>",
    _T1,
)
MSN2_PLASMID_STRAIN = _paper(
    "DBY9440",
    "<td>DBY9440</td><td>DBY7286 harboring pTS1</td><td>Tae Bum Shin</td>",
    _T1,
)
MSN4_PLASMID_STRAIN = _paper(
    "DBY9441",
    "<td>DBY9441</td><td>DBY7286 harboring pTS2</td><td>Tae Bum Shin</td>",
    _T1,
)
PLASMIDS = _paper(
    "pTS1 (MSN2 vector), pTS2 (MSN4 vector), pRS416 (control)",
    "Total RNA collected from cells harboring pTS1 (MSN2 vector) and pTS2 (MSN4 "
    "vector) was compared directly to RNA collected from cells containing pRS416.",
    "Materials and Methods, 'Overexpression Studies'",
)
PLASMID_SOURCE = _sv(
    "pRS-MSN2, pRS-MSN4, parent vector pRS416",
    "Overexpression constructs pRS-MSN2 and pRS-MSN4 as well as the parent vector "
    "pRS416 were received from Tae Bum Shin.",
)
OVEREXPRESSION_MEDIUM = _sv(
    "SC-Ura + 2% galactose",
    "used to inoculate a fresh culture in SC-Ura supplemented with 2% galactose.",
)
OVEREXPRESSION_REFERENCE = _sv(
    "DBY7286 harboring pRS416",
    "Total RNA from the cells harboring either pRS-MSN2 or pRS-MSN4 was labeled with "
    "Cy5-dUTP and compared to total RNA from control cells harboring pRS416.",
)
YPD_STATEMENT = _sv(
    "YP + 2% (w/v) glucose",
    "YP medium (Sherman, 1991) was used in most experiments, supplemented with 2% "
    "weight-to-volume glucose in most cases (YPD media).",
)
DEFAULT_TEMPERATURE = _sv(
    DEFAULT_TEMPERATURE_C,
    r"Cultures were grown at $30^{\mathrm{o}}\mathrm{C}$ unless otherwise noted and "
    "shaken at 250-300 rpm.",
)
DYE_ORIENTATION = _sv(
    "Cy5 sample over Cy3 reference",
    "Unless otherwise noted, in each experiment RNA isolated from the unstressed, "
    "asynchronous culture was labeled with Cy3-dUTP, and RNA from stressed samples "
    "were labeled with Cy5-dUTP.",
)
TIME_ZERO_REFERENCE = _sv(
    "the same culture before the change",
    "an aliquot of cells was collected to serve as the time=0 reference.",
)
HS1 = _sv(
    "25 C to 37 C",
    r"Cells were grown at $25^{\mathrm{o}}\mathrm{C}$ to early-log phase.",
)
HS2_POOL = _sv(
    "equal-mass pool of the hs-2 samples",
    "A reference pool was prepared by combining an equal mass of total RNA from each "
    "sample, and this reference was labeled with Cy3-dUTP .",
)
COLD_SHOCK_REFERENCE = _sv(
    "the 37 C culture before the shift",
    "an aliquot was frozen for use as the reference sample, and the remainder of the "
    "culture was resuspended in two volumes of YPD media at",
)
VARIABLE_HEAT_REFERENCE = _sv(
    "half of each culture before the shift",
    "Half of the culture was collected to serve as the unstressed reference, and the "
    "remainder of each culture was collected by centrifugation and immediately "
    "resuspended in YPD heated to",
)
MILD_HEAT_SORBITOL = _sv(
    "YPD + 1 M sorbitol throughout",
    "A second time series was performed identically, except that cells were grown in "
    "YPD supplemented with 1 M sorbitol through the experiment.",
)
MILD_HEAT_NO_SORBITOL = _sv(
    "YPD + 1 M sorbitol at 29 C to YPD without sorbitol at 33 C",
    "In the third experiment, cells growing continuously in YPD with 1 M sorbitol at",
)
MUTANT_HEAT = _sv(
    "30 C to 37 C for 20 minutes",
    "for 20 minutes, cells were collected, and total RNA was isolated.",
)
H2O2_REFERENCE = _sv(
    "100 mL removed before the addition",
    "Following the removal of 100 mL as a reference, 100 mL of prewarmed YPD "
    "supplemented with",
)
H2O2_MAINTAINED = _sv(0.32, "was maintained at 0.32 +/- 0.03mM")
MUTANT_H2O2 = _sv(
    "a single dose to 0.3 mM for 20 minutes",
    "was added to 0.3 mM, and after 20 minutes the remaining culture was collected, "
    "and mRNA was isolated.",
)
MUTANT_H2O2_REFERENCE = _sv(
    "50 mL removed before the addition", "0.5, and 50 mL was removed as a reference."
)
MENADIONE = _sv(
    1.0,
    "Menadione bisulfite was added to a concentration of 1 mM, samples were removed "
    "from the culture at 10, 20, 30, 40, 50, 60, 80, 105, and 120 minutes, and mRNA "
    "was isolated.",
)
MENADIONE_VEHICLE = _sv(
    "water",
    "Menadione bisulfite (Sigma) was suspended immediately before use in water at a "
    "concentration of 1 M",
)
DIAMIDE = _sv(
    1.5,
    "1.5 mM diamide (Sigma) was added to the culture, and samples were recovered at "
    "5, 10, 20, 30, 40, 60, 90 minutes.",
)
DTT = _sv(
    2.5, "and DTT (Boeringer Manheim) was added for a final concentration of 2.5 mM."
)
DTT2 = _sv(
    "as dtt-1",
    "The dtt-2 experiment was performed similar to dtt-1, only cells were collected "
    "at 15, 30, 60, 120, 240, 480 minutes.",
)
DTT2_POOL = _sv(
    "equal-mass pool of the dtt-2 samples",
    "compared to a reference pool, consisting of equal mass of total RNA from each "
    "sample, that was labeled with Cy3-dUTP .",
)
HYPER_OSMOTIC = _sv(
    "YPD + sorbitol",
    "250 mL of preheated YPD supplemented with 2 M sorbitol was added to the culture, "
    "samples were collected at 5, 15, 30, 45, 60, 90, and 120 minutes, and mRNA was "
    "isolated.",
)
HYPO_OSMOTIC = _sv(
    "YPD + 1 M sorbitol to YPD",
    "YPD supplemented with 1 M sorbitol was inoculated with an overnight culture of "
    "DBY7286 grown in YPD plus 1 M sorbitol.",
)
HYPO_OSMOTIC_CONTROL = _sv(
    "handling control in 1 M sorbitol",
    "To control for gene expression changes that were due to cell handling, cells "
    "grown in 1 M sorbitol were also collected and resuspended in identical media, "
    "containing 1 M sorbitol.",
)
AMINO_ACID_STARVATION = _sv(
    "SCD to YNB-AA, 2% glucose, 20 mg/L uracil",
    "Cells were grown in complete minimal media (SCD). Cells were collected by "
    "centrifugation and resuspended in an equal volume of minimal media lacking amino "
    "acids (YNB-AA, 2% glucose, 20 mg/L uracil) and allowed to grow.",
)
NITROGEN_DEPLETION = _sv(
    "SCD to YNB-AA-AS, 2% glucose, 20 mg/L uracil, 0.025% ammonium sulfate",
    "resuspended in an equal volume of minimal media without amino acids or adenine "
    "and with limiting concentrations of ammonium sulfate (YNB-AA-AS, 2% glucose, 20 "
    "mg/L uracil, 0.025% ammonium sulfate)",
)
STATIONARY_TEMPERATURES = _sv(
    "ypd-1 at 25 C, ypd-2 at 30 C",
    r"Two nearly-identical experiments were performed, one at $25^{\mathrm{o}}\mathrm{C}$"
    r" (ypd-1) and one at $30^{\mathrm{o}}\mathrm{C}$ (ypd-2).",
)
STATIONARY_REFERENCE = _sv(
    "the culture at OD600 0.3",
    "at which point cell culture was collected to serve as the time = 0 reference.",
)
CARBON_SOURCES = _sv(
    "YP + 2% (w/v) carbon source",
    "cells were grown in YP media supplemented with 2% weight to volume of either "
    "glucose, galactose, raffinose, fructose, sucrose, or ethanol as a carbon source.",
)
CARBON_POOL = _sv(
    "equal-mass pool of the series' samples",
    "For both experiments, a reference pool was created by combining an equal mass of "
    "RNA from each sample, and the reference pool was labeled with Cy3-dUTP.",
)
CT1_REFERENCE = _sv(
    "the culture grown at 33 C",
    "sample was used as a reference and labeled in Cy3-dUTP while all other samples "
    "were labeled in Cy5-dUTP",
)
CT2_POOL = _sv(
    "equal-mass pool of the ct-2 samples",
    "For the second series, a reference pool was created by mixing an equal mass of "
    "total RNA from each sample, and this pool was labeled with Cy3-dUTP.",
)
DERISI_ARRAYS = _paper(
    "DeRisi et al. 1997",
    "along with previously-published data (DeRisi et al., 1997)",
    "Materials and Methods, 'Hierarchical Clustering'",
)
DERISI_YAP1 = _paper(
    "DeRisi et al. 1997",
    "overexpression of MSN2, MSN4 (this study), and YAP1 (DeRisi et al., 1997) are "
    "also shown.",
    "Figure 7 legend",
)
VALUE_DEFINITION = _page(
    MEASUREMENT_TYPE,
    "The normalized, relative transcript levels (R/G ratios)",
    note="the sentence continues over a line break: 'are represented in log2 space "
    "(RAT2N)'",
)
VALUE_LOG2 = _page("log2", "represented in log2 space (RAT2N).")
ARRAYS = _page(
    "yeast genome microarrays",
    "Raw data for all yeast genome microarrays used in this study are",
)

SOURCED_VALUES: tuple[SourcedValue, ...] = (
    STRAIN,
    STRAIN_S288C,
    YAP1_STRAIN,
    YAP1_CONSTRUCTION,
    MSN_STRAIN,
    MSN_STRAIN_ORIGIN,
    VECTOR_STRAIN,
    MSN2_PLASMID_STRAIN,
    MSN4_PLASMID_STRAIN,
    PLASMIDS,
    PLASMID_SOURCE,
    OVEREXPRESSION_MEDIUM,
    OVEREXPRESSION_REFERENCE,
    YPD_STATEMENT,
    DEFAULT_TEMPERATURE,
    DYE_ORIENTATION,
    TIME_ZERO_REFERENCE,
    HS1,
    HS2_POOL,
    COLD_SHOCK_REFERENCE,
    VARIABLE_HEAT_REFERENCE,
    MILD_HEAT_SORBITOL,
    MILD_HEAT_NO_SORBITOL,
    MUTANT_HEAT,
    H2O2_REFERENCE,
    H2O2_MAINTAINED,
    MUTANT_H2O2,
    MUTANT_H2O2_REFERENCE,
    MENADIONE,
    MENADIONE_VEHICLE,
    DIAMIDE,
    DTT,
    DTT2,
    DTT2_POOL,
    HYPER_OSMOTIC,
    HYPO_OSMOTIC,
    HYPO_OSMOTIC_CONTROL,
    AMINO_ACID_STARVATION,
    NITROGEN_DEPLETION,
    STATIONARY_TEMPERATURES,
    STATIONARY_REFERENCE,
    CARBON_SOURCES,
    CARBON_POOL,
    CT1_REFERENCE,
    CT2_POOL,
    DERISI_ARRAYS,
    DERISI_YAP1,
    VALUE_DEFINITION,
    VALUE_LOG2,
    ARRAYS,
)

N_REPLICATES_GAP = ProvenanceGap(
    field="n_replicates",
    reason=ProvenanceGapReason.not_reported_by_primary,
    looked_in=VALUE_DEFINITION.provenance,
    note="the release carries one column per array; neither the paper, its web "
    "supplement nor the data page states how many spots stand behind a gene's ratio",
)

#: Header facts the Methods contradict or do not cover; the header is what is stored.
HEADER_NOTES: dict[str, str] = {
    "hs-1": "the release labels 5, 10, 15, 20, 30, 40, 60 and 80 min; the Methods "
    "list 5, 10, 15, 20, 30, 40, 50 and 60 minutes",
    "hs-2": "three columns are labeled 000 minutes (two with the identical header) "
    "and the series carries 5, 15, 30 and 60 min; the Methods list 5, 15, 30, 45 and "
    "60 minutes",
    "37C to 25C": "the release carries 15, 30, 45, 60 and 90 min; the Methods also "
    "list 5 minutes",
    "33C vs 30C": "the header names a 30 C comparator at 90 minutes; the array list "
    "files it as '29C to 33C 90 min' and the Methods sample that series at 5, 15 and "
    "30 minutes only",
    "H2O2 constant": "the release carries a 160 min array the Methods do not list",
    "menadione": "the release carries 80, 105, 120 and 160 min where the Methods "
    "list 60, 80, 105 and 120 minutes",
    "diamide": "the release carries a 50 min array the Methods do not list",
    "hyper-osmotic": "the header states 1M sorbitol (the supplement adds YPD with 2 M "
    "sorbitol, the paper one volume for a final 1 M)",
    "hypo-osmotic": "the release carries a 45 min array the Methods do not list",
    "ypd-1": "the release runs 2 h to 28 d; the Methods list 2 h to 5 d",
    "mutant heat": "two msn2 msn4 arrays, one labeled '(real strain)'; one yap1 "
    "array's header states no time and is stored at the Methods' 20 minutes",
    "mutant H2O2": "headers state 0.3 or 0.32 mM, stored as printed; one header "
    "('good strain') states no time and is stored at the Methods' 20 minutes",
    "car-1": "the release carries mannose and no fructose; the Methods list glucose, "
    "galactose, raffinose, fructose, sucrose and ethanol",
    "car-2": "the release carries mannose, which the Methods' carbon list omits",
    "ct-2": "the 36 C array is released twice, the second labeled '(repeat hyb)'; "
    "the Methods list 37 C",
}


# --------------------------------------------------------------------------- #
# Release reader
# --------------------------------------------------------------------------- #
class ReleaseShapeError(ValueError):
    """The release file is not the shape the pinned file has."""


class ReleaseColumn(BaseModel):
    """One released array column: its index, header and non-blank values by UID."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    index: int
    header: str
    values: dict[str, float]


class Release(BaseModel):
    """The release as read: the gene annotation columns and every array column."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    uids: tuple[str, ...]
    names: tuple[str, ...]
    gweights: tuple[str, ...]
    columns: tuple[ReleaseColumn, ...]


def read_release(path: str | Path) -> Release:
    """Read the tab-delimited release; a blank cell is no key, a non-number raises."""
    with open(path, newline="", encoding="latin-1") as handle:
        rows = list(csv.reader(handle, delimiter="\t"))
    header, body = rows[0], rows[1:]
    if tuple(header[: len(LEADING_COLUMNS)]) != LEADING_COLUMNS:
        raise ReleaseShapeError(f"leading columns are {header[:3]}")
    width = len(header)
    ragged = [row[0] for row in body if len(row) != width]
    if ragged:
        raise ReleaseShapeError(f"{len(ragged)} rows are off the header width")
    uids = tuple(row[0] for row in body)
    if len(set(uids)) != len(uids):
        raise ReleaseShapeError("a UID is released twice")
    columns = []
    for index in range(len(LEADING_COLUMNS), width):
        values = {row[0]: float(row[index]) for row in body if row[index].strip() != ""}
        columns.append(ReleaseColumn(index=index, header=header[index], values=values))
    return Release(
        uids=uids,
        names=tuple(row[1] for row in body),
        gweights=tuple(row[2] for row in body),
        columns=tuple(columns),
    )


# --------------------------------------------------------------------------- #
# Header parsing
# --------------------------------------------------------------------------- #
StrainKey = Literal[
    "DBY7286", "yap1", "msn2 msn4", "MSN2 overexpression", "MSN4 overexpression"
]
ReferenceKind = Literal[
    "same_culture_before_change", "other_culture", "reference_pool", "unstated"
]
MediumKey = Literal[
    "YPD",
    "SCD",
    "YNB-AA",
    "YNB-AA-AS",
    "SC-Ura galactose",
    "YP ethanol",
    "YP fructose",
    "YP galactose",
    "YP mannose",
    "YP raffinose",
    "YP sucrose",
]
CompoundKey = Literal[
    "hydrogen peroxide", "menadione bisulfite", "dithiothreitol", "diamide", "sorbitol"
]


class Dose(BaseModel):
    """One added compound at a molar dose, as the header or the Methods state it."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    compound: CompoundKey
    value: float
    unit: ConcentrationUnit


class Condition(BaseModel):
    """One culture: medium, temperature, added compounds, time since the change."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    medium: MediumKey
    temperature_c: float = DEFAULT_TEMPERATURE_C
    doses: tuple[Dose, ...] = ()
    hours: float | None = None


class ArraySpec(BaseModel):
    """What one stored column is: its series, strain, culture and reference."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    index: int
    header: str
    series: str
    strain: StrainKey = "DBY7286"
    sample: Condition
    reference: Condition | None
    reference_kind: ReferenceKind
    basis: str


class HeldOut(BaseModel):
    """A released column the loader does not store, with the source's reason."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    pattern: str
    series: str
    reason: str
    source: SourcedValue


HELD_OUT: tuple[HeldOut, ...] = (
    HeldOut(
        pattern=r"^(Diauxic Shift Timecourse - 0 h|diauxic shift timecourse ?[\d.]+"
        r"( h)?)$",
        series="diauxic shift",
        reason="arrays of DeRisi et al. 1997 the release re-carries; this paper and "
        "its supplement state no strain, culture or reference for them and DeRisi "
        "1997 is not mirrored",
        source=DERISI_ARRAYS,
    ),
    HeldOut(
        pattern=r"^YAP1 overexpression$",
        series="YAP1 overexpression",
        reason="an array of DeRisi et al. 1997 the release re-carries; this paper "
        "describes the MSN2 and MSN4 constructs only and DeRisi 1997 is not mirrored",
        source=DERISI_YAP1,
    ),
)

_MM = ConcentrationUnit.millimolar
_SORBITOL = Dose(compound="sorbitol", value=1.0, unit=ConcentrationUnit.molar)
_HOURS_PER: dict[str, float] = {
    "min": 1 / 60,
    "min.": 1 / 60,
    "minutes": 1 / 60,
    "h": 1.0,
    "d": 24.0,
}
_BEFORE = "the same culture before the change (Cy3)"


def _hours(amount: str, unit: str = "min") -> float:
    return float(amount) * _HOURS_PER[unit]


def _ypd(
    temperature_c: float = DEFAULT_TEMPERATURE_C,
    *doses: Dose,
    hours: float | None = None,
) -> Condition:
    return Condition(
        medium="YPD", temperature_c=temperature_c, doses=doses, hours=hours
    )


_Parts = tuple[Condition, Condition | None, ReferenceKind, str]
_Rule = tuple[str, str, Callable[["re.Match[str]"], _Parts]]


def _shift(sample: Condition, reference: Condition, basis: str = _BEFORE) -> _Parts:
    return sample, reference, "same_culture_before_change", basis


def _pool(sample: Condition, series: str) -> _Parts:
    return (
        sample,
        None,
        "reference_pool",
        f"equal-mass pool of total RNA from every sample of the {series} series (Cy3)",
    )


def _dose(compound: CompoundKey, value: float) -> Dose:
    return Dose(compound=compound, value=value, unit=_MM)


def _hs2(m: re.Match[str]) -> _Parts:
    minutes = int(m[1])
    sample = _ypd(25.0) if minutes == 0 else _ypd(37.0, hours=_hours(m[1]))
    return _pool(sample, "hs-2")


def _dtt2(m: re.Match[str]) -> _Parts:
    minutes = int(m[1])
    sample = (
        _ypd(25.0)
        if minutes == 0
        else _ypd(25.0, _dose("dithiothreitol", 2.5), hours=_hours(m[1]))
    )
    return _pool(sample, "dtt-2")


#: The carbon source a car-1 or car-2 header names, to its medium (YP glucose is YPD).
_CARBON_MEDIUM: dict[str, MediumKey] = {
    "glucose": "YPD",
    "ethanol": "YP ethanol",
    "fructose": "YP fructose",
    "galactose": "YP galactose",
    "mannose": "YP mannose",
    "raffinose": "YP raffinose",
    "sucrose": "YP sucrose",
}


def _carbon(sugar: str, series: str) -> _Parts:
    if sugar not in _CARBON_MEDIUM:
        raise ReleaseShapeError(f"unknown carbon source {sugar!r}")
    return _pool(Condition(medium=_CARBON_MEDIUM[sugar]), series)


_SCD = Condition(medium="SCD")
_GALACTOSE = Condition(medium="SC-Ura galactose")

#: series, header pattern, builder. Tried in order; a header matches exactly one.
RULES: tuple[_Rule, ...] = (
    (
        "hs-1",
        r"^Heat Shock (\d+) minutes hs-1$",
        lambda m: _shift(_ypd(37.0, hours=_hours(m[1])), _ypd(25.0)),
    ),
    ("hs-2", r"^Heat Shock (\d+) ?(?:minutes|inutes)\s+hs-2$", _hs2),
    (
        "37C to 25C",
        r"^37C to 25C shock - (\d+) min$",
        lambda m: _shift(_ypd(25.0, hours=_hours(m[1])), _ypd(37.0)),
    ),
    (
        "variable heat to 37C",
        r"^heat shock (\d+) to 37, 20 minutes$",
        lambda m: _shift(_ypd(37.0, hours=_hours("20")), _ypd(float(m[1]))),
    ),
    (
        "29C to 33C",
        r"^29C to 33C - (\d+) minutes$",
        lambda m: _shift(_ypd(33.0, hours=_hours(m[1])), _ypd(29.0)),
    ),
    (
        "33C vs 30C",
        r"^33C vs\. 30C - (90) minutes$",
        lambda m: (
            _ypd(33.0, hours=_hours(m[1])),
            _ypd(30.0),
            "other_culture",
            "the 30 C comparator the released header names (Cy3)",
        ),
    ),
    (
        "29C sorbitol to 33C sorbitol",
        r"^29C \+1M sorbitol to 33C \+ 1M sorbitol - (\d+) minutes$",
        lambda m: _shift(
            _ypd(33.0, _SORBITOL, hours=_hours(m[1])), _ypd(29.0, _SORBITOL)
        ),
    ),
    (
        "29C sorbitol to 33C no sorbitol",
        r"^29C \+1M sorbitol to 33C \+ \*NO sorbitol - (\d+) minutes$",
        lambda m: _shift(_ypd(33.0, hours=_hours(m[1])), _ypd(29.0, _SORBITOL)),
    ),
    (
        "H2O2 constant",
        r"^constant (0\.32) mM H2O2 \((\d+) min\) (?:redo|rescan)$",
        lambda m: _shift(
            _ypd(30.0, _dose("hydrogen peroxide", float(m[1])), hours=_hours(m[2])),
            _ypd(),
        ),
    ),
    (
        "menadione",
        r"^(1) ?mM Menadione \((\d+) min\) ?redo$",
        lambda m: _shift(
            _ypd(30.0, _dose("menadione bisulfite", float(m[1])), hours=_hours(m[2])),
            _ypd(),
        ),
    ),
    (
        "dtt-1",
        r"^(2\.5)mM DTT (\d+) min dtt-1$",
        lambda m: _shift(
            _ypd(25.0, _dose("dithiothreitol", float(m[1])), hours=_hours(m[2])),
            _ypd(25.0),
        ),
    ),
    ("dtt-2", r"^dtt (\d+) min\s+dtt-2$", _dtt2),
    (
        "diamide",
        r"^(1\.5) mM diamide \((\d+) min\)$",
        lambda m: _shift(
            _ypd(30.0, _dose("diamide", float(m[1])), hours=_hours(m[2])), _ypd()
        ),
    ),
    (
        "hyper-osmotic",
        r"^1M sorbitol - (\d+) min$",
        lambda m: _shift(_ypd(30.0, _SORBITOL, hours=_hours(m[1])), _ypd()),
    ),
    (
        "hypo-osmotic",
        r"^Hypo-osmotic shock - (\d+) min$",
        lambda m: _shift(_ypd(hours=_hours(m[1])), _ypd(30.0, _SORBITOL)),
    ),
    (
        "hypo-osmotic steady state",
        r"^steady-state 1M sorbitol$",
        lambda m: (
            _ypd(30.0, _SORBITOL),
            None,
            "unstated",
            "not stated: neither the header, the array list ('hypo-osmotic "
            "steady-state') nor the Methods name this array's reference",
        ),
    ),
    (
        "amino acid starvation",
        r"^aa starv ([\d.]+) (h)$",
        lambda m: _shift(Condition(medium="YNB-AA", hours=_hours(m[1], m[2])), _SCD),
    ),
    (
        "nitrogen depletion",
        r"^Nitrogen Depletion (\d+) (min\.|h|d)$",
        lambda m: _shift(Condition(medium="YNB-AA-AS", hours=_hours(m[1], m[2])), _SCD),
    ),
    (
        "ypd-2",
        r"^YPD (\d+) (h|d)\s+ypd-2$",
        lambda m: _shift(_ypd(hours=_hours(m[1], m[2])), _ypd()),
    ),
    (
        "ypd-1",
        r"^YPD stationary phase (\d+) (h|d) ypd-1$",
        lambda m: _shift(_ypd(25.0, hours=_hours(m[1], m[2])), _ypd(25.0)),
    ),
    (
        "MSN2 MSN4 overexpression",
        r"^Msn([24]) overexpression(?: \(repeat\))?$",
        lambda m: (
            _GALACTOSE,
            _GALACTOSE,
            "other_culture",
            "DBY7286 harboring the parent vector pRS416, grown as the sample (Cy3)",
        ),
    ),
    ("car-1", r"^(\w+) vs\. reference pool\s+car-1$", lambda m: _carbon(m[1], "car-1")),
    ("car-2", r"^YP (\w+) vs reference pool car-2$", lambda m: _carbon(m[1], "car-2")),
    (
        "ct-1",
        r"^(\d+) deg growth ct-1$",
        lambda m: (
            _ypd(float(m[1])),
            _ypd(33.0),
            "other_culture",
            "the culture grown continuously at 33 C (Cy3)",
        ),
    ),
    (
        "ct-2",
        r"^steady state (\d+) dec C ct-2(?: \(repeat hyb\))?$",
        lambda m: _pool(_ypd(float(m[1])), "ct-2"),
    ),
)

_SAME_STRAIN = "the same strain's culture before the change (Cy3)"
_H2O2_20 = _hours("20")
#: The ten regulator-series columns, by their exact released header: series, strain,
#: H2O2 dose (None for the heat arrays).
REGULATOR_ARRAYS: dict[str, tuple[str, StrainKey, float | None]] = {
    "DBY7286 37degree heat - 20 min": ("mutant heat", "DBY7286", None),
    "DBYmsn2-4- 37degree heat - 20 min": ("mutant heat", "msn2 msn4", None),
    "DBYmsn2/4 (real strain) + 37degrees (20 min)": ("mutant heat", "msn2 msn4", None),
    "DBYyap1- 37degree heat - 20 min (redo)": ("mutant heat", "yap1", None),
    "DBYyap1 + 37degree heat (repeat)": ("mutant heat", "yap1", None),
    "DBY7286 + 0.3 mM H2O2 (20 min)": ("mutant H2O2", "DBY7286", 0.3),
    "DBYmsn2msn4 (good strain) + 0.32 mM H2O2": ("mutant H2O2", "msn2 msn4", 0.32),
    "DBYmsn2/4 (real strain) + 0.32 mM H2O2 (20 min)": (
        "mutant H2O2",
        "msn2 msn4",
        0.32,
    ),
    "DBYyap1- + 0.3 mM H2O2 (20 min)": ("mutant H2O2", "yap1", 0.3),
    "DBYyap1 + 0.32 mM H2O2 (20 min)": ("mutant H2O2", "yap1", 0.32),
}
_OVEREXPRESSION_STRAIN: dict[str, StrainKey] = {
    "2": "MSN2 overexpression",
    "4": "MSN4 overexpression",
}


def held_out(header: str) -> HeldOut | None:
    """The hold-out rule a released header falls under, or None when it is stored."""
    for rule in HELD_OUT:
        if re.match(rule.pattern, header.strip()):
            return rule
    return None


def parse_header(index: int, header: str) -> ArraySpec:
    """The series, strain, culture and reference one released column header states."""
    text = header.strip()
    if text in REGULATOR_ARRAYS:
        series, strain, dose = REGULATOR_ARRAYS[text]
        sample = (
            _ypd(37.0, hours=_H2O2_20)
            if dose is None
            else _ypd(30.0, _dose("hydrogen peroxide", dose), hours=_H2O2_20)
        )
        return ArraySpec(
            index=index,
            header=header,
            series=series,
            strain=strain,
            sample=sample,
            reference=_ypd(),
            reference_kind="same_culture_before_change",
            basis=_SAME_STRAIN,
        )
    matches = [
        (series, m, build)
        for series, pattern, build in RULES
        if (m := re.match(pattern, text)) is not None
    ]
    if len(matches) != 1:
        raise ReleaseShapeError(
            f"column {index} {header!r} matches {[s for s, _, _ in matches]}"
        )
    series, match, build = matches[0]
    sample, reference, kind, basis = build(match)
    carrier: StrainKey = (
        _OVEREXPRESSION_STRAIN[match[1]]
        if series == "MSN2 MSN4 overexpression"
        else "DBY7286"
    )
    return ArraySpec(
        index=index,
        header=header,
        series=series,
        strain=carrier,
        sample=sample,
        reference=reference,
        reference_kind=kind,
        basis=basis,
    )


# --------------------------------------------------------------------------- #
# Media
# --------------------------------------------------------------------------- #
_YP_COMPONENTS = [c for c in YPD_LIQUID.components if c.compound.name != "D-glucose"]
_PERCENT = ConcentrationUnit.percent
_W_V = ConcentrationUnit.percent_w_v


def _yp(sugar: str) -> Media:
    """Liquid YP with one carbon source at 2% weight to volume."""
    return Media(
        name=f"YP + 2% (w/v) {sugar}, liquid",
        state="liquid",
        is_synthetic=False,
        base_medium="YP",
        components=[
            *_YP_COMPONENTS,
            MediaComponent(
                compound=resolved_compound(sugar),
                role=MediaComponentRole.carbon_source,
                concentration=Concentration(value=2.0, unit=_W_V),
                provenance=[CARBON_SOURCES],
            ),
        ],
        provenance=[CARBON_SOURCES],
    )


def _minimal(name: str, source: SourcedValue, *, ammonium: bool) -> Media:
    """The minimal medium the starved cultures were moved to, as the supplement
    writes its recipe: YNB, 2% glucose, 20 mg/L uracil, and limiting ammonium sulfate
    for the nitrogen-depletion medium.
    """
    components = [
        *YNB.components,
        MediaComponent(
            compound=resolved_compound("D-glucose"),
            role=MediaComponentRole.carbon_source,
            concentration=Concentration(value=2.0, unit=_PERCENT),
            provenance=[source],
            note="the supplement writes '2% glucose' with no w/v or v/v basis",
        ),
        MediaComponent(
            compound=resolved_compound("uracil"),
            role=MediaComponentRole.nucleobase,
            concentration=Concentration(value=20.0, unit=ConcentrationUnit.ug_per_ml),
            provenance=[source],
            note="20 mg/L, the supplement for the strain's ura3-52",
        ),
    ]
    if ammonium:
        components.append(
            MediaComponent(
                compound=resolved_compound("ammonium sulfate"),
                role=MediaComponentRole.nitrogen_source,
                concentration=Concentration(value=0.025, unit=_PERCENT),
                provenance=[source],
                note="the limiting nitrogen source; the supplement writes '0.025%' "
                "with no basis",
            )
        )
    return Media(
        name=name,
        state="liquid",
        is_synthetic=True,
        base_medium="YNB",
        components=components,
        provenance=[source],
    )


def _sc_ura_galactose() -> Media:
    """SC-Ura with 2% galactose in place of glucose (the plasmid cultures)."""
    return Media(
        name="SC-Ura + 2% galactose, liquid",
        state="liquid",
        is_synthetic=True,
        base_medium="YNB",
        components=[
            *(c for c in SC_URA.components if c.compound.name != "D-glucose"),
            MediaComponent(
                compound=resolved_compound("galactose"),
                role=MediaComponentRole.carbon_source,
                concentration=Concentration(value=2.0, unit=_PERCENT),
                provenance=[OVEREXPRESSION_MEDIUM],
                note="the supplement writes '2% galactose' with no w/v or v/v basis",
            ),
        ],
        dropouts=list(SC_URA.dropouts),
        provenance=[OVEREXPRESSION_MEDIUM],
    )


_MEDIA: dict[str, Callable[[], Media]] = {
    "YPD": lambda: restated(YPD_LIQUID, YPD_STATEMENT),
    "SCD": lambda: restated(SC, AMINO_ACID_STARVATION),
    "YNB-AA": lambda: _minimal(
        "YNB-AA, 2% glucose, 20 mg/L uracil (minimal medium lacking amino acids), "
        "liquid",
        AMINO_ACID_STARVATION,
        ammonium=False,
    ),
    "YNB-AA-AS": lambda: _minimal(
        "YNB-AA-AS, 2% glucose, 20 mg/L uracil, 0.025% ammonium sulfate (minimal "
        "medium without amino acids or adenine, limiting ammonium sulfate), liquid",
        NITROGEN_DEPLETION,
        ammonium=True,
    ),
    "SC-Ura galactose": _sc_ura_galactose,
    **{
        key: partial(_yp, key.removeprefix("YP "))
        for key in _CARBON_MEDIUM.values()
        if key != "YPD"
    },
}


def media(key: str) -> Media:
    """The medium one ``Condition.medium`` key names."""
    return _MEDIA[key]()


# --------------------------------------------------------------------------- #
# Environment
# --------------------------------------------------------------------------- #
_NO_VEHICLE: dict[str, str] = {
    "dithiothreitol": "the supplement adds DTT 'for a final concentration of 2.5 mM' "
    "and names no vehicle",
    "diamide": "the supplement adds '1.5 mM diamide (Sigma)' and names no vehicle",
}


def small_molecule(dose: Dose) -> SmallMoleculePerturbation:
    """One added compound at its dose, with the vehicle the supplement states.

    Sorbitol and hydrogen peroxide are delivered in the medium itself ("YPD
    supplemented with"), menadione bisulfite from a stock in water, and the supplement
    names no vehicle for DTT or diamide (a typed gap).
    """
    gaps = []
    solvent = None
    if dose.compound == "menadione bisulfite":
        solvent = Solvent(name="water")
    if dose.compound in _NO_VEHICLE:
        gaps.append(
            ProvenanceGap(
                field="solvent",
                reason=ProvenanceGapReason.not_reported_by_primary,
                looked_in=DTT.provenance,
                note=_NO_VEHICLE[dose.compound],
            )
        )
    return SmallMoleculePerturbation(
        compound=resolved_compound(dose.compound),
        concentration=Concentration(value=dose.value, unit=dose.unit),
        solvent=solvent,
        provenance_gaps=gaps,
    )


def environment(condition: Condition) -> Environment:
    """The culture a ``Condition`` states."""
    return Environment(
        media=media(condition.medium),
        temperature=Temperature(value=condition.temperature_c),
        perturbations=[small_molecule(dose) for dose in condition.doses],
        duration_hours=condition.hours,
    )


class Pool(BaseModel):
    """The cultures one reference pool mixes: their shared base and what differs."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    base: Literal["YPD", "YP"]
    temperature_c: float | None
    mixes: str
    source: SourcedValue


POOLS: dict[str, Pool] = {
    "hs-2": Pool(
        base="YPD",
        temperature_c=None,
        mixes="the 25 C culture and its 37 C time points",
        source=HS2_POOL,
    ),
    "dtt-2": Pool(
        base="YPD",
        temperature_c=25.0,
        mixes="the unstressed culture and its 2.5 mM DTT time points",
        source=DTT2_POOL,
    ),
    "car-1": Pool(
        base="YP",
        temperature_c=DEFAULT_TEMPERATURE_C,
        mixes="the cultures on each carbon source",
        source=CARBON_POOL,
    ),
    "car-2": Pool(
        base="YP",
        temperature_c=DEFAULT_TEMPERATURE_C,
        mixes="the cultures on each carbon source",
        source=CARBON_POOL,
    ),
    "ct-2": Pool(
        base="YPD",
        temperature_c=None,
        mixes="the cultures grown at each temperature",
        source=CT2_POOL,
    ),
}


def pool_environment(series: str) -> Environment:
    """The environment of a series' pooled reference RNA.

    A pool has no single culture, so its medium is the base the pooled cultures share,
    named as the pool it is (no carbon component for the carbon-source pools, which
    have no single one), and its temperature is a typed gap when the pooled cultures
    differ in it.
    """
    pool = POOLS[series]
    base = YPD_LIQUID if pool.base == "YPD" else None
    medium = Media(
        name=f"{pool.base}, liquid; reference RNA pooled in equal mass from "
        f"{pool.mixes} of the {series} series",
        state="liquid",
        is_synthetic=False,
        base_medium=pool.base,
        components=list(base.components) if base is not None else list(_YP_COMPONENTS),
        provenance=[YPD_STATEMENT, pool.source],
    )
    if pool.temperature_c is not None:
        return Environment(
            media=medium, temperature=Temperature(value=pool.temperature_c)
        )
    return Environment(
        media=medium,
        temperature=None,
        provenance_gaps=[
            ProvenanceGap(
                field="temperature",
                reason=ProvenanceGapReason.not_reported_by_primary,
                looked_in=pool.source.provenance,
                note=f"the pool mixes {pool.mixes}, so it has no single temperature",
            )
        ],
    )


def unstated_environment() -> Environment:
    """A reference culture no source describes: every field a typed gap."""

    def gap(field: str) -> ProvenanceGap:
        return ProvenanceGap(
            field=field,
            reason=ProvenanceGapReason.not_reported_by_primary,
            looked_in=HYPO_OSMOTIC_CONTROL.provenance,
            note="the header 'steady-state 1M sorbitol', the array list "
            "('hypo-osmotic steady-state') and the Methods name no reference for "
            "this array",
        )

    return Environment(
        media=Media(
            name=None,
            state=None,
            is_synthetic=None,
            provenance_gaps=[gap("name"), gap("state"), gap("is_synthetic")],
        ),
        temperature=None,
        aerobicity=None,
        provenance_gaps=[gap("temperature"), gap("aerobicity")],
    )


def reference_environment(spec: ArraySpec) -> Environment:
    """The Cy3 culture of one array, by its reference kind."""
    if spec.reference is not None:
        return environment(spec.reference)
    if spec.reference_kind == "reference_pool":
        return pool_environment(spec.series)
    return unstated_environment()


def reference_basis(spec: ArraySpec) -> str:
    """The denominator in the source's terms, then the array's released identity."""
    return f"{spec.basis} [released column {spec.index}: {spec.header!r}]"


# --------------------------------------------------------------------------- #
# Genotype
# --------------------------------------------------------------------------- #
YAP1 = ("YML007W", "YAP1")
MSN2 = ("YMR037C", "MSN2")
MSN4 = ("YKL062W", "MSN4")
_PLASMID: dict[StrainKey, tuple[tuple[str, str], str, SourcedValue]] = {
    "MSN2 overexpression": (MSN2, "pTS1", MSN2_PLASMID_STRAIN),
    "MSN4 overexpression": (MSN4, "pTS2", MSN4_PLASMID_STRAIN),
}


def _plasmid_copy(strain: StrainKey) -> GeneAdditionPerturbation:
    (systematic, standard), construct, _ = _PLASMID[strain]
    return GeneAdditionPerturbation(
        systematic_gene_name=systematic,
        gene_namespace=SGD_S288C_NAMESPACE,
        perturbed_gene_name=standard,
        source_organism="Saccharomyces cerevisiae",
        is_heterologous=False,
        localization=Localization.episomal_replicon,
        replicon_statement="parent vector pRS416",
        construct_name=construct,
        placement=None,
        provenance_gaps=[
            ProvenanceGap(
                field="placement",
                reason=ProvenanceGapReason.not_released_by_primary,
                looked_in=PLASMIDS.provenance,
                note=f"{construct} ('{standard} vector') was received from Tae Bum "
                "Shin; neither the paper nor its supplement deposits a plasmid "
                "sequence or names the promoter",
            )
        ],
    )


def genotype(strain: StrainKey) -> Genotype:
    """The edits a strain carries on DBY7286, as Table 1 and the supplement state."""
    if strain == "DBY7286":
        return Genotype(perturbations=[])
    if strain == "yap1":
        return Genotype(
            perturbations=[
                KanMxDeletionPerturbation(
                    systematic_gene_name=YAP1[0], perturbed_gene_name=YAP1[1]
                )
            ]
        )
    if strain == "msn2 msn4":
        return Genotype(
            perturbations=[
                KanMxDeletionPerturbation(
                    systematic_gene_name=MSN2[0], perturbed_gene_name=MSN2[1]
                ),
                MarkerDeletionPerturbation(
                    systematic_gene_name=MSN4[0],
                    perturbed_gene_name=MSN4[1],
                    marker="URA3",
                ),
            ]
        )
    return Genotype(perturbations=[_plasmid_copy(strain)])


def background() -> EukaryoticStrainBackground:
    """DBY7286: the S288C-derived MATa haploid every strain of the release is built on."""
    return EukaryoticStrainBackground(
        name=STRAIN.value,
        reference_strain="S288C",
        assembly_set=SGD_S288C_R64,
        genotype_statement="MATa ura3-52 GAL2",
        mating_type=MatingType.a,
        ploidy="haploid",
        alleles=[],
        provenance=[STRAIN, STRAIN_S288C],
    )


def genome_reference() -> StrainReferenceGenome:
    """DBY7286 on the S288C R64 coordinate system."""
    return StrainReferenceGenome(
        species="Saccharomyces cerevisiae",
        strain=STRAIN.value,
        ploidy="haploid",
        background=background(),
        assembly_set=SGD_S288C_R64,
        assembly_accession=SGD_S288C_R64_GENBANK_ACCESSION,
    )


def phenotype(
    column: ReleaseColumn, spec: ArraySpec, *, reference: bool = False
) -> MicroarrayExpressionRatioPhenotype:
    """The released log2(Cy5/Cy3) per ``UID``; the reference is the neutral 0."""
    return MicroarrayExpressionRatioPhenotype(
        expression_log2_ratio=(
            dict.fromkeys(column.values, 0.0) if reference else dict(column.values)
        ),
        measurement_type=MEASUREMENT_TYPE,
        reference_basis=reference_basis(spec),
        array_platform=ARRAY_PLATFORM,
        n_replicates=None,
        provenance_gaps=[N_REPLICATES_GAP],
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
    """``$DATA_ROOT/torchcell-raw/gaschGenomicExpressionPrograms2000``."""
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


def stored_columns(release: Release) -> list[tuple[ReleaseColumn, ArraySpec]]:
    """Every released column the loader stores, in release order, with its spec."""
    return [
        (column, parse_header(column.index, column.header))
        for column in release.columns
        if held_out(column.header) is None
    ]


# --------------------------------------------------------------------------- #
# Dataset
# --------------------------------------------------------------------------- #
@register_dataset
class MicroarrayRatioGasch2000Dataset(ExperimentDataset):
    """Gasch 2000 stress-response arrays as released: one record per array column."""

    organism = Organism.scerevisiae

    def __init__(
        self,
        root: str = DATASET_ROOT,
        io_workers: int = 0,
        transform: Callable[..., Any] | None = None,
        pre_transform: Callable[..., Any] | None = None,
        **kwargs: Any,
    ) -> None:
        """Initialize the dataset; it keys every value by its released UID, so it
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
        """The complete dataset file."""
        return [raw.name for raw in RAW_FILES]

    def download(self) -> None:
        """Link the mirror file into ``raw/`` after verifying its sha256 pin."""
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
        """Build one record per stored array column; write the LMDB and the ledgers."""
        verify_raw_files(self.raw_dir, {raw.name: raw.sha256 for raw in RAW_FILES})
        release = read_release(osp.join(self.raw_dir, RELEASE.name))
        self._check_shape(release)
        stored = stored_columns(release)

        genome = genome_reference()
        paper = publication()
        os.makedirs(self.preprocess_dir, exist_ok=True)
        os.makedirs(self.processed_dir, exist_ok=True)
        env, interned_env = self._open_write_lmdb(osp.join(self.processed_dir, "lmdb"))
        idx = 0
        with env.begin(write=True) as txn, interned_env.begin(write=True) as itxn:
            for column, spec in tqdm(stored, desc="gasch2000"):
                experiment = MicroarrayExpressionRatioExperiment(
                    dataset_name=self.name,
                    genotype=genotype(spec.strain),
                    environment=environment(spec.sample),
                    phenotype=phenotype(column, spec),
                )
                reference = MicroarrayExpressionRatioExperimentReference(
                    dataset_name=self.name,
                    genome_reference=genome,
                    environment_reference=reference_environment(spec),
                    phenotype_reference=phenotype(column, spec, reference=True),
                )
                txn.put(
                    f"{idx}".encode(),
                    self._intern_record(experiment, reference, paper, itxn),
                )
                idx += 1
        env.close()
        interned_env.close()
        self._write_ledgers(release, stored, idx)

    @staticmethod
    def _check_shape(release: Release) -> None:
        """The release is the pinned file's shape: arrays, genes, values, hold-outs."""
        n_values = sum(len(column.values) for column in release.columns)
        held = [c for c in release.columns if held_out(c.header) is not None]
        shape = {
            "arrays": (len(release.columns), N_ARRAYS),
            "genes": (len(release.uids), N_GENES),
            "values": (n_values, N_VALUES),
            "held-out arrays": (len(held), N_HELD_OUT),
            "held-out values": (sum(len(c.values) for c in held), N_HELD_OUT_VALUES),
        }
        off = {k: v for k, v in shape.items() if v[0] != v[1]}
        if off:
            raise ReleaseShapeError(f"release shape (found, pinned) is off: {off}")
        empty = [c.header for c in release.columns if not c.values]
        if empty:
            raise ReleaseShapeError(f"columns with no value: {empty}")

    def _write_ledgers(
        self,
        release: Release,
        stored: list[tuple[ReleaseColumn, ArraySpec]],
        n_stored: int,
    ) -> None:
        """Write the count accounting, the column table and the gene annotations."""
        table = ["\t".join(LEADING_COLUMNS)]
        table.extend(
            "\t".join(row)
            for row in zip(release.uids, release.names, release.gweights, strict=True)
        )
        Path(self.preprocess_dir, "gene_annotations.tsv").write_text(
            "\n".join(table) + "\n", encoding="utf-8"
        )
        held = [
            (column, rule)
            for column in release.columns
            if (rule := held_out(column.header)) is not None
        ]
        series = sorted({spec.series for _, spec in stored})
        accounting = {
            "citation_key": CITATION_KEY,
            "release": RELEASE.relpath,
            "release_sha256": RELEASE.sha256,
            "arrays_released": len(release.columns),
            "genes_released": len(release.uids),
            "values_released": sum(len(c.values) for c in release.columns),
            "records_stored": n_stored,
            "values_stored": sum(len(c.values) for c, _ in stored),
            "arrays_held_out": len(held),
            "values_held_out": sum(len(c.values) for c, _ in held),
            "held_out": [
                {
                    "column": column.index,
                    "header": column.header,
                    "series": rule.series,
                    "values": len(column.values),
                    "reason": rule.reason,
                    "quote": rule.source.quote,
                }
                for column, rule in held
            ],
            "arrays_by_reference_kind": {
                kind: sum(spec.reference_kind == kind for _, spec in stored)
                for kind in (
                    "same_culture_before_change",
                    "other_culture",
                    "reference_pool",
                    "unstated",
                )
            },
            "arrays_by_series": {
                name: sum(spec.series == name for _, spec in stored) for name in series
            },
            "header_notes": HEADER_NOTES,
            "arrays": [
                {
                    "record": i,
                    "values": len(column.values),
                    **spec.model_dump(mode="json"),
                }
                for i, (column, spec) in enumerate(stored)
            ],
        }
        Path(self.preprocess_dir, "release_accounting.json").write_text(
            json.dumps(accounting, indent=2) + "\n", encoding="utf-8"
        )
        log.info(
            "gasch2000: %d arrays released, %d records stored, %d held out",
            len(release.columns),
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
    source_uri=RELEASE.source_url,
    citation_key=CITATION_KEY,
    method=(
        "complete_dataset.txt of the authors' web supplement: the released "
        "log2(Cy5/Cy3) per UID, one record per array column"
    ),
    page="Mol Biol Cell 11:4241, Materials and Methods and web supplement",
)


def sourced_value_text(sv: SourcedValue, data_root: str | Path) -> str:
    """The text of the pinned file a quote was taken from, after its sha256 check.

    A quote sits in the raw mirror (the authors' data page) or in the OCR markdown of
    the literature mirror under the quote's own citation key (this paper, or Hose 2015
    for the strain's S288C derivation).
    """
    uri = sv.provenance.source_uri
    if uri.startswith(RAW_DIR_REL):
        path = Path(data_root, uri)
    else:
        path = Path(data_root, LIBRARY_ROOT_REL, str(sv.provenance.citation_key), uri)
    actual = sha256_file(path)
    if actual != sv.provenance.sha256:
        raise ValueError(f"{path}: sha256 {actual}, pinned {sv.provenance.sha256}")
    return path.read_text(
        encoding="latin-1" if uri.startswith(RAW_DIR_REL) else "utf-8"
    )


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
    comparison of the stored value columns with the pinned release and the
    sourced-quote audit. No genome is read, and no second source measured these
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
        dataset_name=DATASET_NAME,
        provenance=VERIFICATION_PROVENANCE,
        expected_count=N_STORED,
    )
    path = raw_mirror_dir(data_root) / RELEASE.relpath
    actual = sha256_file(path)
    if actual != RELEASE.sha256:
        raise ValueError(f"{path}: sha256 {actual}, pinned {RELEASE.sha256}")
    released = [column.values for column, _ in stored_columns(read_release(path))]
    report.add(l2_released_ratio_fidelity(records, released))
    report.add(_l3_provenance_audit(data_root))
    return report


def main() -> None:
    """Build the dataset and print its first record and its count accounting."""
    from dotenv import load_dotenv

    load_dotenv()
    root = osp.join(os.environ["DATA_ROOT"], DATASET_ROOT)
    dataset = MicroarrayRatioGasch2000Dataset(root=root)
    print(f"len = {len(dataset)}")
    print(dataset[0])
    accounting = json.loads(
        Path(root, "preprocess", "release_accounting.json").read_text()
    )
    print({k: v for k, v in accounting.items() if k != "arrays"})


if __name__ == "__main__":
    main()
