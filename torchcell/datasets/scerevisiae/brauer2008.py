# torchcell/datasets/scerevisiae/brauer2008
# [[torchcell.datasets.scerevisiae.brauer2008]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/datasets/scerevisiae/brauer2008
# Test file: tests/torchcell/datasets/scerevisiae/test_brauer2008.py
"""Brauer 2008 growth-rate-controlled chemostat transcriptomes (GEO GSE8825).

Brauer et al. 2008 (Mol Biol Cell 19:352-367, doi:10.1091/mbc.e07-08-0779; PMID
17959824) grew a prototrophic CEN.PK-derived strain and two auxotrophic versions of it
in 36 steady-state chemostats, six limiting nutrients (glucose, ammonium, phosphate,
sulfate, leucine, uracil) each at six dilution rates, and hybridized each culture's
Cy5-labeled cRNA against one Cy3-labeled reference (the glucose-limited chemostat at
D = 0.25 per hour) on an Agilent yeast oligo array (GEO platform GPL884).

WHAT THE RELEASE IS. GEO series GSE8825: 36 samples, one array per chemostat, 10,807
array features each. The family SOFT file carries, per feature and sample, ``VALUE``
("log(base 2) (R_PROCESSED_SIGNAL/G_PROCESSED_SIGNAL)"), the processed signal of each
channel and the mean foreground intensity of each channel, with no null cell (389,052
cells per column). The series matrix carries the same ``VALUE`` column and nothing
else; the loader checks that the two agree cell for cell (they do, as strings).

RECORD = one GSE8825 sample (one array of one chemostat), 36 records:

- GENOTYPE: the strain GEO names for the sample channel (ch2). DBY10085 is the
  prototroph and carries no perturbation; DBY9492 and DBY9497 carry the allele the
  paper names (``ura3-52``; ``leu2-3leu2-11`` as the paper prints it) as a
  ``NamedAllelePerturbation``. The paper names the allele by gene symbol only, so the
  S288C systematic name the leaf requires (YEL021W, YCL018W) is a derived identifier,
  recorded as such in ``identifier_mapping`` (route ``gene_symbol``).
- ENVIRONMENT: the limitation's medium of the paper's Table 1 (grams per liter;
  vitamins and metals deferred to Saldanha 2004, which is not mirrored), aerobic (air
  sparged), and ``dilution_rate_per_hour`` = the measured dilution rate GEO releases
  for the sample channel (0.052, not the nominal 0.05). The growth temperature is
  stated nowhere in the paper (it defers chemostat operation to Brauer 2005, not
  mirrored): a typed ``ProvenanceGap``.
- PHENOTYPE (``MicroarrayExpressionPhenotype``): ``expression_log2_ratio`` = the
  released ``VALUE`` (log2 of sample over reference, Cy5 over Cy3, already in the
  torchcell orientation), ``expression`` = the sample channel's
  ``R_PROCESSED_SIGNAL``, ``n_replicates`` 1 (one array of one culture), no
  dispersion (typed ``not_applicable_single_measurement`` gaps).
- REFERENCE: strain DBY10085 in the glucose-limited chemostat at D = 0.25 per hour,
  with the reference channel's ``G_PROCESSED_SIGNAL`` on the same array and the
  neutral log2 ratio 0.

ARRAY FEATURES AND KEYS. GPL884's ID is the Agilent feature number; its NAME column
is the released name of what the feature measures (an ORF name as Agilent annotated
it, or a control name). Every feature is stored under its released NAME, verbatim,
with no resolution against any genome. 4,007 names are carried by two features, 2,249
by one, and the four control names by many (BrightCorner 10, NegativeControl 89,
Pro25G 122, EQC 323): 6,260 names over 10,807 features. A phenotype is one value per
key, so the features of one name on one array, which are technical (one
hybridization of one culture's RNA), are combined INSIDE the record as their
arithmetic mean, for the log2 ratio and for each channel signal alike (the Kemmeren
2014 precedent for the same leaf). No feature is left out: the control features are
keys under their own names. ``preprocess/array_features.json`` counts all of it.

WHAT THE RELEASE CARRIES THAT A RECORD DOES NOT:

- the per-feature values behind a two-feature (or control) key: 10,807 released
  features per array become 6,260 keys (4,547 per array, 163,692 over 36 arrays, are
  folded into a mean);
- ``R_MEAN_SIGNAL`` and ``G_MEAN_SIGNAL`` (mean foreground intensity per channel):
  the phenotype leaf has one linear-signal field, which holds the processed signal
  the ratio was computed from. 778,104 released cells (2 x 389,052).

CONTRADICTIONS STORED AS REPORTED OR NOTED:

- GEO labels the N series "limiting nutrient : nitrate" and "Nitrate limited"; the
  paper and the GEO series design say ammonium / ammonia. The medium follows the
  paper; the GEO label is kept verbatim in ``preprocess/samples.csv``.
- The paper says "Features flagged as outliers due to low intensity or poor quality
  were excluded"; the GEO release carries no flag and no null, so every released cell
  is stored.
- Table 1 lists no nitrogen source for N limitation, no phosphate for P limitation
  and no sulfate for S limitation: the limiting nutrient's reagent and amount are not
  stated for those three, and the component says so (deferred to Saldanha 2004).

DATA SOURCE: ``GSE8825_family.soft.gz`` and ``GSE8825_series_matrix.txt.gz`` from the
GEO FTP tree, deposited in the raw mirror
``$DATA_ROOT/torchcell-raw/brauerCoordinationGrowthRate2008/`` by
``experiments/database/scripts/brauer2008_deposit_raw.py``. The loader reads the
mirror and verifies every sha256; the URLs are retrieval metadata.
"""

from __future__ import annotations

import csv
import gzip
import json
import logging
import os
import os.path as osp
from collections import Counter
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from typing import Any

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
from torchcell.data.experiment_dataset import verify_sha256
from torchcell.datamodels.compound_identity import resolved_compound
from torchcell.datamodels.schema import (
    ComponentDefinition,
    Compound,
    Concentration,
    ConcentrationUnit,
    DerivedIdentifierMapping,
    Environment,
    Experiment,
    ExperimentReference,
    Genotype,
    Media,
    MediaComponent,
    MediaComponentRole,
    MicroarrayExpressionExperiment,
    MicroarrayExpressionExperimentReference,
    MicroarrayExpressionPhenotype,
    NamedAllelePerturbation,
    Publication,
    ReferenceGenome,
)
from torchcell.datasets.dataset_registry import register_dataset
from torchcell.literature.manifest import ROLE_RAW_DATA, Manifest
from torchcell.sequence.genome.registry import (
    SCEREVISIAE_CENPK113_7D,
    SCEREVISIAE_CENPK113_7D_GENBANK_ACCESSION,
)
from torchcell.verification.levels import l0_structural, l1_count, l3_convention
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

CITATION_KEY = "brauerCoordinationGrowthRate2008"
DOI = "10.1091/mbc.e07-08-0779"
PMID = "17959824"
TITLE = (
    "Coordination of Growth Rate, Cell Cycle, Stress Response, and Metabolic Activity "
    "in Yeast"
)
RAW_DIR_REL = f"torchcell-raw/{CITATION_KEY}"
DATASET_ROOT = "data/torchcell/microarray_brauer2008"

GEO_SERIES = "GSE8825"
GEO_PLATFORM = "GPL884"
#: Array features per GSE8825 sample (``!Platform_data_row_count``).
N_ARRAY_FEATURES = 10807
#: GSE8825 samples (``^SAMPLE`` blocks of the family SOFT file).
N_GEO_SAMPLES = 36

#: The library mirror (MinerU OCR) the verbatim quotes are cut from.
PAPER_MD = "paper.md"
PAPER_MD_SHA256 = "406316eb674c65c6493f771507c6e2a30808ce614f3f1af58445c4a202fb34b3"

#: Deferral target, not mirrored: Saldanha, Brauer and Botstein 2004 (Mol Biol Cell
#: 15:4089-4104) holds the vitamins, metals and limiting-nutrient amounts. The key is
#: the one ``torchcell.datamodels.media`` already names for the Hackett 2020 media.
SALDANHA2004 = "saldanhaNutritionalHomeostasisBatch2004"


class RawFile(BaseModel):
    """One file of the raw mirror: its pinned bytes and origin."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    relpath: str
    role: str
    sha256: str
    bytes: int
    source_url: str
    description: str

    @property
    def name(self) -> str:
        """The file's basename, which is its name under ``raw/``."""
        return self.relpath.rsplit("/", 1)[-1]


_GEO_FTP = "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE8nnn/GSE8825"
SOFT = RawFile(
    relpath="data/GSE8825_family.soft.gz",
    role=ROLE_RAW_DATA,
    sha256="4cace10d6815dc42910577bd3d61e7f44de071de15acb0aff716f89b81bbeccf",
    bytes=8513622,
    source_url=f"{_GEO_FTP}/soft/GSE8825_family.soft.gz",
    description="The GSE8825 family SOFT file: the series header, the GPL884 platform "
    "table (feature number to released name) and all 36 sample tables (VALUE, the "
    "processed signal and the mean foreground intensity of each channel)",
)
SERIES_MATRIX = RawFile(
    relpath="data/GSE8825_series_matrix.txt.gz",
    role=ROLE_RAW_DATA,
    sha256="5a278cf7f16e0d52327478e980d5e15a76d76bf36d901b451323a60536fe915c",
    bytes=770337,
    source_url=f"{_GEO_FTP}/matrix/GSE8825_series_matrix.txt.gz",
    description="The GSE8825 series matrix: the VALUE column of every sample, keyed "
    "by feature number. Read only to check that it agrees with the SOFT file",
)
RAW_FILES: tuple[RawFile, ...] = (SOFT, SERIES_MATRIX)


# --------------------------------------------------------------------------- #
# Verbatim quotes
# --------------------------------------------------------------------------- #
def _paper(
    value: Any, quote: str, *, page: str, note: str | None = None
) -> SourcedValue:
    """Bind a value to a verbatim quote in the sha256-pinned library mirror."""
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


_STRAINS = "Materials and Methods, 'Culture Conditions, Strains, and Media'"
_ARRAYS = (
    "Materials and Methods, 'RNA Isolation, Labeling, Microarray Hybridization, and "
    "Data Collection'"
)
_TABLE1 = "Table 1, 'Composition of chemostat media (values in grams per liter)'"

_Q_DESIGN = (
    "Yeast cultures were grown in chemostats under 36 different continuous culture "
    "conditions, namely, six different limiting nutrients each at six different "
    "dilution rates."
)
_Q_LIMITS = (
    "Chemostat growth was limited by one of the following nutrients: glucose (G), "
    "ammonium (N), phosphate (P), sulfate (S), leucine (L), or uracil (U)."
)
_Q_VESSEL = (
    "Chemostats were established in 500-ml fermenter vessels (Sixfors; Infors AG, "
    "Bottmingen, Switzerland) containing 300 ml of culture volume, stirred at 400 rpm, "
    "and sparged with five standard liters per minute humidified and filtered air."
)
_Q_GROWTH_DEFERRED = (
    "Chemostat cultures were inoculated, monitored and grown to steady state as "
    "described previously (Brauer et al., 2005)."
)
_Q_PROTOTROPH = (
    "For nonauxotrophic limitations (G, N, P, and S), we used strain DBY10085 "
    "(relevant genotype Mata MAL2-8C), which is the prototrophic CEN.PK-derived "
    "strain described by van Dijken et al. (2000)."
)
_Q_AUXOTROPHS = (
    "For limitations with uracil (U) or leucine (L), we used nonreverting mutant "
    "versions of the same strain, i.e., DBY9492 (ura3-52) or DBY9497 (leu2-3leu2-11), "
    "respectively."
)
_Q_MEDIA = (
    "Chemostat cultures were grown in minimal defined (MD) media supplemented with "
    "glucose (G, N, P, and S limitations), L limitation, or U limitation."
)
_Q_ADJUSTED = (
    "Concentrations of the limiting nutrient were adjusted downward in each MD medium "
    "formulation."
)
_Q_TABLE1 = "Detailed base media compositions are given in Table 1."
_Q_SUPPLEMENTED = (
    "These solutions were autoclaved and supplemented with glucose, metals, and "
    "vitamins (and necessary uracil or leucine), added via sterile filtration as "
    "described previously (Saldanha et al., 2004)."
)
_Q_BATCH_AMOUNTS = (
    "Phosphate limiting medium contained a final concentration of 10 mg/ml potassium "
    "phosphate and was supplemented with either 200 mg/l final leucine or 40 mg/l "
    "final uracil where appropriate."
)
_Q_DYES = (
    "Each Cy5-labeled experimental cRNA sample was mixed with the Cy3-labeled "
    "reference cRNA"
)
_Q_EXTRACTION = "analyzed using Agilent Feature Extraction Software version 7.5."
_Q_OUTLIERS = (
    "Features flagged as outliers due to low intensity or poor quality were excluded"
)
_Q_REFERENCE = (
    "The reference RNA for all samples was taken from the glucose-limited chemostat "
    "grown at a dilution rate of 0.25 h"
)

#: Table 1, one row per compound, as the OCR renders it. Columns: G, N, P, S, L, U.
_Q_ROW_CACL2 = (
    "<td> $CaCl_{2} \\cdot 2H_{2}O$ </td><td>0.1</td><td>0.1</td><td>0.1</td>"
    "<td>0.1</td><td>0.1</td><td>0.1</td></tr>"
)
_Q_ROW_NACL = (
    "<td>NaCl</td><td>0.1</td><td>0.1</td><td>0.1</td><td>0.1</td><td>0.1</td>"
    "<td>0.1</td></tr>"
)
_Q_ROW_MGSO4 = (
    "<td> $MgSO_{4} \\cdot 7H_{2}O$ </td><td>0.5</td><td>0.5</td><td>0.5</td>"
    "<td></td><td>0.5</td><td>0.5</td></tr>"
)
_Q_ROW_MGCL = (
    "<td> $MgCl \\cdot 6H_{2}O$ </td><td></td><td></td><td></td><td>0.412</td>"
    "<td></td><td></td></tr>"
)
_Q_ROW_KH2PO4 = (
    "<td> $KH_{2}(PO_{4})_{2}$ </td><td>1</td><td>1</td><td></td><td>1</td><td>1</td>"
    "<td>1</td></tr>"
)
_Q_ROW_KCL = "<td>KCl</td><td></td><td></td><td>1</td><td></td><td></td><td></td></tr>"
_Q_ROW_NH4SO4 = (
    "<td> $(NH_{4})_{2}SO_{4}$ </td><td>5</td><td></td><td>5</td><td></td><td>5</td>"
    "<td>5</td></tr>"
)
_Q_ROW_NH4CL = (
    "<td> $NH_{4}Cl$ </td><td></td><td></td><td></td><td>4.05</td><td></td><td></td>"
    "</tr>"
)
_Q_ROW_GLUCOSE = (
    "<td>Glucose</td><td>0.8</td><td>5</td><td>5</td><td>5</td><td>5</td><td>5</td>"
    "</tr>"
)
_Q_ROW_LEUCINE = (
    "<td>Leucine</td><td></td><td></td><td></td><td></td><td>0.015</td><td></td></tr>"
)
_Q_ROW_URACIL = (
    "<td>Uracil</td><td></td><td></td><td></td><td></td><td></td><td>0.005</td></tr>"
)
_Q_ROW_VITAMINS = (
    '<td>Vitamins and metals</td><td></td><td colspan="5">As detailed in Saldanha et '
    "al. (2004)</td>"
)

DESIGN = _paper(36, _Q_DESIGN, page=_STRAINS)
LIMITING_NUTRIENTS = _paper(
    ("glucose", "ammonium", "phosphate", "sulfate", "leucine", "uracil"),
    _Q_LIMITS,
    page=_STRAINS,
)
AEROBICITY = _paper(
    "aerobic",
    _Q_VESSEL,
    page=_STRAINS,
    note="the vessels were sparged with air. The 500-ml vessel, the 300 ml culture "
    "volume and the 400 rpm stirring are stated here too; the served microarray "
    "experiment class declares the base Environment, which has no culture-format slot",
)
PROTOTROPH = _paper("DBY10085", _Q_PROTOTROPH, page=_STRAINS)
AUXOTROPHS = _paper(
    {"DBY9492": "ura3-52", "DBY9497": "leu2-3leu2-11"},
    _Q_AUXOTROPHS,
    page=_STRAINS,
    note="'leu2-3leu2-11' is the paper's own print (checked against the PDF page, not "
    "an OCR loss); it is stored verbatim as the allele name",
)
MEDIA_STATEMENT = _paper("minimal defined (MD) media", _Q_MEDIA, page=_STRAINS)
MEDIA_TABLE = _paper("Table 1", _Q_TABLE1, page=_STRAINS)
MEDIA_ADJUSTED = _paper(
    "limiting nutrient lowered in each formulation", _Q_ADJUSTED, page=_STRAINS
)
MEDIA_SUPPLEMENTED = _paper(
    "glucose, metals and vitamins added by sterile filtration, as in Saldanha 2004",
    _Q_SUPPLEMENTED,
    page=_STRAINS,
)
BATCH_AMOUNTS = _paper(
    "amounts stated for the batch-culture media paragraph",
    _Q_BATCH_AMOUNTS,
    page=_STRAINS,
    note="this sentence sits in the batch-culture paragraph and writes 10 mg/ml; "
    "Table 1 leaves the phosphate cell of P limitation empty, so no phosphate amount "
    "is copied into the chemostat medium",
)
DYE_ORIENTATION = _paper(
    "sample Cy5, reference Cy3",
    _Q_DYES,
    page=_ARRAYS,
    note="GEO agrees on all 36 samples: ch1 (the reference) is Cy3 and ch2 (the "
    "chemostat) is Cy5, so VALUE = log2(R/G) is log2(sample/reference)",
)
FEATURE_EXTRACTION = _paper(
    "Agilent Feature Extraction Software version 7.5", _Q_EXTRACTION, page=_ARRAYS
)
OUTLIER_EXCLUSION = _paper(
    "outlier features excluded in the paper's analysis",
    _Q_OUTLIERS,
    page=_ARRAYS,
    note="the GEO release carries no flag column and no null cell, so the exclusion "
    "cannot be reproduced and every released cell is stored",
)
REFERENCE_CULTURE = _paper(
    "glucose-limited chemostat, D = 0.25 per hour",
    _Q_REFERENCE,
    page=_ARRAYS,
    note="GEO ch1 on all 36 samples: 'limiting nutrient : glucose', 'dilution rate : "
    "D=0.25', 'Strain Name : DBY10085'",
)
GROWTH_DEFERRED = _paper(
    "chemostat operation deferred to Brauer 2005", _Q_GROWTH_DEFERRED, page=_STRAINS
)

SOURCED_VALUES: tuple[SourcedValue, ...] = (
    DESIGN,
    LIMITING_NUTRIENTS,
    AEROBICITY,
    PROTOTROPH,
    AUXOTROPHS,
    MEDIA_STATEMENT,
    MEDIA_TABLE,
    MEDIA_ADJUSTED,
    MEDIA_SUPPLEMENTED,
    BATCH_AMOUNTS,
    DYE_ORIENTATION,
    FEATURE_EXTRACTION,
    OUTLIER_EXCLUSION,
    REFERENCE_CULTURE,
    GROWTH_DEFERRED,
)

TEMPERATURE_GAP = ProvenanceGap(
    field="temperature",
    reason=ProvenanceGapReason.not_reported_by_primary,
    looked_in=Provenance(
        source_uri=PAPER_MD,
        citation_key=CITATION_KEY,
        sha256=PAPER_MD_SHA256,
        page=f"{_STRAINS}; GEO {GEO_SERIES} sample growth protocols",
    ),
    note="the Methods state the vessel, volume, stirring and air flow and give no "
    "growth temperature (the only temperature is the 60 C hybridization); GEO's "
    "growth protocol holds the limiting nutrient and the dilution rate only. The "
    "chemostat operation is deferred to Brauer et al. 2005 (Mol Biol Cell "
    "16:2503-2517), which is not mirrored",
)

_SINGLE_ARRAY_NOTE = (
    "one array of one chemostat culture (n = 1), so no dispersion exists. A name "
    "carried by several array features (two for most ORFs, more for the control "
    "names) holds the mean of those features, which are technical spots of one "
    "hybridization; the phenotype class has no field for the spot count"
)
_REFERENCE_NOTE = (
    "the reference channel of the same array (the glucose-limited D = 0.25 chemostat "
    "RNA, Cy3): one reading, no dispersion"
)


def _single_measurement_gaps(note: str) -> list[ProvenanceGap]:
    """The two uncertainty fields of a one-array phenotype, as typed absences."""
    return [
        ProvenanceGap(
            field=field,
            reason=ProvenanceGapReason.not_applicable_single_measurement,
            note=note,
        )
        for field in ("expression_log2_ratio_se", "expression_log2_ratio_variance")
    ]


# --------------------------------------------------------------------------- #
# Media: the paper's Table 1, one medium per limitation
# --------------------------------------------------------------------------- #
#: Table 1 column order.
LIMITATIONS: tuple[str, ...] = ("G", "N", "P", "S", "L", "U")
#: The limiting nutrient of each Table 1 column, as the paper names it.
LIMITATION_NUTRIENT: dict[str, str] = {
    "G": "glucose",
    "N": "ammonium",
    "P": "phosphate",
    "S": "sulfate",
    "L": "leucine",
    "U": "uracil",
}
#: GEO's ``limiting nutrient`` token of the sample channel, to the Table 1 column. GEO
#: writes "nitrate" for the series the paper (and GEO's own series design, "ammonia")
#: limits by ammonium; the token is kept verbatim in ``preprocess/samples.csv``.
GEO_NUTRIENT_LIMITATION: dict[str, str] = {
    "glucose": "G",
    "nitrate": "N",
    "phosphate": "P",
    "sulfate": "S",
    "leucine": "L",
    "uracil": "U",
}
#: The strain the paper assigns to each limitation.
LIMITATION_STRAIN: dict[str, str] = {
    "G": "DBY10085",
    "N": "DBY10085",
    "P": "DBY10085",
    "S": "DBY10085",
    "L": "DBY9497",
    "U": "DBY9492",
}

_SALT = MediaComponentRole.bulk_salt
_NITROGEN = MediaComponentRole.nitrogen_source


class _Row(BaseModel):
    """One Table 1 row: the compound, its role and its grams per liter by column."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    printed: str
    compound: str
    role: MediaComponentRole
    quote: str
    grams_per_liter: dict[str, float]
    note: str | None = None


def _all(value: float, *, but: str = "") -> dict[str, float]:
    """``value`` in every Table 1 column except the ones named in ``but``."""
    return {column: value for column in LIMITATIONS if column not in but}


TABLE1_ROWS: tuple[_Row, ...] = (
    _Row(
        printed="CaCl2.2H2O",
        compound="calcium chloride dihydrate",
        role=_SALT,
        quote=_Q_ROW_CACL2,
        grams_per_liter=_all(0.1),
    ),
    _Row(
        printed="NaCl",
        compound="sodium chloride",
        role=_SALT,
        quote=_Q_ROW_NACL,
        grams_per_liter=_all(0.1),
    ),
    _Row(
        printed="MgSO4.7H2O",
        compound="magnesium sulfate heptahydrate",
        role=_SALT,
        quote=_Q_ROW_MGSO4,
        grams_per_liter=_all(0.5, but="S"),
    ),
    _Row(
        printed="MgCl.6H2O",
        compound="magnesium chloride hexahydrate",
        role=_SALT,
        quote=_Q_ROW_MGCL,
        grams_per_liter={"S": 0.412},
        note="the table prints 'MgCl.6H2O'; the hexahydrate of magnesium chloride is "
        "MgCl2.6H2O, the sulfate-free replacement of the MgSO4.7H2O row",
    ),
    _Row(
        printed="KH2(PO4)2",
        compound="potassium dihydrogen phosphate",
        role=_SALT,
        quote=_Q_ROW_KH2PO4,
        grams_per_liter=_all(1.0, but="P"),
        note="the table prints 'KH2(PO4)2', which is no compound; read as monobasic "
        "potassium phosphate, KH2PO4, the salt the KCl row replaces under phosphate "
        "limitation",
    ),
    _Row(
        printed="KCl",
        compound="potassium chloride",
        role=_SALT,
        quote=_Q_ROW_KCL,
        grams_per_liter={"P": 1.0},
    ),
    _Row(
        printed="(NH4)2SO4",
        compound="ammonium sulfate",
        role=_NITROGEN,
        quote=_Q_ROW_NH4SO4,
        grams_per_liter=_all(5.0, but="NS"),
    ),
    _Row(
        printed="NH4Cl",
        compound="ammonium chloride",
        role=_NITROGEN,
        quote=_Q_ROW_NH4CL,
        grams_per_liter={"S": 4.05},
    ),
    _Row(
        printed="Glucose",
        compound="D-glucose",
        role=MediaComponentRole.carbon_source,
        quote=_Q_ROW_GLUCOSE,
        grams_per_liter={"G": 0.8, **_all(5.0, but="G")},
    ),
    _Row(
        printed="Leucine",
        compound="L-leucine",
        role=MediaComponentRole.amino_acid,
        quote=_Q_ROW_LEUCINE,
        grams_per_liter={"L": 0.015},
        note="the table writes 'Leucine'; recorded as the L-amino acid a leu2 "
        "auxotroph takes up",
    ),
    _Row(
        printed="Uracil",
        compound="uracil",
        role=MediaComponentRole.nucleobase,
        quote=_Q_ROW_URACIL,
        grams_per_liter={"U": 0.005},
    ),
)

#: The limitations whose limiting nutrient Table 1 leaves without a row or an amount.
UNSTATED_LIMITING: dict[str, tuple[str, MediaComponentRole]] = {
    "N": ("ammonium, growth-limiting; salt and amount not stated", _NITROGEN),
    "P": ("phosphate, growth-limiting; salt and amount not stated", _SALT),
    "S": ("sulfate, growth-limiting; salt and amount not stated", _SALT),
}


def _vitamins_and_metals() -> MediaComponent:
    """The Table 1 row that defers to Saldanha 2004."""
    return MediaComponent(
        compound=Compound(name="vitamins and metals, Saldanha 2004 formulation"),
        role=MediaComponentRole.other,
        definition=ComponentDefinition.composition_deferred,
        provenance=[
            _paper("as detailed in Saldanha 2004", _Q_ROW_VITAMINS, page=_TABLE1),
            MEDIA_SUPPLEMENTED,
        ],
        note="Table 1 gives no vitamin or trace-metal amount and defers to Saldanha et "
        "al. 2004, Mol Biol Cell 15:4089-4104, which is not mirrored",
        defers_to=[SALDANHA2004],
    )


def _unstated_limiting(limitation: str) -> MediaComponent:
    """The limiting nutrient of N, P or S limitation: named, with no reagent or amount."""
    name, role = UNSTATED_LIMITING[limitation]
    provenance = [LIMITING_NUTRIENTS, MEDIA_ADJUSTED]
    if limitation == "P":
        provenance.append(BATCH_AMOUNTS)
    return MediaComponent(
        compound=Compound(name=f"{name} (Brauer 2008)"),
        role=role,
        definition=ComponentDefinition.composition_deferred,
        provenance=provenance,
        note=f"Table 1 has no {LIMITATION_NUTRIENT[limitation]} source in the "
        f"{limitation} column: the limiting nutrient's reagent and its lowered amount "
        "are not stated there and sit in Saldanha et al. 2004, which is not mirrored",
        defers_to=[SALDANHA2004],
    )


def media_of(limitation: str) -> Media:
    """The chemostat medium of one Table 1 column."""
    components = [
        MediaComponent(
            compound=resolved_compound(row.compound),
            role=row.role,
            concentration=Concentration(
                value=row.grams_per_liter[limitation], unit=ConcentrationUnit.g_per_l
            ),
            provenance=[
                _paper(
                    f"{row.printed}: {row.grams_per_liter[limitation]} g/l under "
                    f"{limitation} limitation",
                    row.quote,
                    page=_TABLE1,
                )
            ],
            note=row.note,
        )
        for row in TABLE1_ROWS
        if limitation in row.grams_per_liter
    ]
    if limitation in UNSTATED_LIMITING:
        components.append(_unstated_limiting(limitation))
    components.append(_vitamins_and_metals())
    return Media(
        name=f"{LIMITATION_NUTRIENT[limitation]}-limited minimal defined chemostat "
        "medium (Brauer 2008 Table 1), liquid",
        state="liquid",
        is_synthetic=True,
        base_medium=None,
        components=components,
        provenance=[MEDIA_STATEMENT, MEDIA_TABLE],
    )


MEDIA: dict[str, Media] = {
    limitation: media_of(limitation) for limitation in LIMITATIONS
}

#: The reference channel's culture, as GEO states it on every sample (ch1).
REFERENCE_STRAIN = "DBY10085"
REFERENCE_NUTRIENT = "glucose"
REFERENCE_DILUTION_RATE = 0.25


def environment(limitation: str, dilution_rate: float) -> Environment:
    """One chemostat: its Table 1 medium, air sparging and released dilution rate."""
    return Environment(
        media=MEDIA[limitation],
        temperature=None,
        aerobicity=AEROBICITY.value,
        dilution_rate_per_hour=dilution_rate,
        provenance_gaps=[TEMPERATURE_GAP],
    )


# --------------------------------------------------------------------------- #
# Genotypes
# --------------------------------------------------------------------------- #
class _Allele(BaseModel):
    """The allele the paper names for an auxotrophic strain."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    allele_name: str
    gene_symbol: str
    systematic_gene_name: str


#: The paper names each allele by gene symbol only ("DBY9492 (ura3-52) or DBY9497
#: (leu2-3leu2-11)"). The named-allele leaf requires an S288C systematic name, so the
#: ORF of the symbol (URA3 = YEL021W, LEU2 = YCL018W, as GPL884 itself pairs them in
#: its ORF and GENE_SYMBOL columns) is stored as a DERIVED identifier.
STRAIN_ALLELES: dict[str, _Allele | None] = {
    "DBY10085": None,
    "DBY9492": _Allele(
        allele_name="ura3-52", gene_symbol="ura3", systematic_gene_name="YEL021W"
    ),
    "DBY9497": _Allele(
        allele_name="leu2-3leu2-11", gene_symbol="leu2", systematic_gene_name="YCL018W"
    ),
}


def genotype_of(strain: str) -> Genotype:
    """The released strain as a genotype: no edit, or the one allele the paper names."""
    allele = STRAIN_ALLELES[strain]
    if allele is None:
        return Genotype(perturbations=[])
    return Genotype(
        perturbations=[
            NamedAllelePerturbation(
                systematic_gene_name=allele.systematic_gene_name,
                perturbed_gene_name=allele.gene_symbol,
                allele_name=allele.allele_name,
                strain_id=strain,
                identifier_mapping=DerivedIdentifierMapping(
                    source_identifier=allele.gene_symbol, route="gene_symbol"
                ),
            )
        ]
    )


def genome_reference() -> ReferenceGenome:
    """DBY10085, the prototrophic CEN.PK-derived strain, on the CEN.PK113-7D set."""
    return ReferenceGenome(
        species="Saccharomyces cerevisiae",
        strain=PROTOTROPH.value,
        assembly_set=SCEREVISIAE_CENPK113_7D,
        assembly_accession=SCEREVISIAE_CENPK113_7D_GENBANK_ACCESSION,
    )


# --------------------------------------------------------------------------- #
# Readers
# --------------------------------------------------------------------------- #
def _data_root() -> str:
    """``DATA_ROOT`` from the environment (the mirror and the build tree live under it)."""
    return os.environ["DATA_ROOT"]


def raw_mirror_dir(data_root: str | None = None) -> Path:
    """``$DATA_ROOT/torchcell-raw/brauerCoordinationGrowthRate2008``."""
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


PLATFORM_HEADER = (
    "ID\tCOL\tROW\tNAME\tSPOT_ID\tCONTROL_TYPE\tORF\tGENE_SYMBOL\tACCESSION_STRING"
    "\tDESCRIPTION"
)
SAMPLE_HEADER = (
    "ID_REF\tVALUE\tR_PROCESSED_SIGNAL\tG_PROCESSED_SIGNAL\tR_MEAN_SIGNAL"
    "\tG_MEAN_SIGNAL"
)
#: GEO's description of the VALUE column, the same on every sample.
VALUE_DESCRIPTION = "log(base 2) (R_PROCESSED_SIGNAL/G_PROCESSED_SIGNAL)"
#: The released columns no record field holds (see the module docstring).
COLUMNS_NOT_STORED: tuple[str, ...] = ("R_MEAN_SIGNAL", "G_MEAN_SIGNAL")

#: What every sample's header must say: the design the loader's orientation, reference
#: and platform statements rest on. A sample off it is refused, not reinterpreted.
_SAMPLE_DESIGN: dict[str, list[str]] = {
    "!Sample_channel_count": ["2"],
    "!Sample_label_ch1": ["Cy3"],
    "!Sample_label_ch2": ["Cy5"],
    "!Sample_platform_id": [GEO_PLATFORM],
    "!Sample_characteristics_ch1": [f"Strain Name : {REFERENCE_STRAIN}"],
    "!Sample_growth_protocol_ch1": [
        f"limiting nutrient : {REFERENCE_NUTRIENT}",
        f"dilution rate : D={REFERENCE_DILUTION_RATE}",
    ],
}


class PlatformFeature(BaseModel):
    """One GPL884 row: the feature number, its released name and its control type."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    feature_id: str
    name: str
    control_type: str


class SoftSample(BaseModel):
    """One GSE8825 sample: its header fields and its five columns, in feature order."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    gsm: str
    title: str
    strain: str
    geo_limiting_nutrient: str
    dilution_rate: float
    value_text: tuple[str, ...]
    log2_ratio: tuple[float, ...]
    sample_signal: tuple[float, ...]
    reference_signal: tuple[float, ...]
    sample_mean_signal: tuple[float, ...]
    reference_mean_signal: tuple[float, ...]

    @property
    def limitation(self) -> str:
        """The Table 1 column of the sample's limiting nutrient."""
        return GEO_NUTRIENT_LIMITATION[self.geo_limiting_nutrient]


class SoftRelease(BaseModel):
    """The family SOFT file: the platform's features and every sample."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    features: tuple[PlatformFeature, ...]
    samples: tuple[SoftSample, ...]

    @property
    def features_by_name(self) -> dict[str, list[int]]:
        """Released name to the positions of the features that carry it."""
        by_name: dict[str, list[int]] = {}
        for position, feature in enumerate(self.features):
            by_name.setdefault(feature.name, []).append(position)
        return by_name


def _table(lines: list[str], begin: str, end: str, start: int) -> list[str]:
    """The lines between a SOFT table's begin and end markers, header first."""
    first = lines.index(begin, start)
    return lines[first + 1 : lines.index(end, first)]


def _header(block: list[str]) -> dict[str, list[str]]:
    """``!Key = value`` lines of one SOFT block, values in file order per key."""
    header: dict[str, list[str]] = {}
    for line in block:
        if line.startswith("!") and " = " in line:
            key, value = line.split(" = ", 1)
            header.setdefault(key, []).append(value)
    return header


def _token(values: list[str], prefix: str, gsm: str) -> str:
    """The one value of a header key that starts with ``prefix``, without it."""
    found = [value[len(prefix) :] for value in values if value.startswith(prefix)]
    if len(found) != 1:
        raise RuntimeError(f"{gsm}: expected one {prefix!r} line, found {len(found)}")
    return found[0]


def _read_sample(block: list[str], feature_ids: list[str]) -> SoftSample:
    """Parse one ``^SAMPLE`` block and check it against the series design."""
    gsm = block[0].split(" = ", 1)[1]
    header = _header(block)
    for key, expected in _SAMPLE_DESIGN.items():
        if header.get(key) != expected:
            raise RuntimeError(
                f"{gsm}: {key} is {header.get(key)}, not {expected}; the sample is "
                "off the series design"
            )
    described = [line for line in block if line.startswith("#VALUE = ")]
    if described != [f"#VALUE = {VALUE_DESCRIPTION}"]:
        raise RuntimeError(f"{gsm}: VALUE is described as {described}")
    rows = _table(block, "!sample_table_begin", "!sample_table_end", 0)
    if rows[0] != SAMPLE_HEADER:
        raise RuntimeError(f"{gsm}: sample table header is {rows[0]!r}")
    cells = [row.split("\t") for row in rows[1:]]
    if [cell[0] for cell in cells] != feature_ids:
        raise RuntimeError(f"{gsm}: features differ from the {GEO_PLATFORM} table")
    strain = _token(header["!Sample_characteristics_ch2"], "Strain Name : ", gsm)
    nutrient = _token(
        header["!Sample_growth_protocol_ch2"], "limiting nutrient : ", gsm
    )
    rate = _token(header["!Sample_growth_protocol_ch2"], "dilution rate : D=", gsm)
    sample = SoftSample(
        gsm=gsm,
        title=header["!Sample_title"][0],
        strain=strain,
        geo_limiting_nutrient=nutrient,
        dilution_rate=float(rate),
        value_text=tuple(cell[1] for cell in cells),
        log2_ratio=tuple(float(cell[1]) for cell in cells),
        sample_signal=tuple(float(cell[2]) for cell in cells),
        reference_signal=tuple(float(cell[3]) for cell in cells),
        sample_mean_signal=tuple(float(cell[4]) for cell in cells),
        reference_mean_signal=tuple(float(cell[5]) for cell in cells),
    )
    if LIMITATION_STRAIN[sample.limitation] != strain:
        raise RuntimeError(
            f"{gsm}: GEO names strain {strain} under {nutrient} limitation; the paper "
            f"assigns {LIMITATION_STRAIN[sample.limitation]}"
        )
    return sample


def read_soft(path: str | Path) -> SoftRelease:
    """Read the GSE8825 family SOFT file: the GPL884 table and every sample table.

    Every cell is a number in the release (no null), so a cell that does not parse
    raises instead of being skipped.
    """
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        lines = handle.read().splitlines()
    platform = _table(lines, "!platform_table_begin", "!platform_table_end", 0)
    if platform[0] != PLATFORM_HEADER:
        raise RuntimeError(f"{GEO_PLATFORM} table header is {platform[0]!r}")
    features = tuple(
        PlatformFeature(feature_id=cell[0], name=cell[3], control_type=cell[5])
        for cell in (row.split("\t") for row in platform[1:])
    )
    feature_ids = [feature.feature_id for feature in features]
    if len(set(feature_ids)) != N_ARRAY_FEATURES or len(features) != N_ARRAY_FEATURES:
        raise RuntimeError(
            f"{GEO_PLATFORM} holds {len(features)} features, not unique "
            f"{N_ARRAY_FEATURES}"
        )
    starts = [i for i, line in enumerate(lines) if line.startswith("^SAMPLE = ")]
    if len(starts) != N_GEO_SAMPLES:
        raise RuntimeError(
            f"{GEO_SERIES} holds {len(starts)} samples, not {N_GEO_SAMPLES}"
        )
    samples = tuple(
        _read_sample(lines[start:stop], feature_ids)
        for start, stop in zip(starts, [*starts[1:], len(lines)])
    )
    return SoftRelease(features=features, samples=samples)


def read_series_matrix(path: str | Path) -> dict[str, tuple[str, ...]]:
    """The series matrix's VALUE column of each sample, as text, in file row order."""
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        lines = handle.read().splitlines()
    rows = _table(lines, "!series_matrix_table_begin", "!series_matrix_table_end", 0)
    columns = [cell.strip('"') for cell in rows[0].split("\t")]
    if columns[0] != "ID_REF":
        raise RuntimeError(f"series matrix header starts with {columns[0]!r}")
    cells = [row.split("\t") for row in rows[1:]]
    return {
        gsm: tuple(cell[position] for cell in cells)
        for position, gsm in enumerate(columns)
    }


def check_series_matrix(
    release: SoftRelease, matrix: dict[str, tuple[str, ...]]
) -> None:
    """The series matrix and the SOFT file release the same VALUE, cell for cell."""
    feature_ids = tuple(feature.feature_id for feature in release.features)
    if matrix["ID_REF"] != feature_ids:
        raise RuntimeError("series matrix rows differ from the SOFT platform table")
    if sorted(matrix) != sorted(["ID_REF", *(s.gsm for s in release.samples)]):
        raise RuntimeError("series matrix samples differ from the SOFT samples")
    for sample in release.samples:
        if matrix[sample.gsm] != sample.value_text:
            raise RuntimeError(
                f"{sample.gsm}: series matrix VALUE differs from the SOFT VALUE"
            )


# --------------------------------------------------------------------------- #
# Records
# --------------------------------------------------------------------------- #
def _mean_by_name(
    by_name: dict[str, list[int]], column: tuple[float, ...]
) -> dict[str, float]:
    """One value per released name: the mean over the features that carry it."""
    return {
        name: sum(column[position] for position in positions) / len(positions)
        for name, positions in by_name.items()
    }


def phenotype_of(
    sample: SoftSample, by_name: dict[str, list[int]]
) -> MicroarrayExpressionPhenotype:
    """The chemostat's channel: released log2 ratio and processed signal per name."""
    return MicroarrayExpressionPhenotype(
        expression=_mean_by_name(by_name, sample.sample_signal),
        expression_log2_ratio=_mean_by_name(by_name, sample.log2_ratio),
        expression_log2_ratio_se=None,
        expression_log2_ratio_variance=None,
        n_replicates=dict.fromkeys(by_name, 1),
        provenance_gaps=_single_measurement_gaps(_SINGLE_ARRAY_NOTE),
    )


def reference_phenotype(
    sample: SoftSample, by_name: dict[str, list[int]]
) -> MicroarrayExpressionPhenotype:
    """The reference channel of the same array: its signal and the neutral ratio 0."""
    return MicroarrayExpressionPhenotype(
        expression=_mean_by_name(by_name, sample.reference_signal),
        expression_log2_ratio=dict.fromkeys(by_name, 0.0),
        expression_log2_ratio_se=None,
        expression_log2_ratio_variance=None,
        n_replicates=dict.fromkeys(by_name, 1),
        provenance_gaps=_single_measurement_gaps(_REFERENCE_NOTE),
    )


def build_records(
    release: SoftRelease, dataset_name: str
) -> Iterator[
    tuple[MicroarrayExpressionExperiment, MicroarrayExpressionExperimentReference]
]:
    """One (experiment, reference) pair per released sample, in release order."""
    by_name = release.features_by_name
    reference_genome = genome_reference()
    reference_environment = environment("G", REFERENCE_DILUTION_RATE)
    for sample in release.samples:
        experiment = MicroarrayExpressionExperiment(
            dataset_name=dataset_name,
            genotype=genotype_of(sample.strain),
            environment=environment(sample.limitation, sample.dilution_rate),
            phenotype=phenotype_of(sample, by_name),
        )
        reference = MicroarrayExpressionExperimentReference(
            dataset_name=dataset_name,
            genome_reference=reference_genome,
            environment_reference=reference_environment.model_copy(),
            phenotype_reference=reference_phenotype(sample, by_name),
        )
        yield experiment, reference


@register_dataset
class MicroarrayBrauer2008Dataset(ExperimentDataset):
    """Brauer 2008 chemostat transcriptomes as released: one record per GSE8825 array."""

    organism = Organism.scerevisiae

    def __init__(
        self,
        root: str = DATASET_ROOT,
        io_workers: int = 0,
        transform: Callable[..., Any] | None = None,
        pre_transform: Callable[..., Any] | None = None,
        **kwargs: Any,
    ) -> None:
        """Initialize the dataset; it keys every feature by its released name, so it
        reads no genome.
        """
        super().__init__(root, io_workers, transform, pre_transform, **kwargs)

    @property
    def experiment_class(self) -> type[Experiment]:
        """Experiment schema class produced by this dataset."""
        return MicroarrayExpressionExperiment

    @property
    def reference_class(self) -> type[ExperimentReference]:
        """Experiment-reference schema class produced by this dataset."""
        return MicroarrayExpressionExperimentReference

    @property
    def raw_file_names(self) -> list[str]:
        """The GSE8825 family SOFT file and series matrix."""
        return [raw.name for raw in RAW_FILES]

    def download(self) -> None:
        """Link the two mirror files into ``raw/`` after verifying their sha256 pins."""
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
        """Build one record per released sample; write the LMDB and the ledgers."""
        verify_raw_files(self.raw_dir, {raw.name: raw.sha256 for raw in RAW_FILES})
        release = read_soft(osp.join(self.raw_dir, SOFT.name))
        check_series_matrix(
            release, read_series_matrix(osp.join(self.raw_dir, SERIES_MATRIX.name))
        )
        publication = Publication(
            pubmed_id=PMID,
            pubmed_url=f"https://pubmed.ncbi.nlm.nih.gov/{PMID}/",
            doi=DOI,
            doi_url=f"https://doi.org/{DOI}",
        )
        os.makedirs(self.preprocess_dir, exist_ok=True)
        os.makedirs(self.processed_dir, exist_ok=True)
        env, interned_env = self._open_write_lmdb(osp.join(self.processed_dir, "lmdb"))
        idx = 0
        with env.begin(write=True) as txn, interned_env.begin(write=True) as itxn:
            for experiment, reference in tqdm(
                build_records(release, self.name),
                total=len(release.samples),
                desc="brauer2008",
            ):
                txn.put(
                    f"{idx}".encode(),
                    self._intern_record(experiment, reference, publication, itxn),
                )
                idx += 1
        env.close()
        interned_env.close()
        self._write_ledgers(release, idx)

    def _write_ledgers(self, release: SoftRelease, n_written: int) -> None:
        """The sample table and the feature census, beside the LMDB."""
        if n_written != len(release.samples):
            raise RuntimeError(
                f"wrote {n_written} records for {len(release.samples)} released samples"
            )
        with open(
            osp.join(self.preprocess_dir, "samples.csv"), "w", newline=""
        ) as handle:
            writer = csv.writer(handle)
            writer.writerow(
                [
                    "record",
                    "gsm",
                    "title",
                    "strain",
                    "geo_limiting_nutrient",
                    "limitation",
                    "paper_limiting_nutrient",
                    "dilution_rate_per_hour",
                ]
            )
            for record, sample in enumerate(release.samples):
                writer.writerow(
                    [
                        record,
                        sample.gsm,
                        sample.title,
                        sample.strain,
                        sample.geo_limiting_nutrient,
                        sample.limitation,
                        LIMITATION_NUTRIENT[sample.limitation],
                        sample.dilution_rate,
                    ]
                )
        by_name = release.features_by_name
        n_features = len(release.features)
        n_samples = len(release.samples)
        census = {
            "source_records": n_samples,
            "stored_records": n_written,
            "n_features": n_features,
            "n_keys": len(by_name),
            "features_per_key": {
                str(count): n
                for count, n in sorted(
                    Counter(len(positions) for positions in by_name.values()).items()
                )
            },
            "control_features": dict(
                sorted(
                    Counter(
                        feature.name
                        for feature in release.features
                        if feature.control_type != "FALSE"
                    ).items()
                )
            ),
            "released_cells_per_column": n_features * n_samples,
            "stored_values_per_layer": len(by_name) * n_samples,
            "feature_values_combined_by_mean": (n_features - len(by_name)) * n_samples,
            "columns_not_stored": list(COLUMNS_NOT_STORED),
            "cells_not_stored": len(COLUMNS_NOT_STORED) * n_features * n_samples,
        }
        with open(osp.join(self.preprocess_dir, "array_features.json"), "w") as handle:
            json.dump(census, handle, indent=2)
        log.info(
            "Brauer2008: wrote %d records; %d features under %d released names",
            n_written,
            n_features,
            len(by_name),
        )

    def preprocess_raw(self, df: Any, preprocess: dict[str, Any] | None = None) -> Any:
        """Preprocessing is handled inside process() for this dataset."""
        return df

    def create_experiment(self) -> None:
        """Experiment construction is handled inline in process() for this dataset."""
        raise NotImplementedError


# --------------------------------------------------------------------------- #
# Verification (L0-L4)
# --------------------------------------------------------------------------- #
DATASET_NAME = "microarray_brauer2008"

VERIFICATION_PROVENANCE = Provenance(
    source_uri=f"https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc={GEO_SERIES}",
    citation_key=CITATION_KEY,
    sha256=SOFT.sha256,
    method=(
        f"{GEO_SERIES} family SOFT ({GEO_PLATFORM}): one record per array, VALUE = "
        "log2(R_PROCESSED_SIGNAL/G_PROCESSED_SIGNAL) of the chemostat (Cy5) over the "
        "glucose-limited D = 0.25 per hour reference (Cy3), the features of one "
        "released name combined by their mean"
    ),
    page="Mol Biol Cell 19:352, Materials and Methods",
)


def _l1_name_completeness(records: Sequence[dict[str, Any]]) -> LevelResult:
    """L1: every record carries the same released names in each stored layer."""
    layers = [
        frozenset(layer)
        for record in records
        for layer in (
            record["experiment"]["phenotype"]["expression_log2_ratio"],
            record["experiment"]["phenotype"]["expression"],
            record["reference"]["phenotype_reference"]["expression_log2_ratio"],
            record["reference"]["phenotype_reference"]["expression"],
        )
    ]
    distinct = set(layers)
    return LevelResult(
        level=Level.L1,
        name="name_completeness",
        passed=len(distinct) == 1,
        message=f"{len(layers)} stored layers carry {len(distinct)} distinct name set(s)",
        details={
            "n_layers": len(layers),
            "n_name_sets": len(distinct),
            "n_names": sorted(len(names) for names in distinct),
        },
    )


def _l2_released_fidelity(
    records: Sequence[dict[str, Any]], release: SoftRelease
) -> LevelResult:
    """L2: the stored records are the records the release builds, each exactly once.

    A stored record names no GSM, so the comparison is a multiset one: every stored
    (experiment, reference) pair is validated back into its schema class and matched
    against one not-yet-matched pair rebuilt from the pinned SOFT file.
    """
    expected = list(build_records(release, MicroarrayBrauer2008Dataset.__name__))
    unmatched_stored = 0
    for record in records:
        pair = (
            MicroarrayExpressionExperiment.model_validate(record["experiment"]),
            MicroarrayExpressionExperimentReference.model_validate(record["reference"]),
        )
        if pair in expected:
            expected.remove(pair)
        else:
            unmatched_stored += 1
    passed = unmatched_stored == 0 and not expected
    return LevelResult(
        level=Level.L2,
        name="released_value_fidelity",
        passed=passed,
        message=(
            f"{len(records)} stored records equal the {GEO_SERIES} release exactly"
            if passed
            else f"{unmatched_stored} stored records are not in the {GEO_SERIES} "
            f"release and {len(expected)} released samples are not stored"
        ),
        details={
            "n_stored": len(records),
            "n_released": len(release.samples),
            "n_stored_not_released": unmatched_stored,
            "n_released_not_stored": len(expected),
        },
    )


def _l3_reference_zero(records: Sequence[dict[str, Any]]) -> LevelResult:
    """L3: the reference channel states the neutral log2 ratio 0 for every name."""
    values = [
        float(value)
        for record in records
        for value in record["reference"]["phenotype_reference"][
            "expression_log2_ratio"
        ].values()
    ]
    nonzero = sum(1 for value in values if value != 0.0)
    return l3_convention(
        "reference_log2_zero",
        nonzero == 0,
        detail=f"{nonzero} of {len(values)} reference log2 ratios are not 0",
    )


def _l3_provenance_audit(library_root: str) -> LevelResult:
    """L3: every sourced quote is still verbatim in its sha256-pinned mirror file."""
    results = [audit_sourced_value(sv, library_root) for sv in SOURCED_VALUES]
    failed = [r.details for r in results if not r.passed]
    return LevelResult(
        level=Level.L3,
        name="sourced_value_audit",
        passed=not failed,
        message=(
            f"{len(results)} sourced values backed by verbatim quotes"
            if not failed
            else f"{len(failed)}/{len(results)} sourced values failed the audit"
        ),
        details={"n_sourced": len(results), "failed": failed},
    )


def _l4_sgd_containment(
    records: Sequence[dict[str, Any]], sgd_genes: set[str]
) -> LevelResult:
    """L4 finding: how many released feature names are S288C gene ids.

    A FINDING, never a gate (the genome is a separate layer and does not fail a
    store): the array carries controls and names R64 does not hold, all stored as
    released, so the row always passes and the message carries the count.
    """
    names: set[str] = set()
    for record in records:
        names.update(record["experiment"]["phenotype"]["expression_log2_ratio"])
    absent = sorted(names - sgd_genes)
    return LevelResult(
        level=Level.L4,
        name="released_name_containment_sgd",
        passed=True,
        message=f"finding: {len(names) - len(absent)} of {len(names)} released "
        "feature names are S288C gene ids",
        details={
            "n_names": len(names),
            "n_absent": len(absent),
            "absent_head": absent[:20],
        },
    )


def verify_build(dataset_root: str, data_root: str | None = None) -> VerificationReport:
    """L0-L4 for a built store, re-reading the released bytes from the raw mirror."""
    from pydantic import TypeAdapter

    from torchcell.datamodels.schema import ExperimentType
    from torchcell.verification import runners

    data_root = data_root or _data_root()
    records = runners.load_records(dataset_root)
    report = VerificationReport(
        dataset_name=DATASET_NAME, provenance=VERIFICATION_PROVENANCE
    )
    report.add(
        l0_structural(
            (record["experiment"] for record in records),
            TypeAdapter(ExperimentType).validate_python,
        )
    )
    report.add(l1_count(len(records), N_GEO_SAMPLES))
    report.add(_l1_name_completeness(records))
    soft_path = raw_mirror_dir(data_root) / SOFT.relpath
    verify_sha256(soft_path, SOFT.sha256)
    report.add(_l2_released_fidelity(records, read_soft(soft_path)))
    report.add(_l3_reference_zero(records))
    report.add(_l3_provenance_audit(osp.join(data_root, "torchcell-library")))
    report.add(_l4_sgd_containment(records, runners._sgd_gene_set(data_root)))
    return report


def main() -> None:
    """Build the dataset from the raw mirror and print its size."""
    from dotenv import load_dotenv

    load_dotenv()
    dataset = MicroarrayBrauer2008Dataset(
        root=osp.join(_data_root(), DATASET_ROOT), io_workers=0
    )
    print(f"{dataset.name}: {len(dataset)} records")


if __name__ == "__main__":
    main()
