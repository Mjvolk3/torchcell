# torchcell/datasets/scerevisiae/chica2026
# [[torchcell.datasets.scerevisiae.chica2026]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/datasets/scerevisiae/chica2026
# Test file: tests/torchcell/datasets/scerevisiae/test_chica2026.py
r"""Chica 2026 genome-wide time-resolved autophagy imaging screen (AutoDRY).

Chica N et al. 2026, "Time-resolved functional genomics using deep learning reveals
global hierarchical control of autophagy" (Nat Cell Biol 28:465-479,
doi:10.1038/s41556-025-01837-0). Haploid deletion (KO) and DAmP mutants carrying an
mNeonGreen-Atg8 / Pep4-mCherry autophagy reporter were imaged live every hour through
12 h of nitrogen starvation (SD-N) and 7 h of nitrogen replenishment (SC). Two deep
neural networks (models 30 and 22) predict each cell's probability of autophagy, and
the release gives, per well and time point, the mean probability x 100 with its
expected s.d., the binarized percentage, the log-odds and the cell count.

SOURCE (sha256-pinned, raw mirror ``$DATA_ROOT/torchcell-raw/<key>/data/``, the Dryad
deposit doi:10.5061/dryad.cfxpnvxdh, browser download recorded in ``DEPOSIT.md``):
``Data_File_S2.xlsx``, sheet ``Autophagy % DNN predictions``. 126,198 data rows, one
per (Plate, Position, Phase, Time), 0 duplicates of that key, 6,476 wells on 81 plates.

ONE RECORD PER RELEASED ROW. Each row is one well at one time point of one phase.

- Environment: the medium the cells sit in at that time point. A ``Starvation`` row is
  SD-N for ``Time`` hours after an 8 h exponential SC culture; a ``Replenishment`` row
  is SC for ``Time`` hours after the 12 h in SD-N. ``Time`` (the nominal hourly time
  point, which restarts at 0 in each phase) is ``duration_hours``; ``TimeR`` (the
  adjusted real time of image capture) is ``acquisition_time_hours`` on the phenotype.
  Temperature is the imaging temperature, 30 C; the paper also says the plate sat at
  room temperature between acquisitions, which no field states and is recorded here.
- Phenotype: ``AutophagyImagingPhenotype`` keyed by the release's model labels
  ``"30"`` and ``"22"``. A released empty ``LO_*`` / ``LO_err_*`` cell is an absent
  key with a per-key typed gap (19 ``LO_30``, 23 ``LO_err_30`` and 4 ``LO_err_22``
  cells are empty in the pinned sheet); nothing is imputed.
- Reference: the record's own environment, its own strain background, and the
  ``WT`` wells POOLED at the same phase and time point: the paper defines each
  percentage as a mean over cells, so the cell-weighted mean over the WT wells is that
  definition applied to the pooled WT cells. The log-odds statistics are not means of
  a released per-cell quantity and are typed gaps on the reference.

GENOTYPE, from this sheet's own ``ORF``, ``Gene``, ``Type`` and ``Plate_controls``
columns (no other table and no annotation is consulted):

- ``ORF`` empty, ``Gene`` ``WT``: the SGA starting strain with the reporter
  (JEY11511), no perturbation.
- ``Plate_controls`` ``+`` with an ORF: the plate's control strains, which the Methods
  name: atg1, vam6, ydr535c and ycr102w-a kanMX4 deletions from the KO-A library
  whatever the plate's ``Type`` says (``Type`` labels the plate's library: the atg1
  and vam6 controls on DAmP plates are released as ``DAmP``), and the
  yel074w::his3MX6 control built in BY4741 (JEY12519).
- otherwise ``Type`` ``KO`` is a kanMX4 deletion and ``DAmP`` a DAmP allele, in the
  SGA progeny background (reporter, can1 and lyp1 SGA markers, BY auxotrophies).
  Both are the SGA leaves (``SgaKanMxDeletionPerturbation``, ``SgaDampPerturbation``:
  the strains are SGA progeny), whose ``strain_id`` is the well label
  ``<Plate>|<Position>``, the strain's position in the arrayed library.
- An ORF that is not an S288C systematic name is stored verbatim as a
  ``ReleasedIdentifierPerturbation`` (``YAL043C-a``, ``YLR287-A``, ``YML009c``).
- A blank ``Gene`` falls back to the ORF for ``perturbed_gene_name`` (955 wells).

HELD OUT (constitution principle 2: what went into the well is not identifiable): 349
rows of 18 wells whose ``ORF`` and ``Gene`` are both empty (14 wells with an empty
``Type`` too, 269 rows; 4 flagged control wells of plate ``KO Mix 2``, 80 rows). They
are written to ``preprocess/held_out.csv`` and counted in the ledger, and are
admitted the day the release names them. 126,198 released = 125,849 stored + 349
held out.

CONTRADICTIONS STORED AS RELEASED (follow-ups for the dataset note, not record
fields):

- ``Data_File_S1.xlsx`` (the library maps) disagrees with this sheet on some wells:
  it lists the YEL074W control at positions this sheet labels ``WT`` (plates KO 45
  to 50, 70 to 73 and Mix 1), a BY4741-background WT (JE12477) on plate KO 29, and a
  different map for ``DAmP Mix 10``. The measurement's own row decides the record.
- ``YPL154C`` (PEP4) is released as a KO library member while every strain carries
  PEP4-mCherry; stored as released.

NOT LOADED from the deposit (analysis of these measurements, or other experiments;
row counts are worksheet rows minus the header): the same workbook's curve fits
(260,410), goodness of fit (6,458), parameter statistics (101,529), parameter
controls (12,636), mutant profiles (1,613) and parameter groups (18); the Bayes
factor tables of ``Data_File_S7``; the repetition and validation screens
(``Data_File_S10``) and the rapamycin screen (``Data_File_S11``, 10,927 rows of the
same quantity under four treatments), which are separate experiments left for a
follow-up loader; and the single-cell archive ``Data_File_S17.zip``.
"""

from __future__ import annotations

import logging
import math
import os
import os.path as osp
import re
from collections.abc import Callable, Iterator
from typing import Any, Final, NamedTuple

import openpyxl
import pandas as pd
from tqdm import tqdm

from torchcell.data import (
    ExperimentDataset,
    Organism,
    copy_verified,
    post_process,
    verify_raw_files,
)
from torchcell.datamodels.compound_identity import resolved_compound
from torchcell.datamodels.schema import (
    SGD_S288C_NAMESPACE,
    SGD_SYSTEMATIC_GENE_PATTERN,
    AutophagyImagingExperiment,
    AutophagyImagingExperimentReference,
    AutophagyImagingPhenotype,
    BackgroundAllele,
    ComponentDefinition,
    Compound,
    Concentration,
    ConcentrationUnit,
    CultureEnvironment,
    CultureFormat,
    EukaryoticStrainBackground,
    Experiment,
    ExperimentReference,
    Genotype,
    IntegratedCassette,
    MarkerDeletionPerturbation,
    MatingType,
    Media,
    MediaComponent,
    MediaComponentRole,
    PreCulture,
    PreCultureSource,
    Publication,
    ReleasedIdentifierPerturbation,
    ReleasedKind,
    SampleUnit,
    SgaDampPerturbation,
    SgaKanMxDeletionPerturbation,
    StrainReferenceGenome,
    Temperature,
    Zygosity,
)
from torchcell.datamodels.strain_background import standard_allele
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

CITATION_KEY = "chicaTimeresolvedFunctionalGenomics2026"
DOI = "10.1038/s41556-025-01837-0"
DRYAD_DOI = "10.5061/dryad.cfxpnvxdh"
RAW_MIRROR_REL = f"torchcell-raw/{CITATION_KEY}"

# The released workbook, as unpacked from the Dryad archive (DEPOSIT.md).
DATA_FILENAME = "Data_File_S2.xlsx"
DATA_REL = f"data/{DATA_FILENAME}"
DATA_SHA256 = "a016f8b36468dba0a737fcf7e485a63918338d4dad49a0ef2481419a37dfb240"
SHEET = "Autophagy % DNN predictions"
COLUMNS: Final[tuple[str, ...]] = (
    "Plate",
    "Position",
    "ORF",
    "Gene",
    "Type",
    "Phase",
    "Time",
    "TimeR",
    "P1_30",
    "P1_binary_30",
    "P_err_30",
    "LO_30",
    "LO_err_30",
    "P1_22",
    "P1_binary_22",
    "P_err_22",
    "LO_22",
    "LO_err_22",
    "NCells",
    "Plate_controls",
)
#: The release's labels of the two deployed classifiers (column suffixes).
CLASSIFIERS: Final[tuple[str, ...]] = ("30", "22")

# The strain table the control strain's background is quoted from (cited, not read).
STRAINS_REL = "data/Data_File_S1.xlsx"
STRAINS_SHA256 = "3b97c101ee4800597240260bb86f412450d34989687bc98ac39e3fdb66afea68"
STRAINS_SHEET = "Strains_experimental purpose"

PAPER_MD = "paper.md"
PAPER_MD_SHA256 = "76cf5963d37f75b7d4934c2a6321f19a2a79c639ab4fdc9d1536f82b7dd6fe2c"
_PAPER = Provenance(
    source_uri=PAPER_MD, citation_key=CITATION_KEY, sha256=PAPER_MD_SHA256
)

SPECIES = "Saccharomyces cerevisiae"
STARVATION = "Starvation"
REPLENISHMENT = "Replenishment"
PHASES: Final[tuple[str, ...]] = (STARVATION, REPLENISHMENT)
WT_GENE = "WT"
CONTROL_FLAG = "+"
STARVATION_HOURS = 12.0
PRECULTURE_HOURS = 8.0
IMAGING_TEMPERATURE_C = 30.0

#: Plate controls the Methods name as kanMX4 deletions from the KO-A library.
KANMX_CONTROL_ORFS = frozenset({"YGL180W", "YDL077C", "YDR535C", "YCR102W-A"})
#: The histidine-marker control the Methods name as yel074w::his3MX6 (this study).
HIS3MX6_CONTROL_ORF = "YEL074W"
HIS3MX6 = "his3MX6"
KANMX4 = "kanMX4"

_SYSTEMATIC_RE = re.compile(SGD_SYSTEMATIC_GENE_PATTERN)


def _paper(value: Any, quote: str, note: str | None = None) -> SourcedValue:
    """A SourcedValue pinned to the mirror OCR of the paper (quote + sha256)."""
    return SourcedValue(value=value, provenance=_PAPER, quote=quote, note=note)


# --------------------------------------------------------------------------- #
# Sourced values (Methods, "High-content screening" and "Deep-learning analysis")
# --------------------------------------------------------------------------- #
#: Verbatim passages of the mirror OCR (``paper.md``); ``\u2009`` is the thin space
#: the OCR keeps between a number and its unit.
_Q: dict[str, str] = {
    "sc_recipe": (
        "synthetic medium containing amino acids (SC medium; 6.9\u2009g "
        "yeast nitrogen base with ammonium sulfate and without amino acids, "
        "20\u2009g glucose anhydrous and 0.790\u2009g Complete Supplement "
        "Mixture (Formedium) per litre)"
    ),
    "sdn_recipe": (
        "transferred to nitrogen-starvation medium for 12\u2009h (SD-N "
        "medium; 1.9\u2009g yeast nitrogen base without ammonium sulfate and "
        "amino acids plus 20\u2009g glucose anhydrous (Formedium) per litre)"
    ),
    "replenishment": (
        "Subsequently, the same cells were transferred to SC medium (at "
        "t\u2009=\u200912\u2009h) to record autophagy inactivation following "
        "nitrogen replenishment for 7\u2009h."
    ),
    "preculture": (
        "incubated for 8\u2009h at 25\u2009°C to ensure the cells were in "
        "the exponential phase"
    ),
    "vessel": (
        "inoculated into 96-well black plates (Corning Black microplate, "
        "Sigma-Aldrich) coated with 0.25\u2009mg\u2009ml<sup>−1</sup> "
        "concanavalin A"
    ),
    "temperature": (
        "Live imaging was performed at $30^{\\circ}\\mathrm{C}$ capturing "
        "images every hour for 19\u2009h"
    ),
    "room_temperature_intervals": (
        "The cells were maintained at room temperature during the intervals "
        "between each time point of image acquisition."
    ),
    "plate_controls": (
        "Each plate included three control strains in triplicate, "
        "specifically the SGA starting strain WT (Y7092)<sup>65</sup>, and "
        "the deletion mutants vam6Δ::kanMX4 (KO-A) and atg1Δ::kanMX4 (KO-A)."
    ),
    "marker_controls": (
        "included the deletions of three dubious ORFs—ydr535cΔ::kanMX4 "
        "(KO-A), ycr102w-aΔ::kanMX4 (KO-A) and yel074wΔ::his3MX6 (this study)"
    ),
    "jey11511": (
        "This resulted in the construction of JEY11511 (MATα "
        "can1Δ::STE2pr-Sp\\_his5 lyp1Δ his3Δ1 leu2Δ0 ura3Δ0 met15Δ0 "
        "natNT2:GPDpr-mNG–ATG8 PEP4–mCherry:hphMX6)."
    ),
    "sga_cross": (
        "The SGA bait strain JEY11511 was crossed with a target array of "
        "4,760 viable MATa deletion mutants and 1,159 conditional alleles of "
        "essential genes (KO and DAmP mutants, respectively) in the BY4741 "
        "background (MATa his3Δ1 leu2Δ0 met15Δ0 ura3Δ0), wherein each ORF or "
        "3′ untranslated region was disrupted by a kanMX4 resistance "
        "cassette marker."
    ),
    "diploid_killing": (
        "thialysine (Sigma-Aldrich), 60\u2009μg\u2009ml<sup>−1</sup> "
        "canavanine (Sigma-Aldrich)"
    ),
    "haploid_selection": (
        "growth on haploid selection medium (1.7\u2009g yeast nitrogen base "
        "without amino acids and without ammonium sulfate, 1\u2009g "
        "L-glutamic acid monosodium salt, 2\u2009g SC dropout mix without "
        "histidine, 20\u2009g bacto-agar and 50\u2009ml of 40% glucose per "
        "litre supplemented with a final concentration of 200\u2009μg\u2009"
        "ml<sup>−1</sup> G418, 200\u2009μg\u2009ml<sup>−1</sup> hygromycin "
        "and 100\u2009μg\u2009ml<sup>−1"
    ),
    "autophagy_percent": (
        "the expected probability of autophagy (predicted autophagy "
        "percentage), $A_{t}\\% = \\frac{100}{n}\\sum_{i = 1}^{n}P_{a,i,t}$ "
        ", was computed for the mutant cell"
    ),
    "classified_percent": (
        "we also computed the autophagy classification percentage, "
        "$A_{t}^{\\text{binary}}\\% = "
        "\\frac{100}{n}\\sum_{i=1}^{n}I(P_{a,i,t} > 0.5)$"
    ),
    "expected_sd": (
        "expected s.d. per cell was computed as $\\sigma_{A,t} = "
        "\\frac{100}{n}\\sum_{i = 1}^{n}\\sqrt{P_{\\mathrm{a},i,t}(1 - "
        "P_{\\mathrm{a},i"
    ),
    "classifiers": (
        "The two highest-performing and most robust models across multiple "
        "metrics (elu model 30, 7 layers, 90 neurons in layer 1 and 66 "
        "neurons in layer 7; tanh model 22, 8 layers, 115 neurons in layer 1 "
        "and 37 neurons in layer 8) were deployed for genome-wide (GW) "
        "predictions"
    ),
}

SOURCED_VALUES: dict[str, SourcedValue] = {
    "sc_recipe": _paper(
        "SC: 6.9 g/L YNB with ammonium sulfate without amino acids, 20 g/L glucose, 0.790 g/L Complete Supplement Mixture",
        _Q["sc_recipe"],
    ),
    "sdn_recipe": _paper(
        "SD-N: 1.9 g/L YNB without ammonium sulfate and amino acids, 20 g/L glucose; 12 h",
        _Q["sdn_recipe"],
    ),
    "replenishment": _paper("SC from t = 12 h, for 7 h", _Q["replenishment"]),
    "preculture": _paper(
        "8 h at 25 C in SC, exponential phase, in concanavalin A coated 96-well black plates",
        _Q["preculture"],
    ),
    "vessel": _paper("96-well black plate coated with concanavalin A", _Q["vessel"]),
    "temperature": _paper(IMAGING_TEMPERATURE_C, _Q["temperature"]),
    "room_temperature_intervals": _paper(
        "room temperature between acquisitions",
        _Q["room_temperature_intervals"],
        note="no Environment field states a temperature that alternates; the imaging temperature is stored and this sentence is kept beside it",
    ),
    "plate_controls": _paper(
        "WT (Y7092), vam6 and atg1 kanMX4 deletions on every plate",
        _Q["plate_controls"],
    ),
    "marker_controls": _paper(
        "ydr535c and ycr102w-a kanMX4 deletions; yel074w::his3MX6",
        _Q["marker_controls"],
    ),
    "jey11511": _paper(
        "JEY11511: MATalpha can1::STE2pr-Sp_his5 lyp1 his3-1 leu2-0 ura3-0 met15-0 natNT2:GPDpr-mNG-ATG8 PEP4-mCherry:hphMX6",
        _Q["jey11511"],
    ),
    "sga_cross": _paper("JEY11511 x BY4741 kanMX4 KO / DAmP array", _Q["sga_cross"]),
    "diploid_killing": _paper(
        "thialysine and canavanine select lyp1 and can1 haploids", _Q["diploid_killing"]
    ),
    "haploid_selection": _paper(
        "-His, G418, hygromycin and nourseothricin select the triple-allele haploids",
        _Q["haploid_selection"],
    ),
    "autophagy_percent": _paper(
        "mean per-cell probability of autophagy x 100", _Q["autophagy_percent"]
    ),
    "classified_percent": _paper(
        "per cent of cells with probability > 0.5", _Q["classified_percent"]
    ),
    "expected_sd": _paper(
        "mean over cells of sqrt(p (1 - p)) x 100", _Q["expected_sd"]
    ),
    "classifiers": _paper(list(CLASSIFIERS), _Q["classifiers"]),
}

JEY12519_GENOTYPE = SourcedValue(
    value="JEY12519",
    provenance=Provenance(
        source_uri=STRAINS_REL,
        citation_key=CITATION_KEY,
        sha256=STRAINS_SHA256,
        page=f"raw mirror, sheet '{STRAINS_SHEET}', row Number 'JEY12519'",
    ),
    quote="BY4741+ natNT2:GPDpr-mNeongreen-ATG8 PEP4-mCherry:hphMX6 YEL074W::HIS3MX6",
    note="the Genotype cell of the strain the Methods call 'yel074wΔ::his3MX6 (this "
    "study)'; the workbook sits in the raw mirror, so the path is relative to "
    f"{RAW_MIRROR_REL}",
)

# --------------------------------------------------------------------------- #
# Media
# --------------------------------------------------------------------------- #
_GL = ConcentrationUnit.g_per_l
_DEFERRED = ComponentDefinition.composition_deferred


def _glucose(source: str) -> MediaComponent:
    return MediaComponent(
        compound=resolved_compound("D-glucose"),
        role=MediaComponentRole.carbon_source,
        concentration=Concentration(value=20.0, unit=_GL),
        provenance=[SOURCED_VALUES[source]],
    )


SC_CHICA2026: Media = Media(
    name="SC, Chica 2026 recipe (6.9 g/L YNB with ammonium sulfate, 20 g/L glucose, "
    "0.790 g/L Complete Supplement Mixture), liquid",
    state="liquid",
    is_synthetic=True,
    base_medium="SC",
    components=[
        MediaComponent(
            compound=Compound(
                name="yeast nitrogen base (with ammonium sulfate, w/o amino acids)"
            ),
            role=MediaComponentRole.other,
            definition=_DEFERRED,
            concentration=Concentration(value=6.9, unit=_GL),
            provenance=[SOURCED_VALUES["sc_recipe"]],
            note="the commercial product line; its ammonium sulfate, vitamins, trace "
            "metals and salts sit inside the 6.9 g/L and are not listed separately",
        ),
        _glucose("sc_recipe"),
        MediaComponent(
            compound=Compound(name="Complete Supplement Mixture (Formedium)"),
            role=MediaComponentRole.other,
            definition=_DEFERRED,
            concentration=Concentration(value=0.790, unit=_GL),
            provenance=[SOURCED_VALUES["sc_recipe"]],
            note="the amino acid and nucleobase supplement powder",
        ),
    ],
    provenance=[SOURCED_VALUES["sc_recipe"]],
)
"""The paper's SC: growth, pre-culture and nitrogen-replenishment medium."""

SDN_CHICA2026: Media = Media(
    name="SD-N, Chica 2026 recipe (1.9 g/L YNB without ammonium sulfate and amino "
    "acids, 20 g/L glucose), liquid",
    state="liquid",
    is_synthetic=True,
    base_medium="SD-N",
    components=[
        MediaComponent(
            compound=Compound(
                name="yeast nitrogen base (w/o ammonium sulfate, w/o amino acids)"
            ),
            role=MediaComponentRole.other,
            definition=_DEFERRED,
            concentration=Concentration(value=1.9, unit=_GL),
            provenance=[SOURCED_VALUES["sdn_recipe"]],
        ),
        _glucose("sdn_recipe"),
    ],
    dropouts=[resolved_compound("ammonium sulfate")],
    provenance=[SOURCED_VALUES["sdn_recipe"]],
)
"""The paper's nitrogen-starvation medium: no ammonium sulfate and no amino acids."""


def _culture_format() -> CultureFormat:
    return CultureFormat(
        vessel="96-well black plate coated with concanavalin A",
        provenance=[SOURCED_VALUES["vessel"]],
    )


def environment(phase: str, time: int) -> CultureEnvironment:
    """The medium a well sits in at one nominal time point of one phase.

    ``Starvation``: SD-N for ``time`` hours, after the 8 h exponential SC culture.
    ``Replenishment``: SC for ``time`` hours, after the 12 h in SD-N.
    """
    if phase == STARVATION:
        media = SDN_CHICA2026
        pre_culture = PreCulture(
            source=PreCultureSource.log_phase_culture,
            medium=SC_CHICA2026,
            duration_hours=PRECULTURE_HOURS,
            provenance=[SOURCED_VALUES["preculture"]],
        )
    elif phase == REPLENISHMENT:
        media = SC_CHICA2026
        pre_culture = PreCulture(
            source=PreCultureSource.timed_culture,
            medium=SDN_CHICA2026,
            duration_hours=STARVATION_HOURS,
            source_label=REPLENISHMENT,
            provenance=[SOURCED_VALUES["sdn_recipe"], SOURCED_VALUES["replenishment"]],
        )
    else:
        raise RuntimeError(f"Chica 2026: unknown Phase {phase!r}")
    return CultureEnvironment(
        media=media,
        temperature=Temperature(value=IMAGING_TEMPERATURE_C),
        duration_hours=float(time),
        culture_format=_culture_format(),
        pre_culture=pre_culture,
    )


# --------------------------------------------------------------------------- #
# Strain backgrounds
# --------------------------------------------------------------------------- #
WT_STRAIN = "JEY11511"
PROGENY_STRAIN = "JEY11511 SGA haploid progeny (JEY11511 x BY4741 kanMX4 array)"
BY_REPORTER_STRAIN = "BY4741 natNT2:GPDpr-mNeongreen-ATG8 PEP4-mCherry:hphMX6"

_PLACEMENT_NOTE = (
    "the Methods give the cassette as a name, the plasmids it was amplified from "
    "(pYM-N17-mNG, pBS35) and the primer pairs; no construct sequence is deposited "
    "with the paper or the Dryad archive"
)


def _reporters(provenance: list[SourcedValue]) -> list[IntegratedCassette]:
    """The two reporter integrations every screened strain carries."""

    def gap() -> ProvenanceGap:
        return ProvenanceGap(
            field="placement",
            reason=ProvenanceGapReason.not_released_by_primary,
            looked_in=_PAPER,
            note=_PLACEMENT_NOTE,
        )

    return [
        IntegratedCassette(
            name="natNT2:GPDpr-mNG–ATG8",
            locus="ATG8",
            locus_systematic_gene_name="YBL078C",
            elements=["natNT2", "GPDpr", "mNG"],
            marker="natNT2",
            zygosity=Zygosity.haploid,
            placement=None,
            provenance=provenance,
            provenance_gaps=[gap()],
        ),
        IntegratedCassette(
            name="PEP4–mCherry:hphMX6",
            locus="PEP4",
            locus_systematic_gene_name="YPL154C",
            elements=["mCherry", "hphMX6"],
            marker="hphMX6",
            zygosity=Zygosity.haploid,
            placement=None,
            provenance=provenance,
            provenance_gaps=[gap()],
        ),
    ]


def _alleles(
    names: tuple[str, ...], provenance: list[SourcedValue]
) -> list[BackgroundAllele]:
    return [
        standard_allele(name, Zygosity.haploid, provenance=provenance) for name in names
    ]


_BY_ALLELES = ("his3Δ1", "leu2Δ0", "ura3Δ0", "met15Δ0")
_SGA_ALLELES = ("can1Δ::STE2pr-Sp_his5", "lyp1Δ")


def wt_background() -> EukaryoticStrainBackground:
    """JEY11511: the SGA starting strain Y7092 with the two reporters (the WT wells)."""
    sourced = [SOURCED_VALUES["jey11511"]]
    return EukaryoticStrainBackground(
        name=WT_STRAIN,
        reference_strain="S288C",
        assembly_set=SGD_S288C_R64,
        parents=["Y7092"],
        construction="PCR-based tagging of ATG8 and PEP4 in Y7092",
        genotype_statement="MATα can1Δ::STE2pr-Sp_his5 lyp1Δ his3Δ1 leu2Δ0 ura3Δ0 "
        "met15Δ0 natNT2:GPDpr-mNG–ATG8 PEP4–mCherry:hphMX6",
        mating_type=MatingType.alpha,
        ploidy="haploid",
        alleles=_alleles(_SGA_ALLELES + _BY_ALLELES, sourced),
        integrations=_reporters(sourced),
        provenance=[SOURCED_VALUES["plate_controls"], *sourced],
    )


def progeny_background() -> EukaryoticStrainBackground:
    """The haploid SGA progeny every library mutant and kanMX4 control is.

    The reporters and the kanMX4 allele are selected at the haploid step; can1 and
    lyp1 at the diploid-killing step; both parents carry the four BY auxotrophies.
    The paper does not state the progeny's mating type, which is a typed gap.
    """
    cross = [SOURCED_VALUES["jey11511"], SOURCED_VALUES["sga_cross"]]
    return EukaryoticStrainBackground(
        name=PROGENY_STRAIN,
        reference_strain="S288C",
        assembly_set=SGD_S288C_R64,
        parents=[WT_STRAIN, "BY4741 kanMX4 deletion / DAmP array"],
        construction="SGA: JEY11511 crossed to the MATa kanMX4 array; diploid "
        "selection, sporulation, diploid killing (thialysine, canavanine), haploid "
        "selection (-His, G418, hygromycin, nourseothricin)",
        mating_type=None,
        ploidy="haploid",
        alleles=[
            *_alleles(
                _SGA_ALLELES,
                [SOURCED_VALUES["jey11511"], SOURCED_VALUES["diploid_killing"]],
            ),
            *_alleles(_BY_ALLELES, cross),
        ],
        integrations=_reporters(
            [SOURCED_VALUES["jey11511"], SOURCED_VALUES["haploid_selection"]]
        ),
        provenance=cross,
        provenance_gaps=[
            ProvenanceGap(
                field="mating_type",
                reason=ProvenanceGapReason.not_reported_by_primary,
                looked_in=_PAPER,
                note="the Methods give the selections (STE2pr-Sp_his5 on medium "
                "without histidine) and never name the progeny's mating type",
            )
        ],
    )


def by_reporter_background() -> EukaryoticStrainBackground:
    """BY4741 with the two reporters: the background of the yel074w::his3MX6 control."""
    return EukaryoticStrainBackground(
        name=BY_REPORTER_STRAIN,
        reference_strain="S288C",
        assembly_set=SGD_S288C_R64,
        parents=["BY4741"],
        genotype_statement=JEY12519_GENOTYPE.quote,
        mating_type=MatingType.a,
        ploidy="haploid",
        alleles=_alleles(_BY_ALLELES, [SOURCED_VALUES["sga_cross"], JEY12519_GENOTYPE]),
        integrations=_reporters([JEY12519_GENOTYPE]),
        provenance=[SOURCED_VALUES["marker_controls"], JEY12519_GENOTYPE],
    )


def genome_reference(background: EukaryoticStrainBackground) -> StrainReferenceGenome:
    """The record's reference: S288C R64 identifiers, the typed background."""
    return StrainReferenceGenome(
        species=SPECIES,
        strain=background.name,
        ploidy="haploid",
        background=background,
        assembly_set=SGD_S288C_R64,
        assembly_accession=SGD_S288C_R64_GENBANK_ACCESSION,
    )


# --------------------------------------------------------------------------- #
# Rows
# --------------------------------------------------------------------------- #
class Row(NamedTuple):
    """One data row of the sheet, cells as released (an empty cell is ``None``)."""

    plate: str
    position: str
    orf: str | None
    gene: str | None
    type: str | None
    phase: str
    time: int
    time_real: float
    p1: dict[str, float]
    p1_binary: dict[str, float]
    p_err: dict[str, float]
    lo: dict[str, float]
    lo_err: dict[str, float]
    n_cells: int
    control: bool

    @property
    def replicate_id(self) -> str:
        """The release's well label: plate and position, verbatim."""
        return f"{self.plate}|{self.position}"


def _text(cell: Any) -> str | None:
    """A text cell verbatim, or ``None`` for an empty one."""
    if cell is None or cell == "":
        return None
    return str(cell)


def _number(cell: Any, column: str, sheet_row: int) -> float | None:
    """A numeric cell as a float, ``None`` for an empty one; text is refused."""
    if cell is None or cell == "":
        return None
    if isinstance(cell, bool) or not isinstance(cell, (int, float)):
        raise RuntimeError(
            f"Chica 2026: row {sheet_row} column {column} is not a number: {cell!r}"
        )
    return float(cell)


def parse_row(cells: tuple[Any, ...], sheet_row: int) -> Row:
    """One sheet row as a ``Row``; a required cell that is empty is refused."""
    raw = dict(zip(COLUMNS, cells, strict=True))

    def required(column: str) -> float:
        value = _number(raw[column], column, sheet_row)
        if value is None:
            raise RuntimeError(
                f"Chica 2026: row {sheet_row} has an empty {column} cell"
            )
        return value

    def optional(stem: str) -> dict[str, float]:
        found = {}
        for c in CLASSIFIERS:
            value = _number(raw[f"{stem}_{c}"], f"{stem}_{c}", sheet_row)
            if value is not None:
                found[c] = value
        return found

    plate, position, phase = (_text(raw[k]) for k in ("Plate", "Position", "Phase"))
    if plate is None or position is None or phase is None:
        raise RuntimeError(f"Chica 2026: row {sheet_row} lacks Plate/Position/Phase")
    flag = _text(raw["Plate_controls"])
    if flag not in (None, CONTROL_FLAG):
        raise RuntimeError(
            f"Chica 2026: row {sheet_row} Plate_controls is {flag!r}, not '+' or empty"
        )
    time, n_cells = required("Time"), required("NCells")
    if not time.is_integer() or not n_cells.is_integer():
        raise RuntimeError(f"Chica 2026: row {sheet_row} Time/NCells is not whole")
    return Row(
        plate=plate,
        position=position,
        orf=_text(raw["ORF"]),
        gene=_text(raw["Gene"]),
        type=_text(raw["Type"]),
        phase=phase,
        time=int(time),
        time_real=required("TimeR"),
        p1={c: required(f"P1_{c}") for c in CLASSIFIERS},
        p1_binary={c: required(f"P1_binary_{c}") for c in CLASSIFIERS},
        p_err={c: required(f"P_err_{c}") for c in CLASSIFIERS},
        lo=optional("LO"),
        lo_err=optional("LO_err"),
        n_cells=int(n_cells),
        control=flag == CONTROL_FLAG,
    )


def read_rows(path: str) -> Iterator[Row]:
    """Every data row of the pinned sheet, in release order; the header is checked."""
    workbook = openpyxl.load_workbook(path, read_only=True, data_only=True)
    sheet = workbook[SHEET]
    rows = sheet.iter_rows(values_only=True)
    header = tuple(next(rows))[: len(COLUMNS)]
    if header != COLUMNS:
        raise RuntimeError(f"Chica 2026: sheet {SHEET!r} header is {header}")
    for sheet_row, cells in enumerate(rows, start=2):
        cells = tuple(cells)[: len(COLUMNS)]
        if all(cell is None or cell == "" for cell in cells):
            continue
        yield parse_row(cells, sheet_row)
    workbook.close()


# --------------------------------------------------------------------------- #
# Genotype
# --------------------------------------------------------------------------- #
class Strain(NamedTuple):
    """A well's genotype and which typed background it is an edit of."""

    background: str
    genotype: Genotype


def is_identified(row: Row) -> bool:
    """False for a well the sheet gives neither an ORF nor a gene name."""
    return row.orf is not None or row.gene is not None


def strain_of(row: Row) -> Strain:
    """The genotype this sheet's own columns state for a well (module docstring)."""
    if row.orf is None:
        if row.gene != WT_GENE:
            raise RuntimeError(
                f"Chica 2026: well {row.replicate_id} has no ORF and Gene {row.gene!r}"
            )
        return Strain(WT_STRAIN, Genotype(perturbations=[]))
    orf, name = row.orf, row.gene or row.orf
    if row.control:
        if orf == HIS3MX6_CONTROL_ORF:
            return Strain(
                BY_REPORTER_STRAIN,
                Genotype(
                    perturbations=[
                        MarkerDeletionPerturbation(
                            systematic_gene_name=orf,
                            perturbed_gene_name=name,
                            marker=HIS3MX6,
                        )
                    ]
                ),
            )
        if orf not in KANMX_CONTROL_ORFS:
            raise RuntimeError(
                f"Chica 2026: control well {row.replicate_id} names {orf!r}, which "
                "the Methods do not list as a plate control"
            )
        kind = "KO"
    else:
        if row.type not in ("KO", "DAmP"):
            raise RuntimeError(
                f"Chica 2026: well {row.replicate_id} ({orf}) has Type {row.type!r}"
            )
        kind = row.type
    if not _SYSTEMATIC_RE.match(orf):
        if kind != "KO":
            raise RuntimeError(
                f"Chica 2026: {orf!r} is not a systematic name and its Type is {kind}"
            )
        return Strain(
            PROGENY_STRAIN,
            Genotype(
                perturbations=[
                    ReleasedIdentifierPerturbation(
                        systematic_gene_name=orf,
                        perturbed_gene_name=name,
                        gene_namespace=SGD_S288C_NAMESPACE,
                        identifier_kind="ORF column entry",
                        released_kind=ReleasedKind.deletion,
                        cassette=KANMX4,
                    )
                ]
            ),
        )
    if kind == "KO":
        return Strain(
            PROGENY_STRAIN,
            Genotype(
                perturbations=[
                    SgaKanMxDeletionPerturbation(
                        systematic_gene_name=orf,
                        perturbed_gene_name=name,
                        strain_id=row.replicate_id,
                    )
                ]
            ),
        )
    return Strain(
        PROGENY_STRAIN,
        Genotype(
            perturbations=[
                SgaDampPerturbation(
                    systematic_gene_name=orf,
                    perturbed_gene_name=name,
                    strain_id=row.replicate_id,
                )
            ]
        ),
    )


# --------------------------------------------------------------------------- #
# Phenotype
# --------------------------------------------------------------------------- #
def _absent(field: str, row: Row, missing: list[str]) -> ProvenanceGap:
    """The typed gap for released-empty log-odds cells of one row."""
    single = row.n_cells == 1
    return ProvenanceGap(
        field=field,
        reason=(
            ProvenanceGapReason.not_applicable_single_measurement
            if single and field == "autophagy_log_odds_sd"
            else ProvenanceGapReason.not_reported_by_primary
        ),
        note=f"the released {SHEET!r} cell is empty for classifier(s) "
        f"{', '.join(missing)}",
        keys=[] if len(missing) == len(CLASSIFIERS) else missing,
    )


def phenotype(row: Row) -> AutophagyImagingPhenotype:
    """One row's values, keyed by classifier; an empty log-odds cell is a typed gap."""
    gaps: list[ProvenanceGap] = []
    optional: dict[str, dict[str, float] | None] = {}
    for field, values in (
        ("autophagy_log_odds", row.lo),
        ("autophagy_log_odds_sd", row.lo_err),
    ):
        missing = [c for c in CLASSIFIERS if c not in values]
        if missing:
            gaps.append(_absent(field, row, missing))
        optional[field] = dict(values) or None
    return AutophagyImagingPhenotype(
        autophagy_percent=dict(row.p1),
        autophagy_percent_expected_sd=dict(row.p_err),
        autophagy_classified_percent=dict(row.p1_binary),
        autophagy_log_odds=optional["autophagy_log_odds"],
        autophagy_log_odds_sd=optional["autophagy_log_odds_sd"],
        n_samples=row.n_cells,
        sample_unit=SampleUnit.cell,
        acquisition_time_hours=row.time_real,
        plate_control=row.control,
        replicate_id=row.replicate_id,
        provenance_gaps=gaps,
    )


_POOLED_NOTE = (
    "the reference pools the WT wells of one time point; the release gives the "
    "log-odds statistics per well and not per cell, so they cannot be pooled"
)


def pooled_reference(rows: list[Row]) -> AutophagyImagingPhenotype:
    """The WT wells of one phase and time point pooled over their cells.

    Each released percentage is a mean over a well's cells, so the cell-weighted mean
    over wells is the same statistic over the pooled cells.
    """
    if not rows:
        raise RuntimeError("Chica 2026: no WT well to pool into a reference")
    cells = sum(row.n_cells for row in rows)

    def pooled(select: Callable[[Row], dict[str, float]]) -> dict[str, float]:
        return {
            c: math.fsum(select(row)[c] * row.n_cells for row in rows) / cells
            for c in CLASSIFIERS
        }

    return AutophagyImagingPhenotype(
        autophagy_percent=pooled(lambda row: row.p1),
        autophagy_percent_expected_sd=pooled(lambda row: row.p_err),
        autophagy_classified_percent=pooled(lambda row: row.p1_binary),
        autophagy_log_odds=None,
        autophagy_log_odds_sd=None,
        n_samples=cells,
        sample_unit=SampleUnit.cell,
        provenance_gaps=[
            ProvenanceGap(
                field=field,
                reason=ProvenanceGapReason.not_reported_by_primary,
                note=_POOLED_NOTE,
            )
            for field in ("autophagy_log_odds", "autophagy_log_odds_sd")
        ],
    )


def publication() -> Publication:
    """The paper, by DOI."""
    return Publication(doi=DOI, doi_url=f"https://doi.org/{DOI}")


def raw_mirror_dir(data_root: str | None = None) -> str:
    """``$DATA_ROOT/torchcell-raw/chicaTimeresolvedFunctionalGenomics2026``."""
    return osp.join(data_root or os.environ["DATA_ROOT"], RAW_MIRROR_REL)


@register_dataset
class AutophagyImagingChica2026Dataset(ExperimentDataset):
    """Autophagy % per well and time point of the genome-wide KO / DAmP screen."""

    organism = Organism.scerevisiae

    def __init__(
        self,
        root: str = "data/torchcell/autophagy_imaging_chica2026",
        io_workers: int = 0,
        transform: Any | None = None,
        pre_transform: Any | None = None,
        **kwargs: Any,
    ) -> None:
        """Initialize; names are stored as released, so no genome is read."""
        super().__init__(root, io_workers, transform, pre_transform, **kwargs)

    @property
    def experiment_class(self) -> type[Experiment]:
        """Experiment schema class produced by this dataset."""
        return AutophagyImagingExperiment

    @property
    def reference_class(self) -> type[ExperimentReference]:
        """Experiment-reference schema class produced by this dataset."""
        return AutophagyImagingExperimentReference

    @property
    def raw_file_names(self) -> list[str]:
        """The Dryad workbook holding the per-well predictions."""
        return [DATA_FILENAME]

    def download(self) -> None:
        """Copy the pinned workbook from the raw mirror and verify its sha256."""
        from dotenv import load_dotenv

        load_dotenv()
        os.makedirs(self.raw_dir, exist_ok=True)
        dest = osp.join(self.raw_dir, DATA_FILENAME)
        if not osp.exists(dest):
            src = osp.join(raw_mirror_dir(), DATA_REL)
            if not osp.exists(src):
                raise RuntimeError(
                    f"raw mirror file not found: {src}. The source is the Dryad "
                    f"deposit doi:{DRYAD_DOI} (browser download; see DEPOSIT.md)."
                )
            copy_verified(src, dest, DATA_SHA256)
            log.info("Verified %s (sha256 %s)", dest, DATA_SHA256)

    def preprocess_raw(
        self, df: pd.DataFrame, preprocess: dict[str, Any] | None = None
    ) -> pd.DataFrame:
        """Preprocessing is handled inside ``process``."""
        return df

    def create_experiment(  # type: ignore[override]
        self,
        row: Row,
        references: dict[tuple[str, str, int], AutophagyImagingExperimentReference],
    ) -> tuple[AutophagyImagingExperiment, AutophagyImagingExperimentReference]:
        """The experiment of one row and the shared reference of its strain and time."""
        strain = strain_of(row)
        experiment = AutophagyImagingExperiment(
            dataset_name=self.name,
            genotype=strain.genotype,
            environment=self._environments[(row.phase, row.time)],
            phenotype=phenotype(row),
        )
        return experiment, references[(strain.background, row.phase, row.time)]

    @post_process
    def process(self) -> None:
        """Parse every row into one record and write the LMDB.

        Every row is read and every refusal raised before anything is written. The
        ledger (``preprocess/release_ledger.csv``) states released rows, stored
        records and held-out rows; ``preprocess/held_out.csv`` lists the held-out
        rows; ``preprocess/data.csv`` is the stored rows' identity columns.
        """
        verify_raw_files(self.raw_dir, {DATA_FILENAME: DATA_SHA256})
        rows = list(read_rows(osp.join(self.raw_dir, DATA_FILENAME)))
        keys = {(r.plate, r.position, r.phase, r.time) for r in rows}
        if len(keys) != len(rows):
            raise RuntimeError(
                f"Chica 2026: {len(rows) - len(keys)} rows repeat a "
                "(Plate, Position, Phase, Time) key"
            )
        kept = [r for r in rows if is_identified(r)]
        held = [r for r in rows if not is_identified(r)]

        points = sorted({(r.phase, r.time) for r in kept})
        self._environments = {
            (phase, time): environment(phase, time) for phase, time in points
        }
        wt: dict[tuple[str, int], list[Row]] = {point: [] for point in points}
        for r in kept:
            if r.orf is None:
                wt[(r.phase, r.time)].append(r)
        backgrounds = {
            b.name: genome_reference(b)
            for b in (wt_background(), progeny_background(), by_reporter_background())
        }
        references = {
            (name, phase, time): AutophagyImagingExperimentReference(
                dataset_name=self.name,
                genome_reference=genome,
                environment_reference=self._environments[(phase, time)],
                phenotype_reference=pooled_reference(wt[(phase, time)]),
            )
            for name, genome in backgrounds.items()
            for phase, time in points
        }
        records = [self.create_experiment(r, references) for r in tqdm(kept)]

        os.makedirs(self.preprocess_dir, exist_ok=True)
        identity = ["plate", "position", "orf", "gene", "type", "phase", "time"]
        for name, subset in (("data.csv", kept), ("held_out.csv", held)):
            pd.DataFrame(
                [
                    {**{k: getattr(r, k) for k in identity}, "control": r.control}
                    for r in subset
                ],
                columns=[*identity, "control"],
            ).to_csv(osp.join(self.preprocess_dir, name), index=False)
        pd.DataFrame(
            [
                {"quantity": "released_rows", "count": len(rows)},
                {"quantity": "stored_records", "count": len(kept)},
                {"quantity": "held_out_no_released_identity", "count": len(held)},
            ]
        ).to_csv(osp.join(self.preprocess_dir, "release_ledger.csv"), index=False)

        pub = publication()
        env, interned_env = self._open_write_lmdb(osp.join(self.processed_dir, "lmdb"))
        with env.begin(write=True) as txn, interned_env.begin(write=True) as itxn:
            for idx, (experiment, reference) in enumerate(records):
                txn.put(
                    f"{idx}".encode(),
                    self._intern_record(experiment, reference, pub, itxn),
                )
        env.close()
        interned_env.close()
        log.info(
            "Chica 2026: %d released rows, %d stored, %d held out (no ORF and no "
            "gene name)",
            len(rows),
            len(kept),
            len(held),
        )


def main() -> None:
    """Build or load the dataset for interactive debugging."""
    from dotenv import load_dotenv

    load_dotenv()
    root = osp.join(
        os.environ["DATA_ROOT"], "data/torchcell/autophagy_imaging_chica2026"
    )
    dataset = AutophagyImagingChica2026Dataset(root=root)
    print(f"len = {len(dataset)}")
    print(dataset[0])


if __name__ == "__main__":
    main()
