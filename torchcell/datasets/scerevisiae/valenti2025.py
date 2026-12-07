# torchcell/datasets/scerevisiae/valenti2025
# [[torchcell.datasets.scerevisiae.valenti2025]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/datasets/scerevisiae/valenti2025
"""Valenti 2025: the C' AID-GFP degron library, its growth ratios and its GFP signal.

SOURCE. Valenti R, et al. "A proteome-wide yeast degron collection for the dynamic study
of protein function." J Cell Biol 2025;224:e202409050 (doi 10.1083/jcb.202409050).
Every ORF of the C' SWAT library is fused at its C terminus to AID*-eGFP in a strain
expressing OsTIR1(F74G); adding 5-Ph-IAA sends the fusion to the proteasome. Table S1
(``SupTable1``, 5,170 strains, two header rows) is the only data file stored from;
Table S6 is read only to count it in the ledger.

TWO DATASETS, because the release holds two physical measurements.

``DegronGrowthValenti2025Dataset`` -- one ``EnvironmentResponseExperiment`` per (strain,
medium) with a released number in ``Growth ratio rich media`` (YPD), ``Growth ratio
minimal media`` (SD + his + ura + met) or ``Growth ratio respiration media``
(YPGlycerol). The number is the strain's colony size on the 5-Ph-IAA plate over its own
colony size on the plate without it, the mean of two colonies, normalized by the plate
median: ``MeasurementType.condition_growth_ratio``, whose reference states 1.0. Not
``FitnessPhenotype``: the denominator is the same strain uninduced, not a wild type, and
608 released ratios are exactly 0. Released numbers: 5,161 + 5,151 + 5,135 = 15,447
records. The other 9 + 19 + 35 = 63 cells read ``N/A`` (the legend: "data not
avaiable"), which is no measurement, so they make no record and are counted in the
ledger.

``ProteinFluorescenceValenti2025Dataset`` -- one ``ProteinFluorescenceExperiment`` per
(strain, imaging session, per-cell quantity) with a released (center, SD, n) triplet.
Four sessions (before and after the 30 min induction; before and after the 24 h
induction) times two quantities (mean and total GFP intensity per cell) are eight
column triplets: 4 x 5,168 + 2 x 5,166 + 2 x 5,169 = 41,342 records, and 18 ``N/A``
triplets make none. The column headers call the center ``Median`` and the legend
defines it as the "Geometric mean of mean GFP intensity per cell ... after removing
outliers (cels +/- 2 SD)"; the number is stored as released and both statements are in
``signal_units``. No autofluorescence is subtracted: each session's reference record is
the non-fluorescent control (YMS3553) read in that session, from the legend.

GENOTYPE. Two perturbations per strain, from Table S2's library row: a
``DegronPerturbation`` on the released systematic name (``AID*-eGFP`` at the C
terminus, G418 cassette) and a ``GeneAdditionPerturbation`` for OsTIR1(F74G) integrated
at BPT1. The systematic name is stored as released and no genome is consulted. The SGA
markers of the background (can1, lyp1 reporters) are quoted in ``SOURCED_VALUES`` and
not typed here: the paper names no parental strain for the library, only its markers.

NOT STORED, each counted in the ledger (``valenti2025_accounting.json``):

* the MitoTracker mean and total intensity and the mitochondria count per cell after
  24 h (3 triplets x 5,169 = 15,507): a dye signal and an object count, not a protein's
  fluorescence, and no served leaf holds either with its per-cell SD and n;
* the two "% reduction" columns (2,695 + 2,651 numbers): the authors' derived contrast
  of two stored sessions after an autofluorescence correction;
* the categorical calls (sequencing result, responsiveness, essentiality calls,
  mitochondrial and morphology annotations) and the external annotation columns;
* Table S6, the Seahorse oxygen consumption rates (378 wells: 20 library strains, the
  control strain and background wells, induced and uninduced, three repetitions of
  three wells; nine timed readings per well, 3,402 numbers). The sheet is pinned and
  read only to count it; no served phenotype leaf holds a respirometry rate.

ENVIRONMENT. Growth plates: the stated solid medium with both antibiotics at 30 C, with
5 uM 5-Ph-IAA on the treated plate; ``duration_hours`` is the whole time on the plate
type, two 24 h periods (two 48 h periods on YPGlycerol). Imaging: SD complete, the
medium the cells were imaged in, which is the medium every fluorescence record
states. It is not the whole culture history, and the record has no slot for the rest:
the Methods grow every microscopy culture overnight in YPD with antibiotics and then 4 h
in a YPD back-dilution before the cells are bound and washed into SD complete, and the
24 h induced arm spends its first 20 h in that YPD back-dilution with 5-Ph-IAA and only
the last 4 h in SD complete with 5-Ph-IAA. The 30 min induction happened at room
temperature, which the paper gives no number for, so that session's temperature is a
typed gap.
The 24 h cells were also stained with 50 nM MitoTracker Orange for 15 min and washed
before imaging; that stain is described here and not typed as a perturbation.
"""

import logging
import math
import os
import os.path as osp
import pickle
import re
from collections.abc import Callable
from typing import Any

import lmdb
import openpyxl
from pydantic import BaseModel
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
    DegronPerturbation,
    Environment,
    EnvironmentResponseExperiment,
    EnvironmentResponseExperimentReference,
    EnvironmentResponsePhenotype,
    Experiment,
    ExperimentReference,
    GeneAdditionPerturbation,
    GeneIdNamespace,
    Genotype,
    Localization,
    MeasurementType,
    Media,
    MediaComponent,
    MediaComponentRole,
    ProteinFluorescenceExperiment,
    ProteinFluorescenceExperimentReference,
    ProteinFluorescencePhenotype,
    ProteinFluorescenceQuantity,
    Publication,
    ReferenceGenome,
    ReporterReadout,
    SampleUnit,
    SmallMoleculePerturbation,
    Solvent,
    Temperature,
    UncertaintyType,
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

DOI = "10.1083/jcb.202409050"
CITATION_KEY = "valentiProteomewideYeastDegron2024"

PAPER_MD = "paper.md"
_PAPER_MD_SHA256 = "d570dbc6d089190985540e93d08ad4e5c3aa53802b1cad17ceae4c5249e8f56e"

RAW_MIRROR_REL = f"torchcell-raw/{CITATION_KEY}"

#: Table S1, the library table: the one file the build reads.
S1_FILENAME = "table_s1_library.xlsx"
S1_RELPATH = f"si/{S1_FILENAME}"
S1_SHA256 = "c651d21870eedf830befb23ee36f7e2d1105bd2d9982c42b9a7cf867322f9abe"
S1_URL = (
    "https://pmc-oa-opendata.s3.amazonaws.com/PMC11654244.1/jcb_202409050_tables1.xlsx"
)
S1_SHEET = "SupTable1"

#: Table S2, the strain table: quoted for the genotype, not read by the build.
S2_RELPATH = "si/table_s2_strains.xlsx"
S2_SHA256 = "9a544c4f0ebfd318d655fa1081dbbc4932b5dff56531319853a605426670162f"

#: Table S6, the Seahorse oxygen-consumption table: read to count it in the ledger,
#: not stored (``HELD_OUT_RULE``).
S6_FILENAME = "table_s6_ocr.xlsx"
S6_RELPATH = f"si/{S6_FILENAME}"
S6_SHA256 = "3690854398801e1fccfde2c547767ddd90e686475faa7f9c5eb2b1d94d167b5e"
S6_URL = (
    "https://pmc-oa-opendata.s3.amazonaws.com/PMC11654244.1/jcb_202409050_tables6.xlsx"
)
S6_SHEET = "OCR"
#: The nine timed readings of one well (three basal, three after CCCP, three after
#: Antimycin A); the columns after them are the authors' per-phase averages.
S6_MEASUREMENT_HEADERS: tuple[str, ...] = tuple(
    f"Measurement {i}" for i in range(1, 10)
)

#: Every file the build reads, with its pin and its PMC open-data URL.
RAW_PINS: dict[str, str] = {S1_FILENAME: S1_SHA256, S6_FILENAME: S6_SHA256}
RAW_URLS: dict[str, str] = {S1_FILENAME: S1_URL, S6_FILENAME: S6_URL}

ACCOUNTING_FILENAME = "valenti2025_accounting.json"

#: The cell the release writes where a strain has no value.
NOT_AVAILABLE = "N/A"

SYSTEMATIC_HEADER = "Systematic name"
GENE_NAME_HEADER = "Gene name"
N_HEADER_ROWS = 2

GENE_NAMESPACE: GeneIdNamespace = "scerevisiae_s288c_sgd_systematic"
DEGRON_TAG = "AID*-eGFP"
REPORTER = "eGFP"
TIR1 = "OsTIR1(F74G)"
INDUCER = "5-Ph-IAA"
INDUCER_UM = 5.0
N_COLONIES = 2
#: The paper names the adaptor ``OsTIR1(F74G)`` and never spells out its species.
TIR1_SOURCE = "heterologous adaptor the source names 'OsTIR1(F74G)'; species not stated"


def _sv(value: Any, quote: str, note: str | None = None) -> SourcedValue:
    """A value sourced from the mirrored OCR of the paper."""
    return SourcedValue(
        value=value,
        quote=quote,
        note=note,
        provenance=Provenance(
            source_uri=PAPER_MD,
            citation_key=CITATION_KEY,
            sha256=_PAPER_MD_SHA256,
            method="MinerU OCR of the publisher PDF (library mirror)",
            page="J Cell Biol 2025 224:e202409050, Materials and methods",
        ),
    )


def _table_sv(
    value: Any,
    quote: str,
    *,
    relpath: str = S1_RELPATH,
    sha256: str = S1_SHA256,
    page: str,
    note: str | None = None,
) -> SourcedValue:
    """A value sourced from a cell of a released supplementary spreadsheet."""
    return SourcedValue(
        value=value,
        quote=quote,
        note=note,
        provenance=Provenance(
            source_uri=relpath,
            citation_key=CITATION_KEY,
            sha256=sha256,
            method="cell text read with openpyxl from the raw-mirror spreadsheet",
            page=page,
        ),
    )


_GROWTH_LEGEND = (
    "Colony sizes measured in duplicates, in agar, after 2 refreshments (24h of growth "
    "at 30C each time). Average colony size induced was divided by the uninduced one, "
    "and normalized to the plate mean. A value similar to 1 means no effect; below 0.5 "
    "is considered a hit"
)

SOURCED_VALUES: dict[str, SourcedValue] = {
    "library_genotype": _table_sv(
        DEGRON_TAG,
        "his3∆1 leu2∆0 met15∆0 ura3∆0 lys2+/lys+ can1∆::GAL1pr-SceI::STE2pr-SpHIS5 "
        "lyp1∆::STE3pr-LEU2, NAT-Tef2p-OsTIR1(F74G), XXX(ORF)-AID*-eGFP::G418, Mat alpha",
        relpath=S2_RELPATH,
        sha256=S2_SHA256,
        page="Table S2, sheet 'Yeast strains', row \"C' AID-GFP library strains\", "
        "column Genotype",
        note="the tag is stored as the row writes it, 'AID*-eGFP', with its G418 "
        "cassette; the paper names no parental strain for the library, only these "
        "markers",
    ),
    "tir1_locus": _table_sv(
        "BPT1",
        "his3∆1 leu2∆0 met15∆0 ura3∆0 can1∆::GAL1pr-SceI::STE2pr-SpHIS5 "
        "lyp1∆::STE3pr-LEU2, BPT1:NAT::TEF2pr-OsTIR1(F74G), Mat alpha",
        relpath=S2_RELPATH,
        sha256=S2_SHA256,
        page="Table S2, sheet 'Yeast strains', row YMS6680, column Genotype",
        note="the donor strain every library strain inherits TIR1 from",
    ),
    "tir1_integration": _sv(
        "BPT1",
        "A SWAT donor strain was constructed by integration of the TIR1(F74G) adaptor "
        "protein into the original SWAT donor strain (yMS2085; [Weill et al., 2018]) at "
        "the BPT1 locus to create (yMS6680).",
    ),
    "library_elements": _sv(
        "C",
        "The mating was followed by sporulation and selection to generate the desired "
        "haploid α library, harboring all the required elements (Cohen and Schuldiner, "
        "2011; Tong and Boone, 2007): NAT-TEF2p-Os-TIR1(F74G), XXX(ORF)-AID\\*-eGFP::G418.",
        note="the tag follows the ORF, so the fusion is at the C terminus; the library "
        "is named the C' AID-GFP library throughout",
    ),
    "temperature": _sv(
        30.0,
        "Yeast cells were grown on solid media containing 2.2% [wt/ vol] agar (#AGA0X; "
        "Formedium) or liquid media, at 30°C.",
    ),
    "agar": _sv(
        2.2,
        "Yeast cells were grown on solid media containing 2.2% [wt/ vol] agar (#AGA0X; "
        "Formedium) or liquid media, at 30°C.",
    ),
    "antibiotics": _sv(
        {"nourseothricin": 0.2, "G418": 0.5},
        "Antibiotics nourseothricin (NAT, WERNER BioAgents “Clon-Nat” #5.XXX.000) at "
        "0.2 g/liter and geneticin (G418, #G418X; Formedium) at 0.5 g/liter were used "
        "for library maintenance and overnight precultures.",
        note="g/L. The essentiality plates are 'agar with antibiotics' "
        "(SOURCED_VALUES['growth_design']) with no second dose stated, so these doses "
        "are the ones carried",
    ),
    "ypd": _sv(
        {"peptone": 2.0, "yeast extract": 1.0, "D-glucose": 2.0},
        "Unless stated otherwise, the media used was YPD (YPD broth 5% [wt/vol] "
        "Formedium #CCM02XX: 2% [wt/vol] peptone, 1% [wt/vol] yeast extract, and 2% "
        "[wt/vol] glucose).",
    ),
    "sd": _sv(
        {"yeast nitrogen base": 0.67, "D-glucose": 2.0},
        "For microscopy, the media used was synthetic minimal media (SD; 0.67% "
        "[wt/vol] yeast nitrogen base [YNB] without amino acids and with ammonium "
        "sulfate [#CYN04XX; Formedium], 2% [wt/vol] glucose), supplemented amino acid "
        "OMM mix (Hanscho et al., 2012) (SD complete).",
        note="the OMM mix is deferred to Hanscho et al. 2012, which is not in the "
        "mirror, so its composition is composition_deferred with no amount",
    ),
    "sd_minimal": _sv(
        {"L-histidine": 3.5, "L-methionine": 4.0, "uracil": 4.0},
        "For the essentiality test in minimal media, the same SD was used, but only "
        "supplemented with histidine 3.5 mg/liter (#DOC0142; Formedium), methionine 4 "
        "mg/liter (#DOC0166; Formedium), and uracil 4 mg/liter (#DOC0212; Formedium), "
        "required for the survival of our strains given their genetic background (SD "
        "minimal).",
        note="mg/L, stored as ug/mL",
    ),
    "ypglycerol": _sv(
        3.0,
        "For the essentiality test in respiration media, we used YPGlycerol, prepared "
        "in the same manner as YPD but with 3% [wt/vol] glycerol (CAS56-81-5; J.T. "
        "Baker: Product code: 15557974) instead of glucose.",
    ),
    "inducer": _sv(
        INDUCER_UM,
        "In all cases, 5-Ph-IAA (Inducer for AID2 System; CAS: 168649-23-8; Bio "
        "Academia: Product code: 30-003-10) was used at a working concentration of 5 "
        "µM and added to the media for the time indicated in each figure.",
    ),
    "inducer_solvent": _sv(
        0.005,
        "A stock solution (100 mM in DMSO/20,000X) was kept in aliquots at −20°C and "
        "only thawed/frozen for a few cycles.",
        note="a 20,000X stock is a 1/20,000 dilution, 0.005% v/v DMSO at 5 uM; the "
        "paper does not say whether the uninduced arm received DMSO, so the vehicle "
        "sits only on the induced arm",
    ),
    "growth_design": _sv(
        N_COLONIES,
        "Two copies were replicated in each media tested (YPD, SD minimal and "
        "YPGlycerol, see yeast growth) with 5 µM 5-Ph-IAA and two replicas without. "
        "After 24 h of incubation at 30°C (or 48 h for YPGlycerol), cells were "
        "refreshed into new plates using the RoToR arrayer. After a second period of "
        "incubation (24 h at 30°C, 48 h for YPGlycerol), all the plates were imaged "
        "with a CCD camera (Amersham ImageQuant 800 systems; Cytiva).",
        note="two colonies per arm; duration_hours is the two periods together, 48 h "
        "(96 h on YPGlycerol). The sentence before it places the plates on 'agar with "
        "antibiotics'",
    ),
    "growth_ratio": _sv(
        MeasurementType.condition_growth_ratio.value,
        "An average of both replicates was used to calculate the ratio between the "
        "colonies grown with 5-Ph-IAA and the colonies grown without (not induced).",
    ),
    "growth_normalization": _sv(
        "plate median",
        "However, we normalized the scores of each plate and each media to facilitate "
        "comparisons using the median value per plate, after removal of outliers.",
        note="the Table S1 legend says 'normalized to the plate mean'; the Methods "
        "say median. Both are recorded and the number is stored as released",
    ),
    "growth_legend": _table_sv(
        N_COLONIES,
        _GROWTH_LEGEND,
        page="Table S1, sheet 'Legends', rows 'Growth ratio rich media', 'Growth ratio "
        "minimal media' and 'Growth ratio respiration media', column Notes",
    ),
    "growth_assay": _sv(
        AssayType.colony_size_array.value,
        "The C9 AID-GFP library was replicated in a 1,536 format in agar with "
        "antibiotics, using the RoToR arrayer (Singer).",
        note="the OCR renders the prime of C' as 9",
    ),
    "fluorescence_statistic": _sv(
        UncertaintyType.sample_sd.value,
        "For each strain, cells with signals outside of a range of two standard "
        "deviations (SD) were removed and the geometric mean, SD, and number of cells "
        "(n) were reported, Table S1.",
        note="an SD over the strain's retained cells, so sample_sd with sample_unit "
        "cell",
    ),
    "fluorescence_readout": _sv(
        ReporterReadout.microscopy_fluorescence.value,
        "Images acquired in the long and short induction screen were processed with "
        "ScanR Analysis to segment individual cells and measure the mean green "
        "fluorescence per cell.",
    ),
    "imaging_medium": _sv(
        "SD complete",
        "Cells were imaged at room temperature (RT) in SD complete media using an "
        "Olympus UPLFLN 60X air lens (NA 0.9), a CSU-W1 Confocal Scanner Unit "
        "(Yokogawa), equipped with a 50 µm pinhole disk, and with an ORCA-flash 4.0 "
        "digital camera (Hamamatsu), using the ScanR software (version 3.2).",
    ),
    "short_induction": _sv(
        0.5,
        "After imaging, the plates were removed from the microscope, 5-Ph-IAA was "
        "added to a final concentration of 5 µM per well, and the plate was incubated "
        "for 30 min at RT.",
        note="room temperature carries no number in the paper: a typed gap on "
        "temperature for this session",
    ),
    "long_induction": _sv(
        24.0,
        "These plates were grown for 20 h at 30°C to become the ON plate for the "
        "induced cultures. After 20 h, 5 μl were backdiluted into 95 μl of SD complete "
        "with 5 µM 5-Ph-IAA. After 4 h of back dilution, 50 μl from each well was "
        "transferred to the microscopy plate.",
        note="20 h plus 4 h under 5 uM 5-Ph-IAA is the 24 h the columns are named for; "
        "the 20 h are in the YPD back-dilution (the short-screen procedure the long "
        "screen inherits) and only the last 4 h in SD complete, the medium the record "
        "states",
    ),
    "autofluorescence_control": _table_sv(
        "YMS3553",
        "Control strain without GFP expression and a matching genetic background with "
        "the C' AID-GFP library. Utilized for the estimation of the autofluorescence "
        "of the cells and as a control for the essentiality assays.",
        relpath=S2_RELPATH,
        sha256=S2_SHA256,
        page="Table S2, sheet 'Yeast strains', row YMS3553, column Utilization",
    ),
    "held_out_mitotracker": _sv(
        "MitoTracker mean and total intensity and mitochondria count per cell, 24 h",
        "The images acquired of the MitoTracker dye after 24 h of induction (see "
        "Automated high-throughput fluorescence microscopy, long term) were processed "
        "as in Fluorescence and responsiveness classification, with a further "
        "segmentation of the mitochondria per cell done with the edge segmentation "
        "tool in ScanR Analysis.",
        note="the three Table S1 triplets this sentence produces are counted in the "
        "ledger and not stored (HELD_OUT_RULE)",
    ),
    "held_out_percent_reduction": _sv(
        "% reduction after induction",
        "Strains where the fluorescence is bigger than the brightest non-fluorescent "
        "control were analyzed in a quantitative manner to determine responsiveness "
        "(significant GFP signal reduction after induction).",
        note="the two '% reduction' columns contrast two stored sessions; counted in "
        "the ledger and not stored",
    ),
    "held_out_oxygen_consumption": _sv(
        "Table S6 per-well oxygen consumption rates",
        "Measurements were taken under basal conditions (from 0 min) and upon the "
        "addition of 20 µM CCCP (at 18 min) and 2.5 µM Antimycin A (at 36 min) in a "
        "Seahorse XFe96 Analyzer (Agilent). Three cycles of mixing (3 min) and "
        "measuring (3 min) time were allotted to each condition. Raw measurements are "
        "listed in Table S6.",
        note="nine timed readings per well, counted in the ledger and not stored "
        "(HELD_OUT_RULE)",
    ),
}


def _component(
    name: str, role: MediaComponentRole, value: float, unit: ConcentrationUnit, key: str
) -> MediaComponent:
    """One single-substance ingredient at its sourced amount."""
    return MediaComponent(
        compound=resolved_compound(name),
        role=role,
        concentration=Concentration(value=value, unit=unit),
        provenance=[SOURCED_VALUES[key]],
    )


def _mixture(
    name: str,
    definition: ComponentDefinition,
    key: str,
    *,
    role: MediaComponentRole = MediaComponentRole.complex_ingredient,
    percent: float | None = None,
    note: str | None = None,
) -> MediaComponent:
    """A preparation that is not one substance (peptone, yeast extract, YNB, a mix)."""
    return MediaComponent(
        compound=Compound(name=name),
        role=role,
        concentration=(
            None
            if percent is None
            else Concentration(value=percent, unit=ConcentrationUnit.percent_w_v)
        ),
        definition=definition,
        provenance=[SOURCED_VALUES[key]],
        note=note,
    )


_PCT = ConcentrationUnit.percent_w_v
_UNDEFINED = ComponentDefinition.intrinsically_undefined
_DEFERRED = ComponentDefinition.composition_deferred


def _yp() -> list[MediaComponent]:
    """Yeast extract and peptone at the paper's YPD percentages."""
    return [
        _mixture("yeast extract", _UNDEFINED, "ypd", percent=1.0),
        _mixture("peptone", _UNDEFINED, "ypd", percent=2.0),
    ]


def _sd_base() -> list[MediaComponent]:
    """YNB with ammonium sulfate at 0.67% and glucose at 2%."""
    return [
        _mixture(
            "yeast nitrogen base (w/o amino acids, with ammonium sulfate)",
            _DEFERRED,
            "sd",
            role=MediaComponentRole.other,
            percent=0.67,
            note="Formedium #CYN04XX; the nitrogen source is inside the mixture",
        ),
        _component("D-glucose", MediaComponentRole.carbon_source, 2.0, _PCT, "sd"),
    ]


def _plate_additions() -> list[MediaComponent]:
    """The agar and the two antibiotics every essentiality plate carries."""
    doses = SOURCED_VALUES["antibiotics"].value
    return [
        _component("agar", MediaComponentRole.gelling_agent, 2.2, _PCT, "agar"),
        _component(
            "nourseothricin",
            MediaComponentRole.selection_agent,
            doses["nourseothricin"],
            ConcentrationUnit.g_per_l,
            "antibiotics",
        ),
        _component(
            "G418",
            MediaComponentRole.selection_agent,
            doses["G418"],
            ConcentrationUnit.g_per_l,
            "antibiotics",
        ),
    ]


YPD_PLATE: Media = Media(
    name="YPD, Valenti 2025 essentiality plate (2.2% agar, nourseothricin, G418)",
    state="solid",
    is_synthetic=False,
    base_medium="YPD",
    components=[
        *_yp(),
        _component("D-glucose", MediaComponentRole.carbon_source, 2.0, _PCT, "ypd"),
        *_plate_additions(),
    ],
    provenance=[SOURCED_VALUES["ypd"], SOURCED_VALUES["growth_design"]],
)

SD_MINIMAL_PLATE: Media = Media(
    name="SD minimal (SD + his + met + ura), Valenti 2025 essentiality plate "
    "(2.2% agar, nourseothricin, G418)",
    state="solid",
    is_synthetic=True,
    base_medium="SD",
    components=[
        *_sd_base(),
        _component(
            "L-histidine",
            MediaComponentRole.amino_acid,
            3.5,
            ConcentrationUnit.ug_per_ml,
            "sd_minimal",
        ),
        _component(
            "L-methionine",
            MediaComponentRole.amino_acid,
            4.0,
            ConcentrationUnit.ug_per_ml,
            "sd_minimal",
        ),
        _component(
            "uracil",
            MediaComponentRole.nucleobase,
            4.0,
            ConcentrationUnit.ug_per_ml,
            "sd_minimal",
        ),
        *_plate_additions(),
    ],
    provenance=[SOURCED_VALUES["sd_minimal"], SOURCED_VALUES["growth_design"]],
)

YPGLYCEROL_PLATE: Media = Media(
    name="YPGlycerol (3% glycerol), Valenti 2025 essentiality plate (2.2% agar, "
    "nourseothricin, G418)",
    state="solid",
    is_synthetic=False,
    base_medium="YP",
    components=[
        *_yp(),
        _component(
            "glycerol", MediaComponentRole.carbon_source, 3.0, _PCT, "ypglycerol"
        ),
        *_plate_additions(),
    ],
    provenance=[SOURCED_VALUES["ypglycerol"], SOURCED_VALUES["growth_design"]],
)

SD_COMPLETE: Media = Media(
    name="SD complete (SD + OMM amino acid mix), Valenti 2025 imaging medium",
    state="liquid",
    is_synthetic=True,
    base_medium="SD",
    components=[
        *_sd_base(),
        _mixture(
            "OMM amino acid mix (Hanscho et al., 2012)",
            _DEFERRED,
            "sd",
            role=MediaComponentRole.amino_acid,
        ),
    ],
    provenance=[SOURCED_VALUES["sd"], SOURCED_VALUES["imaging_medium"]],
)


class GrowthColumn(BaseModel):
    """One released growth-ratio column and the plate it was measured on."""

    key: str
    header: str
    duration_hours: float

    @property
    def media(self) -> Media:
        """The solid medium of this column's plates."""
        return _GROWTH_MEDIA[self.key]


_GROWTH_MEDIA: dict[str, Media] = {
    "rich": YPD_PLATE,
    "minimal": SD_MINIMAL_PLATE,
    "respiration": YPGLYCEROL_PLATE,
}

GROWTH_GROUP = "Essentiality"
GROWTH_COLUMNS: tuple[GrowthColumn, ...] = (
    GrowthColumn(key="rich", header="Growth ratio rich media", duration_hours=48.0),
    GrowthColumn(
        key="minimal", header="Growth ratio minimal media", duration_hours=48.0
    ),
    GrowthColumn(
        key="respiration", header="Growth ratio respiration media", duration_hours=96.0
    ),
)

GROWTH_UNITS = (
    "colony size of the strain on the 5 uM 5-Ph-IAA plate divided by its own colony "
    "size on the plate without inducer (mean of two colonies per arm, SGAtools sizes "
    "after two successive periods on the plate type), normalized by the plate median "
    "(the Table S1 legend says plate mean); 1 = no effect of the induction, 0 = no "
    "colony, and the authors call a ratio below 0.5 a hit"
)
GROWTH_REFERENCE_UNITS = (
    "the same strain on the plate without 5-Ph-IAA: the denominator of the released "
    "ratio, 1.0 by construction"
)


class FluorescenceSession(BaseModel):
    """One released (center, SD, n) column triplet: a session and a per-cell quantity."""

    key: str
    group: str
    prefix: str
    quantity: ProteinFluorescenceQuantity
    series: str
    induced_hours: float | None
    autofluorescence: float
    autofluorescence_quote: str

    @property
    def headers(self) -> tuple[str, str, str]:
        """The three column headers of the triplet, in sheet order."""
        return (f"{self.prefix}-Median", f"{self.prefix}-SD", f"{self.prefix}-n")


_MEAN = ProteinFluorescenceQuantity.mean_intensity_per_cell
_TOTAL = ProteinFluorescenceQuantity.total_intensity_per_cell
_OUTLIERS = (
    "; after removing outliers (cels +/- 2 SD). Autofluorescent geometric mean ="
)

FLUORESCENCE_SESSIONS: tuple[FluorescenceSession, ...] = (
    FluorescenceSession(
        key="short_before_mean",
        group="Mean cell fluorescence quantification, short induction",
        prefix="0min",
        quantity=_MEAN,
        series="short",
        induced_hours=None,
        autofluorescence=146.0,
        autofluorescence_quote="Geometric mean of mean GFP intensity per cell before "
        f"induction{_OUTLIERS} 146 +/- 8",
    ),
    FluorescenceSession(
        key="short_after_mean",
        group="Mean cell fluorescence quantification, short induction",
        prefix="30min",
        quantity=_MEAN,
        series="short",
        induced_hours=0.5,
        autofluorescence=137.0,
        autofluorescence_quote="Geometric mean of mean GFP intensity per cell after 30 "
        f"min induction{_OUTLIERS} 137 +/- 7",
    ),
    FluorescenceSession(
        key="short_before_total",
        group="Total cell fluorescence quantification, short induction",
        prefix="0min",
        quantity=_TOTAL,
        series="short",
        induced_hours=None,
        autofluorescence=130000.0,
        autofluorescence_quote="Geometric mean of total GFP intensity per cell before "
        f"induction{_OUTLIERS} 130000 +/-15000",
    ),
    FluorescenceSession(
        key="short_after_total",
        group="Total cell fluorescence quantification, short induction",
        prefix="30min",
        quantity=_TOTAL,
        series="short",
        induced_hours=0.5,
        autofluorescence=121000.0,
        autofluorescence_quote="Geometric mean of total GFP intensity per cell after "
        f"30 min induction{_OUTLIERS} 121000+/-15000",
    ),
    FluorescenceSession(
        key="long_before_mean",
        group="Mean cell fluorescence quantification, long induction",
        prefix="0h",
        quantity=_MEAN,
        series="long",
        induced_hours=None,
        autofluorescence=196.0,
        autofluorescence_quote="Geometric mean of mean GFP intensity per cell before "
        f"induction{_OUTLIERS} 196 +/- 10",
    ),
    FluorescenceSession(
        key="long_after_mean",
        group="Mean cell fluorescence quantification, long induction",
        prefix="24h",
        quantity=_MEAN,
        series="long",
        induced_hours=24.0,
        autofluorescence=194.0,
        autofluorescence_quote="Geometric mean of mean GFP intensity per cell after "
        f"24h induction{_OUTLIERS} 194 +/- 9",
    ),
    FluorescenceSession(
        key="long_before_total",
        group="Total cell fluorescence quantification,  long induction",
        prefix="0h",
        quantity=_TOTAL,
        series="long",
        induced_hours=None,
        autofluorescence=148000.0,
        autofluorescence_quote="Geometric mean of total GFP intensity per cell before "
        f"induction{_OUTLIERS}  148000 +/-15000",
    ),
    FluorescenceSession(
        key="long_after_total",
        group="Total cell fluorescence quantification,  long induction",
        prefix="24h",
        quantity=_TOTAL,
        series="long",
        induced_hours=24.0,
        autofluorescence=130000.0,
        autofluorescence_quote="Geometric mean of total GFP intensity per cell after "
        f"24h induction{_OUTLIERS} 130000+/-10000",
    ),
)

_EXPOSURE = {
    "short": "500 ms exposure, 70% 488 nm laser",
    "long": "1,000 ms exposure, 80% 488 nm laser",
}


def signal_units(session: FluorescenceSession) -> str:
    """What one stored fluorescence number of ``session`` is, in the source's terms."""
    what = "mean" if session.quantity is _MEAN else "total (summed)"
    return (
        f"arbitrary units: geometric mean over the strain's segmented cells of the "
        f"{what} GFP intensity per cell (ScanR Analysis, spinning-disk confocal, "
        f"{_EXPOSURE[session.series]}), after removing cells outside two standard "
        "deviations; the column header calls it 'Median' and the legend defines it as "
        "the geometric mean. No autofluorescence is subtracted; the reference record "
        "is the non-fluorescent control of the same session"
    )


#: Columns the release carries that neither dataset stores: (group, header) -> reason.
HELD_OUT_TRIPLETS: tuple[tuple[str, str], ...] = (
    ("Mean MT per cell fluorescence quantification,  long induction ", "24h"),
    ("Total MT per cell fluorescence quantification,  long induction", "24h"),
    ("Mitochondria Count per cell,  long induction", "24h"),
)
HELD_OUT_RULE = (
    "the MitoTracker intensities and the mitochondria count are a dye signal and an "
    "object count, not the fluorescence of a tagged protein, and no served phenotype "
    "leaf holds either with its per-cell SD and n; the two '% reduction' columns are "
    "the authors' derived contrast of two stored sessions; Table S6's Seahorse "
    "oxygen consumption rates (nine timed readings per well, induced and uninduced "
    "wells of 20 library strains, the control strain and background wells) are a "
    "respirometry measurement no served phenotype leaf holds; categorical calls and "
    "external annotation columns are not measurements of this study's records"
)
PERCENT_REDUCTION_PREFIX = "% reduction after"

_SYSTEMATIC_RE = re.compile(r"^(Y[A-P][LR]\d{3}[WC](-[A-Z])?|Q\d{4})$")


class SheetLayoutError(ValueError):
    """Table S1 does not have the layout this loader was written against."""


class CellValueError(ValueError):
    """A measurement cell is neither a number nor the release's ``N/A``."""


def raw_mirror_dir(data_root: str | None = None) -> str:
    """``$DATA_ROOT/torchcell-raw/valentiProteomewideYeastDegron2024``."""
    return osp.join(data_root or os.environ["DATA_ROOT"], RAW_MIRROR_REL)


class LibraryTable(BaseModel):
    """Table S1 as read: the carried-forward two-row header and the strain rows."""

    columns: list[tuple[str, str]]
    rows: list[tuple[Any, ...]]

    def index(self, group: str, header: str) -> int:
        """The one column under ``group`` whose header is ``header``."""
        hits = [i for i, pair in enumerate(self.columns) if pair == (group, header)]
        if len(hits) != 1:
            raise SheetLayoutError(
                f"{S1_FILENAME}: expected one column {header!r} under {group!r}, "
                f"found {len(hits)}"
            )
        return hits[0]


def read_library_table(path: str) -> LibraryTable:
    """Read ``SupTable1``: group names carried forward over the header, then the rows.

    A row with no systematic name refuses the build: the release has none, and a
    measurement with no strain cannot be keyed.
    """
    workbook = openpyxl.load_workbook(path, read_only=True)
    if S1_SHEET not in workbook.sheetnames:
        raise SheetLayoutError(f"{S1_FILENAME}: no sheet named {S1_SHEET!r}")
    rows = list(workbook[S1_SHEET].iter_rows(values_only=True))
    workbook.close()
    if len(rows) < N_HEADER_ROWS:
        raise SheetLayoutError(f"{S1_FILENAME}: fewer than {N_HEADER_ROWS} header rows")
    groups, headers = rows[0], rows[1]
    columns: list[tuple[str, str]] = []
    group = ""
    for position, header in enumerate(headers):
        cell = groups[position] if position < len(groups) else None
        if cell is not None:
            group = str(cell)
        columns.append((group, "" if header is None else str(header)))
    if columns[0][1] != SYSTEMATIC_HEADER or columns[1][1] != GENE_NAME_HEADER:
        raise SheetLayoutError(
            f"{S1_FILENAME}: the first two columns are {columns[0][1]!r} and "
            f"{columns[1][1]!r}, not {SYSTEMATIC_HEADER!r} and {GENE_NAME_HEADER!r}"
        )
    data = [
        tuple(row) for row in rows[N_HEADER_ROWS:] if any(c is not None for c in row)
    ]
    for offset, row in enumerate(data):
        if row[0] is None or not str(row[0]).strip():
            raise SheetLayoutError(
                f"{S1_FILENAME}: data row {offset + N_HEADER_ROWS + 1} has no "
                "systematic name"
            )
    return LibraryTable(columns=columns, rows=data)


def is_number(cell: Any) -> bool:
    """True for a released numeric cell (never a bool, never a string)."""
    return isinstance(cell, (int, float)) and not isinstance(cell, bool)


def measurement(cell: Any, *, strain: str, column: str) -> float | None:
    """A released number, ``None`` for the release's ``N/A``; anything else refuses."""
    if is_number(cell):
        value = float(cell)
        if not math.isfinite(value):
            raise CellValueError(f"{strain} / {column}: non-finite value {cell!r}")
        return value
    if isinstance(cell, str) and cell.strip() == NOT_AVAILABLE:
        return None
    raise CellValueError(
        f"{strain} / {column}: cell {cell!r} is neither a number nor {NOT_AVAILABLE!r}"
    )


def cell_count(cell: Any, *, strain: str, column: str) -> int | None:
    """A released number of cells as an integer; ``None`` for ``N/A``."""
    value = measurement(cell, strain=strain, column=column)
    if value is None:
        return None
    if not value.is_integer() or value < 1:
        raise CellValueError(
            f"{strain} / {column}: {cell!r} is not a positive whole number of cells"
        )
    return int(value)


def library_genotype(systematic_name: str, gene_name: str) -> Genotype:
    """The two engineered elements of one library strain, under the released names."""
    return Genotype(
        perturbations=[
            DegronPerturbation(
                systematic_gene_name=systematic_name,
                perturbed_gene_name=gene_name,
                gene_namespace=GENE_NAMESPACE,
                degron=DEGRON_TAG,
                terminus=SOURCED_VALUES["library_elements"].value,
                adaptor=TIR1,
                inducing_condition=INDUCER,
                cassette="G418",
                collection="C' AID-GFP library",
            ),
            GeneAdditionPerturbation(
                systematic_gene_name=TIR1,
                gene_namespace=GENE_NAMESPACE,
                perturbed_gene_name=TIR1,
                source_organism=TIR1_SOURCE,
                is_heterologous=True,
                localization=Localization.chromosomal_integration,
                construct_name="NAT::TEF2pr-OsTIR1(F74G)",
                integration_locus=SOURCED_VALUES["tir1_locus"].value,
                placement=None,
                provenance_gaps=[
                    ProvenanceGap(
                        field="placement",
                        reason=ProvenanceGapReason.not_released_by_primary,
                        note="Table S2 names the locus (BPT1) and the cassette; no "
                        "sequence or coordinate of the integration is released",
                    )
                ],
            ),
        ]
    )


def reference_genome() -> ReferenceGenome:
    """S288C R64: the assembly the released systematic names belong to."""
    return ReferenceGenome(
        species="Saccharomyces cerevisiae",
        strain="S288C",
        assembly_set=SGD_S288C_R64,
        assembly_accession=SGD_S288C_R64_GENBANK_ACCESSION,
    )


def inducer() -> SmallMoleculePerturbation:
    """5 uM 5-Ph-IAA from the 20,000X DMSO stock."""
    return SmallMoleculePerturbation(
        compound=resolved_compound(INDUCER),
        concentration=Concentration(
            value=SOURCED_VALUES["inducer"].value, unit=ConcentrationUnit.micromolar
        ),
        solvent=Solvent(
            name="DMSO",
            percent=SOURCED_VALUES["inducer_solvent"].value,
            compound=resolved_compound("DMSO"),
        ),
    )


def growth_environment(column: GrowthColumn, *, induced: bool) -> Environment:
    """One essentiality plate: the column's medium at 30 C, with or without inducer."""
    return Environment(
        media=column.media,
        temperature=Temperature(value=SOURCED_VALUES["temperature"].value),
        perturbations=[inducer()] if induced else [],
        aerobicity="aerobic",
        duration_hours=column.duration_hours,
    )


def _growth_gaps() -> list[ProvenanceGap]:
    """The dispersion the release does not carry for a two-colony ratio."""
    return [
        ProvenanceGap(
            field="environment_response_se",
            reason=ProvenanceGapReason.not_reported_by_primary,
            note="Table S1 carries one ratio per (strain, medium); the two colony "
            "sizes of each arm and any dispersion are not released",
        )
    ]


def growth_phenotype(value: float) -> EnvironmentResponsePhenotype:
    """One released induced-over-uninduced growth ratio."""
    return EnvironmentResponsePhenotype(
        measurement_type=MeasurementType.condition_growth_ratio,
        assay_type=AssayType.colony_size_array,
        environment_response=value,
        n_samples=N_COLONIES,
        sample_unit=SampleUnit.colony,
        units=GROWTH_UNITS,
        provenance_gaps=_growth_gaps(),
    )


def fluorescence_environment(session: FluorescenceSession) -> Environment:
    """The imaging medium of one session, with the inducer when the session has it.

    Before induction and after the 24 h induction the culture grew at 30 C. The 30 min
    induction ran at room temperature, for which the paper states no number.
    """
    induced = session.induced_hours is not None
    room_temperature = session.series == "short" and induced
    return Environment(
        media=SD_COMPLETE,
        temperature=(
            None
            if room_temperature
            else Temperature(value=SOURCED_VALUES["temperature"].value)
        ),
        perturbations=[inducer()] if induced else [],
        aerobicity="aerobic",
        duration_hours=session.induced_hours,
        provenance_gaps=(
            [
                ProvenanceGap(
                    field="temperature",
                    reason=ProvenanceGapReason.not_reported_by_primary,
                    note="the 30 min induction ran 'at RT'; the paper gives room "
                    "temperature no number",
                )
            ]
            if room_temperature
            else []
        ),
    )


def fluorescence_phenotype(
    session: FluorescenceSession,
    *,
    tagged_protein: str,
    value: float,
    sd: float,
    n: int,
) -> ProteinFluorescencePhenotype:
    """One released (center, SD, n) triplet of one strain in one session."""
    return ProteinFluorescencePhenotype(
        protein_fluorescence=value,
        protein_fluorescence_uncertainty=sd,
        protein_fluorescence_uncertainty_type=UncertaintyType.sample_sd,
        n_samples=n,
        sample_unit=SampleUnit.cell,
        quantity=session.quantity,
        tagged_protein=tagged_protein,
        reporter_gene=REPORTER,
        readout=ReporterReadout.microscopy_fluorescence,
        signal_units=signal_units(session),
    )


def autofluorescence_phenotype(
    session: FluorescenceSession,
) -> ProteinFluorescencePhenotype:
    """The non-fluorescent control of one session, as the Table S1 legend states it.

    The legend prints the control as ``146 +/- 8`` and does not say what the second
    number is or how many cells it is over, so only the center is stored and the rest
    is a typed gap: an uncertainty of unknown kind is not ingested.
    """
    return ProteinFluorescencePhenotype(
        protein_fluorescence=session.autofluorescence,
        quantity=session.quantity,
        tagged_protein=None,
        reporter_gene=REPORTER,
        readout=ReporterReadout.microscopy_fluorescence,
        signal_units=signal_units(session)
        + "; this record is that control (strain YMS3553, no GFP)",
        provenance_gaps=[
            ProvenanceGap(
                field=field,
                reason=ProvenanceGapReason.not_reported_by_primary,
                note="the legend prints the control as 'center +/- number' ("
                f"{session.autofluorescence_quote!r}) without naming the statistic "
                "or the number of cells",
            )
            for field in (
                "protein_fluorescence_uncertainty",
                "protein_fluorescence_uncertainty_type",
                "protein_fluorescence_se",
                "n_samples",
                "sample_unit",
            )
        ],
    )


def autofluorescence_sourced(session: FluorescenceSession) -> SourcedValue:
    """The legend cell a session's control value is read from."""
    return _table_sv(
        session.autofluorescence,
        session.autofluorescence_quote,
        page=f"Table S1, sheet 'Legends', row {session.prefix}-Median under "
        f"{session.group!r}, column Notes",
    )


class ColumnCount(BaseModel):
    """What one released column (or column triplet) held and what was stored of it."""

    column: str
    n_rows: int
    n_released: int
    n_not_available: int
    n_stored: int
    #: For a held-out column: the source sentence that describes what it measures.
    quote: str | None = None


class Accounting(BaseModel):
    """The build's ledger, written beside ``processed/``: every row is accounted for."""

    dataset: str
    n_strain_rows: int
    n_not_orf_shaped_names: int
    columns: list[ColumnCount]
    n_released: int
    n_stored: int
    held_out: list[ColumnCount]
    held_out_rule: str


def _count_numbers(table: LibraryTable, position: int) -> int:
    """How many rows carry a number in one column."""
    return sum(is_number(row[position]) for row in table.rows)


def oxygen_consumption_count(path: str) -> ColumnCount:
    """Table S6's per-well readings, counted from the sheet and stored nowhere.

    The second row names the columns; every non-blank row after it is one well, and
    each of its nine ``Measurement`` cells is one released oxygen consumption rate.
    """
    workbook = openpyxl.load_workbook(path, read_only=True)
    if S6_SHEET not in workbook.sheetnames:
        raise SheetLayoutError(f"{S6_FILENAME}: no sheet named {S6_SHEET!r}")
    rows = list(workbook[S6_SHEET].iter_rows(values_only=True))
    workbook.close()
    if len(rows) < N_HEADER_ROWS:
        raise SheetLayoutError(f"{S6_FILENAME}: fewer than {N_HEADER_ROWS} header rows")
    headers = ["" if cell is None else str(cell) for cell in rows[1]]
    positions: list[int] = []
    for header in S6_MEASUREMENT_HEADERS:
        if headers.count(header) != 1:
            raise SheetLayoutError(
                f"{S6_FILENAME}: expected one column {header!r}, found "
                f"{headers.count(header)}"
            )
        positions.append(headers.index(header))
    wells = [r for r in rows[N_HEADER_ROWS:] if any(c is not None for c in r)]
    released = sum(is_number(well[p]) for well in wells for p in positions)
    return ColumnCount(
        column=f"Table S6 ({S6_SHEET}) / {S6_MEASUREMENT_HEADERS[0]} to "
        f"{S6_MEASUREMENT_HEADERS[-1]}",
        n_rows=len(wells),
        n_released=released,
        n_not_available=len(wells) * len(positions) - released,
        n_stored=0,
        quote=SOURCED_VALUES["held_out_oxygen_consumption"].quote,
    )


def held_out_counts(
    table: LibraryTable, oxygen_consumption: ColumnCount
) -> list[ColumnCount]:
    """The released numeric columns neither dataset stores, counted from the sheets."""
    counts: list[ColumnCount] = []
    for group, prefix in HELD_OUT_TRIPLETS:
        position = table.index(group, f"{prefix}-Median")
        released = _count_numbers(table, position)
        counts.append(
            ColumnCount(
                column=f"{group} / {prefix}",
                n_rows=len(table.rows),
                n_released=released,
                n_not_available=len(table.rows) - released,
                n_stored=0,
                quote=SOURCED_VALUES["held_out_mitotracker"].quote,
            )
        )
    for position, (group, header) in enumerate(table.columns):
        if header.startswith(PERCENT_REDUCTION_PREFIX):
            released = _count_numbers(table, position)
            counts.append(
                ColumnCount(
                    column=f"{group} / {header}",
                    n_rows=len(table.rows),
                    n_released=released,
                    n_not_available=len(table.rows) - released,
                    n_stored=0,
                    quote=SOURCED_VALUES["held_out_percent_reduction"].quote,
                )
            )
    counts.append(oxygen_consumption)
    return counts


def _strain_names(row: tuple[Any, ...]) -> tuple[str, str]:
    """The released systematic name and gene name of one row, whitespace stripped."""
    systematic = str(row[0]).strip()
    gene = systematic if row[1] is None else str(row[1]).strip()
    return systematic, gene or systematic


class _Valenti2025Base(ExperimentDataset):
    """What the two Valenti 2025 datasets share: the one pinned file and its ledger."""

    organism = Organism.scerevisiae

    @property
    def raw_file_names(self) -> list[str]:
        """Table S1, the library table, and Table S6, counted in the ledger."""
        return list(RAW_PINS)

    def download(self) -> None:
        """Take Tables S1 and S6 from the raw mirror; verify each pinned sha256.

        The mirror is the source of record. The PMC open-data bucket is used only when
        the mirror does not hold a file, so a rebuild does not depend on a live URL.
        """
        import urllib.request

        os.makedirs(self.raw_dir, exist_ok=True)
        for name, sha256 in RAW_PINS.items():
            dest = osp.join(self.raw_dir, name)
            if osp.exists(dest):
                continue
            mirror = osp.join(raw_mirror_dir(), "si", name)
            if osp.exists(mirror):
                copy_verified(mirror, dest, sha256)
                continue
            log.info("raw mirror missing si/%s; fetching %s", name, RAW_URLS[name])
            with urllib.request.urlopen(RAW_URLS[name], timeout=180) as response:
                data = response.read()
            write_verified(data, dest, sha256, RAW_URLS[name])

    def _read(self) -> LibraryTable:
        """Verify the pin, then read the library table."""
        verify_raw_files(self.raw_dir, RAW_PINS)
        return read_library_table(osp.join(self.raw_dir, S1_FILENAME))

    def _write(
        self,
        records: list[tuple[Experiment, ExperimentReference]],
        columns: list[ColumnCount],
        table: LibraryTable,
    ) -> None:
        """Write the records to LMDB and the ledger beside ``processed/``."""
        pub_dump = Publication(doi=DOI, doi_url=f"https://doi.org/{DOI}").model_dump()
        os.makedirs(self.preprocess_dir, exist_ok=True)
        os.makedirs(self.processed_dir, exist_ok=True)
        env = lmdb.open(osp.join(self.processed_dir, "lmdb"), map_size=int(1e11))
        with env.begin(write=True) as txn:
            for idx, (experiment, reference) in enumerate(tqdm(records)):
                txn.put(
                    f"{idx}".encode(),
                    pickle.dumps(
                        {
                            "experiment": experiment.model_dump(),
                            "reference": reference.model_dump(),
                            "publication": pub_dump,
                        }
                    ),
                )
        env.close()
        accounting = Accounting(
            dataset=self.name,
            n_strain_rows=len(table.rows),
            n_not_orf_shaped_names=sum(
                not _SYSTEMATIC_RE.match(_strain_names(row)[0]) for row in table.rows
            ),
            columns=columns,
            n_released=sum(c.n_released for c in columns),
            n_stored=len(records),
            held_out=held_out_counts(
                table, oxygen_consumption_count(osp.join(self.raw_dir, S6_FILENAME))
            ),
            held_out_rule=HELD_OUT_RULE,
        )
        with open(osp.join(self.root, ACCOUNTING_FILENAME), "w") as handle:
            handle.write(accounting.model_dump_json(indent=2))
        log.info(
            "%s: %d strain rows, %d released measurements, %d records",
            self.name,
            accounting.n_strain_rows,
            accounting.n_released,
            accounting.n_stored,
        )

    def preprocess_raw(self, df: Any, preprocess: dict[str, Any] | None = None) -> Any:
        """Preprocessing is handled inside process() for this dataset."""
        return df

    def create_experiment(self) -> None:
        """Experiment construction is handled inline in process() for this dataset."""
        raise NotImplementedError


@register_dataset
class DegronGrowthValenti2025Dataset(_Valenti2025Base):
    """Induced-over-uninduced colony growth of each AID-GFP strain on three media."""

    organism = Organism.scerevisiae

    def __init__(
        self,
        root: str = "data/torchcell/degron_growth_valenti2025",
        io_workers: int = 0,
        transform: Callable[..., Any] | None = None,
        pre_transform: Callable[..., Any] | None = None,
        **kwargs: Any,
    ) -> None:
        """Initialize the dataset; every released ratio is one record."""
        super().__init__(root, io_workers, transform, pre_transform, **kwargs)

    @property
    def experiment_class(self) -> type[Experiment]:
        """Experiment schema class produced by this dataset."""
        return EnvironmentResponseExperiment

    @property
    def reference_class(self) -> type[ExperimentReference]:
        """Experiment-reference schema class produced by this dataset."""
        return EnvironmentResponseExperimentReference

    def _reference(
        self, column: GrowthColumn
    ) -> EnvironmentResponseExperimentReference:
        """The same strain on the plate without inducer: ratio 1.0 by construction."""
        return EnvironmentResponseExperimentReference(
            dataset_name=self.name,
            genome_reference=reference_genome(),
            environment_reference=growth_environment(column, induced=False),
            phenotype_reference=EnvironmentResponsePhenotype(
                measurement_type=MeasurementType.condition_growth_ratio,
                assay_type=AssayType.colony_size_array,
                environment_response=1.0,
                units=GROWTH_REFERENCE_UNITS,
            ),
        )

    @post_process
    def process(self) -> None:
        """One record per released growth ratio, medium by medium in sheet order."""
        table = self._read()
        records: list[tuple[Experiment, ExperimentReference]] = []
        columns: list[ColumnCount] = []
        for column in GROWTH_COLUMNS:
            position = table.index(GROWTH_GROUP, column.header)
            environment = growth_environment(column, induced=True)
            reference = self._reference(column)
            stored = 0
            for row in table.rows:
                systematic, gene = _strain_names(row)
                value = measurement(
                    row[position], strain=systematic, column=column.header
                )
                if value is None:
                    continue
                records.append(
                    (
                        EnvironmentResponseExperiment(
                            dataset_name=self.name,
                            genotype=library_genotype(systematic, gene),
                            environment=environment,
                            phenotype=growth_phenotype(value),
                        ),
                        reference,
                    )
                )
                stored += 1
            columns.append(
                ColumnCount(
                    column=column.header,
                    n_rows=len(table.rows),
                    n_released=stored,
                    n_not_available=len(table.rows) - stored,
                    n_stored=stored,
                )
            )
        self._write(records, columns, table)


@register_dataset
class ProteinFluorescenceValenti2025Dataset(_Valenti2025Base):
    """Per-strain GFP signal of each AID-GFP fusion before and after induction."""

    organism = Organism.scerevisiae

    def __init__(
        self,
        root: str = "data/torchcell/protein_fluorescence_valenti2025",
        io_workers: int = 0,
        transform: Callable[..., Any] | None = None,
        pre_transform: Callable[..., Any] | None = None,
        **kwargs: Any,
    ) -> None:
        """Initialize the dataset; every released (center, SD, n) is one record."""
        super().__init__(root, io_workers, transform, pre_transform, **kwargs)

    @property
    def experiment_class(self) -> type[Experiment]:
        """Experiment schema class produced by this dataset."""
        return ProteinFluorescenceExperiment

    @property
    def reference_class(self) -> type[ExperimentReference]:
        """Experiment-reference schema class produced by this dataset."""
        return ProteinFluorescenceExperimentReference

    def _reference(
        self, session: FluorescenceSession
    ) -> ProteinFluorescenceExperimentReference:
        """The non-fluorescent control strain read in the same session."""
        return ProteinFluorescenceExperimentReference(
            dataset_name=self.name,
            genome_reference=reference_genome(),
            environment_reference=fluorescence_environment(session),
            phenotype_reference=autofluorescence_phenotype(session),
        )

    @post_process
    def process(self) -> None:
        """One record per released triplet, session by session in sheet order."""
        table = self._read()
        records: list[tuple[Experiment, ExperimentReference]] = []
        columns: list[ColumnCount] = []
        for session in FLUORESCENCE_SESSIONS:
            positions = [table.index(session.group, h) for h in session.headers]
            environment = fluorescence_environment(session)
            reference = self._reference(session)
            label = f"{session.group} / {session.prefix}"
            stored = 0
            for row in table.rows:
                systematic, gene = _strain_names(row)
                value = measurement(row[positions[0]], strain=systematic, column=label)
                sd = measurement(row[positions[1]], strain=systematic, column=label)
                n = cell_count(row[positions[2]], strain=systematic, column=label)
                if value is None and sd is None and n is None:
                    continue
                if value is None or sd is None or n is None:
                    raise CellValueError(
                        f"{systematic} / {label}: the (center, SD, n) triplet is "
                        f"partly {NOT_AVAILABLE!r}"
                    )
                records.append(
                    (
                        ProteinFluorescenceExperiment(
                            dataset_name=self.name,
                            genotype=library_genotype(systematic, gene),
                            environment=environment,
                            phenotype=fluorescence_phenotype(
                                session,
                                tagged_protein=systematic,
                                value=value,
                                sd=sd,
                                n=n,
                            ),
                        ),
                        reference,
                    )
                )
                stored += 1
            columns.append(
                ColumnCount(
                    column=label,
                    n_rows=len(table.rows),
                    n_released=stored,
                    n_not_available=len(table.rows) - stored,
                    n_stored=stored,
                )
            )
        self._write(records, columns, table)


def released_triplets(
    table: LibraryTable,
) -> dict[tuple[str, str, str, str], list[tuple[float, float | None, int | None]]]:
    """Every released (center, SD, n) of Table S1, keyed the way the verifier keys.

    The key is (systematic name, per-cell quantity, signal units, imaging-environment
    signature), and the list holds one triplet per released row of that key, in sheet
    order.
    """
    from torchcell.verification.protein_fluorescence import environment_signature

    out: dict[
        tuple[str, str, str, str], list[tuple[float, float | None, int | None]]
    ] = {}
    for session in FLUORESCENCE_SESSIONS:
        positions = [table.index(session.group, h) for h in session.headers]
        signature = environment_signature(
            fluorescence_environment(session).model_dump()
        )
        label = f"{session.group} / {session.prefix}"
        for row in table.rows:
            systematic, _ = _strain_names(row)
            value = measurement(row[positions[0]], strain=systematic, column=label)
            if value is None:
                continue
            sd = measurement(row[positions[1]], strain=systematic, column=label)
            n = cell_count(row[positions[2]], strain=systematic, column=label)
            key = (systematic, session.quantity.value, signal_units(session), signature)
            out.setdefault(key, []).append((value, sd, n))
    return out


GROWTH_ROOT_NAME = "degron_growth_valenti2025"
FLUORESCENCE_ROOT_NAME = "protein_fluorescence_valenti2025"


def verify_build(dataset_root: str, *, data_root: str | None = None) -> Any:
    """L0-L4 for one Valenti 2025 store; the store is named by its root's basename.

    The growth store runs the environment-response family's registry entry (the
    unit-scaled reference branch); the fluorescence store runs the protein-fluorescence
    family's. A root that is neither store refuses.
    """
    from torchcell.verification import runners

    base = data_root or os.environ["DATA_ROOT"]
    name = osp.basename(osp.normpath(dataset_root))
    if name == GROWTH_ROOT_NAME:
        return runners.verify_environment_response_entry(name, base)
    if name == FLUORESCENCE_ROOT_NAME:
        return runners.verify_protein_fluorescence_dataset(
            name, base, abs_root=dataset_root
        )
    raise ValueError(
        f"{dataset_root}: not a Valenti 2025 store ({GROWTH_ROOT_NAME} or "
        f"{FLUORESCENCE_ROOT_NAME})"
    )


def main() -> None:
    """Build/load both datasets for interactive debugging."""
    from dotenv import load_dotenv

    load_dotenv()
    data_root = os.environ["DATA_ROOT"]
    for cls, rel in (
        (DegronGrowthValenti2025Dataset, "degron_growth_valenti2025"),
        (ProteinFluorescenceValenti2025Dataset, "protein_fluorescence_valenti2025"),
    ):
        dataset = cls(root=osp.join(data_root, "data/torchcell", rel))
        print(f"{cls.__name__}: len = {len(dataset)}")
        print(dataset[0])


if __name__ == "__main__":
    main()
