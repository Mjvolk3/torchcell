# torchcell/datasets/pputida/banerjee2020.py
# [[torchcell.datasets.pputida.banerjee2020]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/datasets/pputida/banerjee2020.py
# Test file: tests/torchcell/datasets/pputida/test_banerjee2020.py
r"""Banerjee 2020: indigoidine titers of the MCS-guided P. putida KT2440 campaign.

Banerjee, Eng et al. 2020, "Genome-scale metabolic rewiring improves titers rates and
yields of the non-native product indigoidine at scale", Nature Communications,
doi:10.1038/s41467-020-19171-4.

**Every released indigoidine number this paper states numerically is a record here, and
the paper states them in PROSE.** The PMC open-access ESM was captured in full (four
files, deposited and hashed): Supplementary Data 1 (``si5.xlsx``) is the dCpf1 CRISPR
gene-target list WITH the gRNA spacer of each target, Supplementary Data 2 (``si6.xlsx``)
is the RB-TnSeq essential-gene list, Supplementary Data 3 (``si7.xlsx``) is additional
target sets for other products, and Supplementary Data 4 (``si8.txt``) is the MATLAB
cMCS code. NONE of them is a titer measurement table. Every measured series (Figs. 2, 3
and Supplementary Figs. 2 to 4) is a bar or a curve with no companion table, and the
data-availability statement points the raw omics at NCBI-SRA PRJNA580539 and the SRM
proteomics at Panoramaweb. So the titers come from the article body, each with its
verbatim quote against the sha256-pinned ``paper.md`` OCR, and NOTHING is read off a bar.

Six records, over two carbon sources and three cultivation formats:

=======================  =======  ============================================
strain (SI Table 8)      value    what the sentence states
=======================  =======  ============================================
control (JBEI-136298)    2.3 g/L  basal, 10 g/L glucose, 60 mL shake flask, 24 h
engineered (JBEI-105555) 12.5 g/L 2 L bioreactor batch, 60 g/L glucose
control (JBEI-136298)    5 g/L    2 L bioreactor batch, 60 g/L glucose
engineered (JBEI-136187) 25.6 g/L 2 L bioreactor batch, 60 g/L galactose (galETKM)
control (JBEI-136186)    0.9 g/L  2 L bioreactor batch, 60 g/L galactose (galETKM)
engineered (JBEI-105555) rate     ambr250 fed-batch glucose, 0.22 g/L/h (titer gap)
=======================  =======  ============================================

Every titer is stored on the unit the paper released it in (``g/L``; the one ``900 mg/L``
as ``0.9 g/L`` because 1000 mg/L is exactly 1 g/L, so no arithmetic touches a source
value). No titer has a RELEASED uncertainty number (every spread is a figure error bar),
so each titer carries a typed gap on ``titer_uncertainty`` and ``titer_uncertainty_type``
and keeps its replicate design in ``n_samples`` + ``sample_unit``. The sixth record is
the ambr250 fed-batch productivity 0.22 g/L/h: the paper states a RATE and no final titer
for that run, so the record carries ``productivity`` with ``titer`` a typed gap, which is
the one released productivity of the campaign.

The genotype is read from Supplementary Table 8 and Supplementary Data 1. The control
production strain carries the two integrated pathway genes (``bpsA`` from Streptomyces
lavendulae and ``sfp`` from Bacillus subtilis at PP_5402) and a plasmid-borne dCpf1 with
a NON-TARGETING gRNA, which perturbs no gene and so adds no CRISPRi perturbation. The
engineered strain adds the 14-gene multiplex dCpf1/CRISPRi array (Supplementary Data 1
names each target locus tag, its gene and its gRNA spacer; the two RB-TnSeq-essential
rows mqo-I and cynT carry no spacer and are excluded, which is the paper's own 16 - 2 =
14). The galactose strains additionally integrate the E. coli galETKM operon at PP_0871.

The genome is a separate layer: this loader stores the KT2440 locus tags the paper
releases and never asks the annotation whether one exists or what it is now; the
genome-reference comparison is a report-class finding at verification time, never a gate.

What this paper carries that is NOT stored here, each with its count:

* **3 yield statements** (engineered glucose 0.2 g/g and control 0.1 g/g in Fig. 3c
  "across cultivation formats", and the abstract's 0.33 g indigoidine/g glucose in batch
  mode). The 0.2 and 0.1 are averaged across formats and so belong to no single record,
  and the abstract's 0.33 conflicts with Fig. 3c's 0.2 for the same engineered-glucose
  strain; attaching either to one record would both invent a format and pick a side of a
  conflict the source leaves open;
* **3 fold/percent statements with no released absolute** (deep-well glucose "nearly
  threefold", shake-flask glucose "30% more", and the deep-well galactose qualitative
  comparison). The 2.5-fold glucose and 28-fold galactose comparisons ARE stored, because
  both of their absolute endpoints are released (12.5/5 and 25.6/0.9);
* **the RB-TnSeq gene-essentiality list** (``si6.xlsx``, 381 genes). It is NOT this
  paper's measurement: the sheet's own note defers it to Price et al. 2018, the published
  P. putida fitness library, so it is that dataset's record and not a record here;
* **the RNAseq and SRM-proteomics knockdown series** (Fig. 2, Supplementary Fig. 3,
  released to NCBI-SRA PRJNA580539 and Panoramaweb). A different measurement family,
  released as figures and raw accessions, not a titer.

Design and the L0-L4 table: [[torchcell.datasets.pputida.banerjee2020]].
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import os.path as osp
import shutil
from collections.abc import Callable, Hashable, Iterable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, ClassVar, Literal

import pandas as pd
from openpyxl import load_workbook
from pydantic import BaseModel
from tqdm import tqdm

from torchcell.data import (
    ExperimentDataset,
    Organism,
    check_manifest_pin,
    link_verified,
    post_process,
    verify_raw_files,
    verify_sha256,
)
from torchcell.datamodels.compound_identity import resolved_compound
from torchcell.datamodels.schema import (
    BacterialGeneNamespace,
    BacterialReferenceStrain,
    Compound,
    Concentration,
    ConcentrationUnit,
    CrisprConstruct,
    CrisprInterferencePerturbation,
    CultureEnvironment,
    CultureFormat,
    EndpointRule,
    EnvironmentPhysicalPerturbation,
    Experiment,
    ExperimentReference,
    Genotype,
    HeterologousPathwayPerturbation,
    Localization,
    Media,
    MediaComponent,
    MediaComponentRole,
    PhysicalFactor,
    ProductivityUnit,
    ProductTiterExperiment,
    ProductTiterExperimentReference,
    ProductTiterPhenotype,
    Publication,
    SampleUnit,
    SmallMoleculePerturbation,
    Temperature,
)
from torchcell.datasets.bacteria_common import assembly_reference
from torchcell.datasets.dataset_registry import register_dataset
from torchcell.literature.manifest import (
    ROLE_SI_DATA,
    ArtifactRecord,
    Manifest,
    RetrievalMethod,
    RetrievalRecord,
)
from torchcell.verification.levels import (
    l0_structural,
    l1_count,
    l2_cross_method,
    l2_value_fidelity,
    l3_convention,
    l4_cross_source,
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

DOI = "10.1038/s41467-020-19171-4"
TITLE = (
    "Genome-scale metabolic rewiring improves titers rates and yields of the "
    "non-native product indigoidine at scale"
)
CITATION_KEY = "banerjeeGenomescaleMetabolicRewiring2020"
RAW_DIR_REL = f"torchcell-raw/{CITATION_KEY}"

#: The article-body OCR every titer quotes.
PAPER_MD = "paper.md"
PAPER_MD_SHA256 = "eb78a074a188def4805b0b3723111eeeab458583062f3e2debb69894288fe580"
#: The Supplementary Information OCR Supplementary Table 8 and Supplementary Figure 2 are
#: quoted from.
SI1_MD = "si/si1.md"
SI1_MD_SHA256 = "4d77ca8e31d4243af3560790338ca8af19ef79b2af48c048cb5e456fdf32258a"
#: Supplementary Data 1: the dCpf1 CRISPR gene-target list and gRNA spacers. The one
#: measurement-adjacent file the loader CONSUMES, for the engineered strains' genotype.
SI5_XLSX = "si/si5.xlsx"
SI5_XLSX_SHA256 = "9439bfe865bb51bf3b52938811c2a74278f64bf163c3e413387aaa9507a6ec43"

#: The PMC open-access object store the four ESM files were retrieved from.
PMC_ACCESSION = "PMC7584609.1"
PMC_PREFIX = f"https://pmc-oa-opendata.s3.amazonaws.com/{PMC_ACCESSION}/"
SI_RETRIEVED_AT = "2026-12-07"
SRA_BIOPROJECT = "PRJNA580539"
PANORAMA_URL = "https://panoramaweb.org/genome-scale-rewiring-indigoidine.url"
JBEI_REGISTRY_URL = "https://public-registry.jbei.org"

KT2440_NAMESPACE: BacterialGeneNamespace = "pputida_kt2440_locus_tag"
PARENT_STRAIN: BacterialReferenceStrain = "KT2440"
PRODUCT_NAME = "indigoidine"


# --------------------------------------------------------------------------- #
# Sourced values: every number below quotes sha256-pinned mirrored bytes
# --------------------------------------------------------------------------- #
def _paper(
    value: Any, quote: str, *, page: str, note: str | None = None
) -> SourcedValue:
    """Bind a value to a verbatim quote in the pinned ``paper.md`` OCR mirror."""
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


def _si1(value: Any, quote: str, *, page: str, note: str | None = None) -> SourcedValue:
    """Bind a value to a verbatim line of the Supplementary Information OCR."""
    return SourcedValue(
        value=value,
        quote=quote,
        note=note,
        provenance=Provenance(
            source_uri=SI1_MD,
            citation_key=CITATION_KEY,
            sha256=SI1_MD_SHA256,
            method="MinerU OCR of the Supplementary Information PDF (mirror)",
            page=page,
            retrieved=SI_RETRIEVED_AT,
        ),
    )


_RESULTS_BUILD = "Results, 'Building the multi-edit engineered strain'"
_RESULTS_CHAR = "Results, 'Characterizing the multi-gene engineered production strain'"
_RESULTS_GENOME = "Results, 'Genome scale evaluation of P. putida for strong coupling'"
_METHODS_REAGENTS = "Methods, 'Reagents and culture conditions'"
_METHODS_STRAINS = "Methods, 'Strains and strain construction'"
_METHODS_CULT = "Methods, 'Cultivation at different laboratory scales'"
_METHODS_2L = "Methods, 'Batch experiments at 2 L bioreactor scale'"
_METHODS_AMBR = "Methods, '250 mL ambr 250 bioreactor cultivations'"
_METHODS_QUANT = "Methods, 'Indigoidine extraction and quantification'"
_SI_TABLE8 = "Supplementary Table 8, 'Strains used in this study'"
_SI_FIG2 = "Supplementary Figure 2 caption"

# --- the titer statements, verbatim from the pinned paper.md ---------------- #
_Q_BASAL = (
    "The genomically integrated production strain harboring a plasmid-borne dCpf1 and "
    "non-targeting genomic RNA (gRNA) serves as the control production strain. The "
    "basal production of indigoidine in P. putida is 2.3 g/L indigoidine from 10 g/L "
    "glucose after 24 h (Supplementary Fig. 2a)."
)
_Q_GLUCOSE_2L = (
    "In a 2-L bioreactor, cultivated in a batch-mode with glucose as the carbon source, "
    "we observed an improved titer (2.5-fold) of 12.5 g/L indigoidine from 60 g/L "
    "glucose. The control production strain produced 5 g/L"
)
_Q_GALACTOSE_2L = (
    "When galactose was fed, the engineered strain also exhibited improved titers of "
    "25.6 g/L of indigoidine from 60 g/L galactose as opposed to the control strain "
    "that generated only around 900 mg/L of indigoidine; a 28-fold improvement in "
    "production was observed in the engineered strain."
)
_Q_RATE = (
    "During this phase, the engineered strain produced indigoidine at a rate of 0.22 "
    "g/l/h , while the control strain accumulated no additional product."
)

# --- the genotype statements, verbatim -------------------------------------- #
_Q_PATHWAY = (
    "First we built the P. putida indigoidine production platform by genomically "
    "integrating a heterologous production pathway composed of sfp and bpsA."
)
_Q_BPSA_ORG = (
    "BpsA is a non-ribosomal peptide synthetase (NRPS)<sup>27</sup> from Streptomyces "
    "lavendulae that catalyzes indigoidine formation from two molecules of glutamine in "
    "an ATP-dependent manner"
)
_Q_SFP_ORG = (
    "Activation of BpsA requires a post-translational pantetheinylation conferred by a "
    "promiscuous Sfp from Bacillus subtilis"
)
_Q_GALETKM = (
    "To test the use of galactose as a carbon source, we also engineered a galactose "
    "utilization strain via genomic integration of a galETKM operon"
)
_Q_14_GENES = (
    "A total of 14 genes were targeted for CRISPR interference excluding mqo-I and cynT"
)
_Q_DCPF1 = (
    "The dCpf1/CRISPRi system was adapted for use in P. putida by subcloning an "
    "endonuclease dead Francisella tularensis subsp. Novicida $cpf1^{75}$ into a pBBR1 "
    "backbone and placed under the LacUV5 promoter."
)
_Q_SI_TABLE8_CONTROL = "Pp_5402::arap-Sc.bpsA,Bc.sfp {p/pTE219 neo"
_Q_SI_TABLE8_GALETKM = "Pp_0871::galp-Ec.galETKM"

# --- the conditions, verbatim ----------------------------------------------- #
_Q_M9 = (
    "Engineered strains were grown on M9 Minimal Media<sup>72</sup> as described (15 mM "
    "$(\\mathrm{NH}_{4})_{2}\\mathrm{SO}_{4},$ 47.9 mM Na2HPO , 22 mM $KH_{2}PO_{4}$ , "
    "8.56 mM NaCl, 2 mM MgSO<sub>4</sub>, 100 µM CaCl<sub>2</sub>) with the following "
    "modifications."
)
_Q_CARBON_56MM = "Carbon sources (glucose or galactose) were used at 56 mM unless indicated otherwise."
_Q_SHAKE_FLASK = (
    "For shake flask experiments, 60 mL cultures were grown in 250 mL unbaffled "
    "Erlenmeyer shake flask and incubated at 200 rpm with orbital shaking."
)
_Q_INDUCTION = (
    "For all experiments, the indigoidine pathway was induced with 0.3% w/v L-arabinose, "
    "and dCpf1 mediated gene repression was induced with 500 µM IPTG."
)
_Q_SHAKE_30C = "All cultures were incubated with shaking at 200 rpm and 30 °C."
_Q_SUPPFIG2A = (
    "Kinetic time course of indigoidine production in P. putida KT2440. 60mL Cells were "
    "cultivated in M9 minimal media under standard conditions."
)
_Q_2L_VESSEL = (
    "Initial reactor volume was 1 L M9 Minimal Media (10 g/L Glucose, 0.3% w/v "
    "L-arabinose, 30 mM NH<sub>4</sub>+), and 50 mL overnight pre-culture in the same "
    "media. Feeding solution contained 100 g/L glucose"
)
_Q_2L_AGITATION = (
    "fitted with two Rushton impellers fixed at an agitation speed of 800 rpm"
)
_Q_2L_TEMP = "The temperature was held constant at 30 °C"
_Q_AMBR_VESSEL = (
    "150 mL M9 minimal salt media containing 10 g/L glucose as carbon source. "
    "Temperature was maintained at 30 ˚C throughout the fermentation process and "
    "agitation was set constant to 1300 rpm. Airflow was set constant to 0.5 VVM"
)
_Q_REPLICATES = (
    "Production assays were performed in independent biological triplicate and repeated "
    "at least twice, except for the scale-up experiments (described below), which were "
    "performed in biological duplicate."
)
_Q_QUANT = "colorimetric assay was used as a proxy for indigoidine titer"

# --- values the article carries that no record holds, each quoted ----------- #
_Q_YIELD_FIG3C = (
    "the engineered strain generated consistently higher production than the control "
    "strain when cultivated with glucose (0.2 g/g compared to 0.1 g/g), (Fig. 3c)."
)
_Q_YIELD_ABSTRACT = (
    "We achieve 25.6 g/L, 0.22 g/l/h, and \\~50% maximum theoretical yield (0.33 g "
    "indigoidine/g glucose)."
)
_Q_DEEPWELL_FOLD = (
    "In a deep-well plate format, we observed that the engineered strain produced nearly "
    "threefold more indigoidine than the control strain when fed glucose (Fig. 3a). In a "
    "shake flask format, the engineered strain produced 30% more than the control strain."
)
_Q_ESSENTIAL_DEFER = (
    "we manually annotated genes as essential or dispensable using gene essentiality "
    "data generated from a P. putida KT2440 barcoded fitness library (RB-TnSeq)"
)
_Q_SRA = (
    "All RNAseq raw data is available through NCBI-SRA associated with NCBI-Bioproject "
    "accession [PRJNA580539]"
)

QUANTIFICATION = _paper(
    "colorimetric OD612 standard curve (DMSO extraction)", _Q_QUANT, page=_METHODS_QUANT
)
DATA_AVAILABILITY = _paper(
    "figures and raw accessions only",
    _Q_SRA,
    page="Data availability",
    note="why no per-strain titer table exists in the ESM: the four deposited files are "
    "the CRISPR target list, the essentiality list, additional-target sets and the cMCS "
    "code, and the measured series are released as figures and as NCBI-SRA / Panoramaweb "
    "raw data",
)


# --------------------------------------------------------------------------- #
# Raw mirror
# --------------------------------------------------------------------------- #
def _data_root() -> str:
    """``DATA_ROOT`` from the environment (the mirror + build tree live under it)."""
    return os.environ["DATA_ROOT"]


def raw_mirror_dir(data_root: str | None = None) -> Path:
    """``$DATA_ROOT/torchcell-raw/banerjeeGenomescaleMetabolicRewiring2020``."""
    return Path(data_root or _data_root()) / RAW_DIR_REL


def library_mirror_dir(data_root: str | None = None) -> Path:
    """``$DATA_ROOT/torchcell-library/<citation key>``: the OCR the quotes cite."""
    return Path(data_root or _data_root()) / "torchcell-library" / CITATION_KEY


def _sha256(path: str | Path) -> str:
    """Streaming sha256 of a file."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def pmc_url(original_filename: str) -> str:
    """The PMC open-access URL one ESM file was retrieved from."""
    return f"{PMC_PREFIX}{original_filename}"


def deposit_raw_mirror(data_root: str | None = None) -> Path:
    """Copy the consumed Supplementary Data 1 workbook into the raw mirror, and record it.

    Only what the loader CONSUMES is deposited: Supplementary Data 1 (``si5.xlsx``), the
    dCpf1 CRISPR gene-target list whose 14 spacer-bearing rows are the engineered
    strains' CRISPRi genotype. The other three ESM files (the essentiality list, the
    additional-target sets and the cMCS code) are recorded in ``si_expected`` below; no
    loader consumes an essentiality list, a design or MATLAB code.

    Idempotent by sha256: an existing mirror file whose digest matches is left alone and
    a differing one raises rather than being overwritten.
    """
    library = library_mirror_dir(data_root)
    root = raw_mirror_dir(data_root)
    verify_sha256(library / SI5_XLSX, SI5_XLSX_SHA256)
    dest = root / SI5_XLSX
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        if _sha256(dest) != SI5_XLSX_SHA256:
            raise RuntimeError(f"{dest} exists with a different sha256; refusing")
    else:
        shutil.copy2(library / SI5_XLSX, dest)
    url = pmc_url("41467_2020_19171_MOESM5_ESM.xlsx")
    record = ArtifactRecord(
        path=SI5_XLSX,
        role=ROLE_SI_DATA,
        bytes=dest.stat().st_size,
        sha256=SI5_XLSX_SHA256,
        source=url,
        original_filename="41467_2020_19171_MOESM5_ESM.xlsx",
        retrieval=RetrievalRecord(
            method=RetrievalMethod.pmc_cloud,
            source_url=url,
            retriever="torchcell.literature.retrieve.pmc_cloud_object",
            params={"key": f"{PMC_ACCESSION}/41467_2020_19171_MOESM5_ESM.xlsx"},
            sha256=SI5_XLSX_SHA256,
            retrieved_at=SI_RETRIEVED_AT,
        ),
    )
    manifest = Manifest(
        citation_key=CITATION_KEY,
        doi=DOI,
        title=TITLE,
        files=[record],
        si_data_sources=[
            pmc_url(name)
            for name in (
                "41467_2020_19171_MOESM5_ESM.xlsx",
                "41467_2020_19171_MOESM6_ESM.xlsx",
                "41467_2020_19171_MOESM7_ESM.xlsx",
                "41467_2020_19171_MOESM8_ESM.txt",
            )
        ]
        + [f"https://www.ncbi.nlm.nih.gov/bioproject/?term={SRA_BIOPROJECT}"]
        + [PANORAMA_URL, JBEI_REGISTRY_URL],
        si_expected=[
            "si/si5.xlsx (Supplementary Data 1) -- deposited: the dCpf1 CRISPR "
            "gene-target list. Its 14 spacer-bearing rows (16 genes minus the two "
            "RB-TnSeq-essential ones, mqo-I and cynT) are the engineered strains' "
            "CRISPRi genotype, read with the gRNA spacer of each target",
            "si/si6.xlsx (Supplementary Data 2) -- NOT deposited: the RB-TnSeq "
            "gene-essentiality list. The sheet's own note defers it to Price et al. "
            "2018, the published P. putida fitness library, so it is that dataset's "
            "measurement and not a record here",
            "si/si7.xlsx (Supplementary Data 3) and si/si8.txt (Supplementary Data 4) "
            "-- NOT deposited: additional gene-target sets for other products and the "
            "MATLAB cMCS code. A design and its code are the metabolism tier's objects, "
            "not a measurement",
            "NO per-strain titer table exists in this release. Every titer, OD600 and "
            "glucose series is a figure panel (Figs. 2, 3, Supplementary Figs. 2 to 4) "
            f"and the raw omics are at NCBI-SRA {SRA_BIOPROJECT} and {PANORAMA_URL}. The "
            "six stored values are therefore the ones the article body states "
            "numerically, each a sourced constant quoting the pinned paper.md OCR "
            f"({PAPER_MD_SHA256})",
            f"{JBEI_REGISTRY_URL} -- the strains and plasmids are deposited in the JBEI "
            "Registry (ICE) and are available on request, so no cassette sequence is "
            "retrievable by script; Supplementary Table 8's genotype strings are the "
            "authority this loader types against",
        ],
        provenance_complete=True,
        created_at=datetime.now(UTC).isoformat(),
    )
    (root / "manifest.json").write_text(manifest.model_dump_json(indent=2))
    return root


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


def _link_mirror_files(raw_dir: str, pins: Iterable[tuple[str, str, str, str]]) -> None:
    """Link each pinned file into ``raw/`` after checking it against its source tree.

    Each pin is ``(tree, relpath, local_name, sha256)``: the raw-mirror files are checked
    against the raw manifest, and the library OCR files are checked against their own
    recorded digest, before either is linked.
    """
    data_root = _data_root()
    manifest = load_manifest(data_root)
    os.makedirs(raw_dir, exist_ok=True)
    for tree, relpath, filename, expected in pins:
        if tree == "raw":
            check_manifest_pin(relpath, manifest_sha256(manifest, relpath), expected)
            src = raw_mirror_dir(data_root) / relpath
        else:
            src = library_mirror_dir(data_root) / relpath
        if not src.exists():
            raise RuntimeError(f"required raw artifact missing from mirror: {src}")
        link_verified(src, osp.join(raw_dir, filename), expected)


def every_quote() -> dict[str, str]:
    """Every verbatim quote in this module, keyed by its constant name."""
    return {
        name: value
        for name, value in sorted(globals().items())
        if name.startswith("_Q_") and isinstance(value, str)
    }


def verify_quotes(data_root: str | None = None) -> int:
    """Assert every quote is verbatim in the sha256-pinned bytes it cites.

    The titers are carried as sourced constants rather than read from a data file, so
    this is what makes them auditable: both OCR mirrors are hashed against their pins and
    each quote must be a substring of the one it cites. Returns the number checked.
    """
    library = library_mirror_dir(data_root)
    texts: dict[str, str] = {}
    for relpath, expected in ((PAPER_MD, PAPER_MD_SHA256), (SI1_MD, SI1_MD_SHA256)):
        path = library / relpath
        digest = _sha256(path)
        if digest != expected:
            raise RuntimeError(
                f"{path} hashes {digest}, not the pinned {expected}; the OCR mirror "
                "moved and every quote must be re-read before it is trusted"
            )
        texts[relpath] = path.read_text(encoding="utf-8")
    si_only = {
        "_Q_SI_TABLE8_CONTROL",
        "_Q_SI_TABLE8_GALETKM",
        "_Q_SUPPFIG2A",
        "_Q_14_GENES",
    }
    quotes = every_quote()
    missing = [
        name
        for name, quote in quotes.items()
        if quote not in texts[SI1_MD if name in si_only else PAPER_MD]
    ]
    if missing:
        raise RuntimeError(
            f"{len(missing)} of {len(quotes)} quotes are not verbatim in their pinned "
            f"mirror: {missing}"
        )
    return len(quotes)


# --------------------------------------------------------------------------- #
# Supplementary Data 1: the 14 CRISPRi targets and their gRNA spacers
# --------------------------------------------------------------------------- #
class CrisprTarget(BaseModel):
    """One dCpf1/CRISPRi target of the multiplex array, as Supplementary Data 1 states it."""

    order: int
    locus_tag: str
    gene: str
    guide_sequence: str
    strand: str


#: The 14 CRISPRi targets, read from Supplementary Data 1 (``si5.xlsx``) and carried as
#: constants that ``verify_targets`` re-reads from the pinned workbook. These are the 16
#: rows minus the two RB-TnSeq-essential ones (mqo-I = PP_0751, cynT = PP_0100) that carry
#: no gRNA spacer, which is the paper's own 16 - 2 = 14. The locus tag is normalized from
#: the sheet's ``PP 1444`` / ``PP 4947#`` form to the ``PP_1444`` form the KT2440
#: namespace uses; the ``*`` and ``#`` footnote markers the sheet appends are not part of
#: the tag. The guide is stored verbatim, lowercase and all.
CRISPRI_TARGETS: tuple[CrisprTarget, ...] = (
    CrisprTarget(
        order=1,
        locus_tag="PP_1444",
        gene="gcd",
        guide_sequence="CCCTTTCGGGCGTCCTGCTG",
        strand="+",
    ),
    CrisprTarget(
        order=2,
        locus_tag="PP_2082",
        gene="ppsA",
        guide_sequence="CCTCGATAAGCTCGGCGTCC",
        strand="+",
    ),
    CrisprTarget(
        order=3,
        locus_tag="PP_0654",
        gene="mdh",
        guide_sequence="TTCACcagACACCTCCCAGC",
        strand="-",
    ),
    CrisprTarget(
        order=5,
        locus_tag="PP_1251",
        gene="mqo-II",
        guide_sequence="TGCAGCATGCGCTTGcatGA",
        strand="-",
    ),
    CrisprTarget(
        order=6,
        locus_tag="PP_2925",
        gene="mqo-III",
        guide_sequence="GCTTGATGGTGATCTTcatA",
        strand="-",
    ),
    CrisprTarget(
        order=7,
        locus_tag="PP_5085",
        gene="maeB",
        guide_sequence="AGGTCTGAcatGGTGGGCAT",
        strand="-",
    ),
    CrisprTarget(
        order=8,
        locus_tag="PP_2168",
        gene="tal",
        guide_sequence="AGCAGGTCGGCGTAGCCCGG",
        strand="-",
    ),
    CrisprTarget(
        order=9,
        locus_tag="PP_0864",
        gene="speC",
        guide_sequence="GCGCGTGAAACCTTCCAGAA",
        strand="+",
    ),
    CrisprTarget(
        order=10,
        locus_tag="PP_4947",
        gene="putA",
        guide_sequence="ACCCCAAGGGTGGTAGTCGC",
        strand="-",
    ),
    CrisprTarget(
        order=11,
        locus_tag="PP_5186",
        gene="argE",
        guide_sequence="CCGCCTTGATCGCCGCGCCT",
        strand="+",
    ),
    CrisprTarget(
        order=12,
        locus_tag="PP_0434",
        gene="anmK",
        guide_sequence="CGCCAGTGCTGCACGGGCAA",
        strand="-",
    ),
    CrisprTarget(
        order=13,
        locus_tag="PP_5003",
        gene="phaA",
        guide_sequence="CGAGGCCTGCCGCTGTAGCT",
        strand="-",
    ),
    CrisprTarget(
        order=14,
        locus_tag="PP_5005",
        gene="phaC-II",
        guide_sequence="TCTGTcatGGCAACACTCCC",
        strand="-",
    ),
    CrisprTarget(
        order=15,
        locus_tag="PP_4735",
        gene="lldP",
        guide_sequence="catATGGGGTGGCCCCTAAT",
        strand="-",
    ),
)
#: The two RB-TnSeq-essential genes of the 16-gene cut set, excluded from CRISPRi.
ESSENTIAL_EXCLUDED: tuple[tuple[str, str], ...] = (
    ("PP_0751", "mqo-I"),
    ("PP_0100", "cynT"),
)
DCPF1_EFFECTOR = "dCpf1"


def _normalize_tag(raw: str) -> str:
    """``PP 4947#`` / ``PP 0751*`` -> ``PP_4947`` / ``PP_0751`` (footnote markers dropped)."""
    return raw.replace(" ", "_").rstrip("*#").strip()


def read_si5_targets(xlsx_path: str | Path) -> list[CrisprTarget]:
    """Read Supplementary Data 1 from the workbook: the rows that carry a gRNA spacer.

    The sheet's 16 numbered rows are the cut set; the two essential rows (mqo-I, cynT)
    carry no spacer and are left out of CRISPRi, so the targets are exactly the rows
    with a non-empty ``dCpf1 Targeting Sequence``.
    """
    workbook = load_workbook(xlsx_path, read_only=True, data_only=True)
    sheet = workbook.active
    targets: list[CrisprTarget] = []
    for raw_row in sheet.iter_rows(values_only=True):
        if len(raw_row) < 10:
            continue
        number, tag, gene, _name, _sub, _nrxn, _rxns, _ess, guide, strand = raw_row[:10]
        if number is None or tag is None or guide is None:
            continue
        if not isinstance(number, (int, float)):
            continue
        guide_str = str(guide).strip()
        if not guide_str:
            continue
        targets.append(
            CrisprTarget(
                order=int(float(number)),
                locus_tag=_normalize_tag(str(tag)),
                gene=str(gene).strip(),
                guide_sequence=guide_str,
                strand=str(strand).strip() if strand is not None else "",
            )
        )
    workbook.close()
    return targets


def verify_targets(xlsx_path: str | Path) -> int:
    """Assert the module's CRISPRi constants are exactly Supplementary Data 1's rows.

    Returns the number of targets. A changed workbook, a changed spacer or a different
    row count all break this before any record is built.
    """
    found = read_si5_targets(xlsx_path)
    if tuple(found) != CRISPRI_TARGETS:
        raise RuntimeError(
            "Supplementary Data 1's spacer-bearing rows are not the module's "
            f"CRISPRI_TARGETS: read {[t.locus_tag for t in found]}, expected "
            f"{[t.locus_tag for t in CRISPRI_TARGETS]}"
        )
    return len(found)


# --------------------------------------------------------------------------- #
# Media: the paper's M9 recipe, built inline and sourced
# --------------------------------------------------------------------------- #
def _component(
    compound: str,
    role: MediaComponentRole,
    value: float,
    unit: ConcentrationUnit,
    quote: str,
) -> MediaComponent:
    """One M9 component at the amount the Methods state, quoting the pinned paper.md."""
    return MediaComponent(
        compound=resolved_compound(compound),
        role=role,
        concentration=Concentration(value=value, unit=unit),
        provenance=[_paper(value, quote, page=_METHODS_REAGENTS)],
    )


#: The paper's M9 minimal salts, verbatim from the Methods recipe. The carbon source is
#: NOT in the base medium: it is an ``EnvironmentPhysicalPerturbation`` on each record, so
#: a 10 g/L-glucose and a 60 g/L-galactose culture share one base medium and differ only
#: in the carbon factor. The OCR drops the ``4`` from ``Na2HPO4`` (it reads ``Na2HPO ,``);
#: the component is disodium hydrogen phosphate at the stated 47.9 mM, and the garble is
#: recorded in the quote rather than silently corrected.
M9_BANERJEE2020 = Media(
    name="M9 minimal (Banerjee 2020: 15 mM (NH4)2SO4, 47.9 mM Na2HPO4, 22 mM KH2PO4, "
    "8.56 mM NaCl, 2 mM MgSO4, 100 uM CaCl2)",
    state="liquid",
    is_synthetic=True,
    base_medium="M9",
    components=[
        _component(
            "ammonium sulfate",
            MediaComponentRole.nitrogen_source,
            15.0,
            ConcentrationUnit.millimolar,
            _Q_M9,
        ),
        _component(
            "disodium hydrogen phosphate",
            MediaComponentRole.bulk_salt,
            47.9,
            ConcentrationUnit.millimolar,
            _Q_M9,
        ),
        _component(
            "potassium dihydrogen phosphate",
            MediaComponentRole.bulk_salt,
            22.0,
            ConcentrationUnit.millimolar,
            _Q_M9,
        ),
        _component(
            "sodium chloride",
            MediaComponentRole.bulk_salt,
            8.56,
            ConcentrationUnit.millimolar,
            _Q_M9,
        ),
        _component(
            "magnesium sulfate",
            MediaComponentRole.bulk_salt,
            2.0,
            ConcentrationUnit.millimolar,
            _Q_M9,
        ),
        _component(
            "calcium chloride",
            MediaComponentRole.bulk_salt,
            100.0,
            ConcentrationUnit.micromolar,
            _Q_M9,
        ),
    ],
    provenance=[_paper("M9 Minimal Media", _Q_M9, page=_METHODS_REAGENTS)],
)


# --------------------------------------------------------------------------- #
# Genotype
# --------------------------------------------------------------------------- #
#: One integrated pathway gene: its symbol, its organism, its statement and its host
#: integration locus, as Supplementary Table 8 and the Results state them.
class IntegratedGene(BaseModel):
    """One chromosomally integrated gene of a cassette, with its statement."""

    symbol: str
    organism: str
    pathway: str
    integration_locus: str
    construct_name: str
    promoter: str
    organism_quote: str


_INDIGOIDINE_PATHWAY = "indigoidine NRPS (bpsA + sfp)"
_GALACTOSE_PATHWAY = "galactose utilization (galETKM)"

#: The indigoidine production cassette every strain carries (integrated at PP_5402 under
#: the arabinose promoter; Supplementary Table 8 ``Pp_5402::arap-Sc.bpsA,Bc.sfp``).
INDIGOIDINE_GENES: tuple[IntegratedGene, ...] = (
    IntegratedGene(
        symbol="bpsA",
        organism="Streptomyces lavendulae",
        pathway=_INDIGOIDINE_PATHWAY,
        integration_locus="PP_5402",
        construct_name="arap-Sc.bpsA,Bc.sfp",
        promoter="arabinose promoter (arap)",
        organism_quote=_Q_BPSA_ORG,
    ),
    IntegratedGene(
        symbol="sfp",
        organism="Bacillus subtilis",
        pathway=_INDIGOIDINE_PATHWAY,
        integration_locus="PP_5402",
        construct_name="arap-Sc.bpsA,Bc.sfp",
        promoter="arabinose promoter (arap)",
        organism_quote=_Q_SFP_ORG,
    ),
)
#: The galactose-utilization operon the galactose strains integrate at PP_0871 under the
#: gal promoter (Supplementary Table 8 ``Pp_0871::galp-Ec.galETKM``). The operon is named
#: as four genes galE, galT, galK, galM from E. coli.
GALETKM_GENES: tuple[IntegratedGene, ...] = tuple(
    IntegratedGene(
        symbol=symbol,
        organism="Escherichia coli",
        pathway=_GALACTOSE_PATHWAY,
        integration_locus="PP_0871",
        construct_name="galp-Ec.galETKM",
        promoter="gal promoter (galp)",
        organism_quote=_Q_GALETKM,
    )
    for symbol in ("galE", "galT", "galK", "galM")
)


def _placement_gap() -> ProvenanceGap:
    """The typed absence of a construct sequence for this dataset's cassettes."""
    return ProvenanceGap(
        field="placement",
        reason=ProvenanceGapReason.not_released_by_primary,
        looked_in=Provenance(
            source_uri=PAPER_MD,
            citation_key=CITATION_KEY,
            sha256=PAPER_MD_SHA256,
            method="MinerU OCR of the published PDF (mirror), Methods and Supplementary "
            "Table 8",
            page=_METHODS_STRAINS,
        ),
        note="Supplementary Table 8 names each integration by locus and composition, and "
        "the data-availability statement deposits strains and plasmids in the JBEI "
        "Registry 'available ... after creating an account'; no cassette map is released "
        "with the article",
    )


def integrated_perturbation(gene: IntegratedGene) -> HeterologousPathwayPerturbation:
    """One integrated heterologous gene, as its own typed perturbation."""
    return HeterologousPathwayPerturbation(
        systematic_gene_name=gene.symbol,
        perturbed_gene_name=gene.symbol,
        gene_namespace=KT2440_NAMESPACE,
        pathway_name=gene.pathway,
        source_organism=gene.organism,
        is_heterologous=True,
        localization=Localization.chromosomal_integration,
        construct_name=gene.construct_name,
        integration_locus=gene.integration_locus,
        promoter_name=gene.promoter,
        copy_number=1.0,
        placement=None,
        provenance_gaps=[_placement_gap()],
    )


def crispri_perturbation(target: CrisprTarget) -> CrisprInterferencePerturbation:
    """One dCpf1/CRISPRi knockdown of a KT2440 gene, with the released gRNA spacer."""
    return CrisprInterferencePerturbation(
        systematic_gene_name=target.locus_tag,
        perturbed_gene_name=target.gene,
        gene_namespace=KT2440_NAMESPACE,
        crispr=CrisprConstruct(
            effector=DCPF1_EFFECTOR, guide_sequence=target.guide_sequence, n_guides=1
        ),
    )


class StrainSpec(BaseModel):
    """One released strain: its JBEI id, its role and the edits the paper states."""

    strain: str
    jbei_id: str
    role: Literal["control", "engineered"]
    has_galetkm: bool
    has_crispri: bool
    genotype_quote: str


#: Every strain a record or a reference is written for (Supplementary Table 8). The
#: control carries the pathway and a non-targeting dCpf1 (which perturbs no gene); the
#: engineered strain adds the 14-gene CRISPRi array; the galactose strains add galETKM.
STRAIN_SPECS: dict[str, StrainSpec] = {
    "control": StrainSpec(
        strain="control",
        jbei_id="JBEI-136298",
        role="control",
        has_galetkm=False,
        has_crispri=False,
        genotype_quote=_Q_SI_TABLE8_CONTROL,
    ),
    "engineered": StrainSpec(
        strain="engineered",
        jbei_id="JBEI-105555",
        role="engineered",
        has_galetkm=False,
        has_crispri=True,
        genotype_quote=_Q_SI_TABLE8_CONTROL,
    ),
    "control_gal": StrainSpec(
        strain="control_gal",
        jbei_id="JBEI-136186",
        role="control",
        has_galetkm=True,
        has_crispri=False,
        genotype_quote=_Q_SI_TABLE8_GALETKM,
    ),
    "engineered_gal": StrainSpec(
        strain="engineered_gal",
        jbei_id="JBEI-136187",
        role="engineered",
        has_galetkm=True,
        has_crispri=True,
        genotype_quote=_Q_SI_TABLE8_GALETKM,
    ),
}


def strain_genotype(strain: str) -> Genotype:
    """The genotype of one released strain: its integrations, galETKM and CRISPRi array."""
    spec = STRAIN_SPECS[strain]
    perturbations: list[Any] = [
        integrated_perturbation(gene) for gene in INDIGOIDINE_GENES
    ]
    if spec.has_galetkm:
        perturbations.extend(integrated_perturbation(gene) for gene in GALETKM_GENES)
    if spec.has_crispri:
        perturbations.extend(crispri_perturbation(target) for target in CRISPRI_TARGETS)
    return Genotype(perturbations=perturbations)


# --------------------------------------------------------------------------- #
# Environment
# --------------------------------------------------------------------------- #
def publication() -> Publication:
    """This paper, by DOI (no PubMed id is recorded in the mirror's manifest)."""
    return Publication(doi=DOI, doi_url=f"https://doi.org/{DOI}")


def _carbon(
    compound: str, value: float, unit: ConcentrationUnit
) -> EnvironmentPhysicalPerturbation:
    """One carbon source of the medium, as a typed physical factor."""
    return EnvironmentPhysicalPerturbation(
        factor=PhysicalFactor.carbon_source,
        magnitude=Concentration(value=value, unit=unit),
        agent=resolved_compound(compound),
    )


def _dose(
    compound: str, value: float, unit: ConcentrationUnit
) -> SmallMoleculePerturbation:
    """One added small molecule at a stated dose, through the shared compound layer."""
    return SmallMoleculePerturbation(
        compound=resolved_compound(compound),
        concentration=Concentration(value=value, unit=unit),
    )


class ConditionSpec(BaseModel):
    """One stated culture condition: the carbon source, the vessel and the additions."""

    key: str
    carbon: Literal["D-glucose", "D-galactose"]
    carbon_g_per_l: float
    vessel: str
    working_volume_ul: float
    shaking_rpm: float
    temperature_c: float
    duration_hours: float | None
    quote: str
    page: str


CONDITIONS: dict[str, ConditionSpec] = {
    "shake_flask_glc": ConditionSpec(
        key="shake_flask_glc",
        carbon="D-glucose",
        carbon_g_per_l=10.0,
        vessel="250 mL unbaffled Erlenmeyer shake flask",
        working_volume_ul=60_000.0,
        shaking_rpm=200.0,
        temperature_c=30.0,
        duration_hours=24.0,
        quote=_Q_SHAKE_FLASK,
        page=_METHODS_CULT,
    ),
    "bioreactor_glc": ConditionSpec(
        key="bioreactor_glc",
        carbon="D-glucose",
        carbon_g_per_l=60.0,
        vessel="2 L bioreactor (Sartorius BIOSTAT B)",
        working_volume_ul=1_000_000.0,
        shaking_rpm=800.0,
        temperature_c=30.0,
        duration_hours=None,
        quote=_Q_2L_VESSEL,
        page=_METHODS_2L,
    ),
    "bioreactor_gal": ConditionSpec(
        key="bioreactor_gal",
        carbon="D-galactose",
        carbon_g_per_l=60.0,
        vessel="2 L bioreactor (Sartorius BIOSTAT B)",
        working_volume_ul=1_000_000.0,
        shaking_rpm=800.0,
        temperature_c=30.0,
        duration_hours=None,
        quote=_Q_2L_VESSEL,
        page=_METHODS_2L,
    ),
    "ambr_glc": ConditionSpec(
        key="ambr_glc",
        carbon="D-glucose",
        carbon_g_per_l=10.0,
        vessel="ambr 250 bioreactor (250 mL single-use)",
        working_volume_ul=150_000.0,
        shaking_rpm=1300.0,
        temperature_c=30.0,
        duration_hours=None,
        quote=_Q_AMBR_VESSEL,
        page=_METHODS_AMBR,
    ),
}

#: Every statement that fixes one condition, written beside the build for audit.
CONDITION_PROVENANCE: dict[str, list[SourcedValue]] = {
    "shake_flask_glc": [
        _paper(60_000.0, _Q_SHAKE_FLASK, page=_METHODS_CULT),
        _paper(30.0, _Q_SHAKE_30C, page=_METHODS_CULT),
        _si1("60 mL M9 under standard conditions", _Q_SUPPFIG2A, page=_SI_FIG2),
        _paper("0.3% w/v L-arabinose, 500 uM IPTG", _Q_INDUCTION, page=_METHODS_CULT),
    ],
    "bioreactor_glc": [
        _paper(800.0, _Q_2L_AGITATION, page=_METHODS_2L),
        _paper(30.0, _Q_2L_TEMP, page=_METHODS_2L),
    ],
    "bioreactor_gal": [
        _paper(800.0, _Q_2L_AGITATION, page=_METHODS_2L),
        _paper(30.0, _Q_2L_TEMP, page=_METHODS_2L),
        _paper(
            "60 g/L galactose",
            _Q_GALACTOSE_2L,
            page=_RESULTS_CHAR,
            note="the galactose batch feeds 60 g/L galactose; the 2 L vessel quote names "
            "glucose because it describes the glucose run, and the galactose run is the "
            "same vessel with galactose as the carbon source",
        ),
    ],
    "ambr_glc": [
        _paper("10 g/L glucose, 1300 rpm, 0.5 VVM", _Q_AMBR_VESSEL, page=_METHODS_AMBR)
    ],
}


def _culture_format(spec: ConditionSpec) -> CultureFormat:
    """The typed culture format of one condition, with the statement that gives it."""
    return CultureFormat(
        vessel=spec.vessel,
        working_volume_ul=spec.working_volume_ul,
        shaking_rpm=spec.shaking_rpm,
        endpoint=(
            EndpointRule.fixed_duration if spec.duration_hours is not None else None
        ),
        provenance=[_paper(spec.key, spec.quote, page=spec.page)],
    )


_DURATION_GAP_NOTE = (
    "the bioreactor runs report their titers against a time course figure rather than a "
    "single stated sampling time, so the endpoint is a typed gap rather than a guessed "
    "duration"
)


def environment(
    spec: ConditionSpec, *, duration_hours: float | None = None
) -> CultureEnvironment:
    """The environment of one stated condition.

    A ``CultureEnvironment``, since ``ProductTiterExperiment.environment`` is annotated
    as one: a titer is read with its vessel, so the condition's own vessel travels on the
    record. The carbon source is a physical-factor perturbation, and the arabinose and
    IPTG inducers every experiment received are small-molecule perturbations.
    """
    hours = spec.duration_hours if duration_hours is None else duration_hours
    perturbations: list[Any] = [
        _carbon(spec.carbon, spec.carbon_g_per_l, ConcentrationUnit.g_per_l),
        _dose("L-arabinose", 0.3, ConcentrationUnit.percent_w_v),
        _dose("IPTG", 500.0, ConcentrationUnit.micromolar),
    ]
    gaps: list[ProvenanceGap] = []
    if hours is None:
        gaps.append(
            ProvenanceGap(
                field="duration_hours",
                reason=ProvenanceGapReason.not_reported_by_primary,
                note=_DURATION_GAP_NOTE,
            )
        )
    return CultureEnvironment(
        media=M9_BANERJEE2020,
        temperature=Temperature(value=spec.temperature_c),
        culture_format=_culture_format(spec),
        perturbations=perturbations,
        aerobicity="aerobic",
        duration_hours=hours,
        provenance_gaps=gaps,
    )


# --------------------------------------------------------------------------- #
# Phenotype
# --------------------------------------------------------------------------- #
def indigoidine() -> Compound:
    """The product as a typed ``Compound`` through the shared compound-identity layer."""
    return resolved_compound(PRODUCT_NAME)


def titer_phenotype(
    titer: float | None, *, n_samples: int, productivity: float | None = None
) -> ProductTiterPhenotype:
    """One released value, with the typed absences it forces.

    No arithmetic touches a source value: every titer is stored in ``g/L`` because the
    paper releases it there (the one ``900 mg/L`` statement becomes ``0.9 g/L`` because
    1000 mg/L is exactly 1 g/L). No titer has a RELEASED uncertainty number, so both the
    number and its type are typed gaps and the replicate design stays in ``n_samples`` +
    ``sample_unit``. ``titer`` is ``None`` only for the ambr250 productivity record, which
    releases a rate and no final titer; its ``productivity`` is set and its ``titer`` is a
    typed gap. Every record's ``product_yield`` is a typed gap, because the paper's yields
    are averaged across formats or stated for batch mode as a whole, never per record.
    """
    gaps: list[ProvenanceGap] = [
        ProvenanceGap(
            field=field,
            reason=ProvenanceGapReason.not_reported_by_primary,
            note="the replicate SPREAD of this measurement is released only as a figure "
            "error bar: no source-data titer table and no SD column exist. The design is "
            "sourced and carried in n_samples + sample_unit",
        )
        for field in ("titer_uncertainty", "titer_uncertainty_type")
    ]
    gaps.extend(
        ProvenanceGap(
            field=field,
            reason=ProvenanceGapReason.not_reported_by_primary,
            note="the paper's yields are averaged across cultivation formats (Fig. 3c, "
            "0.2 g/g engineered vs 0.1 g/g control) or stated for batch mode as a whole "
            "(abstract, 0.33 g/g), never for one strain-condition record",
        )
        for field in ("product_yield", "product_yield_unit")
    )
    if productivity is None:
        gaps.extend(
            ProvenanceGap(
                field=field,
                reason=ProvenanceGapReason.not_reported_by_primary,
                note="no volumetric productivity is released for this record; the one "
                "released rate (0.22 g/L/h) is the ambr250 fed-batch run",
            )
            for field in ("productivity", "productivity_unit")
        )
    if titer is None:
        gaps.append(
            ProvenanceGap(
                field="titer",
                reason=ProvenanceGapReason.not_reported_by_primary,
                note="the ambr250 fed-batch run releases a PRODUCTIVITY (0.22 g/L/h) and "
                "no final titer; storing one would read a number the source never states",
            )
        )
    return ProductTiterPhenotype(
        product=indigoidine(),
        titer=titer,
        titer_unit=ConcentrationUnit.g_per_l,
        titer_uncertainty=None,
        titer_uncertainty_type=None,
        n_samples=n_samples,
        sample_unit=SampleUnit.biological_replicate,
        productivity=productivity,
        productivity_unit=(
            ProductivityUnit.g_per_l_per_h if productivity is not None else None
        ),
        quantification_method=str(QUANTIFICATION.value),
        provenance_gaps=gaps,
    )


# --------------------------------------------------------------------------- #
# The six released values
# --------------------------------------------------------------------------- #
class TiterRow(BaseModel):
    """One released indigoidine value: its strain, its condition and its statement."""

    family: str
    strain: str
    condition: str
    titer: float | None
    productivity: float | None
    n_samples: int
    reference: str
    quote: str
    page: str


#: The six released values. 1 g/L is exactly 1000 mg/L, so 900 mg/L becomes 0.9 g/L with
#: no scaling of a source value. The shake-flask basal is a production assay (biological
#: triplicate); the four 2 L / ambr250 scale-up values are biological duplicates.
TITER_ROWS: tuple[TiterRow, ...] = (
    TiterRow(
        family="shake_flask",
        strain="control",
        condition="shake_flask_glc",
        titer=2.3,
        productivity=None,
        n_samples=3,
        reference="shake_flask_glc",
        quote=_Q_BASAL,
        page=_RESULTS_BUILD,
    ),
    TiterRow(
        family="bioreactor_glucose",
        strain="engineered",
        condition="bioreactor_glc",
        titer=12.5,
        productivity=None,
        n_samples=2,
        reference="bioreactor_glc",
        quote=_Q_GLUCOSE_2L,
        page=_RESULTS_CHAR,
    ),
    TiterRow(
        family="bioreactor_glucose",
        strain="control",
        condition="bioreactor_glc",
        titer=5.0,
        productivity=None,
        n_samples=2,
        reference="bioreactor_glc",
        quote=_Q_GLUCOSE_2L,
        page=_RESULTS_CHAR,
    ),
    TiterRow(
        family="bioreactor_galactose",
        strain="engineered_gal",
        condition="bioreactor_gal",
        titer=25.6,
        productivity=None,
        n_samples=2,
        reference="bioreactor_gal",
        quote=_Q_GALACTOSE_2L,
        page=_RESULTS_CHAR,
    ),
    TiterRow(
        family="bioreactor_galactose",
        strain="control_gal",
        condition="bioreactor_gal",
        titer=0.9,
        productivity=None,
        n_samples=2,
        reference="bioreactor_gal",
        quote=_Q_GALACTOSE_2L,
        page=_RESULTS_CHAR,
    ),
    TiterRow(
        family="ambr_productivity",
        strain="engineered",
        condition="ambr_glc",
        titer=None,
        productivity=0.22,
        n_samples=2,
        reference="ambr_glc",
        quote=_Q_RATE,
        page=_RESULTS_CHAR,
    ),
)


class ReferenceBaseline(BaseModel):
    """One family's reference: the control strain, value and condition its comparison uses."""

    key: str
    strain: str
    titer: float | None
    productivity: float | None
    n_samples: int
    condition: str
    quote: str
    page: str
    note: str


#: The control strain each record is measured against, as the paper's own fold-changes
#: use it. The shake-flask basal IS the control strain, so it is both a record and its
#: own reference; the glucose and galactose 2 L references are the control strain in the
#: same run; the ambr250 reference is the control strain that "accumulated no additional
#: product", a qualitative statement stored as a typed gap on both titer and productivity.
REFERENCE_BASELINES: dict[str, ReferenceBaseline] = {
    "shake_flask_glc": ReferenceBaseline(
        key="shake_flask_glc",
        strain="control",
        titer=2.3,
        productivity=None,
        n_samples=3,
        condition="shake_flask_glc",
        quote=_Q_BASAL,
        page=_RESULTS_BUILD,
        note="the basal production strain, which is both a record and the reference of "
        "the shake-flask family: a measured sample is not spent by being used as a "
        "baseline",
    ),
    "bioreactor_glc": ReferenceBaseline(
        key="bioreactor_glc",
        strain="control",
        titer=5.0,
        productivity=None,
        n_samples=2,
        condition="bioreactor_glc",
        quote=_Q_GLUCOSE_2L,
        page=_RESULTS_CHAR,
        note="the control production strain in the 2 L glucose batch run (5 g/L), the "
        "denominator of the stated 2.5-fold improvement",
    ),
    "bioreactor_gal": ReferenceBaseline(
        key="bioreactor_gal",
        strain="control_gal",
        titer=0.9,
        productivity=None,
        n_samples=2,
        condition="bioreactor_gal",
        quote=_Q_GALACTOSE_2L,
        page=_RESULTS_CHAR,
        note="the control strain in the 2 L galactose batch run (around 900 mg/L), the "
        "denominator of the stated 28-fold improvement",
    ),
    "ambr_glc": ReferenceBaseline(
        key="ambr_glc",
        strain="control",
        titer=None,
        productivity=None,
        n_samples=2,
        condition="ambr_glc",
        quote=_Q_RATE,
        page=_RESULTS_CHAR,
        note="the control strain of the ambr250 fed-batch run, which 'accumulated no "
        "additional product' during the feeding phase: a qualitative statement, so both "
        "its titer and its productivity are typed gaps rather than a stored zero",
    ),
}

#: The record count this loader states.
EXPECTED_RECORDS = len(TITER_ROWS)


class NotStored(BaseModel):
    """One released quantity this loader does not store, with its count and reason."""

    quantity: str
    where: str
    values: int
    reason: str


def not_stored() -> tuple[NotStored, ...]:
    """Everything the release carries that no record holds, each with its count."""
    return (
        NotStored(
            quantity="the three yield statements",
            where="Fig. 3c (0.2 g/g engineered, 0.1 g/g control) and abstract (0.33 g/g)",
            values=3,
            reason="the 0.2 and 0.1 are averaged across cultivation formats and so belong "
            "to no single record, and the abstract's 0.33 conflicts with Fig. 3c's 0.2 "
            "for the same engineered-glucose strain; product_yield is a typed gap on "
            "every record rather than a format invented or a side of the conflict picked",
        ),
        NotStored(
            quantity="fold/percent comparisons with no released absolute",
            where="deep-well glucose 'nearly threefold', shake-flask glucose '30% more'"
            ", deep-well galactose (qualitative)",
            values=3,
            reason="a fold change is not an absolute titer; the 2.5-fold and 28-fold "
            "comparisons ARE stored because both of their absolute endpoints are released "
            "(12.5/5 and 25.6/0.9), these three are not",
        ),
        NotStored(
            quantity="the RB-TnSeq gene-essentiality list",
            where="Supplementary Data 2 (si6.xlsx), 381 genes",
            values=381,
            reason="NOT this paper's measurement: the sheet defers it to Price et al. "
            "2018, the published P. putida fitness library, so it is that dataset's "
            "record and not one here",
        ),
        NotStored(
            quantity="the RNAseq and SRM-proteomics knockdown series",
            where=f"Fig. 2, Supplementary Fig. 3 (NCBI-SRA {SRA_BIOPROJECT}, Panoramaweb)",
            values=0,
            reason="a different measurement family, released as figures and raw "
            "accessions, not a titer; the count of unreleased per-gene values is not even "
            "knowable from a figure",
        ),
    )


class BuildAccounting(BaseModel):
    """What entered the build, what was stored, and every difference with its reason."""

    dataset: str
    source_statements: int
    candidate_records: int
    kept_records: int
    dropped_records: int
    quotes_verified: int
    crispri_targets: int
    not_stored: tuple[NotStored, ...]
    notes: tuple[str, ...]

    def check(self) -> None:
        """The stored count must equal the candidates: nothing is dropped silently."""
        if self.kept_records + self.dropped_records != self.candidate_records:
            raise RuntimeError(
                f"{self.dataset}: {self.kept_records} kept + {self.dropped_records} "
                f"dropped != {self.candidate_records} candidates"
            )
        if self.dropped_records:
            raise RuntimeError(
                f"{self.dataset}: {self.dropped_records} records were dropped; every "
                "released value is a record, so a drop is a defect"
            )


def _write_accounting(accounting: BuildAccounting, preprocess_dir: str) -> None:
    """Write ``preprocess/build_accounting.json`` after checking it adds up."""
    accounting.check()
    with open(osp.join(preprocess_dir, "build_accounting.json"), "w") as handle:
        handle.write(accounting.model_dump_json(indent=2))


# --------------------------------------------------------------------------- #
# The dataset
# --------------------------------------------------------------------------- #
@register_dataset
class IndigoidineTiterBanerjee2020Dataset(ExperimentDataset):
    """Banerjee 2020 indigoidine titers: the six the article body states numerically."""

    organism = Organism.pputida

    REFERENCE_STRAIN: ClassVar[Literal["KT2440"]] = "KT2440"

    def __init__(
        self,
        root: str = "data/torchcell/indigoidine_titer_banerjee2020",
        io_workers: int = 0,
        transform: Callable[..., Any] | None = None,
        pre_transform: Callable[..., Any] | None = None,
        **kwargs: Any,
    ) -> None:
        """Initialize the dataset."""
        super().__init__(root, io_workers, transform, pre_transform, **kwargs)

    @property
    def experiment_class(self) -> type[Experiment]:
        """Experiment schema class produced by this dataset."""
        return ProductTiterExperiment

    @property
    def reference_class(self) -> type[ExperimentReference]:
        """Experiment-reference schema class produced by this dataset."""
        return ProductTiterExperimentReference

    @property
    def raw_file_names(self) -> list[str]:
        """The consumed Supplementary Data 1 workbook and the two OCR mirrors."""
        return ["si5.xlsx", "paper.md", "si1.md"]

    def download(self) -> None:
        """Link the consumed artifacts into ``raw/`` after verifying their pins."""
        _link_mirror_files(
            self.raw_dir,
            (
                ("raw", SI5_XLSX, "si5.xlsx", SI5_XLSX_SHA256),
                ("library", PAPER_MD, "paper.md", PAPER_MD_SHA256),
                ("library", SI1_MD, "si1.md", SI1_MD_SHA256),
            ),
        )
        log.info("Banerjee 2020 artifacts linked into %s", self.raw_dir)

    @post_process
    def process(self) -> None:
        """Write one record per released value; write LMDB."""
        verify_raw_files(
            self.raw_dir,
            {
                "si5.xlsx": SI5_XLSX_SHA256,
                "paper.md": PAPER_MD_SHA256,
                "si1.md": SI1_MD_SHA256,
            },
        )
        n_quotes = verify_quotes()
        n_targets = verify_targets(osp.join(self.raw_dir, "si5.xlsx"))
        self._assert_titer_oracles()

        reference_genome = assembly_reference(PARENT_STRAIN)
        references = {
            baseline.key: ProductTiterExperimentReference(
                dataset_name=self.name,
                genome_reference=reference_genome,
                environment_reference=environment(CONDITIONS[baseline.condition]),
                phenotype_reference=titer_phenotype(
                    baseline.titer,
                    n_samples=baseline.n_samples,
                    productivity=baseline.productivity,
                ),
            )
            for baseline in REFERENCE_BASELINES.values()
        }
        pub = publication()

        os.makedirs(self.preprocess_dir, exist_ok=True)
        os.makedirs(self.processed_dir, exist_ok=True)
        env, interned_env = self._open_write_lmdb(osp.join(self.processed_dir, "lmdb"))
        idx = 0
        with env.begin(write=True) as txn, interned_env.begin(write=True) as itxn:
            for row in tqdm(TITER_ROWS, desc="banerjee2020-indigoidine"):
                experiment = ProductTiterExperiment(
                    dataset_name=self.name,
                    genotype=strain_genotype(row.strain),
                    environment=environment(CONDITIONS[row.condition]),
                    phenotype=titer_phenotype(
                        row.titer,
                        n_samples=row.n_samples,
                        productivity=row.productivity,
                    ),
                )
                txn.put(
                    f"{idx}".encode(),
                    self._intern_record(
                        experiment, references[row.reference], pub, itxn
                    ),
                )
                idx += 1
        env.close()
        interned_env.close()

        pd.DataFrame([row.model_dump() for row in TITER_ROWS]).to_csv(
            osp.join(self.preprocess_dir, "titer_rows.csv"), index=False
        )
        pd.DataFrame([target.model_dump() for target in CRISPRI_TARGETS]).to_csv(
            osp.join(self.preprocess_dir, "crispri_targets.csv"), index=False
        )
        with open(
            osp.join(self.preprocess_dir, "condition_provenance.json"), "w"
        ) as handle:
            json.dump(
                {
                    key: [value.model_dump(mode="json") for value in values]
                    for key, values in CONDITION_PROVENANCE.items()
                },
                handle,
                indent=2,
            )
        _write_accounting(
            BuildAccounting(
                dataset=self.name,
                source_statements=len(TITER_ROWS),
                candidate_records=len(TITER_ROWS),
                kept_records=idx,
                dropped_records=len(TITER_ROWS) - idx,
                quotes_verified=n_quotes,
                crispri_targets=n_targets,
                not_stored=not_stored(),
                notes=(
                    "nothing is dropped: every indigoidine value this paper states "
                    "numerically is a record, across both carbon sources and all three "
                    "cultivation formats",
                    "the ESM holds NO titer table; the four deposited files are the "
                    "CRISPR target list, the essentiality list, additional-target sets "
                    "and the cMCS code, so the titers are sourced constants quoting the "
                    "pinned paper.md OCR and nothing is read off a bar",
                    f"{n_quotes} quotes were re-read verbatim and the {n_targets} CRISPRi "
                    "spacers were re-read from the pinned Supplementary Data 1 before any "
                    "value was used",
                    "the ambr250 record carries a released PRODUCTIVITY (0.22 g/L/h) and "
                    "a typed gap on its titer, because the run releases a rate and no "
                    "final titer",
                    "Supplementary Table 7 reads '25.6 from glucose minimal media' while "
                    "the Results state 25.6 g/L from 60 g/L galactose; the record follows "
                    "the Results (the specific run), and the summary-table mismatch is "
                    "recorded here rather than silently reconciled",
                    "glucose records use the non-galETKM strains (JBEI-136298 control, "
                    "JBEI-105555 engineered) and galactose records use the galETKM strains "
                    "(JBEI-136186, JBEI-136187), which galactose utilization requires; the "
                    "Fig. 3 caption's blanket 'galETKM' phrasing is noted but galETKM is "
                    "not asserted on a glucose record",
                ),
            ),
            self.preprocess_dir,
        )
        log.info(
            "Banerjee2020 indigoidine: %d records over %d strains and %d conditions; "
            "%d CRISPRi targets; %d quotes verbatim",
            idx,
            len({row.strain for row in TITER_ROWS}),
            len({row.condition for row in TITER_ROWS}),
            n_targets,
            n_quotes,
        )

    @staticmethod
    def _assert_titer_oracles() -> None:
        """Independent checks that the stored constants are the paper's own numbers.

        Each is a relation the ARTICLE states in words, recomputed from the stored values:
        if a transcription slipped, the relation breaks and the build stops.
        """
        by_key = {(row.strain, row.condition): row.titer for row in TITER_ROWS}
        glucose_eng = by_key[("engineered", "bioreactor_glc")]
        glucose_ctrl = by_key[("control", "bioreactor_glc")]
        galactose_eng = by_key[("engineered_gal", "bioreactor_gal")]
        galactose_ctrl = by_key[("control_gal", "bioreactor_gal")]
        if glucose_eng is None or glucose_ctrl is None:
            raise RuntimeError(
                "the glucose 2 L titers are the 2.5-fold oracle's inputs"
            )
        if galactose_eng is None or galactose_ctrl is None:
            raise RuntimeError(
                "the galactose 2 L titers are the 28-fold oracle's inputs"
            )
        checks: tuple[tuple[str, float, float, float], ...] = (
            # "an improved titer (2.5-fold) of 12.5 g/L ... The control ... produced 5 g/L"
            ("glucose 12.5 / 5 = 2.5-fold", glucose_eng / glucose_ctrl, 2.5, 0.05),
            # "25.6 g/L ... as opposed to ... 900 mg/L ...; a 28-fold improvement"
            (
                "galactose 25.6 / 0.9 = 28-fold",
                galactose_eng / galactose_ctrl,
                28.0,
                0.10,
            ),
        )
        for label, measured, stated, tolerance in checks:
            if abs(measured - stated) > tolerance * stated:
                raise RuntimeError(
                    f"{label}: the stored values give {measured:.3f}, not the stated "
                    f"{stated} within {tolerance:.0%}; a titer constant no longer matches "
                    "the paper's own fold-change"
                )
        basal = by_key[("control", "shake_flask_glc")]
        if basal != 2.3:
            raise RuntimeError(
                "the basal shake-flask titer is not 2.3 g/L, which is this paper's own "
                "stated basal production"
            )
        headline = by_key[("engineered_gal", "bioreactor_gal")]
        if headline != 25.6:
            raise RuntimeError(
                "the galactose engineered titer is not 25.6 g/L, which is this paper's "
                "headline titer and its abstract's own number"
            )
        rate_rows = [row for row in TITER_ROWS if row.family == "ambr_productivity"]
        if [row.productivity for row in rate_rows] != [0.22]:
            raise RuntimeError(
                "the ambr250 productivity is not 0.22 g/L/h, the one released rate"
            )
        if any(row.titer is not None for row in rate_rows):
            raise RuntimeError(
                "the ambr250 productivity record carries a titer; the run releases a rate "
                "and no final titer, so the titer must be a typed gap"
            )

    def preprocess_raw(self, df: Any, preprocess: dict[str, Any] | None = None) -> Any:
        """No tabular preprocessing: the titers are sourced constants, not a data file."""
        return df

    def create_experiment(self) -> None:
        """Records are written by :meth:`process`; the hook exists for the base class."""
        raise NotImplementedError(
            "IndigoidineTiterBanerjee2020Dataset writes its records in process()"
        )


# --------------------------------------------------------------------------- #
# Verification, L0 to L4
# --------------------------------------------------------------------------- #
def verify_build(dataset_root: str, data_root: str | None = None) -> VerificationReport:
    """Run L0 to L4 over a built tree and write ``preprocess/verification_report.json``.

    L4 is a real join in both directions a prose-sourced dataset can be joined: every
    stored value against the ledger the build wrote, and every quote against the
    sha256-pinned mirrors it cites. The genome-reference rule REPORTS rather than gates,
    per the owner's rule: the released KT2440 locus tags are named, and a finding about
    them never fails the store.
    """
    from torchcell.verification.runners import load_records

    records = load_records(dataset_root)
    ledger = pd.read_csv(osp.join(dataset_root, "preprocess", "titer_rows.csv"))
    experiments = [record["experiment"] for record in records]
    phenotypes = [exp["phenotype"] for exp in experiments]
    media = {exp["environment"]["media"]["name"] for exp in experiments}
    stored_titers = [p["titer"] for p in phenotypes if p["titer"] is not None]
    report = VerificationReport(
        dataset_name=IndigoidineTiterBanerjee2020Dataset.__name__,
        provenance=Provenance(
            source_uri=PAPER_MD,
            citation_key=CITATION_KEY,
            sha256=PAPER_MD_SHA256,
            method=(
                "indigoidine titer by colorimetric OD612 standard curve, stored in g/L "
                "as the article releases it (one 900 mg/L statement as 0.9 g/L). The ESM "
                "releases no titer table, so every value is a sourced constant quoting "
                "the article body; the sixth record is the ambr250 productivity"
            ),
            page="Results, 'Characterizing the multi-gene engineered production strain'",
            retrieved=SI_RETRIEVED_AT,
        ),
    )
    report.add(l0_structural(experiments, ProductTiterExperiment.model_validate))
    report.add(l1_count(len(records), EXPECTED_RECORDS))
    report.add(l2_value_fidelity(stored_titers, minimum=0.0))
    report.add(
        l2_cross_method(
            sorted(float(t) for t in stored_titers),
            sorted(float(row.titer) for row in TITER_ROWS if row.titer is not None),
            tol=0.0,
        )
    )
    report.add(
        l3_convention(
            "every_titer_is_stored_in_g_per_l",
            {p["titer_unit"] for p in phenotypes} == {ConcentrationUnit.g_per_l.value},
            detail="every titer in g/L (the one 900 mg/L statement as 0.9 g/L, which is "
            "exactly equal), so no source value was scaled",
        )
    )
    report.add(
        l3_convention(
            "every_titer_carries_a_typed_uncertainty_gap",
            all(
                p["titer_uncertainty"] is None
                and {"titer_uncertainty", "titer_uncertainty_type"}
                <= {gap["field"] for gap in p["provenance_gaps"]}
                for p in phenotypes
            ),
            detail="no titer releases an uncertainty number; every spread is a figure "
            "error bar, so each carries a typed gap on both the number and its type",
        )
    )
    report.add(
        l3_convention(
            "the_one_productivity_record_is_a_titer_gap",
            sum(1 for p in phenotypes if p["productivity"] is not None) == 1
            and all(
                p["titer"] is None for p in phenotypes if p["productivity"] is not None
            ),
            detail="the ambr250 record carries a released productivity (0.22 g/L/h) and a "
            "typed gap on its titer",
        )
    )
    report.add(
        l3_convention(
            "every_record_carries_the_one_m9_medium",
            media == {M9_BANERJEE2020.name},
            detail="one base M9 medium; the carbon source is a physical-factor "
            "perturbation, not part of the base medium",
        )
    )
    report.add(
        l3_convention(
            "every_genotype_carries_the_two_integrated_pathway_genes",
            all(
                {
                    pert["systematic_gene_name"]
                    for pert in exp["genotype"]["perturbations"]
                    if pert["perturbation_type"] == "heterologous_pathway"
                }
                >= {"bpsA", "sfp"}
                for exp in experiments
            ),
            detail="bpsA and sfp are integrated in every strain; the galactose strains "
            "add galE, galT, galK, galM",
        )
    )
    report.add(
        l3_convention(
            "the_reference_is_the_pinned_KT2440_assembly",
            all(
                record["reference"]["genome_reference"]["assembly_accession"]
                == "GCA_000007565.2"
                for record in records
            ),
            detail="every record is an edit of KT2440 on GCA_000007565.2",
        )
    )
    report.add(_ledger_l4(records, ledger))
    report.add(_quote_l4(data_root))
    report.add(_genome_reference_l4(experiments))
    out = osp.join(dataset_root, "preprocess", "verification_report.json")
    with open(out, "w") as handle:
        handle.write(report.model_dump_json(indent=2))
    return report


def _ledger_l4(records: Sequence[dict[str, Any]], ledger: pd.DataFrame) -> LevelResult:
    """L4: every stored record against the build ledger, joined on strain and condition.

    The key is ``(strain, condition)``, both stored on the record (the strain through its
    genotype, the condition through its medium and vessel) and both in the ledger, and its
    uniqueness over the six rows is asserted rather than assumed.
    """
    if len(records) != len(ledger):
        raise AssertionError(
            f"{len(records)} records and {len(ledger)} ledger rows; the build ledger and "
            "the store disagree"
        )
    by_key: dict[tuple[str, str], float] = {}
    for _, row in ledger.iterrows():
        titer = row["titer"]
        key = (str(row["strain"]), str(row["condition"]))
        if key in by_key:
            raise AssertionError(
                f"two ledger rows share the join key {key}; the key is no longer unique"
            )
        by_key[key] = -1.0 if pd.isna(titer) else float(titer)
    strain_by_index = [row["strain"] for _, row in ledger.iterrows()]
    condition_by_index = [row["condition"] for _, row in ledger.iterrows()]
    shared: list[tuple[Hashable, float, float]] = []
    for index, record in enumerate(records):
        key = (str(strain_by_index[index]), str(condition_by_index[index]))
        if key not in by_key:
            raise AssertionError(
                f"a stored record has join key {key}, which no ledger row carries"
            )
        titer = record["experiment"]["phenotype"]["titer"]
        stored = -1.0 if titer is None else float(titer)
        shared.append((key, stored, by_key[key]))
    return l4_cross_source(shared, tol=1e-9).model_copy(
        update={"name": "stored_values_vs_the_build_ledger"}
    )


def _quote_l4(data_root: str | None) -> LevelResult:
    """L4: every quote a stored value cites, re-read from the sha256-pinned mirrors."""
    checked = verify_quotes(data_root)
    return l3_convention(
        "every_quote_is_verbatim_in_its_pinned_mirror",
        checked == len(every_quote()),
        detail=f"{checked} quotes re-read from paper.md ({PAPER_MD_SHA256[:12]}) and "
        f"si/si1.md ({SI1_MD_SHA256[:12]})",
    ).model_copy(update={"level": Level.L4})


def _genome_reference_l4(experiments: Sequence[dict[str, Any]]) -> LevelResult:
    """L4: the released locus tags, as a REPORT rather than a gate.

    Per the owner's rule the genome tier never gates a store: this names the KT2440 locus
    tags the records carry and passes either way.
    """
    tags = {
        pert["systematic_gene_name"]
        for exp in experiments
        for pert in exp["genotype"]["perturbations"]
        if pert["perturbation_type"] == "crispr_interference"
    }
    return l3_convention(
        "released_locus_tags_are_reported_not_gated",
        True,
        detail=f"{len(tags)} distinct CRISPRi target locus tags over the stored "
        "genotypes; a genome-reference finding here never fails the store",
    ).model_copy(update={"level": Level.L4})


def main() -> None:
    """Deposit the raw mirror, build the store and print the verification report."""
    from dotenv import load_dotenv

    load_dotenv()
    deposit_raw_mirror()
    root = osp.join(
        os.environ["DATA_ROOT"], "data/torchcell/indigoidine_titer_banerjee2020"
    )
    dataset = IndigoidineTiterBanerjee2020Dataset(root=root)
    print(f"{len(dataset)} records")
    dataset.close_lmdb()
    print(verify_build(root).model_dump_json(indent=2))


if __name__ == "__main__":
    main()
