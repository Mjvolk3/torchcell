# torchcell/datasets/pputida/ling2022
# [[torchcell.datasets.pputida.ling2022]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/datasets/pputida/ling2022
# Test file: tests/torchcell/datasets/pputida/test_ling2022.py
"""Ling 2022 muconate titers from glucose and xylose in P. putida KT2440.

Ling et al. 2022 (Nat. Commun. 13:4925, doi:10.1038/s41467-022-32296-y) engineered
*Pseudomonas putida* KT2440 to convert glucose and xylose to cis,cis-muconate, by
introducing the D-xylose isomerase pathway, adaptive laboratory evolution (ALE) and
rational strain engineering. This module stores the per-strain muconate TITER as
:class:`MuconateTiterLing2022Dataset` (``ProductTiterExperiment`` /
``ProductTiterPhenotype``), one record per released replicate.

WHERE THE DATA LIVES. The five Supplementary Data files mirrored by the pipeline
(``si/si3..si7.xlsx`` = Supplementary Data 1-5) are construction metadata only
(genome mutations, plasmids, plasmid sequences, oligonucleotides and strain
genotypes); none carry a titer. Every per-strain muconate value is in the article's
Source Data file (MOESM9), which the pipeline had not mirrored. MOESM9 is a public
PMC-OA object the article lists ("Source data are provided as a Source Data file"),
so it was deposited into the raw mirror as ``si/si9.xlsx`` with a ``pmc_cloud``
provenance record, and this loader consumes it.

THE 71 STORED RECORDS. Each shake-flask Source Data block carries a "Yield
calculation" region with rows ``Sample 1/2/3``: column B is the selected (maximum)
muconate in mM and column D the molar yield as a mol/mol fraction. Each sample is one
biological replicate, stored as its own record (never collapsed to a mean + SD). The
bioreactor blocks (Figure 5) carry the final muconate in g/L per reactor, with the
per-reactor molar yield and volumetric productivity. Blocks and their strain and
carbon-source condition, VERIFIED against the figure panels' printed mean +/- SD
yields (NOT by sheet-tab order; the Suppl. Figure 6 tabs are permuted against the
panel letters): Figure 1c QP328 GX (3); Figure 2c LC091/LC100/QP478 XYL (9); Figure
2d LC091/LC100/QP478 GX (9); Figure 4g/4h/4i LC224 XYL/GX/GLU (9); Suppl. Figure
6g/6h/6i/6j QP478/LC078/LC093/LC061 XYL (12); Suppl. Figure 10a-e
QP478/LC100/LC224/LC199/LC168 GX (15); Suppl. Figure 11d/11e/11f QP328/LC224/LC349 GX
(9); Figure 5a QP478 bioreactor (2 reactors); Figure 5b LC224 bioreactor (2); Figure
5c LC224 bioreactor 191 h (1 reactor). XYL = M9 + 30 mM xylose, GX = M9 + 30 mM
glucose + 15 mM xylose, GLU = M9 + 30 mM glucose. Total 66 shake-flask + 5 bioreactor
= 71.

WHAT IS RELEASED BUT NOT STORED HERE (a different phenotype family, or no released
genotype; this dataset is the muconate titer only): growth-rate / lag / OD600 curves,
intracellular and extracellular metabolomics, RT-qPCR fold change, and sugar-only
profiles are other phenotype families. Supplementary Figure 3 (12 ALE pre-screen
isolates) and Supplementary Figure 4 (5 ALE isolates on three substrates) also report
muconate, but the 12 pre-screen isolates have no released genotype (only lineage
labels L1-L4) and isolates 1,3,4,5 are named only by partial xylE/aroG alleles in
prose; isolate 2 IS QP478, already a named-strain record. They are held out under
database constitution principle 2 (an identifiable perturbation) and listed in the
build accounting.

THE GENOME NEVER GATES. Every genotype identifier is stored as the authors released
it, never resolved against an annotation at load time. The native chromosomal edits
(deletions, the promoter point mutation of PP_2569 and the PP_5050-PP_5242 duplication)
are ``ReleasedIdentifierPerturbation``; the heterologous pathway and native-overexpression
additions are ``HeterologousPathwayPerturbation`` carrying the construct context. The
point mutations in the heterologous *E. coli* xylE copy are its ``variant``. Per-strain
genotypes are taken from Supplementary Data 5 (``si/si7.xlsx``), the authors' own
per-strain genotype table, expanded through the CJ522 -> QP328 ancestry that every
stored strain shares; the full QP478 WGS call list of Supplementary Data 1 is the
resequencing evidence behind that table, not a second genotype.

QUOTES. Every schema value not in a released column (the two M9 recipes, the vessels,
the carbon conditions and the quantification method) is a ``SourcedValue`` with a
verbatim quote of the sha256-pinned ``paper.md`` OCR, checked by :func:`verify_quotes`.
"""

from __future__ import annotations

import logging
import os
import os.path as osp
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any, Literal

import openpyxl
import pandas as pd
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
    BacterialGeneNamespace,
    Compound,
    Concentration,
    ConcentrationUnit,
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
    ProductYieldUnit,
    Publication,
    ReferenceGenome,
    ReleasedIdentifierPerturbation,
    ReleasedKind,
    SampleUnit,
    Temperature,
)
from torchcell.datasets.bacteria_common import assembly_reference
from torchcell.datasets.dataset_registry import register_dataset
from torchcell.literature.manifest import Manifest
from torchcell.verification.levels import (
    l0_structural,
    l1_count,
    l2_cross_method,
    l2_value_fidelity,
    l3_convention,
    l4_cross_source,
)
from torchcell.verification.report import Provenance, VerificationReport
from torchcell.verification.sourced import (
    ProvenanceGap,
    ProvenanceGapReason,
    SourcedValue,
)

logging.basicConfig(level=logging.INFO)
log = logging.getLogger(__name__)

DOI = "10.1038/s41467-022-32296-y"
TITLE = (
    "Muconic acid production from glucose and xylose in Pseudomonas putida via "
    "evolution and metabolic engineering"
)
CITATION_KEY = "lingMuconicAcidProduction2022"
RAW_DIR_REL = f"torchcell-raw/{CITATION_KEY}"
LIBRARY_DIR_REL = f"torchcell-library/{CITATION_KEY}"

KT2440_NAMESPACE: BacterialGeneNamespace = "pputida_kt2440_locus_tag"
PARENT_STRAIN: Literal["KT2440"] = "KT2440"

#: Supplementary Data 5 (strain genotypes) and the Source Data file (titers).
SI_STRAINS_FILENAME = "si7.xlsx"
SI_STRAINS_REL = f"si/{SI_STRAINS_FILENAME}"
SI_STRAINS_SHA256 = "564c5571e89aa1f266425401f037e2ce4766950e1c9723bdfae9f53ee8315066"
SOURCE_DATA_FILENAME = "si9.xlsx"
SOURCE_DATA_REL = f"si/{SOURCE_DATA_FILENAME}"
SOURCE_DATA_SHA256 = "c19d9b9f10fab2b728177e456423d23b5f65b073a88ebbbe102fcdb804d89f28"
#: The day the Source Data workbook was deposited (the raw manifest's ``created_at``).
SOURCE_DATA_RETRIEVED_AT = "2026-12-08"

#: The pinned OCR the environment quotes are read from (library mirror, not raw).
PAPER_MD = "paper.md"
PAPER_MD_SHA256 = "4b6234810574a67ce05d65672d95f00169bb8b7313340b33cfc9cf1278ff519d"

TEMPERATURE_C = 30.0
_QUANT_METHOD = "UHPLC-DAD at 265 nm"

# --------------------------------------------------------------------------- #
# Verbatim quotes of the pinned paper.md OCR
# --------------------------------------------------------------------------- #
_Q_FLASK_RECIPE = (
    "125-mL baffled shake flask containing 25 mL modified M9 minimal medium"
)
_Q_FLASK_CARBON = (
    "supplemented with either 30 mM xylose, 30 mM glucose, or mixture of 30 mM "
    "glucose and 15 mM xylose"
)
_Q_FLASK_ENDPOINT = (
    "yields were calculated at the time point where maximum muconate concentration "
    "was detected"
)
_Q_BIOREACTOR_VESSEL = (
    "0.5 L bioreactors (BioStat-Q Plus, Sartorius Stedim Biotech) at an initial "
    "$\\mathrm{OD}_{600}$ of 0.2"
)
_Q_BIOREACTOR_BATCH = (
    "The batch phase consisted of growth on 300 mL of modified M9 with"
)
_Q_BIOREACTOR_AIR = (
    "The bioreactors were controlled at pH 7 by the addition of 4 N $NH_{4}OH$ at "
    "30 °C, and air was sparged at 1 vvm"
)
_Q_QUANT = "Muconic acid isomers were monitored and quantified at the wavelength 265 nm"
_Q_PRODUCT = "cis,cis- and cis,trans-muconic acid isomers were analyzed"

#: Every quote this module embeds; all must be verbatim in the pinned paper.md.
_PAPER_QUOTES: tuple[str, ...] = (
    _Q_FLASK_RECIPE,
    _Q_FLASK_CARBON,
    _Q_FLASK_ENDPOINT,
    _Q_BIOREACTOR_VESSEL,
    _Q_BIOREACTOR_BATCH,
    _Q_BIOREACTOR_AIR,
    _Q_QUANT,
    _Q_PRODUCT,
)


# --------------------------------------------------------------------------- #
# Raw-mirror plumbing
# --------------------------------------------------------------------------- #
class RawFile(BaseModel):
    """One pinned raw-mirror file this loader consumes."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    relpath: str
    filename: str
    sha256: str


RAW_FILES: tuple[RawFile, ...] = (
    RawFile(
        relpath=SI_STRAINS_REL, filename=SI_STRAINS_FILENAME, sha256=SI_STRAINS_SHA256
    ),
    RawFile(
        relpath=SOURCE_DATA_REL,
        filename=SOURCE_DATA_FILENAME,
        sha256=SOURCE_DATA_SHA256,
    ),
)


def _data_root() -> str:
    """``DATA_ROOT`` from the environment (the mirror and build tree live under it)."""
    return os.environ["DATA_ROOT"]


def raw_mirror_dir(data_root: str | None = None) -> Path:
    """``$DATA_ROOT/torchcell-raw/lingMuconicAcidProduction2022``."""
    return Path(data_root or _data_root()) / RAW_DIR_REL


def library_mirror_dir(data_root: str | None = None) -> Path:
    """``$DATA_ROOT/torchcell-library/lingMuconicAcidProduction2022``."""
    return Path(data_root or _data_root()) / LIBRARY_DIR_REL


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


def _link_mirror_files(raw_dir: str, pins: Iterable[RawFile]) -> None:
    """Link each pinned mirror file into ``raw/`` after checking it against the manifest."""
    data_root = _data_root()
    manifest = load_manifest(data_root)
    os.makedirs(raw_dir, exist_ok=True)
    for raw in pins:
        check_manifest_pin(
            raw.relpath, manifest_sha256(manifest, raw.relpath), raw.sha256
        )
        src = raw_mirror_dir(data_root) / raw.relpath
        if not src.exists():
            raise RuntimeError(f"required raw artifact missing from mirror: {src}")
        link_verified(src, osp.join(raw_dir, raw.filename), raw.sha256)


def verify_quotes(data_root: str | None = None) -> int:
    """Assert every embedded quote is verbatim in the sha256-pinned ``paper.md``.

    The OCR bytes are hashed first, so a quote is trusted only against the pinned
    bytes. Returns the number of quotes checked.
    """
    import hashlib

    path = library_mirror_dir(data_root) / PAPER_MD
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != PAPER_MD_SHA256:
        raise RuntimeError(
            f"{path} hashes {digest}, not the pinned {PAPER_MD_SHA256}; the OCR mirror "
            "moved and every quote must be re-read before it is trusted"
        )
    text = path.read_text(encoding="utf-8")
    missing = [quote for quote in _PAPER_QUOTES if quote not in text]
    if missing:
        raise RuntimeError(
            f"{len(missing)} of {len(_PAPER_QUOTES)} quotes are not verbatim in "
            f"{PAPER_MD}: {missing[:2]}"
        )
    return len(_PAPER_QUOTES)


def _paper_sv(value: Any, quote: str, *, page: str) -> SourcedValue:
    """Bind a value to a verbatim quote of the pinned paper.md OCR."""
    return SourcedValue(
        value=value,
        quote=quote,
        provenance=Provenance(
            source_uri=PAPER_MD,
            citation_key=CITATION_KEY,
            sha256=PAPER_MD_SHA256,
            method="MinerU OCR of the published PDF (library mirror)",
            page=page,
        ),
    )


# --------------------------------------------------------------------------- #
# Product and media
# --------------------------------------------------------------------------- #
def muconate() -> Compound:
    """The product as a typed ``Compound`` through the shared compound-identity layer.

    The paper quantifies cis,cis-muconate ("hereafter muconate"); ``resolved_compound``
    returns it with its InChIKey, so this titer joins the same compound entity every
    other cis,cis-muconate record uses.
    """
    return resolved_compound("cis,cis-muconate")


def _component(
    name: str,
    role: MediaComponentRole,
    value: float,
    unit: ConcentrationUnit,
    provenance: list[SourcedValue],
) -> MediaComponent:
    """One medium component at a stated dose, sourced from the Methods recipe."""
    return MediaComponent(
        compound=resolved_compound(name),
        role=role,
        concentration=Concentration(value=value, unit=unit),
        provenance=provenance,
    )


_G = ConcentrationUnit.g_per_l
_MM = ConcentrationUnit.millimolar
_UM = ConcentrationUnit.micromolar


def shake_flask_media() -> Media:
    """The modified M9 minimal medium of the shake-flask experiments (Methods)."""
    sv = _paper_sv(
        "modified M9 minimal medium",
        _Q_FLASK_RECIPE,
        page="Methods, 'Shake flask and plate reader experiments'",
    )
    return Media(
        name="modified M9 minimal medium (Ling 2022 shake flask)",
        state="liquid",
        is_synthetic=True,
        base_medium="M9",
        components=[
            _component(
                "disodium hydrogen phosphate",
                MediaComponentRole.bulk_salt,
                6.78,
                _G,
                [sv],
            ),
            _component(
                "potassium dihydrogen phosphate",
                MediaComponentRole.bulk_salt,
                3.0,
                _G,
                [sv],
            ),
            _component("sodium chloride", MediaComponentRole.bulk_salt, 0.5, _G, [sv]),
            _component(
                "ammonium chloride", MediaComponentRole.nitrogen_source, 1.0, _G, [sv]
            ),
            _component(
                "magnesium sulfate", MediaComponentRole.bulk_salt, 2.0, _MM, [sv]
            ),
            _component(
                "calcium chloride", MediaComponentRole.bulk_salt, 100.0, _UM, [sv]
            ),
            _component(
                "iron(II) sulfate", MediaComponentRole.trace_element, 18.0, _UM, [sv]
            ),
        ],
    )


def bioreactor_media() -> Media:
    """The modified M9 of the fed-batch bioreactor cultivations (Methods)."""
    sv = _paper_sv(
        "modified M9", _Q_BIOREACTOR_AIR, page="Methods, 'Bioreactor cultivations'"
    )
    return Media(
        name="modified M9 (Ling 2022 bioreactor)",
        state="liquid",
        is_synthetic=True,
        base_medium="M9",
        components=[
            _component(
                "disodium hydrogen phosphate",
                MediaComponentRole.bulk_salt,
                13.56,
                _G,
                [sv],
            ),
            _component(
                "potassium dihydrogen phosphate",
                MediaComponentRole.bulk_salt,
                6.0,
                _G,
                [sv],
            ),
            _component("sodium chloride", MediaComponentRole.bulk_salt, 1.0, _G, [sv]),
            _component(
                "ammonium sulfate", MediaComponentRole.nitrogen_source, 2.0, _G, [sv]
            ),
            _component(
                "magnesium sulfate", MediaComponentRole.bulk_salt, 2.0, _MM, [sv]
            ),
            _component(
                "calcium chloride", MediaComponentRole.bulk_salt, 100.0, _UM, [sv]
            ),
            _component(
                "iron(II) sulfate", MediaComponentRole.trace_element, 36.0, _UM, [sv]
            ),
        ],
    )


_SHAKE_FLASK_MEDIA = shake_flask_media()
_BIOREACTOR_MEDIA = bioreactor_media()


def _carbon(
    compound: str, value: float, unit: ConcentrationUnit
) -> EnvironmentPhysicalPerturbation:
    """One sugar of the carbon source, as a typed physical factor."""
    return EnvironmentPhysicalPerturbation(
        factor=PhysicalFactor.carbon_source,
        magnitude=Concentration(value=value, unit=unit),
        agent=resolved_compound(compound),
    )


#: The three shake-flask carbon conditions, each as its sugar factors (mM).
_CARBON_BY_CONDITION: dict[str, list[EnvironmentPhysicalPerturbation]] = {
    "XYL": [_carbon("xylose", 30.0, _MM)],
    "GX": [_carbon("D-glucose", 30.0, _MM), _carbon("xylose", 15.0, _MM)],
    "GLU": [_carbon("D-glucose", 30.0, _MM)],
}


def shake_flask_environment(condition: str) -> CultureEnvironment:
    """The shake-flask environment of one carbon-source condition."""
    fmt = CultureFormat(
        vessel="125-mL baffled shake flask",
        working_volume_ul=25_000.0,
        shaking_rpm=225.0,
        inoculum_od600=0.1,
        endpoint=None,
        provenance=[
            _paper_sv(
                "125-mL baffled shake flask, 25 mL, 225 rpm, OD600 0.1",
                _Q_FLASK_RECIPE,
                page="Methods, 'Shake flask and plate reader experiments'",
            ),
            _paper_sv(
                "yield at the maximum-muconate time point",
                _Q_FLASK_ENDPOINT,
                page="Methods, 'Shake flask and plate reader experiments'",
            ),
        ],
    )
    return CultureEnvironment(
        media=_SHAKE_FLASK_MEDIA,
        temperature=Temperature(value=TEMPERATURE_C),
        culture_format=fmt,
        perturbations=list(_CARBON_BY_CONDITION[condition]),
        aerobicity=None,
        duration_hours=None,
        provenance_gaps=[
            ProvenanceGap(
                field="aerobicity",
                reason=ProvenanceGapReason.not_reported_by_primary,
                note="the Methods state a baffled shake flask at 225 rpm but name no "
                "oxygen regime; aerobicity is not guessed",
            ),
            ProvenanceGap(
                field="duration_hours",
                reason=ProvenanceGapReason.not_reported_by_primary,
                note="the shake-flask yield is read at the per-culture maximum-muconate "
                "time point, which the source does not state as a fixed duration",
            ),
        ],
    )


def bioreactor_environment(duration_hours: float) -> CultureEnvironment:
    """The fed-batch bioreactor environment (batch carbon 10.6 g/L glc + 4.4 g/L xyl)."""
    fmt = CultureFormat(
        vessel="0.5 L bioreactor (BioStat-Q Plus, Sartorius Stedim Biotech)",
        working_volume_ul=300_000.0,
        inoculum_od600=0.2,
        endpoint=EndpointRule.fixed_duration,
        provenance=[
            _paper_sv(
                "0.5 L bioreactor, 300 mL batch, OD600 0.2",
                _Q_BIOREACTOR_VESSEL,
                page="Methods, 'Bioreactor cultivations'",
            ),
            _paper_sv(
                "batch on 300 mL modified M9 with 10.6 g/L glucose and 4.4 g/L xylose",
                _Q_BIOREACTOR_BATCH,
                page="Methods, 'Bioreactor cultivations'",
            ),
        ],
    )
    return CultureEnvironment(
        media=_BIOREACTOR_MEDIA,
        temperature=Temperature(value=TEMPERATURE_C),
        culture_format=fmt,
        perturbations=[_carbon("D-glucose", 10.6, _G), _carbon("xylose", 4.4, _G)],
        aerobicity="aerobic",
        duration_hours=duration_hours,
    )


# --------------------------------------------------------------------------- #
# Genotype
# --------------------------------------------------------------------------- #
#: Pathway label per heterologous / overexpression gene, for recoverability.
_MUCONATE = "muconate (shikimate-derived, via asbF and aroE)"
_XYLOSE = "D-xylose isomerase pathway"


def _released(
    identifier: str, kind: ReleasedKind, identifier_kind: str
) -> ReleasedIdentifierPerturbation:
    """A native chromosomal edit stored by its released identifier (no resolution)."""
    return ReleasedIdentifierPerturbation(
        systematic_gene_name=identifier,
        perturbed_gene_name=identifier,
        gene_namespace=KT2440_NAMESPACE,
        identifier_kind=identifier_kind,
        released_kind=kind,
    )


def _placement_gap() -> ProvenanceGap:
    """The typed absence of a deposited construct sequence for this loader's additions."""
    return ProvenanceGap(
        field="placement",
        reason=ProvenanceGapReason.not_released_by_primary,
        note="Supplementary Data 2 and 3 describe the plasmids and give synthesized "
        "plasmid sequences, but no per-strain integrated-construct contig is released; "
        "the construct material is a typed gap rather than a guessed coordinate",
    )


def _addition(
    gene: str,
    *,
    source_organism: str,
    is_heterologous: bool,
    promoter: str | None,
    integration_locus: str | None,
    pathway: str,
    variant: str | None = None,
) -> HeterologousPathwayPerturbation:
    """One added gene (heterologous part or native extra copy), with its construct context."""
    return HeterologousPathwayPerturbation(
        systematic_gene_name=gene,
        perturbed_gene_name=gene,
        gene_namespace=KT2440_NAMESPACE,
        source_organism=source_organism,
        is_heterologous=is_heterologous,
        localization=Localization.chromosomal_integration,
        pathway_name=pathway,
        copy_number=1.0,
        promoter_name=promoter,
        integration_locus=integration_locus,
        variant=variant,
        placement=None,
        provenance_gaps=[_placement_gap()],
    )


_ECOLI = "Escherichia coli"
_ECLOACAE = "Enterobacter cloacae"
_BCEREUS = "Bacillus cereus"
_HOST = "Pseudomonas putida KT2440"

#: Deletions shared by every stored strain (CJ522 chassis + QP328 delta ampC/hexR).
#: pgi-1 is NOT here: CJ522 deletes it and QP328 restores it, so no stored strain
#: carries a pgi-1 deletion.
_CHASSIS_DELETIONS: tuple[str, ...] = (
    "catRBC",
    "pcaHG",
    "pykA",
    "pykF",
    "ppc",
    "pgi-2",
    "gcd",
    "hexR",
    "ampC",
)


def _chassis_additions(
    xyle_variant: str | None,
) -> list[HeterologousPathwayPerturbation]:
    """The muconate + xylose + shikimate additions every stored strain carries."""
    return [
        _addition(
            "catA",
            source_organism=_HOST,
            is_heterologous=False,
            promoter="Ptac",
            integration_locus="catRBC",
            pathway=_MUCONATE,
        ),
        _addition(
            "aroY",
            source_organism=_ECLOACAE,
            is_heterologous=True,
            promoter="Ptac",
            integration_locus="pcaHG",
            pathway=_MUCONATE,
        ),
        _addition(
            "ecdB",
            source_organism=_ECLOACAE,
            is_heterologous=True,
            promoter="Ptac",
            integration_locus="pcaHG",
            pathway=_MUCONATE,
        ),
        _addition(
            "asbF",
            source_organism=_BCEREUS,
            is_heterologous=True,
            promoter="Ptac",
            integration_locus="pcaHG",
            pathway=_MUCONATE,
        ),
        _addition(
            "aroG-D146N",
            source_organism=_HOST,
            is_heterologous=False,
            promoter=None,
            integration_locus="pykA",
            pathway=_MUCONATE,
            variant="D146N",
        ),
        _addition(
            "aroY",
            source_organism=_ECLOACAE,
            is_heterologous=True,
            promoter=None,
            integration_locus="pykA",
            pathway=_MUCONATE,
        ),
        _addition(
            "ecdB",
            source_organism=_ECLOACAE,
            is_heterologous=True,
            promoter=None,
            integration_locus="pykA",
            pathway=_MUCONATE,
        ),
        _addition(
            "asbF",
            source_organism=_BCEREUS,
            is_heterologous=True,
            promoter=None,
            integration_locus="pykA",
            pathway=_MUCONATE,
        ),
        _addition(
            "xylE",
            source_organism=_ECOLI,
            is_heterologous=True,
            promoter="PxylE",
            integration_locus="ampC",
            pathway=_XYLOSE,
            variant=xyle_variant,
        ),
        _addition(
            "xylA",
            source_organism=_ECOLI,
            is_heterologous=True,
            promoter="Ptac",
            integration_locus="ampC",
            pathway=_XYLOSE,
        ),
        _addition(
            "xylB",
            source_organism=_ECOLI,
            is_heterologous=True,
            promoter="Ptac",
            integration_locus="ampC",
            pathway=_XYLOSE,
        ),
        _addition(
            "talB",
            source_organism=_ECOLI,
            is_heterologous=True,
            promoter="Ptac",
            integration_locus="ampC",
            pathway=_XYLOSE,
        ),
        _addition(
            "tktA",
            source_organism=_ECOLI,
            is_heterologous=True,
            promoter="Ptac",
            integration_locus="ampC",
            pathway=_XYLOSE,
        ),
        _addition(
            "pgi-1",
            source_organism=_HOST,
            is_heterologous=False,
            promoter=None,
            integration_locus="pgi-1",
            pathway="glycolysis / EDEMP (restored)",
        ),
        _addition(
            "ubiC-C22",
            source_organism=_ECOLI,
            is_heterologous=True,
            promoter="Plac",
            integration_locus="PP_1736-1737 intergenic",
            pathway=_MUCONATE,
            variant="C22",
        ),
    ]


class _StrainEdits(BaseModel):
    """The per-strain edits on top of the shared QP328 genotype."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    xyle_variant: str | None
    pp2569_g_to_a: bool
    duplication: bool
    pykf_overexpression: tuple[str, ...]


STRAIN_EDITS: dict[str, _StrainEdits] = {
    "QP328": _StrainEdits(
        xyle_variant=None,
        pp2569_g_to_a=False,
        duplication=False,
        pykf_overexpression=(),
    ),
    "QP478": _StrainEdits(
        xyle_variant="A62V, A455V",
        pp2569_g_to_a=True,
        duplication=True,
        pykf_overexpression=(),
    ),
    "LC091": _StrainEdits(
        xyle_variant="A62V, A455V",
        pp2569_g_to_a=False,
        duplication=False,
        pykf_overexpression=(),
    ),
    "LC100": _StrainEdits(
        xyle_variant="A62V, A455V",
        pp2569_g_to_a=True,
        duplication=False,
        pykf_overexpression=(),
    ),
    "LC224": _StrainEdits(
        xyle_variant="A62V, A455V",
        pp2569_g_to_a=True,
        duplication=False,
        pykf_overexpression=("aroB",),
    ),
    "LC199": _StrainEdits(
        xyle_variant="A62V, A455V",
        pp2569_g_to_a=True,
        duplication=False,
        pykf_overexpression=("aroK",),
    ),
    "LC168": _StrainEdits(
        xyle_variant="A62V, A455V",
        pp2569_g_to_a=True,
        duplication=False,
        pykf_overexpression=("aroK", "aroB"),
    ),
    "LC349": _StrainEdits(
        xyle_variant=None,
        pp2569_g_to_a=False,
        duplication=False,
        pykf_overexpression=("aroB",),
    ),
    "LC061": _StrainEdits(
        xyle_variant="A62V, A455V",
        pp2569_g_to_a=False,
        duplication=True,
        pykf_overexpression=(),
    ),
    "LC078": _StrainEdits(
        xyle_variant="A62V",
        pp2569_g_to_a=True,
        duplication=True,
        pykf_overexpression=(),
    ),
    "LC093": _StrainEdits(
        xyle_variant="A455V",
        pp2569_g_to_a=True,
        duplication=True,
        pykf_overexpression=(),
    ),
}


def strain_genotype(strain: str) -> Genotype:
    """The full released genotype of one stored strain, relative to KT2440."""
    edits = STRAIN_EDITS[strain]
    perturbations: list[Any] = [
        _released(gene, ReleasedKind.deletion, "gene symbol")
        for gene in _CHASSIS_DELETIONS
    ]
    perturbations.extend(_chassis_additions(edits.xyle_variant))
    if edits.pp2569_g_to_a:
        perturbations.append(
            _released(
                "PP_2569", ReleasedKind.sequence_allele, "locus tag (promoter G->A)"
            )
        )
    if edits.duplication:
        perturbations.append(
            _released(
                "PP_5050",
                ReleasedKind.sequence_allele,
                "locus tag (first of the PP_5050-PP_5242 ~227.8 kb tandem duplication)",
            )
        )
    for gene in edits.pykf_overexpression:
        perturbations.append(
            _addition(
                gene,
                source_organism=_HOST,
                is_heterologous=False,
                promoter="Ptac",
                integration_locus="pykF",
                pathway=_MUCONATE,
            )
        )
    return Genotype(perturbations=perturbations)


# --------------------------------------------------------------------------- #
# Phenotype and reference
# --------------------------------------------------------------------------- #
def _single_measurement_gaps() -> list[ProvenanceGap]:
    """A single replicate has no dispersion: titer uncertainty is a typed absence."""
    return [
        ProvenanceGap(
            field=field,
            reason=ProvenanceGapReason.not_applicable_single_measurement,
            note="each record is one biological replicate's own released value; a single "
            "measurement has no dispersion of its own",
        )
        for field in ("titer_uncertainty", "titer_uncertainty_type")
    ]


def titer_phenotype(
    *,
    titer: float,
    titer_unit: ConcentrationUnit,
    product_yield: float,
    replicate_id: str,
    productivity: float | None,
) -> ProductTiterPhenotype:
    """One released per-replicate muconate titer, with the typed absences the source forces."""
    gaps = _single_measurement_gaps()
    if productivity is None:
        gaps.extend(
            ProvenanceGap(
                field=field,
                reason=ProvenanceGapReason.not_reported_by_primary,
                note="the shake-flask Source Data releases a selected muconate and a "
                "molar yield per replicate, not a volumetric productivity",
            )
            for field in ("productivity", "productivity_unit")
        )
    return ProductTiterPhenotype(
        product=muconate(),
        titer=titer,
        titer_unit=titer_unit,
        product_yield=product_yield,
        product_yield_unit=ProductYieldUnit.mol_per_mol_substrate,
        productivity=productivity,
        productivity_unit=None
        if productivity is None
        else ProductivityUnit.g_per_l_per_h,
        n_samples=1,
        sample_unit=SampleUnit.biological_replicate,
        replicate_id=replicate_id,
        quantification_method=_QUANT_METHOD,
        provenance_gaps=gaps,
    )


def reference_phenotype() -> ProductTiterPhenotype:
    """The reference's titer is a typed absence: no parent-strain titer is released."""
    return ProductTiterPhenotype(
        product=muconate(),
        titer=None,
        titer_unit=ConcentrationUnit.g_per_l,
        quantification_method=_QUANT_METHOD,
        provenance_gaps=[
            ProvenanceGap(
                field="titer",
                reason=ProvenanceGapReason.not_reported_by_primary,
                note="the paper releases no unperturbed KT2440 muconate titer as a "
                "control; the reference carries a typed-absent titer",
            )
        ],
    )


def publication() -> Publication:
    """This paper, by DOI."""
    return Publication(doi=DOI, doi_url=f"https://doi.org/{DOI}")


def _reference(
    reference_genome: ReferenceGenome,
    environment: CultureEnvironment,
    dataset_name: str,
) -> ProductTiterExperimentReference:
    """The reference context shared by a condition's records."""
    return ProductTiterExperimentReference(
        dataset_name=dataset_name,
        genome_reference=reference_genome,
        environment_reference=environment,
        phenotype_reference=reference_phenotype(),
    )


# --------------------------------------------------------------------------- #
# Source Data parsing
# --------------------------------------------------------------------------- #
class ShakeFlaskBlock(BaseModel):
    """One Source Data shake-flask yield block: a sheet, sub-block, strain and condition."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    sheet: str
    block_title: str
    strain: str
    condition: str


#: Verified shake-flask blocks (strain mappings checked against the figure panels).
SHAKE_FLASK_BLOCKS: tuple[ShakeFlaskBlock, ...] = (
    ShakeFlaskBlock(
        sheet="Figure 1c", block_title="Figure 1c", strain="QP328", condition="GX"
    ),
    ShakeFlaskBlock(
        sheet="Figure 2c",
        block_title="Figure 2c_LC091",
        strain="LC091",
        condition="XYL",
    ),
    ShakeFlaskBlock(
        sheet="Figure 2c",
        block_title="Figure 2c_LC100",
        strain="LC100",
        condition="XYL",
    ),
    ShakeFlaskBlock(
        sheet="Figure 2c",
        block_title="Figure 2c_QP478",
        strain="QP478",
        condition="XYL",
    ),
    ShakeFlaskBlock(
        sheet="Figure 2d", block_title="Figure 2d_LC091", strain="LC091", condition="GX"
    ),
    ShakeFlaskBlock(
        sheet="Figure 2d", block_title="Figure 2d_LC100", strain="LC100", condition="GX"
    ),
    ShakeFlaskBlock(
        sheet="Figure 2d", block_title="Figure 2d_QP478", strain="QP478", condition="GX"
    ),
    ShakeFlaskBlock(
        sheet="Figure 4g", block_title="Figure 4g", strain="LC224", condition="XYL"
    ),
    ShakeFlaskBlock(
        sheet="Figure 4h", block_title="Figure 4h", strain="LC224", condition="GX"
    ),
    ShakeFlaskBlock(
        sheet="Figure 4i", block_title="Figure 4i", strain="LC224", condition="GLU"
    ),
    ShakeFlaskBlock(
        sheet="Suppl. Figure 6g",
        block_title="Suppl. Figure 6g",
        strain="QP478",
        condition="XYL",
    ),
    ShakeFlaskBlock(
        sheet="Suppl. Figure 6h",
        block_title="Suppl. Figure 6h",
        strain="LC078",
        condition="XYL",
    ),
    ShakeFlaskBlock(
        sheet="Suppl. Figure 6i",
        block_title="Suppl. Figure 6i",
        strain="LC093",
        condition="XYL",
    ),
    ShakeFlaskBlock(
        sheet="Suppl. Figure 6j",
        block_title="Suppl. Figure 6j",
        strain="LC061",
        condition="XYL",
    ),
    ShakeFlaskBlock(
        sheet="Suppl. Figure 10a",
        block_title="Suppl. Figure 10a",
        strain="QP478",
        condition="GX",
    ),
    ShakeFlaskBlock(
        sheet="Suppl. Figure 10b",
        block_title="Suppl. Figure 10b",
        strain="LC100",
        condition="GX",
    ),
    ShakeFlaskBlock(
        sheet="Suppl. Figure 10c",
        block_title="Suppl. Figure 10c",
        strain="LC224",
        condition="GX",
    ),
    ShakeFlaskBlock(
        sheet="Suppl. Figure 10d",
        block_title="Suppl. Figure 10d",
        strain="LC199",
        condition="GX",
    ),
    ShakeFlaskBlock(
        sheet="Suppl. Figure 10e",
        block_title="Suppl. Figure 10e",
        strain="LC168",
        condition="GX",
    ),
    ShakeFlaskBlock(
        sheet="Suppl. Figure 11d",
        block_title="Suppl. Figure 11d",
        strain="QP328",
        condition="GX",
    ),
    ShakeFlaskBlock(
        sheet="Suppl. Figure 11e",
        block_title="Suppl. Figure 11e",
        strain="LC224",
        condition="GX",
    ),
    ShakeFlaskBlock(
        sheet="Suppl. Figure 11f",
        block_title="Suppl. Figure 11f",
        strain="LC349",
        condition="GX",
    ),
)


class BioreactorBlock(BaseModel):
    """One Source Data bioreactor block: its sheet, strain, duration and reactor count."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    sheet: str
    strain: str
    duration_hours: float
    reactors: int


BIOREACTOR_BLOCKS: tuple[BioreactorBlock, ...] = (
    BioreactorBlock(sheet="Figure 5a", strain="QP478", duration_hours=96.6, reactors=2),
    BioreactorBlock(sheet="Figure 5b", strain="LC224", duration_hours=96.6, reactors=2),
    BioreactorBlock(
        sheet="Figure 5c", strain="LC224", duration_hours=191.0, reactors=1
    ),
)

#: The yield block layout: col B is the selected muconate (mM), col D the mol/mol yield.
_SAMPLE_LABELS = ("Sample 1", "Sample 2", "Sample 3")


class TiterRow(BaseModel):
    """One parsed per-replicate record before it becomes an experiment."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    source: str
    strain: str
    condition: str
    format: Literal["shake_flask", "bioreactor"]
    titer: float
    titer_unit: ConcentrationUnit
    product_yield: float
    productivity: float | None
    duration_hours: float | None
    replicate_id: str


def _cell(ws: Any, col: str, row: int) -> Any:
    """The value of one cell."""
    return ws[f"{col}{row}"].value


def _read_shake_flask(wb: Any, block: ShakeFlaskBlock) -> list[TiterRow]:
    """The three per-replicate records of one shake-flask yield block."""
    ws = wb[block.sheet]
    current: str | None = None
    rows: list[TiterRow] = []
    for r in range(1, ws.max_row + 1):
        a = _cell(ws, "A", r)
        if isinstance(a, str) and (
            a.strip().startswith("Figure") or a.strip().startswith("Suppl")
        ):
            current = a.strip()
        if current != block.block_title:
            continue
        if isinstance(a, str) and a.strip() in _SAMPLE_LABELS:
            titer = _cell(ws, "B", r)
            fraction = _cell(ws, "D", r)
            if not isinstance(titer, (int, float)) or not isinstance(
                fraction, (int, float)
            ):
                raise RuntimeError(
                    f"{block.sheet}/{block.block_title} {a}: non-numeric titer/yield "
                    f"({titer!r}, {fraction!r})"
                )
            rows.append(
                TiterRow(
                    source=f"{block.block_title} ({a.strip()})",
                    strain=block.strain,
                    condition=block.condition,
                    format="shake_flask",
                    titer=float(titer),
                    titer_unit=ConcentrationUnit.millimolar,
                    product_yield=float(fraction),
                    productivity=None,
                    duration_hours=None,
                    replicate_id=a.strip(),
                )
            )
    if len(rows) != len(_SAMPLE_LABELS):
        raise RuntimeError(
            f"{block.sheet}/{block.block_title}: found {len(rows)} samples, expected "
            f"{len(_SAMPLE_LABELS)}"
        )
    return rows


def _last_data_row(ws: Any) -> int:
    """The last row whose column A holds a numeric time (the final time point)."""
    last = 0
    for r in range(1, ws.max_row + 1):
        if isinstance(_cell(ws, "A", r), (int, float)):
            last = r
    if last == 0:
        raise RuntimeError(f"{ws.title}: no numeric time row found")
    return last


def _read_bioreactor(wb: Any, block: BioreactorBlock) -> list[TiterRow]:
    """The per-reactor final records of one bioreactor block (Figure 5)."""
    ws = wb[block.sheet]
    row = _last_data_row(ws)
    hours = _cell(ws, "A", row)
    if (
        not isinstance(hours, (int, float))
        or abs(float(hours) - block.duration_hours) > 1e-6
    ):
        raise RuntimeError(
            f"{block.sheet}: final time {hours!r} != expected {block.duration_hours}"
        )
    rows: list[TiterRow] = []
    specs: tuple[tuple[str, str, str, str], ...]
    if block.reactors == 2:
        # cols B,C muconate g/L; J,K molar yield (%); N,O productivity (g/L/h).
        specs = (("B", "J", "N", "R1"), ("C", "K", "O", "R2"))
    else:
        # col B muconate g/L; F molar yield (%); H productivity (g/L/h).
        specs = (("B", "F", "H", "R1"),)
    for titer_col, yield_col, prod_col, rep in specs:
        titer = _cell(ws, titer_col, row)
        yield_pct = _cell(ws, yield_col, row)
        prod = _cell(ws, prod_col, row)
        if not all(isinstance(v, (int, float)) for v in (titer, yield_pct, prod)):
            raise RuntimeError(
                f"{block.sheet} {rep}: non-numeric values ({titer!r}, {yield_pct!r}, "
                f"{prod!r})"
            )
        rows.append(
            TiterRow(
                source=f"{block.sheet} ({rep})",
                strain=block.strain,
                condition="bioreactor",
                format="bioreactor",
                titer=float(titer),
                titer_unit=ConcentrationUnit.g_per_l,
                product_yield=float(yield_pct) / 100.0,
                productivity=float(prod),
                duration_hours=block.duration_hours,
                replicate_id=rep,
            )
        )
    return rows


def read_titer_rows(source_data_path: str) -> list[TiterRow]:
    """Every released muconate titer record, from the Source Data workbook."""
    wb = openpyxl.load_workbook(source_data_path, data_only=True, read_only=True)
    try:
        rows: list[TiterRow] = []
        for block in SHAKE_FLASK_BLOCKS:
            rows.extend(_read_shake_flask(wb, block))
        for bio in BIOREACTOR_BLOCKS:
            rows.extend(_read_bioreactor(wb, bio))
        return rows
    finally:
        wb.close()


#: The record count this loader states: 22 shake-flask blocks x 3 replicates + 5
#: bioreactor records (Fig 5a 2, Fig 5b 2, Fig 5c 1).
EXPECTED_RECORDS = len(SHAKE_FLASK_BLOCKS) * len(_SAMPLE_LABELS) + 5

#: Released muconate-titer measurements held out, with their exact released counts
#: (source, count, reason). These are titer-family endpoint values of isolates with no
#: released genotype, so they are counted in records_released and left out of
#: records_stored under database constitution principle 2. The muconate rows of Figure
#: 3a-e and Figure 6b are a different phenotype family (metabolite abundance in a
#: metabolomics panel, not a per-strain endpoint titer) and are not titer records.
HELD_OUT: tuple[tuple[str, int, str], ...] = (
    (
        "Suppl. Figure 3",
        12,
        "12 ALE pre-screen isolates (lineages 1-1 through 4-3) with no released "
        "genotype, only lineage labels; held out under database constitution principle 2",
    ),
    (
        "Suppl. Figure 4",
        15,
        "5 ALE isolates on three carbon sources (30 mM xylose, 30 mM glucose, 30 mM "
        "glucose + 15 mM xylose) named only by partial xylE/aroG alleles in prose "
        "(isolate 2 is QP478); held out under principle 2",
    ),
)

#: Titer records the release holds (stored plus held out), for the build accounting.
RECORDS_RELEASED = EXPECTED_RECORDS + sum(count for _, count, _ in HELD_OUT)


# --------------------------------------------------------------------------- #
# The dataset
# --------------------------------------------------------------------------- #
@register_dataset
class MuconateTiterLing2022Dataset(ExperimentDataset):
    """Ling 2022 muconate titers: shake-flask and bioreactor, one record per replicate."""

    organism = Organism.pputida

    def __init__(
        self,
        root: str = "data/torchcell/muconate_titer_ling2022",
        io_workers: int = 0,
        transform: Callable[..., Any] | None = None,
        pre_transform: Callable[..., Any] | None = None,
        **kwargs: Any,
    ) -> None:
        """Initialize; the genome is not consulted (released identifiers are stored)."""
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
        """The strain-genotype table and the Source Data workbook."""
        return [SI_STRAINS_FILENAME, SOURCE_DATA_FILENAME]

    def download(self) -> None:
        """Link the pinned mirror files into ``raw/`` after checking them."""
        _link_mirror_files(self.raw_dir, RAW_FILES)
        log.info("Ling 2022 raw artifacts linked into %s", self.raw_dir)

    def preprocess_raw(self, df: Any, preprocess: dict[str, Any] | None = None) -> Any:
        """Preprocessing is handled inside :meth:`process` for this dataset."""
        return df

    def create_experiment(self) -> None:
        """Experiment construction is handled inline in :meth:`process`."""
        raise NotImplementedError

    @post_process
    def process(self) -> None:
        """Build one titer record per released replicate and write the LMDB store."""
        verify_raw_files(self.raw_dir, {raw.filename: raw.sha256 for raw in RAW_FILES})
        n_quotes = verify_quotes()
        source_data_path = osp.join(self.raw_dir, SOURCE_DATA_FILENAME)
        rows = read_titer_rows(source_data_path)
        if len(rows) != EXPECTED_RECORDS:
            raise RuntimeError(
                f"{self.name}: parsed {len(rows)} records, expected {EXPECTED_RECORDS}"
            )

        reference_genome = assembly_reference(PARENT_STRAIN)
        shake_refs = {
            condition: _reference(
                reference_genome, shake_flask_environment(condition), self.name
            )
            for condition in _CARBON_BY_CONDITION
        }
        bio_refs = {
            bio.duration_hours: _reference(
                reference_genome, bioreactor_environment(bio.duration_hours), self.name
            )
            for bio in BIOREACTOR_BLOCKS
        }
        pub = publication()

        os.makedirs(self.preprocess_dir, exist_ok=True)
        os.makedirs(self.processed_dir, exist_ok=True)
        env, interned_env = self._open_write_lmdb(osp.join(self.processed_dir, "lmdb"))
        idx = 0
        with env.begin(write=True) as txn, interned_env.begin(write=True) as itxn:
            for row in tqdm(rows, desc="ling2022-muconate"):
                if row.format == "shake_flask":
                    environment = shake_flask_environment(row.condition)
                    reference = shake_refs[row.condition]
                else:
                    assert row.duration_hours is not None
                    environment = bioreactor_environment(row.duration_hours)
                    reference = bio_refs[row.duration_hours]
                experiment = ProductTiterExperiment(
                    dataset_name=self.name,
                    genotype=strain_genotype(row.strain),
                    environment=environment,
                    phenotype=titer_phenotype(
                        titer=row.titer,
                        titer_unit=row.titer_unit,
                        product_yield=row.product_yield,
                        replicate_id=row.replicate_id,
                        productivity=row.productivity,
                    ),
                )
                txn.put(
                    f"{idx}".encode(),
                    self._intern_record(experiment, reference, pub, itxn),
                )
                idx += 1
        env.close()
        interned_env.close()

        pd.DataFrame([row.model_dump() for row in rows]).to_csv(
            osp.join(self.preprocess_dir, "titer_rows.csv"), index=False
        )
        pd.DataFrame(
            [
                {"source": where, "count": count, "reason": reason}
                for where, count, reason in HELD_OUT
            ]
        ).to_csv(osp.join(self.preprocess_dir, "held_out.csv"), index=False)
        log.info(
            "Ling2022 muconate: %d records (%d shake-flask, %d bioreactor); %d quotes "
            "re-read verbatim from the pinned paper.md",
            idx,
            len(SHAKE_FLASK_BLOCKS) * len(_SAMPLE_LABELS),
            idx - len(SHAKE_FLASK_BLOCKS) * len(_SAMPLE_LABELS),
            n_quotes,
        )


# --------------------------------------------------------------------------- #
# Verification (L0 to L4)
# --------------------------------------------------------------------------- #
def verify_build(dataset_root: str, data_root: str | None = None) -> VerificationReport:
    """Run L0 to L4 over a built tree; the family runner adds its L4 and writes it.

    L2 compares the store with the ledger the build wrote. L4 is independent of the
    build tree: it re-reads the sha256-pinned Source Data workbook from the raw mirror
    and joins every stored titer to the cell it was read out of, by row index.
    """
    from torchcell.verification.runners import load_records

    records = load_records(dataset_root)
    ledger = pd.read_csv(
        osp.join(dataset_root, "preprocess", "titer_rows.csv"),
        float_precision="round_trip",
    )
    experiments = [record["experiment"] for record in records]
    phenotypes = [exp["phenotype"] for exp in experiments]
    source_path = raw_mirror_dir(data_root) / SOURCE_DATA_REL
    check_manifest_pin(
        SOURCE_DATA_REL,
        manifest_sha256(load_manifest(data_root), SOURCE_DATA_REL),
        SOURCE_DATA_SHA256,
    )
    in_release_order = read_titer_rows(str(source_path))
    # The store is keyed by the decimal row index, and LMDB iterates keys as bytes.
    store_order = sorted(range(len(in_release_order)), key=lambda i: str(i).encode())
    released = [in_release_order[i] for i in store_order]
    ledger = ledger.iloc[store_order[: len(ledger)]]
    report = VerificationReport(
        dataset_name=MuconateTiterLing2022Dataset.__name__,
        provenance=Provenance(
            source_uri=SOURCE_DATA_REL,
            citation_key=CITATION_KEY,
            sha256=SOURCE_DATA_SHA256,
            method=(
                "muconate titer by UHPLC-DAD at 265 nm, one record per released "
                "replicate: the selected (maximum) muconate in mM and its molar yield "
                "from each shake-flask Yield calculation block, and the final muconate "
                "in g/L with yield and productivity per bioreactor"
            ),
            page="Source Data: Figures 1c, 2c, 2d, 4g-i, 5a-c; Suppl. Figures 6g-j, "
            "10a-e, 11d-f",
            retrieved=SOURCE_DATA_RETRIEVED_AT,
        ),
    )
    report.add(l0_structural(experiments, ProductTiterExperiment.model_validate))
    report.add(l1_count(len(records), EXPECTED_RECORDS))
    report.add(l2_value_fidelity([p["titer"] for p in phenotypes], minimum=0.0))
    report.add(
        l2_cross_method(
            [float(p["titer"]) for p in phenotypes],
            [float(value) for value in ledger["titer"]],
            tol=0.0,
        )
    )
    report.add(
        l3_convention(
            "every_titer_is_on_the_unit_its_block_released",
            [p["titer_unit"] for p in phenotypes]
            == [row.titer_unit.value for row in released],
            detail="shake-flask blocks release mM and bioreactor blocks g/L; no "
            "source value was scaled",
        )
    )
    report.add(
        l3_convention(
            "every_record_is_one_replicate_with_typed_absent_uncertainty",
            all(
                p["n_samples"] == 1
                and p["titer_uncertainty"] is None
                and p["titer_uncertainty_type"] is None
                and {"titer_uncertainty", "titer_uncertainty_type"}
                <= {gap["field"] for gap in p["provenance_gaps"]}
                for p in phenotypes
            )
            and [p["replicate_id"] for p in phenotypes]
            == [row.replicate_id for row in released],
            detail="each released sample or reactor is its own record; a single "
            "measurement has no dispersion of its own",
        )
    )
    report.add(
        l3_convention(
            "productivity_is_stored_exactly_where_the_release_carries_one",
            [p["productivity"] for p in phenotypes]
            == [row.productivity for row in released],
            detail="only the bioreactor blocks release a volumetric productivity; the "
            "shake-flask records carry a typed gap",
        )
    )
    report.add(
        l2_cross_method(
            [float(p["product_yield"]) for p in phenotypes],
            [float(row.product_yield) for row in released],
            tol=0.0,
        )
    )
    report.add(
        l4_cross_source(
            [
                (
                    (row.source, row.strain, row.condition, row.replicate_id),
                    float(p["titer"]),
                    float(row.titer),
                )
                for p, row in zip(phenotypes, released, strict=True)
            ],
            tol=0.0,
        )
    )
    return report
