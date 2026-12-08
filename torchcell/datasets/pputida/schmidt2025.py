# torchcell/datasets/pputida/schmidt2025
# [[torchcell.datasets.pputida.schmidt2025]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/datasets/pputida/schmidt2025
# Test file: tests/torchcell/datasets/pputida/test_schmidt2025.py
"""Schmidt 2025: 3-hydroxyacid production by engineered type I PKS in P. putida.

Schmidt et al. 2025 (Metab. Eng. Commun. e00261, doi:10.1016/j.mec.2025.e00261)
established P. putida KT2440 as a host for an engineered lipomycin synthase (LipPKS)
and improved 3-hydroxyacid titers by RB-TnSeq-guided deletions of the branched-chain
acyl-CoA dehydrogenases. The paper releases three kinds of quantitative data, and this
module measured each against what is already served before writing anything:

- **RB-TnSeq fitness: NOT a loader here.** The Results and Methods state that the
  branched-chain amino-acid carbon-source BarSeq screen's "full dataset can be accessed
  through the public version of the Fitness Browser (https://fit.genomics.lbl.gov)" and
  "fitness data is publicly available at http://fit.genomics.lbl.gov". The paper
  deposits no per-gene fitness file with the article (the SI is plasmid/strain tables and
  figure images only). Fitness Browser KT2440 experiments keyed by publication are the
  domain of ``FitnessBrowserPutidaDataset``; loading a second copy here would duplicate
  content the graph already serves (the Thompson 2019 valerolactam precedent, whose
  RB-TnSeq half is likewise subsumed). Nothing is deposited or loaded for it.

- **Reporter assays (indigoidine, flaviolin): NOT stored.** Fig. 1a's indigoidine
  signal (a BpsA proxy for PPTase activity) and Fig. 3b's flaviolin signal (an RppA
  proxy for malonyl-CoA availability) are released only as OD600-normalized absorbance
  in arbitrary units, not as product amounts, and the text states one absolute number
  for either (indigoidine 5.8 a.u.). They are not 3-hydroxyacid product titers and are
  recorded in the build accounting as not-stored.

- **3-hydroxyacid product titers: one dataset class,
  :class:`ThreeHydroxyacidTiterSchmidt2025Dataset`.** The titer figures (Figs. 1b, 4a,
  4b, Supplementary Fig. 2) have no source-data file; the only absolute titers the paper
  states numerically are in the Results prose (the Banerjee 2024 / Thompson 2019 pattern
  of storing the body-stated titers). Three single-product titers are stated with their
  replicate spread and are stored:

    1. 3H4MHA 6.4 +- 0.2 mg/L, mM9+Ile+Gln (media optimization, base AnsM8-AT producer).
    2. 3H4MPA 5.5 +- 0.1 mg/L, mM9+Ile+Gln (same strain and medium).
    3. 3H4MHA 2.5 +- 0.1 mg/L, strain dPP_0642 dPP_2216 dPP_3492 dPP_4064, mM9+Val+Gln.

  The "combined polyketide titer of 18.2 +- 0.1 mg/L" is a SUM of two products, not a
  single-product titer, and its per-product parts are released only as Fig. 4b bars, so
  it is not stored (recorded in the accounting). Every per-strain, per-condition bar of
  Figs. 1b/4a/4b and the Supplementary Fig. 2 time course is likewise unreleased as a
  number.

THE GENOTYPE IS STORED AS THE PAPER AND SI RELEASE IT, verbatim, and the genome is never
consulted to key it (constitution principle 2). The deletions are released as KT2440
locus tags (``PP_2216``, ``PP_3492``, ``PP_4064``, ``PP_0642``) and stored verbatim in
the ``pputida_kt2440_locus_tag`` namespace. Every strain is a derivative of the polyAttB
chassis AG5577, which the SI defines as KT2440 "with three triple attB sites replacing
PP_4740 and PP_2876 and integrated between PP_4217/PP_4218": the two replaced ORFs are
stored as chassis deletions on every record, and the third (intergenic) landing pad
removes no gene and is recorded in the accounting rather than as a perturbation. The
engineered LipPKS (``lipPks1(AnsM8-AT)-TE``) is one chromosomally integrated
heterologous-pathway perturbation; its construct sequence is deposited only in the JBEI
registry (folder 887), so ``placement`` is a typed gap.

THE MEDIA-OPTIMIZATION SENTENCES NAME NO STRAIN. Records 1 and 2 are the baseline
AnsM8-AT LipPKS producer carried forward from Results 2.3 (the best AT-exchange mutant;
SI Table 2, JPUB_026117), which is the only general 3-hydroxyacid producer in the
non-deletion background. This narrative-supported assignment is recorded in the build
accounting; the sentence itself states only the medium and the titer.

QUOTES. Every titer, dose and condition quotes the sha256-pinned MinerU OCR of the
published PDF: the article body (``paper.md``) and the Supplementary Information
(``si/si1.md``), both in the key's library mirror and deposited into the raw mirror by
:func:`deposit_raw_mirror`. The deletion locus tags are written with an escaped
underscore in the article body and a plain underscore in the SI (the OCR escapes the
underscore in running text); both forms are quoted verbatim.
"""

from __future__ import annotations

import hashlib
import logging
import os
import os.path as osp
import re
import shutil
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path
from typing import Any, ClassVar, Literal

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
    verify_sha256,
)
from torchcell.datamodels.compound_identity import resolved_compound
from torchcell.datamodels.schema import (
    BacterialGeneNamespace,
    BacterialReferenceStrain,
    Concentration,
    ConcentrationUnit,
    CultureEnvironment,
    CultureFormat,
    DeletionStrainPerturbation,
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
    ProductTiterExperiment,
    ProductTiterExperimentReference,
    ProductTiterPhenotype,
    Publication,
    SampleUnit,
    SmallMoleculePerturbation,
    Temperature,
    UncertaintyType,
)
from torchcell.datasets.bacteria_common import assembly_reference
from torchcell.datasets.dataset_registry import register_dataset
from torchcell.literature.manifest import (
    ROLE_PAPER_OCR,
    ROLE_SI_OCR,
    ArtifactRecord,
    Manifest,
    ProcessingRecord,
)
from torchcell.verification.levels import (
    l0_structural,
    l1_count,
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

CITATION_KEY = "schmidtEngineeringPseudomonasPutida2025"
DOI = "10.1016/j.mec.2025.e00261"
TITLE = (
    "Engineering Pseudomonas putida for production of 3-hydroxyacids using hybrid "
    "type I polyketide synthases"
)
RAW_DIR_REL = f"torchcell-raw/{CITATION_KEY}"

#: The article-body OCR every titer and condition quotes.
PAPER_MD = "paper.md"
PAPER_MD_SHA256 = "8afe790275aecfecd9ba518ce48d415fffec4bd746030035dc79e84d44f92350"
#: The Supplementary Information OCR (plasmid and strain tables) the genotype quotes.
SI_MD = "si/si1.md"
SI_MD_SHA256 = "b15526114101eef9bf43a1ed771799b6bc0d939fb78fe61a6798cd3918e437d3"
#: The raw-mirror PDFs the OCR is derived from, pinned by the pipeline's manifest.
PAPER_PDF = "paper.pdf"
PAPER_PDF_SHA256 = "e9b6ef74c6c407e23ae6bb8788364e65e400759b77409a428ef8ca0f11cf4263"
SI_PDF = "si/si1.pdf"
SI_PDF_SHA256 = "527c94e80c4bb9b58a4aa945844eb9e8b9da9b282c58a4c42e8253e87cc4d069"
#: MinerU OCR provenance (paper_ocr_provenance.json), for the deposited OCR records.
MINERU_VERSION = "4.2.3"
OCR_RETRIEVED_AT = "2026-12-07"

KT2440_NAMESPACE: BacterialGeneNamespace = "pputida_kt2440_locus_tag"
PARENT_STRAIN: BacterialReferenceStrain = "KT2440"

_METHODS_MEDIA = "Methods 4.1, 'Chemicals, media and culture conditions'"
_METHODS_LCMS = "Methods 4.6, 'Polyketide production and LC-MS analysis'"
_RESULTS_MEDIA = "Results 2.5, 'Media optimization and strain assessment'"
_RESULTS_AT = "Results 2.3, 'Production of des-methyl 3-hydroxyacids'"
_RESULTS_INTRO = "Results 2.1 / Introduction"
_SI_STRAINS = "Supplementary Table 2, 'Strains used in this study'"

QUANTIFICATION_METHOD = "LC-MS"
N_REPLICATES = 3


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
            method="MinerU OCR of the published PDF (mirror), article body",
            page=page,
        ),
    )


def _si(value: Any, quote: str, *, page: str, note: str | None = None) -> SourcedValue:
    """Bind a value to a verbatim quote in the pinned ``si/si1.md`` OCR mirror."""
    return SourcedValue(
        value=value,
        quote=quote,
        note=note,
        provenance=Provenance(
            source_uri=SI_MD,
            citation_key=CITATION_KEY,
            sha256=SI_MD_SHA256,
            method="MinerU OCR of the Supplementary Information PDF (mirror)",
            page=page,
        ),
    )


# -- quotes, verbatim in the pinned OCR -- #
_Q_3H4MHA_64 = "6.4 ± 0.2 mg/L in mM9+Ile + Gln"
_Q_3H4MPA_55 = (
    "isobutyryl-based polyketide 3H4MPA (5.5 ± 0.1 mg/L) without the supplementation "
    "of L-valine"
)
_Q_3H4MHA_25 = (
    "The final strain ΔPP\\_0642ΔPP\\_2216ΔPP\\_3492ΔPP\\_4064 achieved the highest "
    "titer of 2.5 ± 0.1 mg/L 3H4MHA."
)
_Q_COMBINED = "With a combined polyketide titer of 18.2 ± 0.1 mg/L"
_Q_GLUCOSE = "and 100 mM glucose"
_Q_SUPPLEMENTS = (
    "supplemented with 10 mM L-glutamine and 20 mM L-valine or L-isoleucine"
)
_Q_TEMPERATURE = "temperature for P. putida cultures was set to 30 °C"
_Q_SHAKING = "The shaking speed was maintained at 200 rpm"
_Q_VESSEL = "Main cultures of P. putida were either grown in 30 mL glass tubes or 24-well plates"
_Q_48H = "After 48 h of growth, samples were harvested"
_Q_LCMS = "A detailed LC-MS method has been described previously"
_Q_N3 = "Error bars represent the standard deviation of n = 3."
_Q_ANSM8 = "best-performing AT-exchanged mutant contained the AnsM8- AT"
_Q_AT_JUNCTION = (
    "AT-exchanges were performed using the updated domain boundaries (us3/ds44)"
)
_Q_LIPPKS = "lipomycin synthase of Streptomyces aureofaciens Tü117 (LipPKS)"
_Q_MM9_SALTS1 = "13.56 $\\mathrm{g / LNa_2HPO_4}$"
_Q_MM9_SALTS1B = "$6\\mathrm{g / LKH_2PO_4}$"
_Q_MM9_SALTS2 = (
    "2 mM MgSO4, 100 μM $\\mathrm{CaCl}_{2}$ and 18 μM $\\mathrm{FeSO_{4},}$"
)
_Q_MM9_SALTS3 = "1 g/L NaCl, $2\\mathrm{g / L~NH_{4}Cl}$"
_Q_SI_LIPPKS = "BxB1 integrated pBH026 lipPks1(AnsM8-AT)-TE. pBH026 backbone excised."
_Q_SI_CHASSIS = "three triple attB sites replacing PP_4740 and PP_2876"
_Q_SI_QUAD = "P. putida AG5577ΔPP_2216ΔPP_3492ΔPP_4064ΔPP_0642"
_Q_FITNESS_BROWSER = (
    "The full dataset can be accessed through the public version of the Fitness Browser"
)

FITNESS_BROWSER_URL = "https://fit.genomics.lbl.gov"
JBEI_REGISTRY_URL = "https://public-registry.jbei.org/folders/887"


# --------------------------------------------------------------------------- #
# Media: the modified M9 (mM9) this paper's Methods state component by component
# --------------------------------------------------------------------------- #
def _mm9_component(
    name: str,
    role: MediaComponentRole,
    value: float,
    unit: ConcentrationUnit,
    quote: str,
) -> MediaComponent:
    """One stated mM9 salt, bound to a verbatim Methods 4.1 quote."""
    return MediaComponent(
        compound=resolved_compound(name),
        role=role,
        concentration=Concentration(value=value, unit=unit),
        provenance=[_paper(value, quote, page=_METHODS_MEDIA)],
    )


_GL = ConcentrationUnit.g_per_l
_MM = ConcentrationUnit.millimolar
_UM = ConcentrationUnit.micromolar

#: The carbon-free mM9 base: Methods 4.1 states every salt. Glucose (100 mM), the
#: nitrogen glutamine and the branched-chain amino acid are the varied additions and
#: travel on the environment, not the base medium, so the base stays joinable at
#: ``base_medium == "M9"``. Kept OUT of ``MEDIA_LIBRARY`` (the Thompson 2019 and Ishii
#: 2007 inline pattern): it is one paper's recipe, not a shared library medium.
MM9_SCHMIDT2025 = Media(
    name="modified M9 minimal medium (mM9), carbon source omitted (Schmidt 2025)",
    state="liquid",
    is_synthetic=True,
    base_medium="M9",
    components=[
        _mm9_component(
            "disodium hydrogen phosphate",
            MediaComponentRole.buffer,
            13.56,
            _GL,
            _Q_MM9_SALTS1,
        ),
        _mm9_component(
            "potassium dihydrogen phosphate",
            MediaComponentRole.buffer,
            6.0,
            _GL,
            _Q_MM9_SALTS1B,
        ),
        _mm9_component(
            "sodium chloride", MediaComponentRole.bulk_salt, 1.0, _GL, _Q_MM9_SALTS3
        ),
        _mm9_component(
            "ammonium chloride",
            MediaComponentRole.nitrogen_source,
            2.0,
            _GL,
            _Q_MM9_SALTS3,
        ),
        _mm9_component(
            "magnesium sulfate", MediaComponentRole.bulk_salt, 2.0, _MM, _Q_MM9_SALTS2
        ),
        _mm9_component(
            "calcium chloride", MediaComponentRole.bulk_salt, 100.0, _UM, _Q_MM9_SALTS2
        ),
        _mm9_component(
            "iron(II) sulfate",
            MediaComponentRole.trace_element,
            18.0,
            _UM,
            _Q_MM9_SALTS2,
        ),
    ],
    dropout_roles=[MediaComponentRole.carbon_source],
    provenance=[
        _paper(
            "mM9",
            "The mM9 medium consists of 13.56",
            page=_METHODS_MEDIA,
            note="the 20-100 mM glucose carbon source, 10 mM L-glutamine and the 20 mM "
            "branched-chain amino acid are the varied additions and are carried on the "
            "environment; the carbon-source role is a declared dropout of the base",
        )
    ],
)


# --------------------------------------------------------------------------- #
# Genotype: stored as the paper and SI release it (locus tags, verbatim)
# --------------------------------------------------------------------------- #
#: AG5577 polyAttB chassis: the two ORFs the SI states are replaced by attB landing pads.
#: The third landing pad is intergenic (between PP_4217/PP_4218) and removes no gene.
CHASSIS_DELETIONS: tuple[str, ...] = ("PP_4740", "PP_2876")
#: The strain-specific acyl-CoA-dehydrogenase / transporter deletions, released as tags.
ACDH_DELETIONS: tuple[str, ...] = ("PP_0642", "PP_2216", "PP_3492", "PP_4064")

LIPPKS_CONSTRUCT = "pBH026 lipPks1(AnsM8-AT)-TE"
LIPPKS_PATHWAY = "engineered lipomycin PKS (LipPKS) 3-hydroxyacid biosynthesis"
LIPPKS_SOURCE_ORGANISM = "Streptomyces aureofaciens Tü117"
LIPPKS_VARIANT = "AnsM8-AT acyl-transferase domain exchange (us3/ds44 boundaries) with EryM6-TE fusion"
LIPPKS_PROMOTER = "LlacO1 (constitutive after BEDEX backbone excision)"

_PLACEMENT_GAP_NOTE = (
    "the engineered LipPKS construct sequence is deposited only in the JBEI registry "
    f"(folder 887, {JBEI_REGISTRY_URL}); no construct map is released with the article "
    "and the SI (Supplementary Table 1) states only the plasmid description, so the "
    "placement pointer is a typed absence"
)


def _placement_gap() -> ProvenanceGap:
    """The typed absence of a construct sequence for the LipPKS cassette."""
    return ProvenanceGap(
        field="placement",
        reason=ProvenanceGapReason.not_released_by_primary,
        looked_in=Provenance(
            source_uri=SI_MD,
            citation_key=CITATION_KEY,
            sha256=SI_MD_SHA256,
            method="MinerU OCR of the Supplementary Information PDF (mirror)",
            page="Supplementary Table 1, 'Plasmids used in this study'",
        ),
        note=_PLACEMENT_GAP_NOTE,
    )


def _deletion(tag: str, cassette: str | None) -> DeletionStrainPerturbation:
    """One released locus-tag deletion, stored verbatim in the KT2440 namespace."""
    return DeletionStrainPerturbation(
        systematic_gene_name=tag,
        perturbed_gene_name=tag,
        gene_namespace=KT2440_NAMESPACE,
        cassette=cassette,
        collection=None,
    )


def _lippks() -> HeterologousPathwayPerturbation:
    """The engineered LipPKS, one chromosomally integrated heterologous perturbation."""
    return HeterologousPathwayPerturbation(
        systematic_gene_name="lipPks1(AnsM8-AT)-TE",
        perturbed_gene_name="lipPks1",
        gene_namespace=KT2440_NAMESPACE,
        pathway_name=LIPPKS_PATHWAY,
        source_organism=LIPPKS_SOURCE_ORGANISM,
        is_heterologous=True,
        localization=Localization.chromosomal_integration,
        construct_name=LIPPKS_CONSTRUCT,
        integration_locus="AG5577 BxB1 attB landing pad",
        promoter_name=LIPPKS_PROMOTER,
        copy_number=1.0,
        variant=LIPPKS_VARIANT,
        placement=None,
        provenance_gaps=[_placement_gap()],
    )


def strain_genotype(acdh_deletions: tuple[str, ...]) -> Genotype:
    """The genotype of one strain: chassis deletions, the LipPKS, then any ACDH deletions.

    Every strain derives from the AG5577 polyAttB chassis, so the two chassis deletions
    and the AnsM8-AT LipPKS ride on every record; ``acdh_deletions`` is empty for the
    baseline media-optimization producer and the four RB-TnSeq-identified tags for the
    final strain.
    """
    perturbations: list[Any] = [
        _deletion(tag, cassette="triple attB site (AG5577 polyAttB chassis)")
        for tag in CHASSIS_DELETIONS
    ]
    perturbations.append(_lippks())
    perturbations.extend(_deletion(tag, cassette=None) for tag in acdh_deletions)
    return Genotype(perturbations=perturbations)


# --------------------------------------------------------------------------- #
# Environment
# --------------------------------------------------------------------------- #
def publication() -> Publication:
    """This paper, by DOI (the mirror manifest records no PubMed id)."""
    return Publication(doi=DOI, doi_url=f"https://doi.org/{DOI}")


def _dose(
    name: str, value: float, unit: ConcentrationUnit
) -> SmallMoleculePerturbation:
    """One added small molecule at a stated dose, through the shared compound layer."""
    return SmallMoleculePerturbation(
        compound=resolved_compound(name),
        concentration=Concentration(value=value, unit=unit),
    )


def production_environment(bcaa: str) -> CultureEnvironment:
    """The mM9 + 100 mM glucose + 10 mM L-glutamine + 20 mM ``bcaa`` production culture.

    A ``CultureEnvironment`` because ``ProductTiterExperiment.environment`` is annotated
    as one. Glucose is the carbon source (a physical factor naming the molecule and its
    dose); L-glutamine and the 20 mM branched-chain amino acid are the two stated
    additions. The vessel is a disjunction the Methods never resolve (30 mL glass tube
    OR 24-well plate), so it is a typed gap.
    """
    return CultureEnvironment(
        media=MM9_SCHMIDT2025,
        temperature=Temperature(value=30.0),
        culture_format=CultureFormat(
            vessel=None,
            working_volume_ul=None,
            shaking_rpm=200.0,
            endpoint=None,
            provenance=[_paper(200.0, _Q_SHAKING, page=_METHODS_MEDIA)],
            provenance_gaps=[
                ProvenanceGap(
                    field="vessel",
                    reason=ProvenanceGapReason.not_reported_by_primary,
                    note="Methods 4.1 states the vessel as a disjunction ('"
                    + _Q_VESSEL
                    + "') and never says which main culture used which, so the slot "
                    "stays empty rather than borrowing one",
                )
            ],
        ),
        perturbations=[
            EnvironmentPhysicalPerturbation(
                factor=PhysicalFactor.carbon_source,
                magnitude=Concentration(value=100.0, unit=ConcentrationUnit.millimolar),
                agent=resolved_compound("D-glucose"),
            ),
            _dose("L-glutamine", 10.0, ConcentrationUnit.millimolar),
            _dose(bcaa, 20.0, ConcentrationUnit.millimolar),
        ],
        aerobicity="aerobic",
        duration_hours=48.0,
    )


# --------------------------------------------------------------------------- #
# Phenotype
# --------------------------------------------------------------------------- #
def _titer_phenotype(
    product_name: str, titer: float, sd: float
) -> ProductTiterPhenotype:
    """One stated titer in ``ug/mL`` (1 mg/L == 1 ug/mL, no arithmetic), with its SD.

    The error bars of the titer figures are "the standard deviation of n = 3" (Figs. 1
    and 4 captions), and the three stored titers each print a +- number, so the released
    uncertainty is a ``sample_sd`` over three biological replicates. Yield and
    productivity are released for no strain and are typed gaps.
    """
    return ProductTiterPhenotype(
        product=resolved_compound(product_name),
        titer=titer,
        titer_unit=ConcentrationUnit.ug_per_ml,
        titer_uncertainty=sd,
        titer_uncertainty_type=UncertaintyType.sample_sd,
        n_samples=N_REPLICATES,
        sample_unit=SampleUnit.biological_replicate,
        quantification_method=QUANTIFICATION_METHOD,
        provenance_gaps=[
            ProvenanceGap(
                field=field,
                reason=ProvenanceGapReason.not_reported_by_primary,
                note="no yield on substrate and no volumetric productivity is released "
                "for any strain or condition",
            )
            for field in (
                "product_yield",
                "product_yield_unit",
                "productivity",
                "productivity_unit",
            )
        ],
    )


def _reference_phenotype(product_name: str) -> ProductTiterPhenotype:
    """The parent-strain reference: a null titer, because the paper releases no number.

    The wild type without the heterologous LipPKS makes no 3-hydroxyacid, but the paper
    states no reference titer for the parent in any medium (3H4MHA is only ever called
    'undetectable in LB + Val', a different medium). ``titer`` is therefore a typed gap,
    never a substituted zero or a family member's value.
    """
    return ProductTiterPhenotype(
        product=resolved_compound(product_name),
        titer=None,
        titer_unit=ConcentrationUnit.ug_per_ml,
        quantification_method=QUANTIFICATION_METHOD,
        provenance_gaps=[
            ProvenanceGap(
                field="titer",
                reason=ProvenanceGapReason.not_reported_by_primary,
                note="the paper releases no reference-strain product titer as a number; "
                "3H4MHA is stated only as 'undetectable in LB + Val', a different "
                "medium, so the reference's titer is a typed absence",
            )
        ],
    )


# --------------------------------------------------------------------------- #
# The three released titers
# --------------------------------------------------------------------------- #
class TiterRow(BaseModel):
    """One released single-product 3-hydroxyacid titer: its strain, medium and value."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    key: str
    product_name: str
    titer_mg_per_l: float
    sd_mg_per_l: float
    bcaa: str
    acdh_deletions: tuple[str, ...]
    quote: str
    page: str


TITER_ROWS: tuple[TiterRow, ...] = (
    TiterRow(
        key="3h4mha_mm9_ile_base",
        product_name="3-hydroxy-4-methylhexanoic acid",
        titer_mg_per_l=6.4,
        sd_mg_per_l=0.2,
        bcaa="L-isoleucine",
        acdh_deletions=(),
        quote=_Q_3H4MHA_64,
        page=_RESULTS_MEDIA,
    ),
    TiterRow(
        key="3h4mpa_mm9_ile_base",
        product_name="3-hydroxy-4-methylpentanoic acid",
        titer_mg_per_l=5.5,
        sd_mg_per_l=0.1,
        bcaa="L-isoleucine",
        acdh_deletions=(),
        quote=_Q_3H4MPA_55,
        page=_RESULTS_MEDIA,
    ),
    TiterRow(
        key="3h4mha_mm9_val_quad",
        product_name="3-hydroxy-4-methylhexanoic acid",
        titer_mg_per_l=2.5,
        sd_mg_per_l=0.1,
        bcaa="L-valine",
        acdh_deletions=ACDH_DELETIONS,
        quote=_Q_3H4MHA_25,
        page=_RESULTS_MEDIA,
    ),
)

EXPECTED_RECORDS = len(TITER_ROWS)


# --------------------------------------------------------------------------- #
# Raw mirror
# --------------------------------------------------------------------------- #
def _data_root() -> str:
    """``DATA_ROOT`` from the environment (the mirror and the build tree live there)."""
    return os.environ["DATA_ROOT"]


def raw_mirror_dir(data_root: str | None = None) -> Path:
    """``$DATA_ROOT/torchcell-raw/<citation key>``."""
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


def _ocr_record(relpath: str, dest: Path, role: str) -> ArtifactRecord:
    """The manifest record of one deposited OCR file, derived from ``paper.pdf``."""
    return ArtifactRecord(
        path=relpath,
        role=role,
        bytes=dest.stat().st_size,
        sha256=_sha256(dest),
        source=f"derived from {SI_PDF if 'si' in relpath else PAPER_PDF} via MinerU OCR",
        processing=ProcessingRecord(
            processor="torchcell.literature.ocr.ocr_pdf",
            tool="mineru",
            version=MINERU_VERSION,
            params={"tier": "standard", "method": "auto", "dpi": 200},
            input_sha256=[SI_PDF_SHA256 if "si" in relpath else PAPER_PDF_SHA256],
        ),
    )


def deposit_raw_mirror(data_root: str | None = None) -> Path:
    """Deposit the consumed OCR (``paper.md``, ``si/si1.md``) into the raw mirror.

    The pipeline already deposited ``paper.pdf`` and ``si/si1.pdf`` with their retrieval
    provenance; this copies the two OCR files the loader CONSUMES from the library mirror
    beside them and rewrites ``manifest.json`` to add their records, preserving every
    existing record exactly. Idempotent by sha256: an existing OCR file whose digest
    matches is left alone and a differing one raises rather than being overwritten.
    """
    library = library_mirror_dir(data_root)
    root = raw_mirror_dir(data_root)
    pins = (
        (PAPER_MD, PAPER_MD_SHA256, ROLE_PAPER_OCR),
        (SI_MD, SI_MD_SHA256, ROLE_SI_OCR),
    )
    for relpath, expected, _role in pins:
        verify_sha256(library / relpath, expected)
    manifest = Manifest.model_validate_json((root / "manifest.json").read_text())
    existing = {record.path for record in manifest.files}
    new_records: list[ArtifactRecord] = []
    for relpath, expected, role in pins:
        dest = root / relpath
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists():
            if _sha256(dest) != expected:
                raise RuntimeError(f"{dest} exists with a different sha256; refusing")
        else:
            shutil.copy2(library / relpath, dest)
        if relpath not in existing:
            new_records.append(_ocr_record(relpath, dest, role))
    manifest.files = list(manifest.files) + new_records
    (root / "manifest.json").write_text(manifest.model_dump_json(indent=2))
    return root


def load_manifest(data_root: str | None = None) -> Manifest:
    """Read the raw mirror's ``manifest.json``."""
    return Manifest.model_validate_json(
        (raw_mirror_dir(data_root) / "manifest.json").read_text()
    )


def manifest_sha256(manifest: Manifest, relpath: str) -> str:
    """The recorded sha256 of one mirror file."""
    for record in manifest.files:
        if record.path == relpath:
            return record.sha256
    raise KeyError(f"{relpath} is not in the raw-mirror manifest")


def _link_mirror_files(raw_dir: str, pins: Iterable[tuple[str, str, str]]) -> None:
    """Link each pinned raw-mirror file into ``raw/`` after checking it against manifest."""
    data_root = _data_root()
    manifest = load_manifest(data_root)
    os.makedirs(raw_dir, exist_ok=True)
    for relpath, filename, expected in pins:
        check_manifest_pin(relpath, manifest_sha256(manifest, relpath), expected)
        src = raw_mirror_dir(data_root) / relpath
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


#: Quotes that live in the Supplementary Information OCR rather than the article body.
_SI_ONLY_QUOTES: frozenset[str] = frozenset(
    {"_Q_SI_LIPPKS", "_Q_SI_CHASSIS", "_Q_SI_QUAD"}
)


def verify_quotes(data_root: str | None = None) -> int:
    """Assert every quote is verbatim in the sha256-pinned OCR it cites.

    Both OCR mirrors are hashed against their pins and each quote must be a substring of
    the one it cites. Returns the number of quotes checked.
    """
    library = library_mirror_dir(data_root)
    texts: dict[str, str] = {}
    for relpath, expected in ((PAPER_MD, PAPER_MD_SHA256), (SI_MD, SI_MD_SHA256)):
        path = library / relpath
        digest = _sha256(path)
        if digest != expected:
            raise RuntimeError(
                f"{path} hashes {digest}, not the pinned {expected}; the OCR mirror "
                "moved and every quote must be re-read before it is trusted"
            )
        texts[relpath] = path.read_text(encoding="utf-8")
    quotes = every_quote()
    missing = [
        name
        for name, quote in quotes.items()
        if quote not in texts[SI_MD if name in _SI_ONLY_QUOTES else PAPER_MD]
    ]
    if missing:
        raise RuntimeError(
            f"{len(missing)} of {len(quotes)} quotes are not verbatim in their pinned "
            f"mirror: {missing}"
        )
    return len(quotes)


# --------------------------------------------------------------------------- #
# Build accounting
# --------------------------------------------------------------------------- #
class NotStored(BaseModel):
    """One released quantity this loader does not store, with its count and reason."""

    model_config = ConfigDict(extra="forbid")

    quantity: str
    where: str
    values: int
    reason: str


def not_stored() -> tuple[NotStored, ...]:
    """Everything the release carries that no record holds, each with its count."""
    return (
        NotStored(
            quantity="the combined (3H4MPA + 3H4MHA) polyketide titer, 18.2 mg/L",
            where="Results 2.5 (Fig. 4b)",
            values=1,
            reason="a SUM of two products, not a single-product titer; its per-product "
            "parts are released only as Fig. 4b bars, so storing the sum would state a "
            "measurement with no single compound",
        ),
        NotStored(
            quantity="the indigoidine (BpsA) and flaviolin (RppA) reporter signals",
            where="Figs. 1a and 3b",
            values=0,
            reason="released as OD600-normalized absorbance in arbitrary units, a PPTase "
            "/ malonyl-CoA activity proxy, not a 3-hydroxyacid product titer; only one "
            "absolute number is stated (indigoidine 5.8 a.u.)",
        ),
        NotStored(
            quantity="every per-strain, per-condition titer bar and the time course",
            where="Figs. 1b, 4a, 4b and Supplementary Fig. 2",
            values=0,
            reason="released as bars and a curve with no companion source-data file; "
            "reading a value off a bar is forbidden, so the count of unreleased values "
            "is not knowable from our documentation",
        ),
        NotStored(
            quantity="the third AG5577 attB landing pad (between PP_4217/PP_4218)",
            where="Supplementary Table 2",
            values=0,
            reason="an intergenic insertion that removes no gene, so it is not a "
            "deletion perturbation; the two attB-replaced ORFs (PP_4740, PP_2876) are "
            "stored as chassis deletions",
        ),
        NotStored(
            quantity="the branched-chain amino-acid carbon-source RB-TnSeq fitness",
            where="Results 2.2 (Fitness Browser)",
            values=0,
            reason="released only through the public Fitness Browser "
            f"({FITNESS_BROWSER_URL}); Fitness Browser KT2440 experiments keyed by "
            "publication are served by FitnessBrowserPutidaDataset, so loading a copy "
            "here would duplicate served content",
        ),
    )


class BuildAccounting(BaseModel):
    """What entered the build, what was stored, and every difference with its reason."""

    model_config = ConfigDict(extra="forbid")

    dataset: str
    source_statements: int
    candidate_records: int
    kept_records: int
    dropped_records: int
    quotes_verified: int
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
                "released single-product titer is a record, so a drop is a defect"
            )


def _write_accounting(accounting: BuildAccounting, preprocess_dir: str) -> None:
    """Write ``preprocess/build_accounting.json`` after checking it adds up."""
    accounting.check()
    os.makedirs(preprocess_dir, exist_ok=True)
    with open(osp.join(preprocess_dir, "build_accounting.json"), "w") as handle:
        handle.write(accounting.model_dump_json(indent=2))


# --------------------------------------------------------------------------- #
# The dataset
# --------------------------------------------------------------------------- #
@register_dataset
class ThreeHydroxyacidTiterSchmidt2025Dataset(ExperimentDataset):
    """Schmidt 2025 3-hydroxyacid titers: the three the article body states numerically."""

    organism = Organism.pputida

    REFERENCE_STRAIN: ClassVar[Literal["KT2440"]] = "KT2440"

    def __init__(
        self,
        root: str = "data/torchcell/three_hydroxyacid_titer_schmidt2025",
        io_workers: int = 0,
        transform: Callable[..., Any] | None = None,
        pre_transform: Callable[..., Any] | None = None,
        **kwargs: Any,
    ) -> None:
        """Initialize; the genotype is stored verbatim, so no genome is consulted."""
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
        """The two deposited OCR artifacts the loader consumes."""
        return ["paper.md", "si1.md"]

    def download(self) -> None:
        """Link the deposited OCR artifacts into ``raw/`` after verifying their pins."""
        deposit_raw_mirror()
        _link_mirror_files(
            self.raw_dir,
            ((PAPER_MD, "paper.md", PAPER_MD_SHA256), (SI_MD, "si1.md", SI_MD_SHA256)),
        )
        log.info("Schmidt 2025 OCR artifacts linked into %s", self.raw_dir)

    @post_process
    def process(self) -> None:
        """Write one titer record per released statement; write LMDB."""
        verify_raw_files(
            self.raw_dir, {"paper.md": PAPER_MD_SHA256, "si1.md": SI_MD_SHA256}
        )
        n_quotes = verify_quotes()
        self._assert_titer_oracles()

        reference_genome = assembly_reference(PARENT_STRAIN)
        pub = publication()

        os.makedirs(self.preprocess_dir, exist_ok=True)
        os.makedirs(self.processed_dir, exist_ok=True)
        env, interned_env = self._open_write_lmdb(osp.join(self.processed_dir, "lmdb"))
        idx = 0
        with env.begin(write=True) as txn, interned_env.begin(write=True) as itxn:
            for row in tqdm(TITER_ROWS, desc="schmidt2025-titer"):
                environment = production_environment(row.bcaa)
                experiment = ProductTiterExperiment(
                    dataset_name=self.name,
                    genotype=strain_genotype(row.acdh_deletions),
                    environment=environment,
                    phenotype=_titer_phenotype(
                        row.product_name, row.titer_mg_per_l, row.sd_mg_per_l
                    ),
                )
                reference = ProductTiterExperimentReference(
                    dataset_name=self.name,
                    genome_reference=reference_genome,
                    environment_reference=environment,
                    phenotype_reference=_reference_phenotype(row.product_name),
                )
                txn.put(
                    f"{idx}".encode(),
                    self._intern_record(experiment, reference, pub, itxn),
                )
                idx += 1
        env.close()
        interned_env.close()

        pd.DataFrame([row.model_dump() for row in TITER_ROWS]).to_csv(
            osp.join(self.preprocess_dir, "titer_rows.csv"), index=False
        )
        _write_accounting(
            BuildAccounting(
                dataset=self.name,
                source_statements=len(TITER_ROWS),
                candidate_records=len(TITER_ROWS),
                kept_records=idx,
                dropped_records=len(TITER_ROWS) - idx,
                quotes_verified=n_quotes,
                not_stored=not_stored(),
                notes=(
                    "every single-product 3-hydroxyacid titer the article body states "
                    "numerically is a record; the figures have no source-data file, so "
                    "the titers are sourced constants quoting the pinned paper.md OCR",
                    "the genotype is stored as the paper and SI release it: the deletion "
                    "locus tags verbatim and the AnsM8-AT LipPKS as one chromosomally "
                    "integrated heterologous perturbation; the genome is never consulted",
                    "records 1 and 2 (media optimization) name no strain in their "
                    "sentence; the producer is the baseline AnsM8-AT LipPKS strain of "
                    "Results 2.3 (SI Table 2, JPUB_026117), carried forward as the only "
                    "general 3-hydroxyacid producer in the non-deletion background",
                    f"{n_quotes} quotes were re-read verbatim from the pinned OCR "
                    "mirrors before any value was used",
                    "the RB-TnSeq fitness half is released only on the Fitness Browser "
                    "and is served by FitnessBrowserPutidaDataset, so no copy is loaded "
                    "here (the Thompson 2019 valerolactam precedent)",
                ),
            ),
            self.preprocess_dir,
        )
        log.info(
            "Schmidt2025 titer: %d records over %d genotypes and %d products; "
            "%d quotes verbatim",
            idx,
            len({row.acdh_deletions for row in TITER_ROWS}),
            len({row.product_name for row in TITER_ROWS}),
            n_quotes,
        )

    @staticmethod
    def _assert_titer_oracles() -> None:
        """Independent checks that the stored constants are the paper's own numbers.

        Each is a relation the article states in words, recomputed from the stored
        values: if a transcription slipped, the relation breaks and the build stops.
        """
        by_key = {row.key: row for row in TITER_ROWS}
        # The three stated titers and their standard deviations, exactly.
        expected = {
            "3h4mha_mm9_ile_base": (6.4, 0.2),
            "3h4mpa_mm9_ile_base": (5.5, 0.1),
            "3h4mha_mm9_val_quad": (2.5, 0.1),
        }
        for key, (titer, sd) in expected.items():
            row = by_key[key]
            if (row.titer_mg_per_l, row.sd_mg_per_l) != (titer, sd):
                raise RuntimeError(
                    f"{key}: stored {(row.titer_mg_per_l, row.sd_mg_per_l)} is not the "
                    f"stated {(titer, sd)}"
                )
        # In mM9+Ile+Gln the paper states 3H4MHA above 3H4MPA (6.4 vs 5.5).
        if (
            by_key["3h4mha_mm9_ile_base"].titer_mg_per_l
            <= by_key["3h4mpa_mm9_ile_base"].titer_mg_per_l
        ):
            raise RuntimeError(
                "in mM9+Ile+Gln the stored 3H4MHA titer is not above the 3H4MPA titer, "
                "which the paper states (6.4 vs 5.5 mg/L)"
            )
        # The final strain is the four-deletion strain, in a valine medium.
        quad = by_key["3h4mha_mm9_val_quad"]
        if quad.acdh_deletions != ACDH_DELETIONS or quad.bcaa != "L-valine":
            raise RuntimeError(
                "the final-strain record is not the four-deletion strain in a valine "
                "medium, which the paper states"
            )

    def preprocess_raw(self, df: Any, preprocess: dict[str, Any] | None = None) -> Any:
        """No tabular preprocessing: the titers are sourced constants, not a data file."""
        return df

    def create_experiment(self) -> None:
        """Records are written by :meth:`process`; the hook exists for the base class."""
        raise NotImplementedError(
            "ThreeHydroxyacidTiterSchmidt2025Dataset writes its records in process()"
        )


# --------------------------------------------------------------------------- #
# Verification (L0 to L4)
# --------------------------------------------------------------------------- #
#: Each stored titer, keyed by the (product, perturbation count) its record carries,
#: is traced back to the article-body sentence that states it numerically.
_TITER_QUOTE_RE = re.compile(r"([0-9]+(?:\.[0-9]+)?)\s*±\s*[0-9.]+\s*mg/L")


def _row_titer_from_quote(quote: str) -> float:
    """Re-read a row's titer out of the sentence it quotes, in mg/L."""
    match = _TITER_QUOTE_RE.search(quote)
    if match is None:
        raise AssertionError(f"no 'N +/- M mg/L' figure in the quote: {quote!r}")
    return float(match.group(1))


def _results_prose_l4(records: Sequence[dict[str, Any]], data_root: str | None) -> Any:
    """L4: the stored titers re-derived from the pinned paper.md Results sentences.

    This is a genuine cross-source join: the number stored in LMDB is matched to its
    record's released sentence, which is then re-read verbatim out of the sha256-pinned
    article-body OCR and its ``N +/- M mg/L`` figure extracted independently. A stored
    titer that does not equal the figure its own source sentence states is a mismatch.
    """
    library = library_mirror_dir(data_root)
    paper_path = library / PAPER_MD
    digest = _sha256(paper_path)
    if digest != PAPER_MD_SHA256:
        raise RuntimeError(
            f"{paper_path} hashes {digest}, not the pinned {PAPER_MD_SHA256}; the OCR "
            "mirror moved and L4 cannot trust it"
        )
    text = paper_path.read_text(encoding="utf-8")
    by_shape = {
        (row.product_name, len(strain_genotype(row.acdh_deletions))): row
        for row in TITER_ROWS
    }
    shared: list[tuple[Any, float, float]] = []
    for record in records:
        experiment = record["experiment"]
        phenotype = experiment["phenotype"]
        shape = (
            phenotype["product"]["name"],
            len(experiment["genotype"]["perturbations"]),
        )
        row = by_shape[shape]
        if row.quote not in text:
            raise AssertionError(
                f"the row {row.key} sentence is not verbatim in the pinned paper.md"
            )
        shared.append(
            (row.key, float(phenotype["titer"]), _row_titer_from_quote(row.quote))
        )
    if len(shared) != len(TITER_ROWS):
        raise AssertionError(
            f"{len(shared)} records for {len(TITER_ROWS)} stated titers"
        )
    return l4_cross_source(shared, tol=1e-9).model_copy(
        update={"name": "stored_titer_vs_results_prose"}
    )


def verify_build(dataset_root: str, data_root: str | None = None) -> VerificationReport:
    """Run L0 to L4 over the built titer tree and write its report.

    There is no ``run_product_titer`` runner in this module, so the levels are assembled
    here as the sibling Kang 2026 and Thompson 2019 loaders do. L4 re-reads the pinned
    article-body OCR and joins each stored titer back to the Results sentence that states
    it, which is the only release these numbers have (the figures have no source-data
    file).
    """
    from torchcell.verification.runners import load_records

    records = load_records(dataset_root)
    experiments = [record["experiment"] for record in records]
    phenotypes = [exp["phenotype"] for exp in experiments]
    report = VerificationReport(
        dataset_name=ThreeHydroxyacidTiterSchmidt2025Dataset.__name__,
        provenance=Provenance(
            source_uri=PAPER_MD,
            citation_key=CITATION_KEY,
            sha256=PAPER_MD_SHA256,
            method=(
                "single-product 3-hydroxyacid titer in mg/L by LC-MS, stored verbatim "
                "as ug/mL: the three titers the article body states numerically, each a "
                "sourced constant quoting the pinned paper.md OCR"
            ),
            page=_RESULTS_MEDIA,
            retrieved=OCR_RETRIEVED_AT,
        ),
    )
    report.add(l0_structural(experiments, ProductTiterExperiment.model_validate))
    report.add(l1_count(len(records), EXPECTED_RECORDS))
    report.add(l2_value_fidelity([p["titer"] for p in phenotypes], minimum=0.0))
    report.add(
        l3_convention(
            "titer_unit_is_the_sources_mg_per_l_as_ug_per_ml",
            all(
                p["titer_unit"] == ConcentrationUnit.ug_per_ml.value for p in phenotypes
            ),
            detail="1 mg/L == 1 ug/mL exactly, so the released number is stored verbatim",
        )
    )
    report.add(
        l3_convention(
            "every_uncertainty_is_a_released_sample_sd_over_three_replicates",
            all(
                p["titer_uncertainty"] is not None
                and p["titer_uncertainty_type"] == UncertaintyType.sample_sd.value
                and p["n_samples"] == N_REPLICATES
                and p["sample_unit"] == SampleUnit.biological_replicate.value
                for p in phenotypes
            ),
            detail="each stated titer prints a +- number over n = 3 biological "
            "replicates (Figs. 1 and 4 captions)",
        )
    )
    report.add(
        l3_convention(
            "yield_and_productivity_are_typed_gaps_not_guesses",
            all(
                {
                    "product_yield",
                    "product_yield_unit",
                    "productivity",
                    "productivity_unit",
                }
                <= {gap["field"] for gap in p["provenance_gaps"]}
                for p in phenotypes
            ),
            detail="no yield on substrate and no volumetric productivity is released "
            "for any strain or condition",
        )
    )
    report.add(
        l3_convention(
            "every_genotype_carries_the_lippks_and_two_chassis_deletions",
            all(
                sum(
                    1
                    for pert in exp["genotype"]["perturbations"]
                    if pert["perturbation_type"] == "heterologous_pathway"
                )
                == 1
                and sum(
                    1
                    for pert in exp["genotype"]["perturbations"]
                    if pert["perturbation_type"] == "deletion_strain"
                )
                >= 2
                for exp in experiments
            ),
            detail="the AnsM8-AT LipPKS is one chromosomally integrated heterologous "
            "perturbation; the two attB-cassette chassis deletions carry forward",
        )
    )
    report.add(_results_prose_l4(records, data_root))
    out = osp.join(dataset_root, "preprocess", "verification_report.json")
    os.makedirs(osp.dirname(out), exist_ok=True)
    with open(out, "w") as handle:
        handle.write(report.model_dump_json(indent=2))
    return report
