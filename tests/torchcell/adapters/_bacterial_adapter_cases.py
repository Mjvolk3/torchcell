# tests/torchcell/adapters/_bacterial_adapter_cases.py
# [[tests.torchcell.adapters._bacterial_adapter_cases]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/adapters/_bacterial_adapter_cases.py
"""Shared cases and checks for the bacterial adapters (not a test module).

Every E. coli and P. putida dataset class (plan.bacteria-ontology-genome step 9) has
its own adapter module, its own conf and its own paired test file,
``test_<module>.py``; each of those runs the checks here for its one dataset, and
``test_bacterial_adapters.py`` holds the checks across the whole set. The checks:

* ``assert_construction`` / ``assert_missing_conf`` (``_adapter_init_harness``): the
  constructor loads exactly the conf its graph shape implies and refuses a missing conf
  by its exact path; since the ontology unification (G, 2026-10-15) the perturbation
  nodes are the one ``perturbation`` class of every host, and the shape carries no
  host;
* ``assert_conf_registered_and_declared``: every conf method name is registered on
  ``CellAdapter`` and every node class the conf can emit, the phenotype included, is
  declared in ``torchcell_schema_config.yaml`` (BioCypher drops an undeclared class
  silently), read through the admission gate's own ``dataset_conf_methods``;
* ``assert_gate_resolves_own_files``: ``kg_manifest`` resolves the dataset to ITS
  adapter module and ITS conf. A module holding two adapter classes resolves both to the
  first conf it names, which is why every bacterial dataset class has a module of its
  own;
* ``assert_dev_store_graph`` (data-gated, ``--data`` with a real ``DATA_ROOT``): the
  adapter runs every enabled method over the first records of its dev-tree LMDB the way
  the build runs them (one single-pass traversal for the chunked nodes, one for the
  chunked edges); the emitted graph is closed (every edge endpoint is an emitted node),
  every label and property is declared, and every sub-object family the conf leaves off
  is absent from the records. For a dataset whose reference index carries a phage,
  ``_phage_partition`` additionally runs the one environment-perturbation method over a
  view built from that reference's own records (the leading records of a store can all
  be unchallenged controls) and requires every phage leaf under ``phage perturbation``
  and nothing else there, the record-level form of the label-by-leaf rule. A store that is
  absent or mid-rebuild (no ``build_manifest.json``) is skipped, and so is one without a
  cached ``experiment_reference_index.json``, because computing that index would write it
  into the store.
"""

from __future__ import annotations

import importlib
import inspect
import os
import os.path as osp
from pathlib import Path
from types import ModuleType
from typing import Any, NamedTuple

import pytest
import yaml

import torchcell
import torchcell.datasets.ecoli  # noqa: F401  # populates the registry
import torchcell.datasets.pputida  # noqa: F401  # populates the registry
from tests.torchcell.adapters._adapter_init_harness import (
    AdapterCase,
    Shape,
    install_recorder,
)
from torchcell.adapters import (
    AbsoluteGrowthRateChoe2019Adapter,
    BetaKetoadipateTiterWerner2023Adapter,
    BiofuelTiterBrunk2016Adapter,
    ButanolLibraryEnrichmentReyes2011Adapter,
    CampaignProteomeCarruthers2025Adapter,
    CarbonSourceTong2020Adapter,
    CrispriArrayYunus2026Adapter,
    CrispriChemgenChoe2025Adapter,
    CrispriCrossRachwalski2024Adapter,
    CrispriDifferentialProteomeYunus2026Adapter,
    CrispriGeneFitnessWang2018Adapter,
    CrispriGuideFfaEnrichmentFang2025Adapter,
    CrispriGuideFitnessWang2018Adapter,
    CrispriKnockdownCui2018Adapter,
    CrispriKnockdownYunus2026Adapter,
    CrispriPanelProteomeYunus2026Adapter,
    CrispriScreenRousset2018Adapter,
    CrisprPineneToleranceNiu2019Adapter,
    DodecanolTiterOpgenorth2019Adapter,
    DoublingTimeCaglar2017Adapter,
    EnvChemgenGirgis2009Adapter,
    EnvChemgenNichols2011Adapter,
    EnvChemgenShiver2016Adapter,
    EnvChemgenWang2015Adapter,
    EnvChemgenWang2024Adapter,
    EnvMetalTnseqRoyet2025Adapter,
    ExometaboliteBrunk2016Adapter,
    FfaTiterFang2025Adapter,
    FitnessContrastBorchert2023Adapter,
    FluxCzajka2022Adapter,
    FluxIshii2007Adapter,
    FluxLi2021Adapter,
    FreeFattyAcidDegradationValencia2022Adapter,
    FreeFattyAcidTiterValencia2022Adapter,
    GeneEssentialityBaba2006Adapter,
    GeneEssentialityGerdes2003Adapter,
    GeneEssentialityGoodall2018Adapter,
    GeneEssentialityPrice2018EcoliAdapter,
    GeneInteractionBabu2014Adapter,
    GeneInteractionButland2008Adapter,
    GradedGeneEssentialityGoodall2018Adapter,
    GradedGeneEssentialityRoyet2025Adapter,
    GrowthAucRapp2026Adapter,
    GrowthRateCampos2018Adapter,
    GrowthRateChoe2019Adapter,
    GrowthRateFong2005Adapter,
    GrowthRateKochanowski2017Adapter,
    GrowthRateLamoureux2023Adapter,
    GrowthRateS23Schmidt2016Adapter,
    GrowthRateSchmidt2016Adapter,
    GrowthWang2015Adapter,
    GrowthYieldBaba2006Adapter,
    IndigoidineTiterBanerjee2020Adapter,
    IsopentenolTiterFoo2014Adapter,
    IsoprenolSelectionMenasalvas2025Adapter,
    IsoprenolTiterBanerjee2024Adapter,
    IsoprenolTiterCarruthers2025Adapter,
    IsoprenolTiterDeSiqueira2025Adapter,
    IsoprenolTiterYunus2026Adapter,
    IsoprenolToleranceLim2025Adapter,
    IsoprenylAcetateTiterKang2026Adapter,
    LactamGrowthRateThompson2019Adapter,
    LactateSecretionRateFong2005Adapter,
    LactateTiterFong2005Adapter,
    LimoneneFoldChangePglLibJervis2019Adapter,
    LimoneneFoldChangePmvaLibJervis2019Adapter,
    MetaboliteChoe2019Adapter,
    MetaboliteGrowthPhaseMenasalvas2025Adapter,
    MetaboliteIntensityRapp2026Adapter,
    MetaboliteKochanowski2017Adapter,
    MetaboliteProductionPhaseMenasalvas2025Adapter,
    MetaboliteRelativeKochanowski2017Adapter,
    MetabolomeBrunk2016Adapter,
    MetabolomeFuhrer2017Adapter,
    MetabolomeIshii2007Adapter,
    MetabolomeRapp2026Adapter,
    MetabolomeSchastnaya2021Adapter,
    MismatchCrispriFitnessHawkins2020Adapter,
    MorphologyCampos2018Adapter,
    MorphologySilvis2021Adapter,
    MrnaFractionBalakrishnan2022Adapter,
    MuconateTiterLing2022Adapter,
    NeurosporeneProductivityFarasat2014Adapter,
    PhageRbTnseqMutalik2020Adapter,
    PhosphositeIntensityPotel2018Adapter,
    PineneFoldChangeNiu2019Adapter,
    PromoterActivityKochanowski2017Adapter,
    PromoterReporterMohiuddin2022Adapter,
    ProteinCopyNumberTaniguchi2010Adapter,
    ProteinFoldChangeCaglar2017Adapter,
    ProteinSynthesisRateLi2014Adapter,
    ProteinTurnoverGupta2024Adapter,
    ProteomeBanerjee2025Adapter,
    ProteomeBrunk2016Adapter,
    ProteomeCaglar2017Adapter,
    ProteomeCarruthers2025Adapter,
    ProteomeDeSiqueira2025Adapter,
    ProteomeFoldChangeCarruthers2025Adapter,
    ProteomeFoldChangeLim2025Adapter,
    ProteomeIshii2007Adapter,
    ProteomeLim2025Adapter,
    ProteomeLog10PercentDeSiqueira2025Adapter,
    ProteomeMenasalvas2025Adapter,
    ProteomeMori2021Adapter,
    ProteomePercentDeSiqueira2025Adapter,
    ProteomeReplicateIntensitySchmidt2016Adapter,
    ProteomeSchmidt2016Adapter,
    ProteomeSrmSet1Schmidt2016Adapter,
    ProteomeSrmSet2Schmidt2016Adapter,
    PutidaPrecise321Lim2022Adapter,
    RbTnseqBorchert2023Adapter,
    RbTnseqBorchert2024Adapter,
    RbTnseqFitnessBrowserEcoliAdapter,
    RbTnseqFitnessBrowserPutidaAdapter,
    RbTnseqPrice2018EcoliAdapter,
    RbTnseqTeteneva2024Adapter,
    RbTnseqWetmore2015Adapter,
    RelativeGrowthRateMohamed2020Adapter,
    RnaseqCaglar2017Adapter,
    RnaseqGuzman2018Adapter,
    RnaseqLamoureux2023Adapter,
    RnaseqPublicK12Lamoureux2023Adapter,
    TaleGrowthRateLim2025Adapter,
    TaleGrowthRateMohamed2020Adapter,
    TargetedMetabolomeRapp2026Adapter,
    ThreeHydroxyacidTiterSchmidt2025Adapter,
    TranscriptionFactorKnockoutChoe2019Adapter,
    ValerolactamTiterThompson2019Adapter,
)
from torchcell.adapters.cell_adapter import SINGLE_PASS_EDGES, SINGLE_PASS_NODES
from torchcell.datamodels.schema import PhagePerturbation
from torchcell.datasets.dataset_registry import dataset_registry
from torchcell.datasets.ecoli.baba2006 import GeneEssentialityBaba2006Dataset
from torchcell.datasets.ecoli.baba2006_growth import GrowthYieldBaba2006Dataset
from torchcell.datasets.ecoli.babu2014 import GeneInteractionBabu2014Dataset
from torchcell.datasets.ecoli.balakrishnan2022 import (
    MrnaFractionBalakrishnan2022Dataset,
)
from torchcell.datasets.ecoli.brunk2016 import (
    BiofuelTiterBrunk2016Dataset,
    ExometaboliteBrunk2016Dataset,
    MetabolomeBrunk2016Dataset,
    ProteomeBrunk2016Dataset,
)
from torchcell.datasets.ecoli.butland2008 import GeneInteractionButland2008Dataset
from torchcell.datasets.ecoli.caglar2017 import (
    ProteinFoldChangeCaglar2017Dataset,
    ProteomeCaglar2017Dataset,
    RnaseqCaglar2017Dataset,
)
from torchcell.datasets.ecoli.caglar2017_doubling_time import (
    DoublingTimeCaglar2017Dataset,
)
from torchcell.datasets.ecoli.campos2018 import (
    GrowthRateCampos2018Dataset,
    MorphologyCampos2018Dataset,
)
from torchcell.datasets.ecoli.choe2019_growth_rate import (
    AbsoluteGrowthRateChoe2019Dataset,
    GrowthRateChoe2019Dataset,
    MetaboliteChoe2019Dataset,
    TranscriptionFactorKnockoutChoe2019Dataset,
)
from torchcell.datasets.ecoli.choe2025 import CrispriChemgenChoe2025Dataset
from torchcell.datasets.ecoli.cui2018 import CrispriKnockdownCui2018Dataset
from torchcell.datasets.ecoli.fang2025 import (
    CrispriGuideFfaEnrichmentFang2025Dataset,
    FfaTiterFang2025Dataset,
)
from torchcell.datasets.ecoli.farasat2014 import (
    NeurosporeneProductivityFarasat2014Dataset,
)
from torchcell.datasets.ecoli.fitness_browser_ecoli import FitnessBrowserEcoliDataset
from torchcell.datasets.ecoli.fong2005 import (
    GrowthRateFong2005Dataset,
    LactateSecretionRateFong2005Dataset,
    LactateTiterFong2005Dataset,
)
from torchcell.datasets.ecoli.foo2014 import IsopentenolTiterFoo2014Dataset
from torchcell.datasets.ecoli.fuhrer2017 import MetabolomeFuhrer2017Dataset
from torchcell.datasets.ecoli.gerdes2003 import GeneEssentialityGerdes2003Dataset
from torchcell.datasets.ecoli.girgis2009 import EnvChemgenGirgis2009Dataset
from torchcell.datasets.ecoli.goodall2018 import (
    GeneEssentialityGoodall2018Dataset,
    GradedGeneEssentialityGoodall2018Dataset,
)
from torchcell.datasets.ecoli.gupta2024 import ProteinTurnoverGupta2024Dataset
from torchcell.datasets.ecoli.guzman2018 import RnaseqGuzman2018Dataset
from torchcell.datasets.ecoli.hawkins2020 import (
    MismatchCrispriFitnessHawkins2020Dataset,
)
from torchcell.datasets.ecoli.ishii2007 import (
    FluxIshii2007Dataset,
    MetabolomeIshii2007Dataset,
    ProteomeIshii2007Dataset,
)
from torchcell.datasets.ecoli.jervis2019 import (
    LimoneneFoldChangePglLibJervis2019Dataset,
    LimoneneFoldChangePmvaLibJervis2019Dataset,
)
from torchcell.datasets.ecoli.kochanowski2017 import (
    GrowthRateKochanowski2017Dataset,
    MetaboliteKochanowski2017Dataset,
    MetaboliteRelativeKochanowski2017Dataset,
    PromoterActivityKochanowski2017Dataset,
)
from torchcell.datasets.ecoli.lamoureux2023 import RnaseqLamoureux2023Dataset
from torchcell.datasets.ecoli.lamoureux2023_growth import GrowthRateLamoureux2023Dataset
from torchcell.datasets.ecoli.lamoureux2023_public_k12 import (
    RnaseqPublicK12Lamoureux2023Dataset,
)
from torchcell.datasets.ecoli.li2014 import ProteinSynthesisRateLi2014Dataset
from torchcell.datasets.ecoli.li2021 import FluxLi2021Dataset
from torchcell.datasets.ecoli.mohiuddin2022 import PromoterReporterMohiuddin2022Dataset
from torchcell.datasets.ecoli.mori2021 import ProteomeMori2021Dataset
from torchcell.datasets.ecoli.mutalik2020 import PhageRbTnseqMutalik2020Dataset
from torchcell.datasets.ecoli.nichols2011 import EnvChemgenNichols2011Dataset
from torchcell.datasets.ecoli.niu2019 import (
    CrisprPineneToleranceNiu2019Dataset,
    PineneFoldChangeNiu2019Dataset,
)
from torchcell.datasets.ecoli.opgenorth2019 import DodecanolTiterOpgenorth2019Dataset
from torchcell.datasets.ecoli.potel2018 import PhosphositeIntensityPotel2018Dataset
from torchcell.datasets.ecoli.price2018 import (
    GeneEssentialityPrice2018EcoliDataset,
    RbTnseqPrice2018EcoliDataset,
)
from torchcell.datasets.ecoli.rachwalski2024 import CrispriCrossRachwalski2024Dataset
from torchcell.datasets.ecoli.rapp2026 import MetabolomeRapp2026Dataset
from torchcell.datasets.ecoli.rapp2026_platforms import (
    GrowthAucRapp2026Dataset,
    MetaboliteIntensityRapp2026Dataset,
    TargetedMetabolomeRapp2026Dataset,
)
from torchcell.datasets.ecoli.reyes2011 import ButanolLibraryEnrichmentReyes2011Dataset
from torchcell.datasets.ecoli.rousset2018 import CrispriScreenRousset2018Dataset
from torchcell.datasets.ecoli.schastnaya2021 import MetabolomeSchastnaya2021Dataset
from torchcell.datasets.ecoli.schmidt2016 import ProteomeSchmidt2016Dataset
from torchcell.datasets.ecoli.schmidt2016_growth_rate import (
    GrowthRateSchmidt2016Dataset,
)
from torchcell.datasets.ecoli.schmidt2016_replicate_intensity import (
    ProteomeReplicateIntensitySchmidt2016Dataset,
)
from torchcell.datasets.ecoli.schmidt2016_s23_growth_rate import (
    GrowthRateS23Schmidt2016Dataset,
)
from torchcell.datasets.ecoli.schmidt2016_srm import (
    ProteomeSrmSet1Schmidt2016Dataset,
    ProteomeSrmSet2Schmidt2016Dataset,
)
from torchcell.datasets.ecoli.shiver2016 import EnvChemgenShiver2016Dataset
from torchcell.datasets.ecoli.silvis2021 import MorphologySilvis2021Dataset
from torchcell.datasets.ecoli.taniguchi2010 import ProteinCopyNumberTaniguchi2010Dataset
from torchcell.datasets.ecoli.teteneva2024 import RbTnseqTeteneva2024Dataset
from torchcell.datasets.ecoli.tong2020 import CarbonSourceTong2020Dataset
from torchcell.datasets.ecoli.wang2015 import EnvChemgenWang2015Dataset
from torchcell.datasets.ecoli.wang2015_growth import GrowthWang2015Dataset
from torchcell.datasets.ecoli.wang2018 import (
    CrispriGeneFitnessWang2018Dataset,
    CrispriGuideFitnessWang2018Dataset,
)
from torchcell.datasets.ecoli.wang2024 import EnvChemgenWang2024Dataset
from torchcell.datasets.ecoli.wetmore2015 import RbTnseqWetmore2015Dataset
from torchcell.datasets.pputida.banerjee2020 import IndigoidineTiterBanerjee2020Dataset
from torchcell.datasets.pputida.banerjee2024 import IsoprenolTiterBanerjee2024Dataset
from torchcell.datasets.pputida.banerjee2025 import ProteomeBanerjee2025Dataset
from torchcell.datasets.pputida.borchert2023 import RbTnseqBorchert2023Dataset
from torchcell.datasets.pputida.borchert2023_contrast import (
    FitnessContrastBorchert2023Dataset,
)
from torchcell.datasets.pputida.borchert2024 import RbTnseqBorchert2024Dataset
from torchcell.datasets.pputida.carruthers2025 import (
    CampaignProteomeCarruthers2025Dataset,
    IsoprenolTiterCarruthers2025Dataset,
    ProteomeCarruthers2025Dataset,
    ProteomeFoldChangeCarruthers2025Dataset,
)
from torchcell.datasets.pputida.czajka2022 import FluxCzajka2022Dataset
from torchcell.datasets.pputida.desiqueira2025 import (
    IsoprenolTiterDeSiqueira2025Dataset,
    ProteomeDeSiqueira2025Dataset,
    ProteomeLog10PercentDeSiqueira2025Dataset,
    ProteomePercentDeSiqueira2025Dataset,
)
from torchcell.datasets.pputida.fitness_browser_putida import (
    FitnessBrowserPutidaDataset,
)
from torchcell.datasets.pputida.kang2026 import IsoprenylAcetateTiterKang2026Dataset
from torchcell.datasets.pputida.lim2022 import PutidaPrecise321Lim2022Dataset
from torchcell.datasets.pputida.lim2025 import (
    IsoprenolToleranceLim2025Dataset,
    ProteomeFoldChangeLim2025Dataset,
    ProteomeLim2025Dataset,
    TaleGrowthRateLim2025Dataset,
)
from torchcell.datasets.pputida.ling2022 import MuconateTiterLing2022Dataset
from torchcell.datasets.pputida.menasalvas2025 import (
    IsoprenolSelectionMenasalvas2025Dataset,
    MetaboliteGrowthPhaseMenasalvas2025Dataset,
    MetaboliteProductionPhaseMenasalvas2025Dataset,
    ProteomeMenasalvas2025Dataset,
)
from torchcell.datasets.pputida.mohamed2020 import (
    RelativeGrowthRateMohamed2020Dataset,
    TaleGrowthRateMohamed2020Dataset,
)
from torchcell.datasets.pputida.royet2025 import (
    EnvMetalTnseqRoyet2025Dataset,
    GradedGeneEssentialityRoyet2025Dataset,
)
from torchcell.datasets.pputida.schmidt2025 import (
    ThreeHydroxyacidTiterSchmidt2025Dataset,
)
from torchcell.datasets.pputida.thompson2019_valerolactam import (
    LactamGrowthRateThompson2019Dataset,
    ValerolactamTiterThompson2019Dataset,
)
from torchcell.datasets.pputida.valencia2022 import (
    FreeFattyAcidDegradationValencia2022Dataset,
    FreeFattyAcidTiterValencia2022Dataset,
)
from torchcell.datasets.pputida.werner2023 import BetaKetoadipateTiterWerner2023Dataset
from torchcell.datasets.pputida.yunus2026 import (
    CrispriArrayYunus2026Dataset,
    CrispriDifferentialProteomeYunus2026Dataset,
    CrispriKnockdownYunus2026Dataset,
    CrispriPanelProteomeYunus2026Dataset,
    IsoprenolTiterYunus2026Dataset,
)
from torchcell.knowledge_graphs.kg_manifest import (
    CELL_ADAPTER_RELPATH,
    SCHEMA_CONFIG_RELPATH,
    GraphSchemaEntry,
    cell_adapter_surface,
    dataset_adapter_files,
    dataset_conf_methods,
    graph_schema_from_yaml,
)

REPO_ROOT = Path(torchcell.__file__).resolve().parent.parent
KG_BACTERIA = REPO_ROOT / "torchcell/knowledge_graphs/conf/kg_bacteria.yaml"
BACTERIAL_PACKAGES = ("torchcell.datasets.ecoli.", "torchcell.datasets.pputida.")


class Bacterial(NamedTuple):
    """One adapter: its harness case and the module stem that holds it."""

    case: AdapterCase
    module: str


def _case(
    adapter_cls: type[Any],
    module: str,
    slug: str,
    dataset_cls: type[Any],
    phenotype: str,
    *,
    perturbation: bool = True,
    crispr: bool = False,
    env_perturbation: bool = True,
) -> Bacterial:
    shape = Shape(
        phenotype,
        perturbation=perturbation,
        crispr=crispr,
        env_perturbation=env_perturbation,
    )
    return Bacterial(
        AdapterCase(adapter_cls, f"{slug}_adapter.yaml", shape, dataset_cls),
        f"{module}_adapter",
    )


RNASEQ = "rnaseq expression phenotype"
PROTEOME = "protein abundance phenotype"
# #770: the relative axis. Yunus 2026 stores a ratio to its control strain, which the
# absolute class forbids, so its three datasets are on the fold-change leaf.
FOLD_CHANGE = "protein fold change phenotype"
TITER = "product titer phenotype"
# Farasat 2014: a biomass-specific product formation rate, its own phenotype.
SPECIFIC_PRODUCTIVITY = "specific productivity phenotype"
RESPONSE = "environment response phenotype"
TURNOVER = "protein turnover phenotype"
SYNTHESIS_RATE = "protein synthesis rate phenotype"
INTERACTION = "gene interaction phenotype"
FLUX = "flux phenotype"
PROMOTER_ACTIVITY = "promoter activity phenotype"
METABOLITE = "metabolite phenotype"
# #854: the count-less transcriptome.
MRNA_FRACTION = "mrna number fraction phenotype"
# #921: a site-level proteome measurement, the sibling of protein abundance.
PHOSPHOSITE = "phosphosite intensity phenotype"
# #913: the two-arm significance test of a gene's fitness.
FITNESS_CONTRAST = "fitness contrast phenotype"
# Taniguchi 2010: a tagged protein's own fluorescence, read per strain by microscopy.
PROTEIN_FLUORESCENCE = "protein fluorescence phenotype"

# The shape of each dataset's records, measured on its dev-tree LMDB on 2026-10-07 (and,
# for the two RB-TnSeq stores rebuilding at the time, read off `build_genotype` /
# `build_environment` in the loader). Caglar 2017 is a wild-type panel with no
# perturbation in any record, and so are Schmidt 2016 and its two SRM arms, whose
# paper's three deletion strains carry no abundance data and are served instead as the
# six Table S24 fitness records, and Mori 2021, whose engineered
# NCM3722 derivatives are all in samples dropped on their medium; Fuhrer 2017, Goodall
# 2018 and Price 2018's Table S1 essentiality calls (one library-selection
# environment, measured 2026-10-08) carry no environment perturbation, nor do the
# Baba 2006 and Gerdes 2003 essentiality calls (one selection environment each,
# measured 2026-10-10), and neither
# do Campos 2018, whose
# screen is one medium at one temperature, nor either Choe 2019 arm, whose two
# panels are one M9 glucose medium with no added compound, nor Schastnaya 2021, whose carbon source is
# part of the medium; the CRISPRi leaves of Carruthers, Choe, Cui, Menasalvas, Wang 2018 and
# Yunus carry a CrisprConstruct. Shiver 2016's three temperature-only conditions
# carry no environment perturbation, but its other 54 do, so its pair is enabled.
# Mohiuddin 2022 carries both pairs: every record's genotype holds the episomal
# promoter-GFP reporter, and its three treated arms carry the antibiotic on their
# reads from hour five on (34,740 of 69,480 records), while the untreated arm and
# the pre-dose reads of a treated well carry none.
BACTERIAL: list[Bacterial] = [
    _case(
        GeneEssentialityBaba2006Adapter,
        "baba2006",
        "gene_essentiality_baba2006",
        GeneEssentialityBaba2006Dataset,
        "gene essentiality phenotype",
        env_perturbation=False,
    ),
    # Baba 2006 Table 3's OD600 (#927): one Keio deletion per record; the three
    # conditions differ in medium and duration, so no environment perturbation.
    _case(
        GrowthYieldBaba2006Adapter,
        "baba2006_growth",
        "growth_yield_baba2006",
        GrowthYieldBaba2006Dataset,
        RESPONSE,
        env_perturbation=False,
    ),
    _case(
        GeneInteractionBabu2014Adapter,
        "babu2014",
        "gene_interaction_babu2014",
        GeneInteractionBabu2014Dataset,
        INTERACTION,
        env_perturbation=False,
    ),
    _case(
        MrnaFractionBalakrishnan2022Adapter,
        "balakrishnan2022",
        "mrna_fraction_balakrishnan2022",
        MrnaFractionBalakrishnan2022Dataset,
        MRNA_FRACTION,
    ),
    _case(
        GeneInteractionButland2008Adapter,
        "butland2008",
        "gene_interaction_butland2008",
        GeneInteractionButland2008Dataset,
        INTERACTION,
        env_perturbation=False,
    ),
    _case(
        RnaseqCaglar2017Adapter,
        "caglar2017_rnaseq",
        "rnaseq_caglar2017",
        RnaseqCaglar2017Dataset,
        RNASEQ,
        perturbation=False,
    ),
    _case(
        ProteomeCaglar2017Adapter,
        "caglar2017_proteome",
        "proteome_caglar2017",
        ProteomeCaglar2017Dataset,
        PROTEOME,
        perturbation=False,
    ),
    _case(
        DoublingTimeCaglar2017Adapter,
        "caglar2017_doubling_time",
        "doubling_time_caglar2017",
        DoublingTimeCaglar2017Dataset,
        RESPONSE,
        perturbation=False,
    ),
    _case(
        ProteinFoldChangeCaglar2017Adapter,
        "caglar2017_protein_fold_change",
        "protein_fold_change_caglar2017",
        ProteinFoldChangeCaglar2017Dataset,
        FOLD_CHANGE,
        perturbation=False,
    ),
    # Campos 2018 growth (#1178, 2026-11-24): the absolute alpha_max per well, so an
    # environment response; the 240 wild-type wells carry the empty genotype.
    _case(
        GrowthRateCampos2018Adapter,
        "campos2018",
        "ecoli_growth_rate_campos2018",
        GrowthRateCampos2018Dataset,
        RESPONSE,
        env_perturbation=False,
    ),
    _case(
        MorphologyCampos2018Adapter,
        "campos2018_morphology",
        "ecoli_morphology_campos2018",
        MorphologyCampos2018Dataset,
        "bacterial morphology phenotype",
        env_perturbation=False,
    ),
    _case(
        GrowthRateChoe2019Adapter,
        "choe2019_growth_rate",
        "growth_rate_choe2019",
        GrowthRateChoe2019Dataset,
        "fitness phenotype",
        env_perturbation=False,
    ),
    # #1175 (2026-11-24): the Fig. 2c and Fig. 2g cultures as absolute rates; the
    # deletion strains carry perturbations and Fig. 2g adds L-valine / L-isoleucine.
    _case(
        AbsoluteGrowthRateChoe2019Adapter,
        "choe2019_absolute_growth_rate",
        "absolute_growth_rate_choe2019",
        AbsoluteGrowthRateChoe2019Dataset,
        RESPONSE,
    ),
    # #1175: Fig. 1g and Fig. 3d per culture, MG1655 and eMS57 only, nothing added.
    _case(
        MetaboliteChoe2019Adapter,
        "choe2019_metabolite",
        "metabolite_choe2019",
        MetaboliteChoe2019Dataset,
        METABOLITE,
        perturbation=False,
        env_perturbation=False,
    ),
    _case(
        TranscriptionFactorKnockoutChoe2019Adapter,
        "choe2019_tf_knockout",
        "tf_knockout_growth_choe2019",
        TranscriptionFactorKnockoutChoe2019Dataset,
        "fitness phenotype",
        env_perturbation=False,
    ),
    _case(
        CrispriChemgenChoe2025Adapter,
        "choe2025",
        "crispri_chemgen_choe2025",
        CrispriChemgenChoe2025Dataset,
        RESPONSE,
        crispr=True,
    ),
    _case(
        CrispriKnockdownCui2018Adapter,
        "cui2018",
        "crispri_knockdown_cui2018",
        CrispriKnockdownCui2018Dataset,
        RESPONSE,
        crispr=True,
    ),
    _case(
        IsopentenolTiterFoo2014Adapter,
        "foo2014",
        "isopentenol_titer_foo2014",
        IsopentenolTiterFoo2014Dataset,
        TITER,
    ),
    _case(
        MetabolomeFuhrer2017Adapter,
        "fuhrer2017",
        "metabolome_fuhrer2017",
        MetabolomeFuhrer2017Dataset,
        "metabolite phenotype",
        env_perturbation=False,
    ),
    _case(
        GeneEssentialityGerdes2003Adapter,
        "gerdes2003",
        "gene_essentiality_gerdes2003",
        GeneEssentialityGerdes2003Dataset,
        "gene essentiality phenotype",
        env_perturbation=False,
    ),
    _case(
        EnvChemgenGirgis2009Adapter,
        "girgis2009",
        "ecoli_env_chemgen_girgis2009",
        EnvChemgenGirgis2009Dataset,
        RESPONSE,
    ),
    _case(
        GeneEssentialityGoodall2018Adapter,
        "goodall2018",
        "gene_essentiality_goodall2018",
        GeneEssentialityGoodall2018Dataset,
        "gene essentiality phenotype",
        env_perturbation=False,
    ),
    # #909: the 317 unclear calls of the same release, graded
    _case(
        GradedGeneEssentialityGoodall2018Adapter,
        "goodall2018_graded",
        "graded_gene_essentiality_goodall2018",
        GradedGeneEssentialityGoodall2018Dataset,
        "graded gene essentiality phenotype",
        env_perturbation=False,
    ),
    # Guzman 2018's own release (#964): a Keio deletion plus breseq calls on the 12
    # deletion-strain libraries; carbon source and kanamycin are medium components.
    _case(
        RnaseqGuzman2018Adapter,
        "guzman2018",
        "rnaseq_guzman2018",
        RnaseqGuzman2018Dataset,
        RNASEQ,
        env_perturbation=False,
    ),
    _case(
        ProteinTurnoverGupta2024Adapter,
        "gupta2024",
        "protein_turnover_gupta2024",
        ProteinTurnoverGupta2024Dataset,
        TURNOVER,
    ),
    _case(
        MetabolomeIshii2007Adapter,
        "ishii2007_metabolome",
        "metabolome_ishii2007",
        MetabolomeIshii2007Dataset,
        "metabolite phenotype",
        env_perturbation=False,
    ),
    _case(
        ProteomeIshii2007Adapter,
        "ishii2007_proteome",
        "proteome_ishii2007",
        ProteomeIshii2007Dataset,
        PROTEOME,
        env_perturbation=False,
    ),
    _case(
        FluxIshii2007Adapter,
        "ishii2007_flux",
        "flux_ishii2007",
        FluxIshii2007Dataset,
        FLUX,
        env_perturbation=False,
    ),
    _case(
        MismatchCrispriFitnessHawkins2020Adapter,
        "hawkins2020",
        "mismatch_crispri_fitness_hawkins2020",
        MismatchCrispriFitnessHawkins2020Dataset,
        RESPONSE,
        crispr=True,
    ),
    _case(
        RnaseqLamoureux2023Adapter,
        "lamoureux2023",
        "rnaseq_lamoureux2023",
        RnaseqLamoureux2023Dataset,
        RNASEQ,
    ),
    _case(
        GrowthRateLamoureux2023Adapter,
        "lamoureux2023_growth",
        "growth_rate_lamoureux2023",
        GrowthRateLamoureux2023Dataset,
        RESPONSE,
    ),
    _case(
        RnaseqPublicK12Lamoureux2023Adapter,
        "lamoureux2023_public_k12",
        "rnaseq_public_k12_lamoureux2023",
        RnaseqPublicK12Lamoureux2023Dataset,
        RNASEQ,
    ),
    # Li 2014: three wild-type MG1655 records, one per MOPS medium; the media differ
    # by a supplement component, so no environment perturbation is carried.
    _case(
        ProteinSynthesisRateLi2014Adapter,
        "li2014",
        "protein_synthesis_rate_li2014",
        ProteinSynthesisRateLi2014Dataset,
        SYNTHESIS_RATE,
        perturbation=False,
        env_perturbation=False,
    ),
    # Li 2021 13C-MFA (#800): one zwf promoter replacement per record, one labeling
    # medium with no added compound.
    _case(
        FluxLi2021Adapter,
        "li2021_flux",
        "flux_li2021",
        FluxLi2021Dataset,
        FLUX,
        env_perturbation=False,
    ),
    _case(
        ProteomeMori2021Adapter,
        "mori2021",
        "proteome_mori2021",
        ProteomeMori2021Dataset,
        PROTEOME,
        perturbation=False,
    ),
    _case(
        PhageRbTnseqMutalik2020Adapter,
        "mutalik2020",
        "phage_rbtnseq_mutalik2020",
        PhageRbTnseqMutalik2020Dataset,
        RESPONSE,
    ),
    _case(
        CrisprPineneToleranceNiu2019Adapter,
        "niu2019",
        "crispr_pinene_tolerance_niu2019",
        CrisprPineneToleranceNiu2019Dataset,
        RESPONSE,
        crispr=True,
    ),
    _case(
        PineneFoldChangeNiu2019Adapter,
        "niu2019_pinene",
        "pinene_fold_change_niu2019",
        PineneFoldChangeNiu2019Dataset,
        TITER,
        crispr=True,
    ),
    _case(
        RbTnseqPrice2018EcoliAdapter,
        "price2018_ecoli",
        "rbtnseq_price2018_ecoli",
        RbTnseqPrice2018EcoliDataset,
        RESPONSE,
    ),
    _case(
        GeneEssentialityPrice2018EcoliAdapter,
        "price2018_ecoli_essentiality",
        "gene_essentiality_price2018_ecoli",
        GeneEssentialityPrice2018EcoliDataset,
        "gene essentiality phenotype",
        env_perturbation=False,
    ),
    _case(
        CrispriCrossRachwalski2024Adapter,
        "rachwalski2024",
        "crispri_cross_rachwalski2024",
        CrispriCrossRachwalski2024Dataset,
        "fitness phenotype",
        crispr=True,
    ),
    _case(
        MetabolomeRapp2026Adapter,
        "rapp2026",
        "metabolome_rapp2026",
        MetabolomeRapp2026Dataset,
        "metabolite phenotype",
        crispr=True,
    ),
    _case(
        GrowthAucRapp2026Adapter,
        "rapp2026_growth",
        "growth_auc_rapp2026",
        GrowthAucRapp2026Dataset,
        "fitness phenotype",
        crispr=True,
    ),
    _case(
        MetaboliteIntensityRapp2026Adapter,
        "rapp2026_intensity",
        "metabolite_intensity_rapp2026",
        MetaboliteIntensityRapp2026Dataset,
        "metabolite phenotype",
        crispr=True,
    ),
    _case(
        TargetedMetabolomeRapp2026Adapter,
        "rapp2026_targeted",
        "targeted_metabolome_rapp2026",
        TargetedMetabolomeRapp2026Dataset,
        "metabolite phenotype",
        crispr=True,
    ),
    _case(
        CrispriScreenRousset2018Adapter,
        "rousset2018",
        "ecoli_crispri_rousset2018",
        CrispriScreenRousset2018Dataset,
        RESPONSE,
        crispr=True,
    ),
    _case(
        MetabolomeSchastnaya2021Adapter,
        "schastnaya2021",
        "metabolome_schastnaya2021",
        MetabolomeSchastnaya2021Dataset,
        "metabolite phenotype",
        env_perturbation=False,
    ),
    _case(
        EnvChemgenShiver2016Adapter,
        "shiver2016",
        "ecoli_env_chemgen_shiver2016",
        EnvChemgenShiver2016Dataset,
        RESPONSE,
    ),
    _case(
        ProteomeSchmidt2016Adapter,
        "schmidt2016",
        "proteome_schmidt2016",
        ProteomeSchmidt2016Dataset,
        PROTEOME,
        perturbation=False,
    ),
    # Schmidt 2016 Table S8 (#1178, 2026-11-24): one record per culture, wild type.
    _case(
        ProteomeReplicateIntensitySchmidt2016Adapter,
        "schmidt2016_replicate_intensity",
        "proteome_replicate_intensity_schmidt2016",
        ProteomeReplicateIntensitySchmidt2016Dataset,
        PROTEOME,
        perturbation=False,
    ),
    _case(
        ProteomeSrmSet1Schmidt2016Adapter,
        "schmidt2016_srm_set1",
        "proteome_srm_set1_schmidt2016",
        ProteomeSrmSet1Schmidt2016Dataset,
        PROTEOME,
        perturbation=False,
    ),
    _case(
        ProteomeSrmSet2Schmidt2016Adapter,
        "schmidt2016_srm_set2",
        "proteome_srm_set2_schmidt2016",
        ProteomeSrmSet2Schmidt2016Dataset,
        PROTEOME,
        perturbation=False,
    ),
    # Schmidt 2016 Table S24 (#1178, 2026-11-24): one absolute rate per culture, so an
    # environment response; the wild-type cultures carry the empty genotype.
    _case(
        GrowthRateSchmidt2016Adapter,
        "schmidt2016_growth_rate",
        "growth_rate_schmidt2016",
        GrowthRateSchmidt2016Dataset,
        RESPONSE,
    ),
    _case(
        GrowthRateS23Schmidt2016Adapter,
        "schmidt2016_s23_growth_rate",
        "growth_rate_s23_schmidt2016",
        GrowthRateS23Schmidt2016Dataset,
        RESPONSE,
        perturbation=False,
    ),
    _case(
        CarbonSourceTong2020Adapter,
        "tong2020",
        "ecoli_carbon_source_tong2020",
        CarbonSourceTong2020Dataset,
        "fitness phenotype",
    ),
    _case(
        EnvChemgenWang2015Adapter,
        "wang2015",
        "env_chemgen_wang2015",
        EnvChemgenWang2015Dataset,
        RESPONSE,
    ),
    _case(
        GrowthWang2015Adapter,
        "wang2015_growth",
        "growth_wang2015",
        GrowthWang2015Dataset,
        "fitness phenotype",
    ),
    _case(
        CrispriGuideFitnessWang2018Adapter,
        "wang2018",
        "crispri_guide_fitness_wang2018",
        CrispriGuideFitnessWang2018Dataset,
        RESPONSE,
        crispr=True,
    ),
    _case(
        CrispriGeneFitnessWang2018Adapter,
        "wang2018_gene",
        "crispri_gene_fitness_wang2018",
        CrispriGeneFitnessWang2018Dataset,
        RESPONSE,
        crispr=True,
    ),
    _case(
        PromoterReporterMohiuddin2022Adapter,
        "mohiuddin2022",
        "promoter_reporter_mohiuddin2022",
        PromoterReporterMohiuddin2022Dataset,
        PROMOTER_ACTIVITY,
    ),
    _case(
        EnvChemgenWang2024Adapter,
        "wang2024",
        "ecoli_env_chemgen_wang2024",
        EnvChemgenWang2024Dataset,
        RESPONSE,
    ),
    # Wetmore 2015's own release (owner policy 2026-10-10): one Tn5 insertion per record,
    # each sample's carbon or nitrogen source an environment perturbation.
    _case(
        RbTnseqWetmore2015Adapter,
        "wetmore2015",
        "rbtnseq_wetmore2015_ecoli",
        RbTnseqWetmore2015Dataset,
        RESPONSE,
    ),
    # The Fitness Browser's own Keio experiments keyed by publication (#931): one Tn5
    # insertion per record, each sample's carbon source an environment perturbation.
    _case(
        RbTnseqFitnessBrowserEcoliAdapter,
        "fitness_browser_ecoli",
        "rbtnseq_fitness_browser_ecoli",
        FitnessBrowserEcoliDataset,
        RESPONSE,
    ),
    # Teteneva 2024 (#910): one Tn5 insertion per record on a W3110 RefSeq locus; each
    # condition is its own lake water medium, so no environment perturbation.
    _case(
        RbTnseqTeteneva2024Adapter,
        "teteneva2024",
        "rbtnseq_teteneva2024_ecoli",
        RbTnseqTeteneva2024Dataset,
        RESPONSE,
        env_perturbation=False,
    ),
    _case(
        RbTnseqBorchert2023Adapter,
        "borchert2023",
        "rbtnseq_borchert2023",
        RbTnseqBorchert2023Dataset,
        RESPONSE,
    ),
    # Borchert 2023's two-arm contrasts (#913): one Tn5 insertion per record; both arms
    # carry the glucose carbon source and the stressed arm its stressor.
    _case(
        FitnessContrastBorchert2023Adapter,
        "borchert2023_contrast",
        "fitness_contrast_borchert2023",
        FitnessContrastBorchert2023Dataset,
        FITNESS_CONTRAST,
    ),
    _case(
        ProteomeBanerjee2025Adapter,
        "banerjee2025_proteome",
        "proteome_banerjee2025",
        ProteomeBanerjee2025Dataset,
        PROTEOME,
    ),
    _case(
        RbTnseqBorchert2024Adapter,
        "borchert2024",
        "rbtnseq_borchert2024",
        RbTnseqBorchert2024Dataset,
        RESPONSE,
    ),
    # The Fitness Browser's own KT2440 experiments keyed by publication (#931, #932 to
    # #940): the Borchert 2024 compendium's sources at full precision, same environment.
    _case(
        RbTnseqFitnessBrowserPutidaAdapter,
        "fitness_browser_putida",
        "rbtnseq_fitness_browser_putida",
        FitnessBrowserPutidaDataset,
        RESPONSE,
    ),
    _case(
        IsoprenolTiterCarruthers2025Adapter,
        "carruthers2025_titer",
        "isoprenol_titer_carruthers2025",
        IsoprenolTiterCarruthers2025Dataset,
        TITER,
        crispr=True,
    ),
    _case(
        ProteomeCarruthers2025Adapter,
        "carruthers2025_proteome",
        "proteome_carruthers2025",
        ProteomeCarruthers2025Dataset,
        PROTEOME,
        crispr=True,
    ),
    _case(
        CampaignProteomeCarruthers2025Adapter,
        "carruthers2025_campaign_proteome",
        "campaign_proteome_carruthers2025",
        CampaignProteomeCarruthers2025Dataset,
        PROTEOME,
        crispr=True,
    ),
    _case(
        ProteomeFoldChangeCarruthers2025Adapter,
        "carruthers2025_proteome_fold_change",
        "proteome_fold_change_carruthers2025",
        ProteomeFoldChangeCarruthers2025Dataset,
        FOLD_CHANGE,
        crispr=True,
    ),
    _case(
        ProteomeDeSiqueira2025Adapter,
        "desiqueira2025_proteome",
        "proteome_desiqueira2025",
        ProteomeDeSiqueira2025Dataset,
        PROTEOME,
    ),
    _case(
        ProteomePercentDeSiqueira2025Adapter,
        "desiqueira2025_proteome_percent",
        "proteome_percent_desiqueira2025",
        ProteomePercentDeSiqueira2025Dataset,
        PROTEOME,
    ),
    _case(
        ProteomeLog10PercentDeSiqueira2025Adapter,
        "desiqueira2025_proteome_log10_percent",
        "proteome_log10_percent_desiqueira2025",
        ProteomeLog10PercentDeSiqueira2025Dataset,
        PROTEOME,
    ),
    _case(
        IsoprenolTiterDeSiqueira2025Adapter,
        "desiqueira2025_titer",
        "isoprenol_titer_desiqueira2025",
        IsoprenolTiterDeSiqueira2025Dataset,
        TITER,
    ),
    _case(
        IsoprenylAcetateTiterKang2026Adapter,
        "kang2026",
        "isoprenyl_acetate_titer_kang2026",
        IsoprenylAcetateTiterKang2026Dataset,
        TITER,
    ),
    _case(
        IsoprenolTiterBanerjee2024Adapter,
        "banerjee2024_titer",
        "isoprenol_titer_banerjee2024",
        IsoprenolTiterBanerjee2024Dataset,
        TITER,
    ),
    _case(
        PutidaPrecise321Lim2022Adapter,
        "lim2022",
        "putida_precise321_lim2022",
        PutidaPrecise321Lim2022Dataset,
        RNASEQ,
    ),
    _case(
        TaleGrowthRateLim2025Adapter,
        "lim2025_tale_growth_rate",
        "tale_growth_rate_lim2025",
        TaleGrowthRateLim2025Dataset,
        RESPONSE,
    ),
    _case(
        IsoprenolToleranceLim2025Adapter,
        "lim2025_tolerance",
        "isoprenol_tolerance_lim2025",
        IsoprenolToleranceLim2025Dataset,
        RESPONSE,
    ),
    _case(
        ProteomeLim2025Adapter,
        "lim2025_proteome",
        "proteome_lim2025",
        ProteomeLim2025Dataset,
        PROTEOME,
    ),
    _case(
        ProteomeFoldChangeLim2025Adapter,
        "lim2025_proteome_fold_change",
        "proteome_fold_change_lim2025",
        ProteomeFoldChangeLim2025Dataset,
        FOLD_CHANGE,
    ),
    _case(
        IsoprenolSelectionMenasalvas2025Adapter,
        "menasalvas2025",
        "isoprenol_selection_menasalvas2025",
        IsoprenolSelectionMenasalvas2025Dataset,
        RESPONSE,
        crispr=True,
    ),
    _case(
        ProteomeMenasalvas2025Adapter,
        "menasalvas2025_proteome",
        "proteome_menasalvas2025",
        ProteomeMenasalvas2025Dataset,
        PROTEOME,
    ),
    _case(
        MetaboliteGrowthPhaseMenasalvas2025Adapter,
        "menasalvas2025_metabolite_growth",
        "metabolite_growth_menasalvas2025",
        MetaboliteGrowthPhaseMenasalvas2025Dataset,
        METABOLITE,
    ),
    _case(
        MetaboliteProductionPhaseMenasalvas2025Adapter,
        "menasalvas2025_metabolite_production",
        "metabolite_production_menasalvas2025",
        MetaboliteProductionPhaseMenasalvas2025Dataset,
        METABOLITE,
    ),
    _case(
        EnvMetalTnseqRoyet2025Adapter,
        "royet2025",
        "pputida_env_metal_tnseq_royet2025",
        EnvMetalTnseqRoyet2025Dataset,
        RESPONSE,
    ),
    # #909: Table S4's HMM states, every grade as released
    _case(
        GradedGeneEssentialityRoyet2025Adapter,
        "royet2025_graded",
        "graded_gene_essentiality_royet2025",
        GradedGeneEssentialityRoyet2025Dataset,
        "graded gene essentiality phenotype",
        env_perturbation=False,
    ),
    _case(
        CrispriArrayYunus2026Adapter,
        "yunus2026_array",
        "crispri_array_yunus2026",
        CrispriArrayYunus2026Dataset,
        FOLD_CHANGE,
        crispr=True,
    ),
    _case(
        CrispriKnockdownYunus2026Adapter,
        "yunus2026_knockdown",
        "crispri_knockdown_yunus2026",
        CrispriKnockdownYunus2026Dataset,
        FOLD_CHANGE,
        crispr=True,
    ),
    _case(
        CrispriDifferentialProteomeYunus2026Adapter,
        "yunus2026_differential",
        "crispri_differential_proteome_yunus2026",
        CrispriDifferentialProteomeYunus2026Dataset,
        FOLD_CHANGE,
        crispr=True,
    ),
    _case(
        IsoprenolTiterYunus2026Adapter,
        "yunus2026_titer",
        "isoprenol_titer_yunus2026",
        IsoprenolTiterYunus2026Dataset,
        TITER,
        crispr=True,
    ),
    _case(
        CrispriPanelProteomeYunus2026Adapter,
        "yunus2026_panel_proteome",
        "crispri_panel_proteome_yunus2026",
        CrispriPanelProteomeYunus2026Dataset,
        PROTEOME,
        crispr=True,
    ),
    _case(
        CrispriGuideFfaEnrichmentFang2025Adapter,
        "fang2025",
        "crispri_guide_ffa_enrichment_fang2025",
        CrispriGuideFfaEnrichmentFang2025Dataset,
        RESPONSE,
        crispr=True,
    ),
    _case(
        FfaTiterFang2025Adapter,
        "fang2025_titer",
        "ffa_titer_fang2025",
        FfaTiterFang2025Dataset,
        TITER,
        crispr=True,
    ),
    _case(
        ValerolactamTiterThompson2019Adapter,
        "thompson2019_valerolactam_titer",
        "valerolactam_titer_thompson2019",
        ValerolactamTiterThompson2019Dataset,
        TITER,
    ),
    _case(
        LactamGrowthRateThompson2019Adapter,
        "thompson2019_valerolactam_growth",
        "lactam_growth_rate_thompson2019",
        LactamGrowthRateThompson2019Dataset,
        RESPONSE,
    ),
    _case(
        MetabolomeBrunk2016Adapter,
        "brunk2016_metabolome",
        "metabolome_brunk2016",
        MetabolomeBrunk2016Dataset,
        "metabolite phenotype",
    ),
    _case(
        ExometaboliteBrunk2016Adapter,
        "brunk2016_exometabolite",
        "exometabolite_brunk2016",
        ExometaboliteBrunk2016Dataset,
        "metabolite phenotype",
    ),
    _case(
        ProteomeBrunk2016Adapter,
        "brunk2016_proteome",
        "proteome_brunk2016",
        ProteomeBrunk2016Dataset,
        "protein abundance phenotype",
    ),
    _case(
        BetaKetoadipateTiterWerner2023Adapter,
        "werner2023_titer",
        "beta_ketoadipate_titer_werner2023",
        BetaKetoadipateTiterWerner2023Dataset,
        TITER,
    ),
    _case(
        BiofuelTiterBrunk2016Adapter,
        "brunk2016_titer",
        "biofuel_titer_brunk2016",
        BiofuelTiterBrunk2016Dataset,
        "product titer phenotype",
    ),
    _case(
        ButanolLibraryEnrichmentReyes2011Adapter,
        "reyes2011",
        "butanol_library_enrichment_reyes2011",
        ButanolLibraryEnrichmentReyes2011Dataset,
        RESPONSE,
    ),
    _case(
        EnvChemgenNichols2011Adapter,
        "nichols2011",
        "ecoli_env_chemgen_nichols2011",
        EnvChemgenNichols2011Dataset,
        RESPONSE,
    ),
    # Silvis 2021 CRISPRi cell shape: one knockdown with its guide per record; the
    # induced records carry 1 mM IPTG on the environment.
    _case(
        MorphologySilvis2021Adapter,
        "silvis2021",
        "ecoli_morphology_silvis2021",
        MorphologySilvis2021Dataset,
        "bacterial morphology phenotype",
        crispr=True,
    ),
    _case(
        IndigoidineTiterBanerjee2020Adapter,
        "banerjee2020_titer",
        "indigoidine_titer_banerjee2020",
        IndigoidineTiterBanerjee2020Dataset,
        TITER,
        crispr=True,
    ),
    _case(
        FreeFattyAcidDegradationValencia2022Adapter,
        "valencia2022_degradation",
        "free_fatty_acid_degradation_valencia2022",
        FreeFattyAcidDegradationValencia2022Dataset,
        METABOLITE,
    ),
    _case(
        FreeFattyAcidTiterValencia2022Adapter,
        "valencia2022_titer",
        "free_fatty_acid_titer_valencia2022",
        FreeFattyAcidTiterValencia2022Dataset,
        TITER,
    ),
    _case(
        NeurosporeneProductivityFarasat2014Adapter,
        "farasat2014",
        "neurosporene_productivity_farasat2014",
        NeurosporeneProductivityFarasat2014Dataset,
        SPECIFIC_PRODUCTIVITY,
    ),
    _case(
        GrowthRateKochanowski2017Adapter,
        "kochanowski2017_growth_rate",
        "growth_rate_kochanowski2017",
        GrowthRateKochanowski2017Dataset,
        RESPONSE,
    ),
    _case(
        MetaboliteKochanowski2017Adapter,
        "kochanowski2017_metabolite",
        "metabolite_kochanowski2017",
        MetaboliteKochanowski2017Dataset,
        METABOLITE,
        perturbation=False,
    ),
    _case(
        MetaboliteRelativeKochanowski2017Adapter,
        "kochanowski2017_metabolite_relative",
        "metabolite_relative_kochanowski2017",
        MetaboliteRelativeKochanowski2017Dataset,
        METABOLITE,
        perturbation=False,
    ),
    # Czajka 2022 13C-MFA: the PSP record carries the dCpf1 CRISPRi array; arabinose
    # and IPTG are environment perturbations of every record.
    _case(
        FluxCzajka2022Adapter,
        "czajka2022_flux",
        "flux_czajka2022",
        FluxCzajka2022Dataset,
        FLUX,
        crispr=True,
    ),
    # Potel 2018 (#921): twelve wild-type W3110 records, one per released sample; the
    # two media differ by their carbon-source component, so no environment
    # perturbation is carried.
    _case(
        PhosphositeIntensityPotel2018Adapter,
        "potel2018",
        "phosphosite_intensity_potel2018",
        PhosphositeIntensityPotel2018Dataset,
        PHOSPHOSITE,
        perturbation=False,
        env_perturbation=False,
    ),
    _case(
        ThreeHydroxyacidTiterSchmidt2025Adapter,
        "schmidt2025",
        "three_hydroxyacid_titer_schmidt2025",
        ThreeHydroxyacidTiterSchmidt2025Dataset,
        TITER,
    ),
    _case(
        MuconateTiterLing2022Adapter,
        "ling2022",
        "muconate_titer_ling2022",
        MuconateTiterLing2022Dataset,
        TITER,
    ),
    _case(
        RelativeGrowthRateMohamed2020Adapter,
        "mohamed2020_relative_growth_rate",
        "relative_growth_rate_mohamed2020",
        RelativeGrowthRateMohamed2020Dataset,
        RESPONSE,
    ),
    _case(
        TaleGrowthRateMohamed2020Adapter,
        "mohamed2020_tale_growth_rate",
        "tale_growth_rate_mohamed2020",
        TaleGrowthRateMohamed2020Dataset,
        RESPONSE,
    ),
    _case(
        DodecanolTiterOpgenorth2019Adapter,
        "opgenorth2019",
        "dodecanol_titer_opgenorth2019",
        DodecanolTiterOpgenorth2019Dataset,
        TITER,
    ),
    _case(
        LimoneneFoldChangePglLibJervis2019Adapter,
        "jervis2019_pgllib",
        "limonene_fold_change_pgllib_jervis2019",
        LimoneneFoldChangePglLibJervis2019Dataset,
        METABOLITE,
    ),
    _case(
        LimoneneFoldChangePmvaLibJervis2019Adapter,
        "jervis2019_pmvalib",
        "limonene_fold_change_pmvalib_jervis2019",
        LimoneneFoldChangePmvaLibJervis2019Dataset,
        METABOLITE,
    ),
    _case(
        GrowthRateFong2005Adapter,
        "fong2005_growth_rate",
        "growth_rate_fong2005",
        GrowthRateFong2005Dataset,
        RESPONSE,
        env_perturbation=False,
    ),
    _case(
        LactateSecretionRateFong2005Adapter,
        "fong2005_secretion_rate",
        "lactate_secretion_rate_fong2005",
        LactateSecretionRateFong2005Dataset,
        SPECIFIC_PRODUCTIVITY,
        env_perturbation=False,
    ),
    _case(
        LactateTiterFong2005Adapter,
        "fong2005_titer",
        "lactate_titer_fong2005",
        LactateTiterFong2005Dataset,
        TITER,
        env_perturbation=False,
    ),
    # Kochanowski 2017 Tables EV3, EV5 and EV6: every environment carries a
    # perturbation; the two metabolite stores hold only the unedited wild type.
    _case(
        PromoterActivityKochanowski2017Adapter,
        "kochanowski2017_promoter_activity",
        "promoter_activity_kochanowski2017",
        PromoterActivityKochanowski2017Dataset,
        PROMOTER_ACTIVITY,
    ),
    # Taniguchi 2010 YFP library: one Venus fusion per record (1,018 of 1,018), one
    # M9 medium with no added compound.
    _case(
        ProteinCopyNumberTaniguchi2010Adapter,
        "taniguchi2010",
        "protein_copy_number_taniguchi2010",
        ProteinCopyNumberTaniguchi2010Dataset,
        PROTEIN_FLUORESCENCE,
        env_perturbation=False,
    ),
]
IDS = [b.case.adapter_cls.__name__ for b in BACTERIAL]


def graph_schema() -> dict[str, GraphSchemaEntry]:
    return graph_schema_from_yaml(
        (REPO_ROOT / SCHEMA_CONFIG_RELPATH).read_text(encoding="utf-8")
    )


def node_class(method_name: str) -> str:
    """The graph node class a conf node method writes (``... reference`` included)."""
    label = method_name.removesuffix(" (chunked)")
    if label == "experiment reference":
        return label
    return label.removesuffix(" reference")


def registered_bacterial_classes() -> set[type[Any]]:
    return {
        cls
        for cls in dataset_registry.values()
        if cls.__module__.startswith(BACTERIAL_PACKAGES)
    }


def case_for(dataset_cls: type[Any]) -> Bacterial:
    """The one case whose dataset class is ``dataset_cls``."""
    (match,) = [b for b in BACTERIAL if b.case.dataset_cls is dataset_cls]
    return match


def adapter_module(bacterial: Bacterial) -> ModuleType:
    """The adapter's own module, checked to be the one the case names."""
    module = importlib.import_module(f"torchcell.adapters.{bacterial.module}")
    assert bacterial.case.adapter_cls.__module__ == module.__name__
    return module


def assert_conf_registered_and_declared(bacterial: Bacterial) -> None:
    """Read through the gate's ``dataset_conf_methods``, as ``admit`` reads it."""
    _, table = cell_adapter_surface(
        (REPO_ROOT / CELL_ADAPTER_RELPATH).read_text(encoding="utf-8")
    )
    schema = graph_schema()
    names = dataset_conf_methods(bacterial.case.dataset_cls, REPO_ROOT)
    assert [n for n in names if n not in table] == []
    conf = yaml.safe_load(
        (REPO_ROOT / "torchcell/adapters/conf" / bacterial.case.conf_name).read_text(
            encoding="utf-8"
        )
    )
    node_names = [m["method_name"] for m in conf["cell_adapter"]["node_methods"]]
    classes = {node_class(n) for n in node_names}
    assert sorted(c for c in classes if c not in schema) == []
    assert all(schema[c].kind == "node" for c in classes)
    phenotype = bacterial.case.shape.phenotype
    assert {n for n in names if n.endswith("phenotype (chunked)")} == {
        f"{phenotype} (chunked)"
    }
    # one perturbation lane for every host, and no conf here serves a segregant genotype
    assert ("perturbation (chunked)" in names) is bacterial.case.shape.perturbation
    assert "segregant genotype (chunked)" not in names
    # one environment lane, phages included: each case pins whether its conf enables it
    assert ("environment perturbation (chunked)" in names) is (
        bacterial.case.shape.env_perturbation
    )


def assert_gate_resolves_own_files(bacterial: Bacterial) -> None:
    """``kg_manifest`` fingerprints this dataset's own module and conf."""
    assert dataset_adapter_files(bacterial.case.dataset_cls, REPO_ROOT) == [
        f"torchcell/adapters/{bacterial.module}.py",
        f"torchcell/adapters/conf/{bacterial.case.conf_name}",
    ]


# --------------------------------------------------------------------------- #
# Data-gated: each adapter over its dev-tree LMDB
# --------------------------------------------------------------------------- #
RECORDS = 200
# Chunked node methods a conf enables only when the records carry that sub-object.
ENV_PERTURBATION_NODE = "environment perturbation (chunked)"
PHAGE_NODE_LABEL = "phage perturbation"
OPTIONAL_FAMILIES = (
    "perturbation (chunked)",
    "crispr construct (chunked)",
    ENV_PERTURBATION_NODE,
)
STORE_FILES = (
    "processed/lmdb",
    "preprocess/build_manifest.json",
    "preprocess/experiment_reference_index.json",
)


def _dev_root(dataset_cls: type[Any]) -> str:
    params = inspect.signature(dataset_cls.__init__).parameters
    return osp.join(os.environ["DATA_ROOT"], params["root"].default)


def _run(adapter: Any, view: Any, kind: str) -> list[Any]:
    """Every enabled method of ``kind``: reference methods, then ONE chunked pass."""
    if kind == "node":
        table, conf, pass_name = (
            adapter.node_methods,
            adapter.config.cell_adapter.node_methods,
            SINGLE_PASS_NODES,
        )
    else:
        table, conf, pass_name = (
            adapter.edge_methods,
            adapter.config.cell_adapter.edge_methods,
            SINGLE_PASS_EDGES,
        )
    enabled = {m["method_name"] for m in conf}
    out: list[Any] = []
    chunked = []
    for name, method in table:
        if name not in enabled:
            continue
        if method.__name__.startswith("_get_"):
            out.extend(method())
        else:
            chunked.append((name, method))
    adapter._single_pass_methods = chunked
    out.extend(adapter._all_chunked(view, pass_name, inprocess=True))
    return out


def _phage_leaves(records: Any) -> int:
    """The phage perturbations the records carry, counted off the records themselves."""
    total = 0
    for i in range(len(records)):
        item = records.transform_item(records[i])
        total += sum(
            isinstance(perturbation, PhagePerturbation)
            for perturbation in item["experiment"].environment.perturbations
        )
    records.close_lmdb()
    return total


def _phage_bearing_view(dataset: Any) -> Any | None:
    """A view over the records of the first reference whose environment carries a phage.

    The prefix view the other checks run over is NOT guaranteed to hold one: a dataset
    that also measures unchallenged controls can order those records first, and Mutalik
    2020's leading 3,667 records are exactly that, their environment carrying no
    perturbation at all (measured on its dev store, 2026.10.07). ``member_indices`` names
    the records of one reference, so a phage is present in this view by construction, and
    it is read off the reference index the store already caches (``STORE_FILES``) rather
    than found by scanning records. ``None`` when no reference carries a phage, which is
    read off the data and not off a shape flag.
    """
    phage_references = [
        entry
        for entry in dataset.experiment_reference_index
        if any(
            isinstance(perturbation, PhagePerturbation)
            for perturbation in entry.reference.environment_reference.perturbations
        )
    ]
    if not phage_references:
        return None
    return dataset[phage_references[0].member_indices[:RECORDS]]


def _phage_partition(adapter: Any, records: Any) -> list[Any]:
    """The one environment-perturbation method over records that carry a phage.

    Since the ontology unification (G, 2026-10-15) one method serves every environment
    leaf and chooses the label by leaf: a ``PhagePerturbation`` is written as ``phage
    perturbation`` and every other leaf as ``environment perturbation``. Run on records
    that do carry a phage, the phage node count equals the phage leaves read straight off
    the records (so a view that carries none would assert nothing is a phage rather than
    pass vacuously), no node labelled ``environment perturbation`` has
    ``perturbation_type == "phage"``, and no id is written under both labels.

    Returns the phage nodes.
    """
    by_name = dict(adapter.node_methods)
    adapter._single_pass_methods = [
        (ENV_PERTURBATION_NODE, by_name[ENV_PERTURBATION_NODE])
    ]
    nodes = adapter._all_chunked(records, SINGLE_PASS_NODES, inprocess=True)
    phages = [n for n in nodes if n.get_label() == PHAGE_NODE_LABEL]
    served = [n for n in nodes if n.get_label() != PHAGE_NODE_LABEL]
    assert len(phages) == _phage_leaves(records)
    assert {n.get_label() for n in served} <= {"environment perturbation"}
    assert all(n.get_properties().get("perturbation_type") != "phage" for n in served)
    assert not {n.get_id() for n in phages} & {n.get_id() for n in served}
    return phages


def assert_dev_store_graph(
    bacterial: Bacterial, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The adapter over its dev-tree LMDB emits a closed, declared, lossless graph."""
    root = _dev_root(bacterial.case.dataset_cls)
    missing = [rel for rel in STORE_FILES if not osp.exists(osp.join(root, rel))]
    if missing:
        pytest.skip(f"dev store at {root} is absent or mid-rebuild: no {missing}")
    install_recorder(monkeypatch)
    dataset = bacterial.case.dataset_cls(root=root)
    adapter = bacterial.case.adapter_cls(
        dataset=dataset, process_workers=1, io_workers=0
    )
    view = dataset[0 : min(len(dataset), RECORDS)]

    nodes = _run(adapter, view, "node")
    edges = _run(adapter, view, "edge")

    schema = graph_schema()
    labels = {node.get_label() for node in nodes}
    assert sorted(label for label in labels if label not in schema) == []
    for node in nodes:
        # BioCypherNode.get_properties() also reports the node's id and preferred_id
        declared = set(schema[node.get_label()].properties) | {"id", "preferred_id"}
        assert set(node.get_properties()) <= declared, node.get_label()
    node_ids = {node.get_id() for node in nodes}
    dangling = [
        (edge.get_label(), edge.get_source_id(), edge.get_target_id())
        for edge in edges
        if edge.get_source_id() not in node_ids or edge.get_target_id() not in node_ids
    ]
    assert dangling == []
    shape = bacterial.case.shape
    assert shape.phenotype in labels
    # every gene-perturbation leaf of every host is a `perturbation` node, or a
    # `sequence variant perturbation` node (is_a perturbation) when it composes a call;
    # which leaves a store carries is read off its records, not off the shape
    assert ("perturbation" in labels) is shape.perturbation
    if "sequence variant perturbation" in labels:
        assert shape.perturbation
    assert ("crispr construct" in labels) is shape.crispr
    # the one environment lane: its two labels together are present exactly when the
    # conf enables the lane and the leading records carry an environment leaf
    assert (labels & {"environment perturbation", PHAGE_NODE_LABEL}) <= (
        {"environment perturbation", PHAGE_NODE_LABEL}
        if shape.env_perturbation
        else set()
    )

    # The converse: a sub-object family the conf leaves OFF is absent from the records,
    # so the enable-list drops nothing they carry.
    enabled = {m["method_name"] for m in adapter.config.cell_adapter.node_methods}
    left_off = [
        (name, method)
        for name, method in adapter.node_methods
        if name in OPTIONAL_FAMILIES and name not in enabled
    ]
    adapter._single_pass_methods = left_off
    assert adapter._all_chunked(view, SINGLE_PASS_NODES, inprocess=True) == []

    phage_view = _phage_bearing_view(dataset)
    if phage_view is None:
        return
    # Over records that carry a phage by construction, which is what keeps the partition
    # check from being vacuous for a dataset whose leading records are unchallenged
    # controls; the conf must enable the lane, or the phage would get an edge and no node.
    assert bacterial.case.shape.env_perturbation
    assert _phage_partition(adapter, phage_view)
