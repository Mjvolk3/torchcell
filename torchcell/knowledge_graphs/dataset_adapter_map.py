"""Mapping from yeast and bacterial dataset classes to their BioCypher adapters.

Two maps, because the public graph and the in-house data are different stores:
``dataset_adapter_map`` holds the PUBLIC datasets, and ``PRIVATE_DATASET_ADAPTER_MAP``
holds the private ones (``torchcell/datasets/private_torchcell/``). The build reads the
public map by default and only unions the private one when run with
``--include-private``, so a private dataset cannot be served by being listed in a
config: the class's own ``visibility`` decides, and the gate lives in
``build_adapter_map`` below.

The ORGANISM switch works the same way. Every mapped class declares
``organism: ClassVar[Organism]``; a build is asked for an organism set
(``--organisms scerevisiae,ecoli,pputida``, read off ``sys.argv`` by
``take_organisms_flag``, all three when absent), ``build_adapter_map`` keeps the classes
whose declared organism is in it, and ``refuse_organism_mismatch`` names a configured
class outside it instead of dropping it, so a yeast-only build is a build of exactly the
yeast datasets and says so.
"""

from collections.abc import Mapping

from torchcell.adapters import (
    AbsoluteGrowthRateChoe2019Adapter,
    AminoAcidCooper2010Adapter,
    AminoAcidMulleder2016Adapter,
    AminoAcidTengolics2024Adapter,
    AminoAcidYu2021Adapter,
    AuxotrophyGrowthRateMulleder2012Adapter,
    BarcodeIntensityKofoed2015Adapter,
    BetaKetoadipateTiterWerner2023Adapter,
    BetaxanthinCachera2023Adapter,
    BiofuelTiterBrunk2016Adapter,
    BioscreenGenerationTimeMukherjee2021Adapter,
    BioscreenLagTimeMukherjee2021Adapter,
    BioscreenYieldMukherjee2021Adapter,
    Bloom2019Adapter,
    Boocock2025Adapter,
    BulkDilutionRnaseqSu2023Adapter,
    ButanolLibraryEnrichmentReyes2011Adapter,
    CampaignProteomeCarruthers2025Adapter,
    CarbonSourceTong2020Adapter,
    CarotenoidOzaydin2013Adapter,
    CaudalPanTranscriptome2024Adapter,
    CellYieldDeChiara2022Adapter,
    CellYieldMukherjee2021Adapter,
    CrispriArrayYunus2026Adapter,
    CrispriChemgenChoe2025Adapter,
    CrispriCrossRachwalski2024Adapter,
    CrispriDifferentialProteomeYunus2026Adapter,
    CrispriGeneFitnessWang2018Adapter,
    CrispriGuideFfaEnrichmentFang2025Adapter,
    CrispriGuideFitnessMcGlincy2021Adapter,
    CrispriGuideFitnessWang2018Adapter,
    CrispriKnockdownCui2018Adapter,
    CrispriKnockdownYunus2026Adapter,
    CrispriPanelProteomeYunus2026Adapter,
    CrispriScreenRousset2018Adapter,
    CrispriSegregantGoldstein2025Adapter,
    CrisprOrfSmorfDeletionGuo2018Adapter,
    CrisprPineneToleranceNiu2019Adapter,
    CrisprSgs1SubstitutionGuo2018Adapter,
    CrisprSgs1TilingGuo2018Adapter,
    DegronChemicalInteractionGameiro2025Adapter,
    DegronGrowthValenti2025Adapter,
    DiploidMosaicGrowthSadhu2016Adapter,
    DmfCostanzo2016Adapter,
    DmfKuzmin2018Adapter,
    DmfKuzmin2020Adapter,
    DmiCostanzo2016Adapter,
    DmiKuzmin2018Adapter,
    DmiKuzmin2020Adapter,
    DmiSharifpoor2012Adapter,
    DmMicroarraySameith2015Adapter,
    DmsHsp90Flynn2020Adapter,
    DmsUbiquitinMavor2016Adapter,
    DnaDamageSensitivityBennett2001Adapter,
    DodecanolTiterOpgenorth2019Adapter,
    DoublingTimeCaglar2017Adapter,
    DoublingTimeDeChiara2022Adapter,
    Douglas2012BarflexColonySizeAdapter,
    Douglas2012BarflexOverexpressionAdapter,
    Douglas2012Dun1SdlConfirmationAdapter,
    DrugTreatmentDropSeqUrbonaite2021Adapter,
    EnvChemgenAuesukaree2009Adapter,
    EnvChemgenCostanzo2021Adapter,
    EnvChemgenGirgis2009Adapter,
    EnvChemgenHoepfner2014Adapter,
    EnvChemgenMira2010Adapter,
    EnvChemgenMota2024Adapter,
    EnvChemgenNichols2011Adapter,
    EnvChemgenParsons2006Adapter,
    EnvChemgenPereira2014Adapter,
    EnvChemgenPiotrowski2017Adapter,
    EnvChemgenShiver2016Adapter,
    EnvChemgenSousa2013bAdapter,
    EnvChemgenVanacloig2022Adapter,
    EnvChemgenWang2015Adapter,
    EnvChemgenWang2024Adapter,
    EnvChemgenWildenhain2015Adapter,
    EnvChemgenYoshikawa2009Adapter,
    EnvMetalDepletionEffectAulakh2025Adapter,
    EnvMetalDepletionFitnessAulakh2025Adapter,
    EnvMetalTnseqRoyet2025Adapter,
    ExometaboliteBrunk2016Adapter,
    FattyAcidXue2025Adapter,
    FfaTiterFang2025Adapter,
    FineMappingMosaicGrowthSadhu2016Adapter,
    FitnessContrastBorchert2023Adapter,
    FitnessDeutschbauer2005Adapter,
    FluxBlank2005Adapter,
    FluxCzajka2022Adapter,
    FluxIshii2007Adapter,
    FluxLi2021Adapter,
    FreeFattyAcidDegradationValencia2022Adapter,
    FreeFattyAcidTiterValencia2022Adapter,
    FurfuralToleranceXiao2014Adapter,
    GeneEssentialityBaba2006Adapter,
    GeneEssentialityGerdes2003Adapter,
    GeneEssentialityGoodall2018Adapter,
    GeneEssentialityPrice2018EcoliAdapter,
    GeneEssentialitySgdAdapter,
    GeneInteractionBabu2014Adapter,
    GeneInteractionButland2008Adapter,
    GenerationTimeMukherjee2021Adapter,
    GenomeArchitecturePuddu2019Adapter,
    GenomicDnaRatioGasch2001Adapter,
    GfpAbundanceYofe2016Adapter,
    GradedGeneEssentialityGoodall2018Adapter,
    GradedGeneEssentialityRoyet2025Adapter,
    GrowthAucRapp2026Adapter,
    GrowthCurveSplitSeqBrettner2024Adapter,
    GrowthRateCampos2018Adapter,
    GrowthRateChoe2019Adapter,
    GrowthRateFong2005Adapter,
    GrowthRateKochanowski2017Adapter,
    GrowthRateLamoureux2023Adapter,
    GrowthRateS23Schmidt2016Adapter,
    GrowthRateSchmidt2016Adapter,
    GrowthWang2015Adapter,
    GrowthYieldBaba2006Adapter,
    Hale2024Adapter,
    HeatShockSurvivalGibney2013Adapter,
    HetHillenmeyer2008Adapter,
    HomHillenmeyer2008Adapter,
    IndigoidineTiterBanerjee2020Adapter,
    InductionTimecourseHackett2020Adapter,
    IsobutanolScreenLopez2024Adapter,
    IsobutanolValidatedLopez2024Adapter,
    IsolateBarseqDutta2026Adapter,
    IsolateGrowthPeter2018Adapter,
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
    Lian2019Adapter,
    LifeCycleDeChiara2022Adapter,
    LimoneneFoldChangePglLibJervis2019Adapter,
    LimoneneFoldChangePmvaLibJervis2019Adapter,
    LocalizationChong2015Adapter,
    LscCellYieldMukherjee2021Adapter,
    LscGenerationTimeMukherjee2021Adapter,
    MetaboliteChoe2019Adapter,
    MetaboliteDaSilveira2014Adapter,
    MetaboliteGrowthPhaseMenasalvas2025Adapter,
    MetaboliteIntensityRapp2026Adapter,
    MetaboliteKochanowski2017Adapter,
    MetaboliteProductionPhaseMenasalvas2025Adapter,
    MetaboliteRelativeKochanowski2017Adapter,
    MetaboliteZelezniak2018Adapter,
    MetabolomeBoer2010Adapter,
    MetabolomeBrunk2016Adapter,
    MetabolomeFuhrer2017Adapter,
    MetabolomeIshii2007Adapter,
    MetabolomeRapp2026Adapter,
    MetabolomeSchastnaya2021Adapter,
    MicroarrayBrauer2008Adapter,
    MicroarrayKemmeren2014Adapter,
    MicroarrayRatioAiroldi2016Adapter,
    MicroarrayRatioGasch2000Adapter,
    MicroarrayRatioGasch2001Adapter,
    MicroarrayRatioSmith2008Adapter,
    MicroarrayRatioSpellman1998Adapter,
    MicroarrayScoreHu2007Adapter,
    MismatchCrispriFitnessHawkins2020Adapter,
    MnaseMappedFragmentKaplan2009Adapter,
    MnaseNucleosomeOccupancyKaplan2009Adapter,
    MomenRoknabadi2020Adapter,
    Mormino2022Adapter,
    MorphologyCampos2018Adapter,
    MorphologySilvis2021Adapter,
    MrnaFractionBalakrishnan2022Adapter,
    MrnaTurnoverContrastSun2013Adapter,
    MrnaTurnoverSun2013Adapter,
    MuconateTiterLing2022Adapter,
    NadalRibellesPerturbSeq2025Adapter,
    NeurosporeneProductivityFarasat2014Adapter,
    Nguessan2025Adapter,
    NucleosomePositionBrogaard2012Adapter,
    ObjectFeaturesHandfield2013Adapter,
    OpticalDensityKuroda2019Adapter,
    OrganicAcidYoshida2012Adapter,
    OverexpressionToxicitySopko2006Adapter,
    PBodyKofoed2015Adapter,
    PhageRbTnseqMutalik2020Adapter,
    PhosphositeIntensityPotel2018Adapter,
    PineneFoldChangeNiu2019Adapter,
    PooledBarcodeMpraRenganaath2020Adapter,
    PooledPromoterExpressionVaishnav2022Adapter,
    PromoterActivityEmsDuveau2021Adapter,
    PromoterActivityEmsRetestDuveau2021Adapter,
    PromoterActivityKochanowski2017Adapter,
    PromoterActivitySingleSiteDuveau2021Adapter,
    PromoterReporterKeren2013Adapter,
    PromoterReporterMohiuddin2022Adapter,
    ProteinAbundanceChong2015Adapter,
    ProteinAbundanceNativeprGfpWeill2018Adapter,
    ProteinAbundanceNop1prGfpWeill2018Adapter,
    ProteinAbundanceTef2prMcherryWeill2018Adapter,
    ProteinAbundanceTkach2012Adapter,
    ProteinCopyNumberTaniguchi2010Adapter,
    ProteinFluorescenceValenti2025Adapter,
    ProteinFoldChangeCaglar2017Adapter,
    ProteinFoldChangeChong2015Adapter,
    ProteinFoldChangeTkach2012Adapter,
    ProteinFragmentComplementationFaure2022Adapter,
    ProteinMoleculesChong2015Adapter,
    ProteinSynthesisRateLi2014Adapter,
    ProteinTurnoverChristiano2014Adapter,
    ProteinTurnoverGupta2024Adapter,
    ProteinTurnoverLahtvee2017Adapter,
    ProteinTurnoverMartinPerez2017Adapter,
    ProteinTurnoverMuenzner2024Adapter,
    ProteomeBanerjee2025Adapter,
    ProteomeBrunk2016Adapter,
    ProteomeCaglar2017Adapter,
    ProteomeCarruthers2025Adapter,
    ProteomeDeSiqueira2025Adapter,
    ProteomeDetection30Teyssonniere2024Adapter,
    ProteomeIshii2007Adapter,
    ProteomeLahtvee2017Adapter,
    ProteomeLim2025Adapter,
    ProteomeLog10PercentDeSiqueira2025Adapter,
    ProteomeMartinPerez2017Adapter,
    ProteomeMenasalvas2025Adapter,
    ProteomeMessner2021Adapter,
    ProteomeMessner2023Adapter,
    ProteomeMori2021Adapter,
    ProteomeMuenzner2024Adapter,
    ProteomePercentDeSiqueira2025Adapter,
    ProteomeReplicateIntensitySchmidt2016Adapter,
    ProteomeSchmidt2016Adapter,
    ProteomeSegregantJakobson2025Adapter,
    ProteomeSrmSet1Schmidt2016Adapter,
    ProteomeSrmSet2Schmidt2016Adapter,
    ProteomeTeyssonniere2024Adapter,
    ProteomeTimecourseMartinPerez2017Adapter,
    ProteomeTimecourseMuenzner2024Adapter,
    ProteomeXia2022Adapter,
    ProteomeYu2021Adapter,
    ProteomeZelezniak2018Adapter,
    PutidaPrecise321Lim2022Adapter,
    RbTnseqBorchert2023Adapter,
    RbTnseqBorchert2024Adapter,
    RbTnseqFitnessBrowserEcoliAdapter,
    RbTnseqFitnessBrowserPutidaAdapter,
    RbTnseqPrice2018EcoliAdapter,
    RbTnseqTeteneva2024Adapter,
    RbTnseqWetmore2015Adapter,
    RelativeGrowthRateMohamed2020Adapter,
    RibosomeFootprintWeinberg2016Adapter,
    RnaiToleranceCrook2016Adapter,
    RnaseqCaglar2017Adapter,
    RnaseqDong2021Adapter,
    RnaseqGuzman2018Adapter,
    RnaseqLamoureux2023Adapter,
    RnaSeqLogExpressionNagalakshmi2008Adapter,
    RnaseqPublicK12Lamoureux2023Adapter,
    RnaSeqRpkmWeinberg2016Adapter,
    ScmdOhnuki2018Adapter,
    ScmdOhnuki2022Adapter,
    ScRnaSeqLagPhaseJariani2020Adapter,
    ScRnaseqSu2023Adapter,
    SdlSharifpoor2012Adapter,
    SdlSpotAssaySharifpoor2012Adapter,
    Sec14GrowthRoy2018Adapter,
    SegregantFitnessNguyenBa2022Adapter,
    SegregantGrowthBloom2013Adapter,
    SegregantGrowthSadhu2016Adapter,
    SegregantRNASeqAlbert2018Adapter,
    SingleCellExpressionNadalRibelles2019Adapter,
    SingleCellNaClGasch2017Adapter,
    SingleChannelMicroarrayCauston2001Adapter,
    SmfBaryshnikova2010Adapter,
    SmfCostanzo2016Adapter,
    SmfKuzmin2018Adapter,
    SmfKuzmin2020Adapter,
    SmfODuibhir2014Adapter,
    Smith2006Adapter,
    Smith2016Adapter,
    SmMicroarraySameith2015Adapter,
    SynthLethalityYeastSynthLethDbAdapter,
    SynthRescueSharifpoor2012Adapter,
    SynthRescueYeastSynthLethDbAdapter,
    TagFitnessDeutschbauer2005Adapter,
    TaleGrowthRateMohamed2020Adapter,
    TargetedMetabolomeRapp2026Adapter,
    TcaMetaboliteTengolics2024Adapter,
    TfDeletionPseudobulkJackson2020Adapter,
    ThreeHydroxyacidTiterSchmidt2025Adapter,
    TmfKuzmin2018Adapter,
    TmfKuzmin2020Adapter,
    TmiKuzmin2018Adapter,
    TmiKuzmin2020Adapter,
    ToleranceFactorKuroda2019Adapter,
    TranscriptBoundaryNagalakshmi2008Adapter,
    TranscriptionFactorKnockoutChoe2019Adapter,
    TrnaFitnessDomingo2018Adapter,
    UntargetedMetabolomeTengolics2024Adapter,
    ValerolactamTiterThompson2019Adapter,
)
from torchcell.adapters.carruthers2025_proteome_fold_change_adapter import (
    ProteomeFoldChangeCarruthers2025Adapter,
)
from torchcell.adapters.lim2025_proteome_fold_change_adapter import (
    ProteomeFoldChangeLim2025Adapter,
)
from torchcell.adapters.lim2025_tale_growth_rate_adapter import (
    TaleGrowthRateLim2025Adapter,
)
from torchcell.adapters.ohya2005_adapter import ScmdOhya2005Adapter
from torchcell.adapters.volk2021_inhibitor_bioscreen_adapter import (
    InhibitorBioscreenVolk2021Adapter,
)
from torchcell.data.experiment_dataset import (
    ALL_ORGANISMS,
    Organism,
    Visibility,
    dataset_organism,
    format_organisms,
    parse_organisms,
)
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
from torchcell.datasets.private_torchcell.volk2021_inhibitor_bioscreen import (
    InhibitorBioscreenVolk2021Dataset,
)
from torchcell.datasets.scerevisiae.airoldi2016 import MicroarrayRatioAiroldi2016Dataset
from torchcell.datasets.scerevisiae.albert2018 import SegregantRNASeqAlbert2018Dataset
from torchcell.datasets.scerevisiae.auesukaree2009 import (
    EnvChemgenAuesukaree2009Dataset,
)
from torchcell.datasets.scerevisiae.aulakh2025 import (
    EnvMetalDepletionEffectAulakh2025Dataset,
    EnvMetalDepletionFitnessAulakh2025Dataset,
)
from torchcell.datasets.scerevisiae.baryshnikova2010 import SmfBaryshnikova2010Dataset
from torchcell.datasets.scerevisiae.bennett2001 import (
    DnaDamageSensitivityBennett2001Dataset,
)
from torchcell.datasets.scerevisiae.blank2005 import FluxBlank2005Dataset
from torchcell.datasets.scerevisiae.bloom2013 import SegregantGrowthBloom2013Dataset
from torchcell.datasets.scerevisiae.bloom2019 import Bloom2019Dataset
from torchcell.datasets.scerevisiae.boer2010 import MetabolomeBoer2010Dataset
from torchcell.datasets.scerevisiae.boocock2025 import Boocock2025Dataset
from torchcell.datasets.scerevisiae.brauer2008 import MicroarrayBrauer2008Dataset
from torchcell.datasets.scerevisiae.brettner2024 import (
    GrowthCurveSplitSeqBrettner2024Dataset,
)
from torchcell.datasets.scerevisiae.brogaard2012 import (
    NucleosomePositionBrogaard2012Dataset,
)
from torchcell.datasets.scerevisiae.cachera2023 import BetaxanthinCachera2023Dataset
from torchcell.datasets.scerevisiae.caudal2024 import CaudalPanTranscriptome2024Dataset
from torchcell.datasets.scerevisiae.causton2001 import (
    SingleChannelMicroarrayCauston2001Dataset,
)
from torchcell.datasets.scerevisiae.chong2015 import (
    LocalizationChong2015Dataset,
    ProteinAbundanceChong2015Dataset,
    ProteinFoldChangeChong2015Dataset,
    ProteinMoleculesChong2015Dataset,
)
from torchcell.datasets.scerevisiae.christiano2014 import (
    ProteinTurnoverChristiano2014Dataset,
)
from torchcell.datasets.scerevisiae.cooper2010 import AminoAcidCooper2010Dataset
from torchcell.datasets.scerevisiae.costanzo2016 import (
    DmfCostanzo2016Dataset,
    DmiCostanzo2016Dataset,
    SmfCostanzo2016Dataset,
)
from torchcell.datasets.scerevisiae.costanzo2021 import EnvChemgenCostanzo2021Dataset
from torchcell.datasets.scerevisiae.crook2016 import RnaiToleranceCrook2016Dataset
from torchcell.datasets.scerevisiae.dasilveira2014 import (
    MetaboliteDaSilveira2014Dataset,
)
from torchcell.datasets.scerevisiae.dechiara2022 import (
    CellYieldDeChiara2022Dataset,
    DoublingTimeDeChiara2022Dataset,
    LifeCycleDeChiara2022Dataset,
)
from torchcell.datasets.scerevisiae.deutschbauer2005 import (
    FitnessDeutschbauer2005Dataset,
    TagFitnessDeutschbauer2005Dataset,
)
from torchcell.datasets.scerevisiae.domingo2018 import TrnaFitnessDomingo2018Dataset
from torchcell.datasets.scerevisiae.dong2021 import RnaseqDong2021Dataset
from torchcell.datasets.scerevisiae.douglas2012 import (
    Douglas2012BarflexColonySizeDataset,
    Douglas2012BarflexOverexpressionDataset,
    Douglas2012Dun1SdlConfirmationDataset,
)
from torchcell.datasets.scerevisiae.dutta2026 import IsolateBarseqDutta2026Dataset
from torchcell.datasets.scerevisiae.duveau2021 import (
    PromoterActivityEmsDuveau2021Dataset,
    PromoterActivityEmsRetestDuveau2021Dataset,
    PromoterActivitySingleSiteDuveau2021Dataset,
)
from torchcell.datasets.scerevisiae.faure2022 import (
    ProteinFragmentComplementationFaure2022Dataset,
)
from torchcell.datasets.scerevisiae.flynn2020 import DmsHsp90Flynn2020Dataset
from torchcell.datasets.scerevisiae.gameiro2025 import (
    DegronChemicalInteractionGameiro2025Dataset,
)
from torchcell.datasets.scerevisiae.gasch2000 import MicroarrayRatioGasch2000Dataset
from torchcell.datasets.scerevisiae.gasch2001 import (
    GenomicDnaRatioGasch2001Dataset,
    MicroarrayRatioGasch2001Dataset,
)
from torchcell.datasets.scerevisiae.gasch2017 import SingleCellNaClGasch2017Dataset
from torchcell.datasets.scerevisiae.gibney2013 import HeatShockSurvivalGibney2013Dataset
from torchcell.datasets.scerevisiae.goldstein2025 import (
    CrispriSegregantGoldstein2025Dataset,
)
from torchcell.datasets.scerevisiae.guo2018 import (
    CrisprOrfSmorfDeletionGuo2018Dataset,
    CrisprSgs1SubstitutionGuo2018Dataset,
    CrisprSgs1TilingGuo2018Dataset,
)
from torchcell.datasets.scerevisiae.hackett2020 import (
    InductionTimecourseHackett2020Dataset,
)
from torchcell.datasets.scerevisiae.hale2024 import CrispriSegregantHale2024Dataset
from torchcell.datasets.scerevisiae.handfield2013 import (
    ObjectFeaturesHandfield2013Dataset,
)
from torchcell.datasets.scerevisiae.hillenmeyer2008 import (
    HetHillenmeyer2008Dataset,
    HomHillenmeyer2008Dataset,
)
from torchcell.datasets.scerevisiae.hoepfner2014 import EnvChemgenHoepfner2014Dataset
from torchcell.datasets.scerevisiae.hu2007 import MicroarrayScoreHu2007Dataset
from torchcell.datasets.scerevisiae.jackson2020 import (
    TfDeletionPseudobulkJackson2020Dataset,
)
from torchcell.datasets.scerevisiae.jakobson2025 import (
    ProteomeSegregantJakobson2025Dataset,
)
from torchcell.datasets.scerevisiae.jariani2020 import (
    ScRnaSeqLagPhaseJariani2020Dataset,
)
from torchcell.datasets.scerevisiae.kaplan2009 import (
    MnaseMappedFragmentKaplan2009Dataset,
    MnaseNucleosomeOccupancyKaplan2009Dataset,
)
from torchcell.datasets.scerevisiae.kemmeren2014 import MicroarrayKemmeren2014Dataset
from torchcell.datasets.scerevisiae.keren2013 import PromoterReporterKeren2013Dataset
from torchcell.datasets.scerevisiae.kofoed2015 import (
    BarcodeIntensityKofoed2015Dataset,
    PBodyKofoed2015Dataset,
)
from torchcell.datasets.scerevisiae.kuroda2019 import (
    OpticalDensityKuroda2019Dataset,
    ToleranceFactorKuroda2019Dataset,
)
from torchcell.datasets.scerevisiae.kuzmin2018 import (
    DmfKuzmin2018Dataset,
    DmiKuzmin2018Dataset,
    SmfKuzmin2018Dataset,
    TmfKuzmin2018Dataset,
    TmiKuzmin2018Dataset,
)
from torchcell.datasets.scerevisiae.kuzmin2020 import (
    DmfKuzmin2020Dataset,
    DmiKuzmin2020Dataset,
    SmfKuzmin2020Dataset,
    TmfKuzmin2020Dataset,
    TmiKuzmin2020Dataset,
)
from torchcell.datasets.scerevisiae.lahtvee2017 import (
    ProteinTurnoverLahtvee2017Dataset,
    ProteomeLahtvee2017Dataset,
)
from torchcell.datasets.scerevisiae.lian2019 import CrisprMagicLian2019Dataset
from torchcell.datasets.scerevisiae.lopez2024 import (
    IsobutanolScreenLopez2024Dataset,
    IsobutanolValidatedLopez2024Dataset,
)
from torchcell.datasets.scerevisiae.martinperez2017 import (
    ProteinTurnoverMartinPerez2017Dataset,
    ProteomeMartinPerez2017Dataset,
    ProteomeTimecourseMartinPerez2017Dataset,
)
from torchcell.datasets.scerevisiae.mavor2016 import DmsUbiquitinMavor2016Dataset
from torchcell.datasets.scerevisiae.mcglincy2021 import (
    CrispriGuideFitnessMcGlincy2021Dataset,
)
from torchcell.datasets.scerevisiae.messner2021 import ProteomeMessner2021Dataset
from torchcell.datasets.scerevisiae.messner2023 import ProteomeMessner2023Dataset
from torchcell.datasets.scerevisiae.mira2010 import EnvChemgenMira2010Dataset
from torchcell.datasets.scerevisiae.momen_roknabadi2020 import (
    CrispriDepletionMomenRoknabadi2020Dataset,
)
from torchcell.datasets.scerevisiae.mormino2022 import CrispriMormino2022Dataset
from torchcell.datasets.scerevisiae.mota2024 import EnvChemgenMota2024Dataset
from torchcell.datasets.scerevisiae.muenzner2024 import (
    ProteinTurnoverMuenzner2024Dataset,
    ProteomeMuenzner2024Dataset,
    ProteomeTimecourseMuenzner2024Dataset,
)
from torchcell.datasets.scerevisiae.mukherjee2021 import (
    BioscreenGenerationTimeMukherjee2021Dataset,
    BioscreenLagTimeMukherjee2021Dataset,
    BioscreenYieldMukherjee2021Dataset,
    CellYieldMukherjee2021Dataset,
    GenerationTimeMukherjee2021Dataset,
    LscCellYieldMukherjee2021Dataset,
    LscGenerationTimeMukherjee2021Dataset,
)
from torchcell.datasets.scerevisiae.mulleder2012 import (
    AuxotrophyGrowthRateMulleder2012Dataset,
)
from torchcell.datasets.scerevisiae.mulleder2016 import AminoAcidMulleder2016Dataset
from torchcell.datasets.scerevisiae.nadal_ribelles2019 import (
    SingleCellExpressionNadalRibelles2019Dataset,
)
from torchcell.datasets.scerevisiae.nadal_ribelles2025 import (
    NadalRibellesPerturbSeq2025Dataset,
)
from torchcell.datasets.scerevisiae.nagalakshmi2008 import (
    RnaSeqLogExpressionNagalakshmi2008Dataset,
    TranscriptBoundaryNagalakshmi2008Dataset,
)
from torchcell.datasets.scerevisiae.nguessan2025 import Nguessan2025Dataset
from torchcell.datasets.scerevisiae.nguyenba2022 import (
    SegregantFitnessNguyenBa2022Dataset,
)
from torchcell.datasets.scerevisiae.oduibhir2014 import SmfODuibhir2014Dataset
from torchcell.datasets.scerevisiae.ohnuki2018 import ScmdOhnuki2018Dataset
from torchcell.datasets.scerevisiae.ohnuki2022 import ScmdOhnuki2022Dataset
from torchcell.datasets.scerevisiae.ohya2005 import ScmdOhya2005Dataset
from torchcell.datasets.scerevisiae.ozaydin2013 import CarotenoidOzaydin2013Dataset
from torchcell.datasets.scerevisiae.parsons2006 import EnvChemgenParsons2006Dataset
from torchcell.datasets.scerevisiae.pereira2014 import EnvChemgenPereira2014Dataset
from torchcell.datasets.scerevisiae.peter2018 import IsolateGrowthPeter2018Dataset
from torchcell.datasets.scerevisiae.piotrowski2017 import (
    EnvChemgenPiotrowski2017Dataset,
)
from torchcell.datasets.scerevisiae.puddu2019 import GenomeArchitecturePuddu2019Dataset
from torchcell.datasets.scerevisiae.renganaath2020 import (
    PooledBarcodeMpraRenganaath2020Dataset,
)
from torchcell.datasets.scerevisiae.roy2018 import Sec14GrowthRoy2018Dataset
from torchcell.datasets.scerevisiae.sadhu2016 import (
    DiploidMosaicGrowthSadhu2016Dataset,
    FineMappingMosaicGrowthSadhu2016Dataset,
    SegregantGrowthSadhu2016Dataset,
)
from torchcell.datasets.scerevisiae.sameith2015 import (
    DmMicroarraySameith2015Dataset,
    SmMicroarraySameith2015Dataset,
)
from torchcell.datasets.scerevisiae.sgd import GeneEssentialitySgdDataset
from torchcell.datasets.scerevisiae.sharifpoor2012 import (
    DmiSharifpoor2012Dataset,
    SdlSharifpoor2012Dataset,
    SdlSpotAssaySharifpoor2012Dataset,
)
from torchcell.datasets.scerevisiae.sharifpoor2012_suppression import (
    SynthRescueSharifpoor2012Dataset,
)
from torchcell.datasets.scerevisiae.smith2006 import FattyAcidSmith2006Dataset
from torchcell.datasets.scerevisiae.smith2008 import MicroarrayRatioSmith2008Dataset
from torchcell.datasets.scerevisiae.smith2016 import CrispriChemgenSmith2016Dataset
from torchcell.datasets.scerevisiae.sopko2006 import (
    OverexpressionToxicitySopko2006Dataset,
)
from torchcell.datasets.scerevisiae.sousa2013b import EnvChemgenSousa2013bDataset
from torchcell.datasets.scerevisiae.spellman1998 import (
    MicroarrayRatioSpellman1998Dataset,
)
from torchcell.datasets.scerevisiae.su2023 import (
    BulkDilutionRnaseqSu2023Dataset,
    ScRnaseqSu2023Dataset,
)
from torchcell.datasets.scerevisiae.sun2013 import (
    MrnaTurnoverContrastSun2013Dataset,
    MrnaTurnoverSun2013Dataset,
)
from torchcell.datasets.scerevisiae.synth_leth_db import (
    SynthLethalityYeastSynthLethDbDataset,
    SynthRescueYeastSynthLethDbDataset,
)
from torchcell.datasets.scerevisiae.tengolics2024 import (
    AminoAcidTengolics2024Dataset,
    TcaMetaboliteTengolics2024Dataset,
    UntargetedMetabolomeTengolics2024Dataset,
)
from torchcell.datasets.scerevisiae.teyssonniere2024 import (
    ProteomeDetection30Teyssonniere2024Dataset,
    ProteomeTeyssonniere2024Dataset,
)
from torchcell.datasets.scerevisiae.tkach2012 import (
    ProteinAbundanceTkach2012Dataset,
    ProteinFoldChangeTkach2012Dataset,
)
from torchcell.datasets.scerevisiae.urbonaite2021 import (
    DrugTreatmentDropSeqUrbonaite2021Dataset,
)
from torchcell.datasets.scerevisiae.vaishnav2022 import (
    PooledPromoterExpressionVaishnav2022Dataset,
)
from torchcell.datasets.scerevisiae.valenti2025 import (
    DegronGrowthValenti2025Dataset,
    ProteinFluorescenceValenti2025Dataset,
)
from torchcell.datasets.scerevisiae.vanacloig2022 import EnvChemgenVanacloig2022Dataset
from torchcell.datasets.scerevisiae.weill2018 import (
    ProteinAbundanceNativeprGfpWeill2018Dataset,
    ProteinAbundanceNop1prGfpWeill2018Dataset,
    ProteinAbundanceTef2prMcherryWeill2018Dataset,
)
from torchcell.datasets.scerevisiae.weinberg2016 import (
    RibosomeFootprintWeinberg2016Dataset,
    RnaSeqRpkmWeinberg2016Dataset,
)
from torchcell.datasets.scerevisiae.wildenhain2015 import (
    EnvChemgenWildenhain2015Dataset,
)
from torchcell.datasets.scerevisiae.xia2022 import ProteomeXia2022Dataset
from torchcell.datasets.scerevisiae.xiao2014 import FurfuralToleranceXiao2014Dataset
from torchcell.datasets.scerevisiae.xue2025 import FattyAcidXue2025Dataset
from torchcell.datasets.scerevisiae.yofe2016 import GfpAbundanceYofe2016Dataset
from torchcell.datasets.scerevisiae.yoshida2012 import OrganicAcidYoshida2012Dataset
from torchcell.datasets.scerevisiae.yoshikawa2009 import EnvChemgenYoshikawa2009Dataset
from torchcell.datasets.scerevisiae.yu2021 import (
    AminoAcidYu2021Dataset,
    ProteomeYu2021Dataset,
)
from torchcell.datasets.scerevisiae.zelezniak2018 import (
    MetaboliteZelezniak2018Dataset,
    ProteomeZelezniak2018Dataset,
)

#: The PUBLIC datasets' adapters. Annotated ``dict[type, type]`` rather than left to
#: inference: the keys are ABCMeta instances (``ExperimentDataset`` is an ABC), and the
#: inferred ``dict[ABCMeta, ...]`` cannot be unioned with the private map below.
dataset_adapter_map: dict[type, type] = {
    SmfCostanzo2016Dataset: SmfCostanzo2016Adapter,
    DmfCostanzo2016Dataset: DmfCostanzo2016Adapter,
    DmiCostanzo2016Dataset: DmiCostanzo2016Adapter,
    SmfKuzmin2018Dataset: SmfKuzmin2018Adapter,
    SmfODuibhir2014Dataset: SmfODuibhir2014Adapter,
    DmfKuzmin2018Dataset: DmfKuzmin2018Adapter,
    TmfKuzmin2018Dataset: TmfKuzmin2018Adapter,
    DmiKuzmin2018Dataset: DmiKuzmin2018Adapter,
    TmiKuzmin2018Dataset: TmiKuzmin2018Adapter,
    SmfKuzmin2020Dataset: SmfKuzmin2020Adapter,
    DmfKuzmin2020Dataset: DmfKuzmin2020Adapter,
    TmfKuzmin2020Dataset: TmfKuzmin2020Adapter,
    DmiKuzmin2020Dataset: DmiKuzmin2020Adapter,
    TmiKuzmin2020Dataset: TmiKuzmin2020Adapter,
    GeneEssentialitySgdDataset: GeneEssentialitySgdAdapter,
    SynthLethalityYeastSynthLethDbDataset: SynthLethalityYeastSynthLethDbAdapter,
    SynthRescueYeastSynthLethDbDataset: SynthRescueYeastSynthLethDbAdapter,
    ScmdOhya2005Dataset: ScmdOhya2005Adapter,
    MicroarrayKemmeren2014Dataset: MicroarrayKemmeren2014Adapter,
    MicroarrayScoreHu2007Dataset: MicroarrayScoreHu2007Adapter,
    MicroarrayRatioAiroldi2016Dataset: MicroarrayRatioAiroldi2016Adapter,
    InductionTimecourseHackett2020Dataset: InductionTimecourseHackett2020Adapter,
    PooledPromoterExpressionVaishnav2022Dataset: (
        PooledPromoterExpressionVaishnav2022Adapter
    ),
    SmMicroarraySameith2015Dataset: SmMicroarraySameith2015Adapter,
    DmMicroarraySameith2015Dataset: DmMicroarraySameith2015Adapter,
    CaudalPanTranscriptome2024Dataset: CaudalPanTranscriptome2024Adapter,
    # De Chiara 2022: the 1,011-isolate panel's life cycle and growth
    LifeCycleDeChiara2022Dataset: LifeCycleDeChiara2022Adapter,
    DoublingTimeDeChiara2022Dataset: DoublingTimeDeChiara2022Adapter,
    CellYieldDeChiara2022Dataset: CellYieldDeChiara2022Adapter,
    ScmdOhnuki2018Dataset: ScmdOhnuki2018Adapter,
    ScmdOhnuki2022Dataset: ScmdOhnuki2022Adapter,
    CarotenoidOzaydin2013Dataset: CarotenoidOzaydin2013Adapter,
    BetaxanthinCachera2023Dataset: BetaxanthinCachera2023Adapter,
    MetaboliteDaSilveira2014Dataset: MetaboliteDaSilveira2014Adapter,
    MetaboliteZelezniak2018Dataset: MetaboliteZelezniak2018Adapter,
    ProteomeMessner2021Dataset: ProteomeMessner2021Adapter,
    ProteomeMessner2023Dataset: ProteomeMessner2023Adapter,
    ProteomeMuenzner2024Dataset: ProteomeMuenzner2024Adapter,
    ProteinTurnoverMuenzner2024Dataset: ProteinTurnoverMuenzner2024Adapter,
    ProteomeTimecourseMuenzner2024Dataset: ProteomeTimecourseMuenzner2024Adapter,
    ProteomeTeyssonniere2024Dataset: ProteomeTeyssonniere2024Adapter,
    ProteomeDetection30Teyssonniere2024Dataset: (
        ProteomeDetection30Teyssonniere2024Adapter
    ),
    ProteomeZelezniak2018Dataset: ProteomeZelezniak2018Adapter,
    AminoAcidMulleder2016Dataset: AminoAcidMulleder2016Adapter,
    AminoAcidCooper2010Dataset: AminoAcidCooper2010Adapter,
    OrganicAcidYoshida2012Dataset: OrganicAcidYoshida2012Adapter,
    IsobutanolScreenLopez2024Dataset: IsobutanolScreenLopez2024Adapter,
    IsobutanolValidatedLopez2024Dataset: IsobutanolValidatedLopez2024Adapter,
    FattyAcidXue2025Dataset: FattyAcidXue2025Adapter,
    NadalRibellesPerturbSeq2025Dataset: NadalRibellesPerturbSeq2025Adapter,
    Bloom2019Dataset: Bloom2019Adapter,
    IsolateGrowthPeter2018Dataset: IsolateGrowthPeter2018Adapter,
    Boocock2025Dataset: Boocock2025Adapter,
    # N'Guessan 2025: the Nguyen Ba 2022 batch-1 panel, each strain's cells summed
    Nguessan2025Dataset: Nguessan2025Adapter,
    TfDeletionPseudobulkJackson2020Dataset: TfDeletionPseudobulkJackson2020Adapter,
    GenomeArchitecturePuddu2019Dataset: GenomeArchitecturePuddu2019Adapter,
    CrispriSegregantHale2024Dataset: Hale2024Adapter,
    SmfBaryshnikova2010Dataset: SmfBaryshnikova2010Adapter,
    EnvChemgenCostanzo2021Dataset: EnvChemgenCostanzo2021Adapter,
    EnvChemgenAuesukaree2009Dataset: EnvChemgenAuesukaree2009Adapter,
    EnvChemgenMota2024Dataset: EnvChemgenMota2024Adapter,
    FattyAcidSmith2006Dataset: Smith2006Adapter,
    CrispriChemgenSmith2016Dataset: Smith2016Adapter,
    CrispriDepletionMomenRoknabadi2020Dataset: MomenRoknabadi2020Adapter,
    CrisprMagicLian2019Dataset: Lian2019Adapter,
    CrispriMormino2022Dataset: Mormino2022Adapter,
    CrispriGuideFitnessMcGlincy2021Dataset: CrispriGuideFitnessMcGlincy2021Adapter,
    EnvChemgenVanacloig2022Dataset: EnvChemgenVanacloig2022Adapter,
    EnvChemgenPiotrowski2017Dataset: EnvChemgenPiotrowski2017Adapter,
    EnvChemgenWildenhain2015Dataset: EnvChemgenWildenhain2015Adapter,
    EnvChemgenHoepfner2014Dataset: EnvChemgenHoepfner2014Adapter,
    HetHillenmeyer2008Dataset: HetHillenmeyer2008Adapter,
    HomHillenmeyer2008Dataset: HomHillenmeyer2008Adapter,
    AminoAcidTengolics2024Dataset: AminoAcidTengolics2024Adapter,
    AminoAcidYu2021Dataset: AminoAcidYu2021Adapter,
    AuxotrophyGrowthRateMulleder2012Dataset: AuxotrophyGrowthRateMulleder2012Adapter,
    BarcodeIntensityKofoed2015Dataset: BarcodeIntensityKofoed2015Adapter,
    BioscreenGenerationTimeMukherjee2021Dataset: BioscreenGenerationTimeMukherjee2021Adapter,
    BioscreenLagTimeMukherjee2021Dataset: BioscreenLagTimeMukherjee2021Adapter,
    BioscreenYieldMukherjee2021Dataset: BioscreenYieldMukherjee2021Adapter,
    BulkDilutionRnaseqSu2023Dataset: BulkDilutionRnaseqSu2023Adapter,
    CellYieldMukherjee2021Dataset: CellYieldMukherjee2021Adapter,
    CrisprOrfSmorfDeletionGuo2018Dataset: CrisprOrfSmorfDeletionGuo2018Adapter,
    CrisprSgs1SubstitutionGuo2018Dataset: CrisprSgs1SubstitutionGuo2018Adapter,
    CrisprSgs1TilingGuo2018Dataset: CrisprSgs1TilingGuo2018Adapter,
    CrispriSegregantGoldstein2025Dataset: CrispriSegregantGoldstein2025Adapter,
    DegronChemicalInteractionGameiro2025Dataset: DegronChemicalInteractionGameiro2025Adapter,
    DegronGrowthValenti2025Dataset: DegronGrowthValenti2025Adapter,
    DiploidMosaicGrowthSadhu2016Dataset: DiploidMosaicGrowthSadhu2016Adapter,
    DmiSharifpoor2012Dataset: DmiSharifpoor2012Adapter,
    DmsHsp90Flynn2020Dataset: DmsHsp90Flynn2020Adapter,
    DmsUbiquitinMavor2016Dataset: DmsUbiquitinMavor2016Adapter,
    DnaDamageSensitivityBennett2001Dataset: DnaDamageSensitivityBennett2001Adapter,
    Douglas2012BarflexColonySizeDataset: Douglas2012BarflexColonySizeAdapter,
    Douglas2012BarflexOverexpressionDataset: Douglas2012BarflexOverexpressionAdapter,
    Douglas2012Dun1SdlConfirmationDataset: Douglas2012Dun1SdlConfirmationAdapter,
    # Urbonaite 2021: yeastDrop-Seq single cells of BY4741 under MPA and guanine
    DrugTreatmentDropSeqUrbonaite2021Dataset: DrugTreatmentDropSeqUrbonaite2021Adapter,
    EnvChemgenMira2010Dataset: EnvChemgenMira2010Adapter,
    EnvChemgenParsons2006Dataset: EnvChemgenParsons2006Adapter,
    EnvChemgenPereira2014Dataset: EnvChemgenPereira2014Adapter,
    EnvChemgenSousa2013bDataset: EnvChemgenSousa2013bAdapter,
    EnvChemgenYoshikawa2009Dataset: EnvChemgenYoshikawa2009Adapter,
    EnvMetalDepletionEffectAulakh2025Dataset: EnvMetalDepletionEffectAulakh2025Adapter,
    EnvMetalDepletionFitnessAulakh2025Dataset: EnvMetalDepletionFitnessAulakh2025Adapter,
    FineMappingMosaicGrowthSadhu2016Dataset: FineMappingMosaicGrowthSadhu2016Adapter,
    FitnessDeutschbauer2005Dataset: FitnessDeutschbauer2005Adapter,
    FluxBlank2005Dataset: FluxBlank2005Adapter,
    FurfuralToleranceXiao2014Dataset: FurfuralToleranceXiao2014Adapter,
    GenerationTimeMukherjee2021Dataset: GenerationTimeMukherjee2021Adapter,
    GenomicDnaRatioGasch2001Dataset: GenomicDnaRatioGasch2001Adapter,
    GfpAbundanceYofe2016Dataset: GfpAbundanceYofe2016Adapter,
    GrowthCurveSplitSeqBrettner2024Dataset: GrowthCurveSplitSeqBrettner2024Adapter,
    HeatShockSurvivalGibney2013Dataset: HeatShockSurvivalGibney2013Adapter,
    IsolateBarseqDutta2026Dataset: IsolateBarseqDutta2026Adapter,
    LocalizationChong2015Dataset: LocalizationChong2015Adapter,
    LscCellYieldMukherjee2021Dataset: LscCellYieldMukherjee2021Adapter,
    LscGenerationTimeMukherjee2021Dataset: LscGenerationTimeMukherjee2021Adapter,
    MetabolomeBoer2010Dataset: MetabolomeBoer2010Adapter,
    MicroarrayBrauer2008Dataset: MicroarrayBrauer2008Adapter,
    MicroarrayRatioGasch2000Dataset: MicroarrayRatioGasch2000Adapter,
    MicroarrayRatioGasch2001Dataset: MicroarrayRatioGasch2001Adapter,
    MicroarrayRatioSmith2008Dataset: MicroarrayRatioSmith2008Adapter,
    MicroarrayRatioSpellman1998Dataset: MicroarrayRatioSpellman1998Adapter,
    MnaseMappedFragmentKaplan2009Dataset: MnaseMappedFragmentKaplan2009Adapter,
    MnaseNucleosomeOccupancyKaplan2009Dataset: MnaseNucleosomeOccupancyKaplan2009Adapter,
    MrnaTurnoverContrastSun2013Dataset: MrnaTurnoverContrastSun2013Adapter,
    MrnaTurnoverSun2013Dataset: MrnaTurnoverSun2013Adapter,
    NucleosomePositionBrogaard2012Dataset: NucleosomePositionBrogaard2012Adapter,
    ObjectFeaturesHandfield2013Dataset: ObjectFeaturesHandfield2013Adapter,
    OpticalDensityKuroda2019Dataset: OpticalDensityKuroda2019Adapter,
    OverexpressionToxicitySopko2006Dataset: OverexpressionToxicitySopko2006Adapter,
    PBodyKofoed2015Dataset: PBodyKofoed2015Adapter,
    PooledBarcodeMpraRenganaath2020Dataset: PooledBarcodeMpraRenganaath2020Adapter,
    PromoterActivityEmsDuveau2021Dataset: PromoterActivityEmsDuveau2021Adapter,
    PromoterActivityEmsRetestDuveau2021Dataset: PromoterActivityEmsRetestDuveau2021Adapter,
    PromoterActivitySingleSiteDuveau2021Dataset: PromoterActivitySingleSiteDuveau2021Adapter,
    PromoterReporterKeren2013Dataset: PromoterReporterKeren2013Adapter,
    ProteinAbundanceChong2015Dataset: ProteinAbundanceChong2015Adapter,
    ProteinAbundanceNativeprGfpWeill2018Dataset: ProteinAbundanceNativeprGfpWeill2018Adapter,
    ProteinAbundanceNop1prGfpWeill2018Dataset: ProteinAbundanceNop1prGfpWeill2018Adapter,
    ProteinAbundanceTef2prMcherryWeill2018Dataset: ProteinAbundanceTef2prMcherryWeill2018Adapter,
    ProteinAbundanceTkach2012Dataset: ProteinAbundanceTkach2012Adapter,
    ProteinFluorescenceValenti2025Dataset: ProteinFluorescenceValenti2025Adapter,
    ProteinFoldChangeChong2015Dataset: ProteinFoldChangeChong2015Adapter,
    ProteinFoldChangeTkach2012Dataset: ProteinFoldChangeTkach2012Adapter,
    ProteinFragmentComplementationFaure2022Dataset: ProteinFragmentComplementationFaure2022Adapter,
    ProteinMoleculesChong2015Dataset: ProteinMoleculesChong2015Adapter,
    ProteinTurnoverChristiano2014Dataset: ProteinTurnoverChristiano2014Adapter,
    ProteinTurnoverLahtvee2017Dataset: ProteinTurnoverLahtvee2017Adapter,
    ProteinTurnoverMartinPerez2017Dataset: ProteinTurnoverMartinPerez2017Adapter,
    ProteomeLahtvee2017Dataset: ProteomeLahtvee2017Adapter,
    ProteomeMartinPerez2017Dataset: ProteomeMartinPerez2017Adapter,
    ProteomeSegregantJakobson2025Dataset: ProteomeSegregantJakobson2025Adapter,
    ProteomeTimecourseMartinPerez2017Dataset: ProteomeTimecourseMartinPerez2017Adapter,
    ProteomeXia2022Dataset: ProteomeXia2022Adapter,
    ProteomeYu2021Dataset: ProteomeYu2021Adapter,
    RibosomeFootprintWeinberg2016Dataset: RibosomeFootprintWeinberg2016Adapter,
    RnaSeqLogExpressionNagalakshmi2008Dataset: RnaSeqLogExpressionNagalakshmi2008Adapter,
    RnaSeqRpkmWeinberg2016Dataset: RnaSeqRpkmWeinberg2016Adapter,
    RnaiToleranceCrook2016Dataset: RnaiToleranceCrook2016Adapter,
    # Dong 2021: RNA-seq of the four MAGIC SAM-biosensor strains, one per library
    RnaseqDong2021Dataset: RnaseqDong2021Adapter,
    # Jariani 2020: one record per released wild-type cell through a carbon shift
    ScRnaSeqLagPhaseJariani2020Dataset: ScRnaSeqLagPhaseJariani2020Adapter,
    ScRnaseqSu2023Dataset: ScRnaseqSu2023Adapter,
    SdlSharifpoor2012Dataset: SdlSharifpoor2012Adapter,
    SdlSpotAssaySharifpoor2012Dataset: SdlSpotAssaySharifpoor2012Adapter,
    Sec14GrowthRoy2018Dataset: Sec14GrowthRoy2018Adapter,
    SegregantFitnessNguyenBa2022Dataset: SegregantFitnessNguyenBa2022Adapter,
    SegregantGrowthBloom2013Dataset: SegregantGrowthBloom2013Adapter,
    SegregantGrowthSadhu2016Dataset: SegregantGrowthSadhu2016Adapter,
    # Albert 2018: one bulk RNA-seq transcriptome per BY x RM segregant
    SegregantRNASeqAlbert2018Dataset: SegregantRNASeqAlbert2018Adapter,
    SingleCellExpressionNadalRibelles2019Dataset: (
        SingleCellExpressionNadalRibelles2019Adapter
    ),
    SingleCellNaClGasch2017Dataset: SingleCellNaClGasch2017Adapter,
    SingleChannelMicroarrayCauston2001Dataset: SingleChannelMicroarrayCauston2001Adapter,
    SynthRescueSharifpoor2012Dataset: SynthRescueSharifpoor2012Adapter,
    TagFitnessDeutschbauer2005Dataset: TagFitnessDeutschbauer2005Adapter,
    TcaMetaboliteTengolics2024Dataset: TcaMetaboliteTengolics2024Adapter,
    ToleranceFactorKuroda2019Dataset: ToleranceFactorKuroda2019Adapter,
    TranscriptBoundaryNagalakshmi2008Dataset: TranscriptBoundaryNagalakshmi2008Adapter,
    TrnaFitnessDomingo2018Dataset: TrnaFitnessDomingo2018Adapter,
    UntargetedMetabolomeTengolics2024Dataset: UntargetedMetabolomeTengolics2024Adapter,
    # Bacteria (plan.bacteria-ontology-genome step 9): E. coli, then P. putida.
    GeneInteractionBabu2014Dataset: GeneInteractionBabu2014Adapter,
    MrnaFractionBalakrishnan2022Dataset: MrnaFractionBalakrishnan2022Adapter,
    GeneInteractionButland2008Dataset: GeneInteractionButland2008Adapter,
    RnaseqCaglar2017Dataset: RnaseqCaglar2017Adapter,
    ProteomeCaglar2017Dataset: ProteomeCaglar2017Adapter,
    DoublingTimeCaglar2017Dataset: DoublingTimeCaglar2017Adapter,
    ProteinFoldChangeCaglar2017Dataset: ProteinFoldChangeCaglar2017Adapter,
    CrispriChemgenChoe2025Dataset: CrispriChemgenChoe2025Adapter,
    CrispriKnockdownCui2018Dataset: CrispriKnockdownCui2018Adapter,
    GrowthRateCampos2018Dataset: GrowthRateCampos2018Adapter,
    MorphologyCampos2018Dataset: MorphologyCampos2018Adapter,
    GrowthRateChoe2019Dataset: GrowthRateChoe2019Adapter,
    AbsoluteGrowthRateChoe2019Dataset: AbsoluteGrowthRateChoe2019Adapter,
    MetaboliteChoe2019Dataset: MetaboliteChoe2019Adapter,
    MetabolomeBrunk2016Dataset: MetabolomeBrunk2016Adapter,
    ExometaboliteBrunk2016Dataset: ExometaboliteBrunk2016Adapter,
    ProteomeBrunk2016Dataset: ProteomeBrunk2016Adapter,
    BiofuelTiterBrunk2016Dataset: BiofuelTiterBrunk2016Adapter,
    IsopentenolTiterFoo2014Dataset: IsopentenolTiterFoo2014Adapter,
    TranscriptionFactorKnockoutChoe2019Dataset: TranscriptionFactorKnockoutChoe2019Adapter,
    MetabolomeFuhrer2017Dataset: MetabolomeFuhrer2017Adapter,
    EnvChemgenGirgis2009Dataset: EnvChemgenGirgis2009Adapter,
    GeneEssentialityBaba2006Dataset: GeneEssentialityBaba2006Adapter,
    GrowthYieldBaba2006Dataset: GrowthYieldBaba2006Adapter,
    GeneEssentialityGerdes2003Dataset: GeneEssentialityGerdes2003Adapter,
    GeneEssentialityGoodall2018Dataset: GeneEssentialityGoodall2018Adapter,
    GradedGeneEssentialityGoodall2018Dataset: GradedGeneEssentialityGoodall2018Adapter,
    RnaseqGuzman2018Dataset: RnaseqGuzman2018Adapter,
    ProteinTurnoverGupta2024Dataset: ProteinTurnoverGupta2024Adapter,
    MetabolomeIshii2007Dataset: MetabolomeIshii2007Adapter,
    ProteomeIshii2007Dataset: ProteomeIshii2007Adapter,
    FluxIshii2007Dataset: FluxIshii2007Adapter,
    MismatchCrispriFitnessHawkins2020Dataset: (
        MismatchCrispriFitnessHawkins2020Adapter
    ),
    ProteinSynthesisRateLi2014Dataset: ProteinSynthesisRateLi2014Adapter,
    FluxLi2021Dataset: FluxLi2021Adapter,
    RnaseqLamoureux2023Dataset: RnaseqLamoureux2023Adapter,
    GrowthRateLamoureux2023Dataset: GrowthRateLamoureux2023Adapter,
    RnaseqPublicK12Lamoureux2023Dataset: RnaseqPublicK12Lamoureux2023Adapter,
    PromoterReporterMohiuddin2022Dataset: (PromoterReporterMohiuddin2022Adapter),
    ProteomeMori2021Dataset: ProteomeMori2021Adapter,
    PhosphositeIntensityPotel2018Dataset: PhosphositeIntensityPotel2018Adapter,
    PhageRbTnseqMutalik2020Dataset: PhageRbTnseqMutalik2020Adapter,
    CrisprPineneToleranceNiu2019Dataset: CrisprPineneToleranceNiu2019Adapter,
    PineneFoldChangeNiu2019Dataset: PineneFoldChangeNiu2019Adapter,
    RbTnseqPrice2018EcoliDataset: RbTnseqPrice2018EcoliAdapter,
    GeneEssentialityPrice2018EcoliDataset: GeneEssentialityPrice2018EcoliAdapter,
    RbTnseqWetmore2015Dataset: RbTnseqWetmore2015Adapter,
    FitnessBrowserEcoliDataset: RbTnseqFitnessBrowserEcoliAdapter,
    RbTnseqTeteneva2024Dataset: RbTnseqTeteneva2024Adapter,
    CrispriCrossRachwalski2024Dataset: CrispriCrossRachwalski2024Adapter,
    MetabolomeRapp2026Dataset: MetabolomeRapp2026Adapter,
    GrowthAucRapp2026Dataset: GrowthAucRapp2026Adapter,
    MetaboliteIntensityRapp2026Dataset: MetaboliteIntensityRapp2026Adapter,
    TargetedMetabolomeRapp2026Dataset: TargetedMetabolomeRapp2026Adapter,
    CrispriScreenRousset2018Dataset: CrispriScreenRousset2018Adapter,
    MetabolomeSchastnaya2021Dataset: MetabolomeSchastnaya2021Adapter,
    EnvChemgenShiver2016Dataset: EnvChemgenShiver2016Adapter,
    EnvChemgenNichols2011Dataset: EnvChemgenNichols2011Adapter,
    ProteomeSchmidt2016Dataset: ProteomeSchmidt2016Adapter,
    ProteomeReplicateIntensitySchmidt2016Dataset: (
        ProteomeReplicateIntensitySchmidt2016Adapter
    ),
    ProteomeSrmSet1Schmidt2016Dataset: ProteomeSrmSet1Schmidt2016Adapter,
    ProteomeSrmSet2Schmidt2016Dataset: ProteomeSrmSet2Schmidt2016Adapter,
    GrowthRateSchmidt2016Dataset: GrowthRateSchmidt2016Adapter,
    GrowthRateS23Schmidt2016Dataset: GrowthRateS23Schmidt2016Adapter,
    CarbonSourceTong2020Dataset: CarbonSourceTong2020Adapter,
    EnvChemgenWang2015Dataset: EnvChemgenWang2015Adapter,
    GrowthWang2015Dataset: GrowthWang2015Adapter,
    CrispriGuideFfaEnrichmentFang2025Dataset: CrispriGuideFfaEnrichmentFang2025Adapter,
    FfaTiterFang2025Dataset: FfaTiterFang2025Adapter,
    CrispriGuideFitnessWang2018Dataset: CrispriGuideFitnessWang2018Adapter,
    ButanolLibraryEnrichmentReyes2011Dataset: ButanolLibraryEnrichmentReyes2011Adapter,
    CrispriGeneFitnessWang2018Dataset: CrispriGeneFitnessWang2018Adapter,
    EnvChemgenWang2024Dataset: EnvChemgenWang2024Adapter,
    MorphologySilvis2021Dataset: MorphologySilvis2021Adapter,
    DodecanolTiterOpgenorth2019Dataset: DodecanolTiterOpgenorth2019Adapter,
    GrowthRateKochanowski2017Dataset: GrowthRateKochanowski2017Adapter,
    LimoneneFoldChangePglLibJervis2019Dataset: LimoneneFoldChangePglLibJervis2019Adapter,
    LimoneneFoldChangePmvaLibJervis2019Dataset: LimoneneFoldChangePmvaLibJervis2019Adapter,
    GrowthRateFong2005Dataset: GrowthRateFong2005Adapter,
    LactateSecretionRateFong2005Dataset: LactateSecretionRateFong2005Adapter,
    LactateTiterFong2005Dataset: LactateTiterFong2005Adapter,
    MetaboliteKochanowski2017Dataset: MetaboliteKochanowski2017Adapter,
    MetaboliteRelativeKochanowski2017Dataset: MetaboliteRelativeKochanowski2017Adapter,
    NeurosporeneProductivityFarasat2014Dataset: NeurosporeneProductivityFarasat2014Adapter,
    PromoterActivityKochanowski2017Dataset: PromoterActivityKochanowski2017Adapter,
    ProteinCopyNumberTaniguchi2010Dataset: ProteinCopyNumberTaniguchi2010Adapter,
    ProteomeBanerjee2025Dataset: ProteomeBanerjee2025Adapter,
    RbTnseqBorchert2023Dataset: RbTnseqBorchert2023Adapter,
    FitnessContrastBorchert2023Dataset: FitnessContrastBorchert2023Adapter,
    RbTnseqBorchert2024Dataset: RbTnseqBorchert2024Adapter,
    FitnessBrowserPutidaDataset: RbTnseqFitnessBrowserPutidaAdapter,
    IsoprenolTiterCarruthers2025Dataset: IsoprenolTiterCarruthers2025Adapter,
    ProteomeCarruthers2025Dataset: ProteomeCarruthers2025Adapter,
    CampaignProteomeCarruthers2025Dataset: CampaignProteomeCarruthers2025Adapter,
    ProteomeFoldChangeCarruthers2025Dataset: ProteomeFoldChangeCarruthers2025Adapter,
    ProteomeDeSiqueira2025Dataset: ProteomeDeSiqueira2025Adapter,
    ProteomePercentDeSiqueira2025Dataset: ProteomePercentDeSiqueira2025Adapter,
    ProteomeLog10PercentDeSiqueira2025Dataset: (
        ProteomeLog10PercentDeSiqueira2025Adapter
    ),
    IsoprenolTiterDeSiqueira2025Dataset: IsoprenolTiterDeSiqueira2025Adapter,
    IsoprenylAcetateTiterKang2026Dataset: IsoprenylAcetateTiterKang2026Adapter,
    IsoprenolTiterBanerjee2024Dataset: IsoprenolTiterBanerjee2024Adapter,
    ValerolactamTiterThompson2019Dataset: ValerolactamTiterThompson2019Adapter,
    LactamGrowthRateThompson2019Dataset: LactamGrowthRateThompson2019Adapter,
    PutidaPrecise321Lim2022Dataset: PutidaPrecise321Lim2022Adapter,
    TaleGrowthRateLim2025Dataset: TaleGrowthRateLim2025Adapter,
    IsoprenolToleranceLim2025Dataset: IsoprenolToleranceLim2025Adapter,
    ProteomeLim2025Dataset: ProteomeLim2025Adapter,
    ProteomeFoldChangeLim2025Dataset: ProteomeFoldChangeLim2025Adapter,
    IsoprenolSelectionMenasalvas2025Dataset: IsoprenolSelectionMenasalvas2025Adapter,
    ProteomeMenasalvas2025Dataset: ProteomeMenasalvas2025Adapter,
    MetaboliteGrowthPhaseMenasalvas2025Dataset: (
        MetaboliteGrowthPhaseMenasalvas2025Adapter
    ),
    MetaboliteProductionPhaseMenasalvas2025Dataset: (
        MetaboliteProductionPhaseMenasalvas2025Adapter
    ),
    EnvMetalTnseqRoyet2025Dataset: EnvMetalTnseqRoyet2025Adapter,
    GradedGeneEssentialityRoyet2025Dataset: GradedGeneEssentialityRoyet2025Adapter,
    CrispriArrayYunus2026Dataset: CrispriArrayYunus2026Adapter,
    CrispriDifferentialProteomeYunus2026Dataset: (
        CrispriDifferentialProteomeYunus2026Adapter
    ),
    CrispriKnockdownYunus2026Dataset: CrispriKnockdownYunus2026Adapter,
    IsoprenolTiterYunus2026Dataset: IsoprenolTiterYunus2026Adapter,
    BetaKetoadipateTiterWerner2023Dataset: BetaKetoadipateTiterWerner2023Adapter,
    CrispriPanelProteomeYunus2026Dataset: CrispriPanelProteomeYunus2026Adapter,
    ThreeHydroxyacidTiterSchmidt2025Dataset: ThreeHydroxyacidTiterSchmidt2025Adapter,
    RelativeGrowthRateMohamed2020Dataset: RelativeGrowthRateMohamed2020Adapter,
    TaleGrowthRateMohamed2020Dataset: TaleGrowthRateMohamed2020Adapter,
    IndigoidineTiterBanerjee2020Dataset: IndigoidineTiterBanerjee2020Adapter,
    FreeFattyAcidDegradationValencia2022Dataset: FreeFattyAcidDegradationValencia2022Adapter,
    FreeFattyAcidTiterValencia2022Dataset: FreeFattyAcidTiterValencia2022Adapter,
    MuconateTiterLing2022Dataset: MuconateTiterLing2022Adapter,
    FluxCzajka2022Dataset: FluxCzajka2022Adapter,
}

#: The PRIVATE datasets' adapters (``torchcell/datasets/private_torchcell/``). A private
#: dataset registers HERE, never in ``dataset_adapter_map``, so a build reaches it only
#: through ``build_adapter_map(include_private=True)`` (``--include-private``). Keeping
#: the two maps separate is what makes the public map readable as "what a public build
#: contains". Imported from their modules rather than through ``torchcell.adapters`` so
#: the public adapter package does not export them.
PRIVATE_DATASET_ADAPTER_MAP: dict[type, type] = {
    InhibitorBioscreenVolk2021Dataset: InhibitorBioscreenVolk2021Adapter
}


INCLUDE_PRIVATE_FLAG = "--include-private"


def take_include_private_flag(argv: list[str]) -> bool:
    """Remove ``--include-private`` from ``argv`` and report whether it was there.

    Hydra owns ``sys.argv``, so the flag has to be taken out of it before a build's
    ``main()`` runs or hydra fails on an unrecognized option. Lives here, beside the
    gate, so every build entry point (``create_kg``, ``create_scerevisiae_kg``,
    ``create_scerevisiae_kg_small``) reads the flag the same way without importing
    another entry point's module.
    """
    if INCLUDE_PRIVATE_FLAG not in argv:
        return False
    while INCLUDE_PRIVATE_FLAG in argv:
        argv.remove(INCLUDE_PRIVATE_FLAG)
    return True


ORGANISMS_FLAG = "--organisms"


def take_organisms_flag(argv: list[str]) -> frozenset[Organism]:
    """Remove ``--organisms <names>`` from ``argv`` and return the organism set it names.

    ``<names>`` is comma-separated (``scerevisiae,ecoli``); ``--organisms=<names>`` is
    taken too. Absent, the set is every organism, which is what a build was before the
    switch existed. Like ``--include-private`` it has to leave ``argv`` before hydra
    parses it. A flag without a value, a flag given twice, and an unknown organism
    name all raise ``ValueError``: each would otherwise build a graph other than the one
    asked for.
    """
    values: list[str] = []
    index = 0
    while index < len(argv):
        token = argv[index]
        if token == ORGANISMS_FLAG:
            if index + 1 == len(argv):
                raise ValueError(f"{ORGANISMS_FLAG} needs a value, e.g. scerevisiae")
            values.append(argv[index + 1])
            del argv[index : index + 2]
        elif token.startswith(ORGANISMS_FLAG + "="):
            values.append(token[len(ORGANISMS_FLAG) + 1 :])
            del argv[index]
        else:
            index += 1
    if not values:
        return ALL_ORGANISMS
    if len(values) > 1:
        raise ValueError(
            f"{ORGANISMS_FLAG} given {len(values)} times ({', '.join(values)}); "
            "pass one comma-separated list"
        )
    return parse_organisms(values[0])


def select_organisms(
    adapter_map: Mapping[type, type], organisms: frozenset[Organism]
) -> dict[type, type]:
    """The entries of ``adapter_map`` whose dataset class declares an organism in the set.

    Reads each class's ``organism`` through ``dataset_organism``, so a mapped class that
    declares none raises ``OrganismUndeclared`` here, for every organism set including
    the full one, rather than being kept or dropped by default.
    """
    return {
        dataset_class: adapter_class
        for dataset_class, adapter_class in adapter_map.items()
        if dataset_organism(dataset_class) in organisms
    }


class OrganismRefused(RuntimeError):
    """A dataset was asked for in a build whose organism set does not contain its host."""


def refuse_organism_mismatch(
    dataset_classes: list[type], organisms: frozenset[Organism] = ALL_ORGANISMS
) -> None:
    """Raise unless every class's declared ``organism`` is in ``organisms``.

    The organism twin of :func:`refuse_private_datasets`: a dataset a config names
    explicitly is refused by name, with its organism and the flag that would admit it,
    never silently left out of a build whose organism set excludes it.
    """
    outside = sorted(
        f"{cls.__name__} ({dataset_organism(cls).value})"
        for cls in dataset_classes
        if dataset_organism(cls) not in organisms
    )
    if outside:
        raise OrganismRefused(
            "these datasets are outside the build's organism set "
            f"({format_organisms(organisms)}): {', '.join(outside)}. Add their organism "
            f"to {ORGANISMS_FLAG} (KG_ORGANISMS in the slurm builds), or leave them out "
            "of the config."
        )


class PrivateDatasetRefused(RuntimeError):
    """A private dataset was asked for in a build that did not opt into private data."""


def build_adapter_map(
    include_private: bool = False, organisms: frozenset[Organism] = ALL_ORGANISMS
) -> dict[type, type]:
    """The dataset -> adapter map a build may use.

    Without ``include_private`` this is the public map alone. With it, the private map
    is unioned in, which is the ONLY way a private dataset reaches an adapter. Either
    way only the classes whose declared ``organism`` is in ``organisms`` are kept
    (:func:`select_organisms`); the default is every organism, the map as it stands.
    """
    if not include_private:
        return select_organisms(dataset_adapter_map, organisms)
    return select_organisms(
        {**dataset_adapter_map, **PRIVATE_DATASET_ADAPTER_MAP}, organisms
    )


def refuse_private_datasets(
    dataset_classes: list[type], include_private: bool = False
) -> None:
    """Raise unless every class may be built, reading ``visibility`` off each class.

    The check is on the CLASS, not on the config: a private loader listed in a public
    build's yaml is refused here, named, with the flag that would permit it. Nothing is
    silently dropped, because a build that quietly omitted a requested dataset would
    produce a store that does not match its config.
    """
    if include_private:
        return
    private = [
        cls.__name__
        for cls in dataset_classes
        if getattr(cls, "visibility", Visibility.public) is Visibility.private
    ]
    if private:
        raise PrivateDatasetRefused(
            "these datasets are private (visibility=private) and are never served on "
            f"the public graph: {', '.join(sorted(private))}. Pass --include-private to "
            "build an in-house graph that contains them."
        )
