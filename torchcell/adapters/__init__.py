"""BioCypher adapters mapping torchcell datasets into knowledge-graph nodes and edges."""

from .airoldi2016_adapter import (
    MicroarrayRatioAiroldi2016Adapter as MicroarrayRatioAiroldi2016Adapter,
)
from .albert2018_adapter import (
    SegregantRNASeqAlbert2018Adapter as SegregantRNASeqAlbert2018Adapter,
)
from .auesukaree2009_adapter import (
    EnvChemgenAuesukaree2009Adapter as EnvChemgenAuesukaree2009Adapter,
)
from .aulakh2025_adapter import (
    EnvMetalDepletionEffectAulakh2025Adapter as EnvMetalDepletionEffectAulakh2025Adapter,
)
from .aulakh2025_adapter import (
    EnvMetalDepletionFitnessAulakh2025Adapter as EnvMetalDepletionFitnessAulakh2025Adapter,
)
from .baba2006_adapter import (
    GeneEssentialityBaba2006Adapter as GeneEssentialityBaba2006Adapter,
)
from .baba2006_growth_adapter import (
    GrowthYieldBaba2006Adapter as GrowthYieldBaba2006Adapter,
)
from .babu2014_adapter import (
    GeneInteractionBabu2014Adapter as GeneInteractionBabu2014Adapter,
)
from .balakrishnan2022_adapter import (
    MrnaFractionBalakrishnan2022Adapter as MrnaFractionBalakrishnan2022Adapter,
)
from .banerjee2020_titer_adapter import (
    IndigoidineTiterBanerjee2020Adapter as IndigoidineTiterBanerjee2020Adapter,
)
from .banerjee2024_titer_adapter import (
    IsoprenolTiterBanerjee2024Adapter as IsoprenolTiterBanerjee2024Adapter,
)
from .banerjee2025_proteome_adapter import (
    ProteomeBanerjee2025Adapter as ProteomeBanerjee2025Adapter,
)
from .baryshnikova2010_adapter import (
    SmfBaryshnikova2010Adapter as SmfBaryshnikova2010Adapter,
)
from .bennett2001_adapter import (
    DnaDamageSensitivityBennett2001Adapter as DnaDamageSensitivityBennett2001Adapter,
)
from .blank2005_flux_adapter import FluxBlank2005Adapter as FluxBlank2005Adapter
from .bloom2019_adapter import Bloom2019Adapter as Bloom2019Adapter
from .boer2010_adapter import MetabolomeBoer2010Adapter as MetabolomeBoer2010Adapter
from .boocock2025_adapter import Boocock2025Adapter as Boocock2025Adapter
from .borchert2023_adapter import (
    RbTnseqBorchert2023Adapter as RbTnseqBorchert2023Adapter,
)
from .borchert2023_contrast_adapter import (
    FitnessContrastBorchert2023Adapter as FitnessContrastBorchert2023Adapter,
)
from .borchert2024_adapter import (
    RbTnseqBorchert2024Adapter as RbTnseqBorchert2024Adapter,
)
from .brauer2008_adapter import (
    MicroarrayBrauer2008Adapter as MicroarrayBrauer2008Adapter,
)
from .brettner2024_adapter import (
    GrowthCurveSplitSeqBrettner2024Adapter as GrowthCurveSplitSeqBrettner2024Adapter,
)
from .brogaard2012_adapter import (
    NucleosomePositionBrogaard2012Adapter as NucleosomePositionBrogaard2012Adapter,
)
from .brunk2016_exometabolite_adapter import (
    ExometaboliteBrunk2016Adapter as ExometaboliteBrunk2016Adapter,
)
from .brunk2016_metabolome_adapter import (
    MetabolomeBrunk2016Adapter as MetabolomeBrunk2016Adapter,
)
from .brunk2016_proteome_adapter import (
    ProteomeBrunk2016Adapter as ProteomeBrunk2016Adapter,
)
from .brunk2016_titer_adapter import (
    BiofuelTiterBrunk2016Adapter as BiofuelTiterBrunk2016Adapter,
)
from .butland2008_adapter import (
    GeneInteractionButland2008Adapter as GeneInteractionButland2008Adapter,
)
from .cachera2023_adapter import (
    BetaxanthinCachera2023Adapter as BetaxanthinCachera2023Adapter,
)
from .caglar2017_doubling_time_adapter import (
    DoublingTimeCaglar2017Adapter as DoublingTimeCaglar2017Adapter,
)
from .caglar2017_protein_fold_change_adapter import (
    ProteinFoldChangeCaglar2017Adapter as ProteinFoldChangeCaglar2017Adapter,
)
from .caglar2017_proteome_adapter import (
    ProteomeCaglar2017Adapter as ProteomeCaglar2017Adapter,
)
from .caglar2017_rnaseq_adapter import (
    RnaseqCaglar2017Adapter as RnaseqCaglar2017Adapter,
)
from .campos2018_adapter import (
    GrowthRateCampos2018Adapter as GrowthRateCampos2018Adapter,
)
from .campos2018_morphology_adapter import (
    MorphologyCampos2018Adapter as MorphologyCampos2018Adapter,
)
from .carruthers2025_campaign_proteome_adapter import (
    CampaignProteomeCarruthers2025Adapter as CampaignProteomeCarruthers2025Adapter,
)
from .carruthers2025_proteome_adapter import (
    ProteomeCarruthers2025Adapter as ProteomeCarruthers2025Adapter,
)
from .carruthers2025_proteome_fold_change_adapter import (
    ProteomeFoldChangeCarruthers2025Adapter as ProteomeFoldChangeCarruthers2025Adapter,
)
from .carruthers2025_titer_adapter import (
    IsoprenolTiterCarruthers2025Adapter as IsoprenolTiterCarruthers2025Adapter,
)
from .caudal2024_adapter import (
    CaudalPanTranscriptome2024Adapter as CaudalPanTranscriptome2024Adapter,
)
from .causton2001_adapter import (
    SingleChannelMicroarrayCauston2001Adapter as SingleChannelMicroarrayCauston2001Adapter,
)
from .cell_adapter import CellAdapter as CellAdapter
from .choe2019_absolute_growth_rate_adapter import (
    AbsoluteGrowthRateChoe2019Adapter as AbsoluteGrowthRateChoe2019Adapter,
)
from .choe2019_growth_rate_adapter import (
    GrowthRateChoe2019Adapter as GrowthRateChoe2019Adapter,
)
from .choe2019_metabolite_adapter import (
    MetaboliteChoe2019Adapter as MetaboliteChoe2019Adapter,
)
from .choe2019_tf_knockout_adapter import (
    TranscriptionFactorKnockoutChoe2019Adapter as TranscriptionFactorKnockoutChoe2019Adapter,
)
from .choe2025_adapter import (
    CrispriChemgenChoe2025Adapter as CrispriChemgenChoe2025Adapter,
)
from .chong2015_localization_adapter import (
    LocalizationChong2015Adapter as LocalizationChong2015Adapter,
)
from .chong2015_protein_abundance_adapter import (
    ProteinAbundanceChong2015Adapter as ProteinAbundanceChong2015Adapter,
)
from .chong2015_protein_fold_change_adapter import (
    ProteinFoldChangeChong2015Adapter as ProteinFoldChangeChong2015Adapter,
)
from .chong2015_protein_molecules_adapter import (
    ProteinMoleculesChong2015Adapter as ProteinMoleculesChong2015Adapter,
)
from .christiano2014_adapter import (
    ProteinTurnoverChristiano2014Adapter as ProteinTurnoverChristiano2014Adapter,
)
from .cooper2010_adapter import AminoAcidCooper2010Adapter as AminoAcidCooper2010Adapter
from .costanzo2016_adapter import DmfCostanzo2016Adapter as DmfCostanzo2016Adapter
from .costanzo2016_adapter import DmiCostanzo2016Adapter as DmiCostanzo2016Adapter
from .costanzo2016_adapter import SmfCostanzo2016Adapter as SmfCostanzo2016Adapter
from .costanzo2021_adapter import (
    EnvChemgenCostanzo2021Adapter as EnvChemgenCostanzo2021Adapter,
)
from .crook2016_adapter import (
    RnaiToleranceCrook2016Adapter as RnaiToleranceCrook2016Adapter,
)
from .cui2018_adapter import (
    CrispriKnockdownCui2018Adapter as CrispriKnockdownCui2018Adapter,
)
from .czajka2022_flux_adapter import FluxCzajka2022Adapter as FluxCzajka2022Adapter
from .dasilveira2014_adapter import (
    MetaboliteDaSilveira2014Adapter as MetaboliteDaSilveira2014Adapter,
)
from .dechiara2022_adapter import (
    CellYieldDeChiara2022Adapter as CellYieldDeChiara2022Adapter,
)
from .dechiara2022_adapter import (
    DoublingTimeDeChiara2022Adapter as DoublingTimeDeChiara2022Adapter,
)
from .dechiara2022_adapter import (
    LifeCycleDeChiara2022Adapter as LifeCycleDeChiara2022Adapter,
)
from .desiqueira2025_proteome_adapter import (
    ProteomeDeSiqueira2025Adapter as ProteomeDeSiqueira2025Adapter,
)
from .desiqueira2025_proteome_log10_percent_adapter import (
    ProteomeLog10PercentDeSiqueira2025Adapter as ProteomeLog10PercentDeSiqueira2025Adapter,
)
from .desiqueira2025_proteome_percent_adapter import (
    ProteomePercentDeSiqueira2025Adapter as ProteomePercentDeSiqueira2025Adapter,
)
from .desiqueira2025_titer_adapter import (
    IsoprenolTiterDeSiqueira2025Adapter as IsoprenolTiterDeSiqueira2025Adapter,
)
from .deutschbauer2005_adapter import (
    FitnessDeutschbauer2005Adapter as FitnessDeutschbauer2005Adapter,
)
from .deutschbauer2005_adapter import (
    TagFitnessDeutschbauer2005Adapter as TagFitnessDeutschbauer2005Adapter,
)
from .diploid_mosaic_growth_sadhu2016_adapter import (
    DiploidMosaicGrowthSadhu2016Adapter as DiploidMosaicGrowthSadhu2016Adapter,
)
from .domingo2018_adapter import (
    TrnaFitnessDomingo2018Adapter as TrnaFitnessDomingo2018Adapter,
)
from .dong2021_adapter import RnaseqDong2021Adapter as RnaseqDong2021Adapter
from .douglas2012_barflex_colony_size_adapter import (
    Douglas2012BarflexColonySizeAdapter as Douglas2012BarflexColonySizeAdapter,
)
from .douglas2012_barflex_overexpression_adapter import (
    Douglas2012BarflexOverexpressionAdapter as Douglas2012BarflexOverexpressionAdapter,
)
from .douglas2012_dun1_sdl_confirmation_adapter import (
    Douglas2012Dun1SdlConfirmationAdapter as Douglas2012Dun1SdlConfirmationAdapter,
)
from .dutta2026_adapter import (
    IsolateBarseqDutta2026Adapter as IsolateBarseqDutta2026Adapter,
)
from .duveau2021_adapter import (
    PromoterActivitySingleSiteDuveau2021Adapter as PromoterActivitySingleSiteDuveau2021Adapter,
)
from .duveau2021_ems_adapter import (
    PromoterActivityEmsDuveau2021Adapter as PromoterActivityEmsDuveau2021Adapter,
)
from .duveau2021_ems_retest_adapter import (
    PromoterActivityEmsRetestDuveau2021Adapter as PromoterActivityEmsRetestDuveau2021Adapter,
)
from .fang2025_adapter import (
    CrispriGuideFfaEnrichmentFang2025Adapter as CrispriGuideFfaEnrichmentFang2025Adapter,
)
from .fang2025_titer_adapter import FfaTiterFang2025Adapter as FfaTiterFang2025Adapter
from .farasat2014_adapter import (
    NeurosporeneProductivityFarasat2014Adapter as NeurosporeneProductivityFarasat2014Adapter,
)
from .faure2022_adapter import (
    ProteinFragmentComplementationFaure2022Adapter as ProteinFragmentComplementationFaure2022Adapter,
)
from .fine_mapping_mosaic_growth_sadhu2016_adapter import (
    FineMappingMosaicGrowthSadhu2016Adapter as FineMappingMosaicGrowthSadhu2016Adapter,
)
from .fitness_browser_ecoli_adapter import (
    RbTnseqFitnessBrowserEcoliAdapter as RbTnseqFitnessBrowserEcoliAdapter,
)
from .fitness_browser_putida_adapter import (
    RbTnseqFitnessBrowserPutidaAdapter as RbTnseqFitnessBrowserPutidaAdapter,
)
from .flynn2020_adapter import DmsHsp90Flynn2020Adapter as DmsHsp90Flynn2020Adapter
from .fong2005_growth_rate_adapter import (
    GrowthRateFong2005Adapter as GrowthRateFong2005Adapter,
)
from .fong2005_secretion_rate_adapter import (
    LactateSecretionRateFong2005Adapter as LactateSecretionRateFong2005Adapter,
)
from .fong2005_titer_adapter import (
    LactateTiterFong2005Adapter as LactateTiterFong2005Adapter,
)
from .foo2014_adapter import (
    IsopentenolTiterFoo2014Adapter as IsopentenolTiterFoo2014Adapter,
)
from .fuhrer2017_adapter import (
    MetabolomeFuhrer2017Adapter as MetabolomeFuhrer2017Adapter,
)
from .gameiro2025_adapter import (
    DegronChemicalInteractionGameiro2025Adapter as DegronChemicalInteractionGameiro2025Adapter,
)
from .gasch2000_adapter import (
    MicroarrayRatioGasch2000Adapter as MicroarrayRatioGasch2000Adapter,
)
from .gasch2001_adapter import (
    MicroarrayRatioGasch2001Adapter as MicroarrayRatioGasch2001Adapter,
)
from .gasch2001_genomic_dna_adapter import (
    GenomicDnaRatioGasch2001Adapter as GenomicDnaRatioGasch2001Adapter,
)
from .gasch2017_adapter import (
    SingleCellNaClGasch2017Adapter as SingleCellNaClGasch2017Adapter,
)
from .gerdes2003_adapter import (
    GeneEssentialityGerdes2003Adapter as GeneEssentialityGerdes2003Adapter,
)
from .gibney2013_adapter import (
    HeatShockSurvivalGibney2013Adapter as HeatShockSurvivalGibney2013Adapter,
)
from .girgis2009_adapter import (
    EnvChemgenGirgis2009Adapter as EnvChemgenGirgis2009Adapter,
)
from .goldstein2025_adapter import (
    CrispriSegregantGoldstein2025Adapter as CrispriSegregantGoldstein2025Adapter,
)
from .goodall2018_adapter import (
    GeneEssentialityGoodall2018Adapter as GeneEssentialityGoodall2018Adapter,
)
from .goodall2018_graded_adapter import (
    GradedGeneEssentialityGoodall2018Adapter as GradedGeneEssentialityGoodall2018Adapter,
)
from .guo2018_adapter import (
    CrisprOrfSmorfDeletionGuo2018Adapter as CrisprOrfSmorfDeletionGuo2018Adapter,
)
from .guo2018_adapter import (
    CrisprSgs1SubstitutionGuo2018Adapter as CrisprSgs1SubstitutionGuo2018Adapter,
)
from .guo2018_adapter import (
    CrisprSgs1TilingGuo2018Adapter as CrisprSgs1TilingGuo2018Adapter,
)
from .gupta2024_adapter import (
    ProteinTurnoverGupta2024Adapter as ProteinTurnoverGupta2024Adapter,
)
from .guzman2018_adapter import RnaseqGuzman2018Adapter as RnaseqGuzman2018Adapter
from .hackett2020_adapter import (
    InductionTimecourseHackett2020Adapter as InductionTimecourseHackett2020Adapter,
)
from .hale2024_adapter import Hale2024Adapter as Hale2024Adapter
from .handfield2013_adapter import (
    ObjectFeaturesHandfield2013Adapter as ObjectFeaturesHandfield2013Adapter,
)
from .hawkins2020_adapter import (
    MismatchCrispriFitnessHawkins2020Adapter as MismatchCrispriFitnessHawkins2020Adapter,
)
from .hillenmeyer2008_adapter import (
    HetHillenmeyer2008Adapter as HetHillenmeyer2008Adapter,
)
from .hillenmeyer2008_adapter import (
    HomHillenmeyer2008Adapter as HomHillenmeyer2008Adapter,
)
from .hoepfner2014_adapter import (
    EnvChemgenHoepfner2014Adapter as EnvChemgenHoepfner2014Adapter,
)
from .hu2007_adapter import MicroarrayScoreHu2007Adapter as MicroarrayScoreHu2007Adapter
from .ishii2007_flux_adapter import FluxIshii2007Adapter as FluxIshii2007Adapter
from .ishii2007_metabolome_adapter import (
    MetabolomeIshii2007Adapter as MetabolomeIshii2007Adapter,
)
from .ishii2007_proteome_adapter import (
    ProteomeIshii2007Adapter as ProteomeIshii2007Adapter,
)
from .jackson2020_adapter import (
    TfDeletionPseudobulkJackson2020Adapter as TfDeletionPseudobulkJackson2020Adapter,
)
from .jakobson2025_adapter import (
    ProteomeSegregantJakobson2025Adapter as ProteomeSegregantJakobson2025Adapter,
)
from .jariani2020_adapter import (
    ScRnaSeqLagPhaseJariani2020Adapter as ScRnaSeqLagPhaseJariani2020Adapter,
)
from .jervis2019_pgllib_adapter import (
    LimoneneFoldChangePglLibJervis2019Adapter as LimoneneFoldChangePglLibJervis2019Adapter,
)
from .jervis2019_pmvalib_adapter import (
    LimoneneFoldChangePmvaLibJervis2019Adapter as LimoneneFoldChangePmvaLibJervis2019Adapter,
)
from .kang2026_adapter import (
    IsoprenylAcetateTiterKang2026Adapter as IsoprenylAcetateTiterKang2026Adapter,
)
from .kaplan2009_adapter import (
    MnaseMappedFragmentKaplan2009Adapter as MnaseMappedFragmentKaplan2009Adapter,
)
from .kaplan2009_adapter import (
    MnaseNucleosomeOccupancyKaplan2009Adapter as MnaseNucleosomeOccupancyKaplan2009Adapter,
)
from .kemmeren2014_adapter import (
    MicroarrayKemmeren2014Adapter as MicroarrayKemmeren2014Adapter,
)
from .keren2013_adapter import (
    PromoterReporterKeren2013Adapter as PromoterReporterKeren2013Adapter,
)
from .kochanowski2017_growth_rate_adapter import (
    GrowthRateKochanowski2017Adapter as GrowthRateKochanowski2017Adapter,
)
from .kochanowski2017_metabolite_adapter import (
    MetaboliteKochanowski2017Adapter as MetaboliteKochanowski2017Adapter,
)
from .kochanowski2017_metabolite_relative_adapter import (
    MetaboliteRelativeKochanowski2017Adapter as MetaboliteRelativeKochanowski2017Adapter,
)
from .kochanowski2017_promoter_activity_adapter import (
    PromoterActivityKochanowski2017Adapter as PromoterActivityKochanowski2017Adapter,
)
from .kofoed2015_adapter import (
    BarcodeIntensityKofoed2015Adapter as BarcodeIntensityKofoed2015Adapter,
)
from .kofoed2015_adapter import PBodyKofoed2015Adapter as PBodyKofoed2015Adapter
from .kuroda2019_adapter import (
    ToleranceFactorKuroda2019Adapter as ToleranceFactorKuroda2019Adapter,
)
from .kuroda2019_optical_density_adapter import (
    OpticalDensityKuroda2019Adapter as OpticalDensityKuroda2019Adapter,
)
from .kuzmin2018_adapter import DmfKuzmin2018Adapter as DmfKuzmin2018Adapter
from .kuzmin2018_adapter import DmiKuzmin2018Adapter as DmiKuzmin2018Adapter
from .kuzmin2018_adapter import SmfKuzmin2018Adapter as SmfKuzmin2018Adapter
from .kuzmin2018_adapter import TmfKuzmin2018Adapter as TmfKuzmin2018Adapter
from .kuzmin2018_adapter import TmiKuzmin2018Adapter as TmiKuzmin2018Adapter
from .kuzmin2020_adapter import DmfKuzmin2020Adapter as DmfKuzmin2020Adapter
from .kuzmin2020_adapter import DmiKuzmin2020Adapter as DmiKuzmin2020Adapter
from .kuzmin2020_adapter import SmfKuzmin2020Adapter as SmfKuzmin2020Adapter
from .kuzmin2020_adapter import TmfKuzmin2020Adapter as TmfKuzmin2020Adapter
from .kuzmin2020_adapter import TmiKuzmin2020Adapter as TmiKuzmin2020Adapter
from .lahtvee2017_protein_turnover_adapter import (
    ProteinTurnoverLahtvee2017Adapter as ProteinTurnoverLahtvee2017Adapter,
)
from .lahtvee2017_proteome_adapter import (
    ProteomeLahtvee2017Adapter as ProteomeLahtvee2017Adapter,
)
from .lamoureux2023_adapter import (
    RnaseqLamoureux2023Adapter as RnaseqLamoureux2023Adapter,
)
from .lamoureux2023_growth_adapter import (
    GrowthRateLamoureux2023Adapter as GrowthRateLamoureux2023Adapter,
)
from .lamoureux2023_public_k12_adapter import (
    RnaseqPublicK12Lamoureux2023Adapter as RnaseqPublicK12Lamoureux2023Adapter,
)
from .li2014_adapter import (
    ProteinSynthesisRateLi2014Adapter as ProteinSynthesisRateLi2014Adapter,
)
from .li2021_flux_adapter import FluxLi2021Adapter as FluxLi2021Adapter
from .lian2019_adapter import Lian2019Adapter as Lian2019Adapter
from .lim2022_adapter import (
    PutidaPrecise321Lim2022Adapter as PutidaPrecise321Lim2022Adapter,
)
from .lim2025_proteome_adapter import ProteomeLim2025Adapter as ProteomeLim2025Adapter
from .lim2025_proteome_fold_change_adapter import (
    ProteomeFoldChangeLim2025Adapter as ProteomeFoldChangeLim2025Adapter,
)
from .lim2025_tale_growth_rate_adapter import (
    TaleGrowthRateLim2025Adapter as TaleGrowthRateLim2025Adapter,
)
from .lim2025_tolerance_adapter import (
    IsoprenolToleranceLim2025Adapter as IsoprenolToleranceLim2025Adapter,
)
from .ling2022_adapter import (
    MuconateTiterLing2022Adapter as MuconateTiterLing2022Adapter,
)
from .lopez2024_adapter import (
    IsobutanolScreenLopez2024Adapter as IsobutanolScreenLopez2024Adapter,
)
from .lopez2024_adapter import (
    IsobutanolValidatedLopez2024Adapter as IsobutanolValidatedLopez2024Adapter,
)
from .martinperez2017_adapter import (
    ProteinTurnoverMartinPerez2017Adapter as ProteinTurnoverMartinPerez2017Adapter,
)
from .martinperez2017_adapter import (
    ProteomeMartinPerez2017Adapter as ProteomeMartinPerez2017Adapter,
)
from .martinperez2017_adapter import (
    ProteomeTimecourseMartinPerez2017Adapter as ProteomeTimecourseMartinPerez2017Adapter,
)
from .mavor2016_adapter import (
    DmsUbiquitinMavor2016Adapter as DmsUbiquitinMavor2016Adapter,
)
from .mcglincy2021_adapter import (
    CrispriGuideFitnessMcGlincy2021Adapter as CrispriGuideFitnessMcGlincy2021Adapter,
)
from .menasalvas2025_adapter import (
    IsoprenolSelectionMenasalvas2025Adapter as IsoprenolSelectionMenasalvas2025Adapter,
)
from .menasalvas2025_metabolite_growth_adapter import (
    MetaboliteGrowthPhaseMenasalvas2025Adapter as MetaboliteGrowthPhaseMenasalvas2025Adapter,
)
from .menasalvas2025_metabolite_production_adapter import (
    MetaboliteProductionPhaseMenasalvas2025Adapter as MetaboliteProductionPhaseMenasalvas2025Adapter,
)
from .menasalvas2025_proteome_adapter import (
    ProteomeMenasalvas2025Adapter as ProteomeMenasalvas2025Adapter,
)
from .messner2021_adapter import (
    ProteomeMessner2021Adapter as ProteomeMessner2021Adapter,
)
from .messner2023_adapter import (
    ProteomeMessner2023Adapter as ProteomeMessner2023Adapter,
)
from .mira2010_adapter import EnvChemgenMira2010Adapter as EnvChemgenMira2010Adapter
from .mohamed2020_relative_growth_rate_adapter import (
    RelativeGrowthRateMohamed2020Adapter as RelativeGrowthRateMohamed2020Adapter,
)
from .mohamed2020_tale_growth_rate_adapter import (
    TaleGrowthRateMohamed2020Adapter as TaleGrowthRateMohamed2020Adapter,
)
from .mohiuddin2022_adapter import (
    PromoterReporterMohiuddin2022Adapter as PromoterReporterMohiuddin2022Adapter,
)
from .momen_roknabadi2020_adapter import (
    MomenRoknabadi2020Adapter as MomenRoknabadi2020Adapter,
)
from .mori2021_adapter import ProteomeMori2021Adapter as ProteomeMori2021Adapter
from .mormino2022_adapter import Mormino2022Adapter as Mormino2022Adapter
from .mota2024_adapter import EnvChemgenMota2024Adapter as EnvChemgenMota2024Adapter
from .muenzner2024_adapter import (
    ProteinTurnoverMuenzner2024Adapter as ProteinTurnoverMuenzner2024Adapter,
)
from .muenzner2024_adapter import (
    ProteomeMuenzner2024Adapter as ProteomeMuenzner2024Adapter,
)
from .muenzner2024_adapter import (
    ProteomeTimecourseMuenzner2024Adapter as ProteomeTimecourseMuenzner2024Adapter,
)
from .mukherjee2021_adapter import (
    BioscreenGenerationTimeMukherjee2021Adapter as BioscreenGenerationTimeMukherjee2021Adapter,
)
from .mukherjee2021_adapter import (
    BioscreenLagTimeMukherjee2021Adapter as BioscreenLagTimeMukherjee2021Adapter,
)
from .mukherjee2021_adapter import (
    BioscreenYieldMukherjee2021Adapter as BioscreenYieldMukherjee2021Adapter,
)
from .mukherjee2021_adapter import (
    CellYieldMukherjee2021Adapter as CellYieldMukherjee2021Adapter,
)
from .mukherjee2021_adapter import (
    GenerationTimeMukherjee2021Adapter as GenerationTimeMukherjee2021Adapter,
)
from .mukherjee2021_adapter import (
    LscCellYieldMukherjee2021Adapter as LscCellYieldMukherjee2021Adapter,
)
from .mukherjee2021_adapter import (
    LscGenerationTimeMukherjee2021Adapter as LscGenerationTimeMukherjee2021Adapter,
)
from .mulleder2012_adapter import (
    AuxotrophyGrowthRateMulleder2012Adapter as AuxotrophyGrowthRateMulleder2012Adapter,
)
from .mulleder2016_adapter import (
    AminoAcidMulleder2016Adapter as AminoAcidMulleder2016Adapter,
)
from .mutalik2020_adapter import (
    PhageRbTnseqMutalik2020Adapter as PhageRbTnseqMutalik2020Adapter,
)
from .nadal_ribelles2019_adapter import (
    SingleCellExpressionNadalRibelles2019Adapter as SingleCellExpressionNadalRibelles2019Adapter,
)
from .nadal_ribelles2025_adapter import (
    NadalRibellesPerturbSeq2025Adapter as NadalRibellesPerturbSeq2025Adapter,
)
from .nagalakshmi2008_adapter import (
    RnaSeqLogExpressionNagalakshmi2008Adapter as RnaSeqLogExpressionNagalakshmi2008Adapter,
)
from .nagalakshmi2008_boundary_adapter import (
    TranscriptBoundaryNagalakshmi2008Adapter as TranscriptBoundaryNagalakshmi2008Adapter,
)
from .nguessan2025_adapter import Nguessan2025Adapter as Nguessan2025Adapter
from .nichols2011_adapter import (
    EnvChemgenNichols2011Adapter as EnvChemgenNichols2011Adapter,
)
from .niu2019_adapter import (
    CrisprPineneToleranceNiu2019Adapter as CrisprPineneToleranceNiu2019Adapter,
)
from .niu2019_pinene_adapter import (
    PineneFoldChangeNiu2019Adapter as PineneFoldChangeNiu2019Adapter,
)
from .oduibhir2014_adapter import SmfODuibhir2014Adapter as SmfODuibhir2014Adapter
from .ohnuki2018_adapter import ScmdOhnuki2018Adapter as ScmdOhnuki2018Adapter
from .ohnuki2022_adapter import ScmdOhnuki2022Adapter as ScmdOhnuki2022Adapter
from .ohya2005_adapter import ScmdOhya2005Adapter as ScmdOhya2005Adapter
from .opgenorth2019_adapter import (
    DodecanolTiterOpgenorth2019Adapter as DodecanolTiterOpgenorth2019Adapter,
)
from .ozaydin2013_adapter import (
    CarotenoidOzaydin2013Adapter as CarotenoidOzaydin2013Adapter,
)
from .parsons2006_adapter import (
    EnvChemgenParsons2006Adapter as EnvChemgenParsons2006Adapter,
)
from .pereira2014_adapter import (
    EnvChemgenPereira2014Adapter as EnvChemgenPereira2014Adapter,
)
from .peter2018_adapter import (
    IsolateGrowthPeter2018Adapter as IsolateGrowthPeter2018Adapter,
)
from .piotrowski2017_adapter import (
    EnvChemgenPiotrowski2017Adapter as EnvChemgenPiotrowski2017Adapter,
)
from .potel2018_adapter import (
    PhosphositeIntensityPotel2018Adapter as PhosphositeIntensityPotel2018Adapter,
)
from .price2018_ecoli_adapter import (
    RbTnseqPrice2018EcoliAdapter as RbTnseqPrice2018EcoliAdapter,
)
from .price2018_ecoli_essentiality_adapter import (
    GeneEssentialityPrice2018EcoliAdapter as GeneEssentialityPrice2018EcoliAdapter,
)
from .puddu2019_adapter import (
    GenomeArchitecturePuddu2019Adapter as GenomeArchitecturePuddu2019Adapter,
)
from .rachwalski2024_adapter import (
    CrispriCrossRachwalski2024Adapter as CrispriCrossRachwalski2024Adapter,
)
from .rapp2026_adapter import MetabolomeRapp2026Adapter as MetabolomeRapp2026Adapter
from .rapp2026_growth_adapter import (
    GrowthAucRapp2026Adapter as GrowthAucRapp2026Adapter,
)
from .rapp2026_intensity_adapter import (
    MetaboliteIntensityRapp2026Adapter as MetaboliteIntensityRapp2026Adapter,
)
from .rapp2026_targeted_adapter import (
    TargetedMetabolomeRapp2026Adapter as TargetedMetabolomeRapp2026Adapter,
)
from .renganaath2020_adapter import (
    PooledBarcodeMpraRenganaath2020Adapter as PooledBarcodeMpraRenganaath2020Adapter,
)
from .reyes2011_adapter import (
    ButanolLibraryEnrichmentReyes2011Adapter as ButanolLibraryEnrichmentReyes2011Adapter,
)
from .rousset2018_adapter import (
    CrispriScreenRousset2018Adapter as CrispriScreenRousset2018Adapter,
)
from .roy2018_adapter import Sec14GrowthRoy2018Adapter as Sec14GrowthRoy2018Adapter
from .royet2025_adapter import (
    EnvMetalTnseqRoyet2025Adapter as EnvMetalTnseqRoyet2025Adapter,
)
from .royet2025_graded_adapter import (
    GradedGeneEssentialityRoyet2025Adapter as GradedGeneEssentialityRoyet2025Adapter,
)
from .sameith2015_adapter import (
    DmMicroarraySameith2015Adapter as DmMicroarraySameith2015Adapter,
)
from .sameith2015_adapter import (
    SmMicroarraySameith2015Adapter as SmMicroarraySameith2015Adapter,
)
from .schastnaya2021_adapter import (
    MetabolomeSchastnaya2021Adapter as MetabolomeSchastnaya2021Adapter,
)
from .schmidt2016_adapter import (
    ProteomeSchmidt2016Adapter as ProteomeSchmidt2016Adapter,
)
from .schmidt2016_growth_rate_adapter import (
    GrowthRateSchmidt2016Adapter as GrowthRateSchmidt2016Adapter,
)
from .schmidt2016_replicate_intensity_adapter import (
    ProteomeReplicateIntensitySchmidt2016Adapter as ProteomeReplicateIntensitySchmidt2016Adapter,
)
from .schmidt2016_s23_growth_rate_adapter import (
    GrowthRateS23Schmidt2016Adapter as GrowthRateS23Schmidt2016Adapter,
)
from .schmidt2016_srm_set1_adapter import (
    ProteomeSrmSet1Schmidt2016Adapter as ProteomeSrmSet1Schmidt2016Adapter,
)
from .schmidt2016_srm_set2_adapter import (
    ProteomeSrmSet2Schmidt2016Adapter as ProteomeSrmSet2Schmidt2016Adapter,
)
from .schmidt2025_adapter import (
    ThreeHydroxyacidTiterSchmidt2025Adapter as ThreeHydroxyacidTiterSchmidt2025Adapter,
)
from .segregant_fitness_nguyenba2022_adapter import (
    SegregantFitnessNguyenBa2022Adapter as SegregantFitnessNguyenBa2022Adapter,
)
from .segregant_growth_bloom2013_adapter import (
    SegregantGrowthBloom2013Adapter as SegregantGrowthBloom2013Adapter,
)
from .segregant_growth_sadhu2016_adapter import (
    SegregantGrowthSadhu2016Adapter as SegregantGrowthSadhu2016Adapter,
)
from .sgd_adapter import GeneEssentialitySgdAdapter as GeneEssentialitySgdAdapter
from .sharifpoor2012_adapter import DmiSharifpoor2012Adapter as DmiSharifpoor2012Adapter
from .sharifpoor2012_adapter import SdlSharifpoor2012Adapter as SdlSharifpoor2012Adapter
from .sharifpoor2012_adapter import (
    SdlSpotAssaySharifpoor2012Adapter as SdlSpotAssaySharifpoor2012Adapter,
)
from .sharifpoor2012_adapter import (
    SynthRescueSharifpoor2012Adapter as SynthRescueSharifpoor2012Adapter,
)
from .shiver2016_adapter import (
    EnvChemgenShiver2016Adapter as EnvChemgenShiver2016Adapter,
)
from .silvis2021_adapter import (
    MorphologySilvis2021Adapter as MorphologySilvis2021Adapter,
)
from .smith2006_adapter import Smith2006Adapter as Smith2006Adapter
from .smith2008_adapter import (
    MicroarrayRatioSmith2008Adapter as MicroarrayRatioSmith2008Adapter,
)
from .smith2016_adapter import Smith2016Adapter as Smith2016Adapter
from .sopko2006_adapter import (
    OverexpressionToxicitySopko2006Adapter as OverexpressionToxicitySopko2006Adapter,
)
from .sousa2013b_adapter import (
    EnvChemgenSousa2013bAdapter as EnvChemgenSousa2013bAdapter,
)
from .spellman1998_adapter import (
    MicroarrayRatioSpellman1998Adapter as MicroarrayRatioSpellman1998Adapter,
)
from .su2023_bulk_dilution_rnaseq_adapter import (
    BulkDilutionRnaseqSu2023Adapter as BulkDilutionRnaseqSu2023Adapter,
)
from .su2023_scrnaseq_adapter import ScRnaseqSu2023Adapter as ScRnaseqSu2023Adapter
from .sun2013_adapter import MrnaTurnoverSun2013Adapter as MrnaTurnoverSun2013Adapter
from .sun2013_contrast_adapter import (
    MrnaTurnoverContrastSun2013Adapter as MrnaTurnoverContrastSun2013Adapter,
)
from .synth_leth_db_adapter import (
    SynthLethalityYeastSynthLethDbAdapter as SynthLethalityYeastSynthLethDbAdapter,
)
from .synth_leth_db_adapter import (
    SynthRescueYeastSynthLethDbAdapter as SynthRescueYeastSynthLethDbAdapter,
)
from .taniguchi2010_adapter import (
    ProteinCopyNumberTaniguchi2010Adapter as ProteinCopyNumberTaniguchi2010Adapter,
)
from .tengolics2024_adapter import (
    AminoAcidTengolics2024Adapter as AminoAcidTengolics2024Adapter,
)
from .tengolics2024_adapter import (
    TcaMetaboliteTengolics2024Adapter as TcaMetaboliteTengolics2024Adapter,
)
from .tengolics2024_adapter import (
    UntargetedMetabolomeTengolics2024Adapter as UntargetedMetabolomeTengolics2024Adapter,
)
from .teteneva2024_adapter import (
    RbTnseqTeteneva2024Adapter as RbTnseqTeteneva2024Adapter,
)
from .teyssonniere2024_proteome_adapter import (
    ProteomeTeyssonniere2024Adapter as ProteomeTeyssonniere2024Adapter,
)
from .teyssonniere2024_proteome_detection30_adapter import (
    ProteomeDetection30Teyssonniere2024Adapter as ProteomeDetection30Teyssonniere2024Adapter,
)
from .thompson2019_valerolactam_growth_adapter import (
    LactamGrowthRateThompson2019Adapter as LactamGrowthRateThompson2019Adapter,
)
from .thompson2019_valerolactam_titer_adapter import (
    ValerolactamTiterThompson2019Adapter as ValerolactamTiterThompson2019Adapter,
)
from .tkach2012_abundance_adapter import (
    ProteinAbundanceTkach2012Adapter as ProteinAbundanceTkach2012Adapter,
)
from .tkach2012_fold_change_adapter import (
    ProteinFoldChangeTkach2012Adapter as ProteinFoldChangeTkach2012Adapter,
)
from .tong2020_adapter import CarbonSourceTong2020Adapter as CarbonSourceTong2020Adapter
from .urbonaite2021_adapter import (
    DrugTreatmentDropSeqUrbonaite2021Adapter as DrugTreatmentDropSeqUrbonaite2021Adapter,
)
from .vaishnav2022_adapter import (
    PooledPromoterExpressionVaishnav2022Adapter as PooledPromoterExpressionVaishnav2022Adapter,
)
from .valencia2022_degradation_adapter import (
    FreeFattyAcidDegradationValencia2022Adapter as FreeFattyAcidDegradationValencia2022Adapter,
)
from .valencia2022_titer_adapter import (
    FreeFattyAcidTiterValencia2022Adapter as FreeFattyAcidTiterValencia2022Adapter,
)
from .valenti2025_fluorescence_adapter import (
    ProteinFluorescenceValenti2025Adapter as ProteinFluorescenceValenti2025Adapter,
)
from .valenti2025_growth_adapter import (
    DegronGrowthValenti2025Adapter as DegronGrowthValenti2025Adapter,
)
from .vanacloig2022_adapter import (
    EnvChemgenVanacloig2022Adapter as EnvChemgenVanacloig2022Adapter,
)
from .wang2015_adapter import EnvChemgenWang2015Adapter as EnvChemgenWang2015Adapter
from .wang2015_growth_adapter import GrowthWang2015Adapter as GrowthWang2015Adapter
from .wang2018_adapter import (
    CrispriGuideFitnessWang2018Adapter as CrispriGuideFitnessWang2018Adapter,
)
from .wang2018_gene_adapter import (
    CrispriGeneFitnessWang2018Adapter as CrispriGeneFitnessWang2018Adapter,
)
from .wang2024_adapter import EnvChemgenWang2024Adapter as EnvChemgenWang2024Adapter
from .weill2018_nativepr_gfp_adapter import (
    ProteinAbundanceNativeprGfpWeill2018Adapter as ProteinAbundanceNativeprGfpWeill2018Adapter,
)
from .weill2018_nop1pr_gfp_adapter import (
    ProteinAbundanceNop1prGfpWeill2018Adapter as ProteinAbundanceNop1prGfpWeill2018Adapter,
)
from .weill2018_tef2pr_mcherry_adapter import (
    ProteinAbundanceTef2prMcherryWeill2018Adapter as ProteinAbundanceTef2prMcherryWeill2018Adapter,
)
from .weinberg2016_adapter import (
    RibosomeFootprintWeinberg2016Adapter as RibosomeFootprintWeinberg2016Adapter,
)
from .weinberg2016_rnaseq_adapter import (
    RnaSeqRpkmWeinberg2016Adapter as RnaSeqRpkmWeinberg2016Adapter,
)
from .werner2023_titer_adapter import (
    BetaKetoadipateTiterWerner2023Adapter as BetaKetoadipateTiterWerner2023Adapter,
)
from .wetmore2015_adapter import RbTnseqWetmore2015Adapter as RbTnseqWetmore2015Adapter
from .wildenhain2015_adapter import (
    EnvChemgenWildenhain2015Adapter as EnvChemgenWildenhain2015Adapter,
)
from .xia2022_adapter import ProteomeXia2022Adapter as ProteomeXia2022Adapter
from .xiao2014_adapter import (
    FurfuralToleranceXiao2014Adapter as FurfuralToleranceXiao2014Adapter,
)
from .xue2025_adapter import FattyAcidXue2025Adapter as FattyAcidXue2025Adapter
from .yofe2016_adapter import GfpAbundanceYofe2016Adapter as GfpAbundanceYofe2016Adapter
from .yoshida2012_adapter import (
    OrganicAcidYoshida2012Adapter as OrganicAcidYoshida2012Adapter,
)
from .yoshikawa2009_adapter import (
    EnvChemgenYoshikawa2009Adapter as EnvChemgenYoshikawa2009Adapter,
)
from .yu2021_amino_acid_adapter import AminoAcidYu2021Adapter as AminoAcidYu2021Adapter
from .yu2021_proteome_adapter import ProteomeYu2021Adapter as ProteomeYu2021Adapter
from .yunus2026_array_adapter import (
    CrispriArrayYunus2026Adapter as CrispriArrayYunus2026Adapter,
)
from .yunus2026_differential_adapter import (
    CrispriDifferentialProteomeYunus2026Adapter as CrispriDifferentialProteomeYunus2026Adapter,
)
from .yunus2026_knockdown_adapter import (
    CrispriKnockdownYunus2026Adapter as CrispriKnockdownYunus2026Adapter,
)
from .yunus2026_panel_proteome_adapter import (
    CrispriPanelProteomeYunus2026Adapter as CrispriPanelProteomeYunus2026Adapter,
)
from .yunus2026_titer_adapter import (
    IsoprenolTiterYunus2026Adapter as IsoprenolTiterYunus2026Adapter,
)
from .zelezniak2018_adapter import (
    MetaboliteZelezniak2018Adapter as MetaboliteZelezniak2018Adapter,
)
from .zelezniak2018_adapter import (
    ProteomeZelezniak2018Adapter as ProteomeZelezniak2018Adapter,
)

cell_adapters = ["CellAdapter"]

costanzo2016_adapters = [
    "SmfCostanzo2016Adapter",
    "DmfCostanzo2016Adapter",
    "DmiCostanzo2016Adapter",
]

kuzmin2018_adapters = [
    "SmfKuzmin2018Adapter",
    "DmfKuzmin2018Adapter",
    "TmfKuzmin2018Adapter",
    "DmiKuzmin2018Adapter",
    "TmiKuzmin2018Adapter",
]

kuzmin2020_adapters = [
    "SmfKuzmin2020Adapter",
    "DmfKuzmin2020Adapter",
    "TmfKuzmin2020Adapter",
    "DmiKuzmin2020Adapter",
    "TmiKuzmin2020Adapter",
]

gene_essentiality_adapters = ["GeneEssentialitySgdAdapter"]

synth_leth_db_adapters = [
    "SynthLethalityYeastSynthLethDbAdapter",
    "SynthRescueYeastSynthLethDbAdapter",
]

ohya2005_adapters = ["ScmdOhya2005Adapter"]

oduibhir2014_adapters = ["SmfODuibhir2014Adapter"]

expression_adapters = [
    "MicroarrayKemmeren2014Adapter",
    "MicroarrayScoreHu2007Adapter",
    "MicroarrayRatioAiroldi2016Adapter",
    "SmMicroarraySameith2015Adapter",
    "DmMicroarraySameith2015Adapter",
    "CaudalPanTranscriptome2024Adapter",
    "NadalRibellesPerturbSeq2025Adapter",
    "TfDeletionPseudobulkJackson2020Adapter",
    "BulkDilutionRnaseqSu2023Adapter",
    "DrugTreatmentDropSeqUrbonaite2021Adapter",
    "InductionTimecourseHackett2020Adapter",
    "MicroarrayBrauer2008Adapter",
    "PooledPromoterExpressionVaishnav2022Adapter",
    "ScRnaSeqLagPhaseJariani2020Adapter",
    "ScRnaseqSu2023Adapter",
]

morphology_adapters = ["ScmdOhnuki2018Adapter", "ScmdOhnuki2022Adapter"]

metabolite_adapters = [
    "CarotenoidOzaydin2013Adapter",
    "BetaxanthinCachera2023Adapter",
    "MetaboliteDaSilveira2014Adapter",
    "OrganicAcidYoshida2012Adapter",
    "IsobutanolScreenLopez2024Adapter",
    "IsobutanolValidatedLopez2024Adapter",
    "FattyAcidXue2025Adapter",
]

proteome_metabolome_adapters = [
    "MetaboliteZelezniak2018Adapter",
    "ProteomeZelezniak2018Adapter",
    "ProteomeMessner2021Adapter",
    "ProteomeMessner2023Adapter",
    "ProteomeMuenzner2024Adapter",
    "ProteinTurnoverMuenzner2024Adapter",
    "ProteomeTimecourseMuenzner2024Adapter",
    "ProteomeTeyssonniere2024Adapter",
    "ProteomeDetection30Teyssonniere2024Adapter",
    "AminoAcidMulleder2016Adapter",
    "AminoAcidCooper2010Adapter",
    "AminoAcidYu2021Adapter",
    "ProteinTurnoverMartinPerez2017Adapter",
    "ProteomeMartinPerez2017Adapter",
    "ProteomeTimecourseMartinPerez2017Adapter",
    "ProteomeYu2021Adapter",
]

segregant_adapters = [
    "Bloom2019Adapter",
    "Boocock2025Adapter",
    "Nguessan2025Adapter",
    "Hale2024Adapter",
    "SegregantRNASeqAlbert2018Adapter",
]

natural_isolate_adapters = [
    "IsolateGrowthPeter2018Adapter",
    "LifeCycleDeChiara2022Adapter",
    "DoublingTimeDeChiara2022Adapter",
    "CellYieldDeChiara2022Adapter",
    "IsolateBarseqDutta2026Adapter",
]

genome_architecture_adapters = ["GenomeArchitecturePuddu2019Adapter"]

single_cell_normalized_expression_adapters = [
    "SingleCellExpressionNadalRibelles2019Adapter"
]

environment_adapters = [
    "EnvChemgenCostanzo2021Adapter",
    "EnvChemgenAuesukaree2009Adapter",
    "EnvChemgenMota2024Adapter",
    "RnaiToleranceCrook2016Adapter",
    "Smith2006Adapter",
    "Smith2016Adapter",
    "MomenRoknabadi2020Adapter",
    "Lian2019Adapter",
    "Mormino2022Adapter",
    "CrispriGuideFitnessMcGlincy2021Adapter",
    "EnvChemgenVanacloig2022Adapter",
    "EnvChemgenPiotrowski2017Adapter",
    "EnvChemgenWildenhain2015Adapter",
    "EnvChemgenHoepfner2014Adapter",
    "HetHillenmeyer2008Adapter",
    "HomHillenmeyer2008Adapter",
    "EnvChemgenParsons2006Adapter",
    "EnvChemgenYoshikawa2009Adapter",
    "CrisprSgs1TilingGuo2018Adapter",
    "CrisprSgs1SubstitutionGuo2018Adapter",
    "BioscreenGenerationTimeMukherjee2021Adapter",
    "BioscreenLagTimeMukherjee2021Adapter",
    "BioscreenYieldMukherjee2021Adapter",
    "CellYieldMukherjee2021Adapter",
    "CrisprOrfSmorfDeletionGuo2018Adapter",
    "EnvMetalDepletionEffectAulakh2025Adapter",
    "EnvMetalDepletionFitnessAulakh2025Adapter",
    "FluxBlank2005Adapter",
    "GenerationTimeMukherjee2021Adapter",
    "LscCellYieldMukherjee2021Adapter",
    "LscGenerationTimeMukherjee2021Adapter",
]

baryshnikova_adapters = ["SmfBaryshnikova2010Adapter"]

bennett2001_adapters = ["DnaDamageSensitivityBennett2001Adapter"]

bloom2013_adapters = ["SegregantGrowthBloom2013Adapter"]

bloom2025_adapters = ["CrispriSegregantGoldstein2025Adapter"]

boer2010_adapters = ["MetabolomeBoer2010Adapter"]

brettner2024_adapters = ["GrowthCurveSplitSeqBrettner2024Adapter"]

brogaard2012_adapters = ["NucleosomePositionBrogaard2012Adapter"]

causton2001_adapters = ["SingleChannelMicroarrayCauston2001Adapter"]

chong2015cyclops_adapters = [
    "ProteinAbundanceChong2015Adapter",
    "ProteinMoleculesChong2015Adapter",
    "ProteinFoldChangeChong2015Adapter",
    "LocalizationChong2015Adapter",
]

christiano2014_adapters = ["ProteinTurnoverChristiano2014Adapter"]

deutschbauer2005_adapters = [
    "FitnessDeutschbauer2005Adapter",
    "TagFitnessDeutschbauer2005Adapter",
]

domingo2018_adapters = ["TrnaFitnessDomingo2018Adapter"]

douglas2012_adapters = [
    "Douglas2012BarflexOverexpressionAdapter",
    "Douglas2012BarflexColonySizeAdapter",
    "Douglas2012Dun1SdlConfirmationAdapter",
]

duveau2021_adapters = [
    "PromoterActivitySingleSiteDuveau2021Adapter",
    "PromoterActivityEmsDuveau2021Adapter",
    "PromoterActivityEmsRetestDuveau2021Adapter",
]

faure2022_adapters = ["ProteinFragmentComplementationFaure2022Adapter"]

flynn2020_adapters = ["DmsHsp90Flynn2020Adapter"]

gameiro2025_adapters = ["DegronChemicalInteractionGameiro2025Adapter"]

gasch2000_adapters = ["MicroarrayRatioGasch2000Adapter"]

gasch2001_adapters = [
    "MicroarrayRatioGasch2001Adapter",
    "GenomicDnaRatioGasch2001Adapter",
]

gasch2017_adapters = ["SingleCellNaClGasch2017Adapter"]

gibney2013_adapters = ["HeatShockSurvivalGibney2013Adapter"]

handfield2013_adapters = ["ObjectFeaturesHandfield2013Adapter"]

jakobson2025_adapters = ["ProteomeSegregantJakobson2025Adapter"]

kaplan2009_adapters = [
    "MnaseNucleosomeOccupancyKaplan2009Adapter",
    "MnaseMappedFragmentKaplan2009Adapter",
]

keren2013_adapters = ["PromoterReporterKeren2013Adapter"]

kofoed2015_adapters = ["BarcodeIntensityKofoed2015Adapter", "PBodyKofoed2015Adapter"]

kuroda2019_adapters = [
    "ToleranceFactorKuroda2019Adapter",
    "OpticalDensityKuroda2019Adapter",
]

lahtvee2017_adapters = [
    "ProteomeLahtvee2017Adapter",
    "ProteinTurnoverLahtvee2017Adapter",
]

mavor2016_adapters = ["DmsUbiquitinMavor2016Adapter"]

mira2010_adapters = ["EnvChemgenMira2010Adapter"]

mulleder2012_adapters = ["AuxotrophyGrowthRateMulleder2012Adapter"]

nagalakshmi2008_adapters = [
    "RnaSeqLogExpressionNagalakshmi2008Adapter",
    "TranscriptBoundaryNagalakshmi2008Adapter",
]

nguyenba2022_adapters = ["SegregantFitnessNguyenBa2022Adapter"]

pereira2014_adapters = ["EnvChemgenPereira2014Adapter"]

renganaath2020_adapters = ["PooledBarcodeMpraRenganaath2020Adapter"]

roy2018_adapters = ["Sec14GrowthRoy2018Adapter"]

sadhu2016_adapters = [
    "DiploidMosaicGrowthSadhu2016Adapter",
    "SegregantGrowthSadhu2016Adapter",
    "FineMappingMosaicGrowthSadhu2016Adapter",
]

sharifpoor2012_adapters = [
    "SdlSharifpoor2012Adapter",
    "SdlSpotAssaySharifpoor2012Adapter",
    "DmiSharifpoor2012Adapter",
    "SynthRescueSharifpoor2012Adapter",
]

smith2008_adapters = ["MicroarrayRatioSmith2008Adapter"]

sopko2006_adapters = ["OverexpressionToxicitySopko2006Adapter"]

sousa2013b_adapters = ["EnvChemgenSousa2013bAdapter"]

spellman1998_adapters = ["MicroarrayRatioSpellman1998Adapter"]

sun2013_adapters = ["MrnaTurnoverContrastSun2013Adapter", "MrnaTurnoverSun2013Adapter"]

tengolics2024_adapters = [
    "AminoAcidTengolics2024Adapter",
    "UntargetedMetabolomeTengolics2024Adapter",
    "TcaMetaboliteTengolics2024Adapter",
]

tkach2012_adapters = [
    "ProteinAbundanceTkach2012Adapter",
    "ProteinFoldChangeTkach2012Adapter",
]

valenti2025_adapters = [
    "DegronGrowthValenti2025Adapter",
    "ProteinFluorescenceValenti2025Adapter",
]

weill2018_adapters = [
    "ProteinAbundanceNop1prGfpWeill2018Adapter",
    "ProteinAbundanceNativeprGfpWeill2018Adapter",
    "ProteinAbundanceTef2prMcherryWeill2018Adapter",
]

weinberg2016_adapters = [
    "RibosomeFootprintWeinberg2016Adapter",
    "RnaSeqRpkmWeinberg2016Adapter",
]

xia2022_adapters = ["ProteomeXia2022Adapter"]

xiao2014_adapters = ["FurfuralToleranceXiao2014Adapter"]

yofe2016_adapters = ["GfpAbundanceYofe2016Adapter"]

ecoli_adapters = [
    "GeneInteractionBabu2014Adapter",
    "MrnaFractionBalakrishnan2022Adapter",
    "GeneInteractionButland2008Adapter",
    "RnaseqCaglar2017Adapter",
    "ProteomeCaglar2017Adapter",
    "DoublingTimeCaglar2017Adapter",
    "ProteinFoldChangeCaglar2017Adapter",
    "CrispriChemgenChoe2025Adapter",
    "CrispriKnockdownCui2018Adapter",
    "GrowthRateCampos2018Adapter",
    "MorphologyCampos2018Adapter",
    "GrowthRateChoe2019Adapter",
    "AbsoluteGrowthRateChoe2019Adapter",
    "MetaboliteChoe2019Adapter",
    "MetabolomeBrunk2016Adapter",
    "ExometaboliteBrunk2016Adapter",
    "ProteomeBrunk2016Adapter",
    "BiofuelTiterBrunk2016Adapter",
    "IsopentenolTiterFoo2014Adapter",
    "TranscriptionFactorKnockoutChoe2019Adapter",
    "MetabolomeFuhrer2017Adapter",
    "EnvChemgenGirgis2009Adapter",
    "GeneEssentialityBaba2006Adapter",
    "GrowthYieldBaba2006Adapter",
    "GeneEssentialityGerdes2003Adapter",
    "GeneEssentialityGoodall2018Adapter",
    "GradedGeneEssentialityGoodall2018Adapter",
    "RnaseqGuzman2018Adapter",
    "GeneEssentialityPrice2018EcoliAdapter",
    "ProteinTurnoverGupta2024Adapter",
    "ProteinSynthesisRateLi2014Adapter",
    "FluxLi2021Adapter",
    "MetabolomeIshii2007Adapter",
    "ProteomeIshii2007Adapter",
    "FluxIshii2007Adapter",
    "MismatchCrispriFitnessHawkins2020Adapter",
    "RnaseqLamoureux2023Adapter",
    "GrowthRateLamoureux2023Adapter",
    "PromoterReporterMohiuddin2022Adapter",
    "ProteomeMori2021Adapter",
    "PhosphositeIntensityPotel2018Adapter",
    "PhageRbTnseqMutalik2020Adapter",
    "CrisprPineneToleranceNiu2019Adapter",
    "PineneFoldChangeNiu2019Adapter",
    "RbTnseqPrice2018EcoliAdapter",
    "RbTnseqWetmore2015Adapter",
    "RbTnseqFitnessBrowserEcoliAdapter",
    "RbTnseqTeteneva2024Adapter",
    "CrispriCrossRachwalski2024Adapter",
    "MetabolomeRapp2026Adapter",
    "GrowthAucRapp2026Adapter",
    "MetaboliteIntensityRapp2026Adapter",
    "TargetedMetabolomeRapp2026Adapter",
    "CrispriScreenRousset2018Adapter",
    "MetabolomeSchastnaya2021Adapter",
    "EnvChemgenShiver2016Adapter",
    "EnvChemgenNichols2011Adapter",
    "ProteomeSchmidt2016Adapter",
    "ProteomeReplicateIntensitySchmidt2016Adapter",
    "GrowthRateS23Schmidt2016Adapter",
    "CarbonSourceTong2020Adapter",
    "EnvChemgenWang2015Adapter",
    "GrowthWang2015Adapter",
    "CrispriGuideFfaEnrichmentFang2025Adapter",
    "FfaTiterFang2025Adapter",
    "CrispriGuideFitnessWang2018Adapter",
    "ButanolLibraryEnrichmentReyes2011Adapter",
    "CrispriGeneFitnessWang2018Adapter",
    "DodecanolTiterOpgenorth2019Adapter",
    "EnvChemgenWang2024Adapter",
    "GrowthRateFong2005Adapter",
    "GrowthRateKochanowski2017Adapter",
    "LactateSecretionRateFong2005Adapter",
    "LactateTiterFong2005Adapter",
    "LimoneneFoldChangePglLibJervis2019Adapter",
    "LimoneneFoldChangePmvaLibJervis2019Adapter",
    "MetaboliteKochanowski2017Adapter",
    "MetaboliteRelativeKochanowski2017Adapter",
    "MorphologySilvis2021Adapter",
    "NeurosporeneProductivityFarasat2014Adapter",
    "PromoterActivityKochanowski2017Adapter",
    "ProteinCopyNumberTaniguchi2010Adapter",
    "RnaseqDong2021Adapter",
]

pputida_adapters = [
    "ProteomeBanerjee2025Adapter",
    "RbTnseqBorchert2023Adapter",
    "FitnessContrastBorchert2023Adapter",
    "RbTnseqBorchert2024Adapter",
    "RbTnseqFitnessBrowserPutidaAdapter",
    "CampaignProteomeCarruthers2025Adapter",
    "IsoprenolTiterCarruthers2025Adapter",
    "ProteomeCarruthers2025Adapter",
    "ProteomeFoldChangeCarruthers2025Adapter",
    "ProteomeDeSiqueira2025Adapter",
    "ProteomeLog10PercentDeSiqueira2025Adapter",
    "ProteomePercentDeSiqueira2025Adapter",
    "IsoprenolTiterDeSiqueira2025Adapter",
    "IsoprenolTiterBanerjee2024Adapter",
    "IsoprenylAcetateTiterKang2026Adapter",
    "PutidaPrecise321Lim2022Adapter",
    "TaleGrowthRateLim2025Adapter",
    "IsoprenolToleranceLim2025Adapter",
    "ProteomeLim2025Adapter",
    "ProteomeFoldChangeLim2025Adapter",
    "IsoprenolSelectionMenasalvas2025Adapter",
    "ValerolactamTiterThompson2019Adapter",
    "LactamGrowthRateThompson2019Adapter",
    "MetaboliteGrowthPhaseMenasalvas2025Adapter",
    "MetaboliteProductionPhaseMenasalvas2025Adapter",
    "ProteomeMenasalvas2025Adapter",
    "EnvMetalTnseqRoyet2025Adapter",
    "GradedGeneEssentialityRoyet2025Adapter",
    "BetaKetoadipateTiterWerner2023Adapter",
    "CrispriArrayYunus2026Adapter",
    "CrispriDifferentialProteomeYunus2026Adapter",
    "CrispriKnockdownYunus2026Adapter",
    "CrispriPanelProteomeYunus2026Adapter",
    "FreeFattyAcidDegradationValencia2022Adapter",
    "FreeFattyAcidTiterValencia2022Adapter",
    "IndigoidineTiterBanerjee2020Adapter",
    "FluxCzajka2022Adapter",
    "IsoprenolTiterYunus2026Adapter",
    "MuconateTiterLing2022Adapter",
    "RelativeGrowthRateMohamed2020Adapter",
    "TaleGrowthRateMohamed2020Adapter",
    "ThreeHydroxyacidTiterSchmidt2025Adapter",
]


__all__ = (
    cell_adapters
    + costanzo2016_adapters
    + kuzmin2018_adapters
    + kuzmin2020_adapters
    + gene_essentiality_adapters
    + synth_leth_db_adapters
    + ohya2005_adapters
    + oduibhir2014_adapters
    + expression_adapters
    + morphology_adapters
    + metabolite_adapters
    + proteome_metabolome_adapters
    + segregant_adapters
    + natural_isolate_adapters
    + genome_architecture_adapters
    + single_cell_normalized_expression_adapters
    + environment_adapters
    + baryshnikova_adapters
    + bennett2001_adapters
    + bloom2013_adapters
    + bloom2025_adapters
    + boer2010_adapters
    + brettner2024_adapters
    + brogaard2012_adapters
    + causton2001_adapters
    + chong2015cyclops_adapters
    + christiano2014_adapters
    + deutschbauer2005_adapters
    + domingo2018_adapters
    + douglas2012_adapters
    + duveau2021_adapters
    + faure2022_adapters
    + flynn2020_adapters
    + gameiro2025_adapters
    + gasch2000_adapters
    + gasch2001_adapters
    + gasch2017_adapters
    + gibney2013_adapters
    + handfield2013_adapters
    + jakobson2025_adapters
    + kaplan2009_adapters
    + keren2013_adapters
    + kofoed2015_adapters
    + kuroda2019_adapters
    + lahtvee2017_adapters
    + mavor2016_adapters
    + mira2010_adapters
    + mulleder2012_adapters
    + nagalakshmi2008_adapters
    + nguyenba2022_adapters
    + pereira2014_adapters
    + renganaath2020_adapters
    + roy2018_adapters
    + sadhu2016_adapters
    + sharifpoor2012_adapters
    + smith2008_adapters
    + sopko2006_adapters
    + sousa2013b_adapters
    + spellman1998_adapters
    + sun2013_adapters
    + tengolics2024_adapters
    + tkach2012_adapters
    + valenti2025_adapters
    + weill2018_adapters
    + weinberg2016_adapters
    + xia2022_adapters
    + xiao2014_adapters
    + yofe2016_adapters
    + ecoli_adapters
    + pputida_adapters
)
