# torchcell/datasets/scerevisiae/__init__.py
# [[torchcell.datasets.scerevisiae.__init__]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/datasets/scerevisiae/__init__.py
# Test file: tests/torchcell/datasets/scerevisiae/test___init__.py
"""S. cerevisiae fitness and morphology datasets (Costanzo, Kuzmin, Ohya, Sameith)."""

from .airoldi2016 import (
    MicroarrayRatioAiroldi2016Dataset as MicroarrayRatioAiroldi2016Dataset,
)
from .albert2018 import (
    SegregantRNASeqAlbert2018Dataset as SegregantRNASeqAlbert2018Dataset,
)
from .auesukaree2009 import (
    EnvChemgenAuesukaree2009Dataset as EnvChemgenAuesukaree2009Dataset,
)
from .aulakh2025 import (
    EnvMetalDepletionEffectAulakh2025Dataset as EnvMetalDepletionEffectAulakh2025Dataset,
)
from .aulakh2025 import (
    EnvMetalDepletionFitnessAulakh2025Dataset as EnvMetalDepletionFitnessAulakh2025Dataset,
)
from .baryshnikova2010 import SmfBaryshnikova2010Dataset as SmfBaryshnikova2010Dataset
from .bennett2001 import (
    DnaDamageSensitivityBennett2001Dataset as DnaDamageSensitivityBennett2001Dataset,
)
from .blank2005 import FluxBlank2005Dataset as FluxBlank2005Dataset
from .bloom2013 import (
    SegregantGrowthBloom2013Dataset as SegregantGrowthBloom2013Dataset,
)
from .bloom2019 import Bloom2019Dataset as Bloom2019Dataset
from .boer2010 import MetabolomeBoer2010Dataset as MetabolomeBoer2010Dataset
from .boocock2025 import Boocock2025Dataset as Boocock2025Dataset
from .brauer2008 import MicroarrayBrauer2008Dataset as MicroarrayBrauer2008Dataset
from .brettner2024 import (
    GrowthCurveSplitSeqBrettner2024Dataset as GrowthCurveSplitSeqBrettner2024Dataset,
)
from .brogaard2012 import (
    NucleosomePositionBrogaard2012Dataset as NucleosomePositionBrogaard2012Dataset,
)
from .cachera2023 import BetaxanthinCachera2023Dataset as BetaxanthinCachera2023Dataset
from .caudal2024 import (
    CaudalPanTranscriptome2024Dataset as CaudalPanTranscriptome2024Dataset,
)
from .causton2001 import (
    SingleChannelMicroarrayCauston2001Dataset as SingleChannelMicroarrayCauston2001Dataset,
)
from .chong2015 import LocalizationChong2015Dataset as LocalizationChong2015Dataset
from .chong2015 import (
    ProteinAbundanceChong2015Dataset as ProteinAbundanceChong2015Dataset,
)
from .chong2015 import (
    ProteinFoldChangeChong2015Dataset as ProteinFoldChangeChong2015Dataset,
)
from .chong2015 import (
    ProteinMoleculesChong2015Dataset as ProteinMoleculesChong2015Dataset,
)
from .christiano2014 import (
    ProteinTurnoverChristiano2014Dataset as ProteinTurnoverChristiano2014Dataset,
)
from .cooper2010 import AminoAcidCooper2010Dataset as AminoAcidCooper2010Dataset
from .costanzo2016 import DmfCostanzo2016Dataset as DmfCostanzo2016Dataset
from .costanzo2016 import SmfCostanzo2016Dataset as SmfCostanzo2016Dataset
from .costanzo2021 import EnvChemgenCostanzo2021Dataset as EnvChemgenCostanzo2021Dataset
from .crook2016 import RnaiToleranceCrook2016Dataset as RnaiToleranceCrook2016Dataset
from .dasilveira2014 import (
    MetaboliteDaSilveira2014Dataset as MetaboliteDaSilveira2014Dataset,
)
from .dechiara2022 import CellYieldDeChiara2022Dataset as CellYieldDeChiara2022Dataset
from .dechiara2022 import (
    DoublingTimeDeChiara2022Dataset as DoublingTimeDeChiara2022Dataset,
)
from .dechiara2022 import LifeCycleDeChiara2022Dataset as LifeCycleDeChiara2022Dataset
from .deutschbauer2005 import (
    FitnessDeutschbauer2005Dataset as FitnessDeutschbauer2005Dataset,
)
from .deutschbauer2005 import (
    TagFitnessDeutschbauer2005Dataset as TagFitnessDeutschbauer2005Dataset,
)
from .domingo2018 import TrnaFitnessDomingo2018Dataset as TrnaFitnessDomingo2018Dataset
from .dong2021 import RnaseqDong2021Dataset as RnaseqDong2021Dataset
from .douglas2012 import (
    Douglas2012BarflexColonySizeDataset as Douglas2012BarflexColonySizeDataset,
)
from .douglas2012 import (
    Douglas2012BarflexOverexpressionDataset as Douglas2012BarflexOverexpressionDataset,
)
from .douglas2012 import (
    Douglas2012Dun1SdlConfirmationDataset as Douglas2012Dun1SdlConfirmationDataset,
)
from .dutta2026 import IsolateBarseqDutta2026Dataset as IsolateBarseqDutta2026Dataset
from .duveau2021 import (
    PromoterActivityEmsDuveau2021Dataset as PromoterActivityEmsDuveau2021Dataset,
)
from .duveau2021 import (
    PromoterActivityEmsRetestDuveau2021Dataset as PromoterActivityEmsRetestDuveau2021Dataset,
)
from .duveau2021 import (
    PromoterActivitySingleSiteDuveau2021Dataset as PromoterActivitySingleSiteDuveau2021Dataset,
)
from .faure2022 import (
    ProteinFragmentComplementationFaure2022Dataset as ProteinFragmentComplementationFaure2022Dataset,
)
from .flynn2020 import DmsHsp90Flynn2020Dataset as DmsHsp90Flynn2020Dataset
from .gameiro2025 import (
    DegronChemicalInteractionGameiro2025Dataset as DegronChemicalInteractionGameiro2025Dataset,
)
from .gasch2000 import (
    MicroarrayRatioGasch2000Dataset as MicroarrayRatioGasch2000Dataset,
)
from .gasch2001 import (
    GenomicDnaRatioGasch2001Dataset as GenomicDnaRatioGasch2001Dataset,
)
from .gasch2001 import (
    MicroarrayRatioGasch2001Dataset as MicroarrayRatioGasch2001Dataset,
)
from .gasch2017 import SingleCellNaClGasch2017Dataset as SingleCellNaClGasch2017Dataset
from .gibney2013 import (
    HeatShockSurvivalGibney2013Dataset as HeatShockSurvivalGibney2013Dataset,
)
from .goldstein2025 import (
    CrispriSegregantGoldstein2025Dataset as CrispriSegregantGoldstein2025Dataset,
)
from .guo2018 import (
    CrisprOrfSmorfDeletionGuo2018Dataset as CrisprOrfSmorfDeletionGuo2018Dataset,
)
from .guo2018 import (
    CrisprSgs1SubstitutionGuo2018Dataset as CrisprSgs1SubstitutionGuo2018Dataset,
)
from .guo2018 import CrisprSgs1TilingGuo2018Dataset as CrisprSgs1TilingGuo2018Dataset
from .hackett2020 import (
    InductionTimecourseHackett2020Dataset as InductionTimecourseHackett2020Dataset,
)
from .hale2024 import CrispriSegregantHale2024Dataset as CrispriSegregantHale2024Dataset
from .handfield2013 import (
    ObjectFeaturesHandfield2013Dataset as ObjectFeaturesHandfield2013Dataset,
)
from .hillenmeyer2008 import HetHillenmeyer2008Dataset as HetHillenmeyer2008Dataset
from .hillenmeyer2008 import HomHillenmeyer2008Dataset as HomHillenmeyer2008Dataset
from .hoepfner2014 import EnvChemgenHoepfner2014Dataset as EnvChemgenHoepfner2014Dataset
from .hu2007 import MicroarrayScoreHu2007Dataset as MicroarrayScoreHu2007Dataset
from .jackson2020 import (
    TfDeletionPseudobulkJackson2020Dataset as TfDeletionPseudobulkJackson2020Dataset,
)
from .jakobson2025 import (
    ProteomeSegregantJakobson2025Dataset as ProteomeSegregantJakobson2025Dataset,
)
from .jariani2020 import (
    ScRnaSeqLagPhaseJariani2020Dataset as ScRnaSeqLagPhaseJariani2020Dataset,
)
from .kaplan2009 import (
    MnaseMappedFragmentKaplan2009Dataset as MnaseMappedFragmentKaplan2009Dataset,
)
from .kaplan2009 import (
    MnaseNucleosomeOccupancyKaplan2009Dataset as MnaseNucleosomeOccupancyKaplan2009Dataset,
)
from .kemmeren2014 import MicroarrayKemmeren2014Dataset as MicroarrayKemmeren2014Dataset
from .keren2013 import (
    PromoterReporterKeren2013Dataset as PromoterReporterKeren2013Dataset,
)
from .kofoed2015 import (
    BarcodeIntensityKofoed2015Dataset as BarcodeIntensityKofoed2015Dataset,
)
from .kofoed2015 import PBodyKofoed2015Dataset as PBodyKofoed2015Dataset
from .kuroda2019 import (
    OpticalDensityKuroda2019Dataset as OpticalDensityKuroda2019Dataset,
)
from .kuroda2019 import (
    ToleranceFactorKuroda2019Dataset as ToleranceFactorKuroda2019Dataset,
)
from .kuzmin2018 import DmfKuzmin2018Dataset as DmfKuzmin2018Dataset
from .kuzmin2018 import SmfKuzmin2018Dataset as SmfKuzmin2018Dataset
from .kuzmin2018 import TmfKuzmin2018Dataset as TmfKuzmin2018Dataset
from .lahtvee2017 import (
    ProteinTurnoverLahtvee2017Dataset as ProteinTurnoverLahtvee2017Dataset,
)
from .lahtvee2017 import ProteomeLahtvee2017Dataset as ProteomeLahtvee2017Dataset
from .lian2019 import CrisprMagicLian2019Dataset as CrisprMagicLian2019Dataset
from .lopez2024 import (
    IsobutanolScreenLopez2024Dataset as IsobutanolScreenLopez2024Dataset,
)
from .lopez2024 import (
    IsobutanolValidatedLopez2024Dataset as IsobutanolValidatedLopez2024Dataset,
)
from .martinperez2017 import (
    ProteinTurnoverMartinPerez2017Dataset as ProteinTurnoverMartinPerez2017Dataset,
)
from .martinperez2017 import (
    ProteomeMartinPerez2017Dataset as ProteomeMartinPerez2017Dataset,
)
from .martinperez2017 import (
    ProteomeTimecourseMartinPerez2017Dataset as ProteomeTimecourseMartinPerez2017Dataset,
)
from .mavor2016 import DmsUbiquitinMavor2016Dataset as DmsUbiquitinMavor2016Dataset
from .mcglincy2021 import (
    CrispriGuideFitnessMcGlincy2021Dataset as CrispriGuideFitnessMcGlincy2021Dataset,
)
from .messner2021 import ProteomeMessner2021Dataset as ProteomeMessner2021Dataset
from .messner2023 import ProteomeMessner2023Dataset as ProteomeMessner2023Dataset
from .mira2010 import EnvChemgenMira2010Dataset as EnvChemgenMira2010Dataset
from .momen_roknabadi2020 import (
    CrispriDepletionMomenRoknabadi2020Dataset as CrispriDepletionMomenRoknabadi2020Dataset,
)
from .mormino2022 import CrispriMormino2022Dataset as CrispriMormino2022Dataset
from .mota2024 import EnvChemgenMota2024Dataset as EnvChemgenMota2024Dataset
from .muenzner2024 import (
    ProteinTurnoverMuenzner2024Dataset as ProteinTurnoverMuenzner2024Dataset,
)
from .muenzner2024 import ProteomeMuenzner2024Dataset as ProteomeMuenzner2024Dataset
from .muenzner2024 import (
    ProteomeTimecourseMuenzner2024Dataset as ProteomeTimecourseMuenzner2024Dataset,
)
from .mukherjee2021 import (
    BioscreenGenerationTimeMukherjee2021Dataset as BioscreenGenerationTimeMukherjee2021Dataset,
)
from .mukherjee2021 import (
    BioscreenLagTimeMukherjee2021Dataset as BioscreenLagTimeMukherjee2021Dataset,
)
from .mukherjee2021 import (
    BioscreenYieldMukherjee2021Dataset as BioscreenYieldMukherjee2021Dataset,
)
from .mukherjee2021 import (
    CellYieldMukherjee2021Dataset as CellYieldMukherjee2021Dataset,
)
from .mukherjee2021 import (
    GenerationTimeMukherjee2021Dataset as GenerationTimeMukherjee2021Dataset,
)
from .mukherjee2021 import (
    LscCellYieldMukherjee2021Dataset as LscCellYieldMukherjee2021Dataset,
)
from .mukherjee2021 import (
    LscGenerationTimeMukherjee2021Dataset as LscGenerationTimeMukherjee2021Dataset,
)
from .mulleder2012 import (
    AuxotrophyGrowthRateMulleder2012Dataset as AuxotrophyGrowthRateMulleder2012Dataset,
)
from .mulleder2016 import AminoAcidMulleder2016Dataset as AminoAcidMulleder2016Dataset
from .nadal_ribelles2019 import (
    SingleCellExpressionNadalRibelles2019Dataset as SingleCellExpressionNadalRibelles2019Dataset,
)
from .nadal_ribelles2025 import (
    NadalRibellesPerturbSeq2025Dataset as NadalRibellesPerturbSeq2025Dataset,
)
from .nagalakshmi2008 import (
    RnaSeqLogExpressionNagalakshmi2008Dataset as RnaSeqLogExpressionNagalakshmi2008Dataset,
)
from .nagalakshmi2008 import (
    TranscriptBoundaryNagalakshmi2008Dataset as TranscriptBoundaryNagalakshmi2008Dataset,
)
from .nguessan2025 import Nguessan2025Dataset as Nguessan2025Dataset
from .nguyenba2022 import (
    SegregantFitnessNguyenBa2022Dataset as SegregantFitnessNguyenBa2022Dataset,
)
from .oduibhir2014 import SmfODuibhir2014Dataset as SmfODuibhir2014Dataset
from .ohnuki2018 import ScmdOhnuki2018Dataset as ScmdOhnuki2018Dataset
from .ohnuki2022 import ScmdOhnuki2022Dataset as ScmdOhnuki2022Dataset
from .ohya2005 import ScmdOhya2005Dataset as ScmdOhya2005Dataset
from .ozaydin2013 import CarotenoidOzaydin2013Dataset as CarotenoidOzaydin2013Dataset
from .parsons2006 import EnvChemgenParsons2006Dataset as EnvChemgenParsons2006Dataset
from .pereira2014 import EnvChemgenPereira2014Dataset as EnvChemgenPereira2014Dataset
from .peter2018 import IsolateGrowthPeter2018Dataset as IsolateGrowthPeter2018Dataset
from .piotrowski2017 import (
    EnvChemgenPiotrowski2017Dataset as EnvChemgenPiotrowski2017Dataset,
)
from .puddu2019 import (
    GenomeArchitecturePuddu2019Dataset as GenomeArchitecturePuddu2019Dataset,
)
from .renganaath2020 import (
    PooledBarcodeMpraRenganaath2020Dataset as PooledBarcodeMpraRenganaath2020Dataset,
)
from .roy2018 import Sec14GrowthRoy2018Dataset as Sec14GrowthRoy2018Dataset
from .sadhu2016 import (
    DiploidMosaicGrowthSadhu2016Dataset as DiploidMosaicGrowthSadhu2016Dataset,
)
from .sadhu2016 import (
    FineMappingMosaicGrowthSadhu2016Dataset as FineMappingMosaicGrowthSadhu2016Dataset,
)
from .sadhu2016 import (
    SegregantGrowthSadhu2016Dataset as SegregantGrowthSadhu2016Dataset,
)
from .sameith2015 import (
    DmMicroarraySameith2015Dataset as DmMicroarraySameith2015Dataset,
)
from .sameith2015 import (
    SmMicroarraySameith2015Dataset as SmMicroarraySameith2015Dataset,
)
from .sharifpoor2012 import DmiSharifpoor2012Dataset as DmiSharifpoor2012Dataset
from .sharifpoor2012 import SdlSharifpoor2012Dataset as SdlSharifpoor2012Dataset
from .sharifpoor2012 import (
    SdlSpotAssaySharifpoor2012Dataset as SdlSpotAssaySharifpoor2012Dataset,
)
from .sharifpoor2012_suppression import (
    SynthRescueSharifpoor2012Dataset as SynthRescueSharifpoor2012Dataset,
)
from .smith2006 import FattyAcidSmith2006Dataset as FattyAcidSmith2006Dataset
from .smith2008 import (
    MicroarrayRatioSmith2008Dataset as MicroarrayRatioSmith2008Dataset,
)
from .smith2016 import CrispriChemgenSmith2016Dataset as CrispriChemgenSmith2016Dataset
from .sopko2006 import (
    OverexpressionToxicitySopko2006Dataset as OverexpressionToxicitySopko2006Dataset,
)
from .sousa2013b import EnvChemgenSousa2013bDataset as EnvChemgenSousa2013bDataset
from .spellman1998 import (
    MicroarrayRatioSpellman1998Dataset as MicroarrayRatioSpellman1998Dataset,
)
from .su2023 import BulkDilutionRnaseqSu2023Dataset as BulkDilutionRnaseqSu2023Dataset
from .su2023 import ScRnaseqSu2023Dataset as ScRnaseqSu2023Dataset
from .sun2013 import (
    MrnaTurnoverContrastSun2013Dataset as MrnaTurnoverContrastSun2013Dataset,
)
from .sun2013 import MrnaTurnoverSun2013Dataset as MrnaTurnoverSun2013Dataset
from .tengolics2024 import (
    AminoAcidTengolics2024Dataset as AminoAcidTengolics2024Dataset,
)
from .tengolics2024 import (
    TcaMetaboliteTengolics2024Dataset as TcaMetaboliteTengolics2024Dataset,
)
from .tengolics2024 import (
    UntargetedMetabolomeTengolics2024Dataset as UntargetedMetabolomeTengolics2024Dataset,
)
from .teyssonniere2024 import (
    ProteomeDetection30Teyssonniere2024Dataset as ProteomeDetection30Teyssonniere2024Dataset,
)
from .teyssonniere2024 import (
    ProteomeTeyssonniere2024Dataset as ProteomeTeyssonniere2024Dataset,
)
from .tkach2012 import (
    ProteinAbundanceTkach2012Dataset as ProteinAbundanceTkach2012Dataset,
)
from .tkach2012 import (
    ProteinFoldChangeTkach2012Dataset as ProteinFoldChangeTkach2012Dataset,
)
from .urbonaite2021 import (
    DrugTreatmentDropSeqUrbonaite2021Dataset as DrugTreatmentDropSeqUrbonaite2021Dataset,
)
from .vaishnav2022 import (
    PooledPromoterExpressionVaishnav2022Dataset as PooledPromoterExpressionVaishnav2022Dataset,
)
from .valenti2025 import (
    DegronGrowthValenti2025Dataset as DegronGrowthValenti2025Dataset,
)
from .valenti2025 import (
    ProteinFluorescenceValenti2025Dataset as ProteinFluorescenceValenti2025Dataset,
)
from .vanacloig2022 import (
    EnvChemgenVanacloig2022Dataset as EnvChemgenVanacloig2022Dataset,
)
from .weill2018 import (
    ProteinAbundanceNativeprGfpWeill2018Dataset as ProteinAbundanceNativeprGfpWeill2018Dataset,
)
from .weill2018 import (
    ProteinAbundanceNop1prGfpWeill2018Dataset as ProteinAbundanceNop1prGfpWeill2018Dataset,
)
from .weill2018 import (
    ProteinAbundanceTef2prMcherryWeill2018Dataset as ProteinAbundanceTef2prMcherryWeill2018Dataset,
)
from .weinberg2016 import (
    RibosomeFootprintWeinberg2016Dataset as RibosomeFootprintWeinberg2016Dataset,
)
from .weinberg2016 import RnaSeqRpkmWeinberg2016Dataset as RnaSeqRpkmWeinberg2016Dataset
from .wildenhain2015 import (
    EnvChemgenWildenhain2015Dataset as EnvChemgenWildenhain2015Dataset,
)
from .xia2022 import ProteomeXia2022Dataset as ProteomeXia2022Dataset
from .xiao2014 import (
    FurfuralToleranceXiao2014Dataset as FurfuralToleranceXiao2014Dataset,
)
from .xue2025 import FattyAcidXue2025Dataset as FattyAcidXue2025Dataset
from .yeastphenome import YeastPhenomeDataset as YeastPhenomeDataset
from .yofe2016 import GfpAbundanceYofe2016Dataset as GfpAbundanceYofe2016Dataset
from .yoshida2012 import OrganicAcidYoshida2012Dataset as OrganicAcidYoshida2012Dataset
from .yoshikawa2009 import (
    EnvChemgenYoshikawa2009Dataset as EnvChemgenYoshikawa2009Dataset,
)
from .yu2021 import AminoAcidYu2021Dataset as AminoAcidYu2021Dataset
from .yu2021 import ProteomeYu2021Dataset as ProteomeYu2021Dataset
from .zelezniak2018 import (
    MetaboliteZelezniak2018Dataset as MetaboliteZelezniak2018Dataset,
)
from .zelezniak2018 import ProteomeZelezniak2018Dataset as ProteomeZelezniak2018Dataset

# from .baryshnikovna2010 import Baryshnikovna2010Dataset

costanzo_datasets = ["SmfCostanzo2016Dataset", "DmfCostanzo2016Dataset"]

kuzmin_datasets = [
    "SmfKuzmin2018Dataset",
    "DmfKuzmin2018Dataset",
    "TmfKuzmin2018Dataset",
]

ohya_datasets = ["ScmdOhya2005Dataset"]

ohnuki_datasets = ["ScmdOhnuki2018Dataset", "ScmdOhnuki2022Dataset"]

sameith_datasets = ["SmMicroarraySameith2015Dataset", "DmMicroarraySameith2015Dataset"]

smith_datasets = ["FattyAcidSmith2006Dataset"]

lian_datasets = ["CrisprMagicLian2019Dataset"]

mormino_datasets = ["CrispriMormino2022Dataset"]

ozaydin_datasets = ["CarotenoidOzaydin2013Dataset"]

cachera_datasets = ["BetaxanthinCachera2023Dataset"]

mulleder_datasets = ["AminoAcidMulleder2016Dataset"]

cooper_datasets = ["AminoAcidCooper2010Dataset"]

zelezniak_datasets = ["ProteomeZelezniak2018Dataset", "MetaboliteZelezniak2018Dataset"]

messner_datasets = ["ProteomeMessner2021Dataset", "ProteomeMessner2023Dataset"]

vanacloig_datasets = ["EnvChemgenVanacloig2022Dataset"]

mota_datasets = ["EnvChemgenMota2024Dataset"]

wildenhain_datasets = ["EnvChemgenWildenhain2015Dataset"]

hoepfner_datasets = ["EnvChemgenHoepfner2014Dataset"]

auesukaree_datasets = ["EnvChemgenAuesukaree2009Dataset"]

costanzo2021_datasets = ["EnvChemgenCostanzo2021Dataset"]

hillenmeyer_datasets = ["HetHillenmeyer2008Dataset", "HomHillenmeyer2008Dataset"]

parsons_datasets = ["EnvChemgenParsons2006Dataset"]

dasilveira_datasets = ["MetaboliteDaSilveira2014Dataset"]

yoshida_datasets = ["OrganicAcidYoshida2012Dataset"]

oduibhir_datasets = ["SmfODuibhir2014Dataset"]

lopez_datasets = [
    "IsobutanolScreenLopez2024Dataset",
    "IsobutanolValidatedLopez2024Dataset",
]

xue_datasets = ["FattyAcidXue2025Dataset"]

yu2021_datasets = ["ProteomeYu2021Dataset", "AminoAcidYu2021Dataset"]

nadal_ribelles_datasets = ["NadalRibellesPerturbSeq2025Dataset"]

kemmeren_datasets = ["MicroarrayKemmeren2014Dataset"]

hu2007_datasets = ["MicroarrayScoreHu2007Dataset"]

airoldi2016_datasets = ["MicroarrayRatioAiroldi2016Dataset"]

hackett2020_datasets = ["InductionTimecourseHackett2020Dataset"]

vaishnav2022_datasets = ["PooledPromoterExpressionVaishnav2022Dataset"]

yeastphenome_datasets = ["YeastPhenomeDataset"]

bloom_datasets = ["Bloom2019Dataset"]

peter2018_datasets = ["IsolateGrowthPeter2018Dataset"]
boocock_datasets = ["Boocock2025Dataset"]

nguessan_datasets = ["Nguessan2025Dataset"]

jackson2020_datasets = ["TfDeletionPseudobulkJackson2020Dataset"]

puddu2019_datasets = ["GenomeArchitecturePuddu2019Dataset"]

nadal_ribelles2019_datasets = ["SingleCellExpressionNadalRibelles2019Dataset"]

piotrowski2017_datasets = ["EnvChemgenPiotrowski2017Dataset"]

smith2016_datasets = ["CrispriChemgenSmith2016Dataset"]

baryshnikova_datasets = ["SmfBaryshnikova2010Dataset"]

brogaard2012_datasets = ["NucleosomePositionBrogaard2012Dataset"]

dechiara_datasets = [
    "LifeCycleDeChiara2022Dataset",
    "DoublingTimeDeChiara2022Dataset",
    "CellYieldDeChiara2022Dataset",
]

duveau2021_datasets = [
    "PromoterActivitySingleSiteDuveau2021Dataset",
    "PromoterActivityEmsDuveau2021Dataset",
    "PromoterActivityEmsRetestDuveau2021Dataset",
]

faure2022_datasets = ["ProteinFragmentComplementationFaure2022Dataset"]

gasch2017_datasets = ["SingleCellNaClGasch2017Dataset"]

gibney2013_datasets = ["HeatShockSurvivalGibney2013Dataset"]

domingo2018_datasets = ["TrnaFitnessDomingo2018Dataset"]

hale_datasets = ["CrispriSegregantHale2024Dataset"]

jakobson2025_datasets = ["ProteomeSegregantJakobson2025Dataset"]

jariani2020_datasets = ["ScRnaSeqLagPhaseJariani2020Dataset"]

kofoed2015_datasets = ["BarcodeIntensityKofoed2015Dataset", "PBodyKofoed2015Dataset"]

sun2013_datasets = ["MrnaTurnoverSun2013Dataset", "MrnaTurnoverContrastSun2013Dataset"]

valenti2025_datasets = [
    "DegronGrowthValenti2025Dataset",
    "ProteinFluorescenceValenti2025Dataset",
]

weinberg2016_datasets = [
    "RibosomeFootprintWeinberg2016Dataset",
    "RnaSeqRpkmWeinberg2016Dataset",
]

yoshikawa_datasets = ["EnvChemgenYoshikawa2009Dataset"]

albert2018_datasets = ["SegregantRNASeqAlbert2018Dataset"]

aulakh_datasets = [
    "EnvMetalDepletionFitnessAulakh2025Dataset",
    "EnvMetalDepletionEffectAulakh2025Dataset",
]

bennett2001_datasets = ["DnaDamageSensitivityBennett2001Dataset"]

blank_datasets = ["FluxBlank2005Dataset"]

bloom2013_datasets = ["SegregantGrowthBloom2013Dataset"]

bloom2025_datasets = ["CrispriSegregantGoldstein2025Dataset"]

boer2010_datasets = ["MetabolomeBoer2010Dataset"]

brauer2008_datasets = ["MicroarrayBrauer2008Dataset"]

brettner2024_datasets = ["GrowthCurveSplitSeqBrettner2024Dataset"]

causton2001_datasets = ["SingleChannelMicroarrayCauston2001Dataset"]

chong2015cyclops_datasets = [
    "ProteinAbundanceChong2015Dataset",
    "ProteinMoleculesChong2015Dataset",
    "ProteinFoldChangeChong2015Dataset",
    "LocalizationChong2015Dataset",
]

christiano2014_datasets = ["ProteinTurnoverChristiano2014Dataset"]

crook2016_datasets = ["RnaiToleranceCrook2016Dataset"]

deutschbauer2005_datasets = [
    "FitnessDeutschbauer2005Dataset",
    "TagFitnessDeutschbauer2005Dataset",
]

dong_datasets = ["RnaseqDong2021Dataset"]

douglas2012_datasets = [
    "Douglas2012BarflexOverexpressionDataset",
    "Douglas2012BarflexColonySizeDataset",
    "Douglas2012Dun1SdlConfirmationDataset",
]

dutta2026_datasets = ["IsolateBarseqDutta2026Dataset"]

flynn2020_datasets = ["DmsHsp90Flynn2020Dataset"]

gameiro2025_datasets = ["DegronChemicalInteractionGameiro2025Dataset"]

gasch2000_datasets = ["MicroarrayRatioGasch2000Dataset"]

gasch2001_datasets = [
    "MicroarrayRatioGasch2001Dataset",
    "GenomicDnaRatioGasch2001Dataset",
]

guo2018_datasets = [
    "CrisprSgs1TilingGuo2018Dataset",
    "CrisprSgs1SubstitutionGuo2018Dataset",
    "CrisprOrfSmorfDeletionGuo2018Dataset",
]

handfield2013_datasets = ["ObjectFeaturesHandfield2013Dataset"]

kaplan2009_datasets = [
    "MnaseNucleosomeOccupancyKaplan2009Dataset",
    "MnaseMappedFragmentKaplan2009Dataset",
]

keren2013_datasets = ["PromoterReporterKeren2013Dataset"]

kuroda2019_datasets = [
    "ToleranceFactorKuroda2019Dataset",
    "OpticalDensityKuroda2019Dataset",
]

lahtvee2017_datasets = [
    "ProteomeLahtvee2017Dataset",
    "ProteinTurnoverLahtvee2017Dataset",
]

mavor2016_datasets = ["DmsUbiquitinMavor2016Dataset"]

mcglincy2021_datasets = ["CrispriGuideFitnessMcGlincy2021Dataset"]

mira2010_datasets = ["EnvChemgenMira2010Dataset"]

momen_roknabadi_datasets = ["CrispriDepletionMomenRoknabadi2020Dataset"]

mukherjee_datasets = [
    "GenerationTimeMukherjee2021Dataset",
    "CellYieldMukherjee2021Dataset",
    "LscGenerationTimeMukherjee2021Dataset",
    "LscCellYieldMukherjee2021Dataset",
    "BioscreenGenerationTimeMukherjee2021Dataset",
    "BioscreenLagTimeMukherjee2021Dataset",
    "BioscreenYieldMukherjee2021Dataset",
]

mulleder2012_datasets = ["AuxotrophyGrowthRateMulleder2012Dataset"]

nagalakshmi2008_datasets = [
    "RnaSeqLogExpressionNagalakshmi2008Dataset",
    "TranscriptBoundaryNagalakshmi2008Dataset",
]

nguyenba2022_datasets = ["SegregantFitnessNguyenBa2022Dataset"]

pereira2014_datasets = ["EnvChemgenPereira2014Dataset"]

renganaath2020_datasets = ["PooledBarcodeMpraRenganaath2020Dataset"]

roy2018_datasets = ["Sec14GrowthRoy2018Dataset"]

sadhu2016_datasets = [
    "DiploidMosaicGrowthSadhu2016Dataset",
    "SegregantGrowthSadhu2016Dataset",
    "FineMappingMosaicGrowthSadhu2016Dataset",
]

sharifpoor2012_datasets = [
    "SdlSharifpoor2012Dataset",
    "SdlSpotAssaySharifpoor2012Dataset",
    "DmiSharifpoor2012Dataset",
    "SynthRescueSharifpoor2012Dataset",
]

smith2008_datasets = ["MicroarrayRatioSmith2008Dataset"]

sopko2006_datasets = ["OverexpressionToxicitySopko2006Dataset"]

sousa2013b_datasets = ["EnvChemgenSousa2013bDataset"]

spellman1998_datasets = ["MicroarrayRatioSpellman1998Dataset"]

su2023_datasets = ["ScRnaseqSu2023Dataset", "BulkDilutionRnaseqSu2023Dataset"]

tengolics2024_datasets = [
    "AminoAcidTengolics2024Dataset",
    "UntargetedMetabolomeTengolics2024Dataset",
    "TcaMetaboliteTengolics2024Dataset",
]

tkach2012_datasets = [
    "ProteinAbundanceTkach2012Dataset",
    "ProteinFoldChangeTkach2012Dataset",
]

urbonaite2021_datasets = ["DrugTreatmentDropSeqUrbonaite2021Dataset"]

weill2018_datasets = [
    "ProteinAbundanceNop1prGfpWeill2018Dataset",
    "ProteinAbundanceNativeprGfpWeill2018Dataset",
    "ProteinAbundanceTef2prMcherryWeill2018Dataset",
]

xia2022_datasets = ["ProteomeXia2022Dataset"]

xiao2014_datasets = ["FurfuralToleranceXiao2014Dataset"]

yofe2016_datasets = ["GfpAbundanceYofe2016Dataset"]

__all__ = (
    costanzo_datasets
    + kuzmin_datasets
    + ohya_datasets
    + ohnuki_datasets
    + sameith_datasets
    + smith_datasets
    + ozaydin_datasets
    + cachera_datasets
    + mulleder_datasets
    + cooper_datasets
    + zelezniak_datasets
    + messner_datasets
    + vanacloig_datasets
    + mota_datasets
    + wildenhain_datasets
    + hoepfner_datasets
    + auesukaree_datasets
    + costanzo2021_datasets
    + hillenmeyer_datasets
    + parsons_datasets
    + dasilveira_datasets
    + yoshida_datasets
    + oduibhir_datasets
    + lian_datasets
    + mormino_datasets
    + lopez_datasets
    + xue_datasets
    + yu2021_datasets
    + nadal_ribelles_datasets
    + kemmeren_datasets
    + hu2007_datasets
    + airoldi2016_datasets
    + hackett2020_datasets
    + vaishnav2022_datasets
    + yeastphenome_datasets
    + bloom_datasets
    + peter2018_datasets
    + boocock_datasets
    + nguessan_datasets
    + jackson2020_datasets
    + puddu2019_datasets
    + nadal_ribelles2019_datasets
    + piotrowski2017_datasets
    + smith2016_datasets
    + baryshnikova_datasets
    + brogaard2012_datasets
    + dechiara_datasets
    + duveau2021_datasets
    + faure2022_datasets
    + gasch2017_datasets
    + gibney2013_datasets
    + domingo2018_datasets
    + hale_datasets
    + jakobson2025_datasets
    + jariani2020_datasets
    + kofoed2015_datasets
    + sun2013_datasets
    + valenti2025_datasets
    + weinberg2016_datasets
    + yoshikawa_datasets
    + albert2018_datasets
    + aulakh_datasets
    + bennett2001_datasets
    + blank_datasets
    + bloom2013_datasets
    + bloom2025_datasets
    + boer2010_datasets
    + brauer2008_datasets
    + brettner2024_datasets
    + causton2001_datasets
    + chong2015cyclops_datasets
    + christiano2014_datasets
    + crook2016_datasets
    + deutschbauer2005_datasets
    + dong_datasets
    + douglas2012_datasets
    + dutta2026_datasets
    + flynn2020_datasets
    + gameiro2025_datasets
    + gasch2000_datasets
    + gasch2001_datasets
    + guo2018_datasets
    + handfield2013_datasets
    + kaplan2009_datasets
    + keren2013_datasets
    + kuroda2019_datasets
    + lahtvee2017_datasets
    + mavor2016_datasets
    + mcglincy2021_datasets
    + mira2010_datasets
    + momen_roknabadi_datasets
    + mukherjee_datasets
    + mulleder2012_datasets
    + nagalakshmi2008_datasets
    + nguyenba2022_datasets
    + pereira2014_datasets
    + renganaath2020_datasets
    + roy2018_datasets
    + sadhu2016_datasets
    + sharifpoor2012_datasets
    + smith2008_datasets
    + sopko2006_datasets
    + sousa2013b_datasets
    + spellman1998_datasets
    + su2023_datasets
    + tengolics2024_datasets
    + tkach2012_datasets
    + urbonaite2021_datasets
    + weill2018_datasets
    + xia2022_datasets
    + xiao2014_datasets
    + yofe2016_datasets
)
