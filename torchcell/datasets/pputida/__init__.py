# torchcell/datasets/pputida/__init__.py
# [[torchcell.datasets.pputida.__init__]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/datasets/pputida/__init__.py
"""P. putida KT2440 dataset loaders, one module per paper.

Each loader is ``<firstauthor><year>.py``, decorated with ``@register_dataset`` and
subclassing ``ExperimentDataset``; importing it here populates ``dataset_registry``.
The shared skeleton (genome, locus-tag reconciliation, assembly pin, injection rule)
is ``torchcell.datasets.bacteria_common``.

What this package holds:

- ``banerjee2024`` -- ``IsoprenolTiterBanerjee2024Dataset``: the GSMM-guided isoprenol
  campaign, the 20 titers the article body states numerically across EZ rich, M9
  minimal, fed-batch and sorghum hydrolysate. Its ESM releases no measurement table.
- ``carruthers2025`` -- ``IsoprenolTiterCarruthers2025Dataset``,
  ``ProteomeCarruthers2025Dataset`` and
  ``ProteomeFoldChangeCarruthers2025Dataset``: the CRISPRi isoprenol production
  campaign, 465 product-titer strains on the IY1449b chassis, the released 19-sample
  Top3 proteome panel, and the 16 released differential-proteomics contrasts (per-protein
  log2 fold change with its p-value).
- ``desiqueira2025`` -- ``IsoprenolTiterDeSiqueira2025Dataset``,
  ``ProteomeDeSiqueira2025Dataset``, ``ProteomePercentDeSiqueira2025Dataset`` and
  ``ProteomeLog10PercentDeSiqueira2025Dataset``: the acetate-tolerization panel, whose
  proteome is released on three normalizations, loaded only where
  the genotype is representable (the wild type and the pre-tolerized parent).
- ``fitness_browser_putida`` -- ``FitnessBrowserPutidaDataset``: the Fitness Browser's own
  KT2440 experiments keyed by publication (the Borchert 2024 decomposition, #931, issues
  #932 to #940), 234 samples of ten studies at full precision over 4,778 loci;
  ``RbTnseqBorchert2024Dataset`` stays served as their L4 cross-check.
- ``kang2026`` -- ``IsoprenylAcetateTiterKang2026Dataset``: the isoprenyl acetate
  production campaign on the PIPA chassis, across the paper's three titer columns.
- ``lim2022`` -- ``PutidaPrecise321Lim2022Dataset``: putidaPRECISE321, the KT2440
  transcriptome compendium as one record per sample (180 of 321), each naming the study
  its profile was first published in.
- ``menasalvas2025`` -- ``IsoprenolSelectionMenasalvas2025Dataset``: the
  biosensor-coupled CRISPRi selection, one record per enriched knockdown target.
- ``royet2025`` -- ``EnvMetalTnseqRoyet2025Dataset``: the non-barcoded mariner Tn-seq
  screen in cobalt, copper, zinc and cadmium, one gene-level log2FC per (gene, metal).
- ``thompson2019_valerolactam`` -- ``ValerolactamTiterThompson2019Dataset`` and
  ``LactamGrowthRateThompson2019Dataset``: the valerolactam engineering ladder's 24 h
  titers and Supplementary Table S1's maximal growth rates. The paper's RB-TnSeq half is
  subsumed by ``RbTnseqBorchert2024Dataset`` and is deliberately not a loader.
"""

from .banerjee2020 import (
    IndigoidineTiterBanerjee2020Dataset as IndigoidineTiterBanerjee2020Dataset,
)
from .banerjee2024 import (
    IsoprenolTiterBanerjee2024Dataset as IsoprenolTiterBanerjee2024Dataset,
)
from .banerjee2025 import ProteomeBanerjee2025Dataset as ProteomeBanerjee2025Dataset
from .borchert2023 import RbTnseqBorchert2023Dataset as RbTnseqBorchert2023Dataset
from .borchert2023_contrast import (
    FitnessContrastBorchert2023Dataset as FitnessContrastBorchert2023Dataset,
)
from .borchert2024 import RbTnseqBorchert2024Dataset as RbTnseqBorchert2024Dataset
from .carruthers2025 import (
    IsoprenolTiterCarruthers2025Dataset as IsoprenolTiterCarruthers2025Dataset,
)
from .carruthers2025 import (
    ProteomeCarruthers2025Dataset as ProteomeCarruthers2025Dataset,
)
from .carruthers2025 import (
    ProteomeFoldChangeCarruthers2025Dataset as ProteomeFoldChangeCarruthers2025Dataset,
)
from .czajka2022 import FluxCzajka2022Dataset as FluxCzajka2022Dataset
from .desiqueira2025 import (
    IsoprenolTiterDeSiqueira2025Dataset as IsoprenolTiterDeSiqueira2025Dataset,
)
from .desiqueira2025 import (
    ProteomeDeSiqueira2025Dataset as ProteomeDeSiqueira2025Dataset,
)
from .desiqueira2025 import (
    ProteomeLog10PercentDeSiqueira2025Dataset as ProteomeLog10PercentDeSiqueira2025Dataset,
)
from .desiqueira2025 import (
    ProteomePercentDeSiqueira2025Dataset as ProteomePercentDeSiqueira2025Dataset,
)
from .fitness_browser_putida import (
    FitnessBrowserPutidaDataset as FitnessBrowserPutidaDataset,
)
from .kang2026 import (
    IsoprenylAcetateTiterKang2026Dataset as IsoprenylAcetateTiterKang2026Dataset,
)
from .lim2022 import PutidaPrecise321Lim2022Dataset as PutidaPrecise321Lim2022Dataset
from .lim2025 import (
    IsoprenolToleranceLim2025Dataset as IsoprenolToleranceLim2025Dataset,
)
from .lim2025 import ProteomeLim2025Dataset as ProteomeLim2025Dataset
from .lim2025 import TaleGrowthRateLim2025Dataset as TaleGrowthRateLim2025Dataset
from .ling2022 import MuconateTiterLing2022Dataset as MuconateTiterLing2022Dataset
from .menasalvas2025 import (
    IsoprenolSelectionMenasalvas2025Dataset as IsoprenolSelectionMenasalvas2025Dataset,
)
from .mohamed2020 import (
    RelativeGrowthRateMohamed2020Dataset as RelativeGrowthRateMohamed2020Dataset,
)
from .mohamed2020 import (
    TaleGrowthRateMohamed2020Dataset as TaleGrowthRateMohamed2020Dataset,
)
from .royet2025 import EnvMetalTnseqRoyet2025Dataset as EnvMetalTnseqRoyet2025Dataset
from .schmidt2025 import (
    ThreeHydroxyacidTiterSchmidt2025Dataset as ThreeHydroxyacidTiterSchmidt2025Dataset,
)
from .thompson2019_valerolactam import (
    LactamGrowthRateThompson2019Dataset as LactamGrowthRateThompson2019Dataset,
)
from .thompson2019_valerolactam import (
    ValerolactamTiterThompson2019Dataset as ValerolactamTiterThompson2019Dataset,
)
from .valencia2022 import (
    FreeFattyAcidDegradationValencia2022Dataset as FreeFattyAcidDegradationValencia2022Dataset,
)
from .valencia2022 import (
    FreeFattyAcidTiterValencia2022Dataset as FreeFattyAcidTiterValencia2022Dataset,
)
from .werner2023 import (
    BetaKetoadipateTiterWerner2023Dataset as BetaKetoadipateTiterWerner2023Dataset,
)
from .yunus2026 import CrispriArrayYunus2026Dataset as CrispriArrayYunus2026Dataset
from .yunus2026 import (
    CrispriDifferentialProteomeYunus2026Dataset as CrispriDifferentialProteomeYunus2026Dataset,
)
from .yunus2026 import (
    CrispriKnockdownYunus2026Dataset as CrispriKnockdownYunus2026Dataset,
)
