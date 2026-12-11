"""E. coli genome implementations (K-12 MG1655, BW25113, W3110 and DH10B, B REL606 and
BL21(DE3)).
"""

from .bl21de3 import BL21_DE3_ASSEMBLY, EcoliBBL21DE3Gene, EcoliBBL21DE3Genome
from .dh10b import DH10B_ASSEMBLY, EcoliK12DH10BGene, EcoliK12DH10BGenome
from .k12 import (
    BW25113_ASSEMBLY,
    MG1655_ASSEMBLY,
    DerivedGoAnnotation,
    EckCrosswalk,
    EckPair,
    EcoliK12BW25113Genome,
    EcoliK12Gene,
    EcoliK12Genome,
    EcoliK12MG1655Genome,
    eck_crosswalk,
)
from .rel606 import REL606_ASSEMBLY, EcoliBREL606Gene, EcoliBREL606Genome
from .w3110 import W3110_ASSEMBLY, EcoliK12W3110Gene, EcoliK12W3110Genome

__all__ = [
    "BL21_DE3_ASSEMBLY",
    "BW25113_ASSEMBLY",
    "DH10B_ASSEMBLY",
    "MG1655_ASSEMBLY",
    "REL606_ASSEMBLY",
    "W3110_ASSEMBLY",
    "DerivedGoAnnotation",
    "EckCrosswalk",
    "EckPair",
    "EcoliBBL21DE3Gene",
    "EcoliBBL21DE3Genome",
    "EcoliBREL606Gene",
    "EcoliBREL606Genome",
    "EcoliK12BW25113Genome",
    "EcoliK12DH10BGene",
    "EcoliK12DH10BGenome",
    "EcoliK12Gene",
    "EcoliK12Genome",
    "EcoliK12MG1655Genome",
    "EcoliK12W3110Gene",
    "EcoliK12W3110Genome",
    "eck_crosswalk",
]
