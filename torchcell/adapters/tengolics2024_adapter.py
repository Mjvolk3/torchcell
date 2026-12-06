# torchcell/adapters/tengolics2024_adapter.py
# [[torchcell.adapters.tengolics2024_adapter]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/adapters/tengolics2024_adapter.py
# Test file: tests/torchcell/adapters/test_tengolics2024_adapter.py
"""BioCypher adapters exposing the three Tengolics 2024 stores as graph nodes and edges.

Each record is one released metabolite profile of a Peter 2018 isolate. An isolate
carries ~5,000 perturbations off S288C (sequence variants, accessory presences, core
absences), so like Caudal 2024 the per-perturbation node and the
perturbation-to-genotype edge are left out: the full perturbation set is on the genotype
node and its sequences live off-graph in Peter 2018's pinned tarball. Every culture
shares one environment (liquid SD at 25 C), so no environment perturbation is served.
"""

import os.path as osp

import yaml
from omegaconf import OmegaConf

from torchcell.adapters.cell_adapter import CellAdapter
from torchcell.datasets.scerevisiae.tengolics2024 import (
    AminoAcidTengolics2024Dataset,
    TcaMetaboliteTengolics2024Dataset,
    UntargetedMetabolomeTengolics2024Dataset,
)


class _Tengolics2024Adapter(CellAdapter):
    """A Tengolics 2024 store served through the conf its subclass names."""

    conf_name: str

    def __init__(
        self,
        dataset: (
            AminoAcidTengolics2024Dataset
            | UntargetedMetabolomeTengolics2024Dataset
            | TcaMetaboliteTengolics2024Dataset
        ),
        process_workers: int,
        io_workers: int,
        chunk_size: int = int(1e4),
        loader_batch_size: int = int(1e3),
    ):
        """Load the adapter conf enable-list and initialize the base CellAdapter."""
        current_dir = osp.dirname(osp.abspath(__file__))
        config_path = osp.join(current_dir, "conf", self.conf_name)
        if not osp.exists(config_path):
            raise FileNotFoundError(f"Config file not found: {config_path}")
        with open(config_path) as file:
            yaml_config = yaml.safe_load(file)
        config = OmegaConf.create(yaml_config)
        super().__init__(
            config, dataset, process_workers, io_workers, chunk_size, loader_batch_size
        )
        self.dataset = dataset
        self.process_workers = process_workers
        self.io_workers = io_workers
        self.chunk_size = chunk_size
        self.loader_batch_size = loader_batch_size


class AminoAcidTengolics2024Adapter(_Tengolics2024Adapter):
    """Serves AminoAcidTengolics2024Dataset (Dataset S1, 19 amino acids)."""

    conf_name = "amino_acid_tengolics2024_adapter.yaml"


class UntargetedMetabolomeTengolics2024Adapter(_Tengolics2024Adapter):
    """Serves UntargetedMetabolomeTengolics2024Dataset (Dataset S2, 78 metabolites)."""

    conf_name = "untargeted_metabolome_tengolics2024_adapter.yaml"


class TcaMetaboliteTengolics2024Adapter(_Tengolics2024Adapter):
    """Serves TcaMetaboliteTengolics2024Dataset (Dataset S3, TCA cycle metabolites)."""

    conf_name = "tca_metabolite_tengolics2024_adapter.yaml"
