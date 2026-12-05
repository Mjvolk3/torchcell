# torchcell/adapters/gameiro2025_adapter.py
# [[torchcell.adapters.gameiro2025_adapter]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/adapters/gameiro2025_adapter.py
# Test file: tests/torchcell/adapters/test_gameiro2025_adapter.py
"""BioCypher adapter exposing the Gameiro 2025 AID-v2 chemical-genetic interactions.

Each record is one (AID-v2 degron strain, genotoxic agent) pair. The genotype is
gene-keyed, so it serves as a ``genotype`` node plus a ``perturbation`` node (the
C-terminal AID*-3myc degron) and the edge between them. The condition is an
``environment`` on YP Raf/Gal at 30 C carrying TWO ``environment perturbation`` nodes:
5-Ph-IAA, which induces the depletion, and the genotoxic agent (MMS, HU or CPT) at its
dose. Both ride on the reference environment too, because the score is 0 on the same
double-perturbation plate. The readout is a ``gene interaction phenotype`` holding the
chemical-genetic interaction score and its adjusted p-value.
"""

import os.path as osp

import yaml
from omegaconf import OmegaConf

from torchcell.adapters.cell_adapter import CellAdapter
from torchcell.datasets.scerevisiae.gameiro2025 import (
    DegronChemicalInteractionGameiro2025Dataset,
)


class DegronChemicalInteractionGameiro2025Adapter(CellAdapter):
    """Cell adapter serving the Gameiro 2025 AID-v2 chemical-genetic interactions."""

    def __init__(
        self,
        dataset: DegronChemicalInteractionGameiro2025Dataset,
        process_workers: int,
        io_workers: int,
        chunk_size: int = int(1e4),
        loader_batch_size: int = int(1e3),
    ):
        """Load the adapter conf enable-list and initialize the base CellAdapter."""
        current_dir = osp.dirname(osp.abspath(__file__))
        config_path = osp.join(current_dir, "conf", "gameiro2025_adapter.yaml")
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
