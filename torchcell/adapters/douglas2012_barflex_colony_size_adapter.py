# torchcell/adapters/douglas2012_barflex_colony_size_adapter.py
# [[torchcell.adapters.douglas2012_barflex_colony_size_adapter]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/adapters/douglas2012_barflex_colony_size_adapter.py
# Test file: tests/torchcell/adapters/test_douglas2012_barflex_colony_size_adapter.py
"""BioCypher adapter exposing the Douglas 2012 arrayed colony-size differences (Table S11).

Galactose plates are the induction, not an environmental edit, so the conf serves no
environment-perturbation method.
"""

import os.path as osp

import yaml
from omegaconf import OmegaConf

from torchcell.adapters.cell_adapter import CellAdapter
from torchcell.datasets.scerevisiae.douglas2012 import (
    Douglas2012BarflexColonySizeDataset,
)


class Douglas2012BarflexColonySizeAdapter(CellAdapter):
    """Cell adapter that serves the Douglas 2012 arrayed colony-size differences (Table S11)."""

    def __init__(
        self,
        dataset: Douglas2012BarflexColonySizeDataset,
        process_workers: int,
        io_workers: int,
        chunk_size: int = int(1e4),
        loader_batch_size: int = int(1e3),
    ):
        """Load the adapter conf enable-list and initialize the base CellAdapter."""
        current_dir = osp.dirname(osp.abspath(__file__))
        config_path = osp.join(
            current_dir, "conf", "barflex_colony_size_douglas2012_adapter.yaml"
        )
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
