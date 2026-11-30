# torchcell/adapters/momen_roknabadi2020_adapter.py
# [[torchcell.adapters.momen_roknabadi2020_adapter]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/adapters/momen_roknabadi2020_adapter.py
# Test file: tests/torchcell/adapters/test_momen_roknabadi2020_adapter.py
"""BioCypher adapter exposing the Momen-Roknabadi 2020 inducible CRISPRi depletion scores as knowledge-graph nodes and edges."""

import os.path as osp

import yaml
from omegaconf import OmegaConf

from torchcell.adapters.cell_adapter import CellAdapter
from torchcell.datasets.scerevisiae.momen_roknabadi2020 import (
    CrispriDepletionMomenRoknabadi2020Dataset,
)


class MomenRoknabadi2020Adapter(CellAdapter):
    """Cell adapter that serves the Momen-Roknabadi 2020 CRISPRi depletion scores to BioCypher."""

    def __init__(
        self,
        dataset: CrispriDepletionMomenRoknabadi2020Dataset,
        process_workers: int,
        io_workers: int,
        chunk_size: int = int(1e4),
        loader_batch_size: int = int(1e3),
    ):
        """Load the adapter conf enable-list and initialize the base CellAdapter."""
        current_dir = osp.dirname(osp.abspath(__file__))
        config_path = osp.join(
            current_dir, "conf", "crispri_depletion_momen_roknabadi2020_adapter.yaml"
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
