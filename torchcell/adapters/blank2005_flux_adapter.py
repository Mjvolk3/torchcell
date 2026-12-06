# torchcell/adapters/blank2005_flux_adapter.py
# [[torchcell.adapters.blank2005_flux_adapter]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/adapters/blank2005_flux_adapter.py
# Test file: tests/torchcell/adapters/test_blank2005_flux_adapter.py
"""BioCypher adapter exposing Blank 2005's 37 released 13C net-flux maps as
knowledge-graph nodes and edges.

One record per sheet of Additional data file 3: a kanMX4 deletion in CEN.PK113-7D and a
fitted net-flux map of 34 reactions with its ``flux -/+ Error`` bounds. The reference is
the ``HO`` sheet's map on the same glucose minimal medium; the labeling culture states
no temperature, so no temperature node is emitted.
"""

import os.path as osp

import yaml
from omegaconf import OmegaConf

from torchcell.adapters.cell_adapter import CellAdapter
from torchcell.datasets.scerevisiae.blank2005 import FluxBlank2005Dataset


class FluxBlank2005Adapter(CellAdapter):
    """Cell adapter that serves FluxBlank2005Dataset to BioCypher."""

    def __init__(
        self,
        dataset: FluxBlank2005Dataset,
        process_workers: int,
        io_workers: int,
        chunk_size: int = int(1e4),
        loader_batch_size: int = int(1e3),
    ):
        """Load the adapter conf enable-list and initialize the base CellAdapter."""
        current_dir = osp.dirname(osp.abspath(__file__))
        config_path = osp.join(current_dir, "conf", "flux_blank2005_adapter.yaml")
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
