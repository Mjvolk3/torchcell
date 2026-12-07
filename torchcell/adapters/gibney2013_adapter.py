# torchcell/adapters/gibney2013_adapter.py
# [[torchcell.adapters.gibney2013_adapter]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/adapters/gibney2013_adapter.py
# Test file: tests/torchcell/adapters/test_gibney2013_adapter.py
"""BioCypher adapter exposing Gibney 2013's heat-shock death rates of the pooled
prototrophic deletion collection as knowledge-graph nodes and edges.

Each record is one released ``Death Rate`` of one kanMX deletion strain in one of the
two experiments (30 to 50 C, or 37 to 50 C after 1 h at 37 C). The genotype is
gene-keyed, so it serves ``genotype``/``perturbation`` nodes. The heat shock is the
environment's own temperature (50 C) and the two experiments differ in the
pre-culture the environment node carries, so no ``environment perturbation`` node is
served.
"""

import os.path as osp

import yaml
from omegaconf import OmegaConf

from torchcell.adapters.cell_adapter import CellAdapter
from torchcell.datasets.scerevisiae.gibney2013 import HeatShockSurvivalGibney2013Dataset


class HeatShockSurvivalGibney2013Adapter(CellAdapter):
    """Cell adapter that serves the Gibney 2013 heat-shock death rates."""

    def __init__(
        self,
        dataset: HeatShockSurvivalGibney2013Dataset,
        process_workers: int,
        io_workers: int,
        chunk_size: int = int(1e4),
        loader_batch_size: int = int(1e3),
    ):
        """Load the adapter conf enable-list and initialize the base CellAdapter."""
        current_dir = osp.dirname(osp.abspath(__file__))
        config_path = osp.join(
            current_dir, "conf", "heat_shock_survival_gibney2013_adapter.yaml"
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
