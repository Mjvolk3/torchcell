# torchcell/adapters/mohamed2020_relative_growth_rate_adapter.py
# [[torchcell.adapters.mohamed2020_relative_growth_rate_adapter]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/adapters/mohamed2020_relative_growth_rate_adapter.py
# Test file: tests/torchcell/adapters/test_mohamed2020_relative_growth_rate_adapter.py
"""BioCypher adapter exposing the Mohamed 2020 growth-rate ratios to wild type as
knowledge-graph nodes and edges.

One record per ratio the Results text states for P. putida KT2440 strains: the designed
deletion strains CJ782 and MJD1 and six endpoint populations. The designed deletion or
the population's called variants are served as ``perturbation`` nodes, the ratio as an
``EnvironmentResponsePhenotype``, and the carbon source as an environment perturbation
on carbon-free M9 at 30 C.
"""

import os.path as osp

import yaml
from omegaconf import OmegaConf

from torchcell.adapters.cell_adapter import CellAdapter
from torchcell.datasets.pputida.mohamed2020 import RelativeGrowthRateMohamed2020Dataset


class RelativeGrowthRateMohamed2020Adapter(CellAdapter):
    """Cell adapter that serves RelativeGrowthRateMohamed2020Dataset to BioCypher."""

    def __init__(
        self,
        dataset: RelativeGrowthRateMohamed2020Dataset,
        process_workers: int,
        io_workers: int,
        chunk_size: int = int(1e4),
        loader_batch_size: int = int(1e3),
    ):
        """Load the adapter conf enable-list and initialize the base CellAdapter."""
        current_dir = osp.dirname(osp.abspath(__file__))
        config_path = osp.join(
            current_dir, "conf", "relative_growth_rate_mohamed2020_adapter.yaml"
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
