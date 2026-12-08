# torchcell/adapters/mohamed2020_tale_growth_rate_adapter.py
# [[torchcell.adapters.mohamed2020_tale_growth_rate_adapter]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/adapters/mohamed2020_tale_growth_rate_adapter.py
# Test file: tests/torchcell/adapters/test_mohamed2020_tale_growth_rate_adapter.py
"""BioCypher adapter exposing the Mohamed 2020 Table S1 growth rates as knowledge-graph
nodes and edges.

One record per Table S1 growth rate of P. putida KT2440 on p-coumarate, ferulate, both
or glucose: 4 initial wild-type rates and 22 final rates, one per TALE or ALE lineage.
A final record's called variants (its endpoint population column) are served as
``perturbation`` nodes, the absolute growth rate as an
``EnvironmentResponsePhenotype``, and the carbon source as an environment perturbation
on carbon-free M9 at 30 C.
"""

import os.path as osp

import yaml
from omegaconf import OmegaConf

from torchcell.adapters.cell_adapter import CellAdapter
from torchcell.datasets.pputida.mohamed2020 import TaleGrowthRateMohamed2020Dataset


class TaleGrowthRateMohamed2020Adapter(CellAdapter):
    """Cell adapter that serves TaleGrowthRateMohamed2020Dataset to BioCypher."""

    def __init__(
        self,
        dataset: TaleGrowthRateMohamed2020Dataset,
        process_workers: int,
        io_workers: int,
        chunk_size: int = int(1e4),
        loader_batch_size: int = int(1e3),
    ):
        """Load the adapter conf enable-list and initialize the base CellAdapter."""
        current_dir = osp.dirname(osp.abspath(__file__))
        config_path = osp.join(
            current_dir, "conf", "tale_growth_rate_mohamed2020_adapter.yaml"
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
