# torchcell/adapters/christiano2014_adapter.py
# [[torchcell.adapters.christiano2014_adapter]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/adapters/christiano2014_adapter.py
# Test file: tests/torchcell/adapters/test_christiano2014_adapter.py
"""BioCypher adapter exposing the Christiano 2014 pulse-SILAC protein-turnover record as
knowledge-graph nodes and edges.

One record: wild-type BY4742 in the lysine chase medium, holding the degradation rate and
half-life of every Table S1 row. The genotype carries no perturbation and the environment
no environment perturbation, so neither the per-perturbation pair nor the
environment-perturbation pair is served.
"""

import os.path as osp

import yaml
from omegaconf import OmegaConf

from torchcell.adapters.cell_adapter import CellAdapter
from torchcell.datasets.scerevisiae.christiano2014 import (
    ProteinTurnoverChristiano2014Dataset,
)


class ProteinTurnoverChristiano2014Adapter(CellAdapter):
    """Cell adapter that serves ProteinTurnoverChristiano2014Dataset to BioCypher."""

    def __init__(
        self,
        dataset: ProteinTurnoverChristiano2014Dataset,
        process_workers: int,
        io_workers: int,
        chunk_size: int = int(1e4),
        loader_batch_size: int = int(1e3),
    ):
        """Load the adapter conf enable-list and initialize the base CellAdapter."""
        current_dir = osp.dirname(osp.abspath(__file__))
        config_path = osp.join(
            current_dir, "conf", "protein_turnover_christiano2014_adapter.yaml"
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
