# torchcell/adapters/schmidt2025_adapter.py
# [[torchcell.adapters.schmidt2025_adapter]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/adapters/schmidt2025_adapter.py
# Test file: tests/torchcell/adapters/test_schmidt2025_adapter.py
"""BioCypher adapter exposing the Schmidt 2025 3-hydroxyacid titers as
knowledge-graph nodes and edges.

One record per released 3-hydroxyacid titer on the P. putida KT2440 LipPKS chassis:
the integrated LipPKS and the chromosomal deletions served as ``perturbation`` nodes,
and the titer as a ``ProductTiterPhenotype``.
"""

import os.path as osp

import yaml
from omegaconf import OmegaConf

from torchcell.adapters.cell_adapter import CellAdapter
from torchcell.datasets.pputida.schmidt2025 import (
    ThreeHydroxyacidTiterSchmidt2025Dataset,
)


class ThreeHydroxyacidTiterSchmidt2025Adapter(CellAdapter):
    """Cell adapter that serves ThreeHydroxyacidTiterSchmidt2025Dataset to BioCypher."""

    def __init__(
        self,
        dataset: ThreeHydroxyacidTiterSchmidt2025Dataset,
        process_workers: int,
        io_workers: int,
        chunk_size: int = int(1e4),
        loader_batch_size: int = int(1e3),
    ):
        """Load the adapter conf enable-list and initialize the base CellAdapter."""
        current_dir = osp.dirname(osp.abspath(__file__))
        config_path = osp.join(
            current_dir, "conf", "three_hydroxyacid_titer_schmidt2025_adapter.yaml"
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
