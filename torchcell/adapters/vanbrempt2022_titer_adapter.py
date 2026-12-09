# torchcell/adapters/vanbrempt2022_titer_adapter.py
# [[torchcell.adapters.vanbrempt2022_titer_adapter]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/adapters/vanbrempt2022_titer_adapter.py
# Test file: tests/torchcell/adapters/test_vanbrempt2022_titer_adapter.py
"""BioCypher adapter exposing the Van Brempt 2022 naringenin titers as knowledge-graph
nodes and edges.

One record per picked library strain of Additional file 1: Table S1: the four pathway
cassettes the sequencing found served as ``perturbation`` nodes, and the UPLC titer as
a ``ProductTiterPhenotype``.
"""

import os.path as osp

import yaml
from omegaconf import OmegaConf

from torchcell.adapters.cell_adapter import CellAdapter
from torchcell.datasets.ecoli.vanbrempt2022 import NaringeninTiterVanBrempt2022Dataset


class NaringeninTiterVanBrempt2022Adapter(CellAdapter):
    """Cell adapter that serves NaringeninTiterVanBrempt2022Dataset to BioCypher."""

    def __init__(
        self,
        dataset: NaringeninTiterVanBrempt2022Dataset,
        process_workers: int,
        io_workers: int,
        chunk_size: int = int(1e4),
        loader_batch_size: int = int(1e3),
    ):
        """Load the adapter conf enable-list and initialize the base CellAdapter."""
        current_dir = osp.dirname(osp.abspath(__file__))
        config_path = osp.join(
            current_dir, "conf", "naringenin_titer_vanbrempt2022_adapter.yaml"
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
