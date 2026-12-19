# torchcell/adapters/czajka2022_flux_adapter.py
# [[torchcell.adapters.czajka2022_flux_adapter]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/adapters/czajka2022_flux_adapter.py
# Test file: tests/torchcell/adapters/test_czajka2022_flux_adapter.py
"""BioCypher adapter exposing Czajka 2022's three released 13C-MFA flux maps as
knowledge-graph nodes and edges.

One record per released flux table of the supplementary PDF (S4 WT, S5 Eng, S6 PSP): a
P. putida KT2440 strain (wild type, the chromosomal indigoidine cassette, the cassette
plus the 13-target dCpf1 CRISPRi array) on the M9 glucose production medium, and its
fitted net-flux map with the released 95% bounds. The reference's map is a typed gap:
no separate parent-strain map is released.
"""

import os.path as osp

import yaml
from omegaconf import OmegaConf

from torchcell.adapters.cell_adapter import CellAdapter
from torchcell.datasets.pputida.czajka2022 import FluxCzajka2022Dataset


class FluxCzajka2022Adapter(CellAdapter):
    """Cell adapter that serves FluxCzajka2022Dataset to BioCypher."""

    def __init__(
        self,
        dataset: FluxCzajka2022Dataset,
        process_workers: int,
        io_workers: int,
        chunk_size: int = int(1e4),
        loader_batch_size: int = int(1e3),
    ):
        """Load the adapter conf enable-list and initialize the base CellAdapter."""
        current_dir = osp.dirname(osp.abspath(__file__))
        config_path = osp.join(current_dir, "conf", "flux_czajka2022_adapter.yaml")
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
