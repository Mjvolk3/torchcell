# torchcell/adapters/smith2008_adapter.py
# [[torchcell.adapters.smith2008_adapter]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/adapters/smith2008_adapter.py
# Test file: tests/torchcell/adapters/test_smith2008_adapter.py
"""BioCypher adapter exposing the Smith 2008 parental two-color arrays as
knowledge-graph nodes and edges.

Each record is one array of BY or RM grown in glucose or ethanol. The genotype is a
gene-keyed ``genotype`` node with no per-perturbation nodes (the compact form of the
Caudal 2024 and Peter 2018 confs), because RM carries its ~5,000 perturbations off
S288C; BY's one deletion sits on its genotype node the same way. The condition is an
``environment`` with its media and temperature, and the readout is a ``microarray
expression ratio phenotype``.
"""

import os.path as osp

import yaml
from omegaconf import OmegaConf

from torchcell.adapters.cell_adapter import CellAdapter
from torchcell.datasets.scerevisiae.smith2008 import MicroarrayRatioSmith2008Dataset


class MicroarrayRatioSmith2008Adapter(CellAdapter):
    """Cell adapter that serves the Smith 2008 parental arrays to BioCypher."""

    def __init__(
        self,
        dataset: MicroarrayRatioSmith2008Dataset,
        process_workers: int,
        io_workers: int,
        chunk_size: int = int(1e4),
        loader_batch_size: int = int(1e3),
    ):
        """Load the adapter conf enable-list and initialize the base CellAdapter."""
        current_dir = osp.dirname(osp.abspath(__file__))
        config_path = osp.join(
            current_dir, "conf", "microarray_ratio_smith2008_adapter.yaml"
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
