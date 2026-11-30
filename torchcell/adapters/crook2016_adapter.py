# torchcell/adapters/crook2016_adapter.py
# [[torchcell.adapters.crook2016_adapter]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/adapters/crook2016_adapter.py
# Test file: tests/torchcell/adapters/test_crook2016_adapter.py
"""BioCypher adapter exposing the Crook 2016 tunable-RNAi alcohol tolerance strains.

Each record is one released row of Tables 1-3 (11 knockdown cassettes). The genotype
serves as a ``genotype`` node plus one ``perturbation`` node per stored perturbation
(the released knockdown targets, the cassette, the RNAi machinery and the host's trp1
state) and the edge between them. The condition is an ``environment`` on YSC-Trp-Leu
at 30 C carrying the alcohol as an ``environment perturbation`` node. The readout is an
``environment response phenotype`` holding the released growth rate.
"""

import os.path as osp

import yaml
from omegaconf import OmegaConf

from torchcell.adapters.cell_adapter import CellAdapter
from torchcell.datasets.scerevisiae.crook2016 import RnaiToleranceCrook2016Dataset


class RnaiToleranceCrook2016Adapter(CellAdapter):
    """Cell adapter that serves RnaiToleranceCrook2016Dataset to BioCypher."""

    def __init__(
        self,
        dataset: RnaiToleranceCrook2016Dataset,
        process_workers: int,
        io_workers: int,
        chunk_size: int = int(1e4),
        loader_batch_size: int = int(1e3),
    ):
        """Load the adapter conf enable-list and initialize the base CellAdapter."""
        current_dir = osp.dirname(osp.abspath(__file__))
        config_path = osp.join(
            current_dir, "conf", "rnai_tolerance_crook2016_adapter.yaml"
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
