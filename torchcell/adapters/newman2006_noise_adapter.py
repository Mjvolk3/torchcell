# torchcell/adapters/newman2006_noise_adapter.py
# [[torchcell.adapters.newman2006_noise_adapter]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/adapters/newman2006_noise_adapter.py
# Test file: tests/torchcell/adapters/test_newman2006_noise_adapter.py
"""BioCypher adapter serving the Newman 2006 GFP-library protein noise to the graph."""

import os.path as osp

import yaml
from omegaconf import DictConfig, OmegaConf

from torchcell.adapters.cell_adapter import CellAdapter
from torchcell.datasets.scerevisiae.newman2006 import ProteinNoiseNewman2006Dataset


class ProteinNoiseNewman2006Adapter(CellAdapter):
    """Serves the per (strain, medium) coefficients of variation (``ProteinNoisePhenotype``).

    Same graph shape as the abundance store: one GFP-fusion perturbation per genotype
    and the medium as the whole environment.
    """

    def __init__(
        self,
        dataset: ProteinNoiseNewman2006Dataset,
        process_workers: int,
        io_workers: int,
        chunk_size: int = int(1e4),
        loader_batch_size: int = int(1e3),
    ):
        """Load the adapter conf enable-list and initialize the base CellAdapter."""
        config_path = osp.join(
            osp.dirname(osp.abspath(__file__)),
            "conf",
            "protein_noise_newman2006_adapter.yaml",
        )
        if not osp.exists(config_path):
            raise FileNotFoundError(f"Config file not found: {config_path}")
        with open(config_path) as file:
            config = OmegaConf.create(yaml.safe_load(file))
        if not isinstance(config, DictConfig):
            raise TypeError(f"{config_path} is not a mapping")
        super().__init__(
            config, dataset, process_workers, io_workers, chunk_size, loader_batch_size
        )
        self.dataset = dataset
        self.process_workers = process_workers
        self.io_workers = io_workers
        self.chunk_size = chunk_size
        self.loader_batch_size = loader_batch_size
