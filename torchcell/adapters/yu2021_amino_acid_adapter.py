# torchcell/adapters/yu2021_amino_acid_adapter.py
# [[torchcell.adapters.yu2021_amino_acid_adapter]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/adapters/yu2021_amino_acid_adapter.py
# Test file: tests/torchcell/adapters/test_yu2021_amino_acid_adapter.py
"""BioCypher adapter serving the Yu 2021 chemostat amino acid profiles to the graph."""

import os.path as osp

import yaml
from omegaconf import DictConfig, OmegaConf

from torchcell.adapters.cell_adapter import CellAdapter
from torchcell.datasets.scerevisiae.yu2021 import AminoAcidYu2021Dataset


class AminoAcidYu2021Adapter(CellAdapter):
    """Serves the 27 chemostat amino acid profiles (``MetabolitePhenotype``).

    Every genotype is the unedited CEN.PK113-7D strain, so no perturbation node is
    enabled; what differs between records is the environment (feed and dilution rate).
    """

    def __init__(
        self,
        dataset: AminoAcidYu2021Dataset,
        process_workers: int,
        io_workers: int,
        chunk_size: int = int(1e4),
        loader_batch_size: int = int(1e3),
    ):
        """Load the adapter conf enable-list and initialize the base CellAdapter."""
        config_path = osp.join(
            osp.dirname(osp.abspath(__file__)), "conf", "amino_acid_yu2021_adapter.yaml"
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
