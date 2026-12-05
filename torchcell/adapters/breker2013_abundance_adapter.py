# torchcell/adapters/breker2013_abundance_adapter.py
# [[torchcell.adapters.breker2013_abundance_adapter]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/adapters/breker2013_abundance_adapter.py
# Test file: tests/torchcell/adapters/test_breker2013_abundance_adapter.py
"""BioCypher adapter exposing the Breker 2013 GFP-fusion intensity store as graph nodes.

Each record is one strain of the yeast GFP collection in one Table S1 column group: a
genotype whose C-terminal GFP fusion is a first-class ``perturbation`` node, an SD
``environment`` that carries the DTT or H2O2 addition as an ``environment
perturbation`` where the group states one, and a ``gfp fluorescence abundance
phenotype`` (the median cell intensity with its spread over cells).
"""

import os.path as osp

import yaml
from omegaconf import OmegaConf

from torchcell.adapters.cell_adapter import CellAdapter
from torchcell.datasets.scerevisiae.breker2013 import GfpAbundanceBreker2013Dataset


class GfpAbundanceBreker2013Adapter(CellAdapter):
    """Cell adapter that serves the Breker 2013 GFP intensity records to BioCypher."""

    def __init__(
        self,
        dataset: GfpAbundanceBreker2013Dataset,
        process_workers: int,
        io_workers: int,
        chunk_size: int = int(1e4),
        loader_batch_size: int = int(1e3),
    ):
        """Load the adapter conf enable-list and initialize the base CellAdapter."""
        current_dir = osp.dirname(osp.abspath(__file__))
        config_path = osp.join(
            current_dir, "conf", "gfp_abundance_breker2013_adapter.yaml"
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
