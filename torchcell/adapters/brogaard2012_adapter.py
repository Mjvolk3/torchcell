# torchcell/adapters/brogaard2012_adapter.py
# [[torchcell.adapters.brogaard2012_adapter]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/adapters/brogaard2012_adapter.py
# Test file: tests/torchcell/adapters/test_brogaard2012_adapter.py
"""BioCypher adapter exposing Brogaard 2012's chemical nucleosome maps as
knowledge-graph nodes and edges.

Each record is one released map of called nucleosome centers in BY4741 carrying
H4S47C: the two edited histone H4 genes are ``perturbation`` nodes on a ``genotype``,
the liquid YPD culture is an ``environment`` with its media as a first-class node (the
growth temperature is a typed gap, so no temperature node is written), and the map is a
``nucleosome position phenotype`` carrying the calls as a JSON string beside the genome
build that names their coordinates.
"""

import os.path as osp

import yaml
from omegaconf import OmegaConf

from torchcell.adapters.cell_adapter import CellAdapter
from torchcell.datasets.scerevisiae.brogaard2012 import (
    NucleosomePositionBrogaard2012Dataset,
)


class NucleosomePositionBrogaard2012Adapter(CellAdapter):
    """Cell adapter that serves the Brogaard 2012 nucleosome-position dataset."""

    def __init__(
        self,
        dataset: NucleosomePositionBrogaard2012Dataset,
        process_workers: int,
        io_workers: int,
        chunk_size: int = int(1e4),
        loader_batch_size: int = int(1e3),
    ):
        """Load the adapter conf enable-list and initialize the base CellAdapter."""
        current_dir = osp.dirname(osp.abspath(__file__))
        config_path = osp.join(
            current_dir, "conf", "nucleosome_position_brogaard2012_adapter.yaml"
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
