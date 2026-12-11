# torchcell/adapters/fine_mapping_mosaic_growth_sadhu2016_adapter.py
# [[torchcell.adapters.fine_mapping_mosaic_growth_sadhu2016_adapter]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/adapters/fine_mapping_mosaic_growth_sadhu2016_adapter.py
# Test file: tests/torchcell/adapters/test_fine_mapping_mosaic_growth_sadhu2016_adapter.py
"""BioCypher adapter exposing the Sadhu 2016 fine-mapping loss-of-heterozygosity panel as
knowledge-graph nodes and edges.

Each record is one released replicate colony radius of a (diploid LOH line, trait) pair.
The genotype is a ``diploid mosaic genotype`` node (a three-state marker mosaic; the
release states no cut site for these lines, so the node's cut scalars are null; no
``perturbation`` nodes), the condition is an ``environment`` with its media, temperature
and any small-molecule perturbation as first-class nodes, and the readout is an
``environment response phenotype``.
"""

import os.path as osp

import yaml
from omegaconf import OmegaConf

from torchcell.adapters.cell_adapter import CellAdapter
from torchcell.datasets.scerevisiae.sadhu2016 import (
    FineMappingMosaicGrowthSadhu2016Dataset,
)


class FineMappingMosaicGrowthSadhu2016Adapter(CellAdapter):
    """Cell adapter that serves FineMappingMosaicGrowthSadhu2016Dataset to BioCypher."""

    def __init__(
        self,
        dataset: FineMappingMosaicGrowthSadhu2016Dataset,
        process_workers: int,
        io_workers: int,
        chunk_size: int = int(1e4),
        loader_batch_size: int = int(1e3),
    ):
        """Load the adapter conf enable-list and initialize the base CellAdapter."""
        current_dir = osp.dirname(osp.abspath(__file__))
        config_path = osp.join(
            current_dir, "conf", "fine_mapping_mosaic_growth_sadhu2016_adapter.yaml"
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
