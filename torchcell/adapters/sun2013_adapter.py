# torchcell/adapters/sun2013_adapter.py
# [[torchcell.adapters.sun2013_adapter]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/adapters/sun2013_adapter.py
# Test file: tests/torchcell/adapters/test_sun2013_adapter.py
"""BioCypher adapter exposing the Sun 2013 cDTA mRNA-turnover comparisons as
knowledge-graph nodes and edges.

One record per stored comparison (50 of the 53 released) in BY4741: 46 kanMX deletion
strains carry a ``KanMxDeletionPerturbation``, so ``perturbation`` is served; the four
drug time points (1,10-phenanthroline and cycloheximide on the wild type) carry a
``SmallMoleculePerturbation``, so the environment-perturbation pair is served too.
The contrast store is served by ``torchcell.adapters.sun2013_contrast_adapter``.
"""

import os.path as osp

import yaml
from omegaconf import OmegaConf

from torchcell.adapters.cell_adapter import CellAdapter
from torchcell.datasets.scerevisiae.sun2013 import MrnaTurnoverSun2013Dataset


class MrnaTurnoverSun2013Adapter(CellAdapter):
    """Cell adapter that serves MrnaTurnoverSun2013Dataset to BioCypher."""

    def __init__(
        self,
        dataset: MrnaTurnoverSun2013Dataset,
        process_workers: int,
        io_workers: int,
        chunk_size: int = int(1e4),
        loader_batch_size: int = int(1e3),
    ):
        """Load the adapter conf enable-list and initialize the base CellAdapter."""
        current_dir = osp.dirname(osp.abspath(__file__))
        config_path = osp.join(
            current_dir, "conf", "mrna_turnover_sun2013_adapter.yaml"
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
