# torchcell/adapters/mcmanus2014_adapter.py
# [[torchcell.adapters.mcmanus2014_adapter]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/adapters/mcmanus2014_adapter.py
# Test file: tests/torchcell/adapters/test_mcmanus2014_adapter.py
"""BioCypher adapter exposing the McManus 2014 ribosome profiles as knowledge-graph
nodes and edges.

One record per biological replicate of the diploid S288C parent (GSY83), every
genotype the unperturbed reference strain, so neither ``perturbation`` nor
``perturbation to genotype`` is served; no environment carries a perturbation, so the
environment-perturbation pair is off too.
"""

import os.path as osp

import yaml
from omegaconf import OmegaConf

from torchcell.adapters.cell_adapter import CellAdapter
from torchcell.datasets.scerevisiae.mcmanus2014 import (
    RibosomeProfilingMcManus2014Dataset,
)


class RibosomeProfilingMcManus2014Adapter(CellAdapter):
    """Cell adapter that serves RibosomeProfilingMcManus2014Dataset to BioCypher."""

    def __init__(
        self,
        dataset: RibosomeProfilingMcManus2014Dataset,
        process_workers: int,
        io_workers: int,
        chunk_size: int = int(1e4),
        loader_batch_size: int = int(1e3),
    ):
        """Load the adapter conf enable-list and initialize the base CellAdapter."""
        current_dir = osp.dirname(osp.abspath(__file__))
        config_path = osp.join(
            current_dir, "conf", "ribosome_profiling_mcmanus2014_adapter.yaml"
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
