# torchcell/adapters/weinberg2016_adapter.py
# [[torchcell.adapters.weinberg2016_adapter]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/adapters/weinberg2016_adapter.py
# Test file: tests/torchcell/adapters/test_weinberg2016_adapter.py
"""BioCypher adapter exposing Weinberg 2016's ribosome-footprint RPKM library as
knowledge-graph nodes and edges.

The one record is the ribosome-profiling library of a log-phase BY4741 culture in
liquid YPD at 30 C: the genotype is the unperturbed strain, so neither ``perturbation``
nor ``perturbation to genotype`` is served, and the environment carries no
perturbation. The measured densities are a ``ribosome footprint phenotype`` node. The
four RNA-seq libraries of the same culture are served by
``weinberg2016_rnaseq_adapter``.
"""

import os.path as osp

import yaml
from omegaconf import OmegaConf

from torchcell.adapters.cell_adapter import CellAdapter
from torchcell.datasets.scerevisiae.weinberg2016 import (
    RibosomeFootprintWeinberg2016Dataset,
)


class RibosomeFootprintWeinberg2016Adapter(CellAdapter):
    """Cell adapter that serves RibosomeFootprintWeinberg2016Dataset to BioCypher."""

    def __init__(
        self,
        dataset: RibosomeFootprintWeinberg2016Dataset,
        process_workers: int,
        io_workers: int,
        chunk_size: int = int(1e4),
        loader_batch_size: int = int(1e3),
    ):
        """Load the adapter conf enable-list and initialize the base CellAdapter."""
        current_dir = osp.dirname(osp.abspath(__file__))
        config_path = osp.join(
            current_dir, "conf", "ribosome_footprint_weinberg2016_adapter.yaml"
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
