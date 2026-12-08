# torchcell/adapters/segregant_fitness_nguyenba2022_adapter.py
# [[torchcell.adapters.segregant_fitness_nguyenba2022_adapter]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/adapters/segregant_fitness_nguyenba2022_adapter.py
# Test file: tests/torchcell/adapters/test_segregant_fitness_nguyenba2022_adapter.py
"""BioCypher adapter exposing the Nguyen Ba 2022 barcoded segregant panel's pooled
fitness as knowledge-graph nodes and edges.

Each record is one (haploid BY x RM segregant, environment) pair with a released
fitness. The genotype is a ``segregant genotype`` node (a posterior haplotype mosaic;
no ``perturbation`` nodes, since a segregant carries no gene-keyed perturbation), the
environment carries its media, temperature and any small-molecule addition as
first-class nodes, and the readout is an ``environment response phenotype``.
"""

import os.path as osp

import yaml
from omegaconf import OmegaConf

from torchcell.adapters.cell_adapter import CellAdapter
from torchcell.datasets.scerevisiae.nguyenba2022 import (
    SegregantFitnessNguyenBa2022Dataset,
)


class SegregantFitnessNguyenBa2022Adapter(CellAdapter):
    """Cell adapter that serves the Nguyen Ba 2022 segregant fitness store to BioCypher."""

    def __init__(
        self,
        dataset: SegregantFitnessNguyenBa2022Dataset,
        process_workers: int,
        io_workers: int,
        chunk_size: int = int(1e4),
        loader_batch_size: int = int(1e3),
    ):
        """Load the adapter conf enable-list and initialize the base CellAdapter."""
        current_dir = osp.dirname(osp.abspath(__file__))
        config_path = osp.join(
            current_dir, "conf", "segregant_fitness_nguyenba2022_adapter.yaml"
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
