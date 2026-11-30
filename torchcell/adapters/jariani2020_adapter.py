# torchcell/adapters/jariani2020_adapter.py
# [[torchcell.adapters.jariani2020_adapter]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/adapters/jariani2020_adapter.py
# Test file: tests/torchcell/adapters/test_jariani2020_adapter.py
"""BioCypher adapter exposing Jariani 2020 single-cell UMI counts as knowledge-graph
nodes and edges.

Each record is one released cell of the wild-type strain AN63: the genotype carries no
perturbation (the strain's alleles and its MAL63 integration ride on the ``genome``
node), the culture is an ``environment`` with its medium and temperature, and the readout
is a ``single cell expression phenotype`` (the node class Boocock 2025, N'Guessan 2025
and Jackson 2020 share).
"""

import os.path as osp

import yaml
from omegaconf import OmegaConf

from torchcell.adapters.cell_adapter import CellAdapter
from torchcell.datasets.scerevisiae.jariani2020 import (
    ScRnaSeqLagPhaseJariani2020Dataset,
)


class ScRnaSeqLagPhaseJariani2020Adapter(CellAdapter):
    """Cell adapter that serves the Jariani 2020 single-cell dataset to BioCypher."""

    def __init__(
        self,
        dataset: ScRnaSeqLagPhaseJariani2020Dataset,
        process_workers: int,
        io_workers: int,
        chunk_size: int = int(1e4),
        loader_batch_size: int = int(1e3),
    ):
        """Load the adapter conf enable-list and initialize the base CellAdapter."""
        current_dir = osp.dirname(osp.abspath(__file__))
        config_path = osp.join(
            current_dir, "conf", "scrnaseq_lag_phase_jariani2020_adapter.yaml"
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
