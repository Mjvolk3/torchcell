# torchcell/adapters/fong2005_secretion_rate_adapter.py
# [[torchcell.adapters.fong2005_secretion_rate_adapter]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/adapters/fong2005_secretion_rate_adapter.py
# Test file: tests/torchcell/adapters/test_fong2005_secretion_rate_adapter.py
"""BioCypher adapter exposing the Fong 2005 lactate secretion rates in mmol/g-DW.h, 23 records, SpecificProductivityExperiment as knowledge-graph nodes and edges.

One record per stated Table I Min and Max of each evolved lineage, plus the wild
type's one value. Every designed gene deletion is served as a `perturbation` node;
the wild type carries none, and no record carries an environment perturbation.
"""

import os.path as osp

import yaml
from omegaconf import OmegaConf

from torchcell.adapters.cell_adapter import CellAdapter
from torchcell.datasets.ecoli.fong2005 import LactateSecretionRateFong2005Dataset


class LactateSecretionRateFong2005Adapter(CellAdapter):
    """Cell adapter that serves LactateSecretionRateFong2005Dataset to BioCypher."""

    def __init__(
        self,
        dataset: LactateSecretionRateFong2005Dataset,
        process_workers: int,
        io_workers: int,
        chunk_size: int = int(1e4),
        loader_batch_size: int = int(1e3),
    ):
        """Load the adapter conf enable-list and initialize the base CellAdapter."""
        current_dir = osp.dirname(osp.abspath(__file__))
        config_path = osp.join(
            current_dir, "conf", "lactate_secretion_rate_fong2005_adapter.yaml"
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
