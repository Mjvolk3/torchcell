# torchcell/adapters/farasat2014_adapter.py
# [[torchcell.adapters.farasat2014_adapter]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/adapters/farasat2014_adapter.py
# Test file: tests/torchcell/adapters/test_farasat2014_adapter.py
"""BioCypher adapter exposing the Farasat 2014 neurosporene specific productivities as
knowledge-graph nodes and edges.

One record per released crtEBI RBS-library variant on the EcHW2f chassis: the three
heterologous enzymes (crtE, crtB, crtI) each carry their RBS's predicted translation
initiation rate as an ``RbsVariantPathwayPerturbation``, served as ``perturbation``
nodes, and the measured neurosporene specific productivity (ug/gDCW/h) as a
``SpecificProductivityPhenotype``.
"""

import os.path as osp

import yaml
from omegaconf import OmegaConf

from torchcell.adapters.cell_adapter import CellAdapter
from torchcell.datasets.ecoli.farasat2014 import (
    NeurosporeneProductivityFarasat2014Dataset,
)


class NeurosporeneProductivityFarasat2014Adapter(CellAdapter):
    """Cell adapter that serves NeurosporeneProductivityFarasat2014Dataset to BioCypher."""

    def __init__(
        self,
        dataset: NeurosporeneProductivityFarasat2014Dataset,
        process_workers: int,
        io_workers: int,
        chunk_size: int = int(1e4),
        loader_batch_size: int = int(1e3),
    ):
        """Load the adapter conf enable-list and initialize the base CellAdapter."""
        current_dir = osp.dirname(osp.abspath(__file__))
        config_path = osp.join(
            current_dir, "conf", "neurosporene_productivity_farasat2014_adapter.yaml"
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
