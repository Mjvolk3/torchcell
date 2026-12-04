# torchcell/adapters/dutta2026_adapter.py
# [[torchcell.adapters.dutta2026_adapter]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/adapters/dutta2026_adapter.py
# Test file: tests/torchcell/adapters/test_dutta2026_adapter.py
"""BioCypher adapter exposing Dutta 2026 barcoded-isolate Bar-seq fitness as
knowledge-graph nodes and edges.

Each record is one (barcoded natural isolate, condition) pair of the pooled 24 h
culture. The genotype is a gene-keyed ``genotype`` node carrying the isolate's ~5,000
perturbations off S288C plus its barcode cassette at HO, with no per-perturbation nodes
(the compact form of the Peter 2018 and Caudal 2024 confs); the condition is an
``environment`` with its media, temperature and the screen compound as first-class
nodes, and the readout is an ``environment response phenotype``.
"""

import os.path as osp

import yaml
from omegaconf import OmegaConf

from torchcell.adapters.cell_adapter import CellAdapter
from torchcell.datasets.scerevisiae.dutta2026 import IsolateBarseqDutta2026Dataset


class IsolateBarseqDutta2026Adapter(CellAdapter):
    """Cell adapter that serves the Dutta 2026 barcoded-isolate Bar-seq dataset to BioCypher."""

    def __init__(
        self,
        dataset: IsolateBarseqDutta2026Dataset,
        process_workers: int,
        io_workers: int,
        chunk_size: int = int(1e4),
        loader_batch_size: int = int(1e3),
    ):
        """Load the adapter conf enable-list and initialize the base CellAdapter."""
        current_dir = osp.dirname(osp.abspath(__file__))
        config_path = osp.join(
            current_dir, "conf", "isolate_barseq_dutta2026_adapter.yaml"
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
