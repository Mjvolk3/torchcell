# torchcell/adapters/dong2021_adapter.py
# [[torchcell.adapters.dong2021_adapter]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/adapters/dong2021_adapter.py
# Test file: tests/torchcell/adapters/test_dong2021_adapter.py
"""BioCypher adapter exposing Dong 2021's RNA-seq of the four MAGIC SAM-biosensor
strains (Supplementary Data File 1) as knowledge-graph nodes and edges.

One record per sequenced library: counts and TPM as an ``RNASeqExpressionPhenotype``,
the round's accumulated CRISPRa cassettes as ``perturbation`` nodes, each with its
MAGIC activation ``crispr construct``. The wild-type libraries carry no perturbation,
and the SAM screening medium is the whole condition, so there is no environment
perturbation.
"""

import os.path as osp

import yaml
from omegaconf import OmegaConf

from torchcell.adapters.cell_adapter import CellAdapter
from torchcell.datasets.scerevisiae.dong2021 import RnaseqDong2021Dataset


class RnaseqDong2021Adapter(CellAdapter):
    """Cell adapter that serves RnaseqDong2021Dataset to BioCypher."""

    def __init__(
        self,
        dataset: RnaseqDong2021Dataset,
        process_workers: int,
        io_workers: int,
        chunk_size: int = int(1e4),
        loader_batch_size: int = int(1e3),
    ):
        """Load the adapter conf enable-list and initialize the base CellAdapter."""
        current_dir = osp.dirname(osp.abspath(__file__))
        config_path = osp.join(current_dir, "conf", "rnaseq_dong2021_adapter.yaml")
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
