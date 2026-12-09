# torchcell/adapters/nagalakshmi2008_adapter.py
# [[torchcell.adapters.nagalakshmi2008_adapter]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/adapters/nagalakshmi2008_adapter.py
# Test file: tests/torchcell/adapters/test_nagalakshmi2008_adapter.py
"""BioCypher adapter exposing Nagalakshmi 2008's transcription levels as
knowledge-graph nodes and edges.

The store holds one record of the unperturbed BY4741 strain in liquid YPAD at 30 C:
the genotype has no perturbation, so no ``perturbation`` node is written, and the
environment has no perturbation either. The phenotype is an ``rnaseq log expression
phenotype`` carrying the log2 transcription levels Table S4 prints as one JSON string
keyed by the released ORF names. The transcript ends of the same table are served by
``nagalakshmi2008_boundary_adapter``.
"""

import os.path as osp

import yaml
from omegaconf import OmegaConf

from torchcell.adapters.cell_adapter import CellAdapter
from torchcell.datasets.scerevisiae.nagalakshmi2008 import (
    RnaSeqLogExpressionNagalakshmi2008Dataset,
)


class RnaSeqLogExpressionNagalakshmi2008Adapter(CellAdapter):
    """Cell adapter that serves the Nagalakshmi 2008 transcription-level dataset."""

    def __init__(
        self,
        dataset: RnaSeqLogExpressionNagalakshmi2008Dataset,
        process_workers: int,
        io_workers: int,
        chunk_size: int = int(1e4),
        loader_batch_size: int = int(1e3),
    ):
        """Load the adapter conf enable-list and initialize the base CellAdapter."""
        current_dir = osp.dirname(osp.abspath(__file__))
        config_path = osp.join(
            current_dir, "conf", "rnaseq_log_expression_nagalakshmi2008_adapter.yaml"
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
