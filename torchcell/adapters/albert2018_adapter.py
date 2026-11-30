# torchcell/adapters/albert2018_adapter.py
# [[torchcell.adapters.albert2018_adapter]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/adapters/albert2018_adapter.py
# Test file: tests/torchcell/adapters/test_albert2018_adapter.py
"""BioCypher adapter exposing the Albert 2018 BY x RM segregant RNA-seq panel as
knowledge-graph nodes and edges.

Each record is one haploid segregant of the BY x RM cross and its bulk transcriptome.
The genotype is a ``segregant genotype`` node (a haplotype mosaic of the released hard
calls; no ``perturbation`` nodes, since a segregant carries no gene-keyed perturbation),
the culture is an ``environment`` with its media and temperature, and the readout is an
``rnaseq expression phenotype`` (absolute TPM).
"""

import os.path as osp

import yaml
from omegaconf import OmegaConf

from torchcell.adapters.cell_adapter import CellAdapter
from torchcell.datasets.scerevisiae.albert2018 import SegregantRNASeqAlbert2018Dataset


class SegregantRNASeqAlbert2018Adapter(CellAdapter):
    """Cell adapter that serves the Albert 2018 segregant RNA-seq panel to BioCypher."""

    def __init__(
        self,
        dataset: SegregantRNASeqAlbert2018Dataset,
        process_workers: int,
        io_workers: int,
        chunk_size: int = int(1e4),
        loader_batch_size: int = int(1e3),
    ):
        """Load the adapter conf enable-list and initialize the base CellAdapter."""
        current_dir = osp.dirname(osp.abspath(__file__))
        config_path = osp.join(
            current_dir, "conf", "segregant_rnaseq_albert2018_adapter.yaml"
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
