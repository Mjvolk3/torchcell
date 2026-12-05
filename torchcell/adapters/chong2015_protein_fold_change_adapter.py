# torchcell/adapters/chong2015_protein_fold_change_adapter.py
# [[torchcell.adapters.chong2015_protein_fold_change_adapter]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/adapters/chong2015_protein_fold_change_adapter.py
# Test file: tests/torchcell/adapters/test_chong2015_protein_fold_change_adapter.py
"""BioCypher adapter for Chong 2015 (CYCLoPs): log2 abundance ratio, treated over untreated (Table S4).

Each record is one (ORF-GFP strain, screen) measurement. The genotype is gene-keyed,
the GFP-tagged allele of the imaged ORF plus the RPD3 deletion in an rpd3 screen, so
it serves as a ``genotype`` node, its ``perturbation`` nodes and the edges between
them. The condition is an ``environment`` with its medium as a first-class node and
the drug of a rapamycin or hydroxyurea screen as an ``environment perturbation``; the
release states no temperature, so no ``temperature`` node is written. The readout is
a ``protein fold change phenotype``.
"""

import os.path as osp

import yaml
from omegaconf import OmegaConf

from torchcell.adapters.cell_adapter import CellAdapter
from torchcell.datasets.scerevisiae.chong2015 import ProteinFoldChangeChong2015Dataset


class ProteinFoldChangeChong2015Adapter(CellAdapter):
    """Cell adapter serving the Chong 2015 ``protein_fold_change_chong2015`` store to BioCypher."""

    def __init__(
        self,
        dataset: ProteinFoldChangeChong2015Dataset,
        process_workers: int,
        io_workers: int,
        chunk_size: int = int(1e4),
        loader_batch_size: int = int(1e3),
    ):
        """Load the adapter conf enable-list and initialize the base CellAdapter."""
        current_dir = osp.dirname(osp.abspath(__file__))
        config_path = osp.join(
            current_dir, "conf", "protein_fold_change_chong2015_adapter.yaml"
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
