# torchcell/adapters/goldstein2025_adapter.py
# [[torchcell.adapters.goldstein2025_adapter]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/adapters/goldstein2025_adapter.py
# Test file: tests/torchcell/adapters/test_goldstein2025_adapter.py
"""BioCypher adapter for Goldstein 2025: the Hale 2024 CRISPRi pool in respiratory media.

Each record is one double-barcode lineage in one respiratory fitness assay. The record
shape is Hale 2024's, so the graph shape is too: the genotype is a ``perturbed segregant
genotype`` node (background cross and segregant plus the guide's target gene); its
background mosaic is ALSO a ``segregant genotype`` node joined by ``segregant background
of``; the guide is a ``perturbation`` with its ``crispr construct``; the assay is an
``environment`` (SC-Ura with glycerol and ethanol, 30 C, with or without
anhydrotetracycline); the readout is an ``environment response phenotype``.
"""

import os.path as osp

import yaml
from omegaconf import OmegaConf

from torchcell.adapters.cell_adapter import CellAdapter
from torchcell.datasets.scerevisiae.goldstein2025 import (
    CrispriSegregantGoldstein2025Dataset,
)


class CrispriSegregantGoldstein2025Adapter(CellAdapter):
    """Cell adapter that serves the Goldstein 2025 respiratory CRISPRi-on-segregant dataset."""

    def __init__(
        self,
        dataset: CrispriSegregantGoldstein2025Dataset,
        process_workers: int,
        io_workers: int,
        chunk_size: int = int(1e4),
        loader_batch_size: int = int(1e3),
    ):
        """Load the adapter conf enable-list and initialize the base CellAdapter."""
        current_dir = osp.dirname(osp.abspath(__file__))
        config_path = osp.join(
            current_dir, "conf", "crispri_segregant_goldstein2025_adapter.yaml"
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
