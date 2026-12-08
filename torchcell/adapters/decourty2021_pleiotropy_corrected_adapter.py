# torchcell/adapters/decourty2021_pleiotropy_corrected_adapter.py
# [[torchcell.adapters.decourty2021_pleiotropy_corrected_adapter]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/adapters/decourty2021_pleiotropy_corrected_adapter.py
# Test file: tests/torchcell/adapters/test_decourty2021_pleiotropy_corrected_adapter.py
"""BioCypher adapter for the Decourty 2021 GIM matrix of Supplementary Table S5.

The records have the shape ``decourty2021_adapter`` describes: two gene perturbations
(query, target), the haploid selection culture with its drugs as environment
perturbation nodes, and a ``gene interaction phenotype`` at graph level ``edge``. The
score here is the pleiotropy-adjusted log2(Q/R).
"""

import os.path as osp

import yaml
from omegaconf import OmegaConf

from torchcell.adapters.cell_adapter import CellAdapter
from torchcell.datasets.scerevisiae.decourty2021 import (
    DmiPleiotropyCorrectedDecourty2021Dataset,
)


class DmiPleiotropyCorrectedDecourty2021Adapter(CellAdapter):
    """Cell adapter serving the Supplementary Table S5 store to BioCypher."""

    def __init__(
        self,
        dataset: DmiPleiotropyCorrectedDecourty2021Dataset,
        process_workers: int,
        io_workers: int,
        chunk_size: int = int(1e4),
        loader_batch_size: int = int(1e3),
    ):
        """Load the adapter conf enable-list and initialize the base CellAdapter."""
        current_dir = osp.dirname(osp.abspath(__file__))
        config_path = osp.join(
            current_dir, "conf", "dmi_pleiotropy_corrected_decourty2021_adapter.yaml"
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
