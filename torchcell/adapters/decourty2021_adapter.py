# torchcell/adapters/decourty2021_adapter.py
# [[torchcell.adapters.decourty2021_adapter]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/adapters/decourty2021_adapter.py
# Test file: tests/torchcell/adapters/test_decourty2021_adapter.py
"""BioCypher adapter for the Decourty 2021 GIM matrix of Supplementary Table S3.

Each record is one numeric (target mutant, query screen) cell. The genotype is
gene-keyed with two perturbations, the query mutant and the target mutant, so it serves
as a ``genotype`` node plus two ``perturbation`` nodes and their edges. The haploid
selection culture is an ``environment`` with its medium as a first-class node and the
selection drugs (G418 and nourseothricin, plus doxycycline in the Tet-off screens) as
``environment perturbation`` nodes. The readout is a ``gene interaction phenotype`` at
graph level ``edge``: the average log2(Q/R) of Supplementary Table S3. The
pleiotropy-adjusted matrix of Supplementary Table S5 is served by
``decourty2021_pleiotropy_corrected_adapter``.
"""

import os.path as osp

import yaml
from omegaconf import OmegaConf

from torchcell.adapters.cell_adapter import CellAdapter
from torchcell.datasets.scerevisiae.decourty2021 import DmiDecourty2021Dataset


class DmiDecourty2021Adapter(CellAdapter):
    """Cell adapter serving the Supplementary Table S3 store to BioCypher."""

    def __init__(
        self,
        dataset: DmiDecourty2021Dataset,
        process_workers: int,
        io_workers: int,
        chunk_size: int = int(1e4),
        loader_batch_size: int = int(1e3),
    ):
        """Load the adapter conf enable-list and initialize the base CellAdapter."""
        current_dir = osp.dirname(osp.abspath(__file__))
        config_path = osp.join(current_dir, "conf", "dmi_decourty2021_adapter.yaml")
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
