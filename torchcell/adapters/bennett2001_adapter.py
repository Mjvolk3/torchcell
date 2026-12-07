# torchcell/adapters/bennett2001_adapter.py
# [[torchcell.adapters.bennett2001_adapter]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/adapters/bennett2001_adapter.py
# Test file: tests/torchcell/adapters/test_bennett2001_adapter.py
"""BioCypher adapter exposing the Bennett 2001 DNA-damage sensitivity screen.

Each record is one (released Web Table A row, agent) pair. The genotype is gene-keyed,
so it serves as a ``genotype`` node plus a ``perturbation`` node and the edge between
them. The condition is an ``environment`` on solid YPD with one ``environment
perturbation`` node per agent edit (camptothecin carries three: the drug, the
buffered pH and the 25 mM HEPES). The reference is the wild type on the same treated plate, so the
reference environment carries the same perturbation nodes. The readout is an
``environment response phenotype`` whose ``category_label`` is the released grade
symbol and whose ``environment_response`` is its ordinal rank.
"""

import os.path as osp

import yaml
from omegaconf import OmegaConf

from torchcell.adapters.cell_adapter import CellAdapter
from torchcell.datasets.scerevisiae.bennett2001 import (
    DnaDamageSensitivityBennett2001Dataset,
)


class DnaDamageSensitivityBennett2001Adapter(CellAdapter):
    """Cell adapter serving the Bennett 2001 DNA-damage sensitivity dataset."""

    def __init__(
        self,
        dataset: DnaDamageSensitivityBennett2001Dataset,
        process_workers: int,
        io_workers: int,
        chunk_size: int = int(1e4),
        loader_batch_size: int = int(1e3),
    ):
        """Load the adapter conf enable-list and initialize the base CellAdapter."""
        current_dir = osp.dirname(osp.abspath(__file__))
        config_path = osp.join(current_dir, "conf", "bennett2001_adapter.yaml")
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
