# torchcell/adapters/mira2010_adapter.py
# [[torchcell.adapters.mira2010_adapter]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/adapters/mira2010_adapter.py
# Test file: tests/torchcell/adapters/test_mira2010_adapter.py
"""BioCypher adapter exposing the Mira 2010 acetic acid susceptibility screen.

Each record is one gene row of Table S1: a BY4741 single-deletion strain on the 70 mM
acetic acid plate. The genotype is gene-keyed, so it serves as a ``genotype`` node plus a
``perturbation`` node (a KanMX deletion under a systematic name, or a released identifier
under the token the table prints) and the edge between them. The condition is an
``environment`` with its media and temperature as first-class nodes and two
``environment perturbation`` nodes, the acid and the typed pH 4.5 edit whose agent is
HCl, on the reference as well as the experiment. The readout is an ``environment
response phenotype`` whose ``environment_response`` carries the ordinal rank and whose
``category`` / ``category_label`` carry the typed call and the source symbol.
"""

import os.path as osp

import yaml
from omegaconf import OmegaConf

from torchcell.adapters.cell_adapter import CellAdapter
from torchcell.datasets.scerevisiae.mira2010 import EnvChemgenMira2010Dataset


class EnvChemgenMira2010Adapter(CellAdapter):
    """Cell adapter serving the Mira 2010 acetic acid susceptibility dataset."""

    def __init__(
        self,
        dataset: EnvChemgenMira2010Dataset,
        process_workers: int,
        io_workers: int,
        chunk_size: int = int(1e4),
        loader_batch_size: int = int(1e3),
    ):
        """Load the adapter conf enable-list and initialize the base CellAdapter."""
        current_dir = osp.dirname(osp.abspath(__file__))
        config_path = osp.join(current_dir, "conf", "mira2010_adapter.yaml")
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
