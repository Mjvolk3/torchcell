# torchcell/adapters/sousa2013b_adapter.py
# [[torchcell.adapters.sousa2013b_adapter]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/adapters/sousa2013b_adapter.py
# Test file: tests/torchcell/adapters/test_sousa2013b_adapter.py
"""BioCypher adapter exposing the Sousa 2013 acetic-acid programmed cell death screen.

Each record is one (KanMX deletion strain, acetic acid exposure) call. The genotype is
gene-keyed, so it serves as a ``genotype`` node plus a ``perturbation`` node and the
edge between them; a strain whose ``ORF name`` is not in the systematic form is a
``ReleasedIdentifierPerturbation`` served through the same ``perturbation`` node. The
condition is an ``environment`` with its media and temperature as first-class nodes
(the screen's temperature is a typed gap, so those environments have no temperature
node) and two ``environment perturbation`` nodes, acetic acid and the pH edit. The wild
type is called in the same environment, so the reference environment carries the same
perturbations. The readout is an ``environment response phenotype`` whose ``category``
/ ``category_label`` carry the typed call and the sheet's own symbol.
"""

import os.path as osp

import yaml
from omegaconf import OmegaConf

from torchcell.adapters.cell_adapter import CellAdapter
from torchcell.datasets.scerevisiae.sousa2013b import EnvChemgenSousa2013bDataset


class EnvChemgenSousa2013bAdapter(CellAdapter):
    """Cell adapter serving the Sousa 2013 acetic-acid cell death dataset."""

    def __init__(
        self,
        dataset: EnvChemgenSousa2013bDataset,
        process_workers: int,
        io_workers: int,
        chunk_size: int = int(1e4),
        loader_batch_size: int = int(1e3),
    ):
        """Load the adapter conf enable-list and initialize the base CellAdapter."""
        current_dir = osp.dirname(osp.abspath(__file__))
        config_path = osp.join(current_dir, "conf", "sousa2013b_adapter.yaml")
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
