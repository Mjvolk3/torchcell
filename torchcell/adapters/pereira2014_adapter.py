# torchcell/adapters/pereira2014_adapter.py
# [[torchcell.adapters.pereira2014_adapter]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/adapters/pereira2014_adapter.py
# Test file: tests/torchcell/adapters/test_pereira2014_adapter.py
"""BioCypher adapter exposing the Pereira 2014 hydrolysate susceptibility screen.

Each record is one scored row of Table S1 (wheat straw hydrolysate, WSH) or Table S2
(synthetic hydrolysate, SH): one BY4741 deletion strain on one plate. The genotype is
gene-keyed under the released token, so it serves as a ``genotype`` node plus a
``perturbation`` node and the edge between them. The condition is an ``environment`` on
one of two loader-local solid media at 30 C. The WSH environment carries one
``environment perturbation`` node (the typed pH 4.5 edit whose agent is sodium
hydroxide); the SH environment carries three (acetic acid, furfural and HMF at their
millimolar doses). Both sets ride on the reference environment too, because the
comparator is the parental strain on the same medium. The readout is an ``environment
response phenotype`` holding the ordinal grade and its typed call.
"""

import os.path as osp

import yaml
from omegaconf import OmegaConf

from torchcell.adapters.cell_adapter import CellAdapter
from torchcell.datasets.scerevisiae.pereira2014 import EnvChemgenPereira2014Dataset


class EnvChemgenPereira2014Adapter(CellAdapter):
    """Cell adapter serving the Pereira 2014 hydrolysate susceptibility dataset."""

    def __init__(
        self,
        dataset: EnvChemgenPereira2014Dataset,
        process_workers: int,
        io_workers: int,
        chunk_size: int = int(1e4),
        loader_batch_size: int = int(1e3),
    ):
        """Load the adapter conf enable-list and initialize the base CellAdapter."""
        current_dir = osp.dirname(osp.abspath(__file__))
        config_path = osp.join(
            current_dir, "conf", "env_chemgen_pereira2014_adapter.yaml"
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
