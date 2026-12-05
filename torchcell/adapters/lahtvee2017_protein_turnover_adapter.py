# torchcell/adapters/lahtvee2017_protein_turnover_adapter.py
# [[torchcell.adapters.lahtvee2017_protein_turnover_adapter]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/adapters/lahtvee2017_protein_turnover_adapter.py
# Test file: tests/torchcell/adapters/test_lahtvee2017_protein_turnover_adapter.py
"""BioCypher adapter serving the Lahtvee 2017 protein turnover record to the knowledge graph."""

import os.path as osp

import yaml
from omegaconf import DictConfig, OmegaConf

from torchcell.adapters.cell_adapter import CellAdapter
from torchcell.datasets.scerevisiae.lahtvee2017 import ProteinTurnoverLahtvee2017Dataset


class ProteinTurnoverLahtvee2017Adapter(CellAdapter):
    """Serves the one turnover record (``ProteinTurnoverPhenotype``).

    The genotype is the LYS1 deletion, so the perturbation node is enabled; the
    environment carries no perturbation.
    """

    def __init__(
        self,
        dataset: ProteinTurnoverLahtvee2017Dataset,
        process_workers: int,
        io_workers: int,
        chunk_size: int = int(1e4),
        loader_batch_size: int = int(1e3),
    ):
        """Load the adapter conf enable-list and initialize the base CellAdapter."""
        config_path = osp.join(
            osp.dirname(osp.abspath(__file__)),
            "conf",
            "protein_turnover_lahtvee2017_adapter.yaml",
        )
        if not osp.exists(config_path):
            raise FileNotFoundError(f"Config file not found: {config_path}")
        with open(config_path) as file:
            config = OmegaConf.create(yaml.safe_load(file))
        if not isinstance(config, DictConfig):
            raise TypeError(f"{config_path} is not a mapping")
        super().__init__(
            config, dataset, process_workers, io_workers, chunk_size, loader_batch_size
        )
        self.dataset = dataset
        self.process_workers = process_workers
        self.io_workers = io_workers
        self.chunk_size = chunk_size
        self.loader_batch_size = loader_batch_size
