# torchcell/adapters/wang2022_adapter.py
# [[torchcell.adapters.wang2022_adapter]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/adapters/wang2022_adapter.py
# Test file: tests/torchcell/adapters/test_wang2022_adapter.py
"""BioCypher adapter exposing Wang 2022 single-cell read counts as knowledge-graph
nodes and edges.

Each record is one wild-type BY4742 mother cell lifted from an SD agar plate 2, 16 or
36 h after birth: the genotype carries no perturbation (so there is no perturbation
node), the ``environment`` holds the plate with the cell's age in hours and its
generation (the plate temperature is a typed gap, so the enabled temperature methods
emit nothing), and the readout is a ``single cell read count phenotype``, the
full-length Smart-seq2 read counts that are a sibling of the UMI-count node. The BY4742
background rides on the ``genome`` node.
"""

import os.path as osp

import yaml
from omegaconf import OmegaConf

from torchcell.adapters.cell_adapter import CellAdapter
from torchcell.datasets.scerevisiae.wang2022 import AgingSingleCellWang2022Dataset


class AgingSingleCellWang2022Adapter(CellAdapter):
    """Cell adapter that serves the Wang 2022 single-cell dataset to BioCypher."""

    def __init__(
        self,
        dataset: AgingSingleCellWang2022Dataset,
        process_workers: int,
        io_workers: int,
        chunk_size: int = int(1e4),
        loader_batch_size: int = int(1e3),
    ):
        """Load the adapter conf enable-list and initialize the base CellAdapter."""
        current_dir = osp.dirname(osp.abspath(__file__))
        config_path = osp.join(
            current_dir, "conf", "aging_single_cell_wang2022_adapter.yaml"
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
