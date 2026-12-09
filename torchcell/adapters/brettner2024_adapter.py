# torchcell/adapters/brettner2024_adapter.py
# [[torchcell.adapters.brettner2024_adapter]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/adapters/brettner2024_adapter.py
# Test file: tests/torchcell/adapters/test_brettner2024_adapter.py
"""BioCypher adapter exposing Brettner 2024 SPLiT-seq barcode combinations as
knowledge-graph nodes and edges.

Each record is one barcode combination of unperturbed diploid S288C or haploid BY4741:
the genotype node carries no perturbation, the culture is an ``environment`` with its
medium and no small-molecule perturbation, and the readout is a ``splitseq expression
phenotype``. The temperature of the sampled culture is a typed gap, so the enabled
temperature methods emit nothing. The strain background rides on the ``genome`` node.
"""

import os.path as osp

import yaml
from omegaconf import OmegaConf

from torchcell.adapters.cell_adapter import CellAdapter
from torchcell.datasets.scerevisiae.brettner2024 import (
    GrowthCurveSplitSeqBrettner2024Dataset,
)


class GrowthCurveSplitSeqBrettner2024Adapter(CellAdapter):
    """Cell adapter that serves the Brettner 2024 SPLiT-seq dataset to BioCypher."""

    def __init__(
        self,
        dataset: GrowthCurveSplitSeqBrettner2024Dataset,
        process_workers: int,
        io_workers: int,
        chunk_size: int = int(1e4),
        loader_batch_size: int = int(1e3),
    ):
        """Load the adapter conf enable-list and initialize the base CellAdapter."""
        current_dir = osp.dirname(osp.abspath(__file__))
        config_path = osp.join(
            current_dir, "conf", "growth_curve_split_seq_brettner2024_adapter.yaml"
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
