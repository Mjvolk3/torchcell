# torchcell/adapters/yofe2016_adapter.py
# [[torchcell.adapters.yofe2016_adapter]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/adapters/yofe2016_adapter.py
# Test file: tests/torchcell/adapters/test_yofe2016_adapter.py
"""BioCypher adapter exposing the Yofe 2016 N' SWAT-GFP abundance records as KG nodes and edges."""

import os.path as osp

import yaml
from omegaconf import OmegaConf

from torchcell.adapters.cell_adapter import CellAdapter
from torchcell.datasets.scerevisiae.yofe2016 import GfpAbundanceYofe2016Dataset


class GfpAbundanceYofe2016Adapter(CellAdapter):
    """Cell adapter serving the Yofe 2016 N' SWAT-GFP abundance dataset to BioCypher.

    Same ``ProteinAbundancePhenotype`` per-gene (node) path as
    ``ProteomeMessner2023Adapter``; tagged ORFs are stored as released, so no genome
    injection.
    """

    def __init__(
        self,
        dataset: GfpAbundanceYofe2016Dataset,
        process_workers: int,
        io_workers: int,
        chunk_size: int = int(1e4),
        loader_batch_size: int = int(1e3),
    ):
        """Load the adapter conf enable-list and initialize the base CellAdapter."""
        current_dir = osp.dirname(osp.abspath(__file__))
        config_path = osp.join(
            current_dir, "conf", "gfp_abundance_yofe2016_adapter.yaml"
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
