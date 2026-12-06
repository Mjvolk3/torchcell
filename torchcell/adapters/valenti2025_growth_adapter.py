# torchcell/adapters/valenti2025_growth_adapter.py
# [[torchcell.adapters.valenti2025_growth_adapter]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/adapters/valenti2025_growth_adapter.py
# Test file: tests/torchcell/adapters/test_valenti2025_growth_adapter.py
"""BioCypher adapter exposing the Valenti 2025 AID-GFP degron library's growth ratios
as knowledge-graph nodes and edges.

Each record is one (strain, medium) pair: the strain's colony size on the 5-Ph-IAA
plate over its own size on the plate without it, an ``environment response phenotype``.
The genotype is gene-keyed with two perturbation nodes per strain (the ``AID*-eGFP``
degron fusion on the released systematic name and the integrated OsTIR1(F74G)), and the
inducer is a first-class environment perturbation node on the record.
"""

import os.path as osp

import yaml
from omegaconf import OmegaConf

from torchcell.adapters.cell_adapter import CellAdapter
from torchcell.datasets.scerevisiae.valenti2025 import DegronGrowthValenti2025Dataset


class DegronGrowthValenti2025Adapter(CellAdapter):
    """Cell adapter that serves DegronGrowthValenti2025Dataset to BioCypher."""

    def __init__(
        self,
        dataset: DegronGrowthValenti2025Dataset,
        process_workers: int,
        io_workers: int,
        chunk_size: int = int(1e4),
        loader_batch_size: int = int(1e3),
    ):
        """Load the adapter conf enable-list and initialize the base CellAdapter."""
        current_dir = osp.dirname(osp.abspath(__file__))
        config_path = osp.join(
            current_dir, "conf", "degron_growth_valenti2025_adapter.yaml"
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
