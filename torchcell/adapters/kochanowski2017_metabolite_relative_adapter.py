# torchcell/adapters/kochanowski2017_metabolite_relative_adapter
# [[torchcell.adapters.kochanowski2017_metabolite_relative_adapter]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/adapters/kochanowski2017_metabolite_relative_adapter
# Test file: tests/torchcell/adapters/test_kochanowski2017_metabolite_relative_adapter.py
"""BioCypher adapter for one of the four Kochanowski 2017 stores.

Intracellular levels relative to M9 glucose (23 ``MetaboliteExperiment`` records,
Table EV6 - 2): every genotype is the unedited BW25113 wild type, so the perturbation
pair is off.

Every environment carries at least one perturbation (the culture condition, and for
some records an added small molecule), so the environment-perturbation pair is on. No
CRISPR construct and no phage.
"""

import os.path as osp

import yaml
from omegaconf import OmegaConf

from torchcell.adapters.cell_adapter import CellAdapter
from torchcell.datasets.ecoli.kochanowski2017 import (
    MetaboliteRelativeKochanowski2017Dataset,
)


class MetaboliteRelativeKochanowski2017Adapter(CellAdapter):
    """Cell adapter that serves MetaboliteRelativeKochanowski2017Dataset to BioCypher."""

    def __init__(
        self,
        dataset: MetaboliteRelativeKochanowski2017Dataset,
        process_workers: int,
        io_workers: int,
        chunk_size: int = int(1e4),
        loader_batch_size: int = int(1e3),
    ):
        """Load the adapter conf enable-list and initialize the base CellAdapter."""
        current_dir = osp.dirname(osp.abspath(__file__))
        config_path = osp.join(
            current_dir, "conf", "metabolite_relative_kochanowski2017_adapter.yaml"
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
