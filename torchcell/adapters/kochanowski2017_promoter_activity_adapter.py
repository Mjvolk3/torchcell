# torchcell/adapters/kochanowski2017_promoter_activity_adapter
# [[torchcell.adapters.kochanowski2017_promoter_activity_adapter]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/adapters/kochanowski2017_promoter_activity_adapter
# Test file: tests/torchcell/adapters/test_kochanowski2017_promoter_activity_adapter.py
"""BioCypher adapter for one of the four Kochanowski 2017 stores.

Promoter activity (5,612 ``PromoterActivityExperiment`` records, Tables EV3 and
EV5): every genotype carries the promoter-GFP reporter plasmid as a
``HeterologousPathwayPerturbation`` and 72 add the crp deletion as a
``ReleasedIdentifierPerturbation``, so the perturbation pair is on.

Every environment carries at least one perturbation (the culture condition, and for
some records an added small molecule), so the environment-perturbation pair is on. No
CRISPR construct and no phage.
"""

import os.path as osp

import yaml
from omegaconf import OmegaConf

from torchcell.adapters.cell_adapter import CellAdapter
from torchcell.datasets.ecoli.kochanowski2017 import (
    PromoterActivityKochanowski2017Dataset,
)


class PromoterActivityKochanowski2017Adapter(CellAdapter):
    """Cell adapter that serves PromoterActivityKochanowski2017Dataset to BioCypher."""

    def __init__(
        self,
        dataset: PromoterActivityKochanowski2017Dataset,
        process_workers: int,
        io_workers: int,
        chunk_size: int = int(1e4),
        loader_batch_size: int = int(1e3),
    ):
        """Load the adapter conf enable-list and initialize the base CellAdapter."""
        current_dir = osp.dirname(osp.abspath(__file__))
        config_path = osp.join(
            current_dir, "conf", "promoter_activity_kochanowski2017_adapter.yaml"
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
