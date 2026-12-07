# torchcell/adapters/duveau2021_adapter
# [[torchcell.adapters.duveau2021_adapter]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/adapters/duveau2021_adapter
# Test file: tests/torchcell/adapters/test_duveau2021_adapter.py
"""BioCypher adapter for the Duveau 2021 PTDH3-YFP single-site mutant store.

RECORD = one mutant strain's ``PromoterActivityExperiment``, holding one rebuilt
mutation. The served nodes are the ``promoter activity phenotype`` class plus the shared
experiment, genotype, perturbation, environment, media, temperature, dataset and
publication classes.

The perturbation pair is on: every genotype carries the PTDH3-YFP reporter
(``GeneAdditionPerturbation``) and its called variant, which the one perturbation
method serves by leaf. No record edits the environment, so the
environment-perturbation pair is off. No CRISPR construct. The EMS store's adapter is
``duveau2021_ems_adapter``.
"""

import os.path as osp

import yaml
from omegaconf import OmegaConf

from torchcell.adapters.cell_adapter import CellAdapter
from torchcell.datasets.scerevisiae.duveau2021 import (
    PromoterActivitySingleSiteDuveau2021Dataset,
)


class PromoterActivitySingleSiteDuveau2021Adapter(CellAdapter):
    """Cell adapter that serves the Duveau 2021 single-site mutants to BioCypher."""

    def __init__(
        self,
        dataset: PromoterActivitySingleSiteDuveau2021Dataset,
        process_workers: int,
        io_workers: int,
        chunk_size: int = int(1e4),
        loader_batch_size: int = int(1e3),
    ):
        """Load the adapter conf enable-list and initialize the base CellAdapter."""
        current_dir = osp.dirname(osp.abspath(__file__))
        config_path = osp.join(
            current_dir, "conf", "promoter_activity_single_site_duveau2021_adapter.yaml"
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
